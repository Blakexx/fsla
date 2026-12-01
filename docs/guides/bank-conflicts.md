# Bank conflicts

How a shared buffer is made conflict-free by construction, and how its wavefronts are counted before and after a run.
The rule is [`rules/kernels/memory-layout.md`](../rules/kernels/memory-layout.md); layouts are
[memory layout](memory-layout.md).

## The bank model

Shared memory has 32 banks of 4 bytes and serves 128 bytes a wavefront. An access of `width` bytes (4, 8 or 16) is served
in phases of `128 / width` lanes: all 32 lanes for 4 bytes, 16 for 8, 8 for 16. Each phase costs as many wavefronts as the
most distinct bank rows any one bank holds; lanes reading the same word share it. An `ldmatrix` costs one phase a 8x8
matrix, its 8 row addresses of 16 bytes each. `tools/bank_model.py` gives an instruction's wavefronts from its lanes'
byte addresses; it runs where addresses are chosen, so a format or layout that adds conflicts is seen before any hardware
run.

Read against the profiler, the model is exact on matrix loads and shared atomics. The total counter
(`l1tex__data_pipe_lsu_wavefronts_mem_shared`) runs a few percent above the sum of the per-operation counters
(`sm__sass_l1tex_data_pipe_lsu_wavefronts_mem_shared_op_{ldsm,ld,atom,st,ldgsts}`), growing with the shuffle count, so a
budget adds that remainder rather than modelling it. An `LDGSTS` copy counts twice its minimum (8 wavefronts a 512 bytes
written): on an asynchronous copy the count is the global lines the copy touches, not a bank conflict.

## Conflict-free by construction

1. EVERY SHARED BUFFER HAS AN ACCESS TABLE BEFORE CODE: each instruction that touches it (loads, matrix loads, atomics, a
   copy's stores) by lanes, addresses and banks. Its layout (pitch, swizzle) is chosen to satisfy all its readers and
   writers, and states the instruction shapes it is conflict-free for. A new access shape on an existing layout gets its
   own placement rule or layout, never an assumption. The table belongs to the kernel's spec.
2. WHEN THE DATA PICKS ADDRESSES, a producer's format carries conflict-freedom only where the composed consumer earns it:
   slots can be placed so each instruction's set is conflict-free (a slot's residue its row's bank group), but such a
   constraint enters a producer's output only after the consumer is timed with and without it, against the producer's
   cost and the pads it forces.
3. A PAD SITS WHERE A REAL ELEMENT WOULD: a free residue's row for a gather, a dummy row aligned to that residue for an
   add -- never a spare word that may share a bank with real traffic.
4. WAVEFRONTS ARE BUDGETED LIKE INSTRUCTIONS: a budget has a `wavefronts` line, the design's bytes over 128 a wavefront
   plus what the counter is known to add, read beside the profiled run's measured count. It is the floor of a card whose
   shared memory binds.
5. CONFLICTS ARE PRICED ACROSS DENSITIES: a data-dependent conflict rate moves with the distribution.
6. A store whose places the data picks stands only where Blake accepts it, its spec stating its table and cost.

## Reading a conflict

A bank conflict is time only when the line's sample share agrees: the wavefront census is read beside the per-line
samples, never alone. On a shared store or load, conflicts on the store side of a layout are hidden from every other
instrument by the load side's conflict-free `ldmatrix`; read the store side's wavefronts by source line. An image tile
pitch of an even count of lines put a warp's stores on tiles two apart that share banks; an odd count does not.
