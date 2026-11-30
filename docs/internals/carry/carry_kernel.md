# `carry/carry_kernel.cuh` — the carry's device code

Mirrors `csrc/fsla/src/carry/carry_kernel.cuh`. THE CARRY'S SKELETON IN THE RULED FORM
([`KERNEL_STANDARDS.md` section 19](../../KERNEL_STANDARDS.md#s19)): the CTA of
[`../../architecture/hopper-carry.md`](../../architecture/hopper-carry.md#the-cta) -- two fold warpgroups, the readout's
warpgroup and the light supply's four warps -- composed through the carry's entry ([`carry_entry.md`](carry_entry.md)),
with every tenant at its size, every edge at its barrier and every component at its real signature; what the roles share is
[`carry_form.md`](carry_form.md), the supply [`carry_supply.md`](carry_supply.md), the folds [`carry_fold.md`](carry_fold.md), the readout
[`carry_read.md`](carry_read.md). EVERY COMPONENT IS BUILT at depth 2 and 64 channels, none run on a card. The labs run it
([`../../lab/carry_skeleton.md`](../../lab/carry_skeleton.md), [`../../lab/carry_supply.md`](../../lab/carry_supply.md),
[`../../lab/carry_fold.md`](../../lab/carry_fold.md), [`../../lab/carry_read.md`](../../lab/carry_read.md)).

- <a id="today"></a>WHAT THE CODE DOES TODAY (the design's account: [`hopper-carry.md`](../../architecture/hopper-carry.md#today)):
  - ITS CALLER IS THE CARRY'S OP (`fsla.ops.carry.carry`, [`carry.md`](carry.md)): the library's `carry_cta_kernel` around it, from a zero state;
    `fsla.ops.prefill.prefill` raises `KernelNotBuilt` (the intra is not built), and the labs define their own kernels around it (`carry_skeleton.cu`,
    `carry_supply.cu`, `carry_fold.cu`, `carry_read.cu`).
  - A CALL'S WINDOWS RUN TO THE END in the composed order below, every slot of every (tile, window) handed from the supply to its
    consumers and released, the image's two edges a window.
  - THE ARM: 64 channels (`kChannels`), so a value line and an image row are 128 bytes, the rows form of the step's operand
    ([`../common/atoms/tensor.md`](../common/atoms/tensor.md#rows)). Another channel share is not built.
- <a id="registers"></a>THE FOLD'S ACCUMULATORS ARE SET ASIDE FIRST (ruled 2026-11-25: "The fold's accumulator registers are set
  aside before anything else is written"): a fold thread's `FoldState` holds its four blocks of the box (`kFoldBlocks`, 64 leaves by 64
  channels a block, 32 accumulators a thread each) and its rows' den sums (two a block: [the den](../../architecture/hopper-carry.md#den)),
  136 registers, zeroed at entry and held live across every window (`hold`, `step_hold` on each), so every component is built against
  the 48 the fold's count leaves ([`carry_fold.md`](carry_fold.md#registers): 184). A readout thread's sums are one block of 64 readers' channels (32) and its den step's (4) ([`carry_read.md`](carry_read.md#registers)).
- <a id="fold"></a>`fold_role` ([`carry_fold.md`](carry_fold.md#role)): a window at a time, the image's edges and its publish, then its
  tiles' slots in order -- a slot's full barrier, its word, its steps ([`carry_fold.md`](carry_fold.md#steps)), its release (the fold's own empty barrier of the slot) --
  until the tile's last slot. The box's state is not stored at exit (NOT BUILT: [entry and exit](../../architecture/hopper-carry.md#entry-and-exit)).
- <a id="readout"></a>`read_role` ([`carry_read.md`](carry_read.md#role)): its form and line chosen once, a window at a time behind the
  image's edge, every read tile's slots in order -- its steps and its adds ([`carry_read.md`](carry_read.md#steps)) -- the image released after the last.
- <a id="the-cta"></a>`carry_cta<Bt, kDepth, Tr>(args, tracer)`, the CTA at depth `kDepth` (2 alone built): the fold rings' value lines and
  the den plane zeroed (`zero_values`: a step's rows past its slot's count are read times a zero coefficient, so they must hold a finite value,
  never what the memory held at launch; the den plane's columns past the den are its step's zeros), the prologue, then the entry's `roles` with a body that forms the CTA's place from
  the plan and runs the role's whole body in its own branch. A carry kernel is one CTA a (box, write batch-head),
  512 threads, `__launch_bounds__(512, 1)`.
- <a id="sass"></a>ITS SASS (the lab's build of `carry_cta`, sm_90a): no stack frame; a slot's wait is a spin each role loop wraps in a
  convergence region, declared by the lab (`LOOP_CONVERGENCE`).
- <a id="warpline"></a>ITS WARPLINE SETUP ([`../common/trace.md`](../common/trace.md)), the op's ([`carry.md`](carry.md#kernel)): the
  launch's edges, `trace::edge` at the kernel's start and end around this CTA, compiled in by the stamped variant alone (`FSLA_STAMPED`),
  none in the shipped build or the labs'; its rows' bind (`trace::bind` before the launch); its place in the clock gate's `STAMPED_KERNELS`
  (`bazel/clock_gate.py`); its row in the coverage table (`tools/coverage.json`: the static manifest `//:static_manifest`, the stamps
  `//:library_stamped`, the run manifests its perf-cell row `//measure/floors:carry.perf_run`; the stored sample and the floor owed, the
  floor with the work function as a `kernel_floor`). The part harnesses stamp their own CTA's edges (`measure/lab/carry_harness.cuh`).
