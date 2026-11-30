# `common/atoms/tensor.cuh` — the hopper tensor step and a warpgroup's registers

Mirrors `csrc/fsla/src/common/atoms/tensor.cuh`, a concern of the baseline operations ([`../ops.md`](../ops.md)): one
PTX instruction of sm_90a each. A kernel that calls one compiles for sm_90a alone. The producer's projection calls
`step_k` ([`../../produce/produce.md#projection`](../../produce/produce.md#projection)); the rest are the carry's
([`../../../architecture/hopper-carry.md`](../../../architecture/hopper-carry.md)), built and not run on a device; the
forms are the lab's, measured there (carry_token, record `data:records/fsla/measure/lab/carry_token.run/20261123T072325Z-c059d2ad/output.json`), and the
lab's harness (`measure/lab/lab.cuh`) calls these atoms by its own names, so an instruction has one definition.

- <a id="operand"></a>`step_operand(a, lbo, sbo)`, `step_operand_lines(line, lbo, sbo)`: a step's shared-memory
  operand, unswizzled, as the instruction's 64-bit descriptor: the tile's first 16-byte line, and two offsets in
  lines. K-MAJOR (a line is one row's or column's K 0 to 7, a brick 8 such lines, its K 8 to 15 `lbo` lines on, the
  next brick `sbo` lines on) or M|N-MAJOR (a line is one K's 8 rows or columns, a brick's K 0 to 7 8 lines, its K 8
  to 15 `lbo` lines on, the next brick `sbo` lines on), as the step's form says.

- <a id="rows"></a>`step_operand_rows(a)`, `step_row_piece(row, piece)`: AN OPERAND OF 16 ROWS, each one K entry's 64
  values in a contiguous 128 bytes -- a token's value line as it lies in global memory -- read through the
  descriptor's 128-byte swizzle, under which a row's eight 16-byte pieces lie turned by the row's own address bits
  (piece `j` at `j ^ ((row >> 7) & 7)`). It is the layout an asynchronous copy fills cheaply: an instruction moves
  whole rows at both ends, in any order within a row (value_fetch, record `data:records/fsla/measure/lab/value_fetch.run/20261125T044026Z-f8441cd2/output.json`).
  THE OPERAND STARTS ON A 1,024-BYTE BOUNDARY: the descriptor's base offset is left zero, and the lab reads rows at
  a boundary only. The layout is read off the vendor's public library, and the lab holds it: A STEP COMPUTES FROM SUCH
  ROWS WHAT IT COMPUTES FROM BRICKS, in the same 27.6 cycles (step_swizzle, record `data:records/fsla/measure/lab/step_swizzle.run/20261125T053028Z-94b7a81d/output.json`).
  `step_group_piece(at, m)`: the same place in row `m` of an 8-row group, `at` the group's first row's piece: a row on an 8-row
  boundary has no turn of its own, so row `m`'s is `m`, an XOR and a displacement of `at` for a constant `m` (the carry's value
  lines, [`../../carry/carry_values.md`](../../carry/carry_values.md#copies)).

- <a id="edges"></a>`steps_fence()`, `steps_commit()`, `steps_wait<InFlight>()`, `step_hold(r)`: a group of steps is
  issued behind a fence (the registers the group reads are written before it), committed, and waited for; a register
  a step wrote is read only behind the wait, and `step_hold` states that dependence where the compiler cannot see it
  (an accumulator carried across a loop of groups).

- <a id="steps"></a>`step_n16(d, a, b, add)`: `wgmma` m64n16k16, bf16 by bf16 into fp32, both operands K-major shared
  memory: `d` += A [64 x 16] B [16 x 16], or with `add` false `d` = A B, an accumulator's first step, which needs no
  register cleared. `step_n16_rows(d, a, b, add)`: the same step with A M|N-major (rows, or bricks) and B K-major.
  `step_n64(d0, d1, d2, d3, a, b, add)`: m64n64k16 with both operands M|N-major, its accumulator
  four 16-column sets end to end (set `s` is columns `16 s` on: the registers a 16-column step of that set writes).

- <a id="step-k"></a>`step_k<N>(d, a, b, add)`: `wgmma` m64nNk16, bf16 by bf16 into fp32, both operands K-major shared
  memory, `N` 16, 32 or 64 (no step is wider than 64 columns, [CONSTITUTION R25](../../../CONSTITUTION.md#r25)), `d`
  the step's `N / 2` registers a thread: the producer's projection, a wider width class laid out as 64-column steps on
  one A ([`../../produce/produce.md#projection`](../../produce/produce.md#projection)).

- <a id="register-a"></a>`step_ra_rows(d, a, b, add)`: `wgmma` m64n64k16 with A FROM THE WARPGROUP'S REGISTERS, a thread's 8 bf16 as 4 words in
  an accumulator's layout (word 0 row `g` columns `2 t`, `2 t + 1`; word 1 row `g + 8`; words 2 and 3 the same 8 columns on), and B M|N-major
  rows (`step_operand_rows`): the carry's fold, its coefficients A and a slot's value rows B
  ([`../../carry/carry_fold.md`](../../carry/carry_fold.md#steps)), and its readout, the readers' coefficients A and the image's rows B
  ([`../../carry/carry_read.md`](../../carry/carry_read.md#steps)). `step_ra_n8(d, a, b, add)`: m64n8k16, A the same, B K-major (`step_operand`):
  the readout's den step on the den plane ([`../../carry/carry_read.md`](../../carry/carry_read.md#steps)). The register-A step at 64 columns is measured in `data:records/fsla/measure/lab/wgmma_selfpipe.run/20261129T151729Z-499682-5159e5ae/output.json`.

- <a id="registers"></a>`registers_down<Count>()`, `registers_up<Count>()`: `setmaxnreg`, a warpgroup's registers a
  thread, 24 to 256 in eights; a raise waits for registers another warpgroup of the CTA released. Honoured only in a
  kernel whose `__launch_bounds__` give the count at entry, each role's whole body in its own branch
  (`data:records/fsla/measure/lab/reg_trade.run/20261111T044002Z-68cff01d/output.json`).

- <a id="k-rows"></a>`step_operand_k128(a)`: A K-MAJOR OPERAND THROUGH THE 128-BYTE SWIZZLE, the form a tensor copy of
  128-byte lines swizzled ([`copy.md`](copy.md#stage-box)) lands: each row (an A's M, a B's N) its 64 K values in 128
  bytes, 8 rows an atom of 1,024 bytes (the descriptor's stride, 64 lines), the K offset unused under the swizzle (1),
  layout type 1 at bit 62; a step's K slice is the atom's address plus 32 bytes a k16 step. It is what lets the projection's operands be staged by one thread's tensor copy
  ([`projection_tile`](../../../lab/projection_tile.md)) where one warp's `cp.async` binds at ~9 bytes a cycle an SM
  (tma_box, record `data:records/fsla/measure/lab/tma_box.run/20261128T034956Z-802475-98afad64/output.json`).
