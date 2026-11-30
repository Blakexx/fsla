# The carry, its op (`csrc/fsla/src/carry/carry.cu`, `carry.cuh`)

THE CARRY OF A CALL, from a zero state: every pair whose write fell in a strictly earlier window than its read, the inter term of the prefill's
composition ([`../../architecture/hopper-carry.md`](../../architecture/hopper-carry.md)). This is its op: the host's checks, the planning
launch, and the carry's kernel launched dependent on it. The CTA it launches is [`carry_kernel.md`](carry_kernel.md)'s. The Python face is
`fsla/ops/carry.py` (`carry`).

- <a id="entry"></a>THE ENTRY (`carry`): the planning launch's masks and their slots (a slot is `row * 4 + level`, read head `g`'s row
  `g` and the write side's `G`, as [`../carry_plan/carry_plan.md`](../carry_plan/carry_plan.md) takes them), each side's rows and
  scales a level, the levels' widths, the values, the density, the state's storage-innermost level, the planning launch's workspace
  (zeroed, `carry_plan_bytes` long) and the outputs `num` fp32 `[B, T, H, 64]` and `den` fp32 `[B, T, H]`, zeroed by the caller: the carry
  ADDS into them. `fsla.ops.carry.carry` makes the workspace and the outputs before any launch, so nothing is queued between the planning
  launch and the carry (a fill between them would hold the carry's programmatic launch). The entry checks every operand and refuses every
  form the kernel does not build ([the refusals](#refusals)) BEFORE ANY LAUNCH, then runs the planning launch
  (`carry_plan::carry_plan_launch`, which returns the workspace's layout it wrote), then the carry: its arguments (`CarryArgs`,
  [`carry_entry.md`](carry_entry.md#args)) from the call's shape -- that layout, the windows `ceil(T / 1024)`, the heads, the box's leaves, channel
  share and slices the prefill launch function's host half's (`plan::prefill_launch_of`) -- its grid `(ctas_per_head, H_w, B)` (the box's leaves
  `min(prod_l w_l, 512)` at 64 channels, fixed by the shape, so the host launches every box the device's plan may lay out), its shared bytes `Smem<Bt>::bytes`, set
  once a build, `trace::bind` before the launch, and `launch_dependent` with programmatic serialization.
- <a id="kernel"></a>THE KERNEL (`carry_cta_kernel<Bt>`): `__launch_bounds__(512, 1)` around `carry_cta<Bt, 2>` with no component's tracer;
  its launch's two edges (`trace::edge`) are compiled in by the stamped variant alone (`--//:stamped`, `bazel/clock_gate.py`'s
  `STAMPED_KERNELS`). Its findings the library's SASS gate holds as declared (`csrc/fsla/BUILD.bazel`'s `_CARRY_KERNEL`): the folds'
  issue loops' branches (96: a slot's count exits and the uniform switch to an issue's block, [`carry_fold.md`](carry_fold.md#steps)) and
  the roles' loops' convergence regions (176), the part harnesses' own expectations.
- <a id="refusals"></a>THE REFUSALS, each by name before any launch: a depth other than 2 (the readout's inner and outer level); a value
  width other than 64 (the image's rows form: the channel share's other arms are owed, [the box axis](../../architecture/hopper-carry.md#d-v));
  a form whose fold tile may pass the fold's compiled forms (`carry_ruled_form(carry_leaf_budget(64)).fold_cap` against
  `kCarryFoldTileMost`, the one fact [`carry_fold.cuh`](carry_fold.md) asserts); a read level's 16-byte lines past 2^32 (the supply's
  32-bit places: a token's tile place, its scale's place and its value row, [`carry_supply.md`](carry_supply.md#rows)); a card whose window
  is not the kernel's 1,024 tokens; and every operand's shape, dtype, device and contiguity -- the rows tile-major, the scales head-major,
  the values raw bf16 ([`../../api.md`](../../api.md)). A state handed in or out is NOT BUILT: the op takes none, and its sums are a carry
  from a zero state.

THE OUTPUT LINE IS fp32 (ruled 2026-11-30, [`../../architecture/hopper-carry.md`](../../architecture/hopper-carry.md#output-line)).

STATUS: BUILT, NOT RUN (no H100 on this box): the library and its stamped variant compile with the carry under their SASS and clock gates;
its oracle tier is `tests/oracle/test_carry_vs_oracle.py` (the cells of its built form against the fp64 inter term, the others' refusals),
its perf-cell row `//measure/floors:carry.perf_run` (warpline's standard counters on carry-alt-k4-256x256-T65536) and its sanitizer row
`carry_call` (`tools/sanitize_oracle.py`, the oracle's whole-call cell), device rows for a GPU session.
