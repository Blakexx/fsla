# The carry's planning launch (`csrc/fsla/src/carry_plan/carry_plan.cu`, `carry_plan.cuh`, `carry_plan_kernel.cuh`, `carry_plan_launch.cuh`)

THE MASK FORM IS THE PLANNING LAUNCH (RULED 2026-11-29; Blake: "if it turns out the best mask form is the one i am biased towards, just pick it", the
pick fired by the repriced rows): ONE LAUNCH A CALL, before the carry, runs the carve's search and writes the plan and the per-level range words; the
carry launches dependent on it (programmatic dependent launch), so the search is to hide behind the carry's prologue; the carry's supply consumes the
plan ([`../../architecture/hopper-carry.md`](../../architecture/hopper-carry.md#mask-pass)). This is that launch. Its device code is
`carry_plan_kernel.cuh` ([`carry_plan_kernel.md`](carry_plan_kernel.md)), its launch on the host `carry_plan_launch.cuh`, the op's host half (its checks,
the launch's facts from the call's shape, the launch) `carry_plan.cu`; what it writes and where is
[`../common/plan/carry_plan.md`](../common/plan/carry_plan.md). Hand CUDA: one cooperative grid of 512-thread CTAs, the search's table in shared
memory, the writers' rows staged in shared memory; no tensor core. The Python face is `fsla/ops/carry_plan.py` (`plan_carry`, `read_plan`).

STATUS: COMPILED for the hopper card, the SASS gate's rules held (no local memory; its declared findings
[`carry_plan_kernel.md`](carry_plan_kernel.md#sass)). RUN on an H100 (2026-11-29, at 42bd040e and ee4f83f2): `tests/unit/test_carry_plan.py`'s device
cases passed (in `//tests:unit_cuda`), the sanitizer lane's memcheck and synccheck of an experiment's launch passed, and its rows are stored
(`data:records/fsla/measure/lab/carry_plan.run/20261129T184120Z-011567-0540838d/output.json`); the narrow tiles' ORs and the writers from the items came after that run, their device rows
owed. The carry's op runs it and launches the carry dependent on it ([`../carry/carry.md`](../carry/carry.md)), reading the range words by the layout
`carry_plan_launch` returns; the prefill's call path does not reach it yet (`fsla.ops.prefill.prefill` refuses by name: the intra is not built).

## <a id="entry"></a>The entry

`fsla::carry_plan(masks, slots, widths, heads, tokens, inner, dv, writers, density, workspace)`: the masks present and each one's slot
(`row * 4 + level`: read head `g`'s row `g`, the write side's `G`; one mask a (head, level), a tied head's the write side's tensor), the levels' digits, each side's batch-heads (the read side's first; 1 to 8 read heads a write head), the tokens a
head, the state's storage-innermost level (0-based), the arm's channel share (8, 16, 32 or 64: the host's, `prefill_channel_share`,
[`../common/plan/prefill_launch.md`](../common/plan/prefill_launch.md#arm)), the writers (-1 the default) and the density (`uint8 [1 + G, D]`, read on the
device only). Each is checked by name: a mask is int32 `[B, H_w, ceil(T / 32), w]`, its batch-heads the write side's, fewer than 2^31 words; the workspace is
uint8, 16-byte aligned and at least `fsla::carry_plan_bytes(widths, masked, heads, tokens, device)` long, the layout's
([`../common/plan/carry_plan.md`](../common/plan/carry_plan.md#layout)); the card has a window. The launch's facts (`args_of`) are the call's shape's
alone: the host reads no density (R24), so the codes and the boxes are counted on a cell of whole densities, and the search's shared part is laid out
without the chunks' count (the chunks go in batches, [`carry_plan_kernel.md`](carry_plan_kernel.md#search)). `carry_plan_launch` is the same launch
returning the workspace's layout it wrote, so the carry's op reads the words by the planning launch's one derivation of it; the op `carry_plan` drops it.

## <a id="writers"></a>The writers

THE DEFAULT FOLLOWS THE ITEMS (`default_writers`): the fewest items a writer the card allows beside the search's CTA (`ceil(items / (SMs - 1))`), and
the fewest writers that hold that many (`ceil(items / it)`), so every SM no writer needs is left to the carry's CTAs. A writer holds its SM through the
search (its CTA must be resident before the carry's CTAs may enter, and a carry CTA takes a whole SM), so the writers' SMs are the ones the carry's
prologue cannot overlap the search on; more writers shorten the range words' tail after the search. THE TRADE, priced (the desk model's
`writers_tail`, `measure/floors/carry_model/desk.py`): an item a writer is about 1.3 us of tail (0.95 at 16 digits; [`carry_plan_kernel.md`](carry_plan_kernel.md#budget)), and what a free SM buys the
carry is its CTA's entry and prologue under the plan, 0.42 us of prologue on the H100 and an entry not measured apart. At the desk's cells a carry
of 128 CTAs a write head finds an SM for each of its CTAs only at three writers or fewer (43 items a writer at the design, some 55 us of tail), so no
writer count between the two ends buys the carry's entry for less than the tail it adds, and the default takes the fewer items; a call with few items (the design at 16K: 32) leaves
the carry most of the card by the same rule. The stored record measured the default and a quarter of the SMs
(`data:records/fsla/measure/lab/carry_plan.run/20261129T184120Z-011567-0540838d/output.json`).
