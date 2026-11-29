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
[`carry_plan_kernel.md`](carry_plan_kernel.md#sass)). NOT RUN on a card: `tests/unit/test_carry_plan.py`'s device cases (the record against the host's
search, every range word against the masks' ORs, the flag words left zero, a second call the same, the refusals) and the lab's rows
([`../../lab/carry_plan.md`](../../lab/carry_plan.md)) are owed to an H100. The carry it precedes is not built
([`../carry/carry_entry.md`](../carry/carry_entry.md): its entry, with a stub body); nothing in the library's call path launches it yet
(`fsla.ops.prefill.prefill` refuses by name).

## <a id="entry"></a>The entry

`fsla::carry_plan(masks, slots, widths, heads, tokens, inner, dv, writers, density, workspace)`: the masks present and each one's slot
(`side * 4 + level`, the read side first), the levels' digits, each side's batch-heads (the read side's first; 1 to 8 read heads a write head), the tokens a
head, the state's storage-innermost level (0-based), the arm's channel share (8, 16, 32 or 64: the host's, `prefill_channel_share`,
[`../common/plan/prefill_launch.md`](../common/plan/prefill_launch.md#arm)), the writers (-1 the default) and the density (`uint8 [2, D]`, read on the
device only). Each is checked by name: a mask is int32 `[B, H, ceil(T / 32), w]`, its batch-heads its side's, fewer than 2^31 words; the workspace is
uint8, 16-byte aligned and at least `fsla::carry_plan_bytes(widths, masked, heads, tokens, device)` long, the layout's
([`../common/plan/carry_plan.md`](../common/plan/carry_plan.md#layout)); the card has a window. The launch's facts (`args_of`) are the call's shape's
alone: the host reads no density (R24), so the codes and the boxes are counted on a cell of whole densities, and the search's shared part is laid out
without the chunks' count (the chunks go in batches, [`carry_plan_kernel.md`](carry_plan_kernel.md#search)).

## <a id="writers"></a>The writers

THE DEFAULT IS A QUARTER OF THE CARD'S SMs (`default_writers`), capped by the items and by the SMs but the search's: a writer holds its SM through the
search (its CTA must be resident before the carry's CTAs may enter, and a carry CTA takes a whole SM), so the writers' SMs are the ones the carry's
prologue cannot overlap the search on. More writers shorten the range words' tail after the search; fewer leave more SMs to the carry's CTAs. The trade
is a FREE AXIS, priced in [`carry_plan_kernel.md`](carry_plan_kernel.md#budget) and measured at two points by the lab
([`../../lab/carry_plan.md`](../../lab/carry_plan.md)).
