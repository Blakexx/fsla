# The prefill launch function (`csrc/fsla/src/common/plan/prefill_launch.h`)

The prefill's launch function is the host's half of the search split, the planning launch's search the device's ([`carry_plan.md`](carry_plan.md)). Which half reads what follows from two rulings (the owner, 2026-11-24: "switching uniformly to precomputed things defined for those patterns. Like switching to a part of the code that is meant for group size 4 fully for the whole
call" -- "We are just templating in the code instead of at the arm"; and "I almost think weights should be outside the masks? They need not be coupled, and are independent variables really" -- "It's also more clear what the contract is if the weights are their own variable vs hidden in the masks"): the densities are
the prefill call's own input beside the masks, `density [1 + G, D]` (rows `0 .. G - 1` the read heads, row `G` the write side; [`../../../api.md`](../../../api.md#density)), so THE HOST NEVER READS THEM. They are no fact of the prefill's descriptor; the planning launch's search reads them on the device once a call
([`carry_plan.md`](carry_plan.md)).

| half | function | input | called by | result |
|---|---|---|---|---|
| THE LAUNCH (the host's) | `prefill_launch(const PrefillDescriptor&)` (`prefill_launch.h`) | the descriptor: `d_v`, `levels`, `width_bits_1..4`, `stored_level_1..4`, `tokens`, `cc` | the host, right before the launch | `PrefillLaunch`: `levels`, `width_bits[l]`, `leaves`, `dv`, `slices`, `leaf_budget`, `cta_leaves`, `ctas_per_head`, `inner`, `window`, `windows` |

The launch is the prefill launch function ([`../../../architecture/hopper-carry.md#the-order-of-the-build`](../../../architecture/hopper-carry.md#the-order-of-the-build), step 1), written like [`decode_launch.md`](decode_launch.md)'s args half: from EXACT facts only
(a range aborts), reading `levels`, `width_bits_1..4` (through the per-level lookup of [`levels.md`](levels.md)), `tokens` and `cc`, and deciding nothing from data (R24: the op reads the descriptor and the masks, never a flag of the data). Every call of the contract has a launch. The prefill stays an OWED descriptor
([`../../hardware/registry.md#the-owed-folder`](../../hardware/registry.md#the-owed-folder)): no arm is declared here, and which launches have a built kernel is the arms' business. `plan_tool --kernel prefill ... --launch json` prints the launch ([`plan_tool.md`](plan_tool.md)).

## <a id="the-launch"></a>The launch

THE SEARCH SPLIT'S HOST HALF (RULED 2026-11-29; Blake: "\"Record the search split\" ok"): the host maps the descriptor to the arm, a CTA's leaves and the
grid; the box's shape across the levels and each side's tile are the device's, from the densities, once a call (the planning launch,
[`carry_plan.md`](carry_plan.md)). Levels are 0-based. `leaves` is the call's leaves a batch-head, the product of the levels' widths.

- <a id="arm"></a>THE ARM. `dv`, the CTA's channel share (the step's N), is `prefill_channel_share(d_v)`: the widest of 64, 32, 16 and 8 -- the shares the
  work function has a step's rates for ([`carry_work.md`](carry_work.md#rates)) -- that divides `d_v`, so a write head's channels are `slices = d_v / dv` whole
  slices and no channel is zeroed ([the value width](../../../architecture/hopper-carry.md#d-v)); a `d_v` no share divides (not a multiple of 8) has none, and
  its counts are 0. `leaf_budget` is the share's leaves a CTA, `carry_leaf_budget(dv)` (the two folds' accumulators over `dv`: 512 at 64, 1,024 at 32).
  NOT BUILT: THE MATCHER'S COMPARISON of the arms by the call's floor (`carry_call_floor`) over each arm's compiled facts in the registry (its register
  split, shared-memory footprint, least pipelining depth), infeasible shapes excluded: the carry has no arm yet, so the rule above stands in for it.
- THE GRID. `cta_leaves` is a CTA's box, the smaller of `leaf_budget` and `leaves` (`carry_box_leaves`); `ctas_per_head = leaves / cta_leaves`, a slice's.
  It does not depend on how the box falls across the levels: the device's search picks among box shapes of exactly `cta_leaves` leaves
  ([`carry_work.md`](carry_work.md#tile-rule)), so the host states it without the densities; `tests/unit/test_prefill_launch.py` checks it against the
  search's box (`plan_tool --carry-carve`) on every pattern of sparse and whole level-sides of small calls, at two shares.
- `inner` is the state's storage-innermost level, the declared level the descriptor's stored-level fact names at the last position (`level_stored_at`) (the state's order,
  [`levels.md`](levels.md)): the search holds it at 16 digits or its whole width.
- <a id="window"></a>THE WINDOW. `window` is what `prefill_window(descriptor)` derives from the device's facts, as the arm is: it calls `window_of_cc(cc)` (`levels.h`, [`levels.md`](levels.md), which both launch functions include, beside `kHopperCc` (900) and `kHopperWindow` (1024)), which gives 1024 at `kHopperCc` and 0 at any other `cc`, and a card with no window aborts. The planning launch's host half (`card_of(device).cc`) and the carry's code (`Bt::build.cc`) call the same rule. It is not a fact of the registry: the owner (2026-11-23): "why? shouldnt the matchers be mapping the hardware facts etc to the arm with the correct window. where else would we derive window". The device card (`fsla.ops.window.window_of`) takes it from the
  same function (`device_card_op`, `fsla_api.cpp`, over the card's compute capability). `windows = ceil(tokens / window)`.

## Worked cases (`cc` 900, `tokens` 65,536: window 1024, 64 windows)

THE LAUNCH (at `d_v` 64: a share of 64, 512 leaves a CTA): two levels of 256 digits are 65,536 leaves, a CTA of 512 and 128 CTAs a head; one level of 256 digits is 256 leaves and one CTA; one level of 16 digits is 16 leaves and one CTA (`tests/unit/test_prefill_launch.py`).

## What is NOT here

The segment plan is built ([`segments.md`](segments.md)). The workspace beyond the planning launch's part waits on the carry's kernel
([what a CTA makes](../../../architecture/hopper-carry.md#what-a-cta-makes)) and stays owed ([`../../../open-work.md`](../../../open-work.md) rows A-f and A-g). The workspace's part for the planning launch is built ([its layout](carry_plan.md#layout)). The density input reaches the prefill's kernels once they are built: the call carries it
(`fsla/engine/prefill_call.py`, [`../../engine/prefill_call.md`](../../engine/prefill_call.md)) and the planning launch is the one kernel that reads it. `fsla.ops.prefill` keeps refusing by name.
