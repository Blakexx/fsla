# The prefill launch function (`csrc/fsla/src/common/plan/prefill_launch.h`, `cta_carve.h`)

The prefill's launch function has TWO HALVES. Which half is called by whom follows from two rulings (the owner, 2026-11-24: "switching uniformly to precomputed things defined for those patterns. Like switching to a part of the code that is meant for group size 4 fully for the whole
call" -- "We are just templating in the code instead of at the arm"; and "I almost think weights should be outside the masks? They need not be coupled, and are independent variables really" -- "It's also more clear what the contract is if the weights are their own variable vs hidden in the masks"): the densities are
the prefill call's own input beside the masks, `density [2, D]` (row 0 the read side, row 1 the write side; [`../../../api.md`](../../../api.md)), so THE HOST NEVER READS THEM. They are no fact of the prefill's descriptor, and the kernels derive the groups and the carve from them with the one rule
this library states.

| half | function | input | called by | result |
|---|---|---|---|---|
| THE LAUNCH (the host's) | `prefill_launch(const PrefillDescriptor&)` (`prefill_launch.h`) | the descriptor: `d_v`, `levels`, `width_bits_1..4`, `stored_level_1..4`, `tokens`, `cc` | the host, right before the launch | `PrefillLaunch`: `levels`, `width_bits[l]`, `leaves`, `dv`, `slices`, `leaf_budget`, `cta_leaves`, `ctas_per_head`, `inner`, `window`, `windows` |
| THE CARVE (the leaf-group form's: the carry's skeleton and the mask-preparation pass read it; the ruled carve is the planning launch's search, [`carry_plan.md`](carry_plan.md)) | `prefill_carve<Policy>(levels, width_bits, write_density, read_density, read_heads)` (`cta_carve.h`, [`cta_carve.md`](cta_carve.md)) | the widths, the write side's densities and each read head's alone | the kernels of the prefill (the same function, annotated for the device: [the mask-preparation pass's](../../mask_prepare/mask_prepare.md#the-kernel) kernel and [the carry's](../../carry/carry_groups.md#carve) device code call it) and `plan_tool --cta-carve` | `PrefillCarve`: the groups, `carve_bits`, `cta_leaves`, `split_level`, `folds`, `fold_bits`, `fold_leaves`, `fold_set_leaves`, `fold_sets`, `read_set_leaves`, `read_sets`, `unit_ctas` |

The launch is the first half of the prefill launch function ([`../../../architecture/hopper-carry.md#the-order-of-the-build`](../../../architecture/hopper-carry.md#the-order-of-the-build), step 1), written like [`decode_launch.md`](decode_launch.md)'s args half: from EXACT facts only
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
- <a id="window"></a>THE WINDOW. `window` is what `prefill_window(descriptor)` derives from the device's facts, as the arm is: it calls `window_of_cc(cc)` (`levels.h`, [`levels.md`](levels.md), which both launch functions include, beside `kHopperCc` (900) and `kHopperWindow` (1024)), which gives 1024 at `kHopperCc` and 0 at any other `cc`, and a card with no window aborts. The mask-preparation pass's host half (`card_of(device).cc`) and its kernel (`Bt::build.cc`) call the same rule. It is not a fact of the registry: the owner (2026-11-23): "why? shouldnt the matchers be mapping the hardware facts etc to the arm with the correct window. where else would we derive window". The device card (`fsla.ops.window.window_of`) takes it from the
  same function (`device_card_op`, `fsla_api.cpp`, over the card's compute capability). `windows = ceil(tokens / window)`.

## <a id="the-carve"></a>The carve

A side's DENSITY on a level is the share of the level's digits a token of that side is live on, in 256ths (the owner, 2026-11-24: "each weight is like the sparsity of that level on its own, and we have an indepence assumption of sparsity between levels, and with that we derive everything else"):
256 where the side walks the level whole, 1 where it walks it by its lists, a measured sparsity in between. The carve takes the densities as the call's input states them (the integer form in 256ths is the kernels' rule), and clamps one outside 1..256 into the range: the carve is total. The call's own form is a `torch.uint8` byte `b`, the share `(b + 1) / 256` (255 every digit live; [`api.md`](../../../api.md) section 2.6), which the kernels read as the integer `b + 1` in 256ths: every byte is a valid density, so the rule needs no clamp, no rounding and no NaN case.

- <a id="groups"></a>R1, THE GROUPS (`prefill_group_bits`, `cta_carve.h`; the owner: "the rule is just grouping, where by default dense level digits are always grouped, and sparse level digits are not ... carry doesn't read the metadata, it just reads
  group size per legel"; "Group size should be like 1,4,16,32,64,128,256 right? ... it's basically multiply the sparsity by the actual level digits and round that to our allows range"). One rule for both sides. The ALLOWED group
  sizes are every power of two from 1 to 256 digits (a size is its log2, `kGroupSizes` of them; 8 and 2 by the owner's later words, "just add 8 to the list" and "You can add 2 as a group size too"), those no larger than the level's width, so a level's own size is always one. A side's group on a level is the allowed size nearest to `density * width / 256` digits, a tie to the smaller
  size, compared exactly in integers (the distance of a size `a` is `|a * 256 - density * width|`). A WHOLE LEVEL-SIDE IS THE ONE WHOSE GROUP IS THE LEVEL'S SIZE, and no kernel asks anything else (the owner: "use the group size equals level as the check, and that check is all you need in carry"); a density of the whole (256, the byte 255) gives exactly the level. On a level of 256 digits, density to group: 1 to 1, 2 to 2, 3 to 2, 4 to 4, 6 to 4, 7 to 8, 12 to 8, 13 to 16, 24 to 16, 25 to 32, 48 to 32, 49 to 64, 96 to 64,
  97 to 128, 192 to 128, 193 to 256, 256 to 256. The groups are per call ("per window is not possible to implement efficiently from what we found"), and "the producer can be improved to choose them better without any
  carry changes": the kernel reads the groups: the mask-preparation pass derives the call's carve on the device, from the levels' widths and the densities, and prepares each level-side at the group the carve gives it (a set's least, R2, included). A group and a CTA's carve size on a level nest, and a group may be the larger ("the more important thing is the multiple rule, which we can guarantee via padding").
- R2, THE CTA'S CARVE ([`cta_carve.md`](cta_carve.md)): `carve_bits[l]` from the two sides' sizes, each doubling to the level that saves the most fetches, the CTA's `cta_leaves` the product of the carve sizes (at most 512, the call's leaves where fewer).
- R3, THE FOLDS' SPLIT (CONSTITUTION R20, the owner, 2026-11-23: "take any write sparse level first, otherwise write dense"). `split_level` is the first level (lowest index) whose write group is smaller than its width and whose
  carve size is at least 2 digits; where there is none, the first level whose carve size is at least 2; -1 where the CTA's carve is one leaf. `folds` is 2 with a split level, else 1; `fold_bits[l]` is `carve_bits[l]`, less 1 on the
  split level; `fold_leaves = cta_leaves / folds`.
- R4, THE SIDES' SETS. THE WRITE SIDE of a fold: `fold_set_leaves` is the product over levels of `2^min(write_group_bits[l], fold_bits[l])`, the leaves a token is expanded over at once, and `fold_sets = fold_leaves / fold_set_leaves`, the
  separate sets of tokens a fold holds. A READ HEAD over the whole carve (readout does not partition): `read_set_leaves[h]` is the product of `2^min(read_group_bits[h][l], carve_bits[l])`, `read_sets[h] = cta_leaves / read_set_leaves[h]`. <a id="least"></a>A SET IS AT LEAST 16 LEAVES where its box holds as many (the owner: "perhaps we should have a minimum leaf group size, such as 16"): the narrowest tensor step the tree's kernels run is 16 leaves wide (the instruction has a narrower shape; 16 is the tree's, on any card), so a smaller set would run its steps with idle columns and pay a set's own work for them. A level's size is the group its density gives (R1, `prefill_group_bits`; `plan_tool` prints it as `write_size_bits` and `read_size_bits`); where a party's set (the write side's, a read head's) would be under 16 leaves, the group of that party's OWN densest level that has room in the box -- the fold for the write side, the carve for a read head -- is doubled, and again, until the set is 16 leaves or no level has room (`carve_least_sets`). A read head's is its own densest level, by its own densities, and not the level the heads together are densest on: that one order is the schedule's, the state's image's and the leaf groups' ([`cta_carve.md`](cta_carve.md#loop-order)), and the raise does not take it. The groups a kernel reads are those, `write_group_bits[l]` and `read_group_bits[h][l]`. THE MASK-PREPARATION PASS PREPARES A LEVEL-SIDE AT ITS GROUP, RAISED OR NOT: it derives the whole carve, for which its op takes every level's width, so a reader loads one word a level a set whatever was raised ([`../../mask_prepare/mask_prepare.md`](../../mask_prepare/mask_prepare.md#the-kernel)). The owner, on the two costs of that, a wider op and a carve a CTA of the pass: "or we can just widen the op adn its python call. isnt the op already like ~2 cycles per token which is almost nothign of our work?"
- R5, THE UNITS. `unit_ctas` is the product of `2^max(0, write_group_bits[l] - carve_bits[l])`, the CTAs inside one combination of write groups, which see one token schedule and are taken together ([the schedule](cta_carve.md#schedule))
  ([`../../../architecture/hopper-carry.md`](../../../architecture/hopper-carry.md#what-a-cta-makes)). The units a head, `units_per_head = ctas_per_head / unit_ctas`, join the carve with the launch's count: the carve does not state it, and `plan_tool --cta-carve` prints it.

## Worked cases (`cc` 900, `tokens` 65,536: window 1024, 64 windows)

THE LAUNCH (at `d_v` 64: a share of 64, 512 leaves a CTA): two levels of 256 digits are 65,536 leaves, a CTA of 512 and 128 CTAs a head; one level of 256 digits is 256 leaves and one CTA; one level of 16 digits is 16 leaves and one CTA (`tests/unit/test_prefill_launch.py`).

THE CARVE: a level is `write density / read density`; widths 256 digits unless stated; carve sizes, then the groups written write / read. The CTAs a head are the launch's.

| levels | carve | groups (write / read) | split | fold | fold set leaves x sets | read set leaves x sets | CTAs, unit CTAs, units |
|---|---|---|---|---|---|---|---|
| A 5 / 256, B 256 / 1 | 32 x 16 | 4, 256 / 256, 1 | 0 | 16 x 16 | 64 x 4 | 32 x 16 | 128, 16, 8 |
| A 1 / 256, B 256 / 1 | 32 x 16 | 1, 256 / 256, 1 | 0 | 16 x 16 | 16 x 16 | 32 x 16 | 128, 16, 8 |
| A 256 / 1, B 1 / 256 | 16 x 32 | 256, 1 / 1, 256 | 1 | 16 x 16 | 16 x 16 | 32 x 16 | 128, 16, 8 |
| A, B 256 / 256 | 32 x 16 | 256, 256 / 256, 256 | 0 | 16 x 16 | 256 x 1 | 512 x 1 | 128, 128, 1 |
| A 5 / 256, B 256 / 1, C 256 / 256 | 4 x 1 x 128 | 4, 256, 256 / 256, 1, 256 | 0 | 2 x 1 x 128 | 256 x 1 | 512 x 1 | 32768, 512, 64 |
| one level, 5 / 256 | 256 | 4 / 256 | 0 | 128 | 4 x 32 | 256 x 1 | 1, 1, 1 |

A 256 / 1 against B 1 / 256: each side needs one level and has as much left, so the savings tie and the level the read side needs (B) takes the first doubling and the ninth, 16 x 32. With C whole on both sides, both sides save on C: it takes eight doublings and A, which the read side needs, the ninth. A density of 0 or 300 is clamped to 1 or 256: the carve of densities 0 and 300 is the carve of 1 and 256. `tests/unit/test_prefill_carve.py` holds these and the
other cases (a density of 128, four levels, two levels of 16 digits, one level of 16), every field against the tool's answer.

## What is NOT here

The segment plan is built ([`segments.md`](segments.md)). The workspace beyond the prepared masks waits on the carry's kernel
([what a CTA makes](../../../architecture/hopper-carry.md#what-a-cta-makes)) and stays owed ([`../../../open-work.md`](../../../open-work.md) rows A-f and A-g). The workspace's part for the prepared masks is built ([the prepared masks' layout](mask_prepare_layout.md)). The density input reaches the prefill's kernels once they are built: the call carries it
(`fsla/engine/prefill_call.py`, [`../../engine/prefill_call.md`](../../engine/prefill_call.md)) and the mask-preparation pass is the one kernel that reads it. `fsla.ops.prefill` keeps refusing by name.
