# Decode's launch function (`csrc/fsla/src/common/plan/decode_launch.h`)

`decode_launch(const DecodeDescriptor&)` returns `{DecodeArm arm; DecodeArgs args; DecodeLayout layout;}`: the arm to launch, the arguments to launch it with and the layout the step's
parameters carry. The three parts are composed from three functions and stay structurally separate:

- `decode_reach(const DecodeDescriptor&)` is the ARM half, a decision tree in the rule language ([`rules.md`](rules.md)): `cc` 900, then ladders on the value width and `levels`
  and an exact fork on `group`, so it is evaluable and exact over the contract's RANGES ([`rules.md#exact`](rules.md#exact)): the arms the descriptor can reach, and `gap` when
  some point of it reaches no arm. `decode_arm(const DecodeDescriptor&)` is the arm of a point, the same walk: over a point exactly one leaf (compile-time facts in `rules.h`). The
  Hopper build (`cc` 900) serves a call's `d_v` with the narrowest arm that holds it (`kDecodeArmWidths`, 32 and 64: `d_v` 1 to 32 reach the 32 arm, 33 to 64 the 64 arm), one to four
  `levels` and `group` an exact member of `kDecodeGroups` (1, 2, 4, 8): thirty-two arms (`kMaxDecodeArms` bounds them). `arms_gen` ([`arms_gen.md`](arms_gen.md)) walks it over
  every context of the contract to collect the arms and to fail the build on a gap.
- `decode_args(const DecodeDescriptor&, const DecodeArm&)` is the ARGS half, computed from EXACT values only and never evaluated over a range (a range aborts): the compute
  capability of the build to launch, the CTA's threads (`decode_threads(regs_per_sm)`, the register file over `kDecodeRegsPerThread`: `decode_args` calls it on the device's register
  file and `decode.cuh`'s `DecodePlan<B>::kThreads` on the build's, and the launch refuses a descriptor whose threads differ from the compiled plan's, [`../../decode/decode.md#decode-threads`](../../decode/decode.md#decode-threads)),
  the padding of the call's `d_v` to the arm's (`arm.d_v - d_v`: the value width is a contract range and the arm holds it, so the padding is the launch function's, not a second law
  beside it), the device's SMs, and what the call states of its levels: each level's width (`widths`, `1 << width_bits_k` for a level the call has, 0 beyond its `levels`), its offset into
  the flattened per-level rows (`row_offsets`, the prefix sums of the widths) and `stored`, the state's level order: `stored[k]` is the declared level (0-based) the state stores at
  position `k` from the outermost, from the call's `stored_level_k` facts (`level_stored_at`, `levels.h`).
- `decode_layout(const DecodeArm&, const DecodeArgs&)` is the LAYOUT half: the `leaves` a write head's state holds (the product of the widths), its `atoms` (the leaves over the
  16-leaf page granule) and `total_rows`, the digits of every level together. `decode.cu`'s entry checks the state's extents against it.
- `decode_order_lawful(launch)` is whether the stored levels are a permutation of the call's levels, the one order a state may hold; the entry refuses a descriptor whose are not.
  `decode_args_reflect` is the check that a launch's arguments are the descriptor's own.
- `decode_leaf_lanes(d_v)` and `decode_lane_groups(d_v)` are a leaf's lanes (eight channels a lane) and the leaves a warp
  holds at once: the one count the step's components (`Step::kLanes`, `kGroups`) and the grid read.
- `decode_grid(arm, args, bh_w, atoms, forced)` is THE STEP'S GRID AND VISITS, computed here right before the launch (`docs/specs/interface/descriptors.md``): `visits` CTAs a write head (the wave's SMs over `B H_w`, at least 1 and at most one for every position's atoms a visit's warps hold at once, its warps times the arm's `256 / d_v` lane groups, of a head's `atoms`) on one wave of the declared residency, `min(sms, B H_w x visits)` CTAs, or a gate's forced count ([`../../decode/decode.md#the-split-policy`](../../decode/decode.md#the-split-policy)).

EVERY CONTEXT OF DECODE'S CONTRACT IS A DECODE STEP, so the matcher tests no call kind. THERE IS NO DECODE PLAN. The op takes its data (`op(data...)`) and builds the descriptor itself:
the descriptor is every device fact and every call fact, immutable and hashable, and everything derived from those facts (the widths and offsets above, the arm, the threads, the layout) is
computed by this one launch function right before the launch and never stored. The level widths, the state's level order and the group are CALL FACTS because the caller's declaration and
the constructed state decide them (`fsla.ops.produce._decode_descriptor` states them: a width as its log2 -- a level's width is a power of two, `fsla/_state.py`'s `StateFormat` -- and the
`stored_level_k` of the state's `format.order`); a fact the contract does not hold is refused when the descriptor is made, naming the fact ([`../../hardware/registry.md`](../../hardware/registry.md#parts)).
The state plane's leaf order is the call's `stored_level_k`, never solved here; the readout's `eps` is data.

THE DESCRIPTOR IS READ HERE ONLY. `decode::Facts` (`DecodeDescriptor`) is generated from the device table and decode's schema with private members; `Reader`, its only friend, is the
accessor of the functions of `common/plan/` ([`planner.md#the-reader`](planner.md#the-reader)). A launcher or a kernel holds a `DecodeLaunch`, never a raw fact.

`decode.cu`'s `fsla_decode_forward` takes the descriptor's words (and the readout's `eps` and a gate's `ctas`), has the planner check them against the contract and this device, and launches
the arm `decode_launch` names with its arguments and layout. A call outside a narrowed contract is refused by name at that check ([`planner.md`](planner.md)), before any launch; the compiled
arms (`arm_switch<DecodeArmSet>`) are by construction exactly the arms the build's contract reaches, so the launch finds the arm the rules named, and its refusal of an arm the build did
not compile is the backstop for a rule that names one the contract does not reach.
