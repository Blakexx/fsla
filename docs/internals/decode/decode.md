# `csrc/fsla/src/decode/decode.cuh` + `csrc/fsla/src/decode/decode.cu` — the `T = 1` decode step

The decode step is ONE kernel a call. This page covers the two source files that make it, because they are one
component: the header carries the plan and the parameter block, `decode_kernel.cuh` the step's device code -- its
components and `Step::run`, the composition ([`decode_kernel.md#run`](decode_kernel.md#run)) -- and the `.cu` the kernel
around `Step::run` (the launch's two edges), its dispatch and its host entry. The host-facing declarations are [`decode_api.md`](decode_api.md); the step's host order and its scratch are
[`../engine/decode_step.md`](../engine/decode_step.md); the launch function that makes the arm and the arguments is
[`../common/plan/decode_launch.md`](../common/plan/decode_launch.md); the floor and the layout answer are
[the floor page](decode_floor.md).

Symbols used throughout: `B` the sequences; `H_w` the write heads of a sequence and `H` its query heads, `G = H / H_w`
the query heads reading each write head; `D` the levels (`1 <= D <= 4`); `B_l` level `l`'s width; `N` the leaves of a
write head (the product of the `B_l`); an **atom** is 16 leaves, the state's page granule; `d_v` the value width,
`DV` the arm's (the 32-channel group above it) and `cols = DV + 1`; `ctas` the step's resident grid.

## <a id="build-order"></a>What is built, and what is not

The step is built at `G` 1, 2 and 4: the visits and the work queue, the PROLOGUE (the stage, the lists, the terms), the
WALK (update first, then read, a ring a warp over the touched pages, one load of a leaf for the `G` heads of the read
union) and the FINISH. At `G = 8` the arms compile the same prologue and finish and a stub walk that walks nothing, and
the entry refuses such a call by name: the walk's `G` accumulators and its own state pass a lane's 128 registers
([`decode_kernel.md#registers`](decode_kernel.md#registers)), so its register shape is the owner's to choose.

| component | state | lands |
|---|---|---|
| the surface: `fsla.decode_step(routes, values, state, *, decay)`, a decay refused by name, the constructed state, the contract (`group`, `stored_level_k`, `l2_fetch_grain`) | built | step 1 |
| the arms: `(d_v, levels, group)`, 32 of them | built | step 1 |
| the visits: a CTA takes a visit (a write head) by the queue's cursor until none is left, `visits` CTAs a head | built ([the queue](#queue)) | steps 2, 3 |
| the finish: a visit's `G (DV + 1)` sums into `yacc`, the head's last visit its `G` outputs | built ([the finish](#queue-finish)) | steps 2, 3 |
| the prologue: the write side's and the `G` read heads' digits staged and balloted, the read union | built ([the stage](decode_kernel.md#stage)) | step 3 |
| the lists and the term table: the touched set as exact mixed radix over the state's level order | built ([the lists](decode_kernel.md#lists), [the terms](decode_kernel.md#terms)) | step 3 |
| the walk at `G = 1`: update first, then read, a ring a warp over the touched pages | built ([the walk](decode_kernel.md#walk)) | step 3 |
| the walk at `G` 2 and 4: each claimed atom loads the OR of its heads' own masks, `G` accumulators and outputs; grouped oracle cells | built ([resolve](decode_kernel.md#resolve)) | step 7 |
| the walk at `G = 8` | a stub (the host refuses): its register shape is owed ([`decode_kernel.md#registers`](decode_kernel.md#registers)) | step 7 |

The step's design is the decode design's, in the ruled forms: the state's order is the state's level order
([`../state.md#level-order`](../state.md#level-order)); the step takes no masks (it ballots its own digits); `G` is
compiled in `{1, 2, 4, 8}`; the values are raw bf16; the read union is the first form; the split is exact mixed radix.

## <a id="arms"></a>The arms

One kernel a call, `decode_step_kernel<Build, D_V, LEVELS, GROUP>` (the arm key's names, `DV`, `D` and `G` below): `DV` in `{32, 64}` (the narrowest arm that holds the
call's `d_v`; the seam pads the rest), `D` in `1..4` and `G` in `{1, 2, 4, 8}` — 32 arms. No arm decays: every v1 call refuses a decay ([`docs/specs/interface/op.md`](../../specs/interface/decay.md)), the step by name in its fast-fail ([`../engine/decode_step.md`](../engine/decode_step.md)).
`G` is a compiled axis because it is the register shape a lane's accumulators take (`docs/rules/kernels/axis-law.md``). The list is
data (`arms.bzl`'s key, the generated selection header): a build compiles the arms its contract reaches, and a
narrowed contract (`--//:contract`) compiles fewer ([`../common/plan/arms_gen.md`](../common/plan/arms_gen.md)). A
binary built under one is not shippable.

## <a id="max-levels"></a><a id="kmaxlevels-2"></a><a id="kmaxlevels"></a>`kMaxLevels`

`1 <= D <= 4`. The bound has ONE definition, `kDecodeMaxLevels` in the planner's launch header
(`csrc/fsla/src/common/plan/decode_launch.h`), and `decode.cuh`'s `kMaxLevels` reads it: the launch function's per-level
arrays and the parameter block's are the same size by construction. The contract's width facts (`width_bits_1` ..
`width_bits_4`) and its level-order facts (`stored_level_1` .. `stored_level_4`) name the same levels, which
`tests/unit/test_planner.py` ties to the constant.

## <a id="decode-threads"></a><a id="declared-residency"></a>The plan's threads, and the declared residency

The step launches ONE CTA an SM of the threads the card's registers hold at `kDecodeRegsPerThread` (128) each
(`plan::decode_threads`, the one function the launch and the compiled plan share): `DecodePlan<B>::kThreads`, 512 (16 warps)
on the 64K-register card. The launch refuses a descriptor whose threads differ from the compiled plan's. The residency is
declared, not discovered: the kernel's own launch bound is one CTA an SM.

## <a id="the-split-policy"></a>The grid

The grid is the launch function's (`plan::decode_grid`, right before the launch): each write head is VISITED by `visits`
CTAs -- the wave's SMs over `B H_w`, at least one and at most one for every position's atoms a visit's warps hold at
once (its warps times the arm's lane groups: 64 atoms at `DV` 64, 128 at 32) of a head's atoms -- on ONE WAVE of the declared residency, `min(sms, B H_w x visits)` CTAs; a
gate's forced count (`ctas >= 1`) replaces the wave and `-1` leaves it. At a small `B H_w` many CTAs share one head's
positions; at a large one each head is one visit and a CTA takes heads by the cursor, so a count that does not divide
`B H_w` leaves no CTA idle while a head waits.

## <a id="decodeparams"></a>`DecodeParams` — the operands, as addresses

The parameter block holds every pointer and extent a step needs and copies nothing: the read side's u8 rows over the `H` query
heads and the write side's over the `H_w` write heads, as the producer left them, tile-major (a level's `Span` is its base and a
sequence's and a head's strides, a digit `d` at its block `d / 16` 1 KB on and `d % 16` into the token's line of tile 0; a value's
and a scale's `Span` a `[B, 1, heads, w]` view's base and strides); their fp32 row maxima; the raw bf16 value `[B, 1, H_w, d_v]`; the state's plane
`[B H_w, atoms, page bytes]`, its pages in the state's level order; the output `y [B H, d_v]` bf16; the sums `yacc [B H, DV + 1]`
fp32 and the work queue; the per-level widths, row offsets and stored levels (`stored[k]` is the declared level at
storage position `k`, outermost first: the state's own order); the grid's `ctas` and `visits`; and two DIVISORS made on
the host, `B H_w`'s and `H_w`'s (a `Divisor`: `n / d` as `(umulhi(n, m) >> s) + n x one`, Granlund and Montgomery's
round-up multiplier, exact for every `n < 2^31`), which split a ticket into its write head, sequence and head with no
device division. Nothing is derived on the device that the launch function states.

<a id="offsets"></a>THE STEP ADDRESSES IN 32 BITS: a `Span`'s strides are `int32`, and a page is numbered `head x atoms +
atom` in 32 bits, so an element's address is one 32-by-32 wide multiply and never a 64-bit product. The entry states the
bound and refuses past it: an operand view's strides non-negative with its farthest element, `(B - 1) s_b + (heads - 1) s_h
+ (w - 1) s_w`, under `2^31` elements; the state's `B H_w x atoms` pages and the sums' `B H (DV + 1)` elements under
`2^31`. The pages' bound is past any card's memory (`2^31` pages of 1,616 bytes or more); the rows' binds first, at `B H`
of `2^23` query heads with 256-wide levels (a 2 GiB row of a level), inside the contract's `batch_heads`, and is refused by
name.

## <a id="queue-buffers"></a><a id="queue"></a>The work queue

A step is `B H_w x visits` visits. The queue is `[3 B H_w + 2]` int32 of the sequence's scratch: per write head its CLAIMED
word (the takes of its positions), its DONE visits and its PUBLISHED position count (the last step's, written by the head's
last visit; -1 before its first), then the CTA cursor and the exit count. A visit is a TICKET, its head the ticket modulo
`B H_w`: a CTA's first is its own index (a CTA past the visits has none and exits), and where the grid is under the
visits (`ctas < B H_w x visits`) each later one is `ctas` plus a take of the cursor, broadcast to its warps through the
control words, the loop left when it is past the visits. The visit runs its prologue and its warps take the head's
positions from its claimed word in blocks, each a block ahead of its use ([`decode_kernel.md#claim`](decode_kernel.md#claim)).
Each take of a shared counter inside the visits (the ticket, the takes, the join) is one warp's: its first lane's
increment (the warp's other lanes add 0 or are predicated off). A grid under its visits ends by the exit count: every
thread of a CTA fences its own writes (a fence orders only the fencing thread's,
[`docs/rules/kernels/warp-collectives.md`](../../rules/kernels/warp-collectives.md)), the CTA meets at a barrier, and then thread 0 takes the exit
count; the last CTA out (the count reaches `ctas`) resets the cursor and the count. A grid of one wave of its visits
touches neither, so no `memset` stands between two steps either way and the step is capturable ([`#capture`](#capture)).
The fences are acquire-release at the GPU's scope (`ops::device_fence`, `fence.acq_rel.gpu`): each orders its thread's
accesses before or after a counter, and nothing here needs sequential consistency's total order. The queue and the sums are per sequence and held weakly on the state
([`../engine/decode_step.md#the-scratch`](../engine/decode_step.md#the-scratch)).

## <a id="queue-finish"></a>The finish

After its walk, a warp sums its lanes over their lane groups; the CTA folds its warps' rows in the rings' bytes. A head
of ONE visit (`visits == 1`, every head of a grid whose `B H_w` fills the wave) has its sums in that fold: its CTA writes
`y[q, c] = sums[q, c] / (sums[q, DV] + eps)` as bf16 from the fold's rows, `c` over the call's `d_v` channels, resets
the head's claimed word and publishes its position count -- no sums in L2, no join, its done word never counted. A head
of several visits: each CTA adds its `G (DV + 1)` sums into the head's `yacc` rows (`red.global.add`). Every thread
fences, the CTA meets, and thread 0 counts the visit done; the head's LAST visit (its count reaching `visits`, a
CTA-wide vote) reads the sums from L2 and writes `y` so, zeroes those sums and resets the head's claimed and done words,
publishing its position count. A head whose touched set is
empty writes `0 / (0 + eps) = 0`. Every `y` element is written by exactly one visit.

## <a id="empty-not-zeros"></a><a id="y"></a>`y` is `empty`, not `zeros`

Every element of `y` is written by its head's finish, so a zero-fill would be a launch the launch-latency-bound small-batch
regime pays for nothing.

## <a id="launch"></a>The launch

`launch_decode_step` is the one launch site: `arm_switch<DecodeArmSet>` picks the compiled arm of the descriptor's `(d_v, levels,
group)`, `build_switch` picks the card's build, and the kernel launches on one wave of `ctas` CTAs ([`../common/arm_switch.md`](../common/arm_switch.md)).
`fsla_decode_forward` checks every operand against the descriptor's launch before it builds the block: the levels against the
arm, `G * H_w == H`, the padded value width, the state's page extents (`[B H_w, N / 16, page bytes]`), the sums and the queue,
that the stored levels are a permutation of the call's levels (`decode_order_lawful`), and the step's 32-bit bound
([`#offsets`](#offsets)); and it refuses a call at `G = 8` by name ([`#build-order`](#build-order)).

## <a id="decodestampkernel"></a>`decode_stamp_kernel`

The step's own footprint (`sizeof(DecodeParams)` and the plan's warps) written by a one-thread kernel compiled with this translation
unit, so a test that reads it proves the loaded binary is the source ([`decode_api.md#build-stamp`](decode_api.md#build-stamp)).

## <a id="capture"></a>Capture

The step has no host read inside it and allocates nothing after a sequence's first step, so it is capturable in a CUDA graph. The
scratch's queue and sums are set once and reset by the kernel itself; the layer's one-token `forward` runs the step eagerly, and a
caller that captures the whole token replays one graph a token. The host half is [`../engine/decode_step.md#capturable`](../engine/decode_step.md#capturable).

## <a id="forward-only"></a>Forward only

The decode kernels have no backward. The layer's decode envelope check refuses training mode and gradient reachability before the
decode step is reached; the op's own guard exists for a direct caller.

## <a id="determinism"></a>Determinism

RULED (Blake, 2026-09-29): "I don't care about determinism" for `y`: a head's sums are added into by its visits in the order the CTAs
arrive, so `y` is reproducible to the reassociation of a few fp32 adds. The STATE is a
different claim and the design holds it bit for bit: a leaf the step writes has exactly one depositing lane group, its new bytes are a
function of its old bytes and the token's operands alone, and no atomic touches the plane: a unit is claimed once, so
whatever CTAs visit its head one lane group deposits each of its leaves (`tests/oracle/test_decode_vs_oracle.py` holds
the plane byte for byte across forced CTA counts).

## <a id="update-then-read"></a>Update first, then read the updated row

The semantics, and not an optimization: the survival of a deposit to the token's own read is `1` (inclusive at `j = t`), so at `T = 1` a
written leaf reads `S + W [v, 1]` — the row AFTER the deposit (no arm decays, so `keep` is 1) — and a leaf only read has no deposit, so one expression is
the readout of every touched leaf. Reading before the deposit is an `O(1)` error the oracle tier discriminates. The walk
reads the STORED value (the row rounded into the page), so the next step reads exactly what this one wrote.

## <a id="atom-loads"></a>The loads' place is stated, not left to the assembler

A walk that waits one memory round trip for each leaf pays two in a row if the assembler issues a leaf's loads after the shuffles of the one
before. The rule that holds every kernel of the library is the SASS gate's `load_behind_load` (no declaration, 0 loads issued behind another
load's wait): the walk's loads are asynchronous copies a ring's depth ahead of their use, and the stage issues both of
its loads before either is used.

## <a id="elsewhere"></a>Elsewhere

- the page and its geometry: [`../common/state_page.md`](../common/state_page.md); the state's level order and the constructed state: [`../state.md`](../state.md)
- the host-facing declarations, the arm list and the build stamp: [`decode_api.md`](decode_api.md)
- the launch function: [`../common/plan/decode_launch.md`](../common/plan/decode_launch.md)
- the floor of the step and the page layouts priced against it: [the floor page](decode_floor.md)
- the step's components, their budgets and their SASS: [`decode_kernel.md`](decode_kernel.md)
