# `csrc/fsla/src/decode/decode.cuh` + `csrc/fsla/src/decode/decode.cu` — the `T = 1` decode step

The decode step is ONE kernel a call. This page covers the two source files that make it, because they are one
component: the header carries the plan and the parameter block, the `.cu` carries the kernel, its dispatch and its
host entry. The host-facing declarations are [`decode_api.md`](decode_api.md); the step's host order and its scratch are
[`../engine/decode_step.md`](../engine/decode_step.md); the launch function that makes the arm and the arguments is
[`../common/plan/decode_launch.md`](../common/plan/decode_launch.md); the floor and the layout answer are
[the floor page](decode_floor.md).

Symbols used throughout: `B` the sequences; `H_w` the write heads of a sequence and `H` its query heads, `G = H / H_w`
the query heads reading each write head; `D` the levels (`1 <= D <= 4`); `B_l` level `l`'s width; `N` the leaves of a
write head (the product of the `B_l`); an **atom** is 16 leaves, the state's page granule; `d_v` the value width,
`DV` the arm's (the 32-channel group above it) and `cols = DV + 1`; `ctas` the step's resident grid.

## <a id="build-order"></a>What is built, and what is not

THE VISITS, THE WORK QUEUE AND THE FINISH are built. The prologue, the lists and the walk are not in the kernel yet: a
step today writes `y = 0 / (0 + eps)` for every query head and leaves the state's plane unchanged. Step 3 opens by
declaring them as `docs/KERNEL_STANDARDS.md#s19` asks of a skeleton -- each a stub component with its real signature,
its real shared-memory tenants and its edges, so the composed kernel compiles in its final form -- before any of their
bodies lands; that declaration is OWED, and no component below lands before it.

| component | state | lands |
|---|---|---|
| the surface: `fsla.decode_step(routes, values, state, *, decay)`, the constructed state, the contract (`group`, `stored_level_k`) | built | step 1 |
| the arms: `(d_v, levels, decay, group)`, 64 of them | built | step 1 |
| the visits: a CTA takes write heads by the queue's cursor until none is left | built ([the queue](#queue)) | step 2 |
| the finish: a write head's `G` query heads, `y = sums / (den + eps)` bf16, the sums zeroed | built ([the finish](#queue-finish)) | step 2 |
| the stubs of the three below, their signatures, tenants and edges (`docs/KERNEL_STANDARDS.md#s19`) | owed | step 3, first |
| the prologue: every digit of the write side and the `G` read sides staged and balloted, the union masks | not built | step 3 |
| the lists and the term table: the touched set as an exact mixed radix over the state's level order | not built | step 4 |
| the walk: update first, then read, a ring a warp over the touched pages ([the semantics](#update-then-read)) | not built | step 5 (`G = 1`), 6 (decay), 7 (`G > 1`) |

The step's design is the decode design's, in the ruled forms: the state's order is the state's level order
([`../state.md#level-order`](../state.md#level-order)); the step takes no masks (it ballots its own digits); `G` is
compiled in `{1, 2, 4, 8}`; the values are raw bf16.

## <a id="arms"></a>The arms

One kernel a call, `decode_step_kernel<Build, D_V, LEVELS, DECAY, GROUP>` (the arm key's names, `DV`, `D` and `G` below): `DV` in `{32, 64}` (the narrowest arm that holds the
call's `d_v`; the seam pads the rest), `D` in `1..4`, `DECAY` in `{0, 1}` and `G` in `{1, 2, 4, 8}` — 64 arms.
`G` is a compiled axis because it is the register shape a lane's accumulators take (`docs/CONSTITUTION.md#r12`). The list is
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

The grid is the launch function's (`plan::decode_grid`, right before the launch), ONE WAVE of the declared residency: `min(sms, B H_w)` CTAs (one CTA an SM, at most a CTA a write head); a gate's forced
count (`ctas >= 1`) replaces it and `-1` leaves it. The work is queued by write head, so a count that does not divide `B H_w`
leaves no CTA idle while a head waits.

## <a id="decodeparams"></a>`DecodeParams` — the operands, as addresses

The parameter block holds every pointer and extent a step needs and copies nothing: the read side's u8 rows over the `H` query
heads and the write side's over the `H_w` write heads, as the producer left them (a `Span` is a `[B, 1, heads, w]` view's base
and strides); their fp32 row maxima; the raw bf16 value `[B, 1, H_w, d_v]`; the decay's dials or none; the state's plane
`[B H_w, atoms, page bytes]`, its pages in the state's level order; the output `y [B H, d_v]` bf16; the sums `yacc [B H, DV + 1]`
fp32 and the work queue; and the per-level widths, row offsets and stored levels (`stored[k]` is the declared level at
storage position `k`, outermost first: the state's own order). Nothing is derived on the device that the launch function states.

## <a id="queue-buffers"></a><a id="queue"></a>The work queue

A step is `B H_w` visits, one a write head. The queue is `[3 B H_w + 2]` int32 of the sequence's scratch: the first `3 B H_w` words
are the walk's claims (unused by the skeleton) and the last two are the CTA cursor and the exit count. A CTA takes the next head
with one `atomicAdd` on the cursor, broadcast to its warps through the step's one shared tile (`Smem`'s `Visit`), and leaves the loop when the cursor is past
`B H_w`. At its exit every thread of a CTA fences its own writes (a fence orders only the fencing thread's, [`KERNEL_STANDARDS.md#s12`](../../KERNEL_STANDARDS.md#s12)), the CTA meets at a barrier, and then thread 0 takes the exit count; the last CTA out (the count reaches `ctas`) resets both counters, so no `memset` stands between two
steps and the step is capturable ([`#capture`](#capture)). The queue and the sums are per sequence and held weakly on the state
([`../engine/decode_step.md#the-scratch`](../engine/decode_step.md#the-scratch)).

## <a id="queue-finish"></a>The finish

After a head's walk, its CTA finishes the head's `G` query heads: `y[q, c] = sums[q, c] / (sums[q, DV] + eps)` as bf16, `c` over the
call's `d_v` channels, then the sums of those query heads are zeroed for the next step. With no walk the sums are zero and `y` is
`0 / (0 + eps) = 0`. The finish is the head's own: every `y` element is written by exactly one visit.

## <a id="empty-not-zeros"></a><a id="y"></a>`y` is `empty`, not `zeros`

Every element of `y` is written by its head's finish, so a zero-fill would be a launch the launch-latency-bound small-batch
regime pays for nothing.

## <a id="launch"></a>The launch

`launch_decode_step` is the one launch site: `arm_switch<DecodeArmSet>` picks the compiled arm of the descriptor's `(d_v, levels, decay,
group)`, `build_switch` picks the card's build, and the kernel launches on one wave of `ctas` CTAs ([`../common/arm_switch.md`](../common/arm_switch.md)).
`fsla_decode_forward` checks every operand against the descriptor's launch before it builds the block: the levels against the
arm, `G * H_w == H`, the padded value width, the state's page extents (`[B H_w, N / 16, page bytes]`), the sums and the queue, and that the
stored levels are a permutation of the call's levels (`decode_order_lawful`).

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
function of its old bytes and the token's operands alone, and no atomic touches the plane. The skeleton touches no plane, so it holds both
trivially; the walk's gates compare the state bit for bit against itself across forced CTA counts when it lands.

## <a id="update-then-read"></a>Update first, then read the updated row

The semantics, and not an optimization: the survival of a deposit to the token's own read is `1` (inclusive at `j = t`), so at `T = 1` a
written leaf reads `keep * S + W [v, 1]` — the row AFTER the deposit — and a leaf only read has `keep = 1` and no deposit, so one expression is
the readout of every touched leaf. Reading before the deposit, or decaying after it, is an `O(1)` error the oracle tier discriminates. The walk
reads the STORED value (the row rounded into the page), so the next step reads exactly what this one wrote.

## <a id="atom-loads"></a>The loads' place is stated, not left to the assembler

A walk that waits one memory round trip for each leaf pays two in a row if the assembler issues a leaf's loads after the shuffles of the one
before. The rule that holds every kernel of the library is the SASS gate's `load_behind_load` (no declaration, 0 loads issued behind another
load's wait). The skeleton has no leaf loads; the walk lands under the rule, and under the one exception
([`KERNEL_STANDARDS.md#s23-addendum`](../../KERNEL_STANDARDS.md#s23-addendum) item 2) only where its own listing shows it needs it.

## <a id="elsewhere"></a>Elsewhere

- the page and its geometry: [`../common/state_page.md`](../common/state_page.md); the state's level order and the constructed state: [`../state.md`](../state.md)
- the host-facing declarations, the arm list and the build stamp: [`decode_api.md`](decode_api.md)
- the launch function: [`../common/plan/decode_launch.md`](../common/plan/decode_launch.md)
- the floor of the step and the page layouts priced against it: [the floor page](decode_floor.md)
