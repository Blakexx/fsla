# The hopper intra: the design its kernel is built from

## What the library does today

<a id="today"></a>THERE IS NO INTRA KERNEL. `fsla.ops.intra.intra_forward` raises `KernelNotBuilt` and nothing calls it;
`csrc/fsla/src/` has no `intra/`. What exists is the lab's: the chain of one tile pair
([`lab/intra_chain.md`](../lab/intra_chain.md)), the window as a kernel of its own on real rows, exact
([`lab/intra_window.md`](../lab/intra_window.md)), and the call with the carry on one and two streams
([`lab/call_pair.md`](../lab/call_pair.md)). The oracle is `tests/oracle/reference.py`'s `intra_reference`. The
module's constants (`VALUE_WIDTH`, `MAX_LEVELS`, `WIDTH_GRANULE`, `MAX_LEVEL_WIDTH`) and its `reads` are the deleted
Ampere kernel's shape law, not this design's: they go when the kernel lands ([the contract](#contract)).

## The design

STATUS: THE TARGET, NOT BUILT. Every form says what it stands on: RULED (the owner's ruling, with his words), MEASURED
(a lab page holds the record), PROPOSED (this page's design, not ruled), DESK (a number from this page's arithmetic,
not the floor [`KERNEL_STANDARDS.md`](../KERNEL_STANDARDS.md#stepped) names: no model of a measured intra timeline
exists), or OPEN.

SYMBOLS. `W` the window, 1,024 tokens on hopper; a TILE 64 consecutive tokens, so 16 a window and 136 causal tile
pairs. `D` the levels (1 to 4), `w_l` level `l`'s width in digits (16 to 256), `Σw` their sum. `H_w` write heads, `G`
read heads a write head. A READER `t` is a token whose output is computed, a WRITER `s <= t` in the same window a
token it reads. `q_l(t, ·)` a reader's u8 row on level `l` and `rq_l(t)` its fp32 scale; `k_l(s, ·)` a writer's u8
row and `rk_l(s)` its scale; `v(s)` its raw bf16 values, `d_v` channels.

WHAT IT COMPUTES ([`ARCHITECTURE.md` section 6.4](../ARCHITECTURE.md#64-the-intra--the-within-window-term)): for each
window, reader and writer in it and each read head,

    M_l(t, s) = Σ_d q_l(t, d) k_l(s, d)                     the level's pair product, an integer under 2^24
    P(t, s)   = r(t) · c(s) · Π_l M_l(t, s) / 255^(2D)        r(t) = Π_l rq_l(t),  c(s) = Π_l rk_l(s);  0 for s > t
    num(t)   += Σ_s bf16(P(t, s)) · v(s)                      den(t) += Σ_s bf16(P(t, s))

into the output plane the carry adds into. The `[W x W]` matrix is never materialized and no state entry is read.

### The rulings it stands on

- ITS OWN KERNEL, AFTER THE PRODUCER, BESIDE THE CARRY ON TWO STREAMS (RULED 2026-11-13; Blake: "We can start with
  after carry to see it's impact, if it's very cheap we can avoid explicit overlap", and on the streams: "Thoughts on
  overlapping the launches at least? So overlap at sm level ... Ok"). MEASURED with the tables cached
  ([`lab/call_pair.md`](../lab/call_pair.md)): 0.39 ms a head on two streams against 0.40 one after the other at
  65,536 tokens. Nothing closer is built on that measurement.
- THE LEVEL PRODUCTS ARE INTEGER u8 MMAS ON HOPPER AND B200, AT THE FULL INT8 RATE (RULED 2026-11-10, Blake: "Why
  would I have a problem with the int mma ruling? It sounds fine and is an actual benefit of it works, as long as
  there is no precision issues"; its means amended 2026-11-28, Blake: "\"Don't tie the compute to integer MMAs.\" sure,
  conversion is cheap, anyway we can also have some per card info in our descriptors to switch between them if
  needed"; a cut-INT8 card's form deferred, Blake: "defer o1"). The form is chosen per card where the primitive is
  defined ([`precision.md`](precision.md#mma-form)); every `M_l` is exact, so the one rounding is the pair's bf16
  weight ([`CONSTITUTION.md` R17](../CONSTITUTION.md#r17)).
- FA3'S FORM (RULED 2026-11-29; Blake: "intra should basically just follow fa3, its just factorized fa3 right ...
  \"That answers my ping-pong question\" ok"): ONE PRODUCER WARPGROUP, TWO CONSUMER WARPGROUPS PING-PONGING -- one's
  arithmetic runs under the other's steps -- and `P` RELAID IN PLACE AS THE VALUE STEP'S REGISTER A. The carry's
  no-ping-pong ruling is its folds' only ([`hopper-carry.md`](hopper-carry.md#no-ping-pong)).
- THE WHOLE VALUE WIDTH IN ONE CTA (NOT YET RULED IN SETTLED WORDS: Blake's reply to the question o4 on 2026-11-29 was
  itself a question restating this reading, "o4 it means like max 128? but it will use whtever the padded channels
  match to?", and a question is not a ruling; the form stands as the design's reading until he states it): up to 128 channels as one or two 64-channel slices, never carved across CTAs, so the
  level products are computed once; inside a slice the value step's N is the call's channels rounded up to the step's
  granule of 8, not a fixed 64.
- THE SAME OUTPUT PLANE AS THE CARRY, IN ITS FORMAT AND ITS PER-CHANNEL SCALE, DERIVED BY THE INTRA ITSELF (RULED
  2026-11-29; Blake, to "the intra adds into the same output plane in the same format and with the same per-channel
  scale as the carry, each kernel deriving both on its own": "ok"). Sound because the intra's term is a readout of the
  window's own state change, so every partial sum stays under the carry's bound; the bound states its u8 rounding
  margin ([`hopper-carry.md`](hopper-carry.md#output-line)). [Where the two meet](#meeting) says what the intra must
  compute for it.
- TIED READ HEADS ARE MATERIALIZED COPIES (RULED 2026-11-27, Blake's answer "a" among the producer's forms for tied heads): each
  read head has its own rows, so the intra reads `G · Σw` read bytes a write head's token whatever the tying.
- THE VALUES ARE RAW bf16 (RULED 2026-11-28; Blake: "lets just be simple and use raw bf16"): no per-token value scale,
  so the pair weight carries no `sv(s)` and, as that ruling says, the intra's den rides the value product as a ones
  column again ([the den](#den)).
- A READ ROW IS A SIMPLEX'S AND ITS SCALE IS APPLIED (RULED 2026-11-28; Blake: "we are locked into only normalized
  form"; [`api.md`](../api.md#simplex)): the carry multiplies a read row's scale in where its coefficient is formed, so
  the plane's sums carry the reader's factor and the intra's must too: `r(t)` above, where the Ampere kernel left it
  out.
- GROUPED FROM THE START (RULED 2026-10-15, Blake: "...we can also do grouped queue attention, there is no reason we
  can't, the kernel just needs to support it"; 2026-11-26: "we are building the kernels we write for grouped queyr
  attention right?"): the write rows are loaded once for the `G` read heads' products.
- A CONSTANT COST IS LAWFUL (RULED 2026-09-30; Blake: "It's ok for intra to be a constant cost for sparse and dense, as
  long as it's low"), and THE MASKS ARE A SUGGESTION (RULED 2026-11-29, Blake: "1. suggestion"): the intra reads no
  mask and no density for its sums, and may later skip what a mask marks dead ([the climb](#build)).
- THE LEVELS TILE-MAJOR, THE VALUES TOKEN-MAJOR (RULED 2026-11-13, Blake: "The layout should follow the optimal
  access patterns."; the public form, 2026-11-28: "q5: why not just update the documentation"). MEASURED
  ([`lab/intra_window.md`](../lab/intra_window.md)): 176 SM-cycles a token so, 418 with every plane token-major. The
  write scales' layout is the producer's free axis provided no consumer slows (RULED 2026-11-28; Blake: "I don't care
  about the layout, we should just pick the most optimal one. As long as it doesn't compromise performance
  elsewhere."): the intra's read of them is priced before a change lands.
- NO STEP WIDER THAN 64 COLUMNS ([`CONSTITUTION.md` R25](../CONSTITUTION.md#r25), MEASURED by
  [`lab/wgmma_width.md`](../lab/wgmma_width.md): past 64 a step is whole 64-column steps). It binds the value
  slices, the den's column and the level products' writer width.
- THE PLATFORM'S FEATURES (RULED 2026-11-22; Blake: "many of the featurers you list i feel we plan to use or absolutely
  should be using, like wait group N, l2 management, Programmatic dependent launch,"): `wgmma.wait_group` with groups
  in flight, L2 hints and dependent launch, each priced before it stays.

### <a id="contract"></a>The op's contract

PROPOSED. Internal to `fsla.prefill`: `fsla.ops.intra.intra(launch, num, den)` adds into the planes; the deleted
arguments' `**kwargs` goes. It serves the prefill's whole contract -- depth 1 to 4, every level width 16 to 256 (every
level at least 16 wide, RULED 2026-11-28 with the state's layout), `d_v` a multiple of 8 up to 128, `G` 1 to 8 --
which retires the Ampere shape law of one or two levels in 16-digit granules ([`open-work.md`](../open-work.md) C-g).

- READS, a write head's token: the `G` read heads' rows and their scales on every level, the write rows and their
  scales, the values. NOT READ: the masks, the state's entries, the carry's workspace.
- THE ROWS' LAYOUT: a (batch, head, tile, level)'s `64 · w_l` bytes contiguous, each 16-digit block a token's 16 bytes,
  the last tile padded to 64 tokens -- the tile-major public form. Any head and batch order is address arithmetic.
  The values by a tensor map, which zero-fills tokens past `T`.
- THE DESCRIPTOR is the prefill's one registry (`hardware/kernels/prefill/`): `levels`, `width_bits_1..4`, `d_v`,
  `tokens`, `batch_heads`, and two facts it lacks today: the GROUP (1 to 8; [`open-work.md`](../open-work.md) A-l) and
  the card's GRAM FORM (integer on `sm_90a`, the ruling's "per card info in our descriptors"). The device gives the
  window.
- THE ARMS: the value slices, one or two (a consumer's accumulator is compiled, R12). Depth, widths, `G` and `T` are
  run time: nothing in a register depends on them.

### <a id="grid"></a>What a CTA owns, and the grid

PROPOSED.

- AN ITEM is one read head's one reader tile of one window (64 outputs). A window's items are ordered reader tile
  outer, read head inner, and cut into consecutive PAIRS, one item a consumer warpgroup. A pair's writers are tiles 0
  to its later item's tile: at even `G` its two items share a reader tile and every writer piece; at `G` 1 they are
  neighbouring tiles and share all but the last.
- A UNIT, one CTA's work, is pair `p` then pair `n - 1 - p` of the same window (`n` the window's pairs), so every unit
  takes the same writer tiles (18 at `G` 1, 17 at even `G`, `W` 1,024); the middle pair of an odd count is a unit
  alone. Units are independent, joined only by the output's adds ([`CONSTITUTION.md` R22](../CONSTITUTION.md#r22)).
- THE GRID: `B · H_w · windows · ceil(n / 2)` CTAs, one an SM (R15), window-major inside a head, so a window's CTAs run
  together and its rows stay in L2. At 65,536 tokens, one head, `G` 1: 256 CTAs, 1.94 waves of 132.
- THE PARTIAL LAST WINDOW is the same rule with fewer tiles: a writer past `T` lies above every live reader's diagonal
  (the select zeroes it), its values are zero-filled, a reader past `T` is not added. No separate arm and no bound in
  a step.

### <a id="cta"></a>The CTA

PROPOSED, the counts DESK.

| role | threads | registers a thread | what it does |
|---|---|---|---|
| the PRODUCER warpgroup | 128 | 40 (`setmaxnreg` down) | one warp issues every copy into the ring; one forms each writer tile's `c(s)` when its scales land |
| two CONSUMER warpgroups | 128 each | 232 (up) | an item each: its level products, its weight, its value steps, its adds |

The entry count 168 (65,536 / 384) is above every step's register operands (ptxas 13.5 refuses a step whose operands
need more registers than the entry count). A consumer thread's live registers at `d_v` 64: the running fp32 weight 32,
one s32 level product 32, the output 32 and the den's 4, the weight's bf16 A 16, addresses and factors about 30 --
about 146, about 178 at two slices.

SHARED MEMORY, laid out from the card's budget (R8, R12): the READER AREA, the pair's two items' rows (`2 · 64 · Σw`:
64 KB at two levels of 256, 128 KB at four), double-buffered for the unit's second pair where the budget holds it and
single where not (R22: fewer phases in flight, never a refusal); the WRITER RING, slots of the largest piece (a writer
tile's level, `64 · w_l` bytes, at most 16 KB; the values, `128 · d_v` bytes), as deep as the budget leaves and at
least two; the writers' `c(s)` and the readers' `r(t)`; a full and an empty barrier a slot (R21).

### <a id="trip"></a>A trip: one writer tile against one item

PROPOSED.

1. THE COPIES. The producer copies a writer tile's pieces into ring slots, each level's `64 · w_l` contiguous bytes by
   one bulk copy, the values by one tensor-map box a slice (128-byte swizzle), the scales by one copy; the readers once
   a pair. It forms `c(s)` for the tile's 64 writers and arrives on the slot.
2. THE LEVEL PRODUCTS. A level is `ceil(w_l / 32)` steps `m64n64k32` u8 x u8 -> s32, A the item's reader rows, B the
   writer slot, both K-major with no swizzle (the tile-major block is the step's 16-byte core matrix); a commit group
   a level, the width class chosen by `uniform_switch`. A 16-digit level reads its second K half from a zeroed
   kilobyte, so no level is padded in memory.
3. THE WEIGHT, in the accumulator's registers: each level's s32 made fp32 (exact under 2^24) and multiplied into the
   running weight; times `c(s)` a column; on the diagonal trip a select zeroes `s > t`; rounded to bf16 pairs in place
   as the value steps' A. `r(t)` is applied once an item to the output's sums, not a trip (a row's common factor).
4. THE VALUE STEPS: four K-steps of 16 writers a slice, `m64nNk16`, A in registers, B the values' slot; fp32
   accumulation.
5. <a id="den"></a>THE DEN. RULED with the raw values: a ones column beside the values in the value product, so the den
   sums the same bf16 weights `num` does. Under R25 the column is a step of its own, `m64n8k16` on a constant tile of
   ones, 18 cycles (MEASURED, [`lab/wgmma_width.md`](../lab/wgmma_width.md)): 72 tensor cycles a trip, 4 accumulator
   registers. FOR THE OWNER: the carry's folds take the den as the PER-THREAD FRAGMENT SUM of the same rounded weights
   ([`hopper-carry.md`](hopper-carry.md#den)), about 2 instructions a value on the issue slots and no tensor cycle; at
   two levels of 256 it takes the trip from 776 tensor cycles to 704 ([the table](#cost)), where the issue slots have
   room under the other warpgroup's steps. Which form the intra takes is his; the build measures both
   ([step 5](#build)).
6. THE RELEASE: a slot's empty barrier once both consumers' steps that read it have retired (`wgmma.wait_group` with
   one group left in flight).
7. AN ITEM'S END: `r(t)` into the sums, then the adds straight from registers into the plane's lines, a warp owning
   whole 32-byte sectors, in the call's format ([where the two meet](#meeting)), overlapped with the next pair.

### <a id="meeting"></a>Where the intra and the carry meet

- THE OUTPUT PLANE (RULED, above). The plane is the carry's ([`hopper-carry.md`](hopper-carry.md#output-line)): fp32,
  or one f16 line a CTA a token scaled by a power of two a channel, the host allocating it at fp32 size. The intra
  must reach the same choice and the same scales WITHOUT READING THE CARRY'S -- the two run on two streams, so neither
  waits for the other's workspace; that is what "each kernel deriving both on its own" buys.
  - THE FORMAT: `K_max`, how many CTAs' pieces one token's line can sum, against the switch point (about 150). An
    intra item adds a reader's line once, so THE INTRA IS ONE PIECE A TOKEN, and the count both kernels compute must
    include it (PROPOSED; the count's formula without groups is OWED by the carry). The carry's term comes from its
    carve, so the intra evaluates the carve's work function -- one C++ text compiled for host and device, as
    `cta_carve.h` is -- on the call's densities. OPEN: that evaluation's price in an intra CTA, measured once the work
    function's C++ exists.
  - THE SCALE: a channel's power of two from `max|S_entry, ch| + growth[ch]`, the state's per-channel max and the
    producer's growth input; the intra reads both. OPEN, A HAZARD FOR THE CARRY'S DESIGN: the state advances in place
    ([`internals/state.md`](../internals/state.md#format)), and the carry keeps `max|S|` by an atomic max at write-back,
    so on two streams an intra CTA may read a `max|S|` the carry has already raised. Both kernels must derive the
    scale from the call's INPUT `max|S|`: the new value written apart and swapped in by the finish, or another form
    the carry's design chooses.
  - THE DEN'S LINE is whatever the carry's readout den takes, which is NOT DESIGNED
    ([`hopper-carry.md`](hopper-carry.md#den)).
- THE STATE'S LEVEL ORDER (RULED 2026-11-28 with the state's layout; Blake: "the state is laid out in memory from the
  topology in a best effort way such that that inner level tends to be what we want to carve anyway"): the intra
  reads no state entry and its level products commute, so its loop over levels is free and the bundle's declared
  order is taken. The order reaches the intra only through the carve's `K_max` above, which reads it from the format.
- THE DESCRIPTOR: one prefill registry for the carry and the intra ([the contract](#contract)), the window the
  device's and global to both. The window stays provisional; the intra's cost is linear in it (MEASURED: 67 / 103 /
  176 / 346 SM-cycles a token at `W` 256 / 512 / 1,024 / 2,048, [`lab/intra_window.md`](../lab/intra_window.md)), so
  a window is chosen by one measurement of the composed call at 512 and 1,024 once both kernels exist (PROPOSED).

### <a id="cost"></a>The cost by cell

DESK, the prices MEASURED on an H100 SXM (132 SMs): the integer step 36 cycles in a group of 16
([`lab/intra_chain.md`](../lab/intra_chain.md)); the bf16 step 18 / 20 / 24 / 32 cycles at 8 / 16 / 32 / 64 columns
([`lab/wgmma_width.md`](../lab/wgmma_width.md)); HBM 12.415 bytes a cycle an SM (warpline's H100 `hbm.read` row,
[`lab/decode_ring.md`](../lab/decode_ring.md)); a 128-byte line of adds about every 9.6 cycles an SM
([`lab/drain_rate.md`](../lab/drain_rate.md)).

- TENSOR, a trip: `Σ_l ceil(w_l / 32) · 36` for the level products, plus `4 · Σ_slices step(N)` for the values, plus
  `4 · 18` for the den's column. A window is 136 trips an item, so SM-cycles a token = `136 · trip / 1,024` a query
  head.
- HBM, uncached (R22): bytes a write head's token `G · Σw + Σw + 2 · d_v + 4 · D · (G + 1)`, over 12.415, a query
  head's token.
- THE ADDS: a line `4 · d_v + 4` bytes fp32, half at f16, at 9.6 cycles a 128 bytes, on the memory path beside the
  copies. The plane's own HBM round trip is the call's, shared with the carry, and counted in neither kernel's row.

| cell | tensor a trip (den column / fragment sum) | tensor, SM-cycles a token | HBM, SM-cycles a token | adds fp32 / f16 | expected, 1.2 to 1.35 x the larger |
|---|---|---|---|---|---|
| two levels of 256, `d_v` 64, `G` 1 (the flagship) | 776 / 704 | 103.1 / 93.5 | 94.1 | 19.5 / 9.8 | 124-139 |
| two levels of 256, `d_v` 128 | 904 / 832 | 120.1 / 110.5 | 104.4 | 38.7 / 19.3 | 144-162 |
| two levels of 256, `d_v` 32 | 744 / 672 | 98.8 / 89.2 | 88.9 | 9.9 / 5.0 | 119-133 |
| two levels of 64, `d_v` 64 | 344 / 272 | 45.7 / 36.1 | 32.2 | 19.5 / 9.8 | 55-62, near the issue slots |
| two levels of 16, `d_v` 64 | 272 / 200 | 36.1 / 26.6 | 16.8 | 19.5 / 9.8 | 43-49, near the issue slots |
| four levels of 256, `d_v` 64 | 1,352 / 1,280 | 179.6 / 170.0 | 177.9 | 19.5 / 9.8 | 216-242 |
| two levels of 256, `d_v` 64, `G` 4, a query head | 776 / 704 | 103.1 / 93.5 | 54.9 | 19.5 / 9.8 | 124-139 |

- THE WEIGHT'S ISSUE, a consumer thread a trip at two levels: 64 conversions, 64 multiplications, 16 packs and the
  diagonal's selects, about 165 instructions with the addressing (DESK); the fragment-sum den adds about 64. Under the
  other warpgroup's 776 tensor cycles at the flagship it has room; at two levels of 16 the two are near each other.
- L2 TO THE SM: a pair lands its writer tiles once for both items -- 72 writer tiles and 16 reader tiles a window at
  `G` 1, about 3.4 KB a token at the flagship. The L2-to-SM rate that turns it into cycles is NOT MEASURED in this repository
  (no lab here reads a shared table past L1), so whether it sits under the tensor time is the build's row 2 to measure,
  not a figure this page states.
- THE SHARED-MEMORY PIPE: a level-product step with both operands in shared memory reads 4 KB, 32 wavefronts in its 32
  pipe cycles ([`lab/smem_rates.md`](../lab/smem_rates.md)), which would explain 36 against 32; the value steps add
  half that. A step's A from registers (the reader rows held a pair, 64 registers a thread at two levels of 256) halves
  it: TO TRY in the climb, not measured for integer steps.
- DENSE, SPARSE AND MIXED ROUTING cost the same (no skip in this design). At 65,536 tokens, one head, the flagship:
  about 34 to 38 us at 1.8 GHz, against [`call_pair`](../lab/call_pair.md)'s 72 cached.
- SMALL `T`: a window's pairs fall with its tiles; a call under one tile runs one item, the second consumer idle.

NOT MEASURED: an integer step with A in registers; two consumer warpgroups on the intra; the intra on uncached rows;
scaled operands; a grouped intra; depth 3 and 4 or widths other than 64 and 256; a partial last window on hopper; the
intra's bulk copies (the labs used a loader warp's tensor copies); the adds into a plane the carry adds into at the
same time.

### Blackwell

NOT DESIGNED, no card measured. B200 keeps the integer form at its full INT8 rate (RULED, above); the form of a card
whose INT8 rate is cut is decided when such a card is a target, widening on chip inside the Gram step only
([`precision.md`](precision.md#mma-form)).

## <a id="build"></a>The order of the build

After the carry ([`hopper-carry.md`](hopper-carry.md#the-order-of-the-build) step 4). Each step names its PREDICTION
and what refutes it; a miss stops work until the wrong price or model is named
([`KERNEL_STANDARDS.md` section 32](../KERNEL_STANDARDS.md#s32)). The skeleton first, then a component at a time
([section 19](../KERNEL_STANDARDS.md#s19)).

0. THE ATOMS AND THEIR LAB ROWS: the u8 step `m64n64k32` (PREDICT 36 cycles in a group of 16, the chain's), the bf16
   step with A in registers, the `m64n8k16` den step on a constant tile (PREDICT 18), the bulk copy with an
   expect-tx barrier and an L2 hint, the vector add. Refuted by a row off its prediction by more than its spread.
1. THE LAUNCH (host and device, beside the prefill's window): items, pairs, units, the grid. PREDICT: a unit test
   covers every causal (item, writer tile) pair exactly once across `T`, `G` and a partial window.
2. THE SKELETON: three roles, every shared tenant and barrier, the real grid; stub products, a pass-through weight,
   zero value steps, real adds. PREDICT the staging alone at the HBM floor uncached (94 SM-cycles a token at the
   flagship) and the cached staging as a row of its own, no rate being in the repo to predict it from; the phase ledger
   refutes the first.
3. THE LEVEL PRODUCTS, exact s32 against the host. PREDICT 576 cycles a trip a warpgroup at two levels of 256.
4. THE WEIGHT, fp32 within `2^-22` of fp64 before its rounding. PREDICT about 165 instructions a thread a trip.
5. THE VALUE STEPS AND THE DEN: `num` and `den` in the bf16 family's class against `intra_reference`, scaled cells
   included; the den's two forms timed side by side. PREDICT 128 value cycles a trip at `d_v` 64, 72 more for the
   den's column.
6. THE PING-PONG: PREDICT a pair's trip at most 1.2 x the two items' tensor cycles (1,862 at the flagship with the
   den's column).
7. THE ADDS, THEN THE COMPOSITION: the format's choice and the scales against the carry's on the same call;
   `test_prefill_vs_oracle` with the carry, grouped, depths 1 to 4, widths 16 to 256, `d_v` 32, 64 and 128; the two
   streams against one after the other, as the ruling asks.
8. THE CLIMB, each lever a measured row: A from registers for the level products, L2 hints, the reader area single or
   double, dependent launch (off until a row beats it), and
   a skip on the masks' suggestion where a clustered cell shows the gain.

## What the form overrides

- THE fp16 INTRA (f16 MMAs on the bundle's planes, 2026-10-31) and THE GRAM BY FORM (the floor trick for mixed levels,
  2026-11-01): every level is u8 and the products integer.
- THE REFILL IN HALVES UNDER THE GRAM (2026-11-05), an Ampere `cp.async` mechanism, and the Ampere kernel's pieces of
  four writer tiles longest first, its `kEven` arms, its value scale on the weights and its power-of-two reader scaling.
- THE TILE-UNION CERTIFICATE as a v1 skip ([`ARCHITECTURE.md` section 6.4](../ARCHITECTURE.md#64-the-intra--the-within-window-term)
  names it, with no maker): the facts pass that made the unions is deleted, and the masks are a suggestion.
- THE LAB'S WINDOW KERNEL's form (one compute warpgroup, a loader warp's tensor copies, 64 readers a CTA, rows landed
  nine times): its measurements stay as the prices.
