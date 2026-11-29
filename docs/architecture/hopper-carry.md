# The hopper carry: the design its kernel is built from

## What the library does today

<a id="today"></a>THE CARRY'S DEVICE CODE IS A SKELETON WHOSE FOLD SUPPLY IS BUILT, AND NOTHING IN THE LIBRARY LAUNCHES
IT. This section is the source's state, every claim a string to search for; the sections after it are the design the
kernel is built toward, each form marked BUILT or NOT BUILT against this one.

- NO CALLER REACHES IT. `fsla.ops.carry.carry` raises `KernelNotBuilt` ("No carry kernel is built on this line",
  `fsla/ops/carry.py`), and so do `fsla.ops.prefill.prefill` and its workspace builder (`not_built("prefill")`,
  `fsla/ops/prefill.py`). The device code under `csrc/fsla/src/carry/` is compiled only by the lab:
  `carry_skeleton.cu` and `carry_supply.cu` call `carry_cta`; `carry_list.cu` and `carry_fetch.cu` call its
  `listing_of` beside the lab's own select (`carry_select.cuh`) and copies (`measure/lab/`). No carry arm family is
  declared ([`DELETIONS.md`](../internals/DELETIONS.md), "THE EMPTY CARRY FAMILY"): the only arms are the fold's
  classes below and `carry_cta`'s two register counts.
- THE CTA (`carry_cta<Bt, FOLD, READ, Tr>`, `carry/carry_kernel.cuh`): 512 threads (`kThreads = kDrainAt + kGroup`) --
  two FOLD warpgroups (`kFolds = 2`), then the READOUT warpgroup (`kReadAt`), then four DRAIN warps (`kDrainAt`). Each
  role's registers are set once at the head of its branch: `registers_up<FOLD>`, `registers_down<READ>`, and the drain
  what the file leaves, `Registers<Bt, FOLD, READ>::kDrain` (`regs_per_sm - kFolds * kGroup * FOLD - kGroup * READ`
  over 128, at least 24 and a multiple of 8). The one split compiled is the lab's, `kFoldRegs = 176, kReadRegs = 104`
  (`carry_skeleton.cu`, `carry_supply.cu`), which leaves a drain thread 56 of an H100 multiprocessor's 65,536. THE FOLD'S ACCUMULATORS
  ARE NOT SET ASIDE: `kStateRegisters` (256 leaves by 64 channels over 128 threads, 128 a thread) is only asserted to
  leave 24 (`FOLD - kStateRegisters >= 24`), and the code says why ("THE ACCUMULATORS' REGISTERS ARE NOT YET SET ASIDE:
  the fold's code does not fit what they leave"; the counts: [`carry_kernel.md`](../internals/carry/carry_kernel.md#registers)).
- THE HAND-OFFS are named barriers, the producer arriving (`hand`, `rendezvous_arrive`) and the waiter syncing (`take`,
  `rendezvous_group`): barrier 0 the CTA's, one a fold (`kFoldId`), the readout's (`kReadId`), a tile group's two of
  four (`kTilesReadyId`, `kTilesReadId`; `kChunks = 4`) and a panel's two of two (`kPanelReadyId`, `kPanelFreedId`;
  `kPanels = 2`) -- all sixteen (`kPanelFreedId + kPanels <= 16`). THE READOUT AND THE DRAIN ARE THESE HAND-OFFS AND
  NOTHING ELSE: every body is a `NOT BUILT` line in `read_role` and `drain_role` (the readers' coefficients, the pass's
  steps, "the pass's sums stored once into panel `g`", "the panel's lines added at their tokens' output lines"), and a
  fold publishes no image ("NOT BUILT: tile group `k` of the state's image").
- THE FOLD, ONCE A CALL (`fold_role`): the carve from the densities, on the device (`carve_of`, through
  `plan::prefill_carve<plan::PrefillPolicy>`; "the call hands one read head's densities"); the CTA's place -- its
  head, its 64-channel slice and its index along each level (`place_of`); the fold's levels (`fold_levels`), its
  positions and class (`fold_positions`, `fold_class_from`); the write side's leaf groups and the fold's first
  (`plan::leaf_groups(c, false, 0)`, `plan::leaf_group_of`); a trap where a head's value lines reach 4 GB or a level's
  rows 2 GB; then ONE SWITCH on the class (`uniform_switch<kFoldClassCount>`) to `fold_windows` compiled for it. THE
  CLASSES are 24 (`kFoldClasses`, `carry/carry_coefs.cuh`): a call of one level or two, a step of 16, 32 or 64
  columns split over its positions, a set of one, two or four chunks of 64 columns. A call of depth 3 or 4 has no
  class, and a class the table lacks traps (`uniform_switch`'s `__trap()`, `common/structure_switch.cuh`).
- A FOLD WARP'S WINDOW (`fold_windows`). ITS SETS: its share of its fold's sets (`first_set`, `shared_bits`), warps
  that share a set splitting a word's bits (`shared_part`). A SET IS ONE LEAF GROUP OF THE WRITE SIDE, its line read
  from the workspace the mask-preparation pass wrote (`leaf_lines<kWords>(o, kWriteSide, ...)`), a lane one of the
  window's 32 mask words (`static_assert(kWords == ops::kBallotLanes`; a window of 1,024 tokens on hopper,
  `plan::window_of_cc`), loaded a set ahead (`load_global_u32_if`); "A line holds the call's own tokens alone, so
  nothing is masked here". ITS LIST: `listing_of` (a popcount, an inclusive prefix, the total from the last lane) and
  `lay_tokens`, which lays the set's live tokens in order as `uint16` indices into the warp's list in shared memory,
  `kNoToken` to the end of the last round (`carry/carry_list.cuh`); the counts the pass writes are not read. ITS
  ROUNDS, 32 places each, while a vote says tokens remain (`lane_ballot(kWords * round < s.total)`): the round's value
  lines copied asynchronously by token index (`fetch_round<kChannels>`, `stage_tile_if`, a dead place zero-filled) into
  the warp's rows, each token's 128 bytes a row in the step's 128-byte swizzle (`step_row_piece`), on a 1,024-byte
  boundary (`kRowsAlign`), two rounds held (`kHeld = 2`); the round's coefficient bytes copied the same way into the
  warp's staging area (`stage_plan`, `stage_bytes`, `fold_staged`), as many chunks a stage as fit (`stage_chunk_bits`),
  each stage issuing the next one's copies and then waiting for its own (`stage_commit`, `stage_wait<kHeld - 1>`); then
  each chunk expanded (`expand_round`): a lane its token's bytes as fp32 (`position_floats`), multiplied out over the
  step's columns, rounded to bf16 pairs (`pack_bf16x2`) and stored a 16-byte brick at a time into the warp's
  coefficient tile, a place with no token zeros. NO TENSOR STEP IS ISSUED: after each chunk "NOT BUILT: the fold's meet
  and the chunk's steps", after a window's sets "NOT BUILT: the groups' steps", and no `step_n16` or `step_n64` is
  called under `csrc/fsla/src/carry/`.
- THE STEP'S OPERANDS, as the source's operand helpers fix them for the steps not yet issued: THE VALUES ARE A, channels
  on M -- `kChannels = 64` is "FIXED by the tensor step's M", and `round_step` hands a round's 16 rows as the
  shared-memory operand of rows (`step_operand_rows`, "each one K entry's 64 values in 128 bytes", `common/atoms/tensor.cuh`),
  K the 16 tokens (`kStepTokens`); THE COEFFICIENT TILE IS B, 16 tokens by up to 64 of the set's leaves on N
  (`coef_step`, `kStepColumnBits = 6`); the accumulators are the 256 leaves by 64 channels of `kStateRegisters`. A
  value is 64 channels only (`static_assert(kRowBytes<CHANNELS> == 128`); a wider one is CTAs over 64-channel slices
  (`p.slice`), whose launch does not exist.
- SHARED MEMORY (`Smem<Bt>`): the fold warps' rows (`FoldRows`, 64 KB: eight warps, two rounds of 32 rows of 128
  bytes), their lists (`FoldTokens`, 16.5 KB), their coefficient tiles (`FoldCoefs`, 32 KB: a round's two steps at 64
  columns) and their staged bytes (`FoldStaged`, 40 KB: two stages of `kStageMost`) -- 152.5 KB, and nothing for the
  image, the readout's tiles or the panels.
- THE MASK-PREPARATION PASS IS BUILT, its own kernel (`csrc/fsla/src/mask_prepare/`; [the
  pass](mask-preparation.md#the-mask-preparation-pass)). For each side, batch-head and window it writes A COUNT AND A
  LINE A LEAF GROUP: a `uint16` live count, then the window's mask words, a bit a token, the AND of the side's listed
  levels' group words cut to the call's own tokens (`lay_trips`: "THE CALL'S OWN TOKENS of the word", `w &=`). It
  writes a bit per token for every leaf group; it does not enumerate a token's live groups. THE READ SIDE shapes the
  carve and is read nowhere else: `leaf_lines` is called with `kWriteSide` alone.
- MEASURED (an H100, cycles a window a CTA, the median): a call of no tokens 810, its hand-offs and phases stamped 1,750
  ([`lab/carry_skeleton.md`](../lab/carry_skeleton.md)); the supply and coefficients after the held climb, timed: the
  cell 4,666, the write side masked on both levels 4,291, whole on both 23,659, one digit a token on each level 4,760,
  the read side's densities crossed 2,504 -- every call's lists, rows and coefficients exact
  ([`lab/carry_supply.md`](../lab/carry_supply.md)). THE FLOOR of the built kernel is NOT COMPUTED: no model of its
  timeline exists ([Target](#target)); the floors stated are a component's, the value lines' copies 2.1 to 3.0 cycles
  a line a CTA with 16 warps issuing and the expansion's 64 multiplications and 32 roundings a lane a chunk
  ([`carry_kernel.md`](../internals/carry/carry_kernel.md#supply)).

## The design

STATUS: THE BUILD'S DESIGN. The carry kernel is built from this page ([what it does today](#today);
[`open-work.md`](../open-work.md)) and then optimized as a hill climb (Blake, 2026-11-23: "if we know the general design then we
should just implement it and optimize it as a hill climb rather than optimizing a lab kernel"). Every form says what
it stands on: MEASURED (a lab's page holds the record), RULED, THE SKELETON'S (a choice the lab left open, made so the
skeleton has every component in the shape it will live in, [`KERNEL_STANDARDS.md` section 19](../KERNEL_STANDARDS.md#s19);
the climb changes it inside that shape), NOT DESIGNED, or OPEN.

What the carry computes is [`ARCHITECTURE.md` section 6.3](../ARCHITECTURE.md#63-the-carry--the-inter-window-term): a
window at a time, the readout of the state as of the window's start by the window's readers, into `num` and `den`,
then the fold of the window's writes into the state.

## The call's shape

- A CTA OWNS A CARVE OF 512 LEAVES ([`CONSTITUTION.md` R20](../CONSTITUTION.md#r20)), in registers for the call: a
  power-of-two extent a level, APPORTIONED across the levels by the two sides' densities
  ([`cta_carve.md`](../internals/common/plan/cta_carve.md)). The measured cell -- the write side grouping 4 digits of one
  level and walking the other whole, the read side the reverse -- comes out 32 x 16, the 32 along the level the read side
  walks whole. Its two fold warpgroups hold half each, 16 x 16, split along a level the write side walks by groups smaller
  than the level first, otherwise one it walks whole; the readout warpgroup takes the carve whole. A fold's half of the
  carve is called a BOX below.
- A SIDE'S DENSITY on a level is its share of live digit-token pairs there, the prefill call's own input beside the
  masks (the library's helpers measure it from a level-side's mask; a level-side whose activation cannot make exact
  zeros has no mask, is dense, and its byte is 255 by the declaration: [`api.md`](../api.md) section 2.6); ITS GROUP
  SIZE is the density times the level's digits, rounded to a power of two from 1 to 256 (R10). The kernels read the densities, derive the groups, the carve and the split with
  that one rule, and switch once a call to the code compiled for the pattern (`uniform_switch`; R9). The host reads no density: its half of the launch is the grid's counts and the window
  ([`prefill_launch.md`](../internals/common/plan/prefill_launch.md); R24; [`open-work.md`](../open-work.md) row A-f).
  BUILT in the mask-preparation pass and the fold, which derive the carve on the device (`carve_of`); NOT BUILT: the
  readout's half, and the switch on a read side's pattern.
- A SIDE'S LEAF GROUP is the box of one group a level (Blake, 2026-11-24: "per level side groups. Each of those group
  sizes get multiplied to get the overall leaf group size per side. CTAs own their own leaf segments per side. So often
  times, a cta will own a segment of many leaf groups"). Leaf groups tile the leaf space across CTAs; a group and a CTA's
  extent on a level nest, so on a level where the group is the larger the CTAs along it are in one group, and where it is
  the smaller a CTA holds several. A LEAF GROUP'S TOKENS are those live in its group on every masked level -- the AND of the
  level-sides' group words, formed by the mask-preparation pass into the leaf group's line; a level-side whose group is the level's size is WHOLE and adds nothing, and
  one with no mask is taken whole whatever its density byte. "Within a group, the
  CTAs all share the exact same token schedule. That's the definition of a group."
- EACH SIDE HAS ITS OWN LOOP ORDER over the levels, its sparsest outermost (Blake, 2026-11-25: "Obviously each side has
  its own loop order. That's why publish has to order the smem state in a different orientation than the registers"):
  the fold's by the write side's densities, the readout's by the read side's, and the image a fold publishes is laid in
  the readout's.
- ONE CTA A MULTIPROCESSOR (R15), a CTA a (carve, batch-head). Where a call has more CTAs than the card has
  multiprocessors they run in waves, each CTA its carve's whole segment; carry CTAs meet each other only at the output's
  adds (R22). THE SCHEDULE (Blake, 2026-11-25: "Write density ignoring read was group scheduling. right. In a group the
  CTAs are by read"): the write side's leaf groups are taken in the order of its loop, so the groups active together
  share the most tokens, head by head; inside a group its CTAs are ordered by the read side, the level sparsest for the
  read side varying fastest, so CTAs active together add into different output lines. MEASURED
  ([`lab/drain_rate.md`](../lab/drain_rate.md)): a line of adds is 19.2 cycles into a CTA's own rows, 24.8 spread over a
  window, 46.7 with every CTA on the same 64 rows. NOT BUILT: the schedule.
- THE WINDOW is the card's (1,024 tokens on hopper, provisional), global to every CTA.
- A CTA'S VALUE CHANNELS ARE 64, the tensor step's own, and A WIDER VALUE IS CARVED ACROSS CTAs: more CTAs over
  64-channel slices of the same leaves (Blake, 2026-11-26: "i think its fine initially to say we are doing start always
  64, and we will then we will be able to support higher d_v by carving accross ctas, i think that is reasonable as
  the first thing"). The slices of one leaf carve have one token schedule, so they are scheduled as a unit's CTAs
  are. The other policy he named -- "we always use the largest possible", the two fold warpgroups splitting across
  the channel halves of 128 and sharing one box -- is not built. A CTA's place in the call carries its slice
  ([`internals/carry/carry_groups.md`](../internals/carry/carry_groups.md#place)). NOT BUILT: a launch that makes
  the slices' CTAs.
- THE SKELETON'S CELL: two levels of 256 digits, each side walking one level by its lists and the other whole, 64
  value channels, a segment a whole number of windows, the state zero at entry and not stored. What a wider contract
  needs beyond it is under [The order of the build](#the-order-of-the-build).

## What a CTA makes

THERE IS NO GATHER KERNEL (Blake, 2026-11-25: "if we can drop the gather that would be great. If it is actually
possible to do the in cta scatter loads for both sides it's ideal"; "Today's thinking is my preferred design. Should we
just build it for real"). A carry CTA makes everything it uses, on both sides, from the bundle's planes and the
prepared leaf groups' lines ([the mask-preparation pass](mask-preparation.md#the-mask-preparation-pass)).

- ITS LISTS. For each of its sets, a side: the set's live tokens of the window, in order -- a set is one leaf group of the side, whose line the mask-preparation pass has
  written (a bit a token, the side's masked levels' group words ANDed, the call's own tokens in it), so a fold reads ONE LINE A SET and counts it inline, a popcount
  and a running sum over the window's words. One form
  whether a side has one masked level or several (Blake, 2026-11-25: "the counts are useless anyway? We need to find a
  way to do the counting inline anwyay"). BUILT for the fold; the readout's listing from the read side's lines is NOT BUILT. MEASURED of a lab's read-side listing, its counts handed to it
  ([`lab/carry_token.md`](../lab/carry_token.md), paragraphs (k) and (l)): 107 to 238 cycles a window a CTA over the same
  row without it at one CTA, 614 to 700 at 132, the growth at the full grid not explained; an inline scan of four digits
  at once on drain warps of 56 registers did not fit.
- ITS VALUE LINES. A write group's live tokens' value lines, fetched by token index straight into the step's tile in
  shared memory by the threads' asynchronous copies, 8 lanes a line, in step order: the data picks where a line comes
  from and the layout where it lands. MEASURED ALONE ([`lab/value_fetch.md`](../lab/value_fetch.md)): 16
  warps fetch a scattered line in 2.70 cycles where it lands as its 128 bytes whole (2.55 where a unit's 16 CTAs ask
  for the same lines), and in 16.6 in either form tried that lands it as a step's tile -- its 8 pieces in bricks, or a
  piece of 32 lines an instruction. SO A LINE LANDS WHOLE, a row of the step's tile with its pieces in the order the
  step's 128-byte swizzle reads ([`internals/carry/carry_values.md`](../internals/carry/carry_values.md#tile)). NOT
  MEASURED: the fetch while the CTA folds.
- ITS COEFFICIENTS. A token's rows on the CTA's digits, read by the token's index and expanded by the CTA,
  on both sides (RULED 2026-11-23: "the reason that coefficnets can afford to scatter is because we already need to load
  them into registers to expand them anyway"). The fold then stores a thread's expanded lines into its step's
  coefficient tile in shared memory, at lines the list's order fixes. <a id="fold-operands"></a>THE CARRY'S OPERANDS
  (RULED 2026-11-29; Blake: "the form we want is values on M for fold, values on M for readout, all operands in
  smem"): THE VALUES ARE ON M IN BOTH ROLES -- the fold's A is the value tile, its 64 channels on M, and the readout's
  is the published image, its channels on M -- and EVERY OPERAND IS IN SHARED MEMORY, read through the step's
  descriptor and never staged into registers ("'the A operand from registers' yeah we arent doing that", 2026-11-28).
  The fold's B is the coefficient tile, the set's leaves on N, the round's tokens the K of both. The role swap, the
  leaves on M, is no longer a free axis. THE VALUE TILE IS ALWAYS 64 CHANNELS in shared memory (Blake, 2026-11-29:
  "shouldnt we just have the smem padded to 64 channels, and load only the relevant parts into it"): at a value width
  of 32 only the live channels are loaded, and the tile's other 32 rows are zeroed once, at the CTA's entry, and never
  written. Those zero rows are channels, not tokens: a short step is still padded on the coefficient side (below).
  BUILT: the operand helpers in this form ([what the library does
  today](#today)); NOT BUILT: the steps, and the value width of 32. MEASURED
  ([`lab/carry_token.md`](../lab/carry_token.md)): the row's own load 6 to 10%
  of the grouped window over a packed line. THE FORM (laid out for the owner, 2026-11-25, who answered "1 A 2 sounds
  fine"): a lane takes one token of its warp's round, multiplies its bytes on the set's digits out and stores one
  line in its warp's coefficient tile; A WARP HAS ONE TILE, a round's 32 tokens by 64 leaves, and a set wider than 64
  leaves is done 64 leaves at a time on the same value lines, the tile used again -- tiles holding the widest set whole
  would be 128 KB for the eight fold warps. THE BYTES ARRIVE AS THE VALUE LINES DO (the owner, 2026-11-25: "I thought we
  were losing coefficents to smem async like values, and then expanding them from smem into operand areas? Why not?"):
  asynchronous copies into a staging area in shared memory, in the round's own group, and the expansion reads them
  there ([`internals/carry/carry_coefs.md`](../internals/carry/carry_coefs.md#stage)). Loaded into registers from
  global memory, as they first were, they held a fold warp about 700 cycles a set's first round
  ([`lab/carry_supply.md`](../lab/carry_supply.md)). SHARED MEMORY SO: the fold warps' rows (64 KB), lists (16.5),
  coefficient tiles (32), staged bytes (40) and the two images (64) are 216.5 of the card's 227 KB, which leaves 10.5
  for the readout's tiles and the panels, whose sizes are not designed -- THE FOLD'S TILES ARE SIZED FOR THE WIDEST
  CLASS AND THE READ SIDE IS NOT YET FITTED BESIDE THEM. A second coefficient tile a warp, the next round expanded
  under the steps of this one, is 32 KB more and does not fit so; what one tile costs is the steps' own time a meet
  with nothing of the fold's expanded under it -- 8 steps of 32 cycles in the cell -- NOT MEASURED (what the fold idles
  there is to be priced: [`KERNEL_STANDARDS.md` section 28](../KERNEL_STANDARDS.md#s28)). BUILT
  ([`internals/carry/carry_coefs.md`](../internals/carry/carry_coefs.md)); the register-loaded form was exact on a
  device and MEASURED ([`lab/carry_supply.md`](../lab/carry_supply.md)): the cell's window with the supply and the
  coefficients 5,136 cycles a CTA and the dense call's 25,158, a chunk's expansion about 500 cycles. THE STAGED FORM
  is the built one and is MEASURED exact on a device, the cell's window 4,666 cycles a CTA
  ([`lab/carry_supply.md`](../lab/carry_supply.md); [what the library does today](#today)).
- A STEP is 16 tokens by up to 64 of a group's leaves (R25); a group wider than a step is more steps on the same value
  lines, and a short step is padded on the coefficient side, a zero byte, never by zero value lines (RULED 2026-11-19).
- THE READ SIDE'S RESULTS. A reader's sums are stored once, in the list's order, into a PANEL a read group in shared
  memory; the drain warps walk the panel as a ring and add each line at its token's output line (Blake, 2026-11-25: "keep
  a contiguous panel of data to drain per group, in like a ring, that drain just loops through in the background and
  sends as atomics"; "instead of having to read and write back, we just store the results and let drain take them"). The
  adds follow the live readers, so the traffic follows the density, and a full ring holds the readout back (R22).
  MEASURED ([`lab/drain_rate.md`](../lab/drain_rate.md)): an SM takes a 128-byte line of adds about every 9.6 cycles,
  whatever the warps issuing. NOT BUILT in this form.
- SHARED MEMORY IS CONFLICT-FREE BY CONSTRUCTION ([`KERNEL_STANDARDS.md` section 30](../KERNEL_STANDARDS.md#s30)): the
  layout picks every address a value line, a coefficient tile or a panel entry is stored at. NOT DESIGNED: the
  listing's compaction, where a lane's place follows the counts before it.

## The CTA

512 threads at the multiprocessor's whole register file ([`lab/carry_token.md`](../lab/carry_token.md)):

| the role | threads | registers a thread | what it holds |
|---|---|---|---|
| a FOLD warpgroup a box, two | 128 each | 176, the lab's split; the 128 of the accumulators not yet set aside | the box's state, 16 accumulator sets of 8; it lists its groups, issues its value lines' copies, loads and expands its entries' coefficients and steps them |
| the READOUT warpgroup | 128 | 104, the lab's split | a pass's 8 slots' sums, 64 a thread, and two passes of entries and rows on their way; who lists its readers is the climb's |
| DRAIN warps, four | 32 each | 56, what the file leaves the other two (`Registers<Bt, FOLD, READ>::kDrain`) | a batch of the panel's lines; a reader's output line is the CTA's lists' |

The registers are the lab kernel's split, the one the library's code is compiled at ([what it does today](#today)); the
kernel's own is the climb's, the listing included.

A warpgroup's registers are set once, at its role's head; two counts in one warpgroup hang the CTA. A hand-off
between roles is a named barrier, the producer arriving and the waiter syncing ([`internals/carry/carry_kernel.md`](../internals/carry/carry_kernel.md#handoff)). Shared memory, through the one layout ([`internals/common/smem_layout.md`](../internals/common/smem_layout.md)): a fold's step tiles of value lines, the lists, the two folds' images, the readout's coefficient
tiles, the panels' ring.

A STEP IS NEVER WIDER THAN 64 COLUMNS (R25). THE SKELETON'S fold is the group of four digits alone: a token's value
lines once, its row the coefficients of the group's digits it is live on and zeros, a step 16 tokens by 64 columns,
and a group's steps a loop on its list's count whose test is a warp vote. The group a step lays out is its level's, from the side's density
([the call's shape](#the-calls-shape)); the step shapes that execute a group are the climb's.

## A window

1. THE IMAGE. Each fold warpgroup publishes its state as of the window's start, bf16, a tile group at a time behind
   the readout's read of the window before.
2. THE READOUT, a half of the read digits at a time: the wait on the half's tile groups, then its passes, a loop on
   its lists' count (a warp vote). <a id="readout-form"></a>IT IS THE FOLD MIRRORED (RULED 2026-11-26; Blake: "if we
   are doing 64 always anyway, no need to revisit register fed at this point, lets just go with what we know and is
   safe, since it also mirrors the fold more closely so its easier to get right"): the readers' coefficients expanded
   into a coefficient tile in shared memory, the readers on the step's N, the published image the other operand with
   the 64 channels on M, both in shared memory ([the carry's operands](#fold-operands)); the register-fed form, coefficients as A from the warps' registers, is neither built nor
   measured again unless it is reopened. A pass: a thread expands a reader's 16 bytes on a box by its byte on its digit
   to its two lines of a coefficient tile; 16 steps, a slot's image tile by its coefficient tile on each box, into
   one accumulator; the sums to a panel as f16 pairs; the drain warps add each reader's line at its token's.
3. THE FOLD. EACH WARP KEEPS ITS OWN SETS, a round of 32 tokens at a time: its list, its round's copies issued, the
   round before's coefficients expanded, the wait on that round's landing. THE WARPGROUP MEETS A ROUND: a tensor step
   is a warpgroup's instruction and its accumulator the 128 threads', so after each round the fold's four warps meet
   at the fold's barrier and issue the steps of all four warps' tiles (the form the owner took of two, 2026-11-25: "1 A
   2 sounds fine"; the other, all four warps on one set at a time, leaves a small set's tiles mostly empty, each warp
   holding a quarter of a few tokens, and runs up to four times the steps). A tile of rows is a tenant the copies write
   and the steps read (R21): its completion edge is the wait on the landing, and its release edge the barrier behind
   the last step that reads it, before which no copy into it is issued -- two rounds of rows a warp, so the next
   round's lines land while this one's steps run. <a id="no-ping-pong"></a>THE TWO FOLD WARPGROUPS DO NOT TAKE
   TURNS on the tensor pipe (RULED 2026-11-29; Blake: "ideally that is handled by each warp pipelining itself and
   preloading it snext operand instead o actual ping pong"): each warp pipelines itself, its next round's operands
   preloaded while its steps run. BUILT: the lists, the rounds' copies and the coefficients; NOT
   BUILT: the meet and the steps.

MEASURED of the composed window ([`lab/carry_token.md`](../lab/carry_token.md), the two readouts' timelines and the
readout's pass by phases): the folds wait on the readout's read of their tile groups; with the fixed readout the drain
waits on a panel filled about half a window, and with the listed readout the drain is busy most of it and the readout
waits longer on a panel drained -- the read side's chain is the readout and the drain together. The listed forms run
more instructions in both roles (the page's static counts) and are slower in each phase the page splits.

## Entry and exit

A CTA loads its boxes from the state's plane at entry and stores what it wrote at exit
([`ARCHITECTURE.md` section 3](../ARCHITECTURE.md#3-the-state)). MEASURED apart from the carry
([`lab/state_move.md`](../lab/state_move.md), [`lab/state_image.md`](../lab/state_image.md)); not composed with it.

## The scales, the den and the output's line

- THE SCALES. A row's bytes are multiplied by the row's fp32 scale where its coefficient is formed, on both sides: a
  read row is a simplex's ([`api.md`](../api.md#simplex)), so a reader's weights sum to one up to the digits' rounding
  and its readout is a weighted average of state entries. The values are raw bf16, `v_proj`'s output as it is, with no
  scale ([`api.md`](../api.md#values)). No lab ran on scaled operands: it is built with the kernel and checked against
  the oracle.
- THE DEN is the same recurrence on ones: the fold's mass by steps whose A is the coefficient tile, a brick more of
  each image tile, a column more of the readout's step, a word more of a panel row and an add more of the drain.
  MEASURED in the digit form at 5 to 6% of a window ([`lab/carry_window.md`](../lab/carry_window.md)); not in the
  packet form.
- <a id="output-line"></a>THE OUTPUT'S LINE across CTAs is fp32, or one f16 line a CTA a token scaled by a power of
  two from a coarse bound (R17), and THE CHOICE IS MADE ON THE DEVICE, A CALL AT A TIME. Every CTA computes the same
  piece count `K_max = prod_l B_l / min(g_l, e_l)` from its carve and the call's live digits -- `B_l` a level's width,
  `g_l` its group and `e_l` the carve's extent on it -- and takes f16 where `K_max` is at most about 150 and fp32 above:
  the switch point is where the f16 running sum's rounding leaves the bf16 class. The carve writes the choice where
  the finish reads it. The host allocates the transient output-sum buffer at fp32 size, so the launch and a graph
  capture depend on no device value; an f16 call writes and reads half of it, so the choice costs memory, never
  traffic, and a sparse call keeps the f16 line a static worst-case carve would force to fp32.
- THE BOUND IS PER CHANNEL: `max|S_entry, ch| + growth[ch]`. The state carries `max|S|` a (batch, head, channel),
  kept by each CTA's per-channel atomic max at write-back. `growth[ch]` is the sum over the segment's tokens of
  `|v[t, ch]|` times the token's largest write coefficient (its gain times its write rows' scales' product): the
  producer emits it a segment, an fp32 `[B, H_w, d_v]` input beside the masks and the densities. The bound holds
  because a read row is a simplex's, so a readout never leaves the state entries' range. NOT MEASURED: the bound's
  error on any cell. NOT BUILT: the producer's growth, the state's `max|S|`, the choice.
- THE FINISH. `num` and `den` are summed in fp32 or on the f16 line, and a finish step divides and writes the op's
  `y` once, in bf16 ([`api.md`](../api.md#output)). It is likely a tiny kernel of its own; a last-arriver finisher in
  the carry's CTAs is the other form, a free axis. NOT BUILT.

## Target

<a id="target"></a>THE CARRY'S TARGET IS THIS DESIGN'S HARDWARE FLOOR WITH EVERY UNIT PERFECTLY OVERLAPPED, approached
as closely as the build can (Blake, 2026-11-15: "we want to hit the floor of the current design's hardware when
perfectly overlapped, as close as possible"). The floor is the binding unit's time a CTA window for the work this
design issues -- the shared-memory pipe, the issue slots, the output's adds, the tensor pipe -- read from the model
that reproduces the kernel's measured timeline ([`KERNEL_STANDARDS.md`](../KERNEL_STANDARDS.md#stepped)), no phase
idling the binding unit ([section 28](../KERNEL_STANDARDS.md#s28)). Going
under it by changing the design is not the climb's aim: the climb removes what keeps the units from overlapping.

## The order of the build

Skeleton first ([`KERNEL_STANDARDS.md` section 19](../KERNEL_STANDARDS.md#s19)): every component below as a stub with
its real signature, shared-memory tenants and barriers, the composition correct in shape; then one component at a
time, each exact against the fp64 oracle at the skeleton's cell before the next.

1. The prefill launch function (its carve, units and window are built: [`internals/common/plan/prefill_launch.md`](../internals/common/plan/prefill_launch.md)): the carve, the folds' split, each side's loop order, the schedule, the window and
   the grid, from the descriptor's facts alone, and the workspace's layout.
2. The mask-preparation pass ([`mask-preparation.md`](mask-preparation.md#the-mask-preparation-pass)), reduced to each side's leaf
   groups' mask words and counts.
3. The carry's skeleton at the cell, then its components, the state zero at entry: the lists; the value lines' fetch;
   the coefficients; the fold's steps; the image; the readout; the panel and the drain -- `num` exact at the skeleton's
   cell; then the scales; then the den.
   WHERE THE BUILD STANDS ([what the library does today](#today)): step 2 is built, and step 3 through the
   coefficients -- the skeleton, the lists, the value lines' fetch and the coefficients, exact on a device against
   the lab's host checks ([`lab/carry_supply.md`](../lab/carry_supply.md)), not yet against the oracle, which needs
   `num`.
4. The intra beside it ([`lab/intra_window.md`](../lab/intra_window.md)), and the op's two halves against
   `tests/oracle/test_prefill_vs_oracle.py`; then the producer.
5. The state at entry and exit, over the dense plane.
6. The contract's width: value widths, level widths, depth 3 and 4, every pattern of listed and whole levels (R10).
7. The climb.

## Answered in the kernel, not before it

- OVERLAP INSIDE A WARPGROUP: the next pass's or packet's work begun under the steps in flight (the lab's declared
  wait-after-issue debt).
- UNEVEN HALVES: what a fold waits where its box's lists are quiet and its neighbour's busy; the split along a level
  walked whole is its alternative (R20).
- THE LISTING: who runs it, in what registers, its inline count and a compaction free of bank conflicts; what its
  cost at the full grid is made of. Reader lists written once a head by another kernel are NOT A FALLBACK the build
  may take (Blake, 2026-11-23: "if we run into that you need to stop nad let me know before doing it").
- THE MEMORY PATH'S BUDGET: the value lines' fetch, the coefficient rows' loads and the drain's adds share an SM's one
  path; by the lab's rates the drain's adds are the largest of them.
- THE REGISTERS' SPLIT between the folds, the readout and the drain, the listing included.
- A PATTERN THAT IS SLOW (Blake, 2026-11-25: "we shouldn't overfit on one pattern, it's supposed to be generic. And if
  some patterns are bad, it's because those patterns themselves are bad, not the kenrel"): the kernel is one generic
  form for every pattern of masked and whole levels; how slow a pattern is decides whether it is worked on.
- THE READ SIDE'S COEFFICIENT FORM (RULED 2026-11-14, chosen by measurement): a reader's byte on its digit multiplied
  into its coefficients, as built, or applied to its sums after the step.

## Blackwell

NOT STATED. No blackwell carry is designed and no blackwell card measured (R25's step shape is hopper's).
