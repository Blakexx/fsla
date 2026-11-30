# The carry's work function and its carve (`csrc/fsla/src/common/plan/carry_work.h`)

THE CARVE OF [the carry's 2026-11-29 form](../../../architecture/hopper-carry.md#carve), as ONE C++ TEXT for the host and the device
(`FSLA_CARRY_FN`: `__host__ __device__` where the CUDA compiler reads the file, nothing in a host tool): the work a side's execution tile
does a (CTA, window), stream by stream on the card's rates; the tile rule; the search over every box shape that fills the leaf budget;
the call's floor with its wave tail. It is the desk model ([`measure/floors/carry_model/`](../../../../measure/floors/carry_model/desk.py):
`desk.py`'s `best_box`, its tile costs and `refine.py`'s) in C++, and reproduces it cell for cell
([below](#reference)). THE PLANNING LAUNCH RUNS ITS SEARCH ON THE DEVICE once a call ([`carry_plan_kernel.md`](../../carry_plan/carry_plan_kernel.md#search)),
`plan_tool --carry-carve` ([`plan_tool.md`](plan_tool.md)) on the host, and the lab's [`carry_carve`](../../../lab/carry_carve.md) times the device's.
The carry reads the plan's record at its entry ([`carry_entry.md`](../../carry/carry_entry.md)). NOT BUILT: the matcher's comparison of arms on the host
([`prefill_launch.md`](prefill_launch.md#arm)), the floor gate pricing the same function through warpline.

Symbols: `W` the window, the card's (`CarryRates::window`, `kCarryCardWindow`: the tree's one statement of it, [`levels.h`](levels.md)'s `window_of_cc`, 1,024 tokens on hopper); a TILE is `t[l]` digits a level, `L` its leaves, a power of two a level; the
BOX is the CTA's extent a level, its leaves `min(N, budget)` (`carry_box_leaves`, `N` the state's leaves); `p[l]` a side's density on
level `l`, a share of its digits; `P(t) = prod_l (1 - (1 - p[l])^t[l])` the share of a window's tokens live on a tile
(`carry_p_tile`, the [declared assumption](../../../architecture/hopper-carry.md#the-calls-shape)).

## <a id="rates"></a>The rates

`CarryRates` is every rate the work function prices with, and `carry_card_rates()` is THE ONE ACCESSOR of them, so the numbers' source
changes in one function. Its source is RULED (2026-11-29, Blake: "if we want warpline to expose shared, standard hardware facts other can
use, thats fine, it should be done in a correct, generic way that is decoupled from its existing moduels that they, and generic consumers
just use. then its fine for us to use those in our descriptor system"): warpline's public facts module, which fsla's hardware descriptor
reads. NOT BUILT: the descriptor carries no rates yet, so the accessor returns the desk's numbers as literals, the H100 80GB HBM3's --
the window from `window_of_cc` (no copy of its own); from warpline's card rows the SM count, the clock (2.04 GHz), the issue rate (3.18056 warp instructions a cycle), the HBM read row and
the four `l2.shared` rows; from the lab's records the rest: the step a channel share (the step's N 8 / 16 / 32 / 64: 18, 20, 24 and
32.009 cycles, `data:records/fsla/measure/lab/wgmma_rate.run/20261111T045443Z-23fc4ac0/output.json`, [`wgmma_width`](../../../lab/wgmma_width.md)), the shared-memory port's 128
bytes a cycle, a landed 128-byte line (0.257304, a `cp.async.cg` line) and an L2-hit sector (1.183222 / 4, an `ld.global.cg` line's
quarter), both the H100's [`smem_rates`](../../../lab/smem_rates.md) record (`data:records/fsla/measure/lab/smem_rates.run/20261115T223226Z-d0b5016e/output.json`,
as the desk's `LAND` and `LDG_SECTOR_LOW`), an L2-hit line (1.0, ESTIMATED; the same record's `ld.global.cg` line is 1.18), a `stmatrix` wavefront (1.0)
and a byte of output adds (19.2 / 256, `data:records/fsla/measure/lab/drain_rate.run/20261112T015827Z-bc35ef7c/output.json`). The same record prices a `cp.async.ca` line of 16 bytes a lane at
1.25 (`land_ca_line`, [the supply's landing](#supply)); the supply's `ca` copies are 4 and 8 bytes a lane, priced at it, ESTIMATED: their rows are
[`smem_rates`](../../../lab/smem_rates.md)' narrow forms, written and not run. The `stmatrix` wavefront's 1.0 is the H100's 16-byte-a-lane `st.shared.v4` (1.00 a
wavefront, the same record); `stmatrix` itself has no row there.

## <a id="cell"></a>The cell and the arm

`CarryCell` is what the search reads of a call: the levels' widths in the declared order and `inner`, the STATE'S STORAGE-INNERMOST
level (the format's order, [`state.md`](../../state.md#level-order): the level the most parties read dense, a tie the later), each
side's density a level (`carry_density`: a byte `b` is `(b + 1) / 256`, a level-side with no mask whole), `heads` read heads of one
write head, `tokens`, and THE ARM the host's matcher picks: the CTA's channel share `dv` (the step's N, 8 to 64) and its leaf budget
`budget`, `carry_leaf_budget(dv)` = the two folds' accumulators over `dv` (512 leaves at 64, 1,024 at 32). The split is RULED
(2026-11-29; Blake: "\"Record the search split\" ok"): the host picks the arm, the leaf count and the grid; the device picks the box and
each side's tile from the call's densities, once a call ([the architecture](../../../architecture/hopper-carry.md#carve)).

## <a id="forms"></a>The forms

`CarryForm` names the form a tile is priced in: the SUPPLY (`kRefined`, the light supply's staged layout of
[the CTA](../../../architecture/hopper-carry.md#the-cta), `refine.py`'s; `kSelf`, `kSelfLow` and `kStaged`, `desk.py`'s coefficient
forms `high`, `low` and `staged`), the MAPPING of a fold warp's rows (`kSquare` or `kLine`, `refine.py`'s, OPEN), THE MASK'S FORM
(`CarryMask`, [below](#masks): `kLevelPass` or `kNoPass`, the two of `desk.py`'s `MASK_FORMS`; the form RULED is the planning launch's
per-level range words, `kLevelPass`, [the mask form](../../../architecture/hopper-carry.md#mask-pass)) and the FOLD CAP (a fold tile's leaves at most).
`carry_ruled_form(budget, mask)` is the form's ruled parts: refined, square, a cap of half the budget (one fold warpgroup's
accumulators), and the mask's form the caller's. The other forms are there because the desk prices them side by side
([`layouts.py`](../../../../measure/floors/carry_model/layouts.py)'s two supply layouts), and the floor gate is to price the same.

<a id="fold-cap"></a>THE LARGEST FOLD TILE THE KERNEL HOLDS (`kCarryFoldTileMost`, 256 leaves on sm_90): the carry's fold compiles a share of one or
two 64-leaf blocks a fold warpgroup ([`carry_fold.md`](../../carry/carry_fold.md#role)), so a tile past 256 leaves has no form; the fold's
header asserts the fact against its forms and against the ruled form's cap, half the budget (256 at 64 channels). The carry's launch, which is to
refuse a form whose cap passes the fact, is NOT BUILT; nor is the cap read from the compiled forms (Blake, 2026-11-30: "the fold tile's cap is the
one found"): the ruled form's cap is half the budget.

<a id="masks"></a>THE MASK'S TWO FORMS are priced in every supply's list, on both sides (a read head's masks as the fold's): what
differs is how the supply makes a (tile, window)'s 32 list words, a word 32 tokens; the popc, scan and compaction after them are the
same. WITH A PER-LEVEL PASS (`kLevelPass`) it reads a range word a level (a lane a word: 4 sectors, `ldg_sector` each, 128 L2
bytes) and ANDs them, 2 instructions a level. WITH NO PASS (`kNoPass`, `carry_no_pass`, `desk.py`'s `no_pass_reads`) it reads the
producer's masks itself, in their token-packed layout ([`fsla/routing/masks.py`](../../../../fsla/routing/masks.py): int32
`[B, H, ceil(T / 32), width_l]`, a word 32 tokens at one digit, a token word's digits contiguous): a masked level's tile range is
`t_l` contiguous words a token word, read along the window's rows, a 16-byte load a lane (`ceil(t_l / 4)` loads); a lane's words
ORed (a three-input LOP3 a 2 more), past 4 digits ORed across the token word's lanes (a shuffle and a LOP3 a halving) and moved to
its lane (a shuffle and a select), past 128 digits a lane's loads ORed first; the levels ANDed as the range words are. ESTIMATED: a
load's shared-pipe cost is the distinct 128-byte lines its lanes touch, `ldg_line` each (a token word's range its own line when its
row is 128 bytes or more, the rows' lines shared below that); its L2 bytes its sectors, `ceil(t_l / 8)` a token word. A DENSE
level-side has no mask and neither form reads one; both price it as the per-level pass prices its word, so the forms differ only on
the masked levels. Not priced in either: tiles sharing a range re-read its words. `CarryMaskReads` is the no-pass reads a
(tile, window): the list's instructions more than the per-level pass's, the pipe's cycles, the L2 bytes.

## <a id="fold"></a>A side's work

`carry_fold(cell, rates, form, t)`, `carry_read(...)` and `carry_publish(cell, rates)` return a `CarryWork`: the five streams'
totals a (CTA, window) -- `cost[kCarryTensor]`, `[kCarrySmem]` and `[kCarryDrain]` in cycles, `[kCarryIssue]` in warp instructions, `[kCarryL2]` in bytes -- and
the counts beside them (steps, lists, listed tokens, the adds' lines -- a reader's fp32 line, [the output's
line](../../../architecture/hopper-carry.md#output-line) -- and the supply's instructions). <a id="read"></a>Each is `desk.py`'s
`fold_tile_cost` / `read_tile_cost` / `publish_cost` or `refine.py`'s `fold_cost` / `read_cost`, term for term in the same order of
operations, given the tile's share `P` and its binomial (`carry_fold_at`, `carry_read_at`; `carry_fold` and `carry_read` compute both;
`kRefined` compiles the refined supply's alone, the device's form). `carry_binding` is the binding stream and its cycles, issue and L2
read at the reciprocal of the issue rate and of the cell's row (`CarryScales`, `carry_l2_row`; a tie the first in `CarryStream`'s
order); the two reciprocals are `carry_rcp`'s (the host's `1 / x`, the device's approximation and two Newton steps: no IEEE division on the device).

<a id="supply"></a>THE LIGHT SUPPLY'S ISSUE (`carry_supply_tile`, `refine.py`'s `supply_tile`) a (tile, window) is its SASS's price, read off
the static counts at the design cell ([`../../carry/carry_supply.md`](../../carry/carry_supply.md#budget)) and within 10% of them there: the
bookkeeping a tile (146 a fold ring's, 133 a read ring's, with the range words' prefetch) and a slot (79 and 41, with the tile-major rows'
slot places), the lay's trips at the expected longest of 32 lanes, the value lines and each level's copies a half (7 a level, with its line
in the tile-major rows, [`../../carry/carry_supply.md`](../../carry/carry_supply.md#rows)). ESTIMATED
AT ONE CELL: two levels and two read heads; its terms a level and a head are extrapolated, unmeasured, to the three- and four-level cells and
the eight-head ones. A STAGED ROW LANDS (`carry_staged_landing`) at the record's two lines: a wide level's 16-byte `cg` chunks at 0.257, a
narrow level's word and every scale by `ca` at 1.25 (the 16-byte-a-lane copy's line: ESTIMATED for these 4- and 8-byte copies). The supply's issue enters the issue stream; on the CTA's four supply warps it is 19 to
28% of the window at the desk's two-level cells, the read ring's one warp 24 to 76% (`refine.py`).

<a id="keys"></a>A TILE'S SHARE `P` is a product over levels, and tiles share it: a dense level's factor is 1 whatever its extent, and
levels of one density have one factor function. A tile's KEY (`carry_key_tile`) drops its dense levels' extents and sorts its extents
among the levels of one density; `carry_p_tile` multiplies the key's factors in the levels' order, so every tile of a key has the
key's `P` bitwise and a side prices a density product once -- 18 sums at the design cell for its 98 entries, 85 at four sparse levels
of 16 for 790. A factor `1 - (1 - p)^t` is taken by squaring (`t` a power of two; `carry_live_share`), no `pow`. THE FACTOR TABLE
(`carry_side_factors`, `carry_side_factor`): a side's factor at each level and extent `2^b`, b 0 to 8 (`kCarryFactors`), 72 numbers a
call for both sides, each taken by squaring once; `carry_p_key` multiplies a key's factors from it in the levels' order, the same
numbers in the same order as `carry_p_tile`, so the two are bitwise one (`plan_tool`'s table takes its shares from the table and
`tables_agree` holds on every cell). A table item (`carry_item`) reads its share there.

<a id="codes"></a>THE CODES (`CarryCodes`, `carry_codes_of`): a shape's code is its extents' bits a level in mixed radices, level 0
the most significant, a level's radix its width's bits and one (at most 9), its weight the radices after it. A DIGIT IS TAKEN BY A
MULTIPLY AND A SHIFT (`carry_digits`): `(n x magic) >> 16`, `magic` = ceil(2^16 / radix) (`carry_magic`), exact for every `n` below
2^16 / 8 -- a code is below 9^4, a lattice's node below 3^4 -- where a division by a radix chosen at run time is a slow sequence on
the device. The device's magic is 2^16 times the reciprocal's approximation rounded up: the ceiling, or one past it where the radix
is a power of two -- the reciprocal is within 2^-7 of the quotient, which is whole or at least a ninth from the next integer -- and both take every digit below 2^16 / 8 exactly (`test_carry_work.py` checks every number, radix and magic).
A cell's codes are taken once a call (the lab's kernel takes them as a parameter).

<a id="binomial"></a>THE BINOMIAL, `carry_e_ceil(n, p, k)` = `E[ceil(X / k)]` for `X ~ Binomial(n, p)`, `k` the step's granule (16 a
fold step's rows, 64 a readout step's): THE SPAN (`carry_e_ceil_span`) is eight deviations a side and seven terms more above, for a
small mean's skew, never wider than the desk's twelve; the narrowed sum is held to the desk's by the 72 searches [below](#reference). The sum is over the span's
own mass (renormalized), in CHUNKS of 16 terms from a multiple of 16 (`kCarryChunk`), so `ceil(x / k)` is one value over a chunk but
at its first term (`carry_chunk_value`). A chunk (`carry_chunk`) is a backward Horner of exact fractions: a term's ratio to the next
is `(n - x) / (x + 1) * p / (1 - p)`, its numerator and denominator kept apart, one reciprocal a chunk, none a term; a term at `hi` or
past it has ratio 0. The chunks join from the top (`carry_join`), each chunk's weights relative to its first term and its next
chunk's first weight its ratio. No log-gamma, no exponential, no division a term; the device's reciprocal and root are the
approximations' and two Newton steps (`carry_rcp`, `carry_sqrt`), the host's the library's. A chunk's fractions stay in range: its
denominator at most `(n + 1)^16`, about 1e63 at eight read heads, its weights' ratio at most about 1e263 at the extreme `p` of
1 - 2^-53 (`plan_tool` takes 1 to 8 read heads, the interface's).

## <a id="tile-rule"></a>The tile rule and the search

[The execution tile's rule](../../../architecture/hopper-carry.md#the-execution-tile) as `desk.py`'s `grow` states it, a box's tiles
as `desk.py`'s `solve` grows them, a GROW at a time (`CarrySolver`): six grows, the readout's first against the image alone, then the
fold's over the folds' half (`carry_fold_box`), each against the image and the other side's latest tile (`carry_solve` runs them as
three pairs, a readout's and a fold's; `carry_solver_grown<SIDE>` moves the solve on). A grow starts from its side's FREE TILE
(`carry_free_tile`): the PREFIX of its first K doublings (`carry_prefix`: the k-th prefix fills the levels in the side's density
order, `carry_density_ranks`, densest first, a tie the higher level, each to its extent -- the tile k doublings of the first level
in the order with room make), K the prefixes free from the first within the side's room (`carry_side_box` takes a side's extents and order, `carry_side_room` its extents' bits and its
cap's) -- a fold's first 6 (below 64 leaves), a readout's while below 16 leaves or its doubling still holds at most 64 readers, each
prefix's test apart from the others (`carry_read_free_at`; the host's in turn, `carry_box_free_tile`, the device's a lane each and a ballot, one `carry_free_tile` taking the tests either way), the box's alone, so taken once a
box a side. THE GROW IS A WALK ON ITS TILE LATTICE (`CarryLattice`, `carry_lattice`): the tiles between the free tile and the side's box
within its cap, a node's offsets a level past the free tile (`span` the most), numbered in mixed radices; every node's BINDING
(`carry_node_binding`: the CTA's binding cycles with the node's tile's work and the other side's latest) is priced at once, each
node's NEXT (`carry_node_next`) is its first doubling in the side's order with room whose binding is lower -- one round of the rule:
every stream below a binding is the largest below it, so the round's test is the bindings' -- else the node, and three jumps
(`kCarryJumps`, each node's next replaced by its next's next) take the free tile to the walk's end, which a readout reaches in at
most 8 doublings past its free tile and a fold in 5 (`kCarryGrowDepth`): THE TILE ONE DOUBLING AT A TIME WOULD TAKE, WHATEVER ITS
ROUNDS (`carry_grow`; at most 81 nodes, `kCarryNodes`, 4 to 18 on the desk's cells). A grow whose input (the other side's tile)
is the one its side's previous grow saw would repeat it, and the grows after it would repeat theirs, so the solve ends there: 3 or
4 grows a box on the desk's cells (`plan_tool`'s `most_grows`; `most_nodes` the largest lattice). `carry_search` solves EVERY BOX
OF THE SEARCH and takes the least binding cycles, the first in code order on a tie. A box of the search (`carry_box_at`) is a code's
shape -- an extent's bits a level, level 0 the most significant, the order `itertools.product` walks -- whose extents fill the
box's leaves and which holds the storage-innermost level at 16 digits or its whole width (R20; the state's hard rule). Every one of
them takes a PRICER, a tile's work by side and code: `CarryDirect` calls the work function (the host); `CarryTable` reads THE TABLE
the device's threads fill, an entry a side's code (`carry_table_at`: seven rows, laid out a row at a time over every item so a warp's stores are
consecutive -- the five streams, the tile's share and, at a key's
code, its binomial; `CarryItem`, `CarryKeySum` and `carry_entry` are its items; `kMask` compiles one mask form's entry in, the
device's). The table holds the streams alone. On the host the two give the same search on every cell, bit for bit (`plan_tool`'s
`tables_agree`).

<a id="register-shaped"></a>REGISTER-SHAPED: what the device calls is straight code.
A loop over levels, a chunk's 16 terms or a prefix's levels is unrolled
(`FSLA_CARRY_UNROLL`) and every choice in it a select, a conjunction or a blend, never an index chosen at run time (the compiler turns
`l == inner ? a[l] : x` back into `a[inner]`, a stack frame) and never a short-circuit or a ternary around an expensive arm (a branch
and a join); a power of two's log2 is the count of its leading zeros on the device; a division by a power of two a shift, by a
radix a multiply-shift; a grow's side a template argument, so neither lattice is chosen at run time. The lab's kernels keep no stack
frame and no convergence instruction in a loop ([`carry_carve`](../../../lab/carry_carve.md)).

## <a id="call"></a>The call's floor

`carry_call_floor(cell, rates, total, head_dv, write_heads)` is the call's floor in microseconds: the CTAs are the box's
`N / leaves` a value slice times the slices (`head_dv / dv`) times the write heads, ONE A MULTIPROCESSOR in waves (R15), so each of the
CTA's own streams is its cycles a window times the windows times THE WAVES, over the clock; the L2 row and the HBM row are the device's,
the CTAs' bytes over every SM's rate. The desk's `call_us` spreads a write head's CTA-windows over every SM instead; the two agree up to
the wave tail, waves x SMs over CTAs: 1.03 at the design cell (128 CTAs), 2.06 at its `d_v` 32 (64 CTAs on 132 SMs -- a lone write
head's carry at `d_v` 32 holds half the card). The matcher compares arms by this floor; the box does not change it within an arm.

## <a id="reference"></a>Against the desk model

`measure/floors/carry_model/test_carry_work.py` (the gate's `//measure/floors:carry_model_test`) runs `plan_tool --carry-carve` on every
cell of `desk.cells()` and refine.py's cell at `d_v` 32 in six forms with the per-level pass (self, self low, staged at caps 64 and 256,
refined square and line: 72 searches) and the refined square and line with no pass (24 more): the search's box, the folds' half, both
tiles and the binding stream are the desk's exactly, and the binding cycles, every stream and every count of every side within a
relative 1e-9; and on the same cells a box the search does not pick (the first), the low coefficients and no mask pass solved on a given box, and
test_desk.py's tiles and three more priced in both mask forms. The largest relative difference over all of it is 5.8e-12, the
binomial's (`python test_carry_work.py <plan_tool>` prints the table). The desk holds the box rule too (`desk.boxes`,
`desk.storage_inner`).

## <a id="device"></a>On the device

THE PLANNING LAUNCH'S FIRST CTA runs the search ([`carry_plan_kernel.md`](../../carry_plan/carry_plan_kernel.md#search), the lab's
[`carry_carve`](../../../lab/carry_carve.md) timing it alone) in one CTA of 512 threads, the table in shared memory: the
factor tables (a thread a side's extent), the keys (a thread a side's code: its share from the factors, a key's span; the chunks, the
keys with a sum and the boxes claimed in thread order by one 64-bit scan of the CTA), the chunks (a thread a chunk, its key found by a
search of the keys' first chunks), the joins (a thread a key with a sum, four chunks a trip), the entries (a thread a side's code,
the mask's form compiled in), then a warp a box -- its free tiles a prefix a lane, each grow over its lattice a node a lane, its
bindings and next nodes through the warp's own shared words -- and the least by one warp's shuffles; checked against the host's
search. ITS COST: the SASS-priced prediction ([the page](../../../lab/carry_carve.md#prediction)) was about 5,000 cycles a call at the
design cell, 3,600 to 15,200 over the desk's cells; the H100's stored record (sample `20261129T184046Z-772263-22500115`, 14,331 cycles at the
design) took 2.3 to 3.0 times that on every cell, 1.7 to 2.2 times its recount at the current build (about 6,700 at the design), the missed price
named only in part ([`carry_plan_kernel.md`](../../carry_plan/carry_plan_kernel.md#budget)). OPEN, the next cuts, once the miss is attributed: the
cell computed once a CTA, not by every thread (about 1,500 cycles at two levels), the boxes' prologue (a lattice's fields from the host, the ranks once a call), the keys and the
entries fused or enumerated from the keys alone.
