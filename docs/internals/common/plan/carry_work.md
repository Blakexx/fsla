# The carry's work function and its carve (`csrc/fsla/src/common/plan/carry_work.h`)

THE CARVE OF [the carry's 2026-11-29 form](../../../architecture/hopper-carry.md#carve), as ONE C++ TEXT for the host and the device
(`FSLA_CARRY_FN`: `__host__ __device__` where the CUDA compiler reads the file, nothing in a host tool): the work a side's execution tile
does a (CTA, window), stream by stream on the card's rates; the tile rule; the search over every box shape that fills the leaf budget;
the call's floor with its wave tail. It is the desk model ([`measure/floors/carry_model/`](../../../../measure/floors/carry_model/desk.py):
`desk.py`'s `best_box`, its tile costs and `refine.py`'s) in C++, and reproduces it cell for cell
([below](#reference)). Nothing reads it yet but `plan_tool --carry-carve` ([`plan_tool.md`](plan_tool.md)) and the lab's
[`carry_carve`](../../../lab/carry_carve.md): NOT BUILT, the matcher's half on the host, the kernel's read of the carve from the
workspace, the floor gate pricing the same function through warpline. The carry's kernels still take
[`cta_carve.h`](cta_carve.md)'s carve.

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
32.009 cycles, [`wgmma_rate`](../../../lab/wgmma_rate.md), [`wgmma_width`](../../../lab/wgmma_width.md)), the shared-memory port's 128
bytes a cycle, a landed 128-byte line (0.50), an L2-hit sector (1.58 / 4) and line (1.0, ESTIMATED), a `stmatrix` wavefront (1.0)
([`smem_rates`](../../../lab/smem_rates.md)) and a byte of output adds (19.2 / 256, [`drain_rate`](../../../lab/drain_rate.md)).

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
(`CarryMask`, [below](#masks): `kLevelPass` or `kNoPass`, the two of `desk.py`'s `MASK_FORMS`; the choice
[OPEN](../../../architecture/hopper-carry.md#mask-pass)) and the FOLD CAP (a fold tile's leaves at most).
`carry_ruled_form(budget, mask)` is the form's ruled parts: refined, square, a cap of half the budget (one fold warpgroup's
accumulators), and the mask's form the caller's. The other forms are there because the desk prices them side by side
([`layouts.py`](../../../../measure/floors/carry_model/layouts.py)'s two supply layouts), and the floor gate is to price the same.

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
the counts beside them (steps, lists, listed tokens, the adds' lines, the supply's instructions; the readout's `kmax` and `f16`, the
[output line's](../../../architecture/hopper-carry.md#output-line) choice). <a id="read"></a>Each is `desk.py`'s
`fold_tile_cost` / `read_tile_cost` / `publish_cost` or `refine.py`'s `fold_cost` / `read_cost`, term for term in the same order of
operations, given the tile's share `P` and its binomial (`carry_fold_at`, `carry_read_at`; `carry_fold` and `carry_read` compute both;
`kRefined` compiles the refined supply's alone, the device's form). `carry_binding` is the binding stream and its cycles, issue and L2
read at the reciprocal of the issue rate and of the cell's row (`CarryScales`, `carry_l2_row`; a tie the first in `CarryStream`'s
order); `carry_below` asks only whether a work binds below a value, every stream below it, no maximum formed.

<a id="keys"></a>A TILE'S SHARE `P` is a product over levels, and tiles share it: a dense level's factor is 1 whatever its extent, and
levels of one density have one factor function. A tile's KEY (`carry_key_tile`) drops its dense levels' extents and sorts its extents
among the levels of one density; `carry_p_tile` multiplies the key's factors in the levels' order, so every tile of a key has the
key's `P` bitwise and a side prices a density product once -- 18 sums at the design cell for its 98 entries, 85 at four sparse levels
of 16 for 790. A factor `1 - (1 - p)^t` is taken by squaring (`t` a power of two; `carry_live_share`), no `pow`.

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
as `desk.py`'s `solve` grows them, taken a ROUND at a time (`CarrySolver`, `carry_solver_round`): six grows, the readout's first
against the image alone, then the fold's over the folds' half (`carry_fold_box`), each against the image and the other side's latest
tile. A grow starts from its side's FREE TILE (`carry_free_tile`: doubled along the first level in the side's density order with room
while within the step's granularity -- a fold tile below 64 leaves, a readout tile below 16 or whose next doubling still holds at most
64 readers), the box's alone, so taken once a box a side. A round prices the stage's tile and every level's doubling with room and
takes the first in the side's order (`carry_density_ranks`: densest first, a tie the higher level) that lowers the CTA's binding total
-- the tile one doubling at a time would take -- and a grow ends where none does. A grow whose input (the other side's tile) is the
one its side's previous grow saw would repeat it, and the grows after it would repeat theirs, so the solve ends there: at most 17
rounds a box on the desk's cells (`plan_tool`'s `most_rounds`), 4 grows at most. `carry_search` solves EVERY BOX OF THE SEARCH and
takes the least binding cycles, the first in code order on a tie. A box of the search (`carry_box_at`) is a code's shape -- an extent's
bits a level, level 0 the most significant, the order `itertools.product` walks -- whose extents fill the box's leaves and which
holds the storage-innermost level at 16 digits or its whole width (R20; the state's hard rule). Every one of them takes a PRICER, a
tile's work by side and code: `CarryDirect` calls the work function (the host); `CarryTable` reads THE TABLE the device's threads fill,
an entry a side's code (`carry_table_at`: 64 bytes, the five streams, the tile's share and, at a key's code, its binomial; `CarryItem`,
`CarryKeySum` and `carry_entry` are its items). On the host the two give the same search on every cell, bit for bit (`plan_tool`'s
`tables_agree`).

<a id="register-shaped"></a>REGISTER-SHAPED (as [`cta_carve.h`](cta_carve.md#register-shaped)): what the device calls is straight code.
A loop over levels, a chunk's 16 terms or a free tile's doublings (6 the fold's, 12 the readout's, `kCarryMaxLeafBits`) is unrolled
(`FSLA_CARRY_UNROLL`) and every choice in it a select, a conjunction or a blend, never an index chosen at run time (the compiler turns
`l == inner ? a[l] : x` back into `a[inner]`, a stack frame) and never a short-circuit or a ternary around an expensive arm (a branch
and a join); a power of two's log2 is the count of its leading zeros on the device; a division by a power of two a shift. The lab's kernels keep no stack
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
relative 1e-9; and on the same cells today's carve's box, the low coefficients and no mask pass solved on a given box, and
test_desk.py's tiles and three more priced in both mask forms. The largest relative difference over all of it is 5.8e-12, the
binomial's (`python test_carry_work.py <plan_tool>` prints the table). The desk holds the box rule too (`desk.boxes`,
`desk.storage_inner`).

## <a id="device"></a>On the device

The lab's [`carry_carve`](../../../lab/carry_carve.md) runs the search in one CTA of 512 threads, the table in shared memory: the keys
(a thread a side's code: its share, a key's span; the chunks and the boxes claimed in thread order by one scan of the CTA), the chunks
(a thread a chunk), the joins (a thread a key), the entries (a thread a side's code), the free tiles (a thread a box's side), then a
lane a box, a round at a time until a vote says every solve has ended, and the least by one warp's shuffles; checked against the
host's search. ITS COST IS PREDICTED, NOT MEASURED, from the SASS of the build before the no-pass reads, its re-read owed ([the page](../../../lab/carry_carve.md#prediction)): about
7,500 cycles a call at the design cell (2.5% of its desk floor), 4,800 to 18,500 over the desk's cells -- within 3% of the floor at 6 of
the 12 and 3.1 to 9.8% at the other six. The boxes' rounds are the most of it (a lane a box: 173 to 250 instructions a round); OPEN,
the next cuts: a box's candidates across lanes or pointer-jumping over its tile lattice, the shares from a factor table, the code's
digits by a multiply-shift.
