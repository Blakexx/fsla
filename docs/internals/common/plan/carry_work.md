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

Symbols: `W` the window, the card's (`CarryRates::window`, 1,024 tokens on hopper); a TILE is `t[l]` digits a level, `L` its leaves, a power of two a level; the
BOX is the CTA's extent a level, its leaves `min(N, budget)` (`carry_box_leaves`, `N` the state's leaves); `p[l]` a side's density on
level `l`, a share of its digits; `P(t) = prod_l (1 - (1 - p[l])^t[l])` the share of a window's tokens live on a tile
(`carry_p_tile`, the [declared assumption](../../../architecture/hopper-carry.md#the-calls-shape)).

## <a id="rates"></a>The rates

`CarryRates` is every rate the work function prices with, and `carry_card_rates()` is THE ONE ACCESSOR of them, so the numbers' source
changes in one function. Its source is RULED (2026-11-29, Blake: "if we want warpline to expose shared, standard hardware facts other can
use, thats fine, it should be done in a correct, generic way that is decoupled from its existing moduels that they, and generic consumers
just use. then its fine for us to use those in our descriptor system"): warpline's public facts module, which fsla's hardware descriptor
reads. NOT BUILT: the descriptor carries no rates yet, so the accessor returns the desk's numbers as literals, the H100 80GB HBM3's --
the window (1,024 tokens, the card's, provisional); from warpline's card rows the SM count, the clock (2.04 GHz), the issue rate (3.18056 warp instructions a cycle), the HBM read row and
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
forms `high`, `low` and `staged`), the MAPPING of a fold warp's rows (`kSquare` or `kLine`, `refine.py`'s, OPEN), the MASK FORM (1 or 2,
desk's; the refined form reads the range words, form 2) and the FOLD CAP (a fold tile's leaves at most). `carry_ruled_form(budget)` is
the form the design names: refined, square, form 2, a cap of half the budget (one fold warpgroup's accumulators). The other forms are
there because the desk prices them side by side ([`layouts.py`](../../../../measure/floors/carry_model/layouts.py)'s two supply
layouts), and the floor gate is to price the same.

## <a id="fold"></a>A side's work

`carry_fold(cell, rates, form, t)`, `carry_read(...)` and `carry_publish(cell, rates)` return a `CarryWork`: the five streams'
totals a (CTA, window) -- `cost[kCarryTensor]`, `[kCarrySmem]` and `[kCarryDrain]` in cycles, `[kCarryIssue]` in warp instructions, `[kCarryL2]` in bytes -- and
the counts beside them (steps, lists, listed tokens, the adds' lines, the supply's instructions; the readout's `kmax` and `f16`, the
[output line's](../../../architecture/hopper-carry.md#output-line) choice). <a id="read"></a>Each is `desk.py`'s
`fold_tile_cost` / `read_tile_cost` / `publish_cost` or `refine.py`'s `fold_cost` / `read_cost`, term for term in the same order of
operations. The one difference is THE BINOMIAL, `carry_e_ceil(n, p, k)` = `E[ceil(X / k)]` for `X ~ Binomial(n, p)`: the same terms
(`carry_e_ceil_span`: twelve deviations a side), the first probability from the log-gammas and each next by its ratio, where `desk.py`
takes every term's log-gammas. `carry_binding` is the binding stream and its cycles (issue over the issue rate, L2 over the cell's
row, `carry_l2_row`; a tie the first in `CarryStream`'s order).

## <a id="tile-rule"></a>The tile rule and the search

`carry_grow` is [the execution tile's rule](../../../architecture/hopper-carry.md#the-execution-tile) as `desk.py`'s `grow` states
it: free to the step's granularity in the side's density order (`carry_density_order`: densest first, a tie the higher level), then a
doubling taken while the CTA's binding total falls. `carry_solve` grows both sides in a box against each other's work (the readout
first, two rounds after the first) over the folds' half (`carry_fold_box`); `carry_search` solves EVERY BOX OF THE SEARCH and takes
the least binding cycles, the first in code order on a tie. A box of the search (`carry_box_at`) is a code's shape -- an extent's bits
a level, level 0 the most significant, the order `itertools.product` walks -- whose extents fill the box's leaves and which holds the
storage-innermost level at 16 digits or its whole width (R20; the state's hard rule). Every one of them takes a PRICER, the tile's work
by side: `CarryDirect` calls the work function (the host); `CarryTable` reads a table the device's threads fill, an entry a side and a
tile code (`carry_price_entry`, the five streams, nothing past the side's cap), so the device prices each tile once and solves the
boxes in parallel. On the host the two give the same search on every cell (`plan_tool`'s `tables_agree`).

## <a id="call"></a>The call's floor

`carry_call_floor(cell, rates, total, head_dv, write_heads)` is the call's floor in microseconds: the CTAs are the box's
`N / leaves` a value slice times the slices (`head_dv / dv`) times the write heads, ONE A MULTIPROCESSOR in waves (R15), so each of the
CTA's own streams is its cycles a window times the windows times THE WAVES, over the clock; the L2 row and the HBM row are the device's,
the CTAs' bytes over every SM's rate. The desk's `call_us` spreads a write head's CTA-windows over every SM instead; the two agree up to
the wave tail, waves x SMs over CTAs: 1.03 at the design cell (128 CTAs), 2.06 at its `d_v` 32 (64 CTAs on 132 SMs -- a lone write
head's carry at `d_v` 32 holds half the card). The matcher compares arms by this floor; the box does not change it within an arm.

## <a id="reference"></a>Against the desk model

`measure/floors/carry_model/test_carry_work.py` (the gate's `//measure/floors:carry_model_test`) runs `plan_tool --carry-carve` on every
cell of `desk.cells()` and refine.py's cell at `d_v` 32 in six forms (self, self low, staged at caps 64 and 256, refined square and line):
the search's box, the folds' half, both tiles and the binding stream are the desk's exactly, and the binding cycles, every stream and
every count of every side within a relative 1e-9; and on the same cells today's carve's box, the low coefficients and mask form 1 solved
on a given box, and test_desk.py's tiles priced. The largest relative difference over all of it is 8.8e-12, the binomial's (`python
test_carry_work.py <plan_tool>` prints the table). The desk holds the box rule too (`desk.boxes`, `desk.storage_inner`).

## <a id="device"></a>On the device

The lab's [`carry_carve`](../../../lab/carry_carve.md) runs the search in one CTA of 512 threads: the tables, an entry a thread, then a
box a thread over them and the least by a tree in shared memory, checked against the host's search. As compiled (sm_90a) a thread's search
keeps a stack frame (848 bytes; its shapes are indexed by a level's place in a side's order) and its loops hold the toolkit's joins (its
trips are the thread's own); the binomial's loop is unrolled four times, about 38.5 instructions a term. ITS COST IS PREDICTED, NOT
MEASURED: 72,000 cycles a call at the design cell, 120,000 at eight read heads, 224,000 at four levels of 16 ([the
page](../../../lab/carry_carve.md#prediction)) -- 14 to 24% of the carry's own desk floor at those cells, so the search is cut before
the kernel reads it once a call (OPEN: an entry's sum split over a warp's lanes, the span narrowed, tiles of one density product priced
once, register-shaped loops as `cta_carve.h`'s).
