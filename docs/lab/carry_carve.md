# `carry_carve`

Mirrors `measure/lab/experiments/carry_carve.cu`, an experiment of the lab
([`docs/internals/tools/lab.md`](../internals/tools/lab.md)).

What does the carry's carve cost on the device, once a call? The carve is the work function's search
([`carry_work.md`](../internals/common/plan/carry_work.md)) over every box that fills the leaf budget, each solved with both sides'
tiles, the least binding floor taken ([the carve](../architecture/hopper-carry.md#carve): "computed on the device once a call into
the workspace").

THE FORM. The planning launch's search itself -- `search_cta` of [`carry_plan_kernel.md`](../internals/carry_plan/carry_plan_kernel.md#search), the
production body -- in a lab kernel that times it as its one CTA's span (512 threads, the table in shared memory: an entry a side's code, its rows -- the
five streams, the tile's share, a key's binomial -- laid out a row at a time over every item). The ruled form (the refined supply, the square mapping) with the per-level range words
compiled into the entries (the mask's form is the planning launch, RULED 2026-11-29: [the mask choice](../architecture/hopper-carry.md#mask-pass)), the
kernel compiled for the call's levels (2, 3 or 4), the launch's facts from the cell's shape alone (`args_of`). THE CELL first: the density's bytes, a lane a
byte. Then eight phases behind barriers: THE FACTORS, a thread a side's extent, its levels' live shares by squaring
([the factor table](../internals/common/plan/carry_work.md#keys)); THE KEYS, a thread a side's code -- its digits by a multiply-shift
([the codes](../internals/common/plan/carry_work.md#codes)), its key, its share from the factors, a key's span -- the chunks, the keys with a sum and the boxes
claimed in thread order by one 64-bit scan of the CTA; THE CHUNKS AND THE JOINS, a batch of keys whose chunks fit the shared part's room (one batch at every
cell here): a thread a 16-term chunk of a key's span ([the binomial](../internals/common/plan/carry_work.md#binomial)), its key found by a search of the
keys' first chunks, then a thread a key with a sum, its chunks from the top four a trip; THE ENTRIES, a thread a side's code at its key's share and
binomial; THE BOXES, a warp a box (a second pass past 16 boxes): its free tiles (the readout's prefixes tested a lane each, a ballot), then each grow over
its tile lattice a node a lane -- every node's binding priced from the table, its next, three jumps through the warp's own shared words
([the rule](../internals/common/plan/carry_work.md#tile-rule)) -- a grow skipped by a vote once the solve has ended; THE LEAST, one warp's shuffles; THE
RECORD, one thread. A row a cell, the whole search; its record (the box, the folds' half, both tiles, the stream, the output line, the cycles) checked
against the same header's search on the host. The cells: the desk's twelve (`desk.cells()` and the design at `d_v` 32).

AS COMPILED (sm_90a, `bazel build //measure/lab:carry_carve`): no stack frame and no convergence instruction in a loop in any of the three
kernels, both declared 0; 113 to 127 registers (the production kernel's own build, `carry_plan_kernel`, 96 to 123 over its four level counts). What the
form rests on, each read off the SASS: a kernel parameter whose member is chosen through a pointer is copied to the stack (the densities are chosen a level at a
time, the parameters `__grid_constant__`); a select over levels that reads `a[l]` at `l == inner` is turned back into a run-time
index; a short-circuit or a ternary around an expensive operand becomes a branch and its join (the device's operands are computed
whatever the choice); a double division calls a slow path (a reciprocal's approximation and two Newton steps, shifts for powers of
two), and so does the single-precision rounded reciprocal (a radix's magic is the approximation's, rounded up); a shared atomic is
aggregated by the toolkit into a vote, shuffles and a branch around the lanes (the claims are a scan), and a 64-bit shared add is a
compare-and-swap loop; a store under a condition becomes a branch and its join, so a store no thread owns goes to the thread's own
word, an address chosen by a select (no two threads write one word); a value cheap to take again (a radix's magic by selects) is
taken again at every use, so it is made opaque once taken; the grows rolled into a loop keep the solve's state live across it and
spill at three and four levels, so they are unrolled, each skipped by a vote; an array offset the device reads from a parameter
loses the table's 16-byte alignment, so the first three arrays' offsets are constants.

<a id="prediction"></a>THE PREDICTION, cycles a call at the SM's clock, from this build's SASS (a loop body's instructions an item, by the
call's levels D = 2, 3, 4, each loop's body counted in the build's `carry_carve.sm_90a.lines`; RECOUNTED 2026-11-30 at the tile-major,
fp32-only build): the start to the keys' loop 435 / 577 / 721 with 60 / 88 / 116 doubles, EVERY THREAD'S -- each computes the cell
(`carry_plan_cell`: the densities, the read heads' sum a level over the eight the record holds, the reciprocal) before the factors --
a key 329 / 357 / 392, a chunk 219 with 100 doubles and 13 a step of its key's search (the bits of the keys with a sum), a join 40 a key
and 51 a trip of four chunks, an entry 314 / 421 / 507 (fold) and 267 / 309 / 355 (readout), a box's free tiles, lattices, start and end
405 / 528 / 627 and a grow 192 / 200 / 217 with 7 dependent shared round trips (read off two pricing builds, a slot of 32 nodes and one or
three pairs of grows), the least 23 a trip and 120; and the counts `plan_tool --carry-carve` reports (its `search` block). A phase spread
over warps costs its busiest scheduler's warps' larger of instructions and twice their doubles (a double holds its quadrant's FP64 pipe
two cycles); a warp with no item skips by a vote. A LONE warp (a box's) issues at about 1.3 cycles an instruction (ESTIMATED, its
dependent chains) and waits 25 cycles a dependent shared round trip; a barrier 30.

| cell | entries | keys with a sum | chunks | boxes | most grows a box | the table | the whole search | us | the desk's floor, us |
|---|---|---|---|---|---|---|---|---|---|
| the design cell | 98 | 18 | 196 | 5 | 4 | ~4,200 | ~6,700 | ~3.3 (1.8%) | 187.6 |
| eight read heads | 98 | 18 | 359 | 5 | 4 | ~4,900 | ~7,500 | ~3.7 (0.7%) | 557.7 |
| (256,256) sparse | 98 | 54 | 207 | 5 | 3 | ~4,100 | ~6,200 | ~3.0 (5.5%) | 54.8 |
| (256,256) sparse, eight read heads | 98 | 54 | 428 | 5 | 4 | ~4,900 | ~7,500 | ~3.7 (2.5%) | 149.2 |
| (256,256) dense | 98 | 0 | 0 | 5 | 3 | ~3,200 | ~5,300 | ~2.6 (0.1%) | 1,845 |
| (64,64,16) alternating | 302 | 14 | 176 | 6 | 5 | ~6,400 | ~9,500 | ~4.7 (2.1%) | 223.0 |
| (64,64,16) sparse | 302 | 171 | 1,041 | 6 | 3 | ~9,000 | ~11,300 | ~5.5 (6.0%) | 91.9 |
| four levels of 16, alternating | 790 | 10 | 130 | 18 | 4 | ~12,400 | ~18,100 | ~8.9 (1.3%) | 679.3 |
| four levels of 16, sparse | 790 | 85 | 738 | 18 | 4 | ~13,700 | ~19,300 | ~9.5 (5.0%) | 189.3 |
| the design at 16K tokens | 98 | 18 | 196 | 5 | 4 | ~4,200 | ~6,700 | ~3.3 (7.0%) | 46.9 |
| the design at 256K tokens | 98 | 18 | 196 | 5 | 4 | ~4,200 | ~6,700 | ~3.3 (0.4%) | 750.2 |
| the design cell at `d_v` 32 | 113 | 18 | 196 | 5 | 5 | ~4,200 | ~7,100 | ~3.5 (2.7%) | 130.9 |

THE FLOOR is the desk's at the H100's landing and sector rates and the supply priced from its SASS
([`internals/common/plan/carry_work.md`](../internals/common/plan/carry_work.md#supply), ESTIMATED at the design cell and extrapolated to the others).
The four-level cells' box is 2 x 1 x 16 x 16 (alternating) and 1 x 2 x 16 x 16 (sparse). WHAT THE RECOUNT MOVED: the start, priced before at 184 / 218 / 248 a lone warp's (about 240 cycles), is every thread's cell, about 1,770 cycles at two levels on the busiest scheduler's four warps -- a per-call job replicated on every warp (KERNEL_STANDARDS section 19's 'never replicated'), OPEN; and the entries, 217 / 312 / 389 and 181 / 212 / 247 before, carry the per-level range words. THE TARGET was at most 3% of the desk's floor at every desk cell: met at 8 of the 12, missed at four -- the design at 16K tokens the
most (its floor a quarter of the design's, the search's work the design's), then the three sparse cells. What is left: at two levels the start
(1,770 of the design's 6,700 cycles) and the boxes (2,280: four grows of about 430 and a box's free tiles, lattices and end of about 580), at three and four levels
the keys and the entries (a side's code each), at the sparse cells the chunks; the next cuts are OPEN
([`carry_work.md`](../internals/common/plan/carry_work.md#device)).

STORED: sample `20261129T184046Z-772263-22500115` (`@fsla//measure/lab:carry_carve.run`), an H100 at fsla ee4f83f2, every check passing (the device's
search takes the record's output line from its read tile, as the host's does: [`carry_work.md`](../internals/common/plan/carry_work.md#tile-rule)): the
whole search 14,331 cycles at the design, 10,708 (the dense cell) to 36,449 (four sparse levels of 16), the medians in
[`carry_plan_kernel.md`](../internals/carry_plan/carry_plan_kernel.md#budget). Against the recount (this build; the sample's is ee4f83f2's, before the per-level range words) the medians are 1.7 to 2.2 times the
prediction (2.1 at the design, 1.7 to 1.8 at three levels); of the first prediction's 2.3 to 3.0 the start's replicated cell is the part
the recount names (about 1,500 cycles at two levels); the rest is NOT NAMED (section 32.2: no row rests on this prediction).
