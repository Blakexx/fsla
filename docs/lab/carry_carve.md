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
kernels, both declared 0; 113 to 126 registers (the production kernel's own build, `carry_plan_kernel`, 96 to 123 over its four level counts). What the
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

<a id="prediction"></a>THE PREDICTION, written before any run, cycles a call at the SM's clock, from this build's SASS (a loop body's
instructions an item, by the call's levels D = 2, 3, 4, each loop's body counted in the build's `carry_carve.sm_90a.lines`): the start to the keys' loop 184 /
218 / 248, a key 303 / 335 / 366, a chunk 209 with 100 doubles and 13 a step of its key's search (the bits of the keys with a sum),
a join 38 a key and 52 a trip of four chunks, an entry 217 / 312 / 389 (fold) and 181 / 212 / 247 (readout), a box's free tiles,
lattices, start and end 394 / 517 / 646 and a grow 193 / 199 / 202 with 7 dependent shared round trips (read off two pricing builds,
a slot of 32 nodes and one or three pairs of grows), the least 23 a trip and 120; and the counts `plan_tool --carry-carve` reports (its
`search` block). A phase spread over warps costs its busiest scheduler's warps' larger of instructions and twice their doubles (a
double holds its quadrant's FP64 pipe two cycles); a warp with no item skips by a vote. A LONE warp (a box's) issues at about 1.3
cycles an instruction (ESTIMATED, its dependent chains) and waits 25 cycles a dependent shared round trip; a barrier 30.

| cell | entries | keys with a sum | chunks | boxes | most grows a box | the table | the whole search | us | the desk's floor, us |
|---|---|---|---|---|---|---|---|---|---|
| the design cell | 98 | 18 | 196 | 5 | 4 | ~2,400 | ~5,000 | ~2.4 (1.3%) | 184.2 |
| eight read heads | 98 | 18 | 359 | 5 | 4 | ~3,200 | ~5,700 | ~2.8 (0.5%) | 550.9 |
| (256,256) sparse | 98 | 54 | 207 | 5 | 3 | ~2,300 | ~4,400 | ~2.2 (4.1%) | 54.0 |
| (256,256) sparse, eight read heads | 98 | 54 | 428 | 5 | 4 | ~3,200 | ~5,700 | ~2.8 (1.9%) | 149.2 |
| (256,256) dense | 98 | 0 | 0 | 5 | 3 | ~1,500 | ~3,600 | ~1.8 (0.1%) | 1,835 |
| (64,64,16) alternating | 302 | 14 | 176 | 6 | 4 | ~3,800 | ~6,500 | ~3.2 (1.5%) | 219.3 |
| (64,64,16) sparse | 302 | 171 | 1,041 | 6 | 3 | ~6,400 | ~8,700 | ~4.2 (4.7%) | 89.5 |
| four levels of 16, alternating | 790 | 10 | 130 | 18 | 4 | ~8,500 | ~14,000 | ~6.9 (1.0%) | 676.0 |
| four levels of 16, sparse | 790 | 85 | 738 | 18 | 4 | ~9,700 | ~15,200 | ~7.4 (4.0%) | 186.4 |
| the design at 16K tokens | 98 | 18 | 196 | 5 | 4 | ~2,400 | ~5,000 | ~2.4 (5.2%) | 46.1 |
| the design at 256K tokens | 98 | 18 | 196 | 5 | 4 | ~2,400 | ~5,000 | ~2.4 (0.3%) | 736.9 |
| the design cell at `d_v` 32 | 113 | 18 | 196 | 5 | 4 | ~2,400 | ~5,000 | ~2.4 (1.9%) | 127.9 |

THE ENTRIES since the supply is priced from its SASS (`carry_supply_tile`, a root and its two Newton steps more an entry): 292 / 389 / 473
(fold) and 263 / 297 / 333 (readout) instructions, the static ledger's (`ledger --static`), 75 to 86 above the counts the table's cycles were
read from: THE CYCLES ARE THE EARLIER BUILD'S, NOT RE-PREDICTED. THE FLOOR is the desk's at the H100's landing and sector rates and the supply priced from its SASS ([`internals/common/plan/carry_work.md`](../internals/common/plan/carry_work.md#supply));
the search's counts are the cells' boxes' at the rates before them (the four-level sparse cell's box moved from 1 x 4 x 8 x 16 to 1 x 2 x 16 x 16: its counts are NOT
RECOUNTED). THE TARGET was at most 3% of the desk's floor at every desk cell: met at 8 of the 12, missed at four -- the design at 16K tokens the
most (its floor a quarter of the design's, the search's work the design's), then the three sparse cells. What is left: at two levels the boxes (2,300 of
the design's 5,000 cycles: four grows of about 430 and a box's free tiles, lattices and end of about 560), at three and four levels
the keys and the entries (a side's code each), at the sparse cells the chunks; the next cuts are OPEN
([`carry_work.md`](../internals/common/plan/carry_work.md#device)).

STORED: sample `20261129T184046Z-772263-22500115` (`@fsla//measure/lab:carry_carve.run`), an H100 at fsla ee4f83f2, every check passing (the device's
search takes the record's output line from its read tile, as the host's does: [`carry_work.md`](../internals/common/plan/carry_work.md#tile-rule)): the
whole search 14,331 cycles at the design, 10,708 (the dense cell) to 36,449 (four sparse levels of 16), the medians in
[`carry_plan_kernel.md`](../internals/carry_plan/carry_plan_kernel.md#budget).
