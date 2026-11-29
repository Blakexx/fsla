# `carry_carve`

Mirrors `measure/lab/experiments/carry_carve.cu`, an experiment of the lab
([`docs/internals/tools/lab.md`](../internals/tools/lab.md)).

What does the carry's carve cost on the device, once a call? The carve is the work function's search
([`carry_work.md`](../internals/common/plan/carry_work.md)) over every box that fills the leaf budget, each solved with both sides'
tiles, the least binding floor taken ([the carve](../architecture/hopper-carry.md#carve): "computed on the device once a call into
the workspace").

THE FORM. One CTA of 512 threads, the table in shared memory (an entry a side's code, 64 bytes: the five streams, the tile's share,
a key's binomial), the ruled form (the refined supply, the square mapping) with the per-level pass's range words compiled into the
entries (the mask's form is [OPEN](../architecture/hopper-carry.md#mask-pass); `CarryMask`), the kernel compiled for the call's levels
(2, 3 or 4), the cell's codes (`CarryCodes`) and the shared part's offsets the host's parameters. Eight phases behind barriers: THE
FACTORS, a thread a side's extent, its levels' live shares by squaring ([the factor table](../internals/common/plan/carry_work.md#keys));
THE KEYS, a thread a side's code -- its digits by a multiply-shift ([the codes](../internals/common/plan/carry_work.md#codes)), its key, its
share from the factors, a key's span -- the chunks, the keys with a sum and the boxes claimed in thread order by one 64-bit scan of
the CTA; THE CHUNKS, a thread a 16-term chunk of a key's span ([the binomial](../internals/common/plan/carry_work.md#binomial)), its key
found by a search of the keys' first chunks; THE JOINS, a thread a key with a sum, its chunks from the top four a trip; THE ENTRIES, a
thread a side's code at its key's share and binomial; THE BOXES, a warp a box (a second pass past 16 boxes): its free tiles (the
readout's prefixes tested a lane each, a ballot), then each grow over its tile lattice a node a lane -- every node's binding priced
from the table, its next, three jumps through the warp's own shared words ([the rule](../internals/common/plan/carry_work.md#tile-rule))
-- a grow skipped by a vote once the solve has ended; THE LEAST, one warp's shuffles. Two rows a cell, the table alone and the whole
search, timed as the CTA's span; the whole search's box, tiles, stream and cycles checked against the same header's search on the
host. The cells: the desk's twelve (`desk.cells()` and the design at `d_v` 32).

AS COMPILED (sm_90a, `bazel build //measure/lab:carry_carve`): no stack frame and no convergence instruction in a loop in any of the
six kernels, both declared 0; 106 to 122 registers the whole search, 60 to 63 the table alone. What it took, each read off the
SASS: a kernel parameter whose member is chosen through a pointer is copied to the stack (the densities are chosen a level at a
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
instructions an item, by the call's levels D = 2, 3, 4, `budget_after.py` in the cut's findings): the start to the keys' loop 184 /
218 / 248, a key 303 / 335 / 366, a chunk 209 with 100 doubles and 13 a step of its key's search (the bits of the keys with a sum),
a join 38 a key and 52 a trip of four chunks, an entry 217 / 312 / 389 (fold) and 181 / 212 / 247 (readout), a box's free tiles,
lattices, start and end 346 / 464 / 588 and a grow 193 / 199 / 202 with 7 dependent shared round trips (read off two pricing builds,
a slot of 32 nodes and one or three pairs of grows), the least 23 a trip and 120; and the counts `plan_tool --carry-carve` reports (its
`search` block). A phase spread over warps costs its busiest scheduler's warps' larger of instructions and twice their doubles (a
double holds its quadrant's FP64 pipe two cycles); a warp with no item skips by a vote. A LONE warp (a box's) issues at about 1.3
cycles an instruction (ESTIMATED, its dependent chains) and waits 25 cycles a dependent shared round trip; a barrier 30.

| cell | entries | keys with a sum | chunks | boxes | most grows a box | the table | the whole search | us | the desk's floor, us | the cut before |
|---|---|---|---|---|---|---|---|---|---|---|
| the design cell | 98 | 18 | 196 | 5 | 4 | ~2,400 | ~4,900 | ~2.4 (1.6%) | 148.3 | ~7,500 (2.5%) |
| eight read heads | 98 | 18 | 359 | 5 | 4 | ~3,200 | ~5,600 | ~2.8 (0.6%) | 433.0 | ~8,100 (0.9%) |
| (256,256) sparse | 98 | 54 | 207 | 5 | 3 | ~2,300 | ~4,400 | ~2.1 (4.0%) | 53.8 | ~4,800 (4.3%) |
| (256,256) sparse, eight read heads | 98 | 54 | 428 | 5 | 4 | ~3,200 | ~5,600 | ~2.8 (1.8%) | 149.2 | ~7,200 (2.4%) |
| (256,256) dense | 98 | 0 | 0 | 5 | 3 | ~1,500 | ~3,500 | ~1.7 (0.1%) | 1,688 | ~6,400 (0.2%) |
| (64,64,16) alternating | 302 | 14 | 176 | 6 | 4 | ~3,800 | ~6,500 | ~3.2 (1.9%) | 170.7 | ~10,800 (3.1%) |
| (64,64,16) sparse | 302 | 171 | 1,041 | 6 | 3 | ~6,400 | ~8,600 | ~4.2 (6.0%) | 69.8 | ~8,500 (6.0%) |
| four levels of 16, alternating | 790 | 10 | 130 | 18 | 4 | ~8,500 | ~13,800 | ~6.8 (1.1%) | 641.9 | ~18,500 (1.4%) |
| four levels of 16, sparse | 790 | 85 | 738 | 18 | 4 | ~9,700 | ~15,000 | ~7.4 (5.1%) | 145.9 | ~18,200 (6.1%) |
| the design at 16K tokens | 98 | 18 | 196 | 5 | 4 | ~2,400 | ~4,900 | ~2.4 (6.5%) | 37.1 | ~7,500 (9.8%) |
| the design at 256K tokens | 98 | 18 | 196 | 5 | 4 | ~2,400 | ~4,900 | ~2.4 (0.4%) | 593.4 | ~7,500 (0.6%) |
| the design cell at `d_v` 32 | 113 | 18 | 196 | 5 | 4 | ~2,400 | ~4,900 | ~2.4 (2.7%) | 89.6 | ~6,500 (3.5%) |

THE TARGET was at most 3% of the desk's floor at every desk cell: met at 8 of the 12, missed at four -- the design at 16K tokens the
most (its floor a quarter of the design's, the search's work the design's), then the three sparse cells. The cut before (its
prediction from the SASS before the no-pass reads, the last column) met it at 6. What is left: at two levels the boxes (2,200 of
the design's 4,900 cycles: four grows of about 430 and a box's free tiles, lattices and end of about 500), at three and four levels
the keys and the entries (a side's code each), at the sparse cells the chunks; the next cuts are OPEN
([`carry_work.md`](../internals/common/plan/carry_work.md#device)).

NOT MEASURED: the experiment has not run (it runs on the next H100 hold: `bazel run //measure/lab:carry_carve.run`).
