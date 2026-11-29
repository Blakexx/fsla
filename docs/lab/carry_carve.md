# `carry_carve`

Mirrors `measure/lab/experiments/carry_carve.cu`, an experiment of the lab
([`docs/internals/tools/lab.md`](../internals/tools/lab.md)).

What does the carry's carve cost on the device, once a call? The carve is the work function's search
([`carry_work.md`](../internals/common/plan/carry_work.md)) over every box that fills the leaf budget, each solved with both sides'
tiles, the least binding floor taken ([the carve](../architecture/hopper-carry.md#carve): "computed on the device once a call into
the workspace").

THE FORM. One CTA of 512 threads, the table in shared memory (an entry a side's code, 64 bytes: the five streams, the tile's share,
a key's binomial), the ruled form (the refined supply, the square mapping) with the per-level pass's range words (the mask's form is
[OPEN](../architecture/hopper-carry.md#mask-pass); `CarryMask`), the kernel compiled for the call's levels (2, 3 or 4).
Seven phases behind barriers: THE KEYS, a thread a side's code -- its key ([`carry_work.md#keys`](../internals/common/plan/carry_work.md#keys)),
its share by squaring, a key's span -- the chunks and the boxes claimed in thread order by one scan of the CTA; THE CHUNKS, a thread
a 16-term chunk of a key's span ([the binomial](../internals/common/plan/carry_work.md#binomial)); THE JOINS, a thread a key, its
chunks from the top; THE ENTRIES, a thread a side's code at its key's share and binomial; THE FREE TILES, a thread a box's side (the
readout's in the even warps, the fold's in the odd); THE BOXES, a lane a box, its tile rule a round at a time
([the rule](../internals/common/plan/carry_work.md#tile-rule)) until a vote says every solve has ended; THE LEAST, one warp's
shuffles. Two rows a cell, the table alone and the whole search, timed as the CTA's span; the whole search's box, tiles, stream and
cycles checked against the same header's search on the host. The cells: the desk's twelve (`desk.cells()` and the design at
`d_v` 32).

AS COMPILED (sm_90a, `bazel build //measure/lab:carry_carve`): no stack frame and no convergence instruction in a loop in any of the
six kernels, both declared 0; 105 to 115 registers the whole search, 60 to 67 the table alone. What it took, each read off the
SASS: a kernel parameter whose member is chosen through a pointer is copied to the stack (the densities are chosen a level at a
time, the parameters `__grid_constant__`); a select over levels that reads `a[l]` at `l == inner` is turned back into a run-time
index; a short-circuit or a ternary around an expensive operand becomes a branch and its join (the device's operands are computed
whatever the choice); a double division calls a slow path (a reciprocal's approximation and two Newton steps, shifts for powers of
two); a shared atomic is aggregated by the toolkit into a vote, shuffles and a branch around the lanes (the claims are a scan), and a
64-bit shared add is a compare-and-swap loop; a store under a condition becomes a branch and its join, so a store no
thread owns goes to the thread's own word, an address chosen by a select (no two threads write one word).

<a id="prediction"></a>THE PREDICTION, written before any run, cycles a call at the SM's clock, from the build's SASS (a loop body's
instructions an item, by the call's levels D = 2, 3, 4: a key 414 / 492 / 577, a chunk 223 with 100 doubles, a join 16 a chunk and 41
a key, an entry 255 / 369 / 464 (fold) and 218 / 267 / 320 (readout), a box's free tiles 420 (readout) and 230 (fold), a round 173 /
211 / 250, a box's start and end 250) and the loop counts `plan_tool --carry-carve` reports (its `search` block). THE ENTRY
COUNTS ARE THE BUILD'S BEFORE THE MASK'S TWO FORMS (`061b2aad`'s parent): an entry now also computes the no-pass reads
(`carry_no_pass`, a straight loop over the levels, [`carry_work.md#masks`](../internals/common/plan/carry_work.md#masks)) whatever
the form, so its instructions are more than the 255 / 369 / 464 and 218 / 267 / 320 stated; their re-read off the new SASS, and the
table's and the search's cycles below with them, is OWED. A phase spread over
warps costs its busiest scheduler's warps' larger of instructions and twice their doubles (a double holds its quadrant's FP64 pipe
two cycles); a warp with no item skips by a vote. A LONE warp (the boxes', the free tiles') issues at about 1.3 cycles an instruction
(ESTIMATED, its dependent chains) and waits 25 cycles of a shared load a round; a barrier 30.

| cell | entries | keys with a sum | chunks | boxes | most rounds a box | the table | the whole search | us | the desk's floor, us |
|---|---|---|---|---|---|---|---|---|---|
| the design cell | 98 | 18 | 196 | 5 | 15 | ~2,600 | ~7,500 | ~3.7 (2.5%) | 148.3 |
| eight read heads | 98 | 18 | 359 | 5 | 13 | ~3,700 | ~8,100 | ~4.0 (0.9%) | 433.0 |
| (256,256) sparse | 98 | 54 | 207 | 5 | 5 | ~2,400 | ~4,800 | ~2.3 (4.3%) | 53.8 |
| (256,256) sparse, eight read heads | 98 | 54 | 428 | 5 | 11 | ~3,300 | ~7,200 | ~3.5 (2.4%) | 149.2 |
| (256,256) dense | 98 | 0 | 0 | 5 | 15 | ~1,500 | ~6,400 | ~3.1 (0.2%) | 1,688 |
| (64,64,16) alternating | 302 | 14 | 176 | 6 | 15 | ~5,200 | ~10,800 | ~5.3 (3.1%) | 170.7 |
| (64,64,16) sparse | 302 | 171 | 1,041 | 6 | 3 | ~6,500 | ~8,500 | ~4.2 (6.0%) | 69.8 |
| four levels of 16, alternating | 790 | 10 | 130 | 18 | 17 | ~11,500 | ~18,500 | ~9.1 (1.4%) | 641.9 |
| four levels of 16, sparse | 790 | 85 | 738 | 18 | 8 | ~14,300 | ~18,200 | ~8.9 (6.1%) | 145.9 |
| the design at 16K tokens | 98 | 18 | 196 | 5 | 15 | ~2,600 | ~7,500 | ~3.7 (9.8%) | 37.1 |
| the design at 256K tokens | 98 | 18 | 196 | 5 | 15 | ~2,600 | ~7,500 | ~3.7 (0.6%) | 593.4 |
| the design cell at `d_v` 32 | 113 | 18 | 196 | 5 | 11 | ~2,600 | ~6,500 | ~3.2 (3.5%) | 89.6 |

THE TARGET was at most 3% of the desk's floor at every desk cell: met at 6 of the 12, missed at six (the design at 16K tokens the
most, its floor a quarter of the design's and the search's work the design's). The search before this cut, priced the same way from
its loop counts, was 35, 59, 110 and 33 us at the design, eight read heads, four levels of 16 and `d_v` 32 (24, 14, 17 and 37%). The
boxes' rounds are the most of what is left (4,100 of the design's 7,500 cycles), then the keys at four levels; the next cuts are
OPEN ([`carry_work.md`](../internals/common/plan/carry_work.md#device)).

NOT MEASURED: the experiment has not run (it runs on the next H100 hold: `bazel run //measure/lab:carry_carve.run`).
