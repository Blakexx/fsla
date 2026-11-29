# `carry_carve`

Mirrors `measure/lab/experiments/carry_carve.cu`, an experiment of the lab
([`docs/internals/tools/lab.md`](../internals/tools/lab.md)).

What does the carry's carve cost on the device, once a call? The carve is the work function's search
([`carry_work.md`](../internals/common/plan/carry_work.md)) over every box that fills the leaf budget, each solved with both sides'
tiles, the least binding floor taken ([the carve](../architecture/hopper-carry.md#carve): "computed on the device once a call into
the workspace").

THE FORM. One CTA of 512 threads. THE TABLES: each side's every tile code priced, an entry a thread (`carry_price_entry`), into
global memory; THE BOXES, behind one barrier: a box a thread solved over the tables (`CarryTable`), the least by a tree in shared
memory. Two rows a cell, the tables alone and the whole search, timed as the CTA's span; the whole search's box, tiles, stream and
cycles checked against the same header's search on the host. The cells, the ruled form (refined, square): the design cell (two levels
of 256, write sparse on level 0, read on level 1), the same at eight read heads, four levels of 16 alternating, and the design cell at
`d_v` 32.

AS COMPILED (sm_90a, `bazel build //measure/lab:carry_carve`): a thread's search keeps a stack frame (368 bytes the tables alone,
848 the whole search) and its loops hold the toolkit's joins (236 and 432), both declared; the binomial's loop is unrolled four times,
154 and 153 instructions a four terms (fold and readout: 32 `DFMA`, 12 `DMUL`, 12 `I2F` and the divisions' guards), about 38.5 a term.

<a id="prediction"></a>THE PREDICTION, written before any run, cycles a call at the SM's clock, from the loop counts `plan_tool
--carry-carve` reports (its `search` block: the entries, the most terms an entry's sum takes, the most table reads a box's solve
takes, the boxes). THE TABLES are issue-bound: a warp's work is its passes times its worst lane's terms times 38.5, plus about 1,500
instructions an entry outside the sum (three log-gammas, a power a level, a log and an exponential), at most four warps a scheduler
and the busiest scheduler's sum the time. THE BOXES run in one warp, a box a lane: a table read is a dependent L2 hit (about 260
cycles) beside about 300 instructions of the tile rule at about 1.5 cycles each, about 700 cycles a read.

| cell | entries | most terms an entry | boxes | most reads a box | the tables | the whole search | warp instructions |
|---|---|---|---|---|---|---|---|
| the design cell | 98 | 382 | 5 | 55 | ~32,000 | ~72,000 (~35 us) | ~115,000 |
| eight read heads | 98 | 1,069 | 5 | 46 | ~85,000 | ~120,000 (~59 us) | ~270,000 |
| four levels of 16 | 790 | 387 | 18 | 55 | ~164,000 | ~224,000 (~110 us) | ~675,000 |
| the design cell at `d_v` 32 | 113 | 382 | 5 | 46 | ~32,000 | ~67,000 (~33 us) | ~110,000 |

That is 14 to 24% of the carry's own desk floor at those cells (148, 433, 642 and 89.6 us,
[`hopper-carry.md`](../architecture/hopper-carry.md#target)): the search is cut before a kernel reads it once a call.

NOT MEASURED: the experiment has not run (it runs on the next H100 hold).
