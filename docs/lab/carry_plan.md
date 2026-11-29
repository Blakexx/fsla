# `carry_plan`

Mirrors `measure/lab/experiments/carry_plan.cu`, an experiment of the lab
([`docs/internals/tools/lab.md`](../internals/tools/lab.md)).

The mask form is the planning launch (RULED 2026-11-29): one launch a call runs the carve's search and writes the plan and the per-level range words,
and the carry launches dependent on it so the search hides behind the carry's prologue. What does the launch cost a call alone, and how much of it does the
carry see when it is launched dependent on it -- eager and in a CUDA graph, against the same pair launched plainly?

THE FORM. The production launch ([`carry_plan_kernel.md`](../internals/carry_plan/carry_plan_kernel.md)) on the desk's twelve cells (as
[`carry_carve`](carry_carve.md)'s), each masked level-side's mask random at its density (a bit live at `4 / w`): ALONE, its device span by events,
at the default writers (a quarter of the SMs) and at every SM but the search's, each beside THE SAME GRID IDLE (a kernel of its grid, threads and shared
bytes that does nothing, launched as the planning launch is: the launch's own cost from an idle card). THE PAIR, at the default writers, at the design cell and the longest search's
(four sparse levels of 16): a chain of eight (plan, carry) pairs on one stream, the carry the carry's entry
([`carry_entry.md`](../internals/carry/carry_entry.md): the carry's arguments, its prologue as designed, the roles' registers, the wait, the plan's read)
with a stub body, at the carry's grid (the state's leaves over a CTA's), launched four ways (eager or a graph; the carry's programmatic attribute off or
on), and the carry's chain alone (eager, a graph). Read: a pair's device span by events over the chain; from the carry's stamps (`%globaltimer` at its entry,
its prologue's end and its wait's return) its prologue and its wait past the prologue, each the median over the chain's last seven pairs of the median over
its CTAs. The plan's visible cost is the pair's span less the carry's alone. Checked: the record against the host's search of the same cell (the same
header's), every range word against the host's OR of the masks at the record's tiles, the flag words cleared, every carry thread's read of the box.

MEASURED, the run of 2026-11-29 on an H100 at fsla 181d5a77 (not stored: six of its 36 plan-alone checks failed on the record's output line alone,
a table's solve leaving it unset, since fixed -- the record's every other field, the range words and the flags were the host's), the medians of 7:

| cell | plan alone, 33 writers | plan alone, 128 or 131 | the search alone ([`carry_carve`](carry_carve.md), cycles) |
|---|---|---|---|
| design: (256,256) alt 64K, 1 read head | 22.1 us | 16.1 | 14,373 (7.26 us) |
| (256,256) alt, 8 read heads | 65.6 | 29.3 | 15,544 |
| (256,256) sparse, 1 read head | 62.7 | 32.5 | 13,346 |
| (256,256) sparse, 8 read heads | 227.3 | 71.6 | 15,582 |
| (256,256) dense (no writers) | 11.2 | -- | 10,684 |
| (16,16,16,16) alt | 29.7 | 24.9 | 33,862 |
| the design at 256K | 47.7 | 22.2 | 14,371 |

The pair at the design: a pair's span 23.0 us eager plain, 21.1 eager programmatic, 20.4 a graph plain, 19.3 a graph programmatic; the carry alone 4.67
eager and 3.66 in a graph; the carry's prologue 416 ns; its wait past the prologue 15.5 to 16.1 us programmatic, 0.45 to 0.54 plain. THE SEARCH DOES
NOT HIDE, as predicted; the plan's span was 2 to 2.5 times its prediction.

<a id="attribution"></a>WHERE THE SPAN WENT (at the design, 33 writers, 22.1 us). The launch's own cost, about 5.8 us: the dense cell has no writer and
spans 11.2 us around a search of 5.4, and a chain's pairs do not pay it (a graph's pair, 20.4 us, is the carry's 3.66, the plan's work and the graph's gap
of about 0.8). The search, 7.26 us (its line held: the prediction took 6.9). The writers' tail past the search, 9.0 us: fitted as a fixed part and an
item a writer over the two writer counts, about 1.0 us and 2.0 us an item at the design's tiles (2.1 at 256K, 2.4 at `d_v` 32), 1.6 us at 16 digits
an item (2 KB) -- the item's cost hardly its bytes -- and about 9.5 us at a tile of a whole level (the sparse cells' read and write level 1: one range,
one warp's serial walk of 256 digits). From the SASS the item was ISSUE-BOUND: about 710 instructions a warp, 2,840 issue cycles over four schedulers
(1.4 us) where the budget priced 180 (its loads and stores at 12 to 13 instructions each, a guarded 64-bit address and a branch a trip, where it counted
one); the miss's price is named in [`carry_plan_kernel.md`](../internals/carry_plan/carry_plan_kernel.md#budget). The writer count's effect is the item
count a writer: 33 to 128 writers took the design from four items a writer to one (22.1 to 16.1 us), the sparse 8-head cell from 35 to 9 (227 to 72).

<a id="prediction"></a>PREDICTED for the next run (the writers' items split over every warp and their accesses a base and an immediate, 2026-11-29),
resting on the run above: the search's medians, the launch's 5.8 us, the tail's fixed 1.0 us, and an item at its issue price times the measured 1.4 --
1.0 to 1.4 us at 256 digits, any tile, 0.7 to 1.0 at 16:

| row | predicted |
|---|---|
| the planning launch's grid idle, any cell | 5.3 to 6.0 us |
| the planning launch alone, the design cell, 33 writers | 17.9 to 19.5 us (the plan's work 12.1 to 13.7) |
| the same, 128 writers | 15.0 to 15.4 us |
| (256,256) sparse, 1 read head, 33 / 131 writers | 21.3 to 24.4 / 15.5 to 16.3 us |
| (256,256) sparse, 8 read heads, 33 / 131 writers | 49 to 62 / 23 to 27 us (at 131 the masks' 36 MB near the card's memory floor, about 12 us) |
| (16,16,16,16) alt, 33 / 128 writers | 26.8 to 27.9 / 24.6 to 24.9 us |
| the design at 256K, 33 / 131 writers | 30 to 36 / 17.9 to 19.5 us |
| the dense cell | 11.1 to 11.3 us, its check now passing |
| the pair at the design, programmatic: the carry's wait past its prologue | 11.6 to 13.2 us (the plan's work less the prologue) |
| the pair, plain: the carry's wait past its prologue | 0.45 to 0.55 us, as measured |

THE SEARCH STILL DOES NOT HIDE: the plan's work is at least its search, 7.26 us at the design and 17.1 at four alt levels of 16, against a prologue of
0.42 us; with the writers at their issue price the plan's visible cost at the design is about 12 to 14 us of work and the launch gap.

NOT YET STORED: the rows' records are owed (`bazel build //measure/lab:carry_plan.store`, its `.store` needing its `.counted`).
