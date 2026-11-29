# `carry_plan`

Mirrors `measure/lab/experiments/carry_plan.cu`, an experiment of the lab
([`docs/internals/tools/lab.md`](../internals/tools/lab.md)).

The mask form is the planning launch (RULED 2026-11-29): one launch a call runs the carve's search and writes the plan and the per-level range words,
and the carry launches dependent on it so the search hides behind the carry's prologue. What does the launch cost a call alone, and how much of it does the
carry see when it is launched dependent on it -- eager and in a CUDA graph, against the same pair launched plainly?

THE FORM. The production launch ([`carry_plan_kernel.md`](../internals/carry_plan/carry_plan_kernel.md)) on the desk's twelve cells (as
[`carry_carve`](carry_carve.md)'s), each masked level-side's mask random at its density (a bit live at `4 / w`): ALONE, its device span, a timed row (a timed row: the timing session's, [`lab.md#timed`](../internals/tools/lab.md#timed)),
at the default writers (the fewest items a writer, [`carry_plan.md`](../internals/carry_plan/carry_plan.md#writers)) and at a quarter of the SMs, each beside THE SAME GRID IDLE (a kernel of its grid, threads and shared
bytes that does nothing, launched as the planning launch is: the launch's own cost from an idle card). THE PAIR, at the default writers, at the design cell and the longest search's
(four sparse levels of 16): a chain of eight (plan, carry) pairs on one stream, the carry the carry's entry
([`carry_entry.md`](../internals/carry/carry_entry.md): the carry's arguments, its prologue as designed, the roles' registers, the wait, the plan's read)
with a stub body, at the carry's grid (the state's leaves over a CTA's), launched four ways (eager or a graph; the carry's programmatic attribute off or
on), and the carry's chain alone (eager, a graph). Read: a pair's device span, a timed row over the chain; from the carry's stamps (`%globaltimer` at its entry,
its prologue's end and its wait's return) its prologue and its wait past the prologue, each the median over the chain's last seven pairs of the median over
its CTAs. The plan's visible cost is the pair's span less the carry's alone. Checked: the record against the host's search of the same cell (the same
header's), every range word against the host's OR of the masks at the record's tiles, the flag words cleared, every carry thread's read of the box.

MEASURED, stored: sample `20261129T184120Z-011567-0540838d` (`@fsla//measure/lab:carry_plan.run`, timed and counted), an H100 at fsla ee4f83f2, the
medians of 7, every one of its 36 checks passing; the writers were then a quarter of the SMs (33) and every SM but the search's (128 or 131); the search
alone is [`carry_carve`](carry_carve.md)'s sample `20261129T184046Z-772263-22500115`:

| cell | alone, 33 writers | alone, 128 or 131 | predicted (33 / 128-131) | the search alone (cycles) |
|---|---|---|---|---|
| design: (256,256) alt 64K, 1 read head | 19.52 us | 15.58 | 17.9-19.5 / 15.0-15.4 | 14,331 |
| (256,256) alt, 8 read heads | 61.98 | 28.22 | -- | 15,571 |
| (256,256) sparse, 1 read head | 28.51 | 18.66 | 21.3-24.4 / 15.5-16.3: MISSED | 13,353 |
| (256,256) sparse, 8 read heads | 95.01 | 40.19 | 49-62 / 23-27: MISSED | 15,486 |
| (256,256) dense (no writers) | 11.30 | 10.91 | 11.1-11.3 | 10,708 |
| (64,64,16) alt / sparse | 20.38 / 30.14 | 16.70 / 20.74 | -- | 16,308 / 20,011 |
| (16,16,16,16) alt | 27.68 | 24.83 | 26.8-27.9 / 24.6-24.9 | 34,253 |
| (16,16,16,16) sparse | 41.41 | 30.34 | -- | 36,449 |
| the design at 16K (32 writers both) | 15.39 | 14.98 | -- | 14,329 |
| the design at 256K | 33.89 | 19.74 | 30-36 / 17.9-19.5 | 14,328 |
| the design at `d_v` 32 | 20.54 | 15.71 | -- | 14,233 |

The grid idle 4.96 to 6.75 us (predicted 5.3 to 6.0). The pair at the design, 33 writers: a pair's span 20.57 us eager plain, 18.37 eager programmatic,
17.56 a graph plain, 16.46 a graph programmatic; the carry alone 4.84 eager, 3.62 a graph; its prologue 416 ns; its wait past the prologue 13.22 us eager
and 12.74 a graph programmatic (predicted 11.6 to 13.2), 0.54 and 0.45 plain. At (16,16,16,16) sparse: 42.60, 40.37, 39.78, 38.49 us; the wait 35.23
and 34.72.

<a id="attribution"></a>WHERE THE SPAN WENT. A span alone is the launch's own cost, about 5.9 us (the dense cell, no writers: 10.9 to 11.3 us around a
search of 5.4), the search, and the writers' tail past it: about 1.1 us fixed and an item's price for each item the slowest writer takes (writer `w`
the items `w, w + W, ...`). Fitted over the two writer counts, an item cost 1.3 us at the design's tiles (four digits a range: the cut's prediction
held), 0.93 to 0.97 at 16 digits and 1.0 to 1.2 at (64,64,16). THE SPARSE CELLS MISSED by their narrow tiles: their level 0 is tiled at one digit (the
fold) and one or two (the read), 256 or 128 ranges an item, and those items took about 15,100 warp instructions (the counted launches,
`smsp__inst_executed`, less the search's and the writers' spin) against the design's 6,800 -- 2.9 us an item -- because the ORs went a trip a range,
about 43 instructions a one-digit range ([`carry_plan_kernel.md`](../internals/carry_plan/carry_plan_kernel.md#budget): the missed price, named). At
8 read heads 576 of the 1,152 items are such, and the 131-writer row ran some 7 us past its issue price besides, its 38 MB of masks and 19 MB of range
words near the card's memory floor (the HBM floor of the pass about 15 us). The writer count is the other half of every row: 33 to 128 writers took
the design from four items a writer to one (19.5 to 15.6 us) and the sparse 8-head cell from 35 to 9 (95.0 to 40.2).

<a id="prediction"></a>PREDICTED for the next run (2026-11-29: a range of one or two digits ORed four digits a trip, `or_narrow`; the default writers
the fewest items a writer, so 128 at most cells -- 116 at 8 read heads alt, 32 at 16K -- and the second row a quarter of the SMs), resting on the
record above: the launch's 5.9 us, the search's medians, the tail's 1.1 us and 1.3 us an item (0.95 at 16 digits) at every tile, the desk model's
`writers_tail` (`measure/floors/carry_model/desk.py`), and where the pass's HBM floor is above the writers' issue, that floor:

| row | default writers | 33 writers |
|---|---|---|
| the planning launch's grid idle, any cell | 5.0 to 6.8 us | 5.0 to 6.8 us |
| design: (256,256) alt 64K, 1 read head | 15.0 to 16.0 (128) | 18.9 to 19.9 |
| (256,256) alt, 8 read heads | 21 to 27 (116; the pass's floor 11.0 us) | 37 to 42 |
| (256,256) sparse, 1 read head | 15.8 to 17.3 (128) | 23.0 to 25.5 |
| (256,256) sparse, 8 read heads | 26 to 33 (128; the pass's floor 14.8 us) | 59 to 67 |
| (256,256) dense | 10.9 to 11.4 | 10.9 to 11.4 |
| (64,64,16) alt / sparse | 16.2 to 17.0 / 20.0 to 21.3 (128) | 19.9 to 20.9 / 29.5 to 31.5 |
| (16,16,16,16) alt / sparse | 24.5 to 25.5 / 28.5 to 30.5 (128) | 27.3 to 28.5 / 39.5 to 42 |
| the design at 16K | 14.8 to 15.8 (32) | the same (32) |
| the design at 256K | 18.9 to 20.0 (128) | 33.5 to 35.5 |
| the design at `d_v` 32 | 15.2 to 16.0 (128) | 18.9 to 20.0 (its fold tile two digits: below the record's 20.54) |

THE PAIR, at the default writers: the design's plan does about 4 us less work (one item a writer, not four), so a pair's span 16.1 to 17.1 us eager
plain, 13.1 to 14.1 a graph plain, and programmatic 14.0 to 16.3 eager and 12.0 to 13.8 a graph; but 128 writers leave the carry 3 SMs, so its
median CTA enters after the plan ends and its wait past the prologue is the plain launch's, 0.4 to 0.6 us, programmatic too. At (16,16,16,16) sparse
(four items a writer, not 16, some 12 us less): 29.9 to 31.4 us eager plain, 25.5 to 27 a graph programmatic. Every check passing.

THE SEARCH STILL DOES NOT HIDE: the plan's work is at least its search, 7.24 us at the design and 17.3 at four alt levels of 16, against a prologue of
0.42 us.
