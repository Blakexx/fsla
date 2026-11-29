# `carry_plan`

Mirrors `measure/lab/experiments/carry_plan.cu`, an experiment of the lab
([`docs/internals/tools/lab.md`](../internals/tools/lab.md)).

The mask form is the planning launch (RULED 2026-11-29): one launch a call runs the carve's search and writes the plan and the per-level range words,
and the carry launches dependent on it so the search hides behind the carry's prologue. What does the launch cost a call alone, and how much of it does the
carry see when it is launched dependent on it -- eager and in a CUDA graph, against the same pair launched plainly?

THE FORM. The production launch ([`carry_plan_kernel.md`](../internals/carry_plan/carry_plan_kernel.md)) on the desk's twelve cells (as
[`carry_carve`](carry_carve.md)'s), each masked level-side's mask random at its density (a bit live at `4 / w`): ALONE, its device span by events,
at the default writers (a quarter of the SMs) and at every SM but the search's. THE PAIR, at the default writers, at the design cell and the longest search's
(four sparse levels of 16): a chain of eight (plan, carry) pairs on one stream, the carry the carry's entry
([`carry_entry.md`](../internals/carry/carry_entry.md): the carry's arguments, its prologue as designed, the roles' registers, the wait, the plan's read)
with a stub body, at the carry's grid (the state's leaves over a CTA's), launched four ways (eager or a graph; the carry's programmatic attribute off or
on), and the carry's chain alone (eager, a graph). Read: a pair's device span by events over the chain; from the carry's stamps (`%globaltimer` at its entry,
its prologue's end and its wait's return) its prologue and its wait past the prologue, each the median over the chain's last seven pairs of the median over
its CTAs. The plan's visible cost is the pair's span less the carry's alone. Checked: the record against the host's search of the same cell (the same
header's), every range word against the host's OR of the masks at the record's tiles, the flag words cleared, every carry thread's read of the box.

PREDICTED, before the run (the search's cycles are the H100 run of the lab's form of 2026-11-29, not stored; the card's clock 1.98 GHz; the launch gaps
[`launch_gap`](launch_gap.md)'s H100 record, sample `20261129T160255Z-875986-2955c04e`):

| row | predicted |
|---|---|
| the planning launch alone, the design cell, 33 writers | 8.5 to 9.5 us: the search 6.9, the cell and the record 0.6, the writers' tail 1.2 |
| the same, 131 writers | 7.9 to 8.5 us: the tail 0.35 |
| the planning launch alone, four sparse levels of 16 | 18 to 19 us: the search 17.5 |
| the pair, programmatic: the carry's prologue | 0.2 to 0.5 us (the slots' barriers, a barrier, the roles' registers) |
| the pair, programmatic: the carry's wait past its prologue | the plan's span less the prologue: about 8 us at the design, 18 at 16^4 sparse |
| the pair, plain: the carry's wait past its prologue | near 0: it enters after the plan has ended |
| the plan's visible cost (a pair less the carry alone), programmatic | the plan's span and 0.5 to 1.3 us (its first read after the plan ends): about 9 to 10 us at the design |
| the same, plain | the plan's span and the launch gap (about 1.8 us eager, 0.8 in a graph) |

THE SEARCH IS PREDICTED NOT TO HIDE: the carry's prologue as designed is its barriers and registers alone (everything after reads the plan), a few hundred
nanoseconds against a search of 5.4 to 17.5 us. The programmatic launch saves the launch gap, not the search.

NOT YET MEASURED: the rows' records are owed (`bazel build //measure/lab:carry_plan.store`, its `.store` needing its `.counted`).
