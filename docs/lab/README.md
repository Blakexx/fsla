# The lab's experiments

One page per experiment, mirroring `measure/lab/experiments/<name>.cu`: the question it asks of the machine, its
method, its record (a sample's output, `data:records/fsla/measure/lab/<name>.run/<run>/output.json`) and what it settled. How an experiment is written, run
and recorded, and what guards a measurement, is [`docs/internals/tools/lab.md`](../internals/tools/lab.md); a law
about the machine cites the experiment it rests on ([`docs/KERNEL_STANDARDS.md#s26`](../KERNEL_STANDARDS.md#s26)).

AN EXPERIMENT CITED ONLY AS EVIDENCE IS NOT KEPT (Blake, 2026-11-30, "evidence, not code"; the gate refuses it: `tools/lint/lab_consumed.py`): its rule cites its stored record, which stays in the data repository, and the lab keeps an experiment only while it measures one thing and a build file, tool, test or data file outside the docs names it (the part harnesses that remain are a debt in the gate that leaves with their figures' move into the kernels); a re-measurement of a deleted one is a new experiment written for it when its rule is next changed.

| experiment | kind |
|---|---|
| [`device_probe`](device_probe.md) | experiment |
| [`decode_ring`](decode_ring.md) | experiment |
| [`decode_step`](decode_step.md) | experiment |
| [`entmax_solve`](entmax_solve.md) | experiment |
| [`carry_plan`](carry_plan.md) | experiment |
| [`newton_row`](newton_row.md) | experiment |
| [`projection_tile`](projection_tile.md) | experiment |
| [`produce_skeleton`](produce_skeleton.md) | experiment |
| [`reader_factor`](reader_factor.md) | experiment |

## The toolkit's move to 13.5: records that carry the 13.0 build

Every record under `data:records/fsla/measure/lab/` but `carry_token`'s carries the 13.0 build (`Build cuda_13.0.r13.0/compiler.36260728_0`;
`carry_token`'s two records, of 2026-11-23, carry 13.5); the tree's toolkit
is 13.5 ([`docs/KERNEL_STANDARDS.md#s26`](../KERNEL_STANDARDS.md#s26): a new toolkit re-measures what its rules cite). A
`[COMPILER]` or `[MACHINE]` rule stands on its 13.0 record; no kept experiment's record is owed a run, and a rule whose
experiment is deleted is re-measured by a new experiment written for it when the rule is next changed.
