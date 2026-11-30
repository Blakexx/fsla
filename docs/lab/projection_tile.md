# `projection_tile`

Mirrors `measure/lab/experiments/projection_tile.cu`, an experiment of the lab
([`docs/internals/tools/lab.md`](../internals/tools/lab.md)).

The producer's projection tile alone: a job is 128 tokens x 256 columns over the hidden axis, two math warpgroups of 64 tokens each issuing `wgmma` m64n256k16 from shared memory, a loader staging a K-step (64 hidden) of `x` [128 x 64] and the job's weights [256 x 64] into a ring of three stages, in two forms: one warp's `cp.async` into unswizzled bricks, its edges a stage's EMPTY wait, 96 copies a lane and their landed arrivals on FULL; or one thread's two tensor copies of 128-byte lines, 128-byte swizzled (`stage_box_2d`), its edges the EMPTY wait, the stated bytes (`mbar_expect_bytes`) and the copies completing FULL, the steps reading them through the swizzled K-major descriptor (`step_operand_k128`, no proxy fence: the copy writes through the async proxy). What does a job cost at hidden 256, 512 and 2,048, against its tensor floor (16 x hidden cycles: two warpgroups' steps on one pipe, 128 cycles a step)?

THE FORM. A CTA an SM, each its own 128-token tile of `x`, every CTA the same four jobs' weights (a write head's, from L2); a job's K-loop then an epilogue folding the accumulators; the next job re-stages the tile (a write head's jobs, each re-reading its tile). The operands are small integers in bf16, so every sum is exact: the last job's accumulators of two CTAs are checked against the host's products.

PREDICTION, run 20261128T034916Z-771677-038e8f02 (written 2026-11-28, before it ran; its basis: a K-step's tensor floor 1,024 cycles (8 steps x 128, two warpgroups on one pipe); its x, 16 KB of the CTA's own lines, through L2 at the distinct-line rate of `data:records/fsla/measure/lab/stream_rate.run/20261129T185712Z-984056-f4230be8/output.json` (30.8 bytes a cycle an SM, an aggregate limit at 132 SMs), its weights, the job's 128 KB (hidden 256), 256 KB (512) or 1 MB (2,048) every CTA reads, at the shared rate of that footprint (55.2 at 128 KB, 42.6 at 4 MB: ~53 and ~48 between); whether the two paths add on the SM or run apart is unmeasured, so a K-step is 1,024-1,126 cycles at hidden 256 (532 + 594 adding, or the tensor floor) and 1,024-1,154 at 512; at 2,048 x comes from HBM (69 MB, re-read each job, overruns L2) at 12.95, 1,265 cycles; a job its K-steps plus ~900 (the ring's first fill's share, its end's wait, fold and clear)):

- hidden 256: a job over its tensor floor: 1.18-1.36 times.
- hidden 512: a job over its tensor floor: 1.08-1.28 times.
- hidden 2,048: a job over its tensor floor: 1.18-1.36 times.

PREDICTION, run 20261128T045918Z-121596-2eacf67b (written 2026-11-28, before it ran; its basis: the first run's 5.3x at every hidden was the one loader warp's cp.async (~9 bytes a cycle an SM, lg_throttle); tma_box's 128-byte swizzled tensor copy staged the same 48 KB in 966 cycles (50.9 bytes a cycle an SM), under the tensor floor's 1,024; so a K-step is the floor's 1,024 plus what the ring fails to hide (~0-100) at hidden 256 and 512, and at 2,048 x's 16 KB from HBM (12.95 bytes a cycle an SM: 1,265) binds; a job its K-steps plus ~900 (the ring's first fill's share, its end's wait, fold and clear); the cp.async form repeats within 5%):

- hidden 256: the cp.async job over its floor: 5.00-5.60 times.
- hidden 256: the tensor-copy job over its floor: 1.12-1.40 times.
- hidden 512: the tensor-copy job over its floor: 1.05-1.30 times.
- hidden 2,048: the tensor-copy job over its floor: 1.15-1.40 times.

PREDICTION, run 20261128T054809Z-812849-2c3bf2e7 (written 2026-11-28, before it ran; its basis: the second run's jobs at hidden 256 and 512 (5,591 and 10,191 cycles, x and the weights both from L2) fit a job = K-steps x 1,150 + 991: a K-step's 48 KB through L2 at 42.7 bytes a cycle an SM, the shared-table rate (42.6-43.5); at 2,048 a K-step is (50,772 - 991) / 32 = 1,556, x's 16 KB re-read from HBM each job (12.95 bytes a cycle an SM: 1,265) with 0.38 of the weights' 767 L2 cycles exposed past it (between the max, 1,265, and the sum, 2,032). SPREAD, a tile's four jobs on four SMs at once (a CTA job blockIdx % 4, tiles blockIdx / 4 + 33 j), reads each tile from HBM once for four SMs (4 KB a K-step an SM: 316 cycles), so a K-step falls back to the L2-bound 1,150: a job 32 x 1,150 + 991 = 37,791, 1.153 of its floor; at 256 and 512 x is already L2-resident and spread moves nothing (within 5%)):

- hidden 256: the spread job over its floor: 1.30-1.43 times.
- hidden 512: the spread job over its floor: 1.18-1.31 times.
- hidden 2,048: the spread job over its floor: 1.10-1.22 times.
- hidden 2,048: the tile-major job over its floor: 1.47-1.63 times.

MEASURED (NVIDIA H100 80GB HBM3, Nebius preemptible VM e00pzgczwdnsr75vtz, driver 580.196.07; 2026-11-28, the experiment at
0e4305e0, run 20261128T054809Z-812849-2c3bf2e7; 7 repetitions, the 9 checked variants exact; the median, the widest
spread of a row 3.2%; the clock as the card left it):

| the figure | measured | the prediction | held |
|---|---:|---|---|
| hidden 256: the spread job over its floor | 1.35 times | 1.30-1.43 times | held |
| hidden 512: the spread job over its floor | 1.23 times | 1.18-1.31 times | held |
| hidden 2,048: the spread job over its floor | 1.15 times | 1.10-1.22 times | held |
| hidden 2,048: the tile-major job over its floor | 1.57 times | 1.47-1.63 times | held |

The record's rows:
- hidden 256, a job 128 tokens x 256 columns, three stages: a job: 22,121.20 cycles a job a CTA.
- hidden 256, a job 128 tokens x 256 columns, three stages: against the tensor floor: 5.40 the job's cycles over 16 x hidden.
- hidden 256, a job 128 tokens x 256 columns, three stages, the tensor copy: a job: 5,594.86 cycles a job a CTA.
- hidden 256, a job 128 tokens x 256 columns, three stages, the tensor copy: against the tensor floor: 1.37 the job's cycles over 16 x hidden.
- hidden 256, a job 128 tokens x 256 columns, three stages, the tensor copy, a tile's four jobs at once: a job: 5,546.18 cycles a job a CTA.
- hidden 256, a job 128 tokens x 256 columns, three stages, the tensor copy, a tile's four jobs at once: against the tensor floor: 1.35 the job's cycles over 16 x hidden.
- hidden 512, a job 128 tokens x 256 columns, three stages: a job: 43,547.40 cycles a job a CTA.
- hidden 512, a job 128 tokens x 256 columns, three stages: against the tensor floor: 5.32 the job's cycles over 16 x hidden.
- hidden 512, a job 128 tokens x 256 columns, three stages, the tensor copy: a job: 10,175.53 cycles a job a CTA.
- hidden 512, a job 128 tokens x 256 columns, three stages, the tensor copy: against the tensor floor: 1.24 the job's cycles over 16 x hidden.
- hidden 512, a job 128 tokens x 256 columns, three stages, the tensor copy, a tile's four jobs at once: a job: 10,042.80 cycles a job a CTA.
- hidden 512, a job 128 tokens x 256 columns, three stages, the tensor copy, a tile's four jobs at once: against the tensor floor: 1.23 the job's cycles over 16 x hidden.
- hidden 2048, a job 128 tokens x 256 columns, three stages: a job: 175,728.74 cycles a job a CTA.
- hidden 2048, a job 128 tokens x 256 columns, three stages: against the tensor floor: 5.36 the job's cycles over 16 x hidden.
- hidden 2048, a job 128 tokens x 256 columns, three stages, the tensor copy: a job: 51,303.18 cycles a job a CTA.
- hidden 2048, a job 128 tokens x 256 columns, three stages, the tensor copy: against the tensor floor: 1.57 the job's cycles over 16 x hidden.
- hidden 2048, a job 128 tokens x 256 columns, three stages, the tensor copy, a tile's four jobs at once: a job: 37,704.23 cycles a job a CTA.
- hidden 2048, a job 128 tokens x 256 columns, three stages, the tensor copy, a tile's four jobs at once: against the tensor floor: 1.15 the job's cycles over 16 x hidden.

Record: `data:records/fsla/measure/lab/projection_tile.run/20261128T054809Z-812849-2c3bf2e7/output.json`.
