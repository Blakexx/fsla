# `produce_skeleton`

Mirrors `measure/lab/experiments/produce_skeleton.cu`, an experiment of the lab
([`docs/internals/tools/lab.md`](../internals/tools/lab.md)).

Does the library's producer skeleton ([`produce.md`](../internals/produce/produce.md)) -- its grid, its two math warpgroups and loader warpgroup, its ring, its job table, its projection ([`produce.md#projection`](../internals/produce/produce.md#projection)), its solve ([`solve.md`](../internals/produce/solve.md)) and its tickets -- write every element of every output for every routing of the test matrix, and where does the pipeline's time go at the design's cell?

THE FORM. The rows launch the library's CTA (`produce_cta`; the library holds the CTA and the lab its launch until the op launches it; one CTA an SM, the ring four stages: the solve's registers fit no second CTA, [`produce.md#roles`](../internals/produce/produce.md#roles)); each traced twin launches the same CTA through warpline's stamps -- every phase (entry, setup, a job's window, solve and epilogue, the tickets, exit) and each ring barrier's wait and arrival -- and records two CTAs' timelines (`lab trace produce_skeleton`). THE INPUTS: `x`, `route_W` (the routing columns and the gain's), `route_bias`, `gain_bias` and `v_W` hashed from their indices, bf16 operands spread so a level row's logits span about two units, read by the plan's tensor maps (the driver's encoder). THE CHECK, every row: every output (the tile-major rows, scales, masks a (row, level), values, the gain with the lo plane, growth, density) and a guard of 256 bytes past each filled with a sentinel; the launch, twice, so the tickets and their sums must leave themselves zero; then, against the host's logits in double from the same bf16 operands and its level by the exact sorted threshold, every scale within 1e-3 (write level 0's carrying the host's gain; entmax 1.5's bound settles within 2.5e-5 of its threshold, about 4e-4 of a scale whose threshold is near -1 / 8), the values within a bf16 step, the gain plane within 1e-3, the growth within 5e-3 (the test matrix), at every token of the test matrix and every 61st of the cell; the rows, lo plane and masks (the format's and masks' stubs) zero, every guard byte the sentinel, each density byte 0 where its level row is masked and 255 where not -- over the five routings of `tests/integration/test_production_levels.py` (`tied`, `mixed_per_level`, `dense_only`, `both_sparse`, `grouped`) at alpha 1.5 and 2, at two shapes (3 sequences of 40 tokens, 2 write heads, hidden 96, 16 value channels; 2 of 300, 3 write heads, hidden 64, 24 channels: a tile past a sequence's end, a ragged mask word, a K tail), and at the cell. THE ROWS, at the cell `layer-alt-entmax1.5-256x256-T65536-h4` (B 1, T 65,536, H_w 4, G 1, hidden 256, widths 256 and 256, d_v 64): the launch; at hidden 0 (no ring stage); with the lo plane; and the stores alone -- the library's level epilogues and tickets, the scale `1 / w` of a zero row, with no ring, no solve and no reserved shared memory -- at two CTAs an SM, occupancy's own row (the values, written by the value job's own body, it does not write). The floor is warpline's over the kernel's declared work ([`produce.md#floor`](../internals/produce/produce.md#floor)).

<a id="forward"></a>THE WHOLE FORWARD, PREDICTED (2026-11-29, the projection, the solve, the gain and the values built, the format and masks stubs; a model, not a row): a CTA at the cell runs its four level jobs and the value job in turn, both warpgroups on each job's shared stages (a stage's EMPTY counts both), so they project and solve at once and the tensor pipe idles under a solve. A level job's K-loop is the tensor floor's 4,096 cycles where its four stages landed under the previous job's solve and epilogue (the ring's four stages are one job's K-steps at hidden 256, their 50 KB each at L2's 42.7 bytes a cycle an SM 4.6K, under the ~4-6K before it), else [`projection_tile`](projection_tile.md)'s measured L2-bound job, 5,595: ~17.6K a CTA, write level 0's gain part issuing beside its steps; the value job (its 64 channels at the 64-wide class) ~1.2K, its L2 bytes binding, and its epilogue ~0.9K of issue (built SASS); the solve on real logits ~8.9K (entmax 1.5's 3,187 a block on random tokens, the climb's measured, and softmax's ~1,250, two jobs of each); the epilogues -- the format's digits and lo bytes, the masks' ballots, ~1.5-2.5K a level job -- ~7K; the setup, the register trade and the tickets ~2.5K: **~37K cycles a CTA, 16 waves at 1.852 GHz, ~320 us** (the outputs' 323 MB at HBM's write rate are 108 us, far under it). That is the projection in series with the solve. THE LEVER is the composition's, taken once every phase is at its gate (KERNEL_STANDARDS [§19](../KERNEL_STANDARDS.md#s19)): the two warpgroups half a job apart, so one's solve and epilogue run under the other's steps on the one tensor pipe (each stage then held by one warpgroup), which brings a CTA toward its projection plus what does not hide, ~25-30K, ~215-255 us.

PREDICTION, run 20261128T081918Z-081208-723dc457 (written 2026-11-28, before it ran; its basis: warpline's floor at the cell is 101.9 us, its 323.0 MB at HBM's write rate (measure/floors/produce.work.json). THE HYPOTHESIS, NOT A FINDING until these rows name the price: at one CTA an SM a CTA's non-store time (launch, setup, its 20 ring stages' edges, the tickets, its exit) runs in series with its own writes, ~10K cycles a CTA (the CTA's ~25K warp instructions of tools/budgets/produce.json at ~2.5 a cycle) over 2,048 CTAs on 132 SMs, 15.5 waves at ~1.8 GHz: ~85 us past the floor, ~187 us; at hidden 0 the 20 stages' edges go (~100 cycles each, ~17 us a launch); at two CTAs an SM one CTA's serial time runs under the other's writes, back near the floor. The rival (the stub stores' instruction issue, their runtime division 29 of a trip's ~46 instructions) would leave hidden 0 and two CTAs an SM where the plain row is, its time inside the traced rows' epilogue phases; the traced twins' timelines (lab trace: each role's phases, the path) say which. The lo plane adds its 268.4 MB at the write rate):

- the empty pipeline at the cell: 170.00-205.00 us.
- the empty pipeline at the cell: over its floor: 1.67-2.01 times.
- the empty pipeline at the cell, hidden 0: 152.00-190.00 us.
- the empty pipeline at the cell, two CTAs an SM: 104.00-128.00 us.
- the empty pipeline at the cell, the lo plane: 255.00-292.00 us.
- the empty pipeline at the cell, the lo plane: over its floor: 1.37-1.57 times.

PREDICTION, run 20261128T095100Z-086748-f002e06d (written 2026-11-28, before it ran; its basis: the first run held at one CTA an SM (202.8 us, 1.99x the floor), at hidden 0 (186.2) and with the lo plane (267.1, 1.43x) and MISSED at two CTAs an SM (164.0 against 104-128): its traced twins name why. A lone CTA's 25-27K cycles are five job windows of ~4,550: the ring's empty edges ~1,350 (a K-step's round trip, the loader waiting on the release, the math warps on the arrival) and the EPILOGUE's stores ~2,900, 64% of the CTA, at ~11 bytes a cycle an SM; with no ring (hidden 0) a CTA still takes ~24K cycles and the launch writes at 1,736 GB/s, 55% of HBM's write rate; at two CTAs an SM each CTA takes ~40K, twice a lone one. So the price was not a serial non-store latency (the hypothesis, refuted as the main price) but the stub stores' instruction stream on the SM: ~46 instructions a 16-byte chunk, 29 of them the runtime division's dependent chain, with 8 math warps to hide it. THE STORE COMPONENT has no division (power-of-two-shaped runs: a row tile in a thread's 128-chunk stride, a share's 64 tokens two threads each): ~6 instructions a 16-byte store, ~14.2K warp instructions a CTA against ~25K (tools/budgets/produce.json). Its stores then run at the SM's write path, so a launch lies between the floor (101.9 us, every SM's writes overlapping the others' ring edges) and each CTA's serial sum (its five ring windows' ~6.75K cycles plus its 157.7 KB at HBM's write share, 13.2 bytes a cycle an SM: ~11.9K, and ~2K of setup and tickets: ~20.7K over 15.5 waves at 1.97 GHz, 163 us); at hidden 0 the sum is ~13.9K a CTA, 110 us; at two CTAs an SM one CTA's ring runs under the other's stores; the lo plane adds its 268.4 MB at the write rate):

- the empty pipeline at the cell: 110.00-165.00 us.
- the empty pipeline at the cell: over its floor: 1.08-1.62 times.
- the empty pipeline at the cell, hidden 0: 100.00-120.00 us.
- the empty pipeline at the cell, two CTAs an SM: 100.00-125.00 us.
- the empty pipeline at the cell, the lo plane: 190.00-250.00 us.

PREDICTION, run 20261128T121503Z-274366-44f4c87b (written 2026-11-28, before it ran; its basis: the store component's run held its coverage and MISSED every band (plain 204.4 us, hidden 0 195.7, two CTAs an SM 185.5, the lo plane 290.6): its stores' instructions fell ~25K to ~14.1K a CTA (ncu) and the launch did not move, so the instruction stream was not the price. ncu on the traced launch: DRAM 49% of its peak (321.5 MB written, the declared bytes), 28.8M warp instructions (~28 us of issue), no drain, store-queue or MIO stall, LONG SCOREBOARD 5 a issue, warps active 12% of peak: latency with ~2 warps a scheduler to hide it -- each 16-byte store's address reused by the next trip of a rolled loop, each ring edge a polled wait. THIS FORM: four 16-byte stores in flight a thread (each its own address), a token's run by consecutive threads (coalesced), the stub's ring one stage a job. A CTA's ~25K cycles were ~2,900 a job's epilogue (~10 latency-bound trips of ~290) and ~1,350 its ring edges; now ~4 trips a job (~1,200) and one round trip (~340): ~9.7K a CTA, under its 157.7 KB at HBM's write share (13.2 bytes a cycle an SM: 11.9K), so the launch meets the floor's write rate: 101.9 us and the tail's wave; hidden 0 and two CTAs an SM the same; the lo plane at its 186.6 us floor):

- the empty pipeline at the cell: 104.00-130.00 us.
- the empty pipeline at the cell: over its floor: 1.02-1.28 times.
- the empty pipeline at the cell, hidden 0: 102.00-128.00 us.
- the empty pipeline at the cell, two CTAs an SM: 102.00-128.00 us.
- the empty pipeline at the cell, the lo plane: 188.00-225.00 us.

PREDICTION, run 20261128T130545Z-524606-99b4f497 (written 2026-11-28, before it ran; its basis: four stores in flight and coalesced token runs moved every row ~17% (plain 170.1 us, hidden 0 163.8, two CTAs an SM 161.9, the lo plane 261.6) and missed every band: ncu on the traced launch -- DRAM 58% of its peak, lts 55%, l1tex 25%, long scoreboard 4 a issue (9 at two CTAs an SM), warps active 11% -- still latency with ~9 warps an SM. The move from one store a trip to four (a row tile's 8 trips to 2) bought 17%, so a trip's latency is ~a third of a CTA's time and the rest is the stall a instruction (~7 a issue) of the rest of its stream. THIS FORM: eight stores in flight a thread, a share's row tile in one trip (2 -> 1): the trips' third shrinks by about half, ~6% of the launch; the rest stays. THE OCCUPANCY ROW tests the claim that what remains is the CTA's ~9 warps an SM: the stores alone (the epilogues and tickets, no ring, no reserved shared memory) at three CTAs an SM, ~27 warps (four would spill at 56 registers a thread): if occupancy is the gap they reach the floor's write rate, 102-122 us; at two CTAs an SM the launch closed only 5% (170.1 -> 161.9), so a row near 155-165 would refute it and name the SM's store path):

- the empty pipeline at the cell: 150.00-168.00 us.
- the empty pipeline at the cell, hidden 0: 144.00-162.00 us.
- the empty pipeline at the cell, two CTAs an SM: 143.00-161.00 us.
- the empty pipeline at the cell, the lo plane: 235.00-259.00 us.
- the empty pipeline at the cell, the stores alone, three CTAs an SM: 102.00-122.00 us.

PREDICTION, run 20261129T004300Z-430704-7a1c9527 (written 2026-11-28, before it ran; its basis: the eighth run held the plain row (165.1 us) and missed the rest; the stores alone at three CTAs an SM took the skeleton's 161.4 us, so occupancy was not the gap. write_pattern then priced every part of the stores alone at the cell (runs 20261128T141016Z-962820-c55fb716 and 20261128T220523Z-920449-1961a050, each band held on the second): HBM at the store form's rate 105.4 us, the regions a CTA ~1.2, the scales' partial sectors ~35.8 (token-major over the heads, each 32-byte sector written in pieces by four CTAs and read back to merge), the tickets' serial tail ~12.9 (the last CTA's 64 dependent atomic exchanges after every other CTA's stores), the side work ~3.8 and the library's store code ~2.3; its form reproduced the stores alone within 1.5%. THIS FORM: the scales head-major (a share's scales one run of whole sectors; the owner's 2026-11-28 ruling, the layout a free axis) and the tickets' growth copy a thread a channel. Each row loses the two named prices, ~48.7 us: the stores alone 161.4 -> ~112.7; the plain launch 165.1 -> ~116.4; hidden 0 170.9 -> ~122.2; two CTAs an SM 161.4 -> ~112.7; the lo plane 260.7 -> ~212.0 (its 268 MB more at the store form's rate, its scales and tail the same)):

- the empty pipeline at the cell: 110.00-125.00 us.
- the empty pipeline at the cell, hidden 0: 114.00-130.00 us.
- the empty pipeline at the cell, two CTAs an SM: 107.00-122.00 us.
- the empty pipeline at the cell, the lo plane: 200.00-225.00 us.
- the empty pipeline at the cell, the stores alone, three CTAs an SM: 107.00-120.00 us.

PREDICTION, run 20261129T193447Z-849893-3357ae70 (written 2026-11-28, before it ran; its basis: a re-take of the previous run's form, at the producer branch's rebased commit (302d1956): the previous run's bands, its rows measured at ebe508bd (plain 122.98 us, hidden 0 119.49, two CTAs an SM 114.50, the lo plane 201.22, the stores alone 114.30)):

- the empty pipeline at the cell: 110.00-125.00 us.
- the empty pipeline at the cell, hidden 0: 114.00-130.00 us.
- the empty pipeline at the cell, two CTAs an SM: 107.00-122.00 us.
- the empty pipeline at the cell, the lo plane: 200.00-225.00 us.
- the empty pipeline at the cell, the stores alone, three CTAs an SM: 107.00-120.00 us.

PREDICTION, the run to come (written 2026-11-29, before it ran; its basis: the re-take held every band (plain 123.55 us, hidden 0 120.64, the lo plane 200.96, the stores alone 113.38); the solve on the projection's stub was built and never ran. THIS FORM: the PROJECTION, the GAIN and the VALUES built (docs/internals/produce/produce.md#projection, #gain, #values): the loader's tensor copies stage a K-step's x tile and the job's weight rows, each math warpgroup runs its job's width class as 64-column steps over the ring, a level job adds the bias behind its wait (a shared row a warpgroup) and solves the real logits (the inputs hashed so a row's logits span about two units), write level 0's job takes the gain's products on the CUDA cores under its steps and stores its scale gained, and the value job (last, its 64 channels at the 64-wide class) stores its values raw and adds their growth part. A level job's K-loop is the tensor floor's 4,096 cycles where the loader filled its four stages under the previous job's solve and epilogue (4 x 1,150 at L2's 42.7 bytes a cycle an SM under ~4-5K), else projection_tile's measured L2-bound job, 5,595 (write level 0's gain part ~119 instructions a stage a warp beside its steps' ~145: issue does not bind); the two warpgroups solve at once, the tensor pipe idle under it: entmax 1.5 3,187 a block on random tokens (the climb's measured), softmax ~1,250 (16 exponents a clock an SM, UNMEASURED); the level epilogues' stores ~1,200 a job (the store component's rows); the value job's K-loop ~1.2K (24 KB a stage at L2's rate) and its epilogue ~0.9K of issue (~355 instructions a warp, built SASS). A CTA is ~18.8K of K-loops, ~8.9K of solves, ~5.7K of epilogues and ~2.5K of setup and tickets, ~36K, over 16 waves (2,048 CTAs on 132 SMs) at 1.852 GHz: ~310 us; at hidden 0 no K-step (the logits the bias alone, the same solves): ~17K, ~148 us; the lo plane its row tiles' zero stores again, ~4.8K a CTA more issue (its 268 MB under HBM's write rate): ~41K, ~352 us; the stores alone unchanged):

- the empty pipeline at the cell: 280.00-350.00 us.
- the empty pipeline at the cell: over its floor: 1.92-2.40 times.
- the empty pipeline at the cell, hidden 0: 130.00-175.00 us.
- the empty pipeline at the cell, the lo plane: 315.00-395.00 us.
- the empty pipeline at the cell, the stores alone, two CTAs an SM: 108.00-122.00 us.

MEASURED (NVIDIA H100 80GB HBM3, Nebius preemptible VM e00bahpjzd7hcepgfm, driver 580.196.07; 2026-11-29, the experiment at
302d1956, run 20261129T193447Z-849893-3357ae70; 7 repetitions, the 5 checked variants exact; the median, the widest
spread of a row 7.3%; the clock as the card left it):

| the figure | measured | the prediction | held |
|---|---:|---|---|
| the empty pipeline at the cell | 123.55 us | 110.00-125.00 us | held |
| the empty pipeline at the cell, hidden 0 | 120.64 us | 114.00-130.00 us | held |
| the empty pipeline at the cell, two CTAs an SM | 114.53 us | 107.00-122.00 us | held |
| the empty pipeline at the cell, the lo plane | 200.96 us | 200.00-225.00 us | held |
| the empty pipeline at the cell, the stores alone, three CTAs an SM | 113.38 us | 107.00-120.00 us | held |

The record's rows:
- the empty pipeline at the cell: 123.55 microseconds a launch.
- the empty pipeline at the cell, every warp's phases stamped: 143.04 microseconds a launch.
- the empty pipeline at the cell, hidden 0: 120.64 microseconds a launch.
- the empty pipeline at the cell, hidden 0, every warp's phases stamped: 137.15 microseconds a launch.
- the empty pipeline at the cell, two CTAs an SM: 114.53 microseconds a launch.
- the empty pipeline at the cell, two CTAs an SM, every warp's phases stamped: 137.09 microseconds a launch.
- the empty pipeline at the cell, the lo plane: 200.96 microseconds a launch.
- the empty pipeline at the cell, the stores alone, three CTAs an SM: 113.38 microseconds a launch.

Record: `data:records/fsla/measure/lab/produce_skeleton.run/20261129T193447Z-849893-3357ae70/output.json`.
