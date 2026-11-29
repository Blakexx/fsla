# `write_pattern`

Mirrors `measure/lab/experiments/write_pattern.cu`, an experiment of the lab
([`docs/internals/tools/lab.md`](../internals/tools/lab.md)).

At what rate does the H100 write the producer's outputs at its cell, and which part of their address pattern prices it? The producer's floor ([`produce.md`](../internals/produce/produce.md#floor)) prices its 323.0 MB at HBM's write rate as [`stream_rate`](stream_rate.md) measured it, each CTA one contiguous slice; the library's stores alone at the cell ([`produce_skeleton`](produce_skeleton.md)) wrote them at about two thirds of it.

THE FORM. One kernel, one store form, three address maps of the same bytes. The producer's grid (2,048 CTAs: a sequence's 128-token tile and a write head, tiles fastest) at its stores alone's occupancy (three CTAs an SM, held by reserved shared memory); two warpgroups a CTA, each its 64-token share, 16 bytes a store and 8 in flight a thread. A share's 78,848 bytes: four level-sides' 16 KB row tiles, two masked rows' 2 KB of words, four level-sides' 64 scales of 4 bytes, and 64 tokens' 128 bytes of values. THE SLICE writes a share's bytes as one contiguous run (the floor's form at the producer's grid); WHOLE SECTORS writes the producer's regions with each scale plane head-major, so a share's 64 scales are one 256-byte run and every 32-byte sector is whole; THE TOKEN-MAJOR SCALES map (its rows named "its regions as the producer lays them out", the producer's form when they ran) writes the rows as [`api.md`](../api.md#tile-major) lays them out and the scales token-major over the heads, so each 32-byte sector of a scale plane is written in pieces by the four heads' CTAs; the producer writes its scales head-major, as WHOLE SECTORS does ([`api.md`](../api.md#head-major-scales)). THE SIDE WORK adds to the token-major map what the library's stores alone do beside their stores -- each share's growth part (64 atomic adds into its write head's sums) and the CTA's tickets (the masked rows' counts, its write head's sequence ticket, the launch's ticket and the density) -- once in the library's form (thread 0 alone, the sequence's last CTA copying the 64 sums one dependent atomic exchange after another) and once spread (that copy a thread a channel). Every output byte and a guard past each is checked after a launch from a sentinel, and where the side work runs the growth, the density, the sums and the tickets too.

PREDICTION, run 20261128T141016Z-962820-c55fb716 (written 2026-11-28, before it ran; its basis: the floor prices the producer's 323.0 MB at HBM's write rate as stream_rate measured it, each CTA one contiguous slice: 3,170 GB/s, 101.9 us; the library's stores alone at the cell (produce_skeleton, run 20261128T130545Z-524606-99b4f497) took 161.4 us, ~2.0 TB/s, at the same grid and occupancy as these rows, and ncu on its traced twin read DRAM at 58% of its peak whether one CTA an SM or two (warps active 11% and 22%), 16.2 MB READ back during a launch that reads nothing, and L2 write sectors 1.68x DRAM's bytes. THE HYPOTHESIS, NOT A FINDING until these rows name the price: the scales' 4-byte words, token-major over the four heads, leave every 32-byte sector of the 4.2 MB of scales written in four pieces by four CTAs at different times, so the L2 fetches each partial sector from DRAM to merge it (131K sectors x 4 pieces x 32 bytes = 16.8 MB, the reads seen) and HBM turns its bus between those scattered reads and the write stream. So THE SLICE, the same bytes one run a share, writes at the floor's rate (102-115 us: 101.9 and the launch's last partial wave of the 5.2 at 396 CTAs); WHOLE SECTORS, every run 256 bytes or more and sector-whole, writes near it (104-122 us); THE PRODUCER'S OWN reproduces the stores alone (152-170 us). The rival: the ~8 regions a CTA writes cost HBM's page locality, which would leave WHOLE SECTORS with THE PRODUCER'S OWN (above 145 us) and the slice alone at the floor; a slice above 125 us would say the form itself (256 threads, 8 in flight, three CTAs an SM) does not reach HBM's write rate and name the store form):

- the producer's 323.0 MB at the cell, three CTAs an SM: a share's bytes one contiguous run: 102.00-115.00 us.
- the producer's 323.0 MB at the cell, three CTAs an SM: its regions, every sector whole: 104.00-122.00 us.
- the producer's 323.0 MB at the cell, three CTAs an SM: its regions as the producer lays them out: 152.00-170.00 us.
- the producer's 323.0 MB at the cell, three CTAs an SM: its regions as the producer lays them out: over the slice: 1.35-1.65 times.

PREDICTION, run 20261128T220523Z-920449-1961a050 (written 2026-11-28, before it ran; its basis: the first run held three bands (the slice 104.6 us, 97% of HBM's write rate; whole sectors 106.9; the producer's own 1.38x the slice) and MISSED the producer's own below its band (144.0 against 152-170): the scales' partial sectors price ~37 us (the hypothesis held; the regions a CTA ~2 us, the rival refuted), but the library's stores alone (161.4 us, produce_skeleton) take 17.4 us more than their own address pattern. THE HYPOTHESIS, NOT A FINDING until these rows name the price: that CTA's side work, and of it the tickets' serial tail -- its write head's last CTA copies the d_v = 64 growth sums by thread 0 alone, each atomic exchange's result stored before the next is issued, ~64 L2 round trips of ~450-650 cycles (~0.25-0.35 us each, ~16-22 us), and the last write head's copy runs after every other CTA's stores, so the launch's end waits on it. So the first three rows repeat (102-108, 104-110, 140-148 us); THE LIBRARY'S FORM lands with the library's stores alone (155-166 us); SPREAD, the copy a thread a channel (one round trip), stays within ~6 us of the producer's own (143-150 us). The rivals: the growth's contended adds (each write head's 64 sums take 1,024 adds each) or the per-CTA barrier and tickets would leave SPREAD with the library's form (above 155 us); the library's form near the producer's own (below 150 us) would say the side work is not the 17 us and name the library's store code (its runtime-shaped runs, the plan's fields read from the grid constant)):

- the producer's 323.0 MB at the cell, three CTAs an SM: a share's bytes one contiguous run: 102.00-108.00 us.
- the producer's 323.0 MB at the cell, three CTAs an SM: its regions, every sector whole: 104.00-110.00 us.
- the producer's 323.0 MB at the cell, three CTAs an SM: its regions as the producer lays them out: 140.00-148.00 us.
- the producer's 323.0 MB at the cell, three CTAs an SM: its regions as the producer lays them out, with the growth and the tickets in the library's form: 155.00-166.00 us.
- the producer's 323.0 MB at the cell, three CTAs an SM: its regions as the producer lays them out, with the growth and the tickets spread: 143.00-150.00 us.
- the producer's 323.0 MB at the cell, three CTAs an SM: its regions as the producer lays them out, with the growth and the tickets in the library's form: over spread: 8.00-22.00 us.

MEASURED (NVIDIA H100 80GB HBM3, Nebius preemptible VM e00qk5pymttcc15mtx, driver 580.196.07; 2026-11-28, the experiment at
2098a5c7, run 20261128T220523Z-920449-1961a050; 7 repetitions, the 5 checked variants exact; the median, the widest
spread of a row 6.0%; the clock as the card left it):

| the figure | measured | the prediction | held |
|---|---:|---|---|
| the producer's 323.0 MB at the cell, three CTAs an SM: a share's bytes one contiguous run | 105.41 us | 102.00-108.00 us | held |
| the producer's 323.0 MB at the cell, three CTAs an SM: its regions, every sector whole | 106.59 us | 104.00-110.00 us | held |
| the producer's 323.0 MB at the cell, three CTAs an SM: its regions as the producer lays them out | 142.40 us | 140.00-148.00 us | held |
| the producer's 323.0 MB at the cell, three CTAs an SM: its regions as the producer lays them out, with the growth and the tickets in the library's form | 159.14 us | 155.00-166.00 us | held |
| the producer's 323.0 MB at the cell, three CTAs an SM: its regions as the producer lays them out, with the growth and the tickets spread | 146.24 us | 143.00-150.00 us | held |
| the producer's 323.0 MB at the cell, three CTAs an SM: its regions as the producer lays them out, with the growth and the tickets in the library's form: over spread | 12.90 us | 8.00-22.00 us | held |

The record's rows:
- the producer's 323.0 MB at the cell, three CTAs an SM: a share's bytes one contiguous run: 105.41 microseconds a launch.
- the producer's 323.0 MB at the cell, three CTAs an SM: its regions, every sector whole: 106.59 microseconds a launch.
- the producer's 323.0 MB at the cell, three CTAs an SM: its regions as the producer lays them out: 142.40 microseconds a launch.
- the producer's 323.0 MB at the cell, three CTAs an SM: its regions as the producer lays them out, with the growth and the tickets in the library's form: 159.14 microseconds a launch.
- the producer's 323.0 MB at the cell, three CTAs an SM: its regions as the producer lays them out, with the growth and the tickets spread: 146.24 microseconds a launch.

Record: `data:records/fsla/measure/lab/write_pattern.run/20261128T220523Z-920449-1961a050/output.json`.
