# `wgmma_selfpipe`

Mirrors `measure/lab/experiments/wgmma_selfpipe.cu`, an experiment of the lab
([`docs/internals/tools/lab.md`](../internals/tools/lab.md)).

Does a warpgroup that pipelines itself -- every `m64n64k16` its own commit group, two groups in flight, its
descriptors held outside the loop, the next step's register A expanded from bytes under the running step -- reach the
tensor pipe's 32 cycles a step? Where do `wgmma_regs` (record `data:records/fsla/measure/lab/wgmma_regs.run/20261111T043956Z-24f3e960/output.json`)' 40 unexplained cycles come from? And do a
readout's `red.global` adds from its registers overlap its next block's steps?

THE FORM. One or two warpgroups a CTA, a CTA an SM. Six step rows: A held or from shared memory, each step waited out
(the anchors, [`wgmma_rate`](wgmma_rate.md)'s K = 1 rows) or two groups in flight; A expanded each step from bytes into
the third of three buffers after the wait that retires the step two back ([`carry_roles`](carry_roles.md)' compile:
written inside the open stage, ptxas serializes the steps, C7513); A held with B's descriptor derived inside the loop.
Three adds rows, one warpgroup: a block of 8 steps (64 readers on M, K 128) into one of two accumulator sets, then the
block's 64 lines added to the CTA's own rows by `red.global.add.v2.f32` -- the steps alone, the adds alone, and both,
a block's adds before the next block's steps. Every accumulator and the both-row's output lines are checked against
the host's.

THE PREDICTION, written before any run (cycles a step, one warpgroup / two): the anchors 96 / 98 and 105 / 103; A held,
two in flight, 48 / 64; A shared, two in flight, 53 / 64; A expanded, 48 / 64; the descriptor in the loop 136 / 140 if
it is the 40 cycles, else 48 / 64. Cycles a block: the steps alone ~430, the adds alone ~1,230 (128 lines of 128 bytes at
[`drain_rate`](drain_rate.md)'s 9.6 cycles a line), both ~1,290 if the adds overlap the next block's steps, ~1,660 if
they serialize.

NOT MEASURED: the experiment has not run (it runs on the next hold).
