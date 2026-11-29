# `carry_supply`

Mirrors `measure/lab/experiments/carry_supply.cu`, an experiment of the lab
([`docs/internals/tools/lab.md`](../internals/tools/lab.md)): THE SUPPLY'S PART HARNESS
([`internals/carry/carry_supply.md`](../internals/carry/carry_supply.md)).

Does the library's light supply hand each consumer, in its order, every (tile, window)'s live tokens from the range words -- 64 a slot,
each read head's in turn on the read side -- with their value lines in the rows form and their staged rows exactly, and what does a
window cost a CTA with every other component a stub?

THE FORM. The composed kernel (`carry_cta`) on the design cell's plan, written by the host: two levels of 256 digits, the box 32 x 16, the
fold tile 4 x 16 (one block: the folds alternate the tiles), the read tile 32 x 4; one batch, one write head read by two read heads; the
write side masked on level 0 and the read side on level 1, a digit live with probability 1 / 64, the range words ORed on the host at the
plan's tiles into the workspace at the plan's layout. The kernel's tracer, on each consumer warpgroup's first thread, copies every slot it
takes -- its word, its places, its staged rows and its value rows -- into a log for the first 4 CTAs, and the host walks the same schedule
from the masks and the operands and compares every byte. ROWS: the checked call (4 windows, the log on) and the same call timed with the
log off (256 windows, unchecked: its slots are the checked schedule's).

ITS BUILD (sm_90a): no stack frame at the supply's 64 registers; the supply's loops and the slots' waits wrapped in convergence regions
(`LOOP_CONVERGENCE` at most 90 plain, 110 with the log); its loop bodies are the supply's SASS price
([`internals/carry/carry_supply.md`](../internals/carry/carry_supply.md#budget)).

NOT RUN: no H100 row exists. PREDICTED, before a run, from the SASS price of the cut (about 712 warp instructions a read (tile, window)
of 2 slots, 436 a fold one of 1; [`internals/carry/carry_supply.md`](../internals/carry/carry_supply.md#budget)): the read ring is the
path, its one warp's 4 tiles a window about 2,850 cycles of issue and 8 (tile, head) listings each behind its range words' round trip
(about 600 to 700 cycles, unhidden), a window of a CTA 6,000 to 9,000 cycles; the fold rings' about 1,750 of issue and 4 round trips
under it; every slot of the 4 CTAs exact.
