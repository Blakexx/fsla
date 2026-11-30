# `carry_fold`

Mirrors `measure/lab/experiments/carry_fold.cu`, an experiment of the lab
([`docs/internals/tools/lab.md`](../internals/tools/lab.md)): THE FOLDS' PART HARNESS
([`internals/carry/carry_fold.md`](../internals/carry/carry_fold.md)).

Does the library's fold -- each slot's coefficients expanded from the staged bytes into register A and stepped on its value lines, the den
its A fragments' sum, the state published a window into the image in the readout's order -- leave every window's image equal to the
oracle's state as of the window's start, at each of the folds' shares of the tiles and with a narrow level, and what does a window cost a
CTA with the readout built ([`carry_read`](carry_read.md))?

THE FORM. The composed kernel (`carry_cta` at depth 2: the supply, the folds and the readout built) on a plan written by the host;
the operands are the bundle's contract -- a masked level's byte zero where its mask bit is (a digit live with probability 1 / 64), random
elsewhere, random scales, bf16 values in [-1, 1] -- so the oracle's state is every token's, whatever the listing skips. The readout's
tracer copies each window's image and den plane as it reads them, for the first 4 CTAs' first 4 windows; the host forms each token's
coefficient as the kernel rounds it (the bytes' product times the scales' product, one fp32 rounding, then bf16), sums the state in double,
and compares each image entry within 0.008 of its value and 1e-5 of its terms' absolute sum (bf16's rounding and the steps' fp32 order), the
den plane's column 0 the same. ROWS: the design plan (box 32 x 16, fold tile 4 x 16, one block: the folds alternate the tiles; read tile
32 x 4), a fold tile of 16 x 16 (four blocks, two a fold, the second block's rows on level 0), and a box 2 x 256 with a fold tile 2 x 32 (level
0 two digits, staged from the word that holds them: the tile's shift), each checked over 4 windows; and the design plan timed with the log off
(256 windows, unchecked: its fold is the checked one's), with its STAMPED TWIN (`timed<false, true>`, through the carry's stamped CTA,
[`carry_read`](carry_read.md#stamped)'s form: every warp's launch entry and exit), an edges row `lab trace` reads. Its warpline static
checkers (the lab's SASS check over the three kernels) are the build's validation, in the gate; the stamped row's run-time check against a
floor band is NOT BUILT (no band for a part harness's window yet, owed with the op's floor gate).

ITS BUILD (sm_90a): no stack frame at the folds' 184 registers; a slot's issues under its count's exits and the block's switch (`BSSY` at
most 104); the loops' convergence regions at most 190 (`LOOP_CONVERGENCE`); the fold's loop bodies are its SASS price
([`internals/carry/carry_fold.md`](../internals/carry/carry_fold.md#budget)).

NOT RUN: no H100 row exists (`bazel build //measure/lab:carry_fold.store`, about 6 to 9 minutes with the stamped twin). PREDICTED, before a run, from the SASS
prices: at the design plan a fold's window is its 4 tiles of about 62 listed tokens, 4 steps each -- 16 issues of about 85, 4 slots of
about 20 and a publish of about 197: about 1,640 warp instructions a fold warp, two fold warps a scheduler, so about 3,300 issue cycles a
window, beside the supply's 3,000 to 4,000 ([`carry_supply`](carry_supply.md)) and, with the readout built, its 4,300 a readout warp on each
scheduler ([`carry_read`](carry_read.md)): a window of a CTA 8,000 to 10,000 cycles, issue-bound; the tensor pipe's 32 fold issues' 32 cycles each
about 1,000. Every image entry of the 3 checked plans within its room.
