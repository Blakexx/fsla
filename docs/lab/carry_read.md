# `carry_read`

Mirrors `measure/lab/experiments/carry_read.cu`, an experiment of the lab
([`docs/internals/tools/lab.md`](../internals/tools/lab.md)): THE READOUT'S PART HARNESS
([`internals/carry/carry_read.md`](../internals/carry/carry_read.md)).

Does the library's readout -- a read slot's 64 readers' coefficients expanded from the staged bytes into register A, stepped on the image's rows and
on its den plane over the read tile's leaves, the sums added from registers at the readers' output lines -- leave `num` and `den` equal to the
oracle's readout of the state the folds publish, at both of its compiled forms and with narrow levels, and what does a window cost a CTA with
every component built?

THE FORM. The composed kernel (`carry_cta` at depth 2: the supply, the folds and the readout built) on a plan written by the host, the grid the
first 4 CTAs alone on a checked row (so the output is their boxes' readout) and the whole grid on the timed one; the operands are the bundle's
contract -- a masked level's byte zero where its mask bit is (a digit live with probability 1 / 64), random elsewhere, random scales, bf16 values
in [-1, 1]. The host forms each box's state as of each window's start in double from every token's bf16 coefficient, rounds it to bf16 as the
image holds it, and reads it out by each reader's coefficient as the kernel rounds it (the bytes' product times the scales' product, one fp32
rounding, then bf16); `num` and `den` are compared within 1% of their terms' absolute sum (the image's bf16 rounding of the folds' fp32 order,
and the steps'). ROWS: the design plan (box 32 x 16, read tile 32 x 4: its inner level 4 digits, the NARROW form), a read tile of 4 x 16 (the WIDE
form; the fold tile 16 x 16, two blocks a fold), a box of 2 x 256 with a read tile of 2 x 64 (level 0 two digits, staged from the word that holds
them), and a read tile of 32 x 1 (level 1 one digit: the inner level is level 0), each checked over 4 windows; and the design plan timed over the
whole grid (256 windows, unchecked: its readout is the checked one's), with its <a id="stamped"></a>STAMPED TWIN (`timed<true>`, the lab's compile switch, through the carry's stamped CTA
`measure/lab/carry_harness.cuh`, which `carry_fold` shares: warpline's
stamps of every warp's launch entry and exit and its clock's words stored as read, each from an opaque thread index, so no fact crosses a role's
body -- held, they spill the supply's 64, the build's; a readout mark a window spills the readout's 80), an edges row `lab trace` reads ([`../internals/tools/lab.md`](../internals/tools/lab.md#trace)). Its warpline static checkers (the
lab's SASS check, `LOOP_CONVERGENCE`, `BSSY`, no local memory) are the build's validation, in the gate. NOT RUN: the stamped row's run-time
check against a floor band -- the carry's work function priced by warpline's floor (`measure/floors/carry_model`) has no band for a part
harness's window yet (owed with the op's floor gate).

ITS BUILD (sm_90a): no stack frame at the readout's 80 registers; the folds' issue switches and the readout's form and line switches under `BSSY`
(at most 104); the loops' convergence regions at most 190 (`LOOP_CONVERGENCE`); the readout's loop bodies are its SASS price
([`internals/carry/carry_read.md`](../internals/carry/carry_read.md#budget)).

NOT RUN: no H100 row exists (`bazel build //measure/lab:carry_read.store`, about 6 to 10 minutes). PREDICTED, before a run, from the SASS prices
and the fold's and supply's predictions ([`carry_fold`](carry_fold.md), [`carry_supply`](carry_supply.md)): every checked entry within its room;
at the design plan a window is 4 read tiles of about 125 listed readers (a reader live on a tile's 4 digits of its masked level, 1 - (63/64)^4),
2 slots a tile of 8 k-steps, the narrow form: about 64 k-steps of 48 and 8 slots of 155, about 4,300 warp instructions a readout warp, on each
scheduler beside two fold warps' 3,300 and a supply warp's -- a window of a CTA 8,000 to 10,000 cycles, issue-bound; the readout's shared-memory
port about 2,200 wavefronts a window, under it.
