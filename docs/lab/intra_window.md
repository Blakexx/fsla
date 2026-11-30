# `intra_window`

Mirrors `measure/lab/experiments/intra_window.cu`, an experiment of the lab
([`docs/internals/tools/lab.md`](../internals/tools/lab.md)).

`intra_chain` (record `data:records/fsla/measure/lab/intra_chain.run/20261113T194959Z-4b1fda80/output.json`) measured the intra's chain a tile pair on constant tiles. What does the intra cost a
WINDOW on hopper as a kernel of its own, on real rows -- every pair of a window's 1,024 tokens whose writer is not
after its reader, exact against the host -- and so what is its share of a call beside the carry's
([`carry_window`](carry_window.md))? The hopper intra is a kernel run beside the carry, not a role in its CTA
([`ARCHITECTURE.md`](../ARCHITECTURE.md#64-the-intra--the-within-window-term)); this is its first form.

THE FORM. A CTA a tile of 64 READERS, 16 CTAs a window, a CTA an SM: one compute warpgroup and one loader warp.
- THE ROWS ARE STAGED BY TENSOR COPIES. A level's rows are token-major in global memory, 256 bytes a token; a step
  reads its operand 16 bytes a token a line, 8 tokens a brick. So a copy is a BOX of 64 tokens by one 16-digit
  block, a kilobyte landed as 64 consecutive lines, and a step's descriptor finds a token's second 16 digits one
  block on. The values likewise: a box of 64 tokens by 8 channels, a line a writer's 8 channels. The readers' two
  levels land once a CTA (32 copies); a tile of 64 WRITERS -- its two levels and its values, 40 copies issued in
  two instructions, a lane a copy -- lands a trip ahead of its use, two slots deep.
- A TRIP is `intra_chain`'s tile pair on those tiles: each level's pair products as 8 integer steps, the levels
  multiplied in fp32, the pairs whose writer is after its reader dropped on the diagonal tile, the weight rounded to
  bf16 in place as the A of 4 value steps. The value steps are 72 columns wide: the 65th column is the den's, a
  constant brick of ones behind the values' 8.
- A CTA's last act is its 64 tokens' lines: f16 pairs added to the output and the den's sums. Reader tile `i` runs
  `i + 1` trips, so a window is 136.
TWO FORMS OF THE ROWS in global memory: TOKEN-MAJOR, the bundle's (the copies above), and TILE-MAJOR -- a tile of 64
tokens its blocks one after another, each block a token's 16 bytes a line, which is the layout a step reads -- where
a tile's level is one contiguous copy of 16 KB and its values one of 8. A third form is MIXED: the levels tile-major and the values
token-major, as a reader of a token's values at one run would have them.

THE WINDOW'S SIZE (its own rows, that third form): 256, 512 and 2,048 tokens beside 1,024 -- 4, 8 and 32 reader
tiles a window. The intra's pairs a token are half the window, so its cost a token should follow the window.

The cell: a level's row is 8 live digits of byte 1 (a pair's weight at most 64, exact in bf16 and in every sum), a
value 1 or 2; every output value and every den sum is checked against the host's. Shared memory 114 KB.

MEASURED (H100 80GB HBM3, 132 SMs, vast.ai instance 60547171, driver 595.91.07; 2026-11-13, the experiment at
d6fe34f6; 7 repetitions, 8,192 tokens; each row's 524,288 output values and 8,192 den sums exact; the median):

| the rows in global memory, a window of 1,024 tokens | SM-cycles a window | a trip | SM-cycles a token |
|---|---|---|---|
| token-major, a tile landed as 40 tensor copies of a kilobyte | 428,171 | 3,148 | 418 |
| tile-major, a tile landed as 3 contiguous copies | 171,907 | 1,264 | 168 |
| the levels tile-major, the values token-major: 2 contiguous copies and 8 tensor copies | 180,455 | 1,327 | 176 |

| the window, the levels tile-major and the values token-major | trips a window | SM-cycles a token |
|---|---|---|
| 256 tokens | 10 | 67 |
| 512 tokens | 36 | 103 |
| 1,024 tokens | 136 | 176 |
| 2,048 tokens | 528 | 346 |

WHAT IT SHOWS.
- THE INTRA COMPOSES, EXACTLY, as a kernel of its own: the integer steps' operands as tensor copies land them, the
  weights in place as the value steps' A, the den as the 65th column, a token's line from registers.
- THE LEVELS' LAYOUT IS THE COST: token-major, a trip is 3,148 cycles where its chain alone is 985
  (`intra_chain`) -- 40 copies of a kilobyte a writer tile hold it -- and with the levels
  tile-major it is 1,327, the values' order then worth 63 cycles a trip (1,264 with the values tile-major too).
- THE VALUES STAY TOKEN-MAJOR: their order is 5% of the intra's window, and the carry's producers, who read a
  token's values as one run, lose most of a window to them tile-major ([`carry_window`](carry_window.md)). The
  levels tile-major and the values token-major is the layout both readers' measurements give.
- THE COST A TOKEN FOLLOWS THE WINDOW: 67, 103, 176 and 346 SM-cycles a token at 256, 512, 1,024 and 2,048 tokens -- some
  160 a token a 1,024 of window over about 27 that does not move with it. The window is the plan's (R24);
  the carry's steps hold 16 entries a list at 1,024 at its cell, and its cost at another window is not measured.
- AGAINST ITS OWN ARITHMETIC: a pair of tokens is 512 byte products and 72 value products; at the measured step
  rates (an integer step 36 cycles, a value step some 35) a window of 1,024 is 96 SM-cycles a token of tensor work,
  and the kernel is 1.8 times that -- the steps' groups, the weights' arithmetic and the staging. A window's rows are
  655 KB and the kernel lands 5.9 MB a window: a writer tile is landed once by every reader tile's CTA after it.
- BESIDE THE CARRY (176 against its 824 SM-cycles a token with no clock inside a role,
  [`carry_window`](carry_window.md)) the intra in that layout is about a fifth of the carry's window. Adjacent
  measurements of two labs at their own cells, not a call: the tables here are 2 MB a level, cached, and no pair is
  skipped.
- NOT MEASURED HERE: a window whose tile pairs are skipped by unions; rows the cache does not hold. The two kernels
  launched together are [`call_pair`](call_pair.md)'s.

Record: `data:records/fsla/measure/lab/intra_window.run/20261113T210155Z-df0ea0ad/output.json`.
