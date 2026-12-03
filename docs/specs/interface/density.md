---
id: interface/density
spec: The prefill takes a uint8 density a (head, level) beside the masks, byte b meaning (b + 1) / 256 of the level's digits live and 255 the dense flag; it chooses a layout among exact forms and changes no result.
applies-to:
  - "fsla/routing/masks.py"
  - "fsla/ops/prefill.py"
  - "csrc/fsla/src/carry_plan/**"
---
## What

One `torch.uint8` tensor `[1 + G, D]` on the rows' device: <a id="rows"></a>rows `0 .. G-1` read head `g`, row `G` the write side. A byte `b`
is `(b + 1) / 256` of the level's digits live, <a id="logical-width"></a>counted over its ALIGNED width (Blake 2026-12-03, the amendment of
"Any level width": the digits past the logical width are never live; [two topologies](../state/format.md#two-topologies)); every byte is valid, so the call checks type, shape, dtype and device and
nothing about values. A level-side with no mask (absent, dense) is dense over its LOGICAL width: its byte is the logical over the aligned width
(255 where they are one), never a whole 100% assumed, and its mask is never read. The helpers round to the nearest 256th in integers: with `live` set bits of `total`
(token, digit) pairs, `b = clamp((2 * 256 * live + total) // (2 * total), 1, 256) - 1`.

The density is the one measured statistic a kernel keys on: it chooses a LAYOUT among forms that are all exact, through
`uniform_switch`, once a call, and changes no result while the masks keep their guarantee. The host reads no density;
decode takes none. <a id="independence"></a>Within a level the digits' liveness is independent given the density (the declared assumption), so a
tile's expected token list is computed from the density alone.

## Why

Blake (2026-11-24): "The reason I said declared never detected was cause I couldn't think of a good way to do it. This
seems like a good one."; "weights should be outside the masks ... They need not be coupled, and are independent variables
really"; "a flag that says \"this is all dense\" that we can read to skip loading those masks for the OR, and also to skip
producing those masks"; "It's fine if we mark something as dense when it's possible it's like 99.99 due to rounding";
(2026-11-29) "(b+1)/256 is fine then"; "yeah this is our declared assumption, its related to our idea that per level, the
sparsity patterns are independent per digit".
