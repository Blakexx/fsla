---
id: interface/masks
spec: A mask is one bit a (head, level, token, digit), the write side included; on the prefill a 0 is the caller's guarantee the row is zero, and decode takes none.
applies-to:
  - "fsla/routing/masks.py"
  - "fsla/ops/prefill.py"
---
## What

`fsla.Masks(consumer, read, write)`: `write` one int32 tensor a level, `read` one such tuple a read head (an entry may be
`None`, dense; a tied head's is the write side's own tensor); `consumer = "prefill"`. A level's mask is int32 `[B, H_w,
ceil(T / 32), width_l]` a (head, level), `width_l` the level's ALIGNED width
([two topologies](../state/format.md#two-topologies)), token-packed: bit `t % 32` of word `t // 32` is token `t` live at
that digit; bits past `T` are zero, and so are the bits of the digits past the level's logical width. The masks are validated for shape, dtype and device, never for their values.

The prefill's published math is over the rows and the values. A mask bit of 0 is the caller's guarantee that the entry's
row is zero (if it is not, the result may be wrong); a bit of 1 guarantees nothing. How the kernels use the bits is not
exposed: <a id="suggestion"></a>the masks are a suggestion the kernels may take. Decode takes no mask: its step ballots the digits it loads.

<a id="mask-bit"></a>The producer emits the prefill's masks, its bit saying the quantized u8 digit is nonzero (balloted in the epilogue that
writes it). <a id="no-mask-dense"></a>A (head, level) whose declared activation cannot make exact zeros has no mask (absent, dense) and the density
byte of its logical over its aligned width (255 where they are one), from the declaration and never from the data; one that can make zeros always gets its mask. The helpers
`fsla.masks_and_density(routes)` and `fsla.density_of_masks(routes, masks)` build them on the operands' device with no
host read.

## Why

Blake (2026-11-24): "if it's zero you are guaranting to use this value is zero. If it's not zero, you will get a wrong
answer. If it's 1, it can be anything"; (2026-11-28) "one mask per (head, level) including write"; (2026-11-29)
"1. suggestion"; (2026-11-24) "like if it's declared no zeroes, we just don't make the masks".
