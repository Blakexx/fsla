---
id: precision/formats
spec: Every accumulator is fp32 or an exact integer; storage and operands are one family on every card: u8 rows, raw bf16 values, bf16 MMA operands, a bf16 output.
applies-to:
  - "csrc/fsla/src/**"
  - "fsla/ops/**"
  - "fsla/routing/quant.py"
---
## What

| component | storage and operands | accumulation |
|---|---|---|
| the route bundle | every level, either side, dense or sparse: u8 at its row max (255), a zero a zero, an fp32 scale a (token, level) | -- |
| the values | raw bf16, `v_proj`'s output as it is | -- |
| the stored state | s24 a leaf-channel at an s8 exponent a (leaf, 32-channel group); the mass fp32 ([page](../state/page.md)) | -- |
| the fold | a (token, leaf)'s coefficient -- its levels' bytes times the token's row scales and the digits' unit `255^-D` in fp32 where expanded -- rounded to bf16 once; the values bf16 | fp32 |
| the readout | the state as a bf16 operand; the read coefficient bf16 | fp32 |
| the intra | a window's pair products of rows exact (an integer u8 MMA, or a bf16 MMA on digits widened exactly at staging); the pair's weight bf16; the values bf16 | fp32, or the integer MMA's exact sum |
| the output's sum | a token's partial sums from every CTA that reads it | fp32 inside a CTA and across CTAs |
| decode | the bundle's token, the stored state | each written element updated in fp32, rounded to its group's unit |
| the output | `y = num / den`, divided once by the finish step and written in bf16 | -- |

A u8 byte is exact in bf16, so a row costs no rounding as an operand; a scale, coefficient or power of two is multiplied
in fp32 where the byte is expanded. THE OUTPUT LINE IS FP32: a CTA's partials and its adds across CTAs are fp32, with no
per-channel bound, no state-carried maximum and no line choice on the device; an f16 line is taken only if a measurement
shows the output's adds bind. <a id="mma-form"></a>THE COMPUTE IS NOT TIED TO INTEGER MMAS: a kernel's MMA form for the u8 digits -- an integer
MMA, or a bf16 MMA on the digits widened exactly at staging with fp32 accumulation -- is chosen per card from the device's
facts in its descriptor, by measurement, where the primitive is defined; both are exact. <a id="cut-int8"></a>Hopper and B200 build the intra's
u8 Grams at the full INT8 rate; a card whose INT8 rate is cut gets its form when it is a target, widening on chip inside the
intra's Gram step only. Each component has one form across densities and cards unless measurements show none wins
everywhere. The family's error class is the bf16 output store's own, accepted on every card.

## Why

Blake (2026-11-09): operands are the bf16 family; (2026-11-28) "lets just be simple and use raw bf16"; "sure, conversion is
cheap"; "defer o1"; (2026-11-30) "lets start fp32, with the fp16 as a known follow up if needed".
