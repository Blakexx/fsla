---
id: interface/operands
spec: q and k are scaled blocks -- unit-max u8 rows and the row's fp32 scale -- and the values are raw bf16; FSLA is normalized attention only.
applies-to:
  - "fsla/routing/quant.py"
  - "fsla/routing/types.py"
  - "fsla/routing/activations.py"
---
## What

1. Each level-side is ONE SCALED BLOCK (`fsla.ScaledBlock(data, scale, form, width, source=None)`): its rows unit-max u8 --
   the row's largest digit 255, every level dense or sparse, a zero an exact zero with no floor -- and the row's maximum its
   fp32 scale. A side's shared scale is the product of its levels' scales, stored factored: each written by the job that
   quantizes its level and multiplied by the reader as it loads them. The factory refuses an entry its form does not hold
   (negative or non-finite) with one host read a call.
2. <a id="values"></a>THE VALUES ARE RAW BF16, `v_proj`'s output as it is: no scale a token and no normalization. The values are no block.
3. The op is defined on the blocks' products alone, the same for every consumer and the oracle. <a id="simplex"></a>FSLA IS NORMALIZED
   ATTENTION ONLY: every activation declares, beside whether it makes exact zeros, whether it is a SIMPLEX, and the read
   side refuses one that is not, so a read row's true values sum to one and a readout is a weighted average of state
   entries. No write level need sum to 1, and the format says nothing about it.
4. A producer's own quantities -- a learned gain, an activation landing on the simplex -- are folded into the blocks by
   the producer, each scale formed inside the job that holds its row, invisible to every kernel and the oracle; the write
   gain rides write level 0's scale. A caller's own levels reach the format through the factory, quantized against their
   max and nothing else.
5. A consumer that needs a scale-free quantity (the decay's shares) computes it from the rows itself. <a id="reader-factor"></a>THE
   READER FACTOR `r`, a reading token's read scales' product, is left out of every kernel's `num` and `den` (a read row
   is expanded in its digits' unit alone) and applied once, by the readout: `y = num / (den + eps / r)`
   (`fsla.ops.readout.readout`, the prefill's last launch), the reference's readout exactly. A token that reads nothing (`r = 0`) reads zero.

## Why

Blake (2026-12-02), on the reader factor: "leave it out of the math for now i guess, in the future if we add non normalized we might need to change, but for now
finre".

Blake (2026-11-07): "why cant it just take in keys with their shared scale and per-slot coefficients, queries with
per-slot coefficients and a shared scale too ... and just use them? ... our producers just natively do that form"; (2026-
11-28) "lets just be simple and use raw bf16"; "read side can reject non simplex, and we are locked into only normalized
form".
