---
id: kernels/carry-readout
spec: The fold steps the coefficients as register A on the values as B; the readout steps the readers' coefficients as register A on the published image as B and adds its sums from registers on the fp32 output line.
applies-to:
  - "csrc/fsla/src/carry/carry_fold.cuh"
  - "csrc/fsla/src/carry/carry_read.cuh"
  - "csrc/fsla/src/carry/carry_form.cuh"
---
## What

<a id="fold-operands"></a>THE FOLD'S OPERANDS: the coefficients are register A, the tile's leaves on M, expanded in the issuing warpgroup's own
registers and double-buffered; the values are B, read from shared memory through the step's descriptor, the channels on N;
the window's tokens are the K of both. A short step is padded on the coefficient side, a zero byte, never by zero value
lines. A coefficient is a token's bytes on the tile's digits multiplied out by its rows' scales and the digits' unit
([expansion](carry.md#expansion-form)) and rounded to bf16.

<a id="readout-operands"></a>THE READOUT'S OPERANDS: the image is B, the state the folds publish, in shared memory by descriptor; the readers'
coefficients are register A, the readers on M, expanded in the readout warpgroup's registers, every reader byte multiplied
into its coefficients. <a id="image-either-carve"></a>The state reaches the readout through the image, stored once a window, whether the two sides'
carves differ or are equal; the image is never ringed (a snapshot at the window's top).

<a id="scales"></a>THE SCALES: a write row's bytes are multiplied by the row's fp32 scale where its coefficient is formed. A read row's are
not: the readout's sums leave the reader factor out ([operands](../interface/operands.md#reader-factor)), a read
coefficient being its bytes times the digits' unit alone, and a reader at or past the slot's count (a pad the supply
lists) zero; the supply copies no read scale. The per-token scale is never moved onto the values: the supply lays them tensor-ready and the step reads them as they
land, where a scale on them would cost a shared-memory round trip. <a id="den"></a>THE DEN:
each fold thread sums its A fragment's bf16-rounded coefficients (the values the step uses), reduced across the threads
sharing a row: one form at every depth, no accumulator register. A head in slices computes and adds it in slice 0 alone
([channel share](carry-carve.md#channel-share)).

<a id="output-adds"></a>THE OUTPUT'S ADDS are issued by the readout: its warps add their sums straight from registers at the readers' output lines,
each warp owning whole channel spans so an add is a full 32-byte sector, by the widest vector reduction the span allows
(`red.global.add.v2.f32` for a lane's two contiguous channels); no panel and no drain ring. The lines are at the
caller's stride `d_v` and an 8-channel group past it is not added (a CTA-uniform bound a group,
[true d_v](../interface/two-contracts.md#true-d-v)). The output's line across CTAs
is fp32, and the intra adds into the same plane. THE FINISH sums `num` and `den` in fp32 and divides and writes `y` once,
in bf16.

## Why

Blake (2026-11-29), asked "is it coefficients as register A, leaves on M, with values on B?": "yes"; "thats why i am
saying we change readout to have image on B."; on the adds, "probably the first thing to try"; on the den, "\"The
fragment sum everywhere\" is ok to start with"; the intra's plane, "ok"; (2026-11-23) "the reason that coefficnets can
afford to scatter is because we already need to load them into registers to expand them anyway"; (2026-11-11, 2026-11-13)
the image whether the carves differ or are equal.

Blake (2026-12-02), on the reader factor: "leave it out of the math for now i guess, in the future if we add non normalized we might need to change, but for now
finre".

Blake (2026-12-01): "we are not doing that, stop saying that, it requires smem round trip when the values are supposed to be
laid out by supply tensor ready".
