---
id: precision/lo-plane
spec: With a gradient on, the producer's forward also writes a signed lo plane at scale 254 beside the u8 rows, saved privately for the backward.
applies-to:
  - "csrc/fsla/src/produce/**"
  - "fsla/ops/produce.py"
---
## What

Beside each digit `hi = round(255 p / max)`, the u8 every reader takes, the producer writes its signed residual
`lo = rint(254 r)` with `r = 255 p / max - hi`, an int8 in -127..127 (`r` in [-0.5, 0.5]). The producer's autograd node saves it
privately, and the backward rebuilds `p = (hi + lo / 254) max / 255` with no offset: an exact zero (hi 0, lo 0) rebuilds to
exactly 0, and the backward reads the support (`p != 0`) from the bytes alone. Writing it is a compile-time variant of the
producer, on exactly when a gradient is needed; the op's operands are unchanged and nothing but the producer's backward
reads it. <a id="backward-launches"></a>One forward serves inference and training; the backward is several launches, each with its own partition.

## Why

Blake (2026-11-27): "it can save its lo for the backward when gradient is on right?"; (2026-11-28) "ok"; the signed form at
254 (2026-11-30): "ok".
