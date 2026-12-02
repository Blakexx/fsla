---
id: kernels/window
spec: The window W is per-card configuration the prefill launch function derives from the device's facts, global to every kernel of a call; it is not a data size.
applies-to:
  - "csrc/fsla/src/common/plan/prefill_launch.h"
  - "csrc/fsla/src/carry/arms.bzl"
  - "csrc/fsla/src/intra/arms.bzl"
  - "csrc/fsla/src/common/plan/levels.h"
  - "fsla/ops/window.py"
---
## What

A call's token axis is cut into windows of W tokens, global to every box and every kernel: the carry reads each window's
state out to its readers and folds its writes, the intra takes the pairs inside one window. W sets how many tokens share a
window's fixed work (the hand-off of the state into the image, the staging of the next window's inputs, the barriers); a
card with more shared memory amortizes it over more tokens. <a id="w-is-the-matchers"></a>W is the matcher's: a compiled form parameter it selects, never a constant the kernels read from the generated hardware header. `prefill_window` derives it from the
device's facts as it derives the arm; it is no registry fact and no build trait. The card reports it to Python from the
same function (`fsla.ops.window.window_of`), and Python reads no window to shape a call. <a id="hopper-window"></a>On Hopper it is 1,024.
<a id="compiled-form"></a>W is a parameter of the compiled form, so another card may take another W; it moves with the
card's tensor rates, since the window balances the carry against the intra.

## Why

Blake (2026-11-23): "why? shouldnt the matchers be mapping the hardware facts etc to the arm with the correct window. where
else would we derive window".

Blake (2026-11-24): "1,024, provisional"; (2026-12-02) "A compiled form parameter so a future card can use another W ... window
will at least change based on tensor rates because the point of window is balence between carry and intra"; "W is chosen by the matcher" yes.
