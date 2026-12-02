---
id: kernels/window
spec: The window W is a compiled form parameter the prefill launch function's matcher picks from the device's facts, global to every kernel of a call; it is not a data size.
applies-to:
  - "csrc/fsla/src/common/plan/prefill_launch.h"
  - "fsla/ops/window.py"
---
## What

A call's token axis is cut into windows of W tokens, global to every box and every kernel: the carry reads each window's
state out to its readers and folds its writes, the intra takes the pairs inside one window. W sets how many tokens share
a window's fixed work (the hand-off of the state into the image, the staging of the next window's inputs, the barriers);
a card with more shared memory amortizes it over more tokens, and since the window balances the carry against the intra,
it moves with the card's tensor rates. W IS A COMPILED FORM PARAMETER: a kernel that reads it (the carry, the planning
launch, the intra) is compiled at each W its arms carry, a template parameter of the arm, so a future card can run
another W; the supply's word geometry (a window's mask words a warp's lanes) holds the forms built to W = 1,024, and
another W is another compiled form. W is the matcher's: `prefill_window` derives it from the device's facts as it
derives the arm, and the arm it picks is compiled at that W; it is no registry fact and no build trait. The card reports
it to Python from the same function (`fsla.ops.window.window_of`), and Python reads no window to shape a call. On Hopper
it is 1,024.

## Why

Blake (2026-11-23): "why? shouldnt the matchers be mapping the hardware facts etc to the arm with the correct window.
where else would we derive window"; (2026-12-02) "A compiled form parameter so a future card can use another W ...
window will at least change based on tensor rates because the point of window is balence between carry and intra".
