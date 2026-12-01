---
id: interface/segments
spec: Segmentation is the layer's: a segment policy bounds a step's tokens and write heads, the plan takes whole windows, and the op runs one segment unaware of it.
applies-to:
  - "fsla/segmentation.py"
  - "fsla/layer.py"
  - "csrc/fsla/src/common/plan/segments.h"
---
## What

Decode takes no segmentation. The prefill op runs one segment and derives everything for it in its launch function. The
layer is handed a SEGMENT POLICY (`fsla.SegmentPolicy(max_tokens, max_heads)`, `None` on an axis no limit; `fsla.max_tokens(n)`),
a SEGMENT HANDLE (a function of `fsla.segmentation.SegmentContext` returning a policy, `fsla.max_memory(bytes)` one), or
`None`, one op call; the default is `SegmentPolicy(max_tokens=65_536)`. The plan is made once by `segment_plan` over the
call's descriptor, which reads the card's window:

- the plan takes the largest whole number of windows under the token maximum, so a caller never needs the window; a
  boundary on the global window grid moves no pair, so a segmented call is the whole call;
- `max_heads` counts write heads and never splits a query group; a head block is whole sequences or a range of one
  sequence's write heads;
- the layer's loop: for each head block, for each token range, project only that block's heads over that stretch, run
  `prefill`, write the output's block; stateless blocks carry a fresh state, stateful ones run on a view of the caller's
  plane, updated in place;
- a token maximum below one window is refused where the sequence must be split; `max_memory` bounds the workspace at its
  worst case and the step's projected inputs, functions of the call's shape alone, tokens first, then write heads, and
  refuses, naming the bytes, where no segmentation serves it.

## Why

Blake (2026-11-26): "the prefill op is not aware segmentation, it still computes everything for its kernel in its one
launch function from its input. segmnetation is a layer concern"; "i think its reasonable to support a segmentationpolicy
primtive that has like max_tokens, max_heads, null meaning no limit"; "i was thinking we could just call it once and it
yields the whole exceution plan"; "so the user doesnt need to be aware of our window sematncis"; "we are just saying heads
is write heads, and all read heads must live for any write head? we wont split inside a write head"; "why wouldnt it?
thats also part of the memory usage"; "will refuse if there is no form of segmentation that exists that can serve it".
