---
id: interface/continuation
spec: Each level of the stack carries exactly the recurrences it introduced: the op the state, the layer a LayerContinuation.
applies-to:
  - "fsla/layer.py"
  - "fsla/interface.py"
---
## What

`FSLA.forward` returns `(y, LayerContinuation)` -- always the container -- and takes one back. `LayerContinuation.state`
is the op's state; any layer-level recurrence (a convolution's ring, if one is added) is a field on it, never on the op's
state. A bare `FSLAState` or a tuple handed to the layer is refused by name.

## Why

Blake (2026-08-28): the layer returns `(y, LayerContinuation)`, a named, extensible container holding the op's state.
