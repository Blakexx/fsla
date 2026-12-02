---
id: interface/engine
spec: A call is one function: it refuses everything up front, then runs its steps in order, storing nothing it can derive.
applies-to:
  - "fsla/engine/**"
---
## What

The host side of a call, from its raw inputs to its launch arguments: validate, then the steps in order, then the launch.
Each call is ONE PLAIN FUNCTION (`run_prefill` in `fsla/engine/prefill_call.py`, `decode_step` in
`fsla/engine/decode_step.py`), its body its steps as explicit calls in their order, passing values as arguments; no graph
library, no fact dictionary, no sort. A step may launch and allocate; a RULE (`fsla/engine/rules/`) is a pure host fold from
values to a decision, launching and allocating nothing. The launch step reads its descriptor and operands and decides
nothing. What crosses the extension boundary lives in `fsla/ops/`; what a call's host steps produce or decide lives in
`fsla/engine/` (the core: the refusal `BackwardNotImplemented` in `fsla/engine/types.py`, the launch bundles in
`fsla/engine/plan.py`, the profiler range in `fsla/engine/trace.py`;
`facts/` the bodies of the facts; `rules/` one fold a decision). A domain reaches the core through its own module, never a
sibling. Each kernel family has ONE `validate_context`, run first in its call, so no refusal can come after operands are
consumed; every refusal names the clause with no arm. Stateless and stateful prefill are one function, the state a null
operand. The decode step is capturable in a CUDA graph; <a id="scratch"></a>the one cache a call keeps is its per-sequence scratch, a
`WeakKeyDictionary` keyed on the state, rebuildable transients only, built from the descriptor and the call's extents and
never from the sequence.

## Why

Blake (approved 2026-12-01): "A call is one function: it refuses everything up front, then runs its steps in order, storing
nothing it can derive."
