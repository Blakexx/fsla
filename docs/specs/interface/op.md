---
id: interface/op
spec: The op is `prefill(routes, values, masks, density, *, state, decay)` and `decode_step(routes, values, state, *, decay)`, each returning `(y, state)`.
applies-to:
  - "fsla/ops/prefill.py"
  - "fsla/ops/decode.py"
  - "fsla/interface.py"
  - "fsla/__init__.py"
---
## What

```python
prefill(routes: RouteFactors, values: Tensor, masks: Masks, density: Tensor, *, state=None, decay=None) -> (y, state)
decode_step(routes: RouteFactors, values: Tensor, state, *, decay=None) -> (y, state)
```

`routes` is the bundle ([bundle](bundle.md)); `values` the `[B, T, H_w, d_v]` bf16 projection as `v_proj` writes it;
`masks` and `density` the prefill's own inputs ([masks](masks.md), [density](density.md)); decode takes neither. `decay`
is the recurrence's dial, in the interface and refused at run time by every call ([decay](decay.md)). <a id="bf16-output"></a>`y` is `[B, T, H,
d_v]` in bf16: `num` and `den` are summed in fp32 and a finish step divides and writes `y` once.

A call carries ALL ITS INPUTS and nothing else -- the rows, the values, the masks, the density, the state and the decay
dial, which is what changes the mathematics. Each call builds its own descriptor and workspace internally
([descriptors](descriptors.md)); <a id="state-argument"></a>the state is its own argument, in and out. There is no plan object, no configuration
argument and no statistics argument.

`decode_step` has no host participation after a sequence's first step and is capturable in a CUDA graph: it reads and
updates the state's plane in place, and its second call builds its descriptor by a memoized lookup, with no device read
and no allocation. A step serves `B H_w` write heads from 1 to 536870911 (`2^29 - 1`, within what its work queue of
`3 B H_w + 2` int32 counters indexes), each read by its `G` query heads, `G` in {1, 2, 4, 8}; the descriptor states it as the
`batch_heads` fact. A step whose addressing passes 32 bits is refused by name at the entry.

The prefill is the single autograd boundary, and a refusal rather than a branch: a call carrying a gradient anywhere in
its operands is refused by name (`BackwardNotImplemented`) before anything else, and the prefill's autograd node raises
it too. A call outside the contract is refused by name when it is made: the device, the widths, `d_v`, a decay. The fp64
oracle is not reachable by dispatch.

## Why

Blake (2026-11-23): "have each internal call handle its descriptor stuff and not be exposed to the user, and have the
public contract carry all inputs, workpsace is something we build inside just to pass around".
