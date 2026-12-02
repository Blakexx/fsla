---
id: interface/routing
spec: A layer's routing is declared once -- one topology, a flat activation a level, G read tuples -- and the layer owns every weight it implies.
applies-to:
  - "fsla/routing/**"
  - "fsla/layer.py"
---
## What

```python
Routing(topology=(w0, w1, ...), write=(a0, a1, ...), read=((r0, r1, ...), ...), *, gain=True, gain_bias_init=None,
        gain_config=None, bias=False)
```

`topology` is the level widths, outermost first. `write` is one flat activation a level (`softmax()`, `entmax(alpha)`, a
registry row). <a id="read-tuples"></a>`read` is one tuple a READ HEAD, `G = len(read)`, each entry an activation or `tied()` -- a positional marker:
the read head's level is the write side's routing there, one solve. <a id="tied-copies"></a>In the format a tied level is a MATERIALIZED COPY:
each read head has its own rows and scale on every level. Every read head has the write side's topology.

Every activation is nonnegative; the read side refuses a non-simplex activation. Construction refuses, naming the reason:
an activation with no registry row or not nonnegative, a non-simplex read entry, one the producer does not solve, a read
tuple of the wrong depth, a width below 2. <a id="untied-zeros"></a>An untied read entry that makes exact zeros over a level whose write side makes them too is
allowed. Activation properties come from the closed registry
(`fsla/routing/activations.py`) keyed on the tag, never from a caller; activations are width-free.

Depth, `N`, the packed router width and the per-level logit offsets are derived from the declaration
(`fsla.routing.projection.RouterLayout`). <a id="route-w"></a>The layer owns `route_W` (`[H_w, columns, hidden]`: a write head's write levels'
columns, then each read head's untied columns, then the gain's span -- one GEMM over the whole parameter), <a id="one-bias"></a>`route_bias` (the
routing columns'), `gain_bias` (the gain's only bias), `v_proj` and `o_proj`. The side gain is columns of the router GEMM;
`gain=False` removes the column. The projection reads a cast copy of `route_W` when no gradient flows, remade when the
parameter's version, storage, device or dtype moves (`fsla/_inference_copy.py`).

PRODUCTION LIVES IN THE FRAMEWORK: a new kind of production is added as its activation's registry row, its solve in the
producer, its reference and its oracle; there is no duck-typed producer and the layer takes no callable feature map. A level
from a production naming none of our activations is opaque (`Topology.opaque(widths, read_heads)`).

## Why

Blake (2026-11-27): "its not worth it. just have a flat activation for each pattern"; the producer is a declared
configuration (2026-09-29).

Blake (2026-11-27), on refusing an untied zero-making read over a zero-making write level: "should we just drop that allow
people to be unwise? there is no techical constraint right".
