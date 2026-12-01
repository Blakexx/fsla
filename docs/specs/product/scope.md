---
id: product/scope
spec: The first release publishes the theory and the decode, prefill and backward performance; training results are a later paper's.
applies-to:
  - "README.md"
  - "fsla/routing/decay.py"
---
## What

The first release's claims are the construction's justification and theory and the kernels' performance (decode, the
prefill, the backward) at design scale. It states no training or quality result; the decay is in the interface and refused
at run time ([decay](../interface/decay.md)).

## Why

Blake (2026-08-17): "v1 publishes justification, theory, and decode/prefill/backward PERFORMANCE results only -- no training
results".
