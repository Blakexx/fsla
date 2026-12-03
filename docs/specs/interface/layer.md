---
id: interface/layer
spec: The layer `FSLA(routing, *, hidden_size, num_heads, d_v, decay, layer_idx, segments)` owns the projections, refuses training mode, and always returns its continuation.
applies-to:
  - "fsla/layer.py"
---
## What

`forward(x, attention_mask=None, continuation=None) -> (y, LayerContinuation)`. `num_heads` are the WRITE heads `H_w` (the
state's, the values', the decay's, `route_W`'s and `v_proj`'s); `G = len(routing.read)`, so `num_heads * G` query heads,
and `o_proj` takes their `num_heads * G * d_v` outputs. `d_v` defaults to 64 and is any width from 1: the op takes whole
8-channel pieces, so the producer writes the values at `d_v` rounded up to 8 and `o_proj`'s weight is read padded per head with zero columns to match, so `y` feeds it uncopied
([two contracts](two-contracts.md#unaligned-edge)).

`v_proj` and `o_proj` are bf16 GEMMs with cuBLAS's fp32 compute type; `v_proj`'s bf16 output is the value operand as it is,
narrowed once at the projection. The op returns `y` in bf16 and `o_proj` reads it with no cast pass. `FSLA._step(x, state)`
is one token of a carried sequence with no host read inside -- the producer's launch, the decode step, the output
projection -- capturable in a CUDA graph. `self.training` refuses, independently of gradient reachability.
`layer.last_execution_backend` names the arm the last forward took (`'prefill'` or `'decode'`).

## Why

Blake (2026-11-28): "everyone uses bf16 right. lets just be simple and use raw bf16"; the op returns bf16 "it needs to
compute that anyway, and hand back bf16 i guess".
