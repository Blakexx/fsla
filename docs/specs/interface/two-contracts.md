---
id: interface/two-contracts
spec: The API accepts any shape and pads it once, on the host; a kernel accepts only its descriptor's strict shape and refuses the rest.
applies-to:
  - "fsla/ops/padding.py"
  - "fsla/ops/prefill.py"
  - "fsla/ops/decode.py"
  - "csrc/fsla/fsla_api.cpp"
---
## What

| | accepts | with the rest |
|---|---|---|
| the API (`prefill`, `decode_step`, `FSLA`, `fsla.dense_state`) | any logical level width from 1 to 256, any `d_v`, any length | the producer writes each level in the aligned topology, the next power of two at or above 16 (the `-inf` logit's solve: a zero digit past the logical width), the bundle and the state carrying both ([two topologies](../state/format.md#two-topologies)); `v` with zero columns to the stored width `DV` |
| a kernel | only the descriptor's strict shape: `B_l` a power of two at or above 16, the stored `DV`, `N` a multiple of 16, the internal format's rows and values | refuses by name; never pads its operands in memory, never masks |

The seam is the only translator. A padded digit gets amplitude exactly zero (`-inf` before the solve), so it is never
live, read or written, and no kernel code knows padding happened; `d_v` padding is the same on the value side (the
projection writes the first `d_v` columns of a `DV`-wide buffer and `y` is a view of the first `d_v`). API tests prove a
padded run bit-identical to the same shape declared natively; kernel-boundary tests call the launch surface with unpadded
shapes and assert the refusal (`tests/oracle/test_padding_seam.py`).

## Why

Blake (approved 2026-12-01): "Padding happens once, on the host, so every kernel sees only its exact shape and refuses
anything else."
