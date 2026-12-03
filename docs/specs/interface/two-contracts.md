---
id: interface/two-contracts
spec: The API accepts any shape; the level widths are padded once, by the producer, and the value width never is -- every interface carries the caller's d_v, and a kernel pads only inside its CTA.
applies-to:
  - "fsla/ops/padding.py"
  - "fsla/ops/prefill.py"
  - "fsla/ops/decode.py"
  - "csrc/fsla/fsla_api.cpp"
---
## What

| | accepts | with the rest |
|---|---|---|
| the API (`prefill`, `decode_step`, `FSLA`, `fsla.dense_state`) | any logical level width from 1 to 256, any length; `FSLA` any `d_v`, `prefill` a `d_v` of whole 8-channel pieces up to 128 | the producer writes each level in the aligned topology, the next power of two at or above 16 (the `-inf` logit's solve: a zero digit past the logical width), the bundle and the state carrying both ([two topologies](../state/format.md#two-topologies)); `prefill`'s `v` and `y` stay `d_v` wide, `FSLA`'s producer writes `v` at `d_v` rounded up to 8 |
| a kernel | the descriptor's shape: `B_l` a power of two at or above 16, the caller's `d_v`, `N` a multiple of 16, the internal format's rows and values | refuses by name; never pads an operand in memory |

The seam is the only translator of level widths. A padded digit gets amplitude exactly zero (`-inf` before the solve), so it
is never live, read or written, and no kernel code knows padding happened.

<a id="true-d-v"></a>THE VALUE WIDTH IS NEVER PADDED FROM ANY INTERFACE'S POINT OF VIEW: the bundle, the descriptor, the launch
object and every tensor between ops (`v`, the fp32 planes `num` and `den`, `y`) carry the caller's `d_v`. A kernel's tile
-- the carry's channel share and slices ([carve](../kernels/carry-carve.md#channel-share)), the intra's and the readout's
steps -- is its own choice, padded inside the CTA: its HBM edges read the values and write their outputs at stride `d_v`,
only the channels `d_v` covers, a CTA-uniform bound a channel group, and the tile's pad is computed whole on chip from
zeros and never stored. The state's 32-channel group is its storage format ([stored width](../state/format.md#stored-width)),
no width of the call.

<a id="unaligned-edge"></a>THE PREFILL OP TAKES A `d_v` OF WHOLE 8-CHANNEL PIECES, UP TO 128, and refuses any other by name
(`fsla.ops.prefill.VALUE_PIECE`): at stride `d_v` every edge's access -- the carry's 16-byte value pieces, the intra's
tensor map (16-byte strides), the fp32 pair adds, the readout's 16-byte lines -- needs it. The op knows nothing of
padding; its descriptors' value-width ranges end on 8-channel steps. A direct caller of another width pads its own values.
THE LAYER (`fsla.FSLA`) takes any `d_v`: its producer writes the values at `d_v` rounded up to 8 (`op_d_v`), the zero
channels made by zero rows of the value projection in the same GEMM, no copy of the values; its state is the op's, at
`op_d_v`; the output projection's weight is read padded per head with zero columns to `op_d_v` (a cached no-grad copy at inference,
built in the graph in training: gradients reach only the real columns), so the op's `y` feeds it as it stands, no copy.

API tests prove a padded level width bit-identical to the same shape declared natively; kernel-boundary tests call the
launch surface with unpadded level widths and assert the refusal (`tests/oracle/test_padding_seam.py`).

## Why

Blake (approved 2026-12-01): "Padding happens once, on the host, so every kernel sees only its exact shape and refuses
anything else."

Blake (2026-12-03): "the padded d_v is the arm's tile width, not a layout"; "the producer pads the topology only; d_v stays
true in HBM with the kernels' edge checks"; d_v is never padded from any interface's point of view -- the padding happens
only inside the CTA during execution, a translation no user ever sees; the arm's tile width is the kernel's internal choice
and the state's 32-channel group its own storage layout. Blake (2026-12-03), on a `d_v` off the piece: the op accepts
only a multiple of 8 up to 128 and refuses others by name, a direct caller padding itself; the descriptors state `d_v` in
multiples of 8; the layer's producer writes the values at `d_v` rounded up to 8 (zero columns, no extra copy) and hands
`y` back unpadded.
