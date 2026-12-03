---
id: platform/support
spec: The contract, kernel by kernel -- every run-time context each kernel accepts, a fact a column -- generated from hardware/ and held by the gate.
applies-to:
  - "hardware/kernels/**"
  - "tools/supported.py"
---
## What

Every run-time context each kernel accepts, a fact a column, as the contract (`hardware/kernels/<kernel>/descriptors`)
states it and the build guarantees an arm for (`arms_gen`): a fact's values are points or a `lo..hi` range, a level's
width a `width_bits_<l>` log2 (0 where the call has no such level), a code its schema's unit
(`hardware/kernels/<kernel>/schema.json`). The README's table is the summary of these in a reader's terms. Both are
**generated** by `tools/supported.py` (`bazel run //:support_update` writes this page's block; the gate's `//:support`
fails if it drifts): change the contract, not the table.

<!-- BEGIN GENERATED: tools/supported.py --contract -->
**`decode`**

| Compute capability | GPUs | d_v | levels | batch_heads | group | l2_fetch_grain | width_bits_1 | width_bits_2 | width_bits_3 | width_bits_4 | stored_level_1 | stored_level_2 | stored_level_3 | stored_level_4 | Toolchain | Assembler | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `sm_90a` | H100 | 2..64 | 1, 2, 3, 4 | 1..536870911 | 1, 2, 4, 8 | 32..128 | 4..8 | 0, 4..8 | 0, 4..8 | 0, 4..8 | 1, 1..2, 1..3, 1..4 | 0, 1..2, 1..3, 1..4 | 0, 1..3, 1..4 | 0, 1..4 | `cu13` | ptxas 13.5.37 | built |

**`prefill`**

| Compute capability | GPUs | d_v | levels | decay | tokens | batch_heads | stateful | width_bits_1 | width_bits_2 | width_bits_3 | width_bits_4 | stored_level_1 | stored_level_2 | stored_level_3 | stored_level_4 | Toolchain | Assembler | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `sm_90a` | H100 | 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128 | 1, 2, 3, 4 | 0 | 1..2147483647 | 1..536870911 | 0..1 | 4..8 | 0, 4..8 | 0, 4..8 | 0, 4..8 | 1, 1..2, 1..3, 1..4 | 0, 1..2, 1..3, 1..4 | 0, 1..3, 1..4 | 0, 1..4 | `cu13` | ptxas 13.5.37 | built |

**`produce`**

| Compute capability | GPUs | levels | width_1 | width_2 | width_3 | width_4 | group | write_heads | hidden | d_v | tokens | batch_heads | solve_softmax | solve_entmax_15 | solve_entmax_2 | copy_tied | Toolchain | Assembler | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `sm_90a` | H100 | 1, 2, 3, 4 | 1..256 | 0, 1..256 | 0, 1..256 | 0, 1..256 | 1..16 | 1..2147483647 | 8..2147483647 | 2..256 | 1..2147483647 | 1..536870911 | 0..1 | 0..1 | 0..1 | 0..1 | `cu13` | ptxas 13.5.37 | built |

**`produce_backward`**

| Compute capability | GPUs | levels | width_1 | width_2 | width_3 | width_4 | group | write_heads | hidden | d_v | tokens | batch_heads | solve_softmax | solve_entmax_15 | solve_entmax_2 | copy_tied | Toolchain | Assembler | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `sm_90a` | H100 | 1, 2, 3, 4 | 1..256 | 0, 1..256 | 0, 1..256 | 0, 1..256 | 1..16 | 1..2147483647 | 8..2147483647 | 2..256 | 1..2147483647 | 1..536870911 | 0..1 | 0..1 | 0..1 | 0..1 | `cu13` | ptxas 13.5.37 | built |
<!-- END GENERATED: tools/supported.py --contract -->

## Why

The contract is what is supported; this table is generated from it, never written ([contract](contract.md)).
