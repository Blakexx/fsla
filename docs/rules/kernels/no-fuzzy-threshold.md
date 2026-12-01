---
id: kernels/no-fuzzy-threshold
rule: Nothing keys on a measured statistic but the prefill's density, which picks a layout among exact forms.
applies-to:
  - "csrc/**"
  - "fsla/**"
enforced-by: //:ratchet_r9_enforcement, //csrc/fsla:ast_grep; review: a data-dependent path
---
Branch on structure the declaration fixes; a deterministic cost model choosing among exact forms is structure.

## Good

The density chooses a layout through `uniform_switch`; a user-declared precision bound certified per block.

## Bad

`if (live_fraction < 0.1) sparse_path(); else dense_path();`
