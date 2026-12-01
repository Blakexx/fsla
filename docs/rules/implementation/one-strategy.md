---
id: implementation/one-strategy
rule: Nothing branches the algorithm to dodge one configuration's cost; that cost is the configuration's own, reported so the caller can choose another.
applies-to:
  - "csrc/**"
  - "fsla/**"
  - "hardware/**"
  - "measure/**"
  - "tools/**"
  - "bazel/**"
enforced-by: //csrc/fsla:ast_grep (width_test_if_device); review: a branch on a configuration
---
## Good

Flat routing pays its own cost; the tree and square routings exist for the caller who wants less.

## Bad

`if (width == 2) { special_path(); }` to avoid the general path's cost on narrow levels.
