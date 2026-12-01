---
id: interface/strict-kernel-boundary
rule: The API pads; a kernel accepts only its descriptor's strict shape and refuses the rest, and tests prove both boundaries.
applies-to:
  - "fsla/ops/padding.py"
  - "csrc/fsla/fsla_api.cpp"
  - "tests/**"
enforced-by: review: whether a kernel entry takes a logical width is read at the change
---
## Good

API tests prove a padded run bit-identical; a kernel-boundary test calls the launch surface with an unpadded shape and asserts the refusal.

## Bad

A kernel entry takes the logical `d_v` and masks the tail channels itself.
