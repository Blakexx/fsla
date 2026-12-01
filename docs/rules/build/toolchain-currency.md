---
id: build/toolchain-currency
rule: The CUDA toolkit tracks NVIDIA's latest minor release.
applies-to:
  - "MODULE.bazel"
enforced-by: review: fsla-devtools' toolkit pin warns on a newer release
---
## Good

The pin moves to the new minor release when it ships, with the gate green.

## Bad

A toolkit held back because a kernel relied on an old compiler's schedule.
