---
id: build/one-arm-per-unit
rule: One arm a translation unit, generated from the arm list, and an arm unit includes no torch header.
applies-to:
  - "csrc/fsla/**"
  - "bazel/arms.bzl"
enforced-by: //csrc/fsla:ast_grep (torch_include_in_arm_tu), //:lint_standards (check_no_torch_in_arm_tus)
---
## Good

The build emits one unit an arm from the arm list; the dispatch unit alone includes torch's extension header.

## Bad

Two arms in one unit; `#include <torch/extension.h>` in a kernel header an arm unit includes.
