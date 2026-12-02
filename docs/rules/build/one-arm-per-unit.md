---
id: build/one-arm-per-unit
rule: One arm a translation unit, generated from the arm list, and an arm unit includes no torch header.
applies-to:
  - "csrc/fsla/**"
  - "bazel/arms.bzl"
enforced-by: //csrc/fsla:ast_grep (torch_include_in_arm_tu), //:lint_standards (check_no_torch_in_arm_tus, check_arm_units_are_generated)
---
## Good

The build emits one unit an arm from the arm list; the dispatch unit alone includes torch's extension header.

## Bad

A family whose kernel is instantiated or launched by a hand-written unit (the family has no arm list, or its `.cu` defines, launches or explicitly instantiates a kernel); two arms in one unit; `#include <torch/extension.h>` in a kernel header an arm unit includes.

## The stated exception: decode

A family whose arm rows are literal in its `arms.bzl` has one generated unit an arm and architecture. Decode's rows are the contract's contexts evaluated by `arms_gen` when the build runs (`arm_family`'s `arms_file`), so the graph cannot make a unit per arm at load time, and decode's one hand unit (`decode.cu`) instantiates its arms from the generated selection header. `check_arm_units_are_generated` names the family (`_HAND_INSTANTIATED` in `tools/lint/lint_standards.py`) and nothing else is excepted. The exception ends when decode's rows are literal rows a test holds to the contract's contexts; a new family is never excepted.
