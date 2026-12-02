---
id: structure/layout
rule: Every file has a home -- kernels in csrc/fsla/src/<kernel>/, the package in fsla/, devices in hardware/, measurements in measure/, tests in their tiers, tools in tools/, Bazel machinery in bazel/, docs in docs/ -- and no stray file or placeholder directory exists.
applies-to:
  - "**"
enforced-by: //:stray_files (a tracked file no target names and no exemption lists, and a placeholder file, a `.gitkeep`, however a glob names it); review: a file's home
---
Every tracked file belongs to a Bazel target or to this rule's exemptions: the root's configuration files (.bazelrc, .bazelversion, .clang-format, .gitignore, pyproject.toml, requirements.*, sgconfig.yml), the licenses, the READMEs and docs/. A tier's non-`test_` modules are its support code.

## Shared headers

A header that non-CUDA compilation also includes (the planner's `common/plan/carry_work.h`, which the host and the device both compile) stays a `.h` and marks each function both sides compile with the host/device macro (`FSLA_CARRY_FN`, `__host__ __device__` under `__CUDACC__`, empty otherwise); it is not renamed `.cuh`. The device lints scan every file that uses the macro (or a host/device qualifier directly), not only `.cu` and `.cuh`: one file-set helper, `device_discipline.device_files`, serves `device_discipline.py` and `gate_gaps.py`, and a `.h` with no such mark is host text no device lint reads (Blake, 2026-12-02: "keep .h, but close the lint gap").

## Good

A kernel's source, BUILD, tests and spec in their declared places; a header the host also compiles kept `.h` with its functions marked `FSLA_CARRY_FN`.

## Bad

A one-off script at the root; an empty directory kept by a .gitkeep.
