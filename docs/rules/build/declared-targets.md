---
id: build/declared-targets
rule: Only the declared targets are built and run: each kernel's arms from its arms.bzl, the built architectures, the pinned toolchain, every closed-world gate in every build.
applies-to:
  - "csrc/fsla/**"
  - "bazel/**"
  - "hardware/**"
enforced-by: the library's closed-world gates (`bazel/gates.py`, `bazel/record.py`)
---
## Good

An arm reaches the binary by its descriptor in the kernel's declaration.

## Bad

A kernel compiled at run time for an unlisted shape.
