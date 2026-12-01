---
id: build/stable-abi
spec: The extension targets torch's stable C ABI and Python's limited API: one binary loads under every supported torch and Python.
applies-to:
  - "csrc/fsla/fsla_api.cpp"
  - "csrc/fsla/src/common/torch_seam.cuh"
  - "tools/build_flags.py"
---
## What

The extension is built against torch's stable C shim and header-only types and nothing of torch's C++ ABI: every kernel's
host code goes through `csrc/fsla/src/common/torch_seam.cuh`, and the one registration unit, `csrc/fsla/fsla_api.cpp`,
declares operators (`torch.ops.fsla.*`), registered once, instead of binding a pybind module. `tools/build_flags.py` pins
the targeted minimum (`TORCH_MIN`, passed as `-DTORCH_TARGET_VERSION`, so a stable call newer than it fails to compile), and
every unit compiles against Python's limited API (`-DPy_LIMITED_API`, the `_C.abi3.so` name): one binary loads under every
torch from the minimum (2.13) and every CPython from 3.10. The minimum is the first torch whose stable surface holds every
call the host code makes.

## Why

Approved by Blake (2026-12-01): one binary for every supported torch and Python.
