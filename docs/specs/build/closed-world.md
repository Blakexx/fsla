---
id: build/closed-world
spec: Only binaries we built and measured run: every kernel is compiled ahead of time from pinned inputs, and an unknown GPU is refused.
applies-to:
  - "bazel/**"
  - "hardware/**"
  - "csrc/fsla/src/common/arch_runtime.cu"
  - "csrc/fsla/src/common/build_stamp.cu"
---
## What

The library ships a fixed, enumerated set of kernel instantiations -- the arms each family declares, the architectures the
registry builds -- compiled ahead of time by a pinned assembler. Compilation is deterministic per (source, toolchain, flags,
architecture), so a deterministic binary comes from closing the input space, never from reading numbers back. No PTX is
shipped and nothing compiles at run time.

| rule | refused | enforced by |
|---|---|---|
| R1 | building under an assembler, disassembler or torch fsla-devtools' toolkit pin does not name | `tools/toolchains.py` (the graph's record action) |
| R2 | emitting `code=compute_XX`, any PTX a driver could JIT | the library's architecture spec (`compute_XX:sm_XX`), asserted on the linked library by the SASS gate: `cuobjdump --list-ptx` lists no PTX image |
| R3 | an architecture in the fatbin that is not built | `tools/build_record.py` (the record action, whose refusal hands over no library): a device part of `hardware/parts/` states the architecture |
| R4 | launching on a device the kernel's architecture table does not describe | `common/arch_runtime.cu`'s `check_arch_table()`, the first statement of every family's launching entry; a `static_assert` at compile time |
| R5 | building from a vendored codegen input (`csrc/third_party/`) that does not match its recorded pin | `tools/build_record.py` (the record action) |

No environment variable turns any of these off. A new architecture or toolkit runs only after its bring-up. Every stamp,
key or fingerprint enumerates everything its key and value depend on: every kernel lives in a named namespace, so a symbol
depends on content and toolchain alone (`tools/lint/rules/global_fn_in_anon_namespace.yml`), and the codegen flag list is
one value the graph writes into its compile.

## Why

Blake (2026-08-01): "read them back is not structurally good enough when we are only testing in a limited architectural
regime ... the only way to be sure is deterministic code and rules"; (approved 2026-12-01) "Only binaries we built and
measured run, compiled ahead of time from pinned inputs; an unknown GPU is refused."
