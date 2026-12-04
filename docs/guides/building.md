# Build — ahead of time, closed world

What the build is and what it guarantees: the closed-world rules it enforces, the iteration builds it allows, the arm
lists, the flags' measured decisions, the stable ABI and the two wheels. The build is the graph's; its targets,
parameters, rules and gates are [`build-graph.md`](build-graph.md). fsla does not build from source: `pip install .`
refuses, naming the targets below (`pyproject.toml`'s backend, `tools/no_source_build.py`).

## The governing constraint

The kernels are compiled **ahead of time** into a fatbin containing
`code=sm_XX` images only. There is no JIT, no PTX for the driver to compile, and no
runtime autotuning. Everything the binary can execute has been assembled by a
`ptxas` the pinned toolchain names, for an architecture the registry builds
([`ratification.md`](census.md)).

That is a deliberate trade. A JIT-and-autotune build (Triton's model) adapts to
hardware nobody tested, at the cost of shipping codegen nobody looked at; the
supported matrix then means "we expect it to work". Here the supported matrix
**is** the built set, by construction, and the build refuses to widen it
silently.

## <a id="building"></a>Building

```bash
bazel run //:library                                   # every built architecture and arm, left in .bazel/bin/fsla_cu13/
bazel run //:library --//:archs=90a --//:contract=decode_d32_l2  # an iteration build (below)
bazel run //:wheels                                    # the two wheels of a clean commit (below)
```

A build's PARAMETERS are the graph's settings -- `--//:archs` and `--//:contract`
([`build-graph.md`](build-graph.md#compile)), and the measurement-only switches `--//:stamped`
([`stamps.md`](../specs/measurement/stamps.md)) and `--//:decode_eight_warps`
([`decode.md`](../specs/kernels/decode.md#the-launch)), which the gate and the wheels refuse -- and everything about the MACHINE is the dev config.
`nvcc --threads` is each unit's number of `-gencode` targets, set by the compile rule (`bazel/cuda.bzl`), never by the
machine: beyond the target count it buys nothing and multiplies the resident set, since the two parallelism axes multiply. Every compile
declares its size, a cicc at the [ledger](#compile-ledger)'s peak and a CPU an architecture (`bazel/cuda.bzl`'s `compile_size`,
`resource_set`), and every build runs within the build's limit, which the front door holds ([`build-graph.md`](build-graph.md#front-door),
[`setup.md`](setup.md#the-build-limit)); any other CPU-heavy command runs as a build does with `python -m fsla_devtools.locks.host
[--exclusive] -- <cmd>`.

## What the build checks

The library's record action and gates ([`build-graph.md`](build-graph.md#gates)) refuse a build that breaks a
closed-world rule ([`ratification.md`](census.md#the-closed-world-rules)):

1. **R2 — cubins only.** Each architecture is compiled `code=sm_XX` alone (the library's transition writes the compile's
   spec `compute_XX:sm_XX`, `//bazel:cuda_archs`), and the SASS gate refuses a library carrying a PTX image. A `code=compute_XX` entry would
   embed PTX and let the driver just-in-time compile for an architecture whose register and spill behaviour was never
   measured.
2. **R3 — built archs.** Every arch being built must be a built one: a device part of `hardware/parts/device` states it
   (`tools/build_record.py`'s `rule3`). A lookup in the registry the kernel's header is generated from, the cheapest check, which must never be
   tempting to skip.
3. **R1 — toolchain.** The graph's `ptxas --version` must be fsla-devtools' toolkit pin's `version_texts.ptxas`,
   whitespace-normalized ([`internals/tools/toolchains.md`](tools/toolchains.md)); another refuses; the
   disassemblers the gates read with (`cuobjdump`, `nvdisasm`) must report the pin's texts byte for byte; torch must be built for the toolchain's
   CUDA major (`tools/toolchains.py`'s `rule1`). The whole output, not a parsed release number: the build string
   distinguishes two shipments of one nominal release, and it is exactly those that can move an allocation while the
   version says nothing changed. In the same pass, R5: the vendored subtree under `csrc/third_party/` must hash to its
   `PIN.json` digest.
4. **The arm table.** The selection header names exactly the arms this build selected, of the table the graph generated
   from the declaration, and the built `_C` carries exactly those
   ([`ratification.md#arm-switch`](census.md#arm-switch)).
5. **The SASS gate.** warpline's check on the linked library (`docs/guides/ptxas-signatures.md`, `bazel/private/extension.bzl`'s `_sass_gate`): local memory, convergence
   subroutines, predicated HMMA, the step lints, a PTX image (R2 on the binary itself), and a kernel the source
   defines that no function carries. It runs on every build, iteration builds included, and its manifest is a build output
   (`//:static_manifest`, [`internals/tools/sass_gate.md`](ptxas-signatures.md)).
6. **`fsla_cu13/_build_config.py`**, the record: the archs, the assembler, the torch version and ABI flag, the
   vendored pin, whether it is an iteration build, and
   `ptx_jit_fallback: False`.

The census (every instantiation's registers and spills) is not among them: it is a report on demand,
`bazel run //:ratify -- --census` ([`build-graph.md`](build-graph.md#census)).

<a id="generated-headers"></a>The build's GENERATED HEADERS (the arm selections and tables, the builds, the
csrc stamp) are actions over their generators, and `bazel run //:library` copies them into `build/generated/`, where
a compile outside the graph reads them,. Only `common/build_stamp.cu` reads the csrc stamp, whose text
changes with every `csrc/` edit.

## <a id="iteration"></a><a id="narrowed"></a><a id="arm-subset"></a>An iteration build compiles against a narrowed contract

Instantiation is the dominant build resource, so a developer testing a few arms compiles the arms of a DECLARED NARROWED CONTRACT on one
architecture:

```bash
bazel run //:library --//:archs=90a --//:contract=decode_d32_l2
```

A narrowed contract is a descriptor of its own in one kernel's registry (`hardware/kernels/<kernel>/descriptors/dev/<name>.json`, marked narrowed, composing a subset of that kernel's call parts; it narrows that kernel alone;
[`internals/hardware/registry.md#narrowed`](../specs/platform/contract.md)); `--//:contract` names it, and `arms_gen` compiles exactly the arms it
reaches (`decode_d32_l2`: 2 of the full contract's 16). There is no index into an arm list. Any parameter but a default makes an ITERATION build
(`bazel/arms.py`'s `is_iteration`, which the record states), and three properties make it safe to have:

* **The default is the full contract and every built architecture.** `--//:contract` defaults to `full`, so a plain build and every wheel are the
  closed-world one, and the gate refuses any other value (its `full_contract` test fails, naming it). There is no configuration in which a narrowed
  contract is the default.
* **A narrowed binary is SELF-IDENTIFYING and refuses what it lacks.** `fsla.ops.<family>.arms()` (`fsla.ops.decode.arms()`)
  returns the rows the fatbin actually carries, read off the same list the build compiled from (none for a family whose kernel
  is not built); the run time holds the narrowed contract, so a call outside it
  is refused naming `NARROWED contract '<name>'`, never mis-launched.
* **It is NOT SHIPPABLE, and its record says so.** A narrowed contract carries fewer instantiations than the full one by construction, so its record says
  `iteration: True` and `bazel run //:wheels` refuses it.

**AND NOTHING THAT CERTIFIES NUMBERS MAY READ A SCOPE THE BUILD DID NOT HAVE.** The incident: a decode subset that was a
`-D` on a compile's command line reached a record that was not the build's, so the record held 393 entries carrying ONE
decode arm while the library carried all sixteen, and nothing asked the library which arms it carried. A record of
numbers no shipped binary has is worse than none. The census (`bazel run //:ratify -- --census`) reads the units the
graph compiled for the build's own parameters (its record names them), so an iteration build's census is the measurement of its
subset; the arm gate asks the BUILT binary which arms it carries and compares the answer with the declaration
([`build-graph.md#gates`](build-graph.md#gates)); and no arm subset is a compile flag: each family's selection is a
generated header (`<family>_selection.inc`; [`build-graph.md#arms`](build-graph.md#arms)) written for
the build's own scope, so a flag naming WHAT WAS COMPILED, rather than HOW, never reaches a unit's command line. The one
such flag is `-gencode`, the architectures, which the graph takes from the build.

The same rule governs `--//:archs`: iterate on one architecture, gate and measure on the build of every built one, and on the full contract.

## <a id="compile-ledger"></a>Why the arm units are torch-free

Instantiation is the dominant build resource, and with per-arm units it is not the kernels that dominate but the
tensor library's headers: a translation unit that includes them parses longer, and holds a larger resident set, than an
arm's own codegen. So a family's per-arm ABI speaks POINTERS and not
tensors, and only the dispatch unit includes the torch seam: a tensor-typed seam would re-pay the headers once per arm
and pin every arm unit's resident set at theirs. The ast-grep rule `tools/lint/rules/torch_include_in_arm_tu.yml`
refuses a torch header in a per-arm unit. MEASURED per `cicc` (`--threads=1`, on the ampere branch's build: unreproducible here, no record cited):

| translation unit | wall | peak a `cicc` |
|---|---|---|
| a bare CUDA unit (one trivial kernel) | 0.9 s | 0.19 GB |
| the same, plus `torch/extension.h` | 33.7 s | 2.86 GB |

Over a full both-arch build every unit that parses the extension header lands in one narrow band (2.81 GB, measured on a dispatch unit), and no generated arm unit is in the top twelve. A build's peak is the header's footprint times the
`cicc` the server runs at once, and it stops being a function of the arm count. The compile rule declares these peaks
(`bazel/cuda.bzl`'s `CICC_PEAK_MB`: 3000 MB a cicc of a unit whose deps' include roots hold torch's headers, 400 MB of
one whose do not), so the server admits no more compiles than its memory holds.

Per-arm units are what let the arms compile in parallel across what the server admits, each a Bazel action keyed
on the argv and the content of every input the compiler reported reading.

## <a id="arm-lists"></a>The arm lists

`csrc/fsla/src/<family>/arms.bzl` declares a family's arms and `bazel/arms.bzl` instantiates them
([`build-graph.md#arms`](build-graph.md#arms)); the shipped families are `ARM_FAMILIES` there. The decode's arm is
`d_v × levels × group`, the planning launch's the call's `levels`; the box's per-level extents, the depth and the widths are runtime addressing. A declaration has
one list, `<FAMILY>_ARMS`: every declared row of a shipped family is built by a default build and shipped, and a family whose
kernel is not built (`arm_family`'s `built = False`) keeps its rows and builds none.

A binary answers which arms it carries itself (`fsla.ops.decode.arms()`), never the source tree. A launch whose key
selects an arm the binary does not carry is refused by name.

## <a id="kernel-identity"></a>A kernel's code is a function of its source and toolchain

**The graph's cache is content-addressed.** A unit's object is cached under its command line and the content of every
input its compile read (nvcc's dependency file, [`build-graph.md`](build-graph.md#compile)), shared by every checkout
on the machine, so a hit is the object a cold compile of the same inputs makes. The graph compiles with no other
compiler cache.

**A written hash map carries the hasher's version and is comparable only with its own.** What goes into a digest is a
property of `tools/sass_bodies.py`, not of the binary, so maps are stamped with `HASH_VERSION` and `--compare` refuses
a mismatched or unstamped pair rather than reporting the whole matrix as differing.

**Worktree builds and cross-path SASS comparison are ordinary operations.** Every kernel lives in a named namespace,
so a kernel's name is a function of source content and toolchain only: an anonymous-namespace kernel's mangled name
embeds a discriminator hashed from the source's path (its execution-root path in this graph, an absolute one in another
build), so a move or a rename renames it, and the ast-grep rule refuses one
([`internals/tools/lint.md`](tools/lint.md)).

**`--split-compile` is REJECTED, measured.** It changes the assembled code of most entries (1,073 of 1,228 when
measured), which under the closed-world policy is a kernel change, and it is slower besides:
the two parallelism axes multiply, collapsing the job count.

## <a id="fatbin-compression"></a>The fatbin is compressed explicitly

`-Xfatbin -compress-all` is in the flag list (`tools/build_flags.py`, which the
graph's compile takes). `fatbinary` compresses by default, but that
default covers PTX and debug images only, and for the cubins it applies a SIZE
HEURISTIC (every cubin it stored raw was <= 9,076,960 B, every one it compressed >= 10,075,232 B when measured),
which would make the shipped artifact a function of how the instantiations are partitioned into translation units
rather than of the code. The explicit flag compresses every cubin, so the artifact's size is the code's: measured on
one 256-instantiation matrix, `-compress-all` beat both partitions the heuristic was given (61.3 MB against 73.7 and
141.9 MB).

Compression is applied to the image AFTER `ptxas` has assembled it, so it cannot move
codegen — proven rather than asserted, by comparing every entry point's SASS across
the flag change: **0 differing, 0 absent either way**. The census
under the new flag list reproduces every register and spill number.

THE COST IS PAID AT MODULE LOAD, AND IT IS MEASURED. Three runs each, fresh process,
CUDA context already up so the number is the module and not the context:

| | before | after |
|---|---|---|
| extension import | 2.01 / 2.04 / 2.13 s | 2.08 / 2.18 / 2.60 s |
| FIRST driver touch of a kernel | 0.0050 s (x3) | 0.0086 / 0.0088 / 0.0088 s |
| a warm query | 3-4 us | 4-6 us |

**+3.7 ms once per process, at the first launch** — that is the decompression, and it
is where it should be. Import is noise-dominated and shows no separable effect.

The codegen flag list is `tools/build_flags.py`'s alone, written into the graph's flags (`bazel/flags.py`), so a
codegen-affecting flag change is one edit in one file ([`ratification.md`'s closed-world rules](census.md#the-closed-world-rules)).

## Verifying a built binary

```bash
python -c "from fsla_cu13 import _build_config; print(_build_config.show())"
bazel build //:static_manifest                         # its signatures: every rule's count at every kernel, the gate's manifest
bazel run //:ratify -- --census                        # its registers and spills
```

The shipped `.so` carries one ELF image per (translation unit, architecture) and **0 PTX images**. That is not a
side effect; it is R2, checked by the SASS gate on every build (`cuobjdump --list-ptx` lists nothing).

## <a id="stable-abi"></a>The binary targets torch's stable ABI

The extension is built against torch's **stable** C shim and header-only types and against nothing of torch's C++ ABI:
every kernel's host code goes through `csrc/fsla/src/common/torch_seam.cuh`, and the registration TU declares operators
(`torch.ops.fsla.*`) instead of binding a pybind module ([`internals/fsla_api.md`](../specs/build/stable-abi.md)).
`tools/build_flags.py` pins the targeted minimum (`TORCH_MIN = (2, 13)`, passed as `-DTORCH_TARGET_VERSION`, so any
stable call newer than the minimum fails to compile), and every unit compiles against Python's limited API
(`-DPy_LIMITED_API`, torch's minimum CPython; the `_C.abi3.so` name). One binary therefore loads under every torch from 2.13 on and every CPython from 3.10 on.

2.13 is the minimum because it is the first torch whose stable surface has everything the host code uses; the newest
piece is the native handle of the current CUDA stream. Raising the minimum is a one-line change in `tools/build_flags.py`; lowering
it needs every call above the new minimum replaced first, and the compiler names each one. The gate for a change here is
a build against the minimum torch and the battery on the minimum and on the newest.

## <a id="wheels"></a>Two wheels: `fsla` and its binary plugin `fsla-cu13`

```bash
pip install "fsla[cu13]"
```

installs two distributions at one version. **`fsla`** is pure Python (`py3-none-any`): the layer, the routing, the
decay, the refusals. **`fsla-cu13`** (`cp310-abi3-linux_x86_64`) is the binary plugin of the cu13 toolchain: the package
`fsla_cu13` holding the fatbin `_C.abi3.so` for every built architecture and the build record `_build_config.py`. A future toolchain is a second plugin
beside it, never a rebuild of `fsla`.

`fsla` loads the plugin when a kernel is first called (`fsla/ops/_ext.py`). It reads the plugin's build record BEFORE
its library, and a record of another version refuses without registering an operator: the two are one version. With no
plugin, or a mismatched one, the first kernel call raises, naming `pip install "fsla[cu13]==<version>"`; the pure-Python
parts (the oracle, the configuration objects) still import. The `cu13` extra, the wheel's only one, is the wheels tool's, not
`pyproject.toml`'s, because it pins `fsla`'s own version; every other field of the metadata is `pyproject.toml`'s `[project]`.

A checkout's binary stays a build output: `bazel run //:library` writes nothing into the tree (a file nothing commits is never
written into the source tree), and the library is at `.bazel/bin/fsla_cu13/_C.abi3.so`. The checkout's venv (`bazel run //:dev_env`)
has a `.pth` file naming `.bazel/bin`, and the tracked package's `__init__` extends its path to the directories of
that name on `sys.path`, so `import fsla_cu13._C` finds the built library and a wheel's one directory is the same package.
A tool run by the graph is handed the file as an input (the sanitizer lane's `--extension`, [`testing.md`](testing.md#the-sanitizer-lane)). The ruled form of a rented box (2026-11-26) is graph-native, and it is not built: the box runs its actions in the one
action image (the pinned devbox_base, fsla-devtools' `pins/devbox_base_pin.json`), pulls the library from a remote cache with a
read-only key, and its session runs graph targets, so it holds the same `.bazel/bin/fsla_cu13/` a checkout's build writes and no
copy carried to it. Owed: the remote cache the library is pulled from and its read-only key for the box; until they exist a machine without Bazel puts a copy of `.bazel/bin/fsla_cu13/` where its `PYTHONPATH` names a parent of it.

**The wheels package the graph's library.** `bazel run //:wheels` refuses a tree with changes, then refuses the build unless its record names this
version and the toolchain and is no iteration build. It writes
`dist/fsla-<v>-py3-none-any.whl` and `dist/fsla_cu13-<v>-cp310-abi3-linux_x86_64.whl`, byte-reproducible for a commit
(fixed member order and timestamps). `bazel run //tools:wheels -- --check dist` installs them into a scratch venv over
the environment's torch and requires `fsla` alone to refuse naming the extra, and both together to load and name
the decode kernel's call facts ([`internals/tools/wheels.md`](tools/wheels.md)).

The platform tag is the build host's, `linux_x86_64`: the wheels install on a machine whose glibc is at least the build
host's. A `manylinux` tag, which PyPI requires, is not claimed.

## Dependencies

`torch` (2.13 or newer) and `einops` (`pyproject.toml`); nothing else. The kernels are CUDA, so there is no `triton`
or `fla` dependency.

## Standards lint

The rules (`docs/rules/`) are enforced by the lint family under `tools/lint/` — the ast-grep rules, `lint_standards.py`,
the two pinned clang-tidy profiles and the ratchets — run by `bazel test --config=gate //...` (the gate: the whole graph less what needs a device), run by CI through
the graph (`.github/workflows/gate.yml`). Its roster, how each gates, how the clang-tidy
profiles read each unit's own compile and how to run them by hand are
[`internals/tools/lint.md`](tools/lint.md).
