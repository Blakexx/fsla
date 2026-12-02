# The closed world, and the census

**The closed world is the declared targets and the gates every build runs.** Only measured binaries run: a kernel's
arms are Bazel targets declared in Starlark (`csrc/fsla/src/<kernel>/arms.bzl`, [`build-graph.md`](build-graph.md#arms)),
the build's architectures are the registry's built ones (`hardware.registry.built`, [`docs/specs/kernels/families.md`](../specs/kernels/families.md)),
the toolchain is the pinned one, and the gates of [the rules below](#the-closed-world-rules) run on every build.
There is no committed record of what the assembler did: it is derivable from the pinned hermetic build, and the device
stamp ties a loaded binary to the source it was built from.

## The census: every shipped instantiation's registers and spills, on demand

```bash
bazel run //:ratify -- --census              # the per-kernel, per-architecture table of the build's instantiations
bazel run //:ratify -- --census --json PATH  # the raw per-instantiation record, for arm-versus-arm diffing
```

The census reads the static manifests of the graph's library (`//:census`, `bazel/defs.bzl`'s `ratify_census`): the
SASS gate's own reading of the binary, warpline's, with the spill bytes of the build's `ptxas -v` reports -- one compile,
one reading, never a recompile with a flag list of its own. Per kernel and architecture it prints the instantiations, their registers, the register-side CTAs
an SM, the spill stores and loads, and the local accesses inside a loop; the scope is the build's parameters
(`--//:archs` and `--//:contract`), so an iteration build's census is the measurement of its subset.
A spill is admissible when it is priced and worse than every alternative in hand, not when it is absent: the census
makes it a number to read, and a change that moves one is read in the census before and after.

It exits 1 on one thing, a launch bound the assembler discarded: `ptxas` reported *"Value of threads per SM … is out of
range"* (the checker counts it under `launch_bound_discarded`, which the SASS gate refuses too), so that entry compiled
with no launch bound at all and the assembler was free to spend registers as it liked, whatever its spill count. The
manifests' readers are the toolkit pin's, checked before the first read.

<a id="arm-switch"></a>
## `arm_switch`, and what the arm gate proves about it

`csrc/fsla/src/common/arm_switch.cuh` is the host twin of `uniform_switch`: one
branch over a GENERATED arm set, with the same four layers
([`internals/common/arm_switch.md`](../rules/kernels/uniform-switch.md)). The set comes
from the generated selection header, so the set the host dispatches over and the set
the translation units compiled against are one enumeration; `FSLA_<FAMILY>_ARM_COUNT`
and `FSLA_<FAMILY>_ARM_DECLARED` are both emitted, because the refusal has to tell *this
wheel does not carry that arm* from *nothing builds that arm in any configuration*.

`bazel/arms.py`'s `check_built_arm_table` and `sweep_binary` are where the layers become checked facts -- the library's
arm gate runs them (`bazel/gates.py`) -- and they run **after** the link because what they check is what the build
produced:

1. The selection header the build compiled against names exactly the arms the build
   selected — count, declared count, and the set's own members -- of the table the graph generated from the declaration;
2. The coverage sweep: the freshly built `_C`, **loaded by path**, is asked what it
   carries, and the answer must be exactly those rows.

A failure is fatal on every build, iteration builds included.

<a id="the-device-stamp"></a>
## The device stamp keys on the csrc content hash

A build stamp is the one check a stale binary cannot pass — but only if its value is
a function of the SOURCE. A stamp folded from struct sizes and launch widths is a
function of a few declarations, so a `csrc/` change that leaves those alone leaves the
stamp alone, and a binary built before the change reads back as fresh.

`fsla::csrc_build_stamp()` (`csrc/fsla/src/common/build_stamp.cu`) is a kernel that
returns 60 bits of `csrc_digest()`, compiled in through the generated header
`build/generated/csrc_stamp.inc`. `tests/unit/test_build_stamp.py` requires the value
the loaded fatbin returns to EQUAL what this tree hashes to right now — an equality
against a tree fact, not merely a number that changes.

It is a generated header rather than a `-D` for the reason the arm selection is: a
define reaches every translation unit's argv, so every `csrc/` edit would rebuild the
whole extension, while a header included only by the stamp site rebuilds one unit, the
one action that depends on it ([`build-graph.md`](build-graph.md#compile)). (A flag a
build does *not* key on — `NVCC_PREPEND_FLAGS` — is the failure one level over: the
build reports success and the binary silently stays the previous variant.) The graph's
stamp action writes the header before anything compiles, from `tools/csrc_stamp.py`'s function.

The footprint stamps each family already carries are untouched and answer a different
question: whether the loaded binary's struct sizes are the ones this source declares.

## <a id="the-closed-world-rules"></a>The closed-world rules

| Rule | Refused | Enforced by |
|---|---|---|
| **R1** | building under an assembler, disassemblers or torch fsla-devtools' toolkit pin does not name | `tools/toolchains.py::rule1` (the graph's record action) |
| **R2** | emitting `code=compute_XX` — any PTX a driver could JIT | the library's architecture spec (`compute_XX:sm_XX`, `bazel/private/extension.bzl`'s `archs_transition`), asserted on the linked library by the SASS gate (`cuobjdump --list-ptx` lists **0 PTX images**) |
| **R3** | an architecture in the fatbin that is not built | `tools/build_record.py::rule3` (the graph's record action, whose refusal hands over no library): a device part of `hardware/parts/device` must state the architecture ([`internals/common/hardware.md`](../specs/platform/hardware-facts.md)) |
| **R4** | launching on a device the kernel's arch table does not describe | `common/arch_runtime.cu`'s `check_arch_table()` at run time (first statement of every family's launching entry), `static_assert` at compile time |
| **R5** | building from a vendored codegen input (the CUTLASS/CuTe headers under `csrc/third_party/`) that does not match its recorded pin | `tools/build_record.py::vendored_pin` (the graph's record action); the pin is stamped into `_build_config.py` |

There is no environment variable that turns any of these off.

## The readers fail where they must

A reader whose green run is unfalsifiable says nothing. The census reads warpline's manifest, whose figures (the local
accesses a loop holds, the spill bytes) and notice rows (the discarded bound) are warpline's tests'; the body hash
separates changed code and ignores listing padding (`tests/unit/test_sass_bodies.py`, in the CPU tier).

## Where the record lives after the build

`fsla_cu13/_build_config.py` is generated by the graph's record action, ships in the binary plugin beside the `.so`
(`fsla-cu13`, [build.md#wheels](building.md#wheels)) and answers *"which build is this exact `.so`?"* from an installed
wheel with no repository checkout:

```python
>>> from fsla_cu13 import _build_config; _build_config.show()
{'version': ..., 'archs': ['sm_90a'], 'iteration': False, 'toolchain': 'cu13', 'ptxas': ...,
 'ptx_jit_fallback': False, 'vendored': {'cutlass': {...}}}
```
