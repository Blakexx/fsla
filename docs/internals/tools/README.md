# `tools/` — the map: what each entry point is, who calls it, and what it records

The tools inventory. Every script under `tools/` is here with one line of what it is, what runs it, and
what it writes; a tool with more to say has its own page beside this one, and a tool without one is fully stated by its
own module docstring. A tool that nothing runs is a tool to delete, so the CALLED BY column is the
column that matters.

**No tool writes a measurement record except through a declared target.** A measurement is a Bazel target of
`measure/BUILD.bazel`: a timing session, or an instrument whose JSON its store target records (`results_store`), and the
tool itself prints or writes `--json`. A tool run by hand prints or writes `--json` and stores nothing; a stored reading
is its target's ([`measurement.md`](../../measurement.md#instruments)).

## The build

| tool | what it is | called by | writes |
|---|---|---|---|
| [`dev.py`](dev.md) | the one command that sets up, checks and describes a machine | a person, through its run targets | the dev config (`init`), each checkout's venv (`dev-env`) |
| [`dev_config.py`](dev_config.md) | every machine-dependent value, read from one directory of JSON files | every tool here, the tests | — |
| [`build_flags.py`](../../build.md) | THE ONE SOURCE of the nvcc flag list | the graph (`bazel/flags.py`) | — |
| `build_record.py` | the build record `_build_config.py`, rule 3 (every architecture a built one) and rule 5 (the vendored tree's pin) | the graph (`bazel/record.py`), `wheels.py` | the record |
| `csrc_stamp.py` | the csrc content hash and the header that compiles it into the binary as the device stamp | `ratify.py` (`--json`), the graph's stamp action | the stamp header |
| [`toolchains.py`](toolchains.md) | each toolchain as a named record of the assembler a fatbin is built under | `ratify.py`, `dev.py`, the graph's flags and record (`bazel/flags.py`, `bazel/record.py`) | — |
| [`wheels.py`](wheels.md) | the graph's library of a clean commit, packaged as the pure-Python wheel and the binary plugin | a person, at a release (`bazel run //:wheels`) | the wheels |
| `no_source_build.py` | `pyproject.toml`'s build backend, which refuses a source install by name | pip | — |
| `host_abi.py` | the host toolchain and the library's ABI: the pinned GCC's version and sysroot, and every symbol version `_C.abi3.so` needs, under the floors of torch's manylinux_2_28 build (glibc 2.28) | the graph's `//tests:host_abi` | — |
| `supported.py` | the README's support summary and docs/support.md's contract tables, generated from the contract (`hardware/`) — a REPORT, not a claim | the graph's `//:readme_generated` and `//:support_generated`; a person, after an arm change | the two blocks |
| [`kernels.py`](kernels.md) | THE KERNEL LIST: every device unit the build compiles and every kernel the source defines, derived from the tree | `ratify.py`, every kernel gate | — |
| `git-hooks/pre-commit` | THE COMMIT'S CHEAP CHECK: `bazel run //:tripwire -- --staged`, the content checks over the staged diff; the gate is `bazel test --config=gate //...` ([`build-graph.md`](../../build-graph.md#checks)) | git, every commit | — |
| `git-hooks/pre-push` | THE PUSH'S TRIPWIRE: `bazel run //:tripwire -- --range` over every commit the push sends ([`build-graph.md`](../../build-graph.md#checks)) | git, every push | — |

## The census and the assembled code

| tool | what it is | called by | writes |
|---|---|---|---|
| [`ratify.py`](ratify.md) | the census (every instantiation's registers and spills, from the library's static manifests, warpline's) | a person, `bazel run //:ratify -- --census`; the template lint | — |
| [`carry_floor.py`](../../guides/floors.md) | the hopper carry's floor a token for a routing shape, a box and a cluster, term by term, from the H100 records and stated estimates | a shape, a box, a cluster | the terms, their total, the call's time beside FlashAttention's floor |
| `checked.py` | THE SEAM TO WARPLINE: warpline's checker imported from the directory the graph hands in, and what the tools ask of it: a built extension's image from warpline's cubin cache, a function's model and its registers' life ranges, a listing's inline frames, a SourceCounters page, the running device's architecture | `ratify.py`, `region_ledger.py`, `life_ranges.py`, `sass_bodies.py` | -- (a module) |
| `sass_bodies.py` | per-instantiation SASS body hashes, the codegen-equivalence instrument, on warpline's line grammar | a person, comparing two builds; `tests/unit/test_arm_family.py` | `--json` |
| `header_selfcheck.py` | every header has its compiled unit: the test over the graph's compile of each header alone (`bazel test //csrc/fsla:header_selfcheck`) | the gate's lints | — |

## The instruments

| tool | what it is | called by | writes |
|---|---|---|---|
| [`life_ranges.py`](life_ranges.md) | peak LIVE registers per source region, beside ptxas's allocation: warpline's pressure, this tree's regions | a person | `--json` |
| `region_ledger.py` | executed instructions and stall samples per COMPONENT, against the kernel's budget file: warpline reads the dump, this tree attributes it | a person, attributing a phase | `--json` |
| [`budgets.md`](../../guides/budgets.md) | the budget's form and price table: an instruction budget by class, per MMA (`docs/guides/budgets.md`); the producer's budget file is `tools/budgets/produce.json`, every other kernel's is owed | `region_ledger.py` | — |
| [`bank_model.py`](../../guides/bank-conflicts.md) | the shared-memory wavefronts a warp instruction costs, from its lanes' byte addresses (§30) | a person, before a GPU run | — |

## The oracle's own gates

| tool | what it is | called by | writes |
|---|---|---|---|
| `sanitize_oracle.py` | the compute-sanitizer gate on the facts, decode and entmax oracle cells | the sanitizer lane, `//tests:sanitizer`, which passes it the toolkit's own compute-sanitizer | — |

## The kernels' floors

| tool | what it is | called by | writes |
|---|---|---|---|
| [`bazel/floor.bzl`](../../guides/floors.md) | the floor gate (§28): a kernel's work function on its perf cell priced by warpline's floor at the card's rates into the floor and each profiled counter's band, the bound written by a build action and judged by warpline over its stamped and profiled run manifests, a library kernel's read from its row's newest stored sample (`stored_runs`) | `kernel_floor` in `measure/floors/BUILD.bazel`, a kernel each; `//measure/floors:floor` in `//:gate` | `<name>_bound.json` |
| [`bazel/perf_run.bzl`](../../guides/floors.md#the-runs) | a perf-cell row: a library kernel's perf-cell runs as one device action routed by its needs (sm_90a, the device, its counters and its clock held by the worker), its runs a sample directory the store step stores | `perf_run` in `measure/floors/BUILD.bazel` (`bazel build //measure/floors:<name>.perf_run.store`) | the sample directory `<name>.perf_run` (the runs' manifests and records, both builds' static manifests beside them), stored at its label |

`tools/lint/` is its own family with its own page ([`lint.md`](lint.md)): the ratchets, the standards lint and their
baselines, and the coverage declaration `tools/coverage.json` ([`coverage.md`](coverage.md)).
