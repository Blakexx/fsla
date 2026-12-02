# `tools/lint/coverage.py` + `tools/coverage.json` — every kernel, every obligation

THE QUESTION A GATE CANNOT ASK OF ITSELF: which kernels does it cover? Each gate is written against the kernels its
author had in mind, and the inventory that preceded this lint found most of the kernel gates had narrowed to one family
without anyone deciding so (the SASS gate read one cubin; a hand-written unit list had lost three kernels). This lint
asks the question across all of them, and the ratchet makes the answer hold.

## <a id="declaration"></a>The declaration

`tools/coverage.json` names every kernel the source defines ([`kernels.md`](kernels.md)) and, per OBLIGATION, how it is
met:

| obligation | met by |
|---|---|
| `oracle` | a test grading the kernel against a reference per slot -- an fp64 oracle, or a bit-exact model of a discrete function (the liveness pass) |
| `sanitizer` | a row of `tools/sanitize_oracle.py`'s family table, present, whose test launches the kernel |
| `budget` | a budget line in the kernel's budget file (`docs/rules/kernels/development-order.md`) |
| `phases` | a phase ledger the kernel books, and the test or tool that reads it (§22) |
| `manifest` | the kernel in the library's STATIC MANIFEST, judged by its checkers as the build's validation, `//:static_manifest` ([`sass_gate.md`](../ptxas-signatures.md): the kernel a presence of the declarations, so a refusal fails `//:library`); every perf-cell row takes it as an input and stores it beside its run manifests. Never owed |
| `stamps` | the kernel's coarse marks behind the compile-time switch, `//:library_stamped` ([`measurement/stamps.md`](../../specs/measurement/stamps.md)): its place in the stamped variant's clock gate (`STAMPED_KERNELS`, the source's kernels that stamp both launch edges and bind their rows), which requires both clocks in it; the shipped build's clock gate refuses any. Never owed |
| `runs` | the kernel's PERF-CELL ROW, `//measure/floors:<row>.perf_run`: a `perf_run` of `measure/floors/BUILD.bazel`, its stamped and profiled runs' manifests on a central cell, the static manifests beside them, its stamped records read by warpline's readers ([`floor.md`](../floors.md#the-runs)) |
| `stored` | the row's sample STORED at its producing target's label and held by the pinned data, `@fsla//measure/floors:<row>.perf_run`, the record the floor gate reads ([`floor.md`](../floors.md#the-stored-record)) |
| `floor` | the kernel's floor gate on its perf cell, `//measure/floors:<name>_floor`: a `kernel_floor` of `measure/floors/BUILD.bazel` (§28, [`floor.md`](../floors.md)), the run-time checkers over the stored record's run manifests |
| `unit` | a unit test of the kernel's components or planner, a `tests/unit` file or `file::test` (docs/rules/kernels/testing.md) |
| `integration` | a test of the kernel inside its layer, under `tests/integration`; the carry, the planning launch and the intra owe it to the prefill's composition |
| `first_run` | `//tests:<tier>`, the `pytest_tier` whose Bazel kill timeout bounds the kernel's first device run (docs/rules/testing/first-run.md); owed until the kernel has run on a device |
| `layout` | the swizzle's round-trip test, `file::test` with `round_trip` in its name (docs/rules/kernels/memory-layout.md); exempt where the kernel has no shared-memory tile |

An `owed` entry whose artifact exists (a sanitizer row of the kernel's family that launches a real test, its budget file, a unit or integration
test file named for its family) is stale and a finding: the entry is replaced by the pointer, or says what the artifact lacks.

A value is a POINTER (a file, or `file::test`, whose `def` must exist; a sanitizer row name; for `floor`, the gate's test,
whose `kernel_floor(name = "<name>"` call must be in `measure/floors/BUILD.bazel`; for `runs` and `stored`, a row whose
`perf_run(name = "<row>"` call is there; for `manifest` and `stamps`, the root package's target), `{"exempt": reason}` -- a
stamp kernel has no budget -- or `{"owed": reason}`.

<a id="warpline-setup"></a>**The warpline setup is five of them** (Blake, 2026-11-29: "each kernel, not just lab kernels, should
have warpline setup"; "not just the runtime stamps and floor, but also the static manifest, runtime manifest, checkers,
fsla-results store"): `manifest` (the static manifest and its checkers), `stamps` (the marks behind the switch), `runs` (the
run manifests), `stored` (the store) and `floor` (the run-time checkers over the stored runs). A kernel LANDS with the first
two: `NEVER_OWED`, so an `owed` entry of either is a finding and only a pointer or an exemption with its reason passes. The
three that need a device are owed until a card has run and the data pin holds the sample.

## <a id="findings"></a>The findings, and the ratchet

One finding per UNDECLARED gap: a kernel the declaration does not name (at the kernel's own `file:line`), a declared
kernel the source no longer defines, an obligation left blank, a pointer that resolves to nothing -- a deleted test,
a renamed test in a sanitizer row, a budget file that is gone, a perf-cell row that is not declared --, an `owed` entry of a
`NEVER_OWED` obligation, a `stamps` pointer whose kernel is not in the clock gate's `STAMPED_KERNELS`, and a kernel of that
list the declaration does not point at the stamped variant. `tools/lint/ratchet.py coverage` gates them, so a new kernel fails the gate until it is declared and a
pointer that breaks fails it. OWED entries are the backlog: printed with their reasons and counted, never findings,
because a new kernel necessarily lands owing (no budget yet) and each owed line is a
reviewed line of the declaration. Paying one replaces it with a pointer.

The first run found one pointer that had already broken: the sanitizer's decode row named a test the work queue's
commit had renamed, so the lane would have failed to launch its cell.

The lint reads the sanitizer table by AST and imports nothing of fsla's, so it runs where the other commit hooks run.
