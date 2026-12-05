# Testing — the three tiers

The suite answers **different questions**, and conflating them is how a real bug hides. It is three directories, and
**each tier ASSUMES the tier below it** — that is what keeps the suites from re-proving everything everywhere.

| Directory | Question | Compares |
|---|---|---|
| **`tests/oracle`** | Does the kernel compute the right function, over the whole DISTRIBUTION SPACE the model can put through it? | the kernels against the **fp64 oracle**, per slot, at DECLARED regime cells |
| **`tests/integration`** | Does the COMPOSITION work, GIVEN that the kernels are trustworthy? | the layer against the op, a dispatch fork against what it dispatched to, and — the two-branches-agree class — a kernel against **itself** across geometries |
| **`tests/unit`** | Does each file honour its own public contract? | one file's surface, under assumptions about how the others behave |

**There is no fourth tier**, and a campaign name never appears in a test path: `tools/lint/lint_standards.py` refuses
any directory under `tests/` other than `unit/`, `integration/` or `oracle/`. **A check that does not execute the code
under test is a lint, not a test** — it reads files, manifests or versions and asserts consistency, so it lives in
`tools/lint` (ruled 2026-08-29).

The oracle tier alone is insufficient because a per-geometry tolerance can absorb a geometry bug. The two-branches-agree
class alone is insufficient because two branches can agree with each other and both be wrong — this project has a bug
that passed exactly that way. So that class **never stands alone**: every branch it relates is independently anchored to
the oracle. And the regime cells exist because routing is a MOVING distribution (the gain knob alone sweeps candidate
fraction ~0.96 → ~0.09 in training), so fixed fixtures answer their question at a handful of unmarked points; declared
cells make the covered regimes named and the uncovered ones visible.

An integration test never re-grades arithmetic. It checks wiring, dispatch and state flow, taking the op's correctness
as established by the oracle tier. Wherever the layer selects a kernel by shape, length or cache, the LAYER is gated
forward and backward across every threshold (lengths spanning each switch), asserting finite, non-`None` gradients
on the input and every parameter for every form -- a forward-only branch under a grad-requiring call is a silent graph
break, not an error. A gate over a defaulted mode tests only the default, so a crown gate is parametrized over every
declaration the tree ships a body for, each cell asserts the kernel body it exercised (never default dispatch), and new
coverage is proved by a negative control (a known-broken variant must fail).

## The oracle tier — semantics

**Ground truth is `fsla.naive_fsla`, fp64, and nothing else.** A freshly written second reference proves
self-consistency only. This prohibition is not a preference; it is the direct lesson of a shared-router bug that agreed
with a sibling implementation and disagreed with the definition.

### What the oracle is, and what it promises

The oracle FACTORS, and each factor is trusted for a different reason. The recurrence is textbook gated linear
attention -- one state per leaf, a diagonal gate, a rank-one deposit, a linear readout -- written as the plain-torch
loop
a reader can check against any linear-attention paper, with normalization carried as a ones column of the value rather
than as a second recurrence. The feature map's hard part, entmax, is the DeepSPIN authors' own package, pinned. What is
OURS is the glue -- the leaf address map, the gate values, the ratio readout -- and it is deliberately small, because it
is the one shared blind spot the factoring does not remove. The oracle takes the bundle itself as its input, so a kernel
and its reference read the same quantized operands.

Three promises a caller can rely on:

* **Both outputs are `float64`, whatever the inputs were.** Casting back is the caller's business; a reference that
  rounded itself to an operand's precision would make an accuracy gate compare against a rounded reference.
* **An input the output does not depend on gets `None`, not a manufactured zero** -- autograd's ordinary answer, and the
  oracle states nothing else. A test that wants a zero asserts `grad is None` and supplies the zero itself.
* **The address map is the oracle's own**, derived from the widths rather than imported from `Topology`, so a wrong
  stride convention cannot agree with itself in every gate the repository has.

**Grouped queries are the ungrouped layer with each write head's side repeated** for its query heads (`docs/specs/interface/op.md`
[grouped queries](../specs/interface/bundle.md)): THE IDENTITY GATE, `tests/oracle/test_oracle_grouped.py`, holds the oracle
to it per slot and fails on the other head assignment; a grouped kernel's gate is the oracle at its own heads.

**An op's gate proves the math; the layer's measures quality** (Blake, 2026-09-26: "the layer oracle should measure
the end-to-end numerical quality, but each op oracle should just measure that we're actually implementing the math
correctly"). An op's gate compares the kernel with the fp64 op on the SAME quantized inputs, per slot, at its
arithmetic's own tolerance, and vetoes; its error against unquantized inputs is reported per slot and per token, never
gated, since for declared low-precision arithmetic a relative check against the unquantized op fails small channels
by construction. Quality thresholds and the precision knobs are the layer oracle's, per layer.

**Entmax gradients are graded only against the analytic VJP.** The feature map's gradient is non-smooth: a finite
difference is a chord across a kink, and autograd through the bisection flips branches near convergence, so neither
is an oracle. The reference is the hand-written implicit-function VJP composed through the canonical oracle, evaluated
at kink-free interior points (the support stable under the perturbation); a gap claimed to be fp32 noise is shown by
running the production gradient in fp64 against the fp64 oracle, where it collapses to ~1e-6.

**A backward that reads STORED values is graded against the gradient evaluated at those same stored values**
(`tests/oracle/stored_vjp.py`; its rule is `ENTMAX_GRADIENTS_FROM_STORED` in `tests/oracle/tolerances.py`). Its coefficients are a nonlinear function of the bf16 values the forward stored, so its rule is
the family budget `BF16_RTOL` on its result over the rule's own absolute floor, and the reference
evaluates the operator's closed form (softmax and alpha-entmax with `s = p^(2 - alpha)` on the support, published) in
fp64 at the kernel's own stored outputs, widened. `tests/unit/test_stored_vjp.py` holds each form to the fp64 oracle's
autograd at unrounded values (random, near-boundary, large-magnitude, exact-tie and collapsed rows, both alphas), and the
gradient gate's teeth. The error against the oracle's gradient at the unrounded
values is reported by each gate, never gated. The kind's margins are to be recorded by the device run.

**A derivation feeding kernel arithmetic is checked symbolically before its gates are trusted**: exact rationals on
small adversarial instances, chunk boundaries included (2026-08-15: a dropped term that manifested only across a chunk
boundary passed every seed-level gate and was caught by the exact pass).

**The oracle has no outside anchor** (Blake, 2026-09-15): no default-off cross-check against another library's loop is
kept, because a default-off gate reports a skip where it should report a failure. The recurrence's claim to BE the gated
linear-attention loop is held by review of the lines it is written in and by the mutants its own tier plants.

### Changing the oracle: the dual-run protocol

`fsla/ops/naive.py` and the routing references are the oracle pair, so a change to them is not reviewed by reading the
diff -- the question is never "is this code reasonable" but "does it compute the same function". Both versions are RUN:

```bash
# in fsla-bench: this checkout (the candidate bundle) against its reference commit, every surface both export
bazel test //measure:diffs --repo_env=FSLA_CANDIDATE=PATH
```

Both sides are DIFF SIDES (`tests/oracle/sides.py`, each surface a `diff_side` of `measure/entries.bzl`), each run in
its own commit's bundle over the same central cells, and a verdict (fsla-devtools' `diff_verdict`) compares each under
the rule fsla-bench owns for it: the oracle under BIT-IDENTITY, forward and backward, with "no gradient" an empty
tensor and never a zero one; the producer reference under support equality. A side proves its library loaded from
inside its bundle, a comparison that compared fewer quantities than declared does not hold, and the raw tensors never
leave the verdict's run ([`measurement.md#the-diffs`](measurement.md#the-diffs)).

**The backward's retained state is a declared BUDGET.** The oracle side runs `naive_fsla` forward and backward in
fp64, and autograd retains the recurrence's state at every token (measured: a peak above nine times the retained-state
byte count). `RETAINED_STATE_BUDGET` (512 MiB, `measure/entries.bzl`) is checked per cell, and only
`BACKWARD_SURFACES` runs the backward at all; a cell over budget is excluded from that surface, a consequence a reader
can compute from the declaration rather than a run that died.

**A venv imports the `fsla` of the checkout it names, so a tool run from one WORKTREE with another checkout's venv imports that checkout unless it is stopped.**
The protocol binds and then CHECKS the library each side imported, and prints both. Test runs are unaffected -- pytest
puts the rootdir on the path -- but any new tool that imports `fsla` and compares two trees inherits the trap.

### The cells

The cells are the central registry's (`fsla_devtools.cells`, read through `measure/cells`): each states the regime it
proves — density, temporal coherence, read-write correlation, mass concentration, support cardinality, depth and
widths, length — and its draw proves that regime is present before any kernel comparison, so a fixture that cannot
demonstrate its claimed regime fails rather than passes vacuously. The oracle tier runs the carry cells at
`tier = oracle` (`tests/unit/test_central_cells.py`). **The length axis is not decoration**: an error that ACCUMULATES
along the sequence grows as `sqrt(T)`, so a short fixture under-charges it, and the multi-window cells carry it.

<a id="whole-call-gates"></a>
THE WHOLE-CALL GATES run on those cells: a test that needs a kernel the library does not carry carries `@pytest.mark.requires_kernel("carry")` (each kernel its path waits on: `"produce"`, `"carry_plan"`, `"carry"`, `"intra"`, `"readout"`, `"decode"`) and `tests/conftest.py` makes it a STRICT XFAIL on `fsla.ops._ext.KernelNotBuilt`, the reason naming the kernel. It always runs: the refusal is the expected failure (reported xfailed, counted by kernel in the run's `owed (carry: a, ...)` summary line, never a pass); a pass is a strict XPASS, a failure, so the markers come off in the commit that builds the kernel; any other exception, a refusal naming another kernel included, is a failure. A call is owed this way when its kernel's registry holds it as an owed descriptor (`hardware/kernels/<kernel>/descriptors/owed`), or when its kernel is not built: the op refuses by name (`fsla.ops._ext.not_built`) at its launch. The planning launch is the one kernel built (its device tests, `tests/unit/test_carry_plan.py`, run); every other kernel is not, so every device test that reaches one is owed: the carry's inter numerator against the fp64 inter term in the recurrence's units (`tests/oracle/test_carry_vs_oracle.py`, its drawn-cell supplement `test_carry_hypothesis_cells.py`), the op's readout and handed-back state against `naive_fsla` (`tests/oracle/test_prefill_vs_oracle.py`), the intra's, the readout's, the producer's and decode's oracle tests and the integration tier's layer tests; a test that reads a kernel's source text goes with the kernel. Operands for a kernel under test come from the reference producer (`tests/conftest.py`'s `reference_produce`, the torch composition), never the producer kernel. THE TOLERANCES OF THOSE KERNELS ARE DERIVED from each kernel's arithmetic, a share of each slot's operand magnitude (`tests/oracle/tolerances.py`'s `CARRY_NUM`, `CARRY_DEN`, `CARRY_STATE` (the carry's, [derived](../specs/kernels/carry.md#oracle-rule)), `INTRA_NUM`, `INTRA_DEN`, `PREFILL_READOUT`, `PREFILL_STATE`), and each kernel's own measurement on the hardware it lands on (`--oracle-margins`) tightens them; the composed prefill's `PREFILL_READOUT` and `PREFILL_STATE` are ruled ([the intra's tolerances](../specs/kernels/intra.md#tolerances)). The carry's verdict per cell against the fp64 inter term (a `diff_verdict` in `measure/BUILD.bazel`) is declared once its clauses are measured and not before.

Decode is its own family (its oracle family test went with the lattice and returns with the walk): the prefill-to-decode hand-off, a 32-step horizon with
checkpoints ALONG it (a per-step check cannot see cross-call compounding), and frozen density declarations proven
performance-only under drifting realized routing.

### Tolerance discipline

1. **Every kernel-vs-oracle comparison is the kernel's output against the oracle's, SLOT BY SLOT**
   (`tests.oracle.fixtures.assert_slots_close`), and nothing else. What a slot may be off by is its kernel's tolerance
   RULE (`tests/oracle/tolerances.py`: `Rule`), a function of the oracle's output and the cell that returns, per slot,
   a tuple of CLAUSES; a clause is an `(atol, rtol)` pair, either optional, and a slot passes it when its absolute
   error is within `atol` OR its relative error within `rtol` (it may be off by `max(rtol * |oracle|, atol)`). A slot
   must pass EVERY clause, so the tightest binds and the failure names which; a slot with zero allowance is exact, a
   non-finite slot fails. The test consumes the rule blindly: no envelope, no second oracle run, no term of its own
   beside the rule -- what the cell derives (an upstream seam's declared error, the decode store's step allowance, the
   projection's operand sizes) is in the rule's cell (`tolerances.Cell`). Clauses are measured with their frontier and
   never tighter than the precision the kernel's contract states. Never a global max: the readout is a ratio whose
   denominator is accumulated write mass, so `|y|` at the cold start exceeds the rest of the sequence by orders of
   magnitude, and a single normalizer set by that token was measured BIT-IDENTICAL between two arms it was supposed to
   separate.
2. **A rule that cannot fail is the same defect as a tolerance that cannot fail**, so each gate plants errors on the
   kernel's own output that must fail (`fixtures.assert_planted_errors_fail`), and `tests/unit/test_oracle_rule.py`
   holds the comparison itself. `tests/oracle/tolerances.py` records the measured margins.
3. **A kernel whose arithmetic is declared is graded against a reference that mirrors it** (the decode
   state's declared store, rounded once a leaf-channel at its group's quantum: `tests.oracle.fixtures.stored_step`,
   which derives each write's allowance, two quanta and the fp32 deposit's rounding, and adds nothing to a leaf no
   step wrote), so the tolerance charges only accumulation order, never a rounding the reference skipped. Where a third party's arithmetic is opaque
   (a cuBLAS reduction order), the gate sits at the seam: the production intermediate is fed to the reference. A fused
   kernel is gated through a shipped probe composed of its own device components, so the agreement is a fact of the
   call graph and the gate runs the shipped binary.
4. **Every tolerance is either DECLARED with its derivation in a module comment or DERIVED in code.** A number with
   neither is a defect.
5. **Loosening a tolerance is a semantic change**: its commit states it as a semantic change with its derivation, and the reviewer signs it off. Tightening needs none
   of that.

## The two-branches-agree class

The same question — do two geometries of one computation agree — asked one file per pair:

| file | the pair it relates |
|---|---|
| `test_decode_bc_blindness.py` | one decode step across prefill boxes that differ in `BC` |
| `test_stream_discipline_fixture.py` | the crossing paths (below) |

The census of instantiation axes lives on the binary's side: each family's `arms()` answers out of the running
extension, and `tests/unit/test_arm_family.py` holds the macro that generates the arm units.

### Class (a) — ENGINEERED IDENTITY

The two geometries are *designed* to produce byte-identical output. Tested with `torch.equal` — **no tolerance, no
`allclose`, ever.** The claim is always structural and the structure is stated. **Every such pair declares a VALIDITY
PRECONDITION and the test asserts it**: a bit-identity assertion whose precondition is unstated is a future flake.

### Class (b) — REASSOCIATION-EQUIVALENT

The two geometries legitimately reorder floating-point accumulation. Tested by **two assertions, both required**:

1. **Oracle anchor** — *each* geometry is independently within its tolerance of the *same* oracle point. This is what
   stops two wrong geometries from agreeing.
2. **Derived mutual bound** — the two are within a bound *derived* from the reassociation, never chosen.

Two prohibitions, both of which have cost this project time:

- **Never bitwise-vs-each-other.** An atomic fan-in's order is a random variable; one draw agreeing is not a property.
- **Never a loosened tolerance in place of a derived bound.** If a pair misses its bound, the answer is a bug hunt or a
  corrected derivation — never a bigger number.

### The classes are not a spectrum

A pair is (a) or (b), and where one comparison carries both, those are separate assertions with separate
preconditions. The decode step is the live example: its STATE is class (a) — the write positions partition the leaves,
so a written leaf's bytes are a function of its old bytes and the token alone — while its `y` is class (b), each head's
partials added in arrival order ([`internals/decode/decode.md#determinism`](../specs/kernels/decode.md)).

## The build-shape gates

Each of these guards a property of the BUILD whose failure leaves every other gate green.

**`tests/unit/test_arm_family.py`** holds the arm macro (`bazel/arms.bzl`'s `arm_family`) on the fixture family
(`tests/BUILD.bazel`): the generated table is the declared rows, the selection header names every arm when the build
names none, a scope names indices or `all` and refuses the rest, and every arm has a unit for every built architecture
defining its own kernel and no other. The library's record action and arm gate run the same helpers on every build
(`bazel/arms.py`), and `tests/unit/test_arm_switch.py` runs the host dispatch against a synthetic selection header.

**`tests/unit/test_closed_world_arch_gate.py`** holds the RUNTIME refusal: closed-world rule R4 forbids a launch on a
device whose arch was never measured, as a pair of clauses — `static_assert(tabulated(kArch))` in
`csrc/fsla/src/common/arch_caps.cuh` and `check_arch_table()` (`csrc/fsla/src/common/arch_runtime.cu`) as the first
statement of every launching entry. The test states the clause over every declared entry surface, so the next entry
inherits it.

<a id="headers"></a>**`bazel test //csrc/fsla:header_selfcheck`** is the graph's compile of every header under `csrc/fsla/src` ALONE, twice in
one translation unit, with the extension's own flags and include roots (the CUDA rule's units, cached by the headers each
read), so a header that leans on another's include, or whose include guard is broken, fails the build here rather than at
a later caller; the test checks that every header has its unit. It needs no device.

<a id="probes"></a>**The probes the unit tests read are the graph's** (`tests/BUILD.bazel`): the SASS gate's and the life-range report's
probes (`sass_gate_probe`, `life_ranges_probe`), the structure switch's toy (`structure_switch_probe`, run on the device
the build names) and the host arm switch's probe over a synthetic selection header (`arm_switch_probe_built`,
`arm_switch_probe_empty`) are compiled by the graph and handed to the tiers as data; a unit test runs no compiler.

## The documentation gates

A document nothing checks is a document that drifts. These run in the gate (`bazel test --config=gate //...`), read files and never touch a device
([`internals/tools/lint.md`](tools/lint.md)):

- **The doc references (`//:docrefs`)**: every citation a doc makes of the tree is pinned to its target's content in
  the lock beside it (`<doc>.refs`); a new citation is read and accepted, and a commit that changes a cited target re-reads
  its citations and re-pins them in the same commit: the gate fails on any pending, unread or broken reference. The
  checker is fsla-devtools' `fsla_devtools.docrefs`. A reference is, outside fenced code blocks: a possessive (a path in
  code font, `'s`, a name in code font: that name's primitive in the file); a dotted name in code font under one of the
  package roots (the longest prefix that is a module, the rest a primitive in it); a path in code font with a known
  suffix or a trailing `/`; a `data:` path in code font (that file of the pinned data, checked only to exist); a
  markdown link (the file, or the section its anchor names). On a mirror page a bare name in code font is a primitive
  of the mirrored source. `bazel run //:docrefs -- move OLD NEW` re-pins the citations of a moved target, its
  functions and sections included. `BUILD.bazel`'s `docrefs` target is this tree's configuration -- the package roots a dotted name
  resolves under and the pinned data a `data:` citation resolves in ([`measurement.md`](measurement.md#the-data)).
- **`tools/lint/lint_standards.py`'s doc checks**: every doc a kernel source cites exists, a hazard stub's slug is named by
  the rule it cites, and docs/ holds only README.md and the three kinds' folders.
- **`//:rules`**: every rule and spec in its form, folder and id, each of its globs matching a tracked file.
- **`//:readme`** and **`//:support`**: the README's generated block (the support summary) and docs/specs/platform/support.md's (the
  contract, every fact) are what the graph writes (`tools/supported.py --readme`); each committed file must equal it
  ([`build-graph.md#committed-files`](build-graph.md#committed-files)).
- **`tools/lint/portable_claude.py`**: the agent files name no machine path.

## The host-structure gates

The engine's host steps are host-only, so their battery is too.

**`tests/unit/test_decode_scratch.py`** runs with no CUDA and no extension. It holds the one cache a call keeps, the decode step's
per-sequence scratch: one build a key `(descriptor, BH, device)`, no sharing between two live sequences, the weakness itself (a dropped
sequence drops its buffers), the refusal of a second scratch for one state, and the TRANSIENTS-ONLY discipline (the build runs against a
state that raises on any attribute read). The step's capture property (no host read of a device value, no allocation a step) is stated in
[`internals/engine/decode_step.md#capturable`](../specs/interface/engine.md).

**`tests/unit/test_facts_rules.py`** holds the RULE layer: every rule fed plain values and asserted on its
decision. The
run table is derived over all eight liveness bytes against every row of
[`internals/engine/rules.md#run-table`](../specs/interface/engine.md), whose row lines are matched against the
rule. It must pass under `CUDA_VISIBLE_DEVICES=""`, and it asserts that the battery never resolved the compiled
extension.

## Running it

Each tier is a suite of the build graph (`tests/BUILD.bazel`, [`build-graph.md`](build-graph.md#checks)) over ONE TARGET A TEST FILE
(`tests/unit/BUILD.bazel`, `tests/oracle/BUILD.bazel`, `tests/integration/BUILD.bazel`; `bazel test //tests/unit:test_density` runs one file), and each
test is in exactly one tier:

```bash
bazel test //tests:cpu              # tests/unit -m "not cuda", with no device visible, the checker on their path
bazel test //tests:unit_cuda        # tests/unit's CUDA-marked rows
bazel test //tests:oracle           # kernels vs the fp64 baselines
bazel test //tests:integration      # composition, dispatch, two-branches-agree
bazel test //:lane                  # all four
bazel test //tests:oracle --test_filter=carry_fold --test_output=streamed   # some of a tier, by pytest's -k
```

A test file depends on what it reads and nothing else (`tests/tier.bzl`: its data is its trace, the files it opened, listed or imported, by the audit hook that found them): a file that imports `fsla` takes the `fsla` package, one that calls a kernel takes the built library (`//:library`, as a device file does), and one that runs only a tool takes the tool, so an edit reruns the files that read it -- a kernel's source reruns the tests that read the source, no Python test. The package's own import loads no extension: `fsla.ops._ext` loads the plugin at the first `extension()` call. The CPU tier is the suite of `tests/unit/test_*.py`'s CPU rows (a file's, `<file>`): an oracle or integration row needs the device whatever its marker (with none
visible, such rows fail rather than skip), so the oracle tier runs `tests/oracle` whole. A unit row marked `cuda` is one that needs the driver, a kernel launch or not: a row that reads the loaded extension (`fsla.ops._ext.extension()`) carries the mark, because the extension links `libcuda.so.1`, which a machine with no device lacks.

**The commit lane is the whole battery above, inside five minutes.** The build-shape gates and `tools/ratify.py` run
additionally at a batch tip (and always when csrc or codegen flags moved); the latency gate and the sanitizer
lane run on their own cadence, never per-commit. **Never `pytest tests/` unscoped.**

**No test takes a lock: its worker enforces its declared needs** (fsla-devtools' README.md#the-one-worker). A CPU
tier runs on the router's workers, opting out of none: each shard's step holds the machine's quiet lock shared beside
every other action (the worker's entrypoint takes it), and its dev config is an input, never a path of the checkout. A
device tier runs on a card's worker on every provider (the desk's cards, a box, Modal): its step's entrypoint takes the
host agent's GPU lock of its card beside every other holder -- shared for a correctness run, exclusive where its needs
ask the card to itself (`gpu_exclusive`) -- and the quiet lock shared, so none runs beside a quiet measurement
(`host_quiet`). `tools/sanitize_oracle.py` is such a test's program, and takes no lock either. A device tier reads no
path of the checkout.

**A device tier declares what it needs, never where** (`needs`, fsla-devtools' README.md#gpu-routing): the build's
architecture, `sm_90a` (`tests/BUILD.bazel`'s `_DEVICE_NEEDS`, from `BUILT_ARCHS`), for `unit_cuda`, `oracle`,
`integration` and the sanitizer lane. Each runs on the first of the machine's execution
platforms that has it: this machine's own device (`machine.devices`) first, then a remote GPU pool the dev config declares
(`router.gpu_platforms`, while an executor is set), and its pass is keyed on that platform (its exec properties: this
machine's devices, a pool's pool), never replayed for another. On a machine with none (the desk's sm_86, CI's no
device) `//:lane` skips the tier (`SKIPPED`) and runs the CPU tiers, and `bazel test //tests:unit_cuda` is refused as
incompatible, naming the need (`no_platform_serves_sm_90a`).

**THE `cuda` MARKER IS NOT THE LOCK'S QUESTION.** The marker's job is *collection-time deselection* — it lets the first
tier avoid initializing a CUDA context at all. It is **not** a device partition: `tests/integration` carries rows that
launch kernels without being `cuda`-marked, because in that tier a device is the premise rather than a property of a row. So the
`tests/conftest.py` fixture keys on TIER (`tests/oracle/`, `tests/integration/`) OR the `cuda` marker. Every committed
test is collected by one tier above. The `bench` marker is opt-in for the same reason in reverse: a latency measurement is not a correctness gate and
must never be able to fail a merge.

## Measurement, and the tests that guard it

Performance work has its own document — [`measurement.md`](measurement.md) — because the instruments are as much a
subject of review as the kernel. The timing system's and the store's own non-vacuity tests live with them, in
fsla-devtools; this repository's is `tests/unit/test_bench_provider.py`, which plants an
iteration build of a declared arm family and another library's data, and requires each refusal by name, and
requires that the `prefill` arm is offered on every carry cell the intra reads and on no other.
The body hash's tests (`tests/unit/test_sass_bodies.py`) are the same discipline on the codegen side ([`ratification.md`](census.md#the-readers-fail-where-they-must)).

### Triaging a suspected stream-ordering bug

There is no runtime detector for a forgotten cross-stream dependency on already-allocated memory, and
`compute-sanitizer --tool racecheck` does not fill the gap — it detects on-chip **shared memory** hazards only, and both
bugs that escaped here were host-side Python. Two environment variables classify one before a debugger is opened,
because each removes a different precondition:

```bash
CUDA_LAUNCH_BLOCKING=1            # serializes launches: collapses the window a missing join needs
PYTORCH_NO_CUDA_MEMORY_CACHING=1  # every free becomes a device-synchronizing cudaFree
```

A bug that disappears under either is an allocator-lifetime or stream-ordering bug — a missing `record_stream` or a
missing join — not a device memory hazard.

### The stream-discipline fixture, and what every crossing path owes

`tests/integration/stream_discipline.py` is the fixture, and **a path that crosses a stream instantiates all four
checks**:

| check | makes deterministic |
|---|---|
| `OrderingSpy` | the publication is joined before the consumer reads it — and a join performed *inside* the publication is recorded distinctly, so it cannot satisfy the outer claim |
| `record_stream_spy` | a tensor crossing to another stream declares its lifetime there |
| `allocator_pressure` | the window a lifetime bug needs is actually opened |
| `assert_capture_rejoins` | a fork that never rejoins **refuses to close a CUDA graph capture** |

The last is the only *mechanical* detector of the missing-join class that exists anywhere, and it is not ours:
`cudaStreamEndCapture` returns `cudaErrorStreamCaptureUnjoined` when a stream forked inside the captured region never
joins back. Each attempt runs in its own process, because a failed capture leaves the context in an error state that
later calls inherit. **Its limits are measured too**: capture validates only the captured region, cannot see an event
recorded on the *wrong* stream, and requires the region to be capture-legal: a path that records its readiness event outside any capture is rejected as a cross-capture dependency,
so the detector is the contract for paths that *can* be captured, and
`test_stream_discipline_fixture.py` proves it reads on this driver in both directions.

Every check in that file is run against a planted violation as well as a correct path — an unjoined fork, a
publication read before its join, an inner join standing in for an outer one, a tensor crossing without
`record_stream`, a burst that allocates nothing.

### The sanitizer lane

`bazel test //tests:sanitizer` runs `tools/sanitize_oracle.py`, passing it the toolkit's own `compute-sanitizer`
(`@cuda_tools`, the release the library is built by; the script refuses any whose `--version` is not the toolchain
record's `sanitizer`, and takes none from PATH) and the built library's extension (`//:library`'s `_C.abi3.so`, an
input, whose toolchain the script holds to the pin's, and which it refuses to run without: never the checkout's
`.bazel/bin`, which a remote executor's input root has not) over ONE named oracle cell per family (the carry's whole call, the planning launch's design cell with one writer, the decode step's, the producer's launch), each pair in its own process;
a family declared ABSENT (a kernel not built on this line) runs its cell bare and must still
fail, so the row flips the day its kernel lands,
with a timeout, its worker holding the card's GPU lock; `--test_arg=--tool --test_arg=racecheck` or `--family` narrows or widens it. It is
`manual`: no suite holds it. It declares a large memory need (`memory_gb = 4`, its `EstimatedMemory`: an estimate until
its first run's peak is read), which the router places on and the card's worker holds against its part of the
machine's memory budget, so the lane runs beside only what fits.
It runs **when a component lands, before a ratify, and on a schedule, never per commit**
(`docs/rules/testing/sanitizer.md`) — the tools cost one to two orders of magnitude, and a gate that takes an hour
gets disabled — with `--error-exitcode=1`, an explicit skip-list whose entries carry their
reason, and an `ASSERTED` table for an adjudicated idiom that still runs and passes only if every record is that idiom.
Both are empty, which is the standard.

**It reads the whole report and classifies each record.** compute-sanitizer prints one record a finding and an
`ERROR SUMMARY: N errors`; a passing test can still carry errors, and the lane keeps the whole report, never its tail.
A record is one of two classes. A **kernel error** (an invalid or misaligned access, a barrier misuse, an uninitialized
read, a race) is refused, whatever else the report holds. A **CUDA API-call error** (`Program hit <error> (error N) due
to "..." on CUDA [Driver] API call to <call>`, and the `CUDA API Error:` diagnostics that ride with one: a probe's error
return from torch's startup, a runtime's feature query, an entry-point lookup) touches no memory a kernel reads or writes,
and is **decided by rule, never silently**: `ALLOWED_API_ERRORS` in `tools/sanitize_oracle.py` is the allow-list, each
entry one (error name, call) pair with the reason it is not a finding (which probe returns it, and why its result is
handled). An allowed error passes and is printed with its reason; one not on the list fails its pair, printed by name with
the whole report, until a reason is written or the call is fixed. A report whose `ERROR SUMMARY` counts records the lane
did not parse is refused as unparsed. The list is empty until a measured run names the producer's and the decode step's
three errors each (T288).

**RACECHECK IS DEFERRED for every kernel** (Blake, 2026-10-01). The lane runs synccheck and initcheck by default;
racecheck runs only by an explicit `--tool racecheck`, and nothing waits on it: it does not finish on the mbarrier
pipelines (polls tracked inside one barrier interval), it reports false hazards on a fence standing in for a barrier,
and its barrier table overflows past ~20 mbarriers. What covers races meanwhile: the repeat-launch bitwise tests,
synccheck, memcheck and the per-slot oracle.

**Its two honest limits.** `--leak-check full` is **not** used: torch's caching allocator retains its pools by design,
so a clean run reports "leaks", and a lane whose clean state is errors is a lane whose findings nobody reads. And an
overrun that stays **inside** a caching-allocator segment is invisible, since that memory is legitimately the
allocator's; the lane detects accesses that escape the segment.
