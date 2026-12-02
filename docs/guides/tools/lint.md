# `tools/lint` — every lint, its rule, and whether it gates

Mirrors `tools/lint/` file for file: the whole roster, and, per lint, how it gates.

**A GATE IS A CHECK SOMEBODY CAN SATISFY.** The gating set below is at zero on the tree. A lint the tree does not pass
yet is not thereby wrong -- its findings are the work -- but refusing every commit until that work is done teaches
contributors to bypass the gate. So such a lint is a RATCHET: it refuses only what a commit adds, and the findings the
tree carried when it began gating are a baseline that only shrinks.

## The gating set

| lint | rule |
|---|---|
| `ast_grep_gate.py` + `rules/*.yml` | the standards' shapes an AST can see (§12 fences and collectives, a torch header in a per-arm translation unit, an anonymous-namespace kernel, a width-shaped `if`) |
| `lint_standards.py` | unroll discipline (§6), the arm-TU torch include, the barrier-free regions (no CTA barrier between a file's `//: @barrier-free` and `//: @barrier-free-end`), the docs a kernel source cites (each exists; a hazard stub's slug is named by the rule it cites) and the docs' layout (docs/ holds README.md, guides/, rules/ and specs/), the flock spelling, the supported matrix, the vendored pin, the C++ standard (`.clang-format`'s `Standard` is the `-std` of `bazel/flags.bzl`), the comment-density mandate, repository portability |
| `unit_lints.py` + `.clang-tidy`, `clang-tidy-device.yaml` | the pinned clang-tidy (fsla-devtools' `pins/clang_tidy_pin.json`) on every unit the library links, for each built architecture: `.clang-tidy` on the host units (every finding fails), `clang-tidy-device.yaml` on the device units through clang's CUDA front end (dead stores, unused parameters, redundant expressions); and the host units' `-Wall -Wextra -Wunused` front-end compile. A finding in the unit's own package fails, and so does any compiler error -- a unit the compiler cannot parse is a unit no lint read ([below](#unit-lints)) |
| `unused_instantiations.py` | every `__global__` function template must demangle-match a kernel the library's static manifests name (the census's, `bazel test //csrc/fsla:unused_instantiations`). `__device__` templates are found, counted and explicitly NOT checked: the manifests hold entry functions only, and a wrapped-once helper has no standalone symbol |
| `run_ruff_e3.sh` | pycodestyle's blank-line family. It keeps its own invocation because ruff preview-gates that family, and turning preview on in `pyproject.toml` would gate every other family's preview rules too |
| `readability_spacing.py` | a function or kernel body of forty lines or more with ZERO blank lines in it, and a run of blank lines in `csrc` (Python's own two-line convention is ruff's `E303` territory). The rule asks for segmentation and does not say where |
| `python -m fsla_devtools.mirror --check` | every tracked path is under a `ships` entry of `.github/declarations.json`, so a new file is never left undeclared (the tool is fsla-devtools', linked into the venvs; its README describes the declarations and the tripwire) |
| `wgmma_width.py` | no library kernel issues a tensor step wider than 64 columns (`docs/specs/kernels/carry-execution-tile.md`): a `wgmma.mma_async` mnemonic of `csrc/fsla` with a shape `m<M>n<N>k<K>` of N over 64 fails, comments excepted; its fixtures, `wgmma_width_wide.txt` (three wide steps, and one in a comment that must not fire) and `wgmma_width_narrow.txt`, are run by `//tools/lint:wgmma_width_fixtures`, the lint on the tree by `//:wgmma_width` |
| `device_discipline.py` (hard: `//:inline_ptx`, `//:launch_bounds`; ratchets `//:ratchet_index_at_entry`, `_strong_types`, `_named_tiles`, `_warp_primitives`) | the device-code disciplines of [`docs/rules/style/cuda.md`](../../rules/style/cuda.md) and the shared-memory layout rules, over `csrc/fsla`: [below](#device-discipline) |
| `stray_files.py` (hard: `//:stray_files`) | every tracked file is named by a Bazel target or listed as an exemption ([`docs/rules/structure/layout.md`](../../rules/structure/layout.md)): [below](#stray-files) |
| `line_length.py` (ratchet `//:ratchet_line_length`) | ruff's E501 at `pyproject.toml`'s `line-length`, which `//:ruff` ignores: [below](#line-length) |
| `clang-format` (root `.clang-format`) | the formatting floor, including `MaxEmptyLinesToKeep: 1` and `SeparateDefinitionBlocks: Always` — the formatter's half of the readability rule above |

<a id="primitives-census"></a>**`primitives_census.py`** is a graph test over one probe translation unit
(`tools/lint/primitives_census_probe.cu`) that calls each `common/ops.cuh` primitive from its own `__global__` kernel. The graph's
CUDA rule compiles it for the build's architectures (`BUILT_ARCHS`), and the test reads the object's SASS with the graph's
`cuobjdump -sass` and asserts an exact count of each opcode family a primitive must lower to, so a primitive that falls back to an
emulation fails the day it is written. No GPU is needed.

<a id="unit-lints"></a>
## The unit lints in the build graph

The clang-tidy profiles and the host warnings read each unit's own compile: `bazel/defs.bzl`'s `unit_lints` aspect hands
`tools/lint/unit_lints.py` the compile action's command line, and the lint's inputs are the compile's, so it reads
what the build compiled and reruns only when that compile's inputs change. The units are the library's own, and each
built architecture is its own configuration, whose generated headers are that architecture's build set. A verdict
counts a warning in the unit's own package and any compiler error, and a run that fails with no located diagnostic
is red too; a fixture's verdict must hold exactly its expected findings ([below](#fixtures)).

<a id="portable-agent-files"></a>
## The agent files are portable

`tools/lint/portable_claude.py` (gating, `docs/rules/structure/self-contained.md`) fails the gate on a change whose agent files -- everything under
`.claude/` and every `CLAUDE.md` -- name a machine's own path: a home directory, a mount, a drive. The hooks and
`CLAUDE.md` ship with the code to every clone and worktree, so they cite repo-relative paths, hooks resolve
through `$CLAUDE_PROJECT_DIR`, and a site's own locations come from the dev config or the environment
(`FSLA_SCRATCH`).

<a id="action-hooks"></a>
## The agent files: action hooks and their dispatcher

`.claude/` holds two kinds of tracked file: `settings.json` (the session-start hook) and the
action hooks, which let a rule the rules table marks `hook` refuse a tool call as it is made rather than be found in review.
`.claude/action-hooks.json` lists the hooks a call fires (`{"PreToolUse": [{"matcher": "<regex of tool names>", "command":
"<path in the checkout>"}]}`) and `.claude/hooks/` holds them; a hook reads the call's JSON on stdin and refuses by printing
a `permissionDecision` of `deny` with its reason. One generic dispatcher, `.claude/hooks/repo_hooks.py`, fires them from any
session, runs only checkouts under the dev config's `workspace.hook_roots` (a cloned stranger's manifest never runs) and
returns the first refusal; the install is [`dev.md`](dev.md#action-hooks), and a hook holds only where it is installed.
Five exist, each with its patterns and its override in its own docstring: `no_polling.py`,
`no_verify.py` (`#no-verify`), `graph_only.py` (`docs/rules/build/graph-only.md`: the toolchain is the graph's, so a toolchain or install command typed by hand is refused, and the refusal names the graph target that does the step; a `git worktree add` or `remove` typed by hand is refused the same way, naming the worktree tool, which keeps the machine's cap on live worktrees (Blake, 2026-11-27); a cargo build typed by hand (the NativeLink fork's, which builds outside Bazel) is refused naming fsla-devtools' `bazel --heavy -C <dir> -- cargo ...`, which runs it inside the build's slice, because heavy non-Bazel work ran outside the build's memory bound; `tests/unit/test_graph_only.py`) and `guidance.py`, which is advisory and never refuses: on an Edit, MultiEdit or Write of a kernel
source (`csrc/**/*.cu*`) it injects the `guidance` of each entry of `bazel/checker_guidance.json` whose
`triggers` match the edit's new text (a branch around a tensor step, a new shared store, a collective), and says nothing of an edit
that matches none; and `rules.py`, also advisory: on an Edit, MultiEdit, Write or NotebookEdit it runs fsla-devtools' `fsla_devtools.rules` hook from the pinned commit, which puts every rule and spec whose `applies-to` matches the edited path in the agent's context, once a session and agent. `portable_claude.py` gates them like every file under `.claude/` ([above](#portable-agent-files)).

<a id="graph-only"></a>
## The graph runs the toolchain: `graph_only.py`

`tools/lint/graph_only.py` (`bazel test //:graph_only`, in `//:lints`; self-test `//tools/lint:graph_only_fixtures`) is the commit
gate of `docs/rules/build/graph-only.md`. It reads every tracked `*.py`, `*.sh`, `*.bzl`, `BUILD*` and shebang script (the hooks) as syntax and fails
on a step that runs `nvcc`, `ptxas`, `cuobjdump`, `nvdisasm`, `cu++filt`, `ncu`, `nsys`, `compute-sanitizer`, `cmake`, `make`, `ninja`, a cargo build (`cargo build`,
`test`, `bench`, `check`, `clippy`, `run`, `doc`, `install`, `nextest`: the hook's list, whose route is `bazel --heavy`, a `bazel` command the lint passes), a pip or uv
install or `pytest`, or makes a temporary directory a build would stage in (`tempfile.mkdtemp`/`TemporaryDirectory` named for a build, or in a file
that runs a tool; `mktemp -d`): a Python call of `subprocess`/`os`/`asyncio` or a tool's own runner (`run`, `_run`, `sh`) whose command is
a list or shell string headed by the tool, a shell command word, a `genrule`'s `cmd`. A tool named in a comment, a docstring or a string no call runs
is text and passes. There is no baseline: `ALLOWLIST` holds one entry a call site (file, function, tool), each citing the graph rule whose action runs
it or the clause of `docs/rules/build/graph-only.md` that keeps it outside ((a) the sanitizer lane's pair, (b) what runs on a rented box), with its words quoted; an entry that matches no site fails, so the list is the sites. A new step belongs in a
graph rule; `GRAPH_OVERRIDE` is the hook's exception for a typed command, never the lint's.

<a id="ratchets"></a>
## The ratchets

`tools/lint/ratchet.py <lint>` runs a lint and compares its findings to `tools/lint/baselines/<lint>.json`. A finding is
known by its path, the first sentence of its message and a digest of the line it names, so an edit above it does not
move it. The gate fails on a finding the baseline does not hold, on a baseline entry the lint no longer finds (run
`--shrink` and commit the smaller baseline with the fix), and on a baseline holding more of an entry than HEAD's.
`--grown` makes that last comparison, every baseline at once, in the checkout; each lint's own ratchet runs over a copy
of the tree, which has no HEAD ([`build-graph.md`](../build-graph.md#checks)). A HEAD git cannot read fails it. Editing
a line that carries a finding changes its digest, so the commit that touches the line fixes the finding. A lint that
cannot run fails; it never reads as zero. `--init` records a new lint's baseline once.

A RE-KEY is the stated rename of a finding's key, for a finding whose message was reworded (the message is part of the key): `--rekey OLD NEW`
rewrites the baseline's entries whose message is OLD to NEW, their counts unchanged, and records `{"from", "to", "count"}` in the baseline's `rekeys`.

`--grown` reads HEAD's entries through the baseline's own re-keys, so a re-keyed entry is the same entry and a re-key that adds to a count is growth
(`tests/unit/test_lint_ratchet.py`); `--shrink` drops a re-key whose `to` the baseline no longer holds.

A FOLLOW is the stated move of a file and reword of a line (the line digest is part of the key): `--follow` takes each entry's line in HEAD's file, follows it through git's rename detection and a line diff to the working file, and rewrites the entry to the file and digest it now has, counts unchanged; the digests that changed are recorded in `follows`, which `--grown` reads HEAD's entries through and re-derives from git, so a hand-written follow is refused.

A finding that is not a defect is exempted the lint's own way, with its reason: vulture's whitelist
(`vulture_whitelist.py`), a `reserved:` marker for a constant parameter. "A ruling per hit" is that work: the lint cannot
tell a real finding from a false one, so a human decides each, and the decision lands as a fix or a stated exemption.

| lint | baseline (2026-09-14) | what burns it down |
|---|---|---|
| `work_codes.py` | 558; 75 (2026-11-28) | prose: the test and tool docstrings |
| `constant_parameters.py` | 134; 63 (2026-09-29) | a ruling per finding: inline the constant, or mark the parameter `reserved:` with its reason. The tests count as callers of the public surface (the names `fsla` exports), and a constructor's parameters are keyed by its class -- keyed `__init__`, they matched no call and every class shared one key, which filed 17 exercised options as dead. Callers outside the tree and positional calls are invisible, so it over-reports |
| `run_vulture.sh` | 60 | a ruling per finding: delete the dead code, or whitelist a demonstrated dynamic use (name-dispatched methods, fixtures, a library's reads) |
| `device_discipline.py` | `index_at_entry` 7, `strong_types` 1, `named_tiles` 11, `warp_primitives` 7 (2026-12-02: the carry's sites alone for the warp primitives and the stamp cursor's index reads); `inline_ptx` and `launch_bounds` are hard, at zero | each kernel's conversion to the rules: [the device-discipline lints](#device-discipline) |
| `line_length.py` | 837 (2026-12-01) | wrapping a line when its commit touches it |
| `drift_guards.py` | 0 (2026-11-28) | nothing: the table below is the inventory at 2026-09-14; the baseline is empty |
| `facts_in_template.py` | 38 over 3 rules (2026-11-28) | the rules' findings in kernels and planner headers: [the facts-in-the-template rules](#facts-in-the-template) |
| `r9_enforcement.py` | 0 (2026-11-28) | nothing: no `switch` on a runtime value stands in a device function |
| `coverage.py` | 0 (2026-09-29) | nothing: it gates the undeclared gaps (a kernel not in `tools/coverage.json`, a pointer to nothing); the owed obligations -- budgets, phase ledgers, sanitizer rows and oracle tests for the kernels that owe them -- are the backlog it prints ([`coverage.md`](coverage.md)) |
| `burst_tier.py` | 0 (2026-11-09) | `docs/guides/ilp.md`: an MMA issued outside a `//: @burst` function or a vote, sync, barrier, `while`, data `if` or `unroll 1` inside one, over every device function (a `static` or `__host__` one among them); `//: @burst-exempt <reason>` names a debt (the dense fold's and the dense readout's loops over a chunk's slots, `steps_dense`, `read_dense`, `dense_den`). It reads only a function that issues an MMA itself: a loop above a burst function that hand-rolls what `Burst` units do is a debt it cannot see, named on that kernel's page (owed with the kernel) |

<a id="device-discipline"></a>
## The device-discipline lints

`device_discipline.py <lint>` is six source lints over the device files of `csrc/fsla` (every `.cu` and `.cuh`, and every `.h`, `.hpp` or `.cpp` that uses a host/device macro such as `FSLA_CARRY_FN`: `device_files`, [`structure/layout`](../../rules/structure/layout.md#shared-headers); a host-only `.h` is not read; the fixtures `shared_header.h` and `host_only_header.h` plant one of each), each its own ratchet (baseline
`tools/lint/baselines/<lint>.json`, target `//:ratchet_<lint>`), with one fixtures target,
`//tools/lint:device_discipline_fixtures`, whose planted files are `tools/lint/fixtures/device_discipline/<lint>.cuh` (the must-fire case,
each planted line asserted) and `<lint>_ok.cuh` (the must-not-fire case). Comments and string literals are text. A kernel's
conversion to a rule removes its baseline entries in the same commit (`bazel run //tools/lint:ratchet -- <lint> --shrink`).

| lint | refuses | rule |
|---|---|---|
| `inline_ptx` | an `asm` statement outside `csrc/fsla/src/common/atoms/` | [`style/cuda`](../../rules/style/cuda.md), [`kernels/atoms`](../../rules/kernels/atoms.md) |
| `index_at_entry` | a read of `threadIdx`, `blockIdx`, `blockDim` or `gridDim` outside the body of a `__global__` function and outside the atoms | [`style/cuda`](../../rules/style/cuda.md) |
| `launch_bounds` | a `__global__` function with a body and no `__launch_bounds__`; and, in a kernel's directory that calls `registers_up` or `registers_down` (`setmaxnreg`), a `__global__` whose `__launch_bounds__` states no min-blocks argument | [`style/cuda`](../../rules/style/cuda.md) |
| `strong_types` | an alias of a bare integer named for an address, a byte count or an offset (`using SmemAddr = uint32_t`), and, in the atoms, `*_api.cuh` and `common/plan/*.h`, a parameter named `bytes`, `*_bytes`, `*_addr`, `lbo` or `sbo` of a bare integer type | [`style/cuda`](../../rules/style/cuda.md) |
| `warp_primitives` | a raw warp intrinsic (`__shfl*_sync`, `__ballot_sync`, `__any_sync`, `__all_sync`, `__match_*_sync`, `__reduce_*_sync`, `__activemask`) or a `cub::Warp*` primitive outside `common/atoms/` (`__syncwarp` is a barrier and is not counted) | [`kernels/atoms`](../../rules/kernels/atoms.md#warp-primitives) |
| `named_tiles` | a tile's pointer reinterpreted where `get<Tag>()` takes it; a pointer to a byte tile (`char`, `unsigned char`, `uint8_t`) that is later reinterpreted per role; a byte offset constant `k<Name>At` declared in a kernel's directory (a tile carved at hand offsets) | [`kernels/memory-layout`](../../rules/kernels/memory-layout.md), [`kernels/facts-in-template`](../../rules/kernels/facts-in-template.md) |

The baselines are the 2026-12-01 conformance read's findings, per kernel (the carry's blob and its `k<Name>At` constants, the
planner's `Part` and the decode ring reinterpreted at `get<Ring>()`, entmax's slot pointer, the index reads in the carry's components, the planner's and decode's, the atoms' `SmemAddr` alias); the kernel tasks that convert them remove them.
What a text lint cannot see stays review: whether an index is passed in the right form, and whether a tile's one element type is its role's.

<a id="stray-files"></a>
## The stray-file check

`stray_files.py` fails (hard: no baseline, the tree at zero; `tools/budgets/produce.json`, its last finding, is named by `tools/BUILD.bazel`'s `budgets/*.json` glob) on a tracked file that no Bazel target names and no exemption lists. A file belongs to a
target when the build files' string literals (the package's `BUILD.bazel` and every `.bzl`) hold its path, its label, a directory above it (a
test tier's `tests/oracle`), or a `glob` pattern that matches it. The exemptions are the script's own `EXEMPT` table, each with its reason
(the root's configuration, the licenses, the READMEs, `docs/`, the lint fixtures, baselines and ast-grep rules, the git hooks); an
exemption that matches no tracked file is a finding too, so the list holds nothing stale. Its fixture is the planted tree
`tools/lint/fixtures/stray_files/` (`BUILD.fixture` names a package; `app/stray_script.sh` is the stray file), run by
`//tools/lint:stray_files_fixtures`. A placeholder (`.gitkeep`, `.keep`) is a finding however a glob names it: a recursive glob names every
file under it, so the rule's own Bad (a directory kept by a `.gitkeep`) would pass; the script's self-test plants one under a glob.

<a id="line-length"></a>
## The line-length check

`//:ruff` ignores E501 because the tree carries lines past `line-length` (127). `line_length.py` runs E501 alone, and
`//:ratchet_line_length` refuses a line past the length that a change adds; the lines the tree carried are the baseline, which only
shrinks (a commit that touches such a line wraps it). Its fixture is `tools/lint/fixtures/line_length_bad.py`
(`//tools/lint:line_length_fixtures`).

<a id="clang-tidy-naming"></a>
## The naming check

`readability-identifier-naming` runs in both clang-tidy profiles with CUTLASS's form: PascalCase types and template type parameters,
snake_case functions and namespaces, `k`-prefixed constants (globals, statics, class constants, enum constants). Locals and parameters are
not checked (dimension names such as `B`, `T`, `H` are the math's). The tree carried findings when it began gating, so
`unit_lints.py`'s `BASELINED_CHECKS` compares them with `tools/lint/baselines/clang_tidy_naming_device.json` and
`clang_tidy_naming_host.json` (`unit_lint_test`'s `baseline`): a finding the baseline lacks fails, and so does an entry no longer found
(delete it with the fix, never add one); `ratchet.py --grown` holds both files to HEAD's. A finding is known by its path, message and
a digest of its source line. Its fixture is the device fixture unit (`//tools/lint:clang_tidy_device_fixtures`).

<a id="drift-guards"></a>
## The drift guards, and the inventory they exist to size

Each rule is a law that a stage ratified by DELETING something, and each is a law
because the deleted thing is cheap to put back: a template axis that "only needs one more
parameter", a second kernel body for the case the first does not fit, a `float*` view of
a page, an `if` on the depth in a host entry, a comment explaining what the code used to
be. A law that lives only in a document is re-broken by the next person who has not read
it.

Every rule is a heuristic over text and says so in its own docstring: a finding is a
question for a reviewer, never a proof. Four rules were tightened after their first
inventory was read, each with its reason in the source — an inventory nobody trusts is an
inventory nobody flips.

**Measured 2026-09-14, 20 findings over 11 rules** (`bazel run //tools/lint:drift_guards` prints each):

| rule | findings |
|---|---|
| `arm_axes` | 1 |
| `bytes_equal` | 0 (the decode batteries that held the five went with the lattice) |
| `comments_describe_the_present` | 3 |
| `device_switch_is_uniform` | 0 |
| `host_dispatch_is_arm_switch` | 0 |
| `one_admission_law` | 0 |
| `one_body_per_family` | 1 |
| `second_arm_table` | 5: test-local arm tables |
| `single_value_axis` | 0 |
| `state_float_view` | 3 |

`device_switch_is_uniform` and `r9_enforcement.py` overlap on purpose and are not the
same rule: `r9_enforcement.py` asks whether a structure branch has a trapping default and
a case-set marker, and this one asks whether it is a `uniform_switch` at all — which is
the form the constitution now requires. They find the same site from two directions,
which is the corroboration that both are connected; reconciling them into one rule waits
on the fix, so that the flip can decide which message a finding carries.

<a id="facts-in-the-template"></a>
### The facts-in-the-template rules

Three rules of their own lint, `facts_in_template.py` (ratchet target `//:ratchet_facts_in_template`, fixtures target
`//tools/lint:facts_in_template_fixtures`, baseline `tools/lint/baselines/facts_in_template.json`), enforce [`docs/rules/kernels/architecture-dependencies.md``](../../rules/kernels/architecture-dependencies.md)'s "FACTS IN THE TEMPLATE, DECISIONS IN THE
KERNEL": the card's facts reach a kernel as constants of its build, every quantity the card decides is derived from them
at compile time, and a kernel's shared memory is declared only through `SmemLayout`, whose sizes are expressions and
never numbers ([`../common/smem_layout.md`](../../rules/kernels/facts-in-template.md)). Their scope is `csrc/fsla/src/**/*.cu` and `*.cuh`
and the planner's headers `csrc/fsla/src/common/plan/*.h` (the planner is where the window and a CTA's leaves are
written, and a rule's own definition is no unexplained number either); not the host tools `plan_tool.cpp` and `arms_gen.cpp`. Comments are blanked before any
match, `//` and `/* */`. Each has its fixture pair `drift_facts_bad.cuh` / `drift_facts_ok.cuh` and its tests in
`tests/unit/test_drift_facts_rules.py`.

- `shared_memory_through_the_layout`: the token `__shared__` on a line, in any file of the scope but
  `common/smem_layout.cuh`, is a finding, one a line. It misses a declaration spelled by a macro or an alias.
- `layout_sizes_are_expressions`: in `Fixed<Tag, T, COUNT>` and `Share<Tag, T, LEAST, WEIGHT>` (the name followed by `<`,
  the arguments split at the top level of `<>`, `()`, `[]`, `{}`, across lines), a `COUNT` or `LEAST` that is a bare integer
  literal (decimal or hex, `u`/`l` suffixes) is a finding; a `WEIGHT` is a ratio and may be one; `smem_layout.cuh` is exempt
  (its `smem_proof` namespace states literals as its fixture). It misses a number behind a name, a cast or parentheses,
  and a tile through an alias.
- `card_quantities_are_derived`: a one-line `[inline] [static] constexpr <integer type> <name> = <bare integer literal>;`
  at namespace or class scope is a finding unless the comment lines directly above it contain `FIXED` in capitals and a
  reason (`//: FIXED by the format: a mask word is 32 tokens`). Scope is brace depth: each `{` is classified by the text
  since the last `;`, `{` or `}`, and a brace is a scope only when that text names `namespace`, `struct`, `class`,
  `union` or `extern "C"` and holds no parenthesis. It misses function-scope constants, literals inside expressions,
  other types (`bool`, `float`, `unsigned int`, an alias), a split declaration and several declarators on a line; a
  trailing comment does not state the reason.

Their findings on the tree are in the baseline: 0 of the first rule (the entmax forward's and the decode step's shared
memory are tiles of `SmemLayout`); 0 of the second (those tiles' counts are expressions); and 65 of the third.

<a id="gate-gaps"></a>
### The gate gaps: `gate_gaps.py`

Checks of the parts of a rule that its first check did not see, gated by `//:ratchet_gate_gaps` (fixtures `//tools/lint:gate_gaps_fixtures`,
baseline `tools/lint/baselines/gate_gaps.json`). Each rule has its failing case, planted in the script's self-test, which it must catch and stay
quiet beside its good case. The rules that read device code (`tile_carved_at_run_time`, `literal_in_comparison`, `table_by_card`) read the same device files (`device_scope`: `device_files` and the planner's headers), and their self-test plants each bad case as a macro-marked `.h` (found) and an unmarked one (not). Each is a heuristic over text and says so in its docstring.

| rule | the rule it enforces | what it refuses | baseline owner |
|---|---|---|---|
| `host_dispatch_is_arm_switch` | kernels/uniform-switch | a host `==`/`!=`, `switch` or ternary on a key field, or a ternary between two instantiations of one launch, in any file (a file that mentions `arm_switch` is read too) | T275/T307 |
| `tile_carved_at_run_time` | kernels/memory-layout, facts-in-template | a byte tile handed to a helper (`layout_of(get<Table>(), z)`) or offset by arithmetic | T275/T307 |
| `literal_in_comparison` | kernels/facts-in-template | a number of 64 or more inline in an `==`/`!=`/`<=`/`>=` or a `static_assert` naming a size or constant, unless `FIXED <why>` is stated above | T275/T307 |
| `table_by_card` | kernels/facts-in-template | a fact chosen by a comparison of the compute capability (`window_of_cc`, a Hopper fork) | T275/T307 |
| `shipped_arm_keeps_local_memory` | kernels/linting, kernels/registers | a shipped arm's declaration of `stack_memory`, `register_spill` or `local_memory_used` (the stamped and eight-warps variants are measurement-only) | T307 |
| `applies_to_reaches` | the rules' and specs' `applies-to` | a kernel's seam outside `interface/seam-refuses`, a kernel file outside every `kernels/*` spec, a `*_stamps.cuh` outside `measurement/stamps`, a window-keyed family's `arms.bzl` outside `kernels/window` | none (at zero) |

The drift guards' two rules beside them (`switch_keeps_its_layers`: the count assert, exhaustiveness, refusal and trap in `arm_switch` and `uniform_switch`;
`every_family_dispatches_through_its_set`: the seam of each declared family calls `arm_switch` over its set) are at zero.

## <a id="standards"></a>The standards lint, in detail

**`ast_grep_gate.py`** scopes `ast-grep scan --config sgconfig.yml` to `csrc/`: a bare scan defaults to the whole repo
and re-fires every rule's must-fire fixture under `tools/lint/fixtures/` as a gating error. Each rule's `message` names
its standards section and incident; `--test-fixtures` is the separate self-test that each rule still fires on its own
fixture.

**`lint_standards.py`** carries what ast-grep cannot express: the unroll discipline (§6: a dynamic-bound loop in device
code carries `#pragma unroll 1`, scoped to `__global__`/`__device__` bodies by brace counting), the torch include as a
text belt to the ast-grep rule, a CTA or grid barrier inside a declared barrier-free region (`__syncwarp` is intra-warp
and excluded), a committed doc or script wrapping a command in an external `flock` on the GPU lock path (scoped
to `docs/`, `measure/`, `tools/`, `CLAUDE.md` and `README.md`, the standards among them), the
file-reading checks
(`check_vendored_pin`, a function of the
tree's files, never of an imported `fsla`), `check_facts_reader_confined` (no file under `csrc/` outside `csrc/fsla/src/common/plan/` names
`Reader`, the planner's accessor of the facts: [`../common/plan/planner.md#the-reader`](../../specs/interface/descriptors.md)), and
`check_repo_portability` (§17): every tracked file scanned for an absolute home-directory path, a citation of an
out-of-repo journal by path, a real worktree path or a session's scratch path, with no allowlist (its own source is
excluded by name, because its patterns spell what they catch). Every finding prints its section, `file:line` and the
incident.

<a id="compile-commands"></a>**The compile database.** `bazel build //:compile_commands` makes `compile_commands.json`
under `.bazel/bin` for an editor, which the tracked `.clangd` names (`CompilationDatabase: .bazel/bin`): each unit's
clang command, as the unit lints run it, for the first built architecture, every path absolute (an unsandboxed,
uncached action: the paths are the editor's own). It is a declared opt-out of the hermetic check
(`tools/hermetic.json`, `file:bazel/private/lints.bzl`), because no hermetic form resolves in clangd (23.1.0 and
14.0.0, tested 2026-11-29): a relative `directory` resolves against clangd's own working directory, never the
database's folder, and a relative `file` then matches no source, so each entry needs the checkout's absolute path,
which a sandboxed or remote action cannot know; a `compile_flags.txt` resolves against its own folder but is one flag
set for every file, and the units mix `-x cuda --cuda-host-only` with `-x c++` and carry per-unit `-I` and `-D`.

<a id="device-profile"></a>The device profile runs clang's CUDA frontend `--cuda-host-only` on the compile's own include roots (the
toolkit's `include/cccl` among them, which nvcc's profile adds and clang does not), and a compiler error anywhere
fails it: the parse is part of the gate, which is why the
analyzer is pinned (a distro clang could not parse a torch-bearing unit and reported used parameters as unused). Both
profiles were validated against planted findings, so a clean pass is the tool running, not an inert config.

Two settings keep a unit's time on its own code. THE ANALYZER RUNS WITHOUT INLINING (`-analyzer-config ipa=none`): the
profile's one analyzer check, `deadcode.DeadStores`, reads each function's own liveness, so inlining callees adds
nothing to it -- it was ~80% of a template-heavy unit's time (a solve unit: 69 s without, 389 s with, the same
findings), and the self-test's fixture plants a dead store the check must still find. THE LINT READS ITS ONE
ARCHITECTURE'S BUILD SET: the host pass has every carried build in the image (`common/select.cuh`'s `in_image`), so a
`build_switch` would instantiate every kernel once a carried build; each architecture is the lint's own
configuration, whose generated `builds_header` (`hardware/registry.py`'s) carries that architecture's builds alone.

## Fixtures

Every lint owns a fixture pair under `tools/lint/fixtures/` (a "must fire" case and a
"must not fire" case, most often in one file). A rule that has never been shown to fire is a rule nobody knows is
connected; one that has never been shown to stay quiet is a rule nobody can afford to make gating. The self-tests are
the gate's `//tools/lint:lint_fixtures`: each Python lint's `--test-fixtures` mode, and the unit lints' fixtures
linted as units, each verdict holding exactly the fixture's expected findings.

Fixtures are EXCLUDED from every lint's normal-mode scan (`readability_spacing.py`'s
`py_files()`, `run_vulture.sh`'s `--exclude`, `drift_guards.py`'s `_walk`). The lesson —
`ast_grep_gate.py`'s own header records it, and it has since bitten three lints in this
directory — is that a fixture's deliberate violation re-triggering the real report is
exactly how a hook drifts into being silently disabled.

## Running the roster by hand

```bash
bazel test //:gate                  # the whole roster: every check the gate runs
bazel test //:lints                 # the checks over files alone

bazel test //:ratchet_work_codes    # a ratchet's gate
bazel run //tools/lint:work_codes   # the lint alone: its inventory
bazel run //tools/lint:drift_guards
bazel run //tools/lint:constant_parameters
bazel run //tools/lint:r9_enforcement
bazel test //:ratchet_vulture
```
