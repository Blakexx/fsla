# Building a kernel with warpline

A kernel's component is built IN THE KERNEL, in the form it will live in (KERNEL_STANDARDS [#s19](../../KERNEL_STANDARDS.md#s19):
skeleton first, one component at a time), and the kernel reports what it measures itself: no experiment implements a component
(KERNEL_STANDARDS [#s26](../../KERNEL_STANDARDS.md#s26) item 2). The loop is the same for every kernel: STAMP it, CHECK it
statically, PRICE it from its SASS, and read its STAMPED DEVICE RUN against its floor. warpline (the module `MODULE.bazel` pins)
owns the stamps, the static checkers, the run layer and the floor; this tree owns the kernel, its declarations, its budget and
the wiring. The rule is KERNEL_STANDARDS [#stepped-component](../../KERNEL_STANDARDS.md#stepped-component), beside the
composed kernel's [#stepped](../../KERNEL_STANDARDS.md#stepped).

## <a id="stamp"></a>1. Stamp, behind the compile switch

The library is compiled twice from one source: the shipped build, and the STAMPED VARIANT (`--//:stamped`,
[`../common/trace.md`](../common/trace.md#the-stamped-variant)), warpline's stamps compiled in where the switch is on and to
nothing where it is off. The switch is the build's, never a run-time flag, so the shipped build's SASS is the plain twin's, its
clock gate refuses any clock read in it, and the stamped variant's cost is read beside it. A stamped kernel marks every warp's
launch entry and exit at fixed slots of its row ([`../common/trace.md`](../common/trace.md#edges)); a component's own region is
further stamps in the same variant. NOT BUILT: any kernel's stamps of a component's region: the stamped kernels carry their launch
edges alone.

## <a id="check"></a>2. Check statically, in the gate

Every build of the library checks it: warpline's check runs on the linked library, both variants, each against its own
declarations ([`sass_gate.md`](sass_gate.md), [`sass_gate.md#declarations`](sass_gate.md#declarations)): every rule the kernels
are held to and the toolkit's notices against the ledger, and the STATIC MANIFEST of what it judged, warpline's
`warpline-manifest/1`: every kernel's figures (instructions, registers, stack, shared bytes, barriers, steps, each loop's class
counts) and every rule's count and sites (`//:static_manifest`, `//:static_manifest_stamped`). The gate builds them, no device
needed: a commit that breaks a kernel's static checks is refused there.

## <a id="price"></a>3. Price from SASS

The budget line is stated before code (KERNEL_STANDARDS 19, 29: instructions by warpline's opcode classes, wavefronts, the
tensor floor) and then priced from the build, with no device: `bazel run @warpline//:cli -- manifest <binary> --text --kernel
REGEX` prints a kernel's figures, a path a line (each loop's class counts among them), and `-- held` what each loop holds live. A
price that misses its line restates the line with its cause, in the commit that reads it ([`budgets.md`](budgets.md#prices)). The
budget line NAMES THE WARPLINE REGION it is priced against: today a kernel's launch span from its stamped run, a component's own
region where its stamps are built.

## <a id="run"></a>4. The stamped device run, against its floor

The device row is the kernel's PERF-CELL ROW ([`floor.md`](floor.md#the-runs)): `bazel build //measure/floors:<row>.perf_run.store`
measures the shipped build profiled, its plain twin's times and the stamped variant's run (`warpline run --stamps`) on a platform
its needs route it to and stores them; `python -m warpline summary` reads a stamped launch's record. The row is read against the
kernel's FLOOR BAND: warpline's floor (`warpline.floor`, [`floor.md`](floor.md)) of the kernel's work function over the region its
budget line names (`kernel_floor`). The carry's op is BUILT, NOT RUN: its perf-cell row (`carry`) is written for a GPU session,
and its work function (`measure/floors/carry_model`) prices the op, not a component's region; the components' stamps and their
floor bands are owed with the op's floor gate.
