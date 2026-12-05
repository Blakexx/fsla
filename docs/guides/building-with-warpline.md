# Building a kernel with warpline

<a id="in-the-kernel"></a>A kernel's component is built in the kernel, in the form it will live in, and the kernel reports what it measures itself.
The loop is the same for every kernel: STAMP it, CHECK it statically, PRICE it from its SASS, and read its STAMPED DEVICE
RUN against its floor, then hill-climb until the run reaches the floor. <a id="warpline-owns"></a>warpline (the module `MODULE.bazel` pins) owns
the stamps, the static checkers, the run layer and the floor; this tree owns the kernel, its declarations, its budget and
the wiring. The rules are [`rules/kernels/process.md`](../rules/kernels/process.md) and
[`rules/kernels/measurement.md`](../rules/kernels/measurement.md).

## The timeline

A composed kernel is read by its TIMELINE -- each warp's instructions on its multiprocessor's clock, what each waits on
and what releases it, the roles beside one another -- stepped through like a debugger. It is warpline's trace: each
warp's stamps through the kernel's tracer, compiled in by the stamped variant alone, recorded by the kernel's `:inspect`
stamped runs and read with warpline's `path`, `window` and `rates`. A floor is quoted from warpline's floor of the
kernel's declared work ([floors](floors.md)); a per-unit bound says what no form can beat, not what a form reaches.

## 1. Stamp, behind the compile switch

The library is compiled twice from one source: the shipped build, and the STAMPED VARIANT (`--//:stamped`), warpline's
stamps compiled in where the switch is on and to nothing where it is off. The switch is the build's, never a run-time
flag, so the shipped build's SASS is the plain twin's, its clock gate refuses any clock read in it, and the stamped
variant's cost is read beside it. A stamped kernel marks every warp's launch entry and exit at fixed slots of its row; a
component's own region is further stamps in the same variant.

## 2. Check statically, in the gate

Every build of the library checks it: warpline's check runs on the linked library, both variants, each against its own
declarations ([ptxas signatures](ptxas-signatures.md)), and writes the STATIC MANIFEST of what it judged
(`//:static_manifest`, `//:static_manifest_stamped`). The gate builds them with no device: a commit that breaks a
kernel's static checks is refused there.

## 3. Price from SASS

The budget line is stated before code ([budgets](budgets.md): instructions by warpline's opcode classes, wavefronts,
the tensor floor) and then read from the build with no device: `bazel run @warpline//:cli -- manifest <binary> --text
--kernel REGEX` prints a kernel's figures, a path a line (each loop's class counts among them), and `-- held` what each
loop holds live. A count that misses its line restates the line with its cause, in the commit that reads it. The budget
line names the warpline region it is priced against: a kernel's launch span from its stamped run, a component's own
region where its stamps are.

## 4. The stamped device run, against its floor

The device runs are the kernel's measurements next to it ([floors](floors.md#a-kernels-measurements)): `bazel build
//csrc/fsla/src/<kernel>:time` times it (each call's GPU time and its kernels' windows; `:time.store` stores the time),
`bazel build //csrc/fsla/src/<kernel>:inspect` runs the shipped build profiled and the stamped variant, the call's reps back
to back, overlapped into one view, on a platform its needs route it to; `python -m warpline summary` reads a stamped launch's
record. The time is read against the kernel's FLOOR: warpline's floor of the kernel's work function at the time's clock
(`:floor`, `kernel_time_floor`).

## 5. Hill climb

The first pass follows the design and the rules; each change after it is read in the stamped run against the floor: which
stream binds, which phase idles it, which counter is outside its band. A change is kept when the run moves toward the
floor at both ends of the regime, and the climb ends at the floor.
