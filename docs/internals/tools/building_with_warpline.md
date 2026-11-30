# Building a kernel with warpline

A kernel's component is developed in one loop, the same for every kernel: STAMP it, CHECK it statically, build it into its
PART HARNESS, PRICE it from its SASS, and read its STAMPED DEVICE RUN against its floor. warpline (the module `MODULE.bazel` pins)
owns the stamps, the static checkers, the run layer and the floor; this tree owns the harness, the budget and the wiring. The rule
is KERNEL_STANDARDS [#stepped-component](../../KERNEL_STANDARDS.md#stepped-component), beside the composed kernel's
[#stepped](../../KERNEL_STANDARDS.md#stepped); the lab's mechanics are [`lab.md`](lab.md). The worked example below is the carry's
folds: the part harness `measure/lab/experiments/carry_fold.cu` ([`docs/lab/carry_fold.md`](../../lab/carry_fold.md)) over the
library's `carry/carry_fold.cuh` ([`../carry/carry_fold.md`](../carry/carry_fold.md)).

## <a id="stamp"></a>1. Stamp, behind the compile switch

The component's CTA is compiled twice from one source: plain, and STAMPED, warpline's stamps (`warpline/stamp.cuh`, through the
lab's `lab::Trace<TRACE>`) compiled in where the switch is on and compiled out, to nothing, where it is off. The switch is a
template parameter of the harness's kernel, never a run-time flag, so the plain twin's SASS is the shipped form's and the stamped
twin's cost is read beside it.

The fold: `carry_fold::timed<LOG, TRACE>` runs the library's CTA through the carry's stamped CTA, `measure/lab/carry_stamps.cuh`'s
`carry_stamps::cta<Bt, TRACE>`, which marks every warp's launch entry and exit (the sites `entry` and `exit`) around
`fsla::carry::detail::carry_cta` and, plain, clocks the same span with `lab::WarpSpan`. Each mark's row is bound where it is made,
from an opaque thread index, so no stamp's register crosses a role's body: held, the facts spill the supply's 64 registers. The
experiment states that it traces (`Bench::traces()`), and its stamped row writes a warpline record through `carry_stamps::trace`
(`Bench::trace`: the roles a warp, CTA 0 and the middle one stamped).

## <a id="check"></a>2. Check statically, in the gate

Building the harness checks it: `bazel build //measure/lab:carry_fold` compiles it for sm_90a, the graph's disassemblers read each
unit once (`tools/lab_facts.py`), and each unit's check (`tools/lab_check.py`, the target's validation) runs WARPLINE'S STATIC
CHECKERS over its kernels -- every rule the experiment is held to and the toolkit's notices against the ledger, judged against what
the experiment declares (`b.expect`: the fold's `HGMMA`, no local memory, `BSSY` at most 104, `LOOP_CONVERGENCE` at most 190) --
and writes the unit's STATIC MANIFEST, warpline's `warpline-manifest/1` of what it judged: every kernel's figures (instructions,
registers, stack, shared bytes, barriers, steps, each loop's) and every rule's count and sites (`<name>.sm_90a.manifest.json`,
the output group `manifest`: `bazel build //measure/lab:carry_fold --output_groups=manifest`). The gate builds every
experiment's checks and manifests (`//measure/lab:checked`), no device needed: a commit that breaks a harness's static checks is
refused there.

## <a id="harness"></a>3. The part harness

A part harness is an experiment that compiles a kernel's own library header -- one outside `common/`, directly or through the
lab's headers (`tools/lab.py`'s `components`) -- and drives the real device functions on real inputs, its outputs checked against
a host reference (`Bench::check`, KERNEL_STANDARDS 29.8). Its row's record keeps the build's static manifests as parts
(`static/<file>`), and REFUSES a part harness whose manifests hold none of its kernels (`tools/lab.py`'s `unmanifested`, held by
`tests/unit/test_lab_stepped.py`), as it refuses a composed kernel's row with no traced row (`untraced`).

The fold's harness runs the composed CTA at depth 2 on a plan the host writes: three plans checked over 4 windows each (the design
plan, a fold tile of 16 x 16, a box of 2 x 256), the readout's tracer copying each window's image so the host compares it with the
oracle's state as of the window's start; then the design plan over 256 windows, plain and stamped.

## <a id="price"></a>4. Price from SASS

The budget line is stated before code (KERNEL_STANDARDS 19, 29: instructions by warpline's opcode classes, wavefronts, the
tensor floor) and then priced from the harness's build, with no device: `bazel run //measure/lab:carry_fold.lab -- ledger --static
--arch sm_90a` gives each kernel's instructions as compiled by role, innermost loop and phase, `-- steps --arch sm_90a` the step
loops' port and work, and `-- waits --arch sm_90a` each wait's candidates to precede it ([`lab.md`](lab.md#steps)). A price that
misses its line restates the line with its cause, in the commit that reads it ([`budgets.md`](budgets.md#prices)). The budget
line NAMES THE WARPLINE REGION it is priced against: the part harness's stamped row and the span it reads -- for the carry's roles,
the launch's span from every warp's entry to its exit, a window the span over the call's windows (the readout's line,
[`../carry/carry_read.md`](../carry/carry_read.md)).

The fold's line ([`../carry/carry_fold.md`](../carry/carry_fold.md#budget)): an issue about 71 warp instructions stated, about 85
priced from its SASS with one share block a tile and 92 with two, the line restated at about 85 with its causes; a publish 195 to
199 against about 200.

## <a id="run"></a>5. The stamped device run, against its floor

The device row is the stamped twin's run: `bazel build //measure/lab:carry_fold.store` measures the row on a platform its needs
route it to (`warpline run --stamps`: the runner hands the binary its records' directory, and every traced row's record is
checked by warpline before it is kept, [`lab.md`](lab.md#warpline-run)), and `bazel run //tools:lab -- trace carry_fold` reads it:
each CTA's launch line from the warps' entries and exits, the stamped window beside its plain twin's (the stamps' own cost). The
row is read against the component's FLOOR BAND: warpline's floor (`warpline.floor`, [`floor.md`](floor.md)) of the kernel's work
function over the region its budget line names. NOT BUILT: a part harness's floor band -- the carry's work function
(`measure/floors/carry_model`) prices the op, not a part harness's window -- and no H100 row of the fold's harness exists
([`docs/lab/carry_fold.md`](../../lab/carry_fold.md)).
