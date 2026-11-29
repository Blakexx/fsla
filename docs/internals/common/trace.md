# `common/trace.h`, `common/trace.cuh` — the stamped variant

Mirrors `csrc/fsla/src/common/trace.h` (the host half) and `csrc/fsla/src/common/trace.cuh` (the device half).

The library kernels carry warpline's stamps in one build only. Blake, 2026-11-29: "i thought they are supposed to generally eb
controlled by a compile flag so in actual prod they arent used". The shipped build carries none, and its clock gate refuses
any clock read but the clock instrument's. The STAMPED VARIANT, `--//:stamped`, compiles in each library kernel's launch edges.
It is for measurement alone: a perf-cell run's stamped task ([`tools/perf_run.py`](../../../tools/perf_run.py)), timed beside
the shipped build in the same session, which gives the floor gate's time figure (`launch/grid_ns`,
[floor.md](../tools/floor.md#the-runs)).

<a id="switch"></a>**Why a compile-time switch.** A stamp switched off by a run-time branch costs more than the stamp itself.
The lab measured 22.1 to 25.0 cycles a site behind a branch never taken, against 1.0 to 17.0 for the stamp
([`docs/lab/stamp_cost.md`](../../lab/stamp_cost.md)). So the switch is the build's: `//:stamped`, a bool flag, which
`//csrc/fsla:trace_switch` turns into the define `FSLA_STAMPED`, 1 or 0. Every unit compiles with that define, because the
include root `//csrc/fsla:headers` depends on the switch, and `trace.h` refuses a unit that has none. Each device function
and the rows pointer are under `#if FSLA_STAMPED`, so the shipped build has none of them. Its SASS was compared with the base
commit's, entry by entry (`//tools:sass_bodies --compare`): 115 bodies identical, the source stamp moved.

<a id="the-stamped-variant"></a>**The stamped variant as a target.** `bazel build //:library --//:stamped` builds it in place
of the shipped one. `//:library_stamped` (`bazel/private/contract.bzl`'s `stamped_library`) builds it beside the shipped one,
through a transition, laid out as the plugin's package so a process can import it in place of the shipped build. Its build
record says `stamped: True`. Wheels refuse it (`tools/wheels.py`), and so does a timing entry (`measure/provider.py`). A
stamped task asks for it (`timed(cell, {"stamped": True})`) and refuses a shipped binary.

<a id="the-sass-gate"></a>**Each variant is gated against its own declarations.** Closed-world rule 2 (no PTX image), the
clock gate and warpline's check run on every build of either variant (Blake, 2026-11-29: the stamped build gets its own SASS
declarations). The stamped variant's counts are not the shipped kernels'. The asm stamp is a compiler fence, so the
compiler cannot share a 64-bit address multiply computed on one side of it with the other side. Built at this commit
(sm_90a, ptxas 13.5), the entmax arms' own `expansion_wide_integer` findings rise by 1 to 5 an arm, in 22 of their 48 arms,
and one `factor_backward` arm loses its one `expansion_float_sqrt`. Decode's step is unchanged. Those counts are declared once, in the producer family's
`_STAMPED_EXPANSIONS` (`csrc/fsla/src/entmax/arms.bzl`), as `stamped_declarations`. An arm family's declarations rule
(`bazel/arms.bzl`'s `arm_declarations`) puts each one in place of the shipped declaration of the same rule, arms and
architecture, and only under `--//:stamped` (an `allow` of 0 declares neither). What the stamps cost the kernel's time is its twin's to show.

<a id="rows"></a>**A row a warp, at fixed slots.** Every warp of a 1-D CTA has one row of `kCap` (4) entries: the begin mark
in slots 0 and 1, the end mark in slots 2 and 3. A mark is a stamp and its tie, the timer's reading. The slots are fixed, so
the stamp holds no cursor register, which would live across the kernel's body. A warp's row follows from its CTA and warp
index, so the kernel takes no new parameter. The base of the rows is a `__constant__` pointer each unit holds, set on the
launch's stream just before it (`trace::bind`). So the shipped kernels' signatures and parameters are unchanged. The host
takes each launch's rows from the bound buffer and keeps the list of launches, so the launches of one call keep separate rows
(`take`, `launches`).

<a id="edges"></a>**The edges.** `trace::edge<warpline::kLaunchBegin>()` is the kernel's first statement and
`trace::edge<warpline::kLaunchEnd>()` follows its last. Each is one `warpline::mark_if` by the warp's first lane: a predicated
store, no branch. The stamped kernels are:
- decode's step (`decode_step_kernel`);
- the producer's four solves (`factor_forward_kernel`, `factor_backward_kernel`, `softmax_forward_kernel`,
  `softmax_backward_kernel`);
- the carry's planning launch (`carry_plan_kernel`).

Every library kernel lands with them or an exemption with its reason: `tools/coverage.json`'s `stamps` obligation, never owed,
whose checker reads each kernel's two edges and its bind in its source and its place in the clock gate's `STAMPED_KERNELS`
([coverage.md](../tools/coverage.md#warpline-setup)).

The two backward solves first return the warps their word has no tokens for (`if (logical >= WORD_TOKENS) return;`). In
those two kernels the begin stamp comes after that return, so a warp that leaves at its entry stamps nothing and is no lane
of the record. An end stamp on that exit path made the assembler spill 12 to 148 bytes in three backward arms; with the begin
after the return, the stamped build spills nothing. A CTA's span is its working warps' span.

<a id="ops"></a>**The ops**, registered in the stamped variant alone: `fsla_trace_bind(Tensor(a!) rows)`,
`fsla_trace_launches() -> str` and `fsla_trace_write(Tensor rows, int launch, str name, float plain, float recorded) -> bool`
([fsla_api.md](../fsla_api.md)).

<a id="record"></a>**A launch's record.** The record is written by warpline's host writer (the `Record` of warpline's
`host.hpp`), so this tree carries no second writer of warpline's format. One lane is one warp that stamped. A CTA with no
stamped warp is refused: those rows are not this launch's. Its `twin` is the plain kernel's and the stamped kernel's device
times, measured in the same session (the medians `perf_run`'s `times` gives, in nanoseconds: one unit on both sides). warpline
reads the twin (`merge` flags one over its bound). fsla compares nothing.

<a id="the-clock-gate"></a>**The clock gate** (`bazel/clock_gate.py`, `bazel/private/extension.bzl`'s `_clock_gate`) reads the
linked library's SASS for any instruction that names the cycle counter or the global timer (`SR_CLOCKLO`, `SR_CLOCKHI`,
`SR_GLOBALTIMERLO`, `SR_GLOBALTIMERHI`).
- In the shipped build, nothing reads them but the clock instrument (`CLOCK_KERNELS`: `sm_clock_kernel`, which
  `sm_clock_ghz` serves). A read anywhere else is a stamp that leaked into the shipped build.
- In the stamped variant, every function of each stamped kernel (`STAMPED_KERNELS`) reads both, every stamped kernel is
  present, and nothing else reads them but the instrument. A stamped kernel the switch did not reach is refused.

`tests/unit/test_lab_stamped_variant.py` holds the verdicts on listings it writes, and that the gate's list is the source's
kernels that stamp their edges and bind their rows. A stamped run's records are a perf-cell row's sample's parts
(`stamped/records/launch<i>.record.json`), read by `bazel run //tools:lab -- trace <row>.perf_run`
([floor.md](../tools/floor.md#the-runs)).
