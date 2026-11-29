# `common/trace.h`, `common/trace.cuh` — the stamped variant

Mirrors `csrc/fsla/src/common/trace.h` (the host half) and `csrc/fsla/src/common/trace.cuh` (the device half).

The library kernels carry warpline's stamps in one build only. Blake, 2026-11-29: "i thought they are supposed to generally eb
controlled by a compile flag so in actual prod they arent used". The shipped build carries none, and its clock gate refuses
any clock read but the clock instrument's. The STAMPED VARIANT, `--//:stamped`, compiles in each library kernel's launch edges.
It is for measurement alone: a perf-cell run's stamped task ([`tools/perf_run.py`](../../../tools/perf_run.py)), timed beside
the shipped build in the same session, the floor gate's time figure (`launch/grid_ns`,
[floor.md](../tools/floor.md#the-runs)).

<a id="switch"></a>**The switch is the build's, never a run-time branch** (warpline's guide, section 2: a stamp behind a
run-time branch costs 22-25 cycles a site). `//:stamped` is a bool flag. `//csrc/fsla:trace_switch` turns it into the define
`FSLA_STAMPED`, 1 or 0, which every unit compiles with: the include root `//csrc/fsla:headers` depends on it, so the kernels'
units, the registration unit and the lab's experiments all read the same define. `trace.h` refuses a unit that has none.
`kStamped` is the switch as a constant. Each device function and the per-unit rows pointer sit under `#if FSLA_STAMPED`, so the
shipped build compiles them to nothing. That build's SASS was compared with the base commit's, entry by entry
(`//tools:sass_bodies --compare`): 115 bodies identical, the source stamp moved.

<a id="the-stamped-variant"></a>**The stamped variant as a target.** `bazel build //:library --//:stamped` builds it in place
of the shipped one. `//:library_stamped` (`bazel/private/contract.bzl`'s `stamped_library`) builds it beside the shipped one
through a transition. Its files are laid out as the plugin's package (`library_stamped/fsla_cu13/`), so a process can import it
in place of the shipped build. Its build record says `stamped: True`. `tools/wheels.py` refuses to ship such a build, and
`measure/provider.py` refuses it for a timing entry. A stamped task asks for it (`timed(cell, {"stamped": True})`), and the
provider refuses a shipped binary there. Warpline's SASS gate does not run on the stamped variant: its declarations are the
shipped kernels', its manifests the shipped build's, and what the stamps cost is the twin's to judge. The clock gate runs on
both variants.

<a id="rows"></a>**A row a warp.** Every warp of a 1-D CTA has one row of `kCap` (4) entries at fixed slots: the begin mark in
slots 0 and 1, the end mark in slots 2 and 3. A mark is warpline's stamp followed by its tie, the timer's reading. The host binds
the run's buffer (`bind_rows`, the op `fsla_trace_bind`: a zeroed CUDA int32 `[rows, 8]` tensor). Each stamped launch site calls
`trace::bind(stream, "<kernel>", grid, threads)` right before its launch. That takes the launch's `blocks * warps` rows from the
buffer (`take`, which refuses when no buffer is bound or the buffer is full) and puts their base, on the launch's stream, in the
unit's `__constant__` pointer `unit_rows`. Each unit has its own copy of that pointer, in an anonymous namespace. A warp's row is
`(cta * warps + warp) * kCap`, all 32-bit. The host records each launch (`launches`, the op `fsla_trace_launches`: one line per
launch, `kernel first blocks warps`), so several launches of one call keep separate rows.

<a id="edges"></a>**The edges.** `trace::edge<warpline::kLaunchBegin>()` is the kernel's first statement, and
`trace::edge<warpline::kLaunchEnd>()` follows its last: one `warpline::mark_if` by each warp's first lane, a predicated store, no
branch. The stamped kernels are decode's step (`decode_step_kernel`), the producer's four solves (`factor_forward_kernel`,
`factor_backward_kernel`, `softmax_forward_kernel`, `softmax_backward_kernel`) and the mask-preparation pass
(`mask_prepare_kernel`). The two backward solves first return the warps their word has no tokens for
(`if (logical >= WORD_TOKENS) return;`), and their begin comes after that return. A warp that leaves at its entry stamps nothing
and is no lane of the record. An end stamped on that exit path made the assembler spill 12 to 148 bytes in three backward arms
of the stamped build (sm_90a, ptxas 13.5); with the begin after the return, the stamped build spills nothing. The CTA's span is
then its working warps' span.

<a id="ops"></a>**The ops.** These ops are registered in the stamped variant alone, so the shipped build has none:
`fsla_trace_bind(Tensor(a!) rows)`, `fsla_trace_launches() -> str` and
`fsla_trace_write(Tensor rows, int launch, str name, float plain, float recorded) -> bool`
([fsla_api.md](../fsla_api.md)).

<a id="record"></a>**A launch's record** is written by warpline's host writer (the `Record` of warpline's `host.hpp`), never by fsla's
own code. `write_record` takes the bound buffer's host copy and writes one launch:
- each warp that stamped is one lane, `cta<b>/warp<w>` in role `warp`, with as many entries as it stamped (fixed slots, no
  cursor: warpline's guide, section 11);
- a CTA with no stamped warp is refused, because those rows are not this launch's;
- `variant` is `stamped`, and `source.kernel` is the launch's kernel;
- `twin(plain, recorded)` holds the plain kernel's and the stamped kernel's device times, measured in the same session (the
  medians of `perf_run`'s `time`, in nanoseconds: one unit on both sides);
- the record goes into the run `warpline run --stamps` started (`write_to_run`, `<name>.record.json`).

warpline reads the twin: `merge` flags a run whose recorded/plain exceeds its bound, and `summary` over several records prints
it. fsla compares nothing.

<a id="the-clock-gate"></a>**The clock gate** (`bazel/clock_gate.py`, `bazel/private/extension.bzl`'s `_clock_gate`, run on every
build of the library) reads the linked library's SASS (`cuobjdump -sass`). A read is an instruction that names `SR_CLOCKLO`,
`SR_CLOCKHI`, `SR_GLOBALTIMERLO` or `SR_GLOBALTIMERHI`. In the shipped build, no function reads a clock except the clock
instrument (`CLOCK_KERNELS`: `sm_clock_kernel`, which `sm_clock_ghz` serves). In the stamped variant, every function of each
stamped kernel (`STAMPED_KERNELS`) reads both the cycle counter and the timer, every stamped kernel is present, and no other
function reads a clock except the instrument. A refusal fails the library's build. `tests/unit/test_lab_stamped_variant.py`
holds:
- the verdicts on listings it writes;
- that the gate's list is the source's kernels that stamp their edges and bind their rows.
