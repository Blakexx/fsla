# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""FSLA'S RUNNER: this tree's bench subjects as timed arms, built on central cells for the timing system, and the
executors its timing entries name (`timed`, `read_clock`; `measure/BUILD.bazel`).

`arms(cell)` takes a central carry cell (a routing, a draw and the state it binds), a central layer cell (an input, and
the routing and gain its layer is built with) or a central decode cell (one step's routing at a stated density, its
values and the state it steps from) and returns a builder for every arm this checkout runs on it, or
refuses the cell by raising, always by a FACT of the cell or the binary and never by the cell's name:
- any cell, when the binary is an iteration build (its build record's `iteration` mark: a narrowed `--//:contract`, or architectures
  other than the built set), or lacks an arm its tree declares (`arms.bzl`, as the graph generated its table): a narrowed binary
  carries a subset of the tree, and its own generated table is that subset, so the record is what refuses it;
- a cell of another kind.
`timed`, the timing entries' executor, calls it on the cell an entry names, and builds the arm its `params` name.
An arm is a subject that applies to the cell (`measure.subjects.applicable`, the cell's own facts) and whose kernel this
binary carries at the cell's shape (the carry arm the prefill launch function selects for the cell's call for `prefill`, the decode arm for
`decode_step`): its name is the subject's. Only the arm asked for is built.
Building one proves, before anything is timed, from a fact the device produces, that this binary carries the subject's
family (its stamp entry; a path or a hash cannot catch a stale binary), and refuses the arm by name when it does not.
That `fsla` and the extension loaded from inside the entry's bundle is the session's check (the bundle's `binds`).

A built arm is a `fsla_devtools.timing.Timed`: its call times one launch between two CUDA events (the canonical
instrument, `cuda_events`) and returns milliseconds; its reset is the launch's (a carried state restored, a decode
plane zeroed again), run untimed between two calls and never before the first, restoring only what a call changed.
What an arm reports is the cell's facts beside the binary's: the family stamp, the device, torch, the assembler, and
the SM clock read when the arm was built (docs/guides/measurement.md).
"""
from __future__ import annotations

import os
from functools import partial
from pathlib import Path

#: this tree -- a timing entry's bundle -- as it was imported, its links unresolved (a bundle's runfiles are links into
#: the tree that built them, and what it reads is the bundle's)
CHECKOUT = Path(os.path.abspath(__file__)).parents[1]


def timed(cell, params):
    """A TIMING ENTRY'S EXECUTOR: the arm `params["arm"]` names, on the cell; a cell this tree runs no such arm on is
    refused, naming the arms it runs there. `params["stamped"]`, true only in a perf-cell run's stamped task
    (`tools/perf_run.py`), asks for the stamped variant's binary, and refuses every other: a timing entry never sets it.
    `params["decode_eight_warps"]`, true only in the 8-against-16-warps comparison's entries, asks for decode's
    measurement-only eight-warps build (`--//:decode_eight_warps`) the same way."""
    offered = arms(cell, stamped=bool(params.get("stamped", False)),
                   decode_eight_warps=bool(params.get("decode_eight_warps", False)))
    if params["arm"] not in offered:
        raise LookupError(f"{cell.name}: this tree runs no arm {params['arm']} there; it runs {sorted(offered)}")
    return offered[params["arm"]]()


def read_clock() -> float | None:
    """THE CLOCK READER'S EXECUTOR: the SM clock as this binary reads it, which proves a locked host's clock before and
    after a session."""
    from fsla.ops import carry

    return carry.sm_clock_ghz()


def arms(data, stamped: bool = False, decode_eight_warps: bool = False) -> dict:
    """Every arm this checkout runs on a cell's data, each as a builder; raises to refuse the cell. `stamped`: the binary
    must be the stamped variant (`--//:stamped`); by default it must be the shipped build. `decode_eight_warps`: the binary
    must be decode's eight-warps build (`--//:decode_eight_warps`); by default it must not."""
    from measure.subjects import SUBJECTS, applicable

    _refuse_an_iteration_binary(stamped, decode_eight_warps)
    _refuse_a_partial_binary()
    if data.kind not in ("carry", "layer", "decode"):
        raise TypeError(f"fsla's runner takes a central carry, layer or decode cell, got a {data.kind} cell")
    out = {}
    for subject in SUBJECTS.values():
        if subject.name in applicable(data) and _kernel_carried(subject.name, data):
            out[subject.name] = partial(_build, subject.name, data)
    return out


def _declared(family: str) -> tuple:
    """The arms this tree declares for `family`: the table the graph generated from the declaration
    (`bazel/arms.bzl`'s `arm_table`), which a timing entry's bundle lays out at `build/generated` (`bazel/defs.bzl`'s
    `timing_bundle`)."""
    import importlib.util

    path = CHECKOUT / "build" / "generated" / f"{family}_arms.py"
    if not path.is_file():
        raise RuntimeError(f"{path.relative_to(CHECKOUT)} is missing: the {family} family's declared arms are the graph's "
                           "table, which a timing bundle lays out (`bazel/defs.bzl`'s `timing_bundle`)")
    spec = importlib.util.spec_from_file_location(f"_{family}_arms", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ARMS


def _declared_families() -> list[str]:
    """The families this tree declares: `ARM_FAMILIES` in `bazel/arms.bzl`, the one registry (a literal read by AST), each
    answering what the binary carries through its own op (`fsla_<family>_arms`)."""
    from tools.arm_families import arm_families

    return sorted(arm_families(CHECKOUT))


def _build_config() -> dict:
    """The binary's own build record (`fsla_cu13/_build_config.py`, written by the build); empty when this binary has none."""
    try:
        from fsla_cu13._build_config import BUILD_CONFIG
    except ImportError:
        return {}
    return BUILD_CONFIG


def _refuse_an_iteration_binary(stamped: bool, decode_eight_warps: bool) -> None:
    """A binary built under a non-default `--//:contract` (or other than the built architectures) is refused: its generated
    arm table is its own narrowed one, so the declared-against-built comparison below cannot see that it is partial. A binary
    whose record's `stamped` is not the one asked for is refused: a timing entry times the shipped build, never the stamped
    variant, and a stamped run's task never times the shipped one in its place; the same for decode's eight-warps build
    (a record from before the switch has no such field, and was none)."""
    record = _build_config()
    if not record:
        raise RuntimeError("this binary carries no build record (fsla_cu13/_build_config.py), so it cannot state that it was built "
                           "under the full contract; build the library (`bazel run //:library`)")
    if record.get("iteration", True):
        raise RuntimeError("this binary is an iteration build (its build record's `iteration` is set: a narrowed --//:contract or "
                           "other architectures than the built set), a subset of the tree; measure a build under the full contract "
                           "(`bazel run //:library`, no --//:contract)")
    if record.get("stamped", True) != stamped:
        raise RuntimeError(f"this binary is {'the stamped variant' if record.get('stamped', True) else 'the shipped build'} (its build "
                           f"record's `stamped`), and {'a stamped run' if stamped else 'a timing entry'} times "
                           f"{'the stamped variant (`--//:stamped`)' if stamped else 'the shipped build (no --//:stamped)'}")
    built = record.get("decode_eight_warps", False)
    if built != decode_eight_warps:
        wanted = "it" if decode_eight_warps else "the shipped warps"
        raise RuntimeError(f"this binary is {'' if built else 'not '}decode's eight-warps build (its build record's "
                           f"`decode_eight_warps`), and this entry times {wanted}: "
                           f"{'build with' if decode_eight_warps else 'build without'} --//:decode_eight_warps")


def _carried(family: str) -> tuple:
    """The arms THIS BINARY carries for `family`, as its own op reports them (`fsla_<family>_arms`, the op the build's arm gate asks)."""
    from fsla.ops._ext import extension

    return tuple(tuple(int(x) for x in row) for row in getattr(extension(), f"fsla_{family}_arms")())


def _refuse_a_partial_binary() -> None:
    for family in _declared_families():
        declared = {tuple(int(x) for x in row) for row in _declared(family)}
        built = {tuple(int(x) for x in arm) for arm in _carried(family)}
        if declared - built:
            raise RuntimeError(f"this binary carries the {family} arms {sorted(built)} and lacks the declared arms "
                               f"{sorted(declared - built)}: a binary that lacks arms this tree declares (a stale or "
                               "hand-assembled build) measures a subset of the tree; rebuild it (`bazel run //:library`)")


def _kernel_carried(subject: str, spec) -> bool:
    """Whether this binary carries the kernel `subject` launches at the cell's shape (the cell's own facts are
    `measure.subjects.applicable`'s)."""
    from fsla.ops import decode
    from measure.subjects import SUBJECTS

    #: the prefill's composition is not built on this line (`fsla.ops.prefill`), so the op's prefill is never offered
    #: (the carry's and the intra's own subjects are)
    if subject == "prefill":
        return False
    if SUBJECTS[subject].stamp == "fsla_decode_build_stamp":
        rows = decode.arms()
        padded = [dv for dv, _d, _g in rows if dv >= spec.dv]
        return bool(padded) and (min(padded), spec.routing.D, spec.group) in rows
    return True


def _build(name: str, spec):
    import torch
    from fsla_devtools.timing import Timed

    from fsla.ops import carry as carry_ops
    from fsla.ops._ext import extension
    from hardware import registry
    from measure.subjects import SUBJECTS

    subject = SUBJECTS[name]
    stamp = getattr(extension(), subject.stamp, None)
    if stamp is None:
        raise RuntimeError(f"this binary carries no {subject.stamp} entry, so it cannot state that it has {name}'s family")
    fx = _layer_fixture(spec) if spec.kind == "layer" else {"cell": spec}
    launch = subject.build(fx)
    BUILD_CONFIG = _build_config()
    props = torch.cuda.get_device_properties(0)

    def call() -> float:
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start.record()
        launch.call()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end)

    cell = {"cell": spec.name, "kind": spec.kind, "subject": name, "level": subject.level,
            "state": spec.state, "backing": spec.backing, "tokens": spec.tokens, "d_v": spec.dv,
            "widths": list(spec.routing.topology),
            "ptxas": BUILD_CONFIG.get("ptxas"),
            "family_stamp": int(stamp()), "device": torch.cuda.get_device_name(0),
            "sm": registry.device_arch(props.major, props.minor),
            "torch": torch.__version__, "sm_ghz_at_build": carry_ops.sm_clock_ghz()}
    return Timed(call=call, built=cell, instrument="cuda_events", reset=launch.reset,
                 outside_allocator=launch.outside_allocator)


def _layer_fixture(spec):
    from measure.cells.layer import build

    return build(spec)
