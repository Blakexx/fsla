# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""ONE VARIANT OF A KERNEL'S `:inspect` (`measure/kernel_inspect.py`, docs/guides/floors.md#a-kernels-measurements): the
kernel's timing subject built on its cell as the timing entry builds it (`measure.provider.timed`), called once outside the
profiler's region and once inside it (`cudaProfilerStart`/`Stop`, the region `warpline run --profile` captures). The stamped
variant runs on the stamped library (`--library`, put first on the import path): its rows bound before its first launch, and
after the call each launch's record written where `warpline run --stamps` reads it (`fsla_trace_write`).

    inspect_task.py ARM CELL [--library DIR] [--stamped]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

#: a warp's row: warpline's head and the entries its kernel declares (`common/stamp_rows.cuh`'s `entries_for`)
ROW_HEAD = 16
#: the scratch rows a stamped build's first launch is bound to, before its call's own are sized
SCRATCH_ROWS = 1 << 25


def _rows(n: int):
    import torch

    return torch.zeros((n, 2), dtype=torch.int32, device="cuda")


def _launches() -> list[list[str]]:
    import torch

    return [line.split() for line in torch.ops.fsla.fsla_trace_launches().splitlines()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("arm")
    ap.add_argument("cell")
    ap.add_argument("--library", type=Path, help="the library directory put first on the import path (the stamped build's)")
    ap.add_argument("--stamped", action="store_true", help="the stamped variant: rows bound, each launch's record written")
    a = ap.parse_args()
    if a.library:
        sys.path.insert(0, str(a.library.absolute()))
    import torch
    from fsla_devtools.cells import build, central

    from fsla.ops._ext import extension
    from measure.provider import timed

    held = []
    if a.stamped:
        extension()  # loading the extension registers `torch.ops.fsla`: the build's first launch is bound before it runs
        held.append(_rows(SCRATCH_ROWS))
        torch.ops.fsla.fsla_trace_bind(held[-1])
    entry = timed(build(central().cell(a.cell)), {"arm": a.arm, "stamped": a.stamped})
    entry.call()
    rows = None
    if a.stamped:
        rows = _rows(sum(int(blocks) * int(warps) * (ROW_HEAD + int(cap)) for _, _, blocks, warps, cap in _launches()))
        torch.ops.fsla.fsla_trace_bind(rows)
    if entry.reset:
        entry.reset()
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    entry.call()
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()
    if a.stamped:
        host = rows.cpu()
        for i, _ in enumerate(_launches()):
            if not torch.ops.fsla.fsla_trace_write(host, i, f"launch{i}", 0.0, 0.0):
                raise SystemExit("inspect: the stamped call wrote no record: it runs under `warpline run --stamps`")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
