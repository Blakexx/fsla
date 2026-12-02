# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE SEAM TO WARPLINE: warpline's checker (`warpline.checker`) as this tree's tools call it, in one place, so the model, the
rules and the readers are loaded once and one way. warpline reads and checks the SASS and the profiler's exports; what is
fsla's is which code is which phase (`tools/region_ledger.py`'s attribution) and the budgets. The production SASS gate is
warpline's own check in the graph (bazel/private/extension.bzl's `_sass_gate`); the judgment here is the one it makes, the
manifest of the kernels compared with the declarations (`warpline.declare.compare`), on the same notice ledger and the same
notes (`bazel/checker_guidance.json`).

    checker()                       the checker's modules, imported from the directory `dev_config.warpline_python()` names, or
    the
                                    one the graph hands in (`FSLA_WARPLINE_PYTHON`)
    cubin(so, member, arch)         the one image of a built extension the device ran, from warpline's cubin cache in the dev
    config's
                                    scratch, on the graph's toolkit (`runner.cubin`)
    kernel_of(cubin, kernel)        the checker's model of the one function `kernel` names, its registers by the life ranges
    frames(listing, kernel, where)  SASS offset -> the inline frame chain of the one function `kernel` names
    (`readers.inline_frames`) source_page(path)               a SourceCounters dump's source page (`ncu.source_rows`), past the
    profiler's own lines device_arch()                   the running device's architecture as a cubin names it PERMIT
    the allowance of a permit: a signature a probe keeps on purpose, whatever its count

-- see docs/guides/ptxas-signatures.md"""
from __future__ import annotations

import functools
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace


def _dev_config():
    """The dev config, loaded where a lookup needs it: an action handed the directory (`FSLA_WARPLINE_PYTHON`) needs none."""
    import dev_config

    return dev_config


@functools.cache
def checker() -> SimpleNamespace:
    """warpline's checker modules, imported where first needed: the package's directory is handed in (a `checker_run` target
    such as `bazel run //tools:life_ranges`, a test tier)."""
    root = os.environ.get("FSLA_WARPLINE_PYTHON") or _dev_config().warpline_python()
    if root is None:
        raise SystemExit("the checker is warpline's, which the graph hands the tool: bazel run //tools:<tool> -- ...")
    if root not in sys.path:
        sys.path.insert(0, root)
    from warpline import checkers, declare
    from warpline import manifest as formats
    from warpline.checker import flow, manifest, model, ncu, readers, rules, runner
    from warpline.checker import notices as ledgers
    from warpline.checker.rules import _steps as steps

    return SimpleNamespace(
        checkers=checkers,
        declare=declare,
        formats=formats,
        flow=flow,
        manifest=manifest,
        model=model,
        ncu=ncu,
        readers=readers,
        rules=rules,
        runner=runner,
        ledgers=ledgers,
        steps=steps,
        root=Path(root),
    )


def cubin(so: Path, member: str, arch: str) -> Path:
    """The one cubin of the built extension `so` whose name holds `member` and `arch` (`runner.cubin`: a fat binary holds an
    image an architecture, and a launch is attributed to the image the device ran), extracted once a build into the dev
    config's scratch, by the graph's toolkit."""
    return checker().runner.cubin(Path(so), _dev_config().scratch("cubins"), member, arch, _dev_config().cuda_home())


def one_kernel(names: list[str], kernel: str | None, where: str) -> str:
    """The one name of `names` matching the regex `kernel` -- or the only name, with none given; refuses otherwise, so a reader
    never merges two functions' offsets (they restart in every function)."""
    found = [n for n in names if kernel is None or re.search(kernel, n)]
    if len(found) != 1:
        raise SystemExit(f"{where}: {len(found)} functions match {kernel!r} among {names}; name one (`--kernel`)")
    return found[0]


def kernel_of(cubin_path: Path, kernel: str | None):
    """The checker's model of the one function of `cubin_path` the regex `kernel` names (over the mangled names), its registers
    the life-range listing's (`runner.kernels_of(..., life=True)`), on the graph's toolkit."""
    found = checker().runner.kernels_of(str(cubin_path), toolkit=_dev_config().cuda_home(), life=True)
    return found[one_kernel(list(found), kernel, Path(cubin_path).name)]


def inline_listing(cubin_path: Path) -> str:
    """`nvdisasm --print-line-info-inline` of a cubin, by the graph's toolkit (`runner.inline_listing`)."""
    return checker().runner.inline_listing(Path(cubin_path), _dev_config().cuda_home())


def frames(listing: str, kernel: str | None, where: str = "the listing") -> dict[int, list[tuple[str, int]]]:
    """SASS offset -> the inline frame chain at that instruction, innermost first, as (file name, line), of the one function of
    a listing with inline frames the regex `kernel` names (`readers.inline_frames`; `one_kernel`): the path cut to the file's
    name, which is how an attribution names a source."""
    by_function = checker().readers.inline_frames(listing)
    name = one_kernel(list(by_function), kernel, where)
    return {at: [(f.rsplit("/", 1)[-1], line) for f, line in chain] for at, chain in by_function[name].items()}


def source_page(path: Path):
    """The source page of a SourceCounters dump (`ncu --section SourceCounters --page source --print-source sass --csv`, of ONE
    launch) as the checker reads it (`ncu.source_rows`): from its `Kernel Name` line, its header and its instruction rows, so
    the profiler's own lines printed into the dump (`==PROF==`) are not the page."""
    lines = Path(path).read_text().splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith('"Kernel Name"')), None)
    if start is None:
        raise SystemExit(f"{path} is no SourceCounters dump: no `Kernel Name` line")
    return checker().ncu.source_rows(
        "\n".join(line for i, line in enumerate(lines[start:]) if i < 2 or line.startswith('"0x'))
    )


def device_arch() -> str:
    """The running device's architecture as a cubin names it (`sm_90a`): what a launch profiled on this card ran."""
    import torch

    sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
    from hardware import registry

    return registry.device_arch(*torch.cuda.get_device_capability())


#: what a declaration of a PERMIT allows: the signature a probe means to keep, whatever its count (no bound)
PERMIT = 10**9

