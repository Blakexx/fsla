# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE LIBRARY HEADERS AN EXPERIMENT COMPILES, and which of them make it a component's part harness (KERNEL_STANDARDS #stepped-component):
the one include walk, which `tools/lab.py` (the lab's driver, which refuses a part harness's row without its static manifest) and
`tools/lint/lab_consumed.py` (the gate that refuses a part harness outside its debt) both read. It imports nothing of the lab, so the lint runs on the
graph's plain environment."""
from __future__ import annotations

import re
from pathlib import Path

#: the library's shared primitives (KERNEL_STANDARDS section 32.6, `common/atoms/*.cuh` and `common/*.cuh`): a header under it is no
#: kernel's component
COMMON = "common/"
_INCLUDE = re.compile(r'^\s*#include\s+"([^"]+\.cuh)"', re.M)


def library_headers(source: str, library: Path, lab_headers: Path) -> list[str]:
    """The library headers (under `library`) an experiment's `source` compiles, in the order first included: its own includes of
    the library and those of the lab's headers (under `lab_headers`) it includes, followed (`carry_harness.cuh` includes the
    carry's CTA)."""
    out: list[str] = []
    seen: set[str] = set()

    def walk(text: str) -> None:
        for inc in _INCLUDE.findall(text):
            if inc in seen:
                continue
            seen.add(inc)
            if (library / inc).is_file():
                out.append(inc)
            elif (lab_headers / inc).is_file():
                walk((lab_headers / inc).read_text())

    walk(source)
    return out


def components(source: str, library: Path, lab_headers: Path) -> list[str]:
    """The library headers of a kernel's own (outside `common/`, the shared primitives) an experiment's source compiles, which make
    it a component's PART HARNESS (KERNEL_STANDARDS section 19 and #stepped-component)."""
    return [inc for inc in library_headers(source, library, lab_headers) if not inc.startswith(COMMON)]
