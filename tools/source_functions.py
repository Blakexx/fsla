# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""A KERNEL SOURCE'S FUNCTIONS: each line's enclosing definition (a `__device__` / `__host__` / `constexpr` function, a
`__global__` kernel, a `struct` and its methods), read from the source text, and the inline-chain helpers that name the
function an instruction belongs to. `tools/life_ranges.py` attributes its register life ranges by them. A profile's samples
are grouped by warpline (`warpline regions`, a kernel's `warpline-regions/1` file:
docs/guides/floors.md#a-kernels-measurements), not here.
"""
from __future__ import annotations

import re

#: A DEFINITION's first line, by kind: a function at column 0 (any qualifiers, any return type: a `__host__ __device__
#: constexpr` helper missed here books its lines to the definition before it), a kernel, a struct at any depth, and a
#: struct's method two spaces deeper than its struct (`__device__` required, `static` and the other qualifiers before
#: or after it, so a body's local `constexpr` is never one) -- a kernel wrapped in a class keeps its components'
#: attribution (docs/guides/budgets.md)
_QUAL = r"(?:__host__|__device__|__forceinline__|__noinline__|constexpr|static|inline)"
_RET = r"(?:[\w:<>,*&]+\s+)*?[*&]*"
_NAME = r"(\w+|operator\S*?)"
DEF = [re.compile(rf"^(?:{_QUAL}\s+)+{_RET}{_NAME}\("), re.compile(r"^__global__ .* void (\w+)\(")]
STRUCT = re.compile(r"^( *)(?:template <[^>]*>\s*)?struct (?:alignas\(\d+\) )?(\w+)\b(?!;)")
METHOD = re.compile(rf"^( +)(?:(?:__host__|static|inline|constexpr)\s+)*__device__\s+(?:{_QUAL}\s+)*{_RET}{_NAME}\(")


def function_map(src_lines: list[str]) -> list[tuple[int, str]]:
    """(line, name) per definition; a struct's methods as `Struct::method` (`Outer::Inner::method` nested), so a
    stream's steps attribute to the stream."""
    out = []
    scopes: list[tuple[int, str]] = []
    for i, l in enumerate(src_lines):
        m = STRUCT.match(l)
        if m and not l.rstrip().endswith(";"):
            depth = len(m.group(1))
            scopes = [s for s in scopes if s[0] < depth]
            scopes.append((depth, m.group(2)))
            out.append((i + 1, "::".join(name for _, name in scopes)))
            continue
        m = METHOD.match(l)
        if m and scopes:
            depth = len(m.group(1))
            outer = [s for s in scopes if s[0] < depth]
            if outer and outer[-1][0] == depth - 2:
                scopes = outer
                out.append((i + 1, "::".join([name for _, name in scopes] + [m.group(2)])))
                continue
        for rx in DEF:
            m = rx.match(l)
            if m:
                scopes = []
                out.append((i + 1, m.group(1)))
                break
    return out


def component_of(fn: str, components: set[str] | None) -> str | None:
    """The component a function name belongs to: itself, its innermost struct that is one, or -- a method of a class
    wrapping a kernel (`IntraAt::gram_dense`) -- its own name."""
    if components is None:
        return fn
    if fn in components:
        return fn
    parts = fn.split("::")
    for struct in reversed(parts[:-1]):
        if struct in components:
            return struct
    return parts[-1] if len(parts) > 1 and parts[-1] in components else None


def owner_of(chain: list[tuple[str, int]], fmaps: dict, components: set[str], glue: str | None) -> str | None:
    """The component owning an instruction of inline chain `chain` (innermost frame first): walking outward to the
    first frame in the kernel's own body (`glue`'s function), the first frame in `fmaps`' files whose function is one
    of `components`, else None (the glue's). The walk stops at the kernel's body because the line table's chain is a
    call chain only up to there: beyond it the table can splice another call site's frames (`Attribution`). No
    component calls another, and every component is called from the kernel's body."""
    for f, ln in chain:
        if f in fmaps:
            fn = fn_of(fmaps[f], ln)
            if fn == glue:
                return None
            c = component_of(fn, components)
            if c is not None:
                return c
    return None


def fn_of(fmap: list[tuple[int, str]], ln: int) -> str:
    name = "?"
    for start, n in fmap:
        if ln >= start:
            name = n
    return name

