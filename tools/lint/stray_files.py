#!/usr/bin/env python3
# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE STRAY-FILE CHECK (docs/rules/structure/layout.md): every tracked file belongs to a Bazel target or to a listed
exemption, and a file that does neither is stray.

    python3 tools/lint/stray_files.py                 # the findings, `path:line: message`, for the ratchet
    python3 tools/lint/stray_files.py --test-fixtures

A file BELONGS TO A TARGET when the package that holds it (the nearest directory at or above it with a BUILD.bazel)
names it: a string literal of one of the build files (the package's BUILD.bazel, and every `.bzl` or BUILD.bazel of the
tree, whose macros state the globs a package's targets read) that is the file's package-relative path, its label
(`:name`, `//pkg:name`) or its path from the root, or a `glob` pattern (`*` within a directory, `**` across them) that matches
its package-relative path or its path from the root (a directory a literal names holds its files: a test tier's
`tests/oracle`). A glob's `exclude` is not read: a file a glob matches is named. A build file is its own target's.
This reads the build files' text, never a query: a file named in a string that is no target's input passes, and a file a
rule reads by a path assembled at analysis time is exempted below with its reason.

An EXEMPTION is a path pattern with its reason in `EXEMPT`: the root's configuration files, the licenses, the READMEs
and docs/ (docs/rules/structure/layout.md), a tier's support code, and the generated or recorded files the tree keeps by
design. An exemption that matches no tracked file is a finding of its own: the list holds nothing stale.
A PLACEHOLDER (a `.gitkeep` or `.keep`, whose only work is to hold an empty directory) is stray however a glob names it:
a recursive glob names everything under it, so the rule's own Bad (a placeholder directory kept by a
.gitkeep) would pass; the fixtures are exempt.
The lint is hard: a stray file or a stale exemption exits 1, and no baseline holds any.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXDIR = ROOT / "tools" / "lint" / "fixtures" / "stray_files"

#: a path pattern (`*` within a directory, `**` across them) and why the file needs no target
EXEMPT: dict[str, str] = {
    ".bazelrc": "the root's configuration",
    ".bazelversion": "the root's configuration",
    ".bazeliskrc": "the root's configuration",
    ".clang-format": "the root's configuration",
    ".clang-tidy": "the root's configuration",
    ".clangd": "the root's configuration",
    ".gitignore": "the root's configuration",
    "pyproject.toml": "the root's configuration",
    "requirements.*": "the root's configuration",
    "sgconfig.yml": "the root's configuration",
    "LICENSE": "the licenses",
    "NOTICE": "the licenses",
    "**/LICENSE*": "the licenses",
    "**/README.md": "the READMEs",
    "**/*.refs": "the doc references' pins, read by the docrefs check",
    "docs/**": "docs/ is the repository's documentation",
    "MODULE.bazel.lock": "Bazel's own lockfile, written by Bazel",
    "tools/git-hooks/*": "the git hooks `tools/dev.py init` wires into each checkout",
    "tools/lint/fixtures/**": "each lint's planted-finding fixtures, read by its fixtures test through `tracked`",
    "tools/lint/baselines/**": "each ratchet's baseline (tools/lint/ratchet.py), read by its ratchet test through the tree",
    "tools/lint/rules/*.yml": "ast-grep's rules, read through `sgconfig.yml`'s `ruleDirs`",
    "CLAUDE.md": "the agent files",
    ".claude/**": "the agent files",
    ".github/**": "CI's workflow, read by GitHub",
}

_COMMENT = re.compile(r"#[^\n]*")
_EXCLUDE = re.compile(r"exclude\s*=\s*\[[^\]]*\]")
_STRING = re.compile(r"\"((?:\\.|[^\"\\\n])*)\"|'((?:\\.|[^'\\\n])*)'")


def pattern(glob: str) -> re.Pattern[str]:
    """`glob` as a regular expression: `*` within a directory, `**/` any directories, `**` anything."""
    out, i = "", 0
    while i < len(glob):
        if glob.startswith("**/", i):
            out += "(?:.*/)?"
            i += 3
        elif glob.startswith("**", i):
            out += ".*"
            i += 2
        elif glob[i] == "*":
            out += "[^/]*"
            i += 1
        else:
            out += re.escape(glob[i])
            i += 1
    return re.compile(out)


def is_build_file(path: str) -> bool:
    name = os.path.basename(path)
    return name in ("BUILD", "BUILD.bazel", "BUILD.fixture", "WORKSPACE", "MODULE.bazel") or name.endswith(".bzl")


def literals(text: str) -> list[str]:
    """The string literals of a build file's text, less its comments and each `exclude = [...]` (which names what a glob
    leaves out)."""
    kept = _EXCLUDE.sub("", _COMMENT.sub("", text))
    return [a or b for a, b in _STRING.findall(kept)]


def packages(files: list[str]) -> set[str]:
    return {os.path.dirname(f) for f in files if os.path.basename(f) in ("BUILD", "BUILD.bazel", "BUILD.fixture")}


def package_of(path: str, held: set[str]) -> str:
    d = os.path.dirname(path)
    while d and d not in held:
        d = os.path.dirname(d)
    return d


def _ancestors(path: str) -> list[str]:
    out, d = [], os.path.dirname(path)
    while d:
        out.append(d)
        d = os.path.dirname(d)
    return out


def strays(files: list[str], texts: dict[str, str], exempt: dict[str, str]) -> tuple[list[str], list[str]]:
    """`(the stray files, the exemption patterns that match no file)`."""
    held = packages(files)
    names = {f"{lit}" for f in files if is_build_file(f) for lit in literals(texts.get(f, "")) if "*" not in lit}
    globs = [pattern(lit) for f in files if is_build_file(f) for lit in literals(texts.get(f, "")) if "*" in lit]
    exempt_rx = {glob: pattern(glob) for glob in exempt}
    used: set[str] = set()
    stray = []
    for f in sorted(files):
        if is_build_file(f):
            continue
        hit = [glob for glob, rx in exempt_rx.items() if rx.fullmatch(f)]
        used.update(hit)
        if hit:
            continue
        package = package_of(f, held)
        rel = f[len(package) + 1:] if package else f
        candidates = {f, rel, f":{rel}", f"//{package}:{rel}", f"//{f}"}
        parents = {d for d in (os.path.dirname(f), *_ancestors(f)) if "/" in d}
        if names & (candidates | parents) or any(rx.fullmatch(rel) or rx.fullmatch(f) for rx in globs):
            continue
        stray.append(f)
    unused = sorted(glob for glob in exempt if glob not in used)
    return stray, unused


PLACEHOLDERS = (".gitkeep", ".keep")


def placeholders(files: list[str]) -> list[str]:
    """The tracked placeholder files (`PLACEHOLDERS`): a directory exists because it holds something; the fixtures' own are
    planted."""
    return [f for f in sorted(files) if os.path.basename(f) in PLACEHOLDERS and not f.startswith("tools/lint/fixtures/")]


def tracked() -> list[str]:
    out = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z"], capture_output=True, check=True, text=True)
    return [f for f in out.stdout.split("\0") if f and (ROOT / f).is_file()]


def self_test() -> int:
    """The planted tree: its stray file and its unused exemption are found, and nothing else is."""
    files = sorted(str(p.relative_to(FIXDIR)) for p in FIXDIR.rglob("*") if p.is_file())
    texts = {f: (FIXDIR / f).read_text() for f in files if is_build_file(f)}
    stray, unused = strays(files, texts, {"docs/**": "the docs", "gone/*": "a directory this tree does not have"})
    ok = stray == ["app/stray_script.sh"] and unused == ["gone/*"]
    kept = placeholders(["a/.gitkeep", "a/b/.keep", "a/keep.py", "tools/lint/fixtures/x/.gitkeep"])
    if kept != ["a/.gitkeep", "a/b/.keep"]:
        print(f"SELF-TEST FAILED: placeholders {kept} (expected ['a/.gitkeep', 'a/b/.keep'])", file=sys.stderr)
        return 1
    #: a recursive glob names a placeholder as it names every file, and the placeholder is stray still
    held = ["pkg/BUILD.bazel", "pkg/src/.gitkeep"]
    named, _ = strays(held, {"pkg/BUILD.bazel": 'filegroup(srcs = glob(["src/**"]))'}, {})
    if named or placeholders(held) != ["pkg/src/.gitkeep"]:
        print(f"SELF-TEST FAILED: a glob-named placeholder: stray {named}, placeholders {placeholders(held)}", file=sys.stderr)
        return 1
    if not ok:
        print(f"SELF-TEST FAILED: stray {stray} (expected ['app/stray_script.sh']), unused exemptions {unused} "
              "(expected ['gone/*'])", file=sys.stderr)
        return 1
    print("stray_files.py --test-fixtures: PASS")
    return 0


def main() -> int:
    if "--test-fixtures" in sys.argv:
        return self_test()
    files = tracked()
    texts = {f: (ROOT / f).read_text(errors="replace") for f in files if is_build_file(f)}
    stray, unused = strays(files, texts, EXEMPT)
    for f in stray:
        print(f"  {f}:1: a tracked file no Bazel target names and no exemption lists (docs/rules/structure/layout.md)")
    kept = placeholders(files)
    for f in kept:
        print(f"  {f}:1: a placeholder file keeps an empty directory: a directory exists because it holds something "
              "(docs/rules/structure/layout.md)")
    for glob in unused:
        print(f"  tools/lint/stray_files.py:1: the exemption `{glob}` matches no tracked file")
    print(f"stray_files: {len(files)} tracked file(s), {len(stray)} stray, {len(kept)} placeholder(s), "
          f"{len(unused)} stale exemption(s)")
    return 1 if stray or kept or unused else 0


if __name__ == "__main__":
    sys.exit(main())
