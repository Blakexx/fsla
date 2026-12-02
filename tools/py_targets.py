"""THE PYTHON'S TARGETS, generated from its imports (docs/guides/build-graph.md#python): a BUILD.bazel per directory of
`fsla/`, a filegroup a module (a cycle of modules through their package's `__init__` is one, `core`), its srcs the module's
file and its direct imports' targets.

`py_targets.py` writes them, `py_targets.py --check` fails when a BUILD file differs (a new import the target does not name).
It runs from the repository's root, `bazel run //tools:py_targets` in the checkout or `//tools:py_targets_check` in a tree.
"""
from __future__ import annotations

import ast
import collections
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "fsla"
#: files a module reads beside its imports
DATA = {"fsla/routing/entmax/pin.py": ["PIN.json"]}


def module_of(path: str) -> str:
    """`fsla/ops/carry.py` is `fsla.ops.carry`; a package's `__init__.py` is the package."""
    name = path[:-3].replace("/", ".")
    return name[:-9] if name.endswith(".__init__") else name


def imports(files: list[str], by_name: dict[str, str]) -> dict[str, set[str]]:
    """Each file's direct imports among the package's files: `import`, `from ... import` (a name that is a module counts as
    one), relative forms included, imports inside functions too."""
    found: dict[str, set[str]] = collections.defaultdict(set)
    for path in files:
        for node in ast.walk(ast.parse((ROOT / path).read_text())):
            wanted: list[str] = []
            if isinstance(node, ast.Import):
                wanted = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    parts = module_of(path).split(".")
                    if not path.endswith("__init__.py"):
                        parts = parts[:-1]
                    parts = parts[: len(parts) - (node.level - 1)]
                    base = ".".join(parts + ([base] if base else []))
                wanted = [base] + [f"{base}.{alias.name}" for alias in node.names]
            for name in wanted:
                if name in by_name and by_name[name] != path:
                    found[path].add(by_name[name])
    return found


def components(graph: dict[str, set[str]]) -> dict[str, tuple[str, ...]]:
    """The strongly connected components of the graph (Tarjan): each node's, as a sorted tuple of its members."""
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    result: dict[str, tuple[str, ...]] = {}
    counter = [0]

    def visit(node: str) -> None:
        index[node] = low[node] = counter[0]
        counter[0] += 1
        stack.append(node)
        on_stack.add(node)
        for other in sorted(graph[node]):
            if other not in index:
                visit(other)
                low[node] = min(low[node], low[other])
            elif other in on_stack:
                low[node] = min(low[node], index[other])
        if low[node] == index[node]:
            members = []
            while True:
                member = stack.pop()
                on_stack.discard(member)
                members.append(member)
                if member == node:
                    break
            for member in members:
                result[member] = tuple(sorted(members))

    for node in sorted(graph):
        if node not in index:
            visit(node)
    return result


def target_name(group: tuple[str, ...]) -> str:
    """A module's target is its file's name (`init` for `__init__.py`); a cycle's is `core`."""
    if len(group) > 1:
        return "core"
    stem = os.path.basename(group[0])[:-3]
    return "init" if stem == "__init__" else stem


def label(group: tuple[str, ...], here: str) -> str:
    directory = os.path.dirname(group[0])
    return f":{target_name(group)}" if directory == here else f"//{directory}:{target_name(group)}"


def build_files() -> dict[str, str]:
    """Each directory's BUILD.bazel text."""
    files = sorted(str(p.relative_to(ROOT)) for p in (ROOT / PACKAGE).rglob("*.py") if "__pycache__" not in p.parts)
    by_name = {module_of(path): path for path in files}

    explicit = imports(files, by_name)
    #: the root's `__init__` loads no module: its table names modules, each imported when its name is first asked for
    explicit[f"{PACKAGE}/__init__.py"] = set()
    graph = {}
    for path in files:
        #: python runs the module's own package's `__init__` first (that one's parents' ran before it)
        parts = module_of(path).split(".")[:-1]
        package = by_name.get(".".join(parts))
        graph[path] = set(explicit.get(path, ())) | ({package} if package and package != path else set())

    comp = components(graph)
    groups = sorted(set(comp.values()))
    every = sorted(f"//{os.path.dirname(g[0])}:{target_name(g)}" for g in groups)

    by_directory = collections.defaultdict(list)
    for group in groups:
        by_directory[os.path.dirname(group[0])].append(group)

    texts = {}
    for directory, directory_groups in sorted(by_directory.items()):
        out = [
            f'"""THE `{directory}` MODULES, a target each (a cycle of them through the package\'s `__init__` is `core`): '
            "a target holds the module's file and its direct imports' targets (its own package's `__init__` counted: python "
            'runs it first; docs/guides/build-graph.md#python)."""',
            "",
            'load("//bazel:defs.bzl", "tree_part")',
            "",
            'package(default_visibility = ["//visibility:public"])',
            "",
        ]
        for group in directory_groups:
            deps = {comp[other] for path in group for other in graph[path] if comp[other] != group}
            srcs = sorted(os.path.basename(p) for p in group) + sorted(x for p in group for x in DATA.get(p, []))
            names = srcs + sorted(label(d, directory) for d in deps)
            body = "".join(f'        "{name}",\n' for name in names)
            out.append(f'filegroup(\n    name = "{target_name(group)}",\n    srcs = [\n{body}    ],\n)\n')
        if directory == PACKAGE:
            body = "".join(f'        "{name}",\n' for name in every)
            out.append(
                "#: EVERY MODULE of the package, for what carries or reads the whole of it (a timing entry's bundle, "
                f'a check that walks the source)\nfilegroup(\n    name = "package",\n    srcs = [\n{body}    ],\n)\n'
            )
        out += ["#: this package's part of the tree the checks read", "tree_part()", ""]
        texts[f"{directory}/BUILD.bazel"] = "\n".join(out)
    return texts


def main() -> int:
    check = "--check" in sys.argv
    texts = build_files()
    stale = [path for path, text in texts.items() if not (ROOT / path).exists() or (ROOT / path).read_text() != text]
    if check:
        if stale:
            sys.exit("stale python targets (`bazel run //tools:py_targets` writes them): " + ", ".join(stale))
        return 0
    for path in stale:
        (ROOT / path).write_text(texts[path])
    print(f"{len(texts)} BUILD files, {len(stale)} written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
