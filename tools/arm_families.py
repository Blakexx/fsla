"""THE ONE READER OF `ARM_FAMILIES`: the registry of the arm families this tree ships (`bazel/arms.bzl`, a literal read by
AST), and of `CONTRACT_FAMILIES`, the kernel registries each family's matcher reads. The lint, the measure provider and the
support tables call it, so the registry has one reader and one refusal text."""
from __future__ import annotations

import ast
from pathlib import Path


def _literal(root: Path, name: str):
    for node in ast.parse((root / "bazel" / "arms.bzl").read_text()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise SystemExit(f"bazel/arms.bzl declares no `{name}`")


def arm_families(root: Path) -> list[str]:
    """The families `ARM_FAMILIES` declares in `<root>/bazel/arms.bzl`, in declared order."""
    return list(_literal(root, "ARM_FAMILIES"))


def contract_families(root: Path) -> dict[str, list[str]]:
    """`CONTRACT_FAMILIES` in `<root>/bazel/arms.bzl`: each family and the kernel registries its matcher reads."""
    return {family: list(kernels) for family, kernels in _literal(root, "CONTRACT_FAMILIES").items()}


def built_kernels(root: Path, kernels) -> set[str]:
    """Those of the registry's `kernels` the build ships: each family that reads one a shipped family."""
    shipped, readers = set(arm_families(root)), contract_families(root)
    return {k for k in kernels if all(family in shipped for family, read in readers.items() if k in read)}
