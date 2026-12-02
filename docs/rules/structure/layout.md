---
id: structure/layout
rule: Every file has a home -- kernels in csrc/fsla/src/<kernel>/, the package in fsla/, devices in hardware/, measurements in measure/, tests in their tiers, tools in tools/, Bazel machinery in bazel/, docs in docs/ -- and no stray file or placeholder directory exists.
applies-to:
  - "**"
enforced-by: //:stray_files (a tracked file no target names and no exemption lists, and a placeholder file, a `.gitkeep`, however a glob names it); review: a file's home
---
Every tracked file belongs to a Bazel target or to this rule's exemptions: the root's configuration files (.bazelrc, .bazelversion, .clang-format, .gitignore, pyproject.toml, requirements.*, sgconfig.yml), the licenses, the READMEs and docs/. A tier's non-`test_` modules are its support code.

## Good

A kernel's source, BUILD, tests and spec in their declared places.

## Bad

A one-off script at the root; an empty directory kept by a .gitkeep.
