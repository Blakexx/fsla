---
id: build/atomic-targets
rule: A BUILD file sits beside each directory of buildable files, a target is a module, a source file or a test file with its direct dependencies, and no recursive glob or whole-tree input stands in for what a target reads, unless the check reads the whole.
applies-to:
  - "fsla/**"
  - "csrc/fsla/**"
  - "tests/**"
enforced-by: //tools:py_targets_check (the Python's targets are written from its imports); `tests/unit/test_units_list.py` holds the hand units' list to the sources; review for the rest
---
## Good

`//fsla/ops:carry` holds `carry.py` and the targets of the modules it imports; a test's `data` names the modules it imports (`//fsla/routing:masks`). Each directory of `csrc/fsla/src` has its own BUILD file holding its files, its hand units and its headers' self-check units; a test's `data` names the source directories it reads (`//csrc/fsla/src/carry:sources`) and the libraries it loads.

## Bad

`//:package` or `//:tree` in a test that reads two modules; a `glob("src/**")` across directories that have a BUILD file of their own; one `cuda_unit` over every family's dispatch unit; an umbrella label (`//csrc/fsla:sources`, `//fsla:package`, `//:tree`) as a dependency of a test that does not walk the whole of it.

A new import is a target to write (`bazel run //tools:py_targets`), never a reason to widen the test's data.
