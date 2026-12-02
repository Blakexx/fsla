---
id: build/atomic-targets
rule: A BUILD file sits beside each directory of buildable files, a target is a source file or a test file with its direct dependencies, and no recursive glob or whole-tree input stands in for what a target reads, unless the check reads the whole.
applies-to:
  - "csrc/fsla/**"
  - "tests/**"
enforced-by: review; `tests/unit/test_units_list.py` holds the hand units' list to the sources
---
## Good

Each directory of `csrc/fsla/src` has its own BUILD file holding its files, its hand units and its headers' self-check units; a test's `data` names the source directories it reads (`//csrc/fsla/src/carry:sources`) and the libraries it loads.

## Bad

A `glob("src/**")` across directories that have a BUILD file of their own; one `cuda_unit` over every family's dispatch unit; an umbrella label (`//csrc/fsla:sources`, `//:tree`) as a dependency of a test that does not walk the whole of it.
