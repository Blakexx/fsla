---
id: testing/first-run
rule: New device code runs first under a kill timeout that follows its measured runtime.
applies-to:
  - "csrc/fsla/src/**"
  - "measure/**"
enforced-by: review: the run's timeout
---
## Good

The first oracle run of a new component under its target's timeout.

## Bad

A new kernel launched bare on the card, hanging the host.

## The timeout follows the runtime

A device step's KILL timeout (a launch's wall on the card) is tightened as its runs come in: whoever runs a step whose timeout is far past its slowest
measured run (more than about 3x) sets it to about 3x in the same change, and the tool's own hang guard with it. The
router budgets a start at the timeout, so a loose one overprices every start.

A pytest per-test timeout is the other thing: a hang guard, never a speed assertion (T392). A correct run on a loaded
remote worker must never reach it: the default is at least 10x the slowest measured test (pyproject.toml states it), a
marked test's bound is 10x its measured run capped at its Bazel target's timeout, and no test asserts its own wall.

Blake (2026-11-30): "its just something that should be progressvily done as we run these things".
