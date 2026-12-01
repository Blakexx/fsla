---
id: linting/gate
rule: The gate is `bazel test --config=gate //...`, run before a landing and by CI on each push to master; a gate that takes its targets from a list fails when it finds none.
applies-to:
  - "BUILD.bazel"
  - ".bazelrc"
  - ".github/workflows/gate.yml"
enforced-by: CI's gate on each push to master
---
A target that disappears is red; an unparsed unit is ungated.

## Good

A new lint is a test target the gate's `//...` reaches.

## Bad

A check run only by hand, or a gate step that passes when its target list is empty.
