---
id: build/hermetic
rule: Every tool an action runs is pinned, and the machine gives only what an allowlist names with its reason.
applies-to:
  - "MODULE.bazel"
  - "bazel/**"
  - "tools/hermetic.json"
enforced-by: //:hermetic, //tests:host_abi
---
## Good

The host C++ toolchain is fsla-devtools' pinned one, registered for every action.

## Bad

An action that runs the machine's gcc or reads a toolkit installed on the machine.
