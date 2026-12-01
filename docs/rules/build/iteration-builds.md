---
id: build/iteration-builds
rule: A build narrows the arms only through a declared narrowed contract; the gate builds the full contract.
applies-to:
  - "hardware/**"
  - "bazel/**"
enforced-by: //:full_contract
---
## Good

`bazel build //:library --//:contract=<name>` with a declared development descriptor set.

## Bad

An arm list edited by hand to build faster.
