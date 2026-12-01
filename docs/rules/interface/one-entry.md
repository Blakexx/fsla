---
id: interface/one-entry
rule: A kernel has one entry: its caller passes no hardware fact, and Python reads a device fact only for the oracle and the measurement tools.
applies-to:
  - "fsla/**"
  - "csrc/fsla/fsla_api.cpp"
enforced-by: //:lint_standards (check_facts_reader_confined); review: a device fact read in fsla/ Python
---
## Good

The entry finds the card from its tensors' device and selects the family's schedule behind it.

## Bad

A Python op reads the SM count and passes a grid size to the launch.
