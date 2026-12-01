---
id: structure/names-are-roles
rule: No campaign name or work code appears in the tree's paths or identifiers.
applies-to:
  - "**"
enforced-by: //:ratchet_work_codes
---
## Good

tests/oracle/ holds a kernel's cells under the kernel's name.

## Bad

A test directory or a function named for the task that made it.
