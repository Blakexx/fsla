---
id: interface/interface-first
rule: A subsystem's whole interface and primitives land first and every caller moves onto them at once; a part not built raises a named error, and no parallel old path stays.
applies-to:
  - "fsla/**"
  - "csrc/fsla/**"
enforced-by: review: whether an interface is whole is a reading of the change
---
## Good

The descriptor's interface lands with every launch function reading it; a call no arm serves is refused by name.

## Bad

A new entry lands beside the old one, half the callers moved and a silent fallback to the old path for the rest.
