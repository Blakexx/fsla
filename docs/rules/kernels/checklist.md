---
id: kernels/checklist
rule: Every kernel holds every obligation -- oracle test, sanitizer row, stamped run, static manifest, budget, floor, timing entry -- or tools/coverage.json says why not.
applies-to:
  - "csrc/fsla/src/**"
  - "tools/coverage.json"
enforced-by: //:ratchet_coverage (a row a kernel, each pointer resolves, an `owed` whose artifact exists is refused; the timing entry is `runs`, `phases` and `stored`)
---
The kernel list is derived from the source, never written; no kernel is privileged.

## Good

A new kernel lands with its row in tools/coverage.json naming each of its gates.

## Bad

A kernel the derived kernel list carries with no oracle test and no row.
