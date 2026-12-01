---
id: kernels/degrade-smoothly
rule: A kernel degrades smoothly: no threshold cliffs, its cost stated as it scales, its work in independent units across CTAs joined cleanly.
applies-to:
  - "csrc/fsla/src/**"
enforced-by: review: whether a capacity is the plan's or the data's is a reading of the design
---
A capacity the plan fixes is structure; a capacity the data can overrun is a threshold, taken only with a stated strong reason. Units join by disjoint writes, reductions, atomics or a kernel boundary (run-to-run bitwise determinism is not required); a CTA waiting on another's progress needs a strong reason. A faster form that breaks this is chosen only with its reason and numbers written down.

## Good

As shared memory shrinks, fewer phases are co-active, then the phases' chunks shrink -- a continuum.

## Bad

A buffer sized for the sparse case that falls back to a second path when the data overruns it.
