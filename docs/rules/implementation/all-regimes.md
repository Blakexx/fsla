---
id: implementation/all-regimes
rule: Design and code for every regime at once -- dense, sparse, mixed, small and large L and N; dense is the worst case and never conceded.
applies-to:
  - "csrc/**"
  - "fsla/**"
  - "hardware/**"
  - "measure/**"
  - "tools/**"
  - "bazel/**"
enforced-by: review: whether a design states its cost in each regime
---
## Good

A change to a shared body is timed at the sparse and the dense cell at scale before it is called a win.

## Bad

A form tuned on the sparse flagship cell that doubles the dense cost, landed as a win.
