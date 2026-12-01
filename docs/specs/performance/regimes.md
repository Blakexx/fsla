---
id: performance/regimes
spec: Every pattern of dense and sparse levels is provided and correct; the performance targets are promised for the regime the design is built for.
applies-to:
  - "csrc/fsla/src/**"
  - "fsla/ops/**"
---
## What

Each side has a density on each level ([density](../interface/density.md)), and the kernels serve every pattern of
masked and whole levels with one generic form. The targets are stated for the regime the design is built for; outside
it a pattern is correct and its cost is its own. How slow a pattern is decides whether it is worked on; the kernel is not
overfit to one pattern.

## Why

Blake (2026-11-23): "it can just be something we provide, and we dont promise it will work amazingly always, because its
not the ideal regime"; (2026-11-25) "we shouldn't overfit on one pattern, it's supposed to be generic. And if some
patterns are bad, it's because those patterns themselves are bad, not the kenrel".
