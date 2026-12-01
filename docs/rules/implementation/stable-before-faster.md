---
id: implementation/stable-before-faster
rule: A broken or slow build, dev loop or measurement system is fixed before the next kernel optimization.
applies-to:
  - "**"
enforced-by: review: what is broken is read from the gate and the build's own reports
---
While the build or CI is unstable, no new work starts -- no GPU session, no new kernel or feature; work in flight finishes its landing.

## Good

The gate's flaky target is fixed, then the readout's next optimization starts.

## Bad

A kernel optimization lands while CI's gate is red, measured with a timing session nobody trusts.
