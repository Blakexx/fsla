---
id: kernels/planning-launch
spec: One launch a call, between the producer and the carry, runs the carve's search and writes the plan and the per-level range words at the plan's tiles; the carry launches dependent on it and runs no search.
applies-to:
  - "csrc/fsla/src/carry_plan/**"
  - "csrc/fsla/src/common/plan/carry_plan.h"
  - "fsla/ops/carry_plan.py"
---
## What

THE MASK FORM IS THE PLANNING LAUNCH: one cooperative launch a call. Its CTA 0 runs the carve's search
([carve](carry-carve.md)) and writes the plan's record (the box, each side's execution tile) into the op's workspace; its
other CTAs, the writers, write the per-level range words for exactly the plan's ranges; every CTA lets the carry launch at
its entry. The carry launches dependent on it (programmatic dependent launch), its prologue before its wait, and its supply
consumes the plan, ANDing one range word a masked level a (tile, window) into the tile's list words. There is no pass keyed
by the tile and no line a tile. A mask bit of 0 is the caller's guarantee that the entry's row is zero and a 1 guarantees
nothing: the launch reads no row to decide what to skip. The workspace's layout is `carry_plan.h`'s.

THE SEARCH IS NOT TIED TO ONE CTA. It runs in CTA 0 as built; a form that spreads it across the SMs is the better one where
it can be made so, its split, its combine and its cost stated against the one-CTA form's before it is built.

## Why

Blake (2026-11-29): "if it turns out the best mask form is the one i am biased towards, just pick it"; "for mask, i recall
saying we are either choosing between no mask pass, or per level mask pass, both of which supply will consume and convert
into tokens and async loads for the other warpgroups to consume".

Blake (2026-12-02), on the search's one CTA: "i am not tied to that, if we can make it distributed across sms that will be
even better".
