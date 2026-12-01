---
id: kernels/descriptors
rule: A descriptor -- the call's validated context of device facts and call facts -- and its matchers pick the arm; there is no plan object, and an arm is added by adding descriptors.
applies-to:
  - "csrc/fsla/src/common/plan/**"
  - "hardware/**"
  - "fsla/ops/descriptor.py"
enforced-by: the build (`//csrc/fsla:arms_gen` fails when a contract context reaches no arm); review: a field naming a data property
---
Everything derived from the facts -- the window, the grid, the segment -- is computed by the family's launch function right before the launch and stored nowhere.

## Good

A descriptor field that states a choice names an action: a side of a level walked by its lists.

## Bad

A plan object passed to the op; a descriptor field `is_sparse`.
