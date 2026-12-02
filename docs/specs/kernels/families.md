---
id: kernels/families
spec: One design, a schedule per family: an instruction difference is an atom, a structure difference a schedule, a size the plan's, the semantics one.
applies-to:
  - "csrc/fsla/src/common/**"
  - "hardware/**"
---
## What

<a id="products-and-families"></a>A PRODUCT is a card (its file in warpline's hardware facts, found by its device name). It runs its architecture's BUILD
(`Build{cc}`), and a build belongs to a FAMILY declared on the architecture's device part, never derived from capability
flags; `hopper` (sm_90) is the one built.

| what differs | where it lives | selected by |
|---|---|---|
| the structure: which warps do what, the pipeline's stages and barriers, the tiling | a SCHEDULE, `<kernel>/<family>/` | the build's family |
| an instruction | an ATOM, `common/atoms/<concern>.cuh`, its body per family where it is defined | the compiling architecture's instruction flags |
| a size: tiles, stages, warps, the window | the kernel's plan at the build | the build's numeric facts and the declaration's arm |
| what the computation is | the kernel's shared semantics, `<kernel>/`, one fp64 oracle | nothing |

The capability rows hold only what is read. Each kernel has ONE ENTRY: it finds the device's card from its tensors'
device (admitted once a process), branches once to the card's build at compile time and launches the family's schedule;
the caller passes no fact. <a id="shared-facts"></a>Kernels that must agree on a fact share its code: the planning launch, the carry and the intra
are compiled at the window the matcher picks, a form parameter of their arms ([window](window.md#compiled-form)).

## Why

No why is stated beyond the what.
