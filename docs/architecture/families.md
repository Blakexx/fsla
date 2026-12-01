# Families: one design, a schedule per family

Every kernel runs on every product it is built for, specialized to it at compile time, and adapts to the product's
numbers rather than holding them (the constitution's R8; [the rule section
8](../rules/kernels/architecture-dependencies.md)). This page is how that is organized.

## Products, builds and families

A PRODUCT is a card (its file in warpline's hardware facts, its rates and costs measured by warpline's probe on it, [hardware.md](../internals/common/hardware.md#layers),
found by its device name). It runs a BUILD -- `Build{cc}`, its architecture's -- and a build belongs to a FAMILY: `hopper` (sm_90, the one built: master is Hopper only, the `ampere` branch the
frozen reference). A family exists where a device part states it: Blackwell (sm_100) has no part and so no family in the build.
The family is declared on the architecture's device part, never derived from capability flags; products
of one architecture share its kernels.

| what differs | where it lives | selected by |
|---|---|---|
| the structure: which warps do what, the pipeline's stages and barriers, the tiling | a SCHEDULE, `<kernel>/<family>/` | the build's family (the macro switch) |
| an instruction | an ATOM, `common/atoms/<concern>.cuh`, its body per family where it is defined | the compiling architecture's instruction flags (the micro switch) |
| a size: tiles, stages, warps, the window | the kernel's PLAN at the build (`Plan<Arm, B>`, `Walk<B>`) | the build's numeric facts and the declaration's arm |
| what the computation is | the kernel's shared semantics, `<kernel>/`, one fp64 oracle | nothing: every family's schedule is gated against it |

The CAPABILITY ROWS hold only what is read: the numeric facts the plans and the admission read and the instruction
flags the atoms read ([`../internals/common/arch_caps.md`](../internals/common/arch_caps.md)). A fact nothing reads is not
tabulated, and no flag selects a structure -- the family does.

## The entry and the card

Each kernel has ONE entry. It finds the device's card from its tensors' device (`card_of`, admitted once a process:
the architecture tabulated, the driver's numbers its row's, its build carried by this binary), branches once to the
card's build at compile time (`build_switch`), and launches the family's schedule at it; a build's kernels compile in
its own image alone (`in_image`). The caller sees one interface and passes no facts
([`../internals/common/select.md`](../internals/common/select.md)).

HARDWARE FACTS LIVE IN THE KERNEL PATH. The C++ entry sizes its outputs, its grid and its admission from the card.
Python reads a hardware fact only for a purpose the C++ path cannot serve -- the fp64 oracle building its reference
windows, the measurement tools -- and a Python read that shapes or launches a kernel call is a defect to move into the
entry.

KERNELS THAT MUST AGREE ON A FACT SHARE ITS CODE. The planning launch, the carry and the intra all cut the
call into the same windows: each reads W as `traits_of(B).window` at the card's build, one constant in the generated
hardware header, so they agree by construction. A value one side computes and hands to the other through Python is a
second channel that can only disagree, and is not built.
