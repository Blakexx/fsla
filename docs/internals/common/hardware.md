# The hardware configuration (the generated `hardware.cuh`)

THE ONE TABLE OF HARDWARE FACTS is the registry's device parts (`hardware/parts/device/`, [`../hardware/registry.md`](../hardware/registry.md#architectures)):
a device part states an architecture whole -- its name, its family and its device facts. The owner's ruling (2026-11-22): "isnt the descritpr a thing we
will want to reuse for other kernels, not just carry? each kernel just matahces on the fields it cares about on these immutable glboal hardware facts". The
kernels' header `common/hardware.cuh` is generated from the device parts by the build graph (`//csrc/fsla:hardware_header`, `hardware/emit.py --arch-header`)
into the units' include path and is checked in nowhere. A card's measured RATES and COSTS are measurement inputs, not hardware facts a
kernel selects code on: they are warpline's hardware facts, each card's file (`@warpline//:warpline/facts/cards/<card>.json`, the H100's
`h100-80gb-hbm3.json`), measured by warpline's probe on the card, which the models and the floors read through `warpline.facts`.

<a id="layers"></a>

## A card's rates and costs

A compute capability fixes the SM's design -- its capabilities, its shared memory and registers, its schedulers -- but
not every rate: products of one architecture may differ. So a card's rates are its own, warpline's card file: its rows
(a stream's work a cycle an SM: HBM's read, write and copy, the L2's own and shared reads, shared memory's read and write,
the tensor pipe by MMA shape, the issue) and its costs (one operation's cycles: a warpgroup MMA's step by width, a
load's cycles of the shared-memory port, a global reduction's), each measured by warpline's probe (`probes/rates.cu`) at
the commit the card names; an architecture's documented facts (its schedulers, its shared-memory banks) are warpline's
architecture file. The measurement side finds a device's card by the device's name (`warpline.facts.card`); the binary
runs a device on its architecture's build whatever its name.

<a id="families"></a>

## Families, builds and products

Every device part names its FAMILY -- `hopper` (sm_90a: the part is named as it is compiled, with the architecture's own features; its compute capability
900) -- the name a kernel's schedule is selected by (`Family`: one member a family the device parts state, in the order of their compute
capabilities; the constitution's R8). Instruction differences stay at the atom, read at the compiling architecture.

<a id="builds"></a>
A BUILD is the key a kernel compiles at: `Build{cc}`, one for each architecture a device part states (`registry.architectures()`); a device runs its
architecture's build, so a kernel is compiled once an architecture, never once a product. Every kernel that reads a build trait
compiles at each carried build. An architecture is BUILT when a device part states it (`registry.built`: the graph's default `--//:archs`,
`BUILT_ARCHS` in the committed `bazel/flags.bzl`); an architecture no part states is not tabulated either (`tabulated(cc)` is false for it).

<a id="builds-renamed"></a>
A kernel templated on its build is the same code under a new name, so a refactor compares by signature:
`tools/sass_bodies.py --compare A B --drop-builds` keys both maps by the demangled signature with each kernel's
`BuildTag<Build{...}>` argument dropped -- refused where the argument is not its own image's, since a build's kernels compile in its image
alone -- and a kernel whose only template argument was its build keyed as the untemplated kernel it replaced.
Every comparison, with the flag or without, reports the source stamp (`csrc_stamp_kernel`, which moves with
every source edit) apart, never as a verdict.

<a id="build-tag"></a>
A kernel takes its build as a TYPE, `BuildTag<B>` (its `build` and `traits` as constants): nvcc 13.0's host stub
cannot name a kernel's class-type template argument whose type sits in a namespace (it prints the type's mangled name),
while a class template carrying it compiles -- so host templates and plans take `Build` itself, kernels its tag.

<a id="traits"></a>
`traits_of(Build)` is what a kernel's plan reads: the family and the architecture's `Caps`. The window W is no trait: it is derived from the device's
facts by the prefill launch function's matcher ([`window.md`](window.md)).

<a id="consumers"></a>

## Two consumers

- COMPILE TIME reads a BUILD's traits (above): its architecture's capabilities. `hardware.cuh` carries every device part's `Caps` row (`cc`, `regs_per_sm`, `smem_per_sm`, `smem_per_cta_optin`
  and the three instruction flags the atoms select code on, the only fields a kernel source reads), `tabulated(cc)` and `caps_of(cc)`, the families
  and every build's `traits_of(Build)`; [`arch_caps.cuh`](arch_caps.md) includes it and names the compiling target's row, and
  [`arch_runtime.cu`](arch_runtime.md) admits the device by the planner's contract check (the driver's numbers lie in a registered
  context), not by a second table of them.
- RUN TIME may read rates: the measurement tools and the models read a card's rates and costs from warpline's facts
  (`warpline.facts.card`, by the device's name). No form is chosen by a card's rates (`docs/specs/precision/formats.md``).

<a id="sources"></a>

## Every rate has a source

Every row and cost of a card's file is its probe run's, checked exactly where it ran, the card naming the probe's commit
(warpline's facts); a model's number that is not a card's rate or cost is the model's own, specific to its
kernel's design (the carry's: `measure/floors/carry_rates.json`), never a hardware fact. The arithmetic pipes' throughputs
(`alu`, `fma`, `fmaheavy`, `xu`: the CUDA C++ Programming Guide's throughput table) and the issue's form are documented;
no file of this tree states them.

<a id="check"></a>

## The check

warpline's facts test reads every card's file against its schema (a row or cost it names no source for is refused); the
carry's desk model holds that it reads every hardware number from the card (`measure/floors/carry_model/test_desk.py`).
The registry's own check (`registry.check`) refuses a device part without its `arch`, its `family` or its facts, and an
architecture stated by two parts.

<a id="extend"></a>

## Extending it

- A card: its file in warpline's facts, its rates and costs written by warpline's probe run on it.
- An architecture: its device part, then warpline's architecture file (its documented facts); [`bringup.md`](../../bringup.md)
  walks it.
- A rate or cost no probe measures: a probe row or cost in warpline first (its schema, its exact check), then the card's run.
