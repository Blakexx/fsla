---
id: platform/hardware-facts
spec: The device's facts are one table, the registry's device parts, which every kernel's matcher reads; a card's measured rates are warpline's facts, never fsla's.
applies-to:
  - "hardware/parts/**"
  - "hardware/schema.json"
  - "hardware/emit.py"
  - "csrc/fsla/src/common/arch_caps.cuh"
---
## What

THE ONE TABLE OF HARDWARE FACTS is the registry's device parts (`hardware/parts/device/`): a part states an architecture
whole, its name, its family and its device facts. The kernels' header `common/hardware.cuh` is generated from the parts by
the build graph (`//csrc/fsla:hardware_header`, `hardware/emit.py --arch-header`) into the units' include path and checked in
nowhere. A BUILD is the key a kernel compiles at, `Build{cc}`, one an architecture a device part states; a device runs its
architecture's build, so a kernel compiles once an architecture, never once a product, and an architecture no part states is
not tabulated. A card's measured RATES and COSTS are not facts a kernel selects code on: they are warpline's, each card's file
(`@warpline//:warpline/facts/cards/<card>.json`), measured by warpline's probes (the measurement primitives of its
`probes/common/` mapped by its per-architecture descriptor, `probes/sm90a.cu`) in their canonical units -- an SM's streams
a cycle an SM, the device's a nanosecond -- and read by the floors through `warpline.facts`. A model the build compiles
(the carry's carve) reads the card the floors price with (`bazel/floor.bzl`'s `CARD`) through the card header
`plan/card.h`, which names warpline's generated facts header of that card (`warpline_card_header`) and states the floors' SM
clock (`//hardware:card`, `hardware/emit.py --card-header`) and is checked in nowhere; the model counts usage and warpline's
pricing primitive prices it at those facts and that clock. fsla keeps no rate table and reads no rate or cost. <a id="a-descriptor-a-card"></a>Each card
supported (an SXM and a PCIe part are two) has its own facts, warpline's measurements of it; at run time the descriptor
is built from the true device and the matchers take it from there.

## Why

Blake (2026-11-22): "isnt the descritpr a thing we will want to reuse for other kernels, not just carry? each kernel just
matahces on the fields it cares about on these immutable glboal hardware facts".

Blake (2026-12-02): "the whole point of the descriptor is its a hypothetical runtime context, so we should have one for sxm,
pcie, etc, with warpline measurements, if we want to support both cards, and then at runtime you just construct the
descriptor from the true information, and the matcher will take it from there".
