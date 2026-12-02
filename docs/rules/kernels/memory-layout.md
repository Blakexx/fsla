---
id: kernels/memory-layout
rule: Every shared-memory buffer has a named layout whose swizzle is derived from its writers and readers, with a round-trip test; it is conflict-free by construction, and data stays in registers unless something stages it.
applies-to:
  - "csrc/fsla/src/**"
enforced-by: //:ratchet_named_tiles (a byte tile reinterpreted per role, a tile carved at hand offsets), //:ratchet_gate_gaps (tile_carved_at_run_time: a byte tile handed to a helper or offset by arithmetic), //:ratchet_coverage (`layout`: each kernel's swizzle round-trip test, or its reason); review: that a swizzle is derived from its writers and readers, `tools/bank_model.py` checks a layout's access table (conflict-free by construction), and the declared tenants and hand-off barriers of the allocation-not-use ruling (no text names them mechanically)
guide: docs/guides/memory-layout.md
---
A conflict a layout keeps on purpose is named in the kernel's spec with its cost.

## Good

A tenant's layout names its writers and its reader and derives the swizzle from both.

## Bad

A shared buffer indexed with ad-hoc arithmetic, staged through shared memory with no reader that needs it.

## Allocation not use

A named tile is about how shared memory is ALLOCATED, not how it is used: every allocation is fixed and deterministic, known at compile time to fit the descriptor's shared-memory budget. A tile may be used by different phases in turn (time-shared tenants) as long as its allocation is declared: the tile's one fixed allocation, each tenant, and the barrier of each handoff between tenants are named in the kernel (decode's ring tile: the walk's slots, then the finish's fold rows, handed off at the finish's barriers). No tenant takes another tile's address bare.

Blake (2026-12-02): "the named tile isnt about the way memory is used, its about the way its ALLOCATED. we should have fixed, determinsitic allocations of memory that we know at compile time will fit in the available smem budget of the descriptor".
