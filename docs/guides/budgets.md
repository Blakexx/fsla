# Budgeting a kernel

How a kernel's components are budgeted before code, checked against the build and the run, and corrected. The rules
are [`rules/kernels/instruction-budget.md`](../rules/kernels/instruction-budget.md) and
[`rules/kernels/development-order.md`](../rules/kernels/development-order.md); a kernel states its budget in
`tools/budgets/<kernel>.json`. A component's costs are computed by the floor model from the design against warpline's
hardware facts ([floors](floors.md)), never stored as measured prices.

## Components and the skeleton

A COMPONENT is a device function with one job (a head, a ring's issue, a step's body, a relayout, a sweep) -- whatever
the region ledger's function map finds: a function, a struct or a struct's method. Each has a budget line before code:
its floors (tensor: its MMAs at the card's rate; bandwidth: bytes over the stream's rate; latency: chain depth at the
stated prefetch distance), its instructions by class derived from the design's own operation count, and who executes it
how many times (a per-window job is done once a CTA, by one warp or split across warps -- never replicated on every
warp).

The kernel is composed from STUB components before any is implemented: each stub has the real signature, the real
shared-memory tenants and edges, and does the cheapest thing that keeps the composition correct in shape (a zero fold, a
pass-through head), so the final form and its phase structure compile before the first real component lands. Components
are then implemented one at a time into the skeleton, each read in the kernel's stamped run against its floor before the
next begins; a cross-phase lever (an overlap, a reorder around a barrier, a parallel form) is taken only after every
phase it composes is at its floor, sparse and dense.

## Building a budget

1. Name the kernel's PHASES as its source does: each phase a `//:` heading in the kernel body (a device function is its
   own phase), so the budget and the code share one outline.
2. Each phase's TRIPS per unit of work on each cell, from the kernel's spec -- a lane-divergent loop at the warp's
   longest lane, never the mean.
3. Each trip's instructions by warpline's opcode classes (`warpline.checker.model.INSTRUCTION_CLASSES`: tensor, shared
   load, shared store, shared atomic, global, shuffle, pack, conversion unit, float, select/compare, integer/address,
   control), read from a build's SASS where the form is new (`bazel run @warpline//:cli -- manifest <binary> --text
   --kernel REGEX`, or `bazel build //csrc/fsla:<unit>_sass`).
4. The line is trips x instructions by class, per step plus each per-digit and per-window cost over the steps it
   amortizes across; the budget states it, its `wavefronts` line and each component's peak live registers
   (`registers`) before the code.
5. HOIST BY FREQUENCY: every value is computed at the outermost level its inputs allow -- once a kernel, a window, a
   digit or list, a token, a step, an element -- and never again below it, within the register line
   ([registers](registers.md#budgeted-per-phase)).

## Checking it

A budget line that counts a build's text, not a launch's trips (the carry's: `tools/budgets/carry.json`) is read from the shipped library's
SASS by `bazel run //tools:budget_sass -- --so <the library's _C.abi3.so> --out tools/budgets/carry.json`, the region ledger's attribution
with no profiler dump, and run again after a change to the carry's sources; its `trips` and `about` prose stay the file's own.

`tools/region_ledger.py` attributes a launch's executed instructions to its components against the budget file, so a
miss is a component and a form rather than a total: the profiler's SourceCounters of one launch mapped to source lines
(the library builds carry `-lineinfo`); an inlined helper's instructions land on its own lines. It reads the one function
`--kernel` names. Every entry is classified: (a) inherent, the design's own cost near its floor; (b) the mechanism right
and its implementation above its floor -- fix to the floor; (c) work the cell does not need. Instruction counts never
stand alone: time, IPC and stall reasons go beside them ([measuring](measuring.md)). Every run prints warpline's
standard counters (`warpline.floor.metrics()`): instructions by pipe, shared traffic by kind, L2 sectors, each pipe's
busy share and the stall reasons; a kernel over 1.3x its floor names the stall that holds it. A free-running CTA is timed
by its span against the busiest scheduler over all windows.

## Correcting it

A restated budget names the form or count that was wrong in the commit that reads it. Operations get counted where
instructions are paid: a `redux.sync`'s move back from a uniform register, a run-time-indexed counter as a
compare-select-add a word, both sides of a lane-dependent select.

## Forms

The cheapest known form for recurring jobs; a budget line names the form it uses, or why it departs.

| job | the form |
|---|---|
| a maximum over values held in different units (scaled exponents) | integer keys: the fp32 bits plus the unit's shift in the exponent field, compared as integers |
| a reduction across warps into a slot an item | one shared atomic (max, add) a lane at the item's slot, then one wide load of a lane's slots |
| an address at every access of a level | a base held for the level plus compile-time offsets; a lane's constants held (an empty `asm volatile`) |
| a lane's several words into shared memory | the widest store the layout allows |
| a stream's per-step scalars | in the record riding the stage copy, read lane-ready |
| fp32 to integer | one FFMA adding 1.5 x 2^23, a pair packed by one PRMT |
| an accumulation into shared memory from many lanes | the 32-bit integer `red.shared.add` |
| a branch on loaded data around collectives | a vote (`__any_sync`), a loop bottom-tested on it |
| a value every lane needs from a warp reduction | `__reduce_*_sync` |
| an output row summed into global memory | one atomic add of the row's whole 128-byte line, from warps that do nothing else |

How a job is written, and what ptxas does with the other form (each read off a build's SASS, notices or checker):

| the job | written this way | the other way, ptxas |
|---|---|---|
| a choice between two loads into the same registers | one load whose arguments are selected (`last ? next : cur`) | a branch with a load in each arm, both arms' address arithmetic and a convergence barrier |
| a load a lane may not need (`cond ? load(a) : 0`) | the load unconditional at an address inside its object, its value selected | a branch around the load and a convergence region |
| a word only one lane need store | every lane stores the same word to the same place | a branch and a convergence region around the store |
| a predicated store or copy whose address only live lanes need | the address formed unconditionally, the instruction unpredicated where its dead form is harmless (a `cp.async` reading nothing and zero-filling) | the address formed under the predicate and a branch around both, even from `@p` in inline assembly |
| a loop bounded by a kernel argument read through a register index | unrolled to the bound's static maximum, an iteration past the argument dropped | a convergence region around the loop |
| a loop over a CTA's sums bounded by the warp's own index | unrolled over the CTA's static trips, predicated | a convergence region a loop, and a stack frame |
| a value a lane derives once and uses every trip | held: an empty `asm volatile` hides its derivation | rematerialized from `S2R` at every use |
| a role's order around a global load | the loads issued, then the role's arithmetic and stores, then the loaded values' use | the use straight after the issue holds the warp for the load's latency (`load_in_trip`) |
