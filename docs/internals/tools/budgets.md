# Instruction budgets: the method, the prices, the ledger

KERNEL_STANDARDS [§29](../../KERNEL_STANDARDS.md#s29) asks for every kernel's instructions to be budgeted by opcode
class before code. This page is how a budget is built, checked and corrected, and holds the two pieces of data the
method runs on: the PRICES of the primitives kernels are written in, and the LEDGER of stated budgets against measured
counts. A lab states its budget with `Bench::budget` (per MMA, or per declared unit with `Bench::units`); a production
kernel in `tools/budgets/<kernel>.json`.

## Building a budget

1. Name the kernel's PHASES as its source does: each phase is a `//:` heading in the kernel body (a device function is
   its own phase). The ledger attributes instructions by these headings, so the budget and the code share one outline.
2. For each phase, its TRIPS per unit of work on each cell, from the experiment's mirror (its `.inputs.py`) or the
   facts it stands for -- a lane-divergent loop at the warp's longest lane, never the mean (§29.12).
3. For each trip, the PRICE: the primitives the phase is written in, each from the table below for the architecture.
   A primitive missing from the table is compiled alone and its SASS read (`tools/lab.py sass`) before it is priced;
   it then enters the table with the experiment it was read from.
4. The line item is trips x price, by class; the budget is the sum, stated before the code (`Bench::budget`).
5. A production kernel's budget also states, before the code, each component's peak live registers (`registers`,
   gated by `tools/life_ranges.py --budget`, [`life_ranges.md#budget`](life_ranges.md#budget)) and, per cell, each
   ledger phase's predicted cycles a warp a window (`phase_cycles`, to be gated by the family's phase ledger, which is owed: none exists yet):
   KERNEL_STANDARDS §32.

A COMPONENT is a definition the region ledger's function map finds (`tools/region_ledger.py`): a function, a struct or a struct's method, nested structs included; a kernel whose device code is a class over its plan (the intra's `IntraAt<Walk<B>>`) keeps its components by their own names.

## Checking it

A lab row's record (`tools/lab.py sample`, `bazel build //measure/lab:<experiment>.store`) gates the executed counts by class (ncu's per-opcode counts of the first launch, its counted action's). When
a kernel is over, `tools/lab.py ledger <experiment> [--kernel REGEX]` attributes the executed instructions to its
phases, so the miss is a phase and a price rather than a total. The attribution is ncu's SourceCounters of one launch
mapped to source lines (the lab builds carry `-lineinfo`); an inlined helper's instructions land on the helper's own
lines, so a helper is a phase of its own.

`tools/region_ledger.py` maps a production launch's samples the same way, over the one function `--kernel` names: a
member holding several (a carry arm holds the carry and its plan pass) is refused without it, since offsets restart in
every function and two functions' frames would overwrite each other's.

Every ledger entry is classified (the method `tools/region_ledger.py` applies to production kernels):
- (a) inherent: the design's own cost, near its floor;
- (b) the mechanism is right and its implementation above its floor -- fix to the floor;
- (c) work the cell does not need.

Instruction counts never stand alone: time, IPC and stall reasons go beside them (§21).

## Correcting it

A restated budget names the price that was wrong and corrects the table in the same commit; a restatement that
corrects no price is a guess replaced by a measurement, and teaches the next budget nothing (§29.13). The ledger below
records each lab's stated line against its measured count.

<a id="prices"></a>
## Prices

SASS instructions per use, sm_86 (ampere branch, unreproducible here) (ptxas of the pinned toolkit), with where each was read. A price is the instructions
the warp issues; a rate (cycles) belongs to `measure/rates.json` and its labs (the rates it holds:
[hardware.md](../common/hardware.md#shared)), and a lab prints each pipe's measured
busy share ([pipe_counters.md](pipe_counters.md)).

| primitive | price | read in |
|---|---|---|
| an offset held two to a register (16-bit halves) and unpacked at its use | 1 a half (`LOP3` low, `SHF`/`LEA.HI` high) | the carry's fold, sm_90a (the fold's deleted part harness's build: 4 an issue for its 2 rows' 2 levels) |
| a step's shared-memory descriptor moved to uniform registers | 2 (`R2UR` a word) a step whose descriptor is not uniform-formed | the carry's fold, sm_90a (the fold's deleted part harness's build) |
| a block's issue dispatched by a uniform switch (`uniform_switch` over a run-time block, the step's edges inside each case) with its count's exits (`if (i >= issues) break` an unrolled issue) | ~8 an issue: ~4 the switch's compares and branches to its case, ~3 the exit's compare and branch, 1 the join | the carry's fold, sm_90a (the fold's deleted part harness's build, `issue_on` in `fold_slot`) |
| a warp reduction (`__reduce_*_sync`) used by every lane | 2: `REDUX` + a move from its uniform register | `color_union` |
| a warp collective inside a loop ptxas cannot prove convergent | +1 `BRA.DIV` per collective | `color_union` |
| a conditional single-lane or selected-value store (`if (lane == 0)`, `in ? a : b`) | +3-4: `BSSY`, `BRA`, `BSYNC` | `color_union` |
| a lane-dependent select between two expressions (`lane & s ? f(x) : g(x)`) | both expressions, predicated | `color_union` |
| a counter bumped by a uniform index into k registers | k x (compare + select + add) | `color_union` |
| a 32 x 32 bit transpose by shuffles | 5 x (rotate + mask + `SHFL` + merge) = 20 | `color_union` |
| a shared-memory address through `tile_at`'s XOR swizzle with a runtime row | 3 | `color_union` |
| a lane-divergent loop | its body x the warp's longest lane | `color_union` |
| a shared-atomic claim on a digit, withdrawn on failure | ~10 per digit per pass (claim, compare, withdrawal, full mark) | `color_union` |
| ptxas's additions around `cp.async`: three never-executed `LDS` before each `LDGSTS`, the loop's exit `CALL`, alignment `NOP`s, `UIADD3` fillers between dependent MMAs | as counted | `read_image` |
| sm_90a: a gathered 16-byte copy by its row (`gather_wide`: the row by its stride on a 64-bit base) | 4: `IMAD.WIDE.U32` and the 64-bit add (`IADD3`, `IMAD.X`; ptxas splits the multiply-add) + `LDGSTS`; by a 128-byte line, `LEA` + `LEA.HI.X` (3) | the carry's supply (the supply's deleted part harness's SASS, [`../carry/carry_supply.md`](../carry/carry_supply.md#budget)) |
| sm_90a: ptxas's three never-executed `LDS` before an `LDGSTS` | at a block's first copy after a shared load or a join, not every copy: a run of copies in one block shares them | the carry's supply |
| sm_90a: a lane-uniform guard on a copy (`if (count > 32)`) inside a slot's copies | a branch and the three `LDS` again after it; compiled as two forms of the copies, none | the carry's supply |
| sm_90a: a reader's two output lines from its 2-byte place in a read slot (`num` a 64-channel row, `den` a word: a 32-bit row, two widening multiply-adds) | ~13: the place's `LDS.U16`, its token and head (`LOP3`, `LEA.HI`), the row (`VIADD`, `IMAD`), each line's 64-bit address (`IMAD.WIDE.U32` and its add, `LEA` + `LEA.HI.X`), the lane's channel pair (`LEA` + `IADD3.X`) | the carry's readout (the readout's deleted part harness's build, [`../carry/carry_read.md`](../carry/carry_read.md#budget)) |
| sm_90a: a staged row's offset turned by an XOR of its 16-byte pieces (`staged_turn`), a k-step's loads | 1 an address (`LOP3`), ~4 a readout k-step | the carry's readout (the readout's deleted part harness's build) |
| sm_90a: a warp's adds skipped where its rows are all past a count (a vote on the warp-uniform test, the adds unpredicated inside) | 2 (`VOTE.ANY`, the branch) and the test's `ISETP`; a predicate on each `RED` instead is a branch and a convergence region an add | the carry's readout |
| a 4-lane reduce-scatter of 4 values (lane `t` ends with value `t`'s max over its quad) | 12: 3 `SHFL` + 6 `SEL` (which value each lane keeps and sends) + 3 `IMNMX` | `post_keys` (production, 2026-11-01) |
| a per-slot fact handed to the slot's lanes (a lane forms it, a step reads it) | 1 `SHFL` a fact a step + 1 `IADD3` (the step's source lane) | `drain` (production, 2026-11-02) |
| a 64-bit address from a 32-bit word offset (`word_at`) | 2: `LEA` + `LEA.HI.X` (ptxas turns `mad.wide` by an immediate 4 into the shift-adds) | `drain` (production, 2026-11-02) |
| sm_90a: a state page's channel deposited and re-rounded (`fsla::state_page`'s `mantissa8`, a multiply-add, `mantissa`, the pack) and read back from its rounded value | ~13 a channel: 2 `I2FP` (the stored mantissa, the rounded one), 2 `VIMNMX` (the clamp), 1 `FMUL` (the scale), 1 `FFMA`, `F2I`, ~2 `PRMT` and a read `FFMA` | the decode step's SASS, arm (64, 2, 1) ([`../decode/decode_kernel.md#sass-read`](../decode/decode_kernel.md#sass-read)) |
| sm_90a: an element of a `[B, 1, heads, w]` operand view by its 32-bit strides (a `Span`), the view chosen by the warp (a computed address into the parameters) | ~11: 4 `LDC` of its fields and 2 of the address, 3 `IMAD`, the 64-bit add (`IADD3` + `LEA.HI.X`) | the decode step's SASS, its stage ([`../decode/decode_kernel.md#sass-read`](../decode/decode_kernel.md#sass-read)) |
| sm_90a: a one-lane global atomic `add` (a ticket, a join), however written: `if (lane == 0) atomicAdd`, a predicated `atom` in inline assembly, or an `atom` every lane issues adding 0 but the lead | ~10 and a convergence region (`BSSY` + `BSYNC`, or a `BRA.DIV` and its fallback's): the assembler aggregates the warp's lanes into one atomic, and its broadcast `SHFL` waits on the round trip four instructions on, wherever the source reads the value: ONE ROUND TRIP EXPOSED (~700 cycles unloaded, the decode step's setup row; loaded, its share of the 64-head rows' ~4.7K-cycle trip unmeasured) | the decode step's SASS and its stamped rows |
| sm_90a: a decode visit's prologue (its stage's global round trip, its lists, its terms, three CTA barriers) | 2,000 to 3,000 cycles, the measured span (`decode_step`'s stamps) | the decode step's stamped rows |
| sm_90a: a GPU-scope fence, acquire-release (`fence.acq_rel.gpu`, `ops::device_fence`) or sequentially consistent (`__threadfence`, `fence.sc.gpu`) | 4 instructions either: the memory barrier (its acquire-release or its sequentially consistent form), two error barriers and an L1 invalidation; its time a wait on the thread's outstanding memory operations, at most a round trip -- priced so in the decode step's finish, the two forms' difference unmeasured | the decode step's SASS (`timed<64, 2, 0>`) |
| sm_90a: a one-lane global take read later (`atom.inc` with a limit below `2^32 - 1`, predicated in the instruction, its old value written into the register the source carries) | ~4 and a branch region (`BSSY` + `BSYNC`); no aggregation, so the round trip is waited on only by the value's first reader | the decode step's SASS (`timed<64, 2, 0>`: the walk loop's one wait on the take's scoreboard is the next block's `SHFL`) |
| sm_90a: a static shared tenant (`SmemLayout`'s `Fixed`) addressed inside a loop at ~110 registers a thread | ~6 for two tenants a trip: the CTA's window (`S2R SR_CgaCtaId`, `MOV`) and each tenant's offset (`VIADD` + `LEA`), formed again each trip rather than held. Addressing the tenants from the layout's symbols changes nothing; holding their shared addresses (an empty `asm volatile`, the form below) saves 1 there and costs the arm 16 and 3 registers, the window formed again for the control words | the decode step's open + resolve ([`../decode/decode_kernel.md#sass-read`](../decode/decode_kernel.md#sass-read)) |
| sm_90a: a predicated global load whose address is guarded (`from + (live ? i : 0)`), a trip of a fixed-trip staging loop | ~12: the guard's compares and select, the 64-bit add (`IADD3` + `LEA.HI.X`), the load -- the select kills the immediate offset; unguarded (a predicated-off load reads nothing) it is 2: the compare and the load at `[base + imm]` | the planning launch's writers' SASS ([`carry_plan_kernel.md`](../carry_plan/carry_plan_kernel.md#budget), 2026-11-29) |
| sm_90a: a shared store whose staged place is a select between two layouts evaluated a trip (`staged_at`'s wide or narrow row) | ~13: the select compiled as a branch a trip and the row and digit recomputed; formed once as a first place and a stride it is 3 a trip (compare, `IMAD`, `STS`) | the same |
| sm_90a: a lane's OR over a run of digits in shared memory, a digit a trip of an `unroll 1` vote loop | 10 a digit and one exposed `LDS` latency (~40 cycles) a digit; four a trip from one base, 26 a trip of four and one latency | the same |
| sm_90a: a `wgmma` step's two shared-memory descriptors formed on the vector path (a kernel at ~232 registers a thread: ptxas does not keep them in uniform registers) | 4 `R2UR` a step (two 64-bit descriptors) and ~2 for the low words' adds: at 64-column steps a 256-wide class is 16 steps a stage, 64 `R2UR` | the producer's projection (`produce_skeleton`'s SASS, [`../produce/produce.md#projection`](../produce/produce.md#projection)) |
| sm_90a: the ring's shared-memory base inside a K-loop at ~232 registers a thread | ~10 a trip: ptxas rematerializes the CTA's shared window (`S2UR SR_CgaCtaId`, its `ULEA`) and the stage's slot rather than hold them | the producer's projection (`produce_skeleton`'s SASS) |
| sm_90a: predicated global loads at a lane's base and immediate offsets, many held at once beside ~128 accumulators (~230 registers live) | ~4 a load, not 2: ptxas re-forms the 64-bit address under each predicate (`LEA` + `LEA.HI.X`) rather than hold the base, and the held loads are the kernel's register peak; staged through a shared row instead (a thread's pair stored, a rendezvous, a pair a shared load at the lane's base and an immediate) it is ~1 a pair and the peak falls by ~35 | the producer's bias (`produce_skeleton`'s SASS and live ranges, [`../produce/produce.md#projection`](../produce/produce.md#projection)) |
| sm_90a: a bf16 pair product into fp32 from shared memory (a 16-byte chunk of each operand) | ~30 a chunk pair: 2 `LDS.128`, 16 conversions (`SHF`/`IMAD.U32` a low half, `LOP3` a high), 8 `FFMA`, the chunk's swizzled address (~4) | the producer's gain part (`produce_skeleton`'s SASS, [`../produce/produce.md#gain`](../produce/produce.md#gain)) |
| sm_90a: warp collectives after a branch ptxas cannot prove warp-uniform (a role chosen by `tid`, a share's end by its tokens, a count read from a runtime-indexed parameter) | a `BRA.DIV` guard and a whole divergent fallback copy of the code to the next point of proof, each collective a `WARPSYNC.COLLECTIVE` there, and the fallback's spills: ~8K of the producer's 30K instructions; each such branch taken on a vote (`VOTEU`, warp-uniform) instead removes them | the producer's format (`produce_skeleton`'s SASS: 30.2K -> 22.1K, every variant spill-free) |
| sm_90a: a level's digit and its mask bit by ballot (the producer's format, a value of a quad's token pair) | 5: the digit's FFMA, the pad token's select, the nonzero compare, the ballot, the lane group's select of its slot; a block a token 7 more (3 `PRMT` pack, 2 `SHFL` + 1 `PRMT` line word, the store); with the lo byte +2 a value and +4 a block a token | the producer's format (`produce_skeleton`'s SASS) |
| sm_90a: a value slot of the producer's value job (a channel pair a token: the bf16x2 pack, the 4-byte store under the span and the token, `|v| c`) with its share of the scattered sum | ~11 at the exact class (the token guards, the store addresses); ~17 a slot where the class is twice the span (the dead half's guards and selects) | the producer's values (`produce_skeleton`'s SASS) |

<a id="forms"></a>
## Forms

The cheapest known form for each recurring job, what it costs and where that was measured. A budget line names the
form it uses, or why it departs (KERNEL_STANDARDS §29.15); a form found cheaper replaces its row in the commit that
measures it. Pipe cycles are an SM's, from `measure/rates.json` and the labs ([hardware.md](../common/hardware.md#sources)).

| job | the form | its cost | measured in |
|---|---|---|---|
| a maximum over values held in different units (scaled exponents) | integer keys: the fp32 bits plus the unit's shift in the exponent field (zero the least key, the shift clamped), compared as integers | an integer add and max a value, no conversion | `handoff` |
| a reduction across warps into a slot an item | one shared atomic (max, add) a lane at the item's slot, then one wide load of a lane's slots | an atomic instruction's one wavefront 1.45 pipe cycles at 8 warps (1.17 at 16); one `LDS.128` for four slots | `handoff`, `data:records/fsla/measure/lab/smem_rates.run/20261115T223226Z-d0b5016e/output.json` |
| an address at every access of a level | a base held for the level plus compile-time offsets (§29.3); a lane's constants held (an empty `asm volatile`) | 0-1 instructions an access | `read_image`, `handoff` |
| a lane's several words into shared memory | the widest store the layout allows | a 4-byte store 1.45 pipe cycles a wavefront at 8 warps (1.17 at 16), 8 or 16 bytes ~1.0-1.13 | `data:records/fsla/measure/lab/smem_rates.run/20261115T223226Z-d0b5016e/output.json` |
| contiguous global rows into shared memory | `cp.async.cg` | 0.26 pipe cycles a 128 B (`.ca` 1.25 at 16 bytes a lane, its 4- and 8-byte copies NOT MEASURED: the record's narrow forms; a load into registers 1.11-1.18 and its registers in flight) | `data:records/fsla/measure/lab/smem_rates.run/20261115T223226Z-d0b5016e/output.json` |
| a stream's per-step scalars (coefficients, tokens, entries) | in the record riding the stage copy, read lane-ready | one 8-byte load a lane a step | `row_stream`, `read_stream` |
| a pad in a stream | not copied: its zero coefficient cancels the stale row | nothing | `row_stream` |
| fp32 to integer | one FFMA adding 1.5 x 2^23, a pair packed by one PRMT (§29.6) | 1.5 instructions a value, the FMA pipe | `read_image` |
| an accumulation into shared memory from many lanes | the 32-bit integer `red.shared.add` (their only native shared atomic add) | 1.45 pipe cycles an instruction at 8 warps (1.17 at 16), a cycle a wavefront when lanes share a bank | `read_image`, `data:records/fsla/measure/lab/smem_rates.run/20261115T223226Z-d0b5016e/output.json` |
| a branch on loaded data around collectives | a vote (`__any_sync`), a loop bottom-tested on it (§29.9) | no convergence barrier | `read_image` |
| a value every lane needs from a warp reduction | `__reduce_*_sync` | 2 instructions (its uniform-register move) | `color_union` |

HOW IT IS WRITTEN (sm_90a, ptxas of the pinned toolkit): what the compiler does with a way of writing a kernel,
each read off a build of the experiment named -- its SASS, its notices, or the lab's refusal.

| the job | written this way | written the other way, the compiler | read in |
|---|---|---|---|
| several asynchronous steps with register operands | every step's operand in its own registers, all written before the group's first step | a register written between two steps that read it makes it wait out the earlier step (the steps serialized); with too few registers for the sets it serializes them all (C7512) | `carry_window` (the readout at 80 and at 72 registers a thread) |
| an accumulator's first step of a trip | the step writes the accumulator whole (its add flag off); nothing is cleared | a cleared accumulator inside a role's branch serializes the steps that follow (C7520) | `data:records/fsla/measure/lab/readout_role.run/20261112T050826Z-294aea64/output.json`, `carry_window` |
| a loop of global accesses at distinct addresses (a batch's loads, a chunk's adds) | rolled over its batches (`#pragma unroll 1`), a batch's few accesses unrolled inside | unrolled whole, every access's 64-bit address is formed ahead and held: local memory at the role's count (64 adds: a 144-byte frame) | `carry_window` (the drain of one warp, the producer's batches, the 40-register roles) |
| batches alternating two register halves | the outer loop rolled in steps of two, the half an unrolled inner index | a half chosen by a rolled loop's index is a runtime index into registers: local memory | `carry_window` (the producer's two batches) |
| a choice between two loads into the same registers | one load whose arguments are selected (`last ? next : cur`) | a branch with a load in each arm: both arms' address arithmetic, and a convergence barrier | `carry_window` (the producer's parts) |
| a load a lane may not need (`cond ? load(a) : 0`) | the load unconditional at an address inside its object, its value selected | a branch around the load and a convergence region | the decode step (its lists and terms) |
| a word only one lane need store (`if (lane == 0) w = x`, a header entry by its group's first lane) | every lane stores the same word to the same place | a branch and a convergence region around the store | the decode step |
| a predicated store or copy whose address only the live lanes need | the address formed unconditionally (inside the object), the instruction unpredicated where its dead form is harmless: a `cp.async` reading nothing and zero-filling unread bytes, or repeating the last chunk | the assembler forms the address under the predicate and branches around both (a convergence region), even from `@p` in inline assembly | the decode step (its pieces and whole atoms) |
| a loop bounded by a kernel argument read through a register index (a level's chunks by `widths[stored[s]]`) | unrolled to the bound's static maximum, an iteration past the argument dropped | a convergence region around the loop, kept with its count broadcast from lane 0 | the decode step (its lists) |
| a loop of stores or reductions over a CTA's sums bounded by the warp's own index (`for (i = 32 w + lane; i < n; i += threads)`) | unrolled over the CTA's static trips, predicated | a convergence region a loop and, at `(32, 3, 8)`, a stack frame | the decode step (its finish's sums and zeroing) |
| a value a lane derives once and uses every trip | held: an empty `asm volatile` hides its derivation | rematerialized from `S2R` and its arithmetic at every use | `read_image`, `carry_window` |
| a role's clock in a role short of registers | the start stored as it is read | a held 64-bit start costs two registers for the role's whole span: the last spill of a 40-register producer and drain | `carry_window` (the five-warpgroup row) |
| values published for another warpgroup's step | the tile's major chosen so a 16-byte line is one thread's own values, packed by `PRMT` | a line that is eight lanes' values is eight 2-byte stores a line: 32 store instructions a thread where 4 do | `carry_window` (the image) |
| a role's wait for work | at its barrier, the poll SUSPENDING (`mbarrier.try_wait`) | a plain `test_wait` loop spins a test and a branch a trip and loses 2 to 3% of the composed window (the lab's page holds the session's cycles) | `carry_window` |
| a readiness test a warp branches on | one vote of the warp | each lane's own read of the barrier under a collective is a lane-divergent branch the SASS cannot rule out | `carry_window` (the serve warps, removed) |
| registers given to a warpgroup's roles | one `setmaxnreg` a whole warpgroup, first in the role's branch | two counts inside one warpgroup compile clean and hang the CTA on the device | `carry_window` (the per-warp row, removed) |
| a role's order around a global load | the loads issued, then the role's arithmetic and stores, then the loaded values' use | the use straight after the issue holds the warp for the load's whole latency (`LOAD_IN_TRIP`) | `carry_window` (the producer), `load_rate` |

THE HOPPER CARRY'S FORMS (sm_90, an H100), each beside the form it was measured against:

| job | the form | its cost | measured in |
|---|---|---|---|
| scattered global rows into shared memory, each its own request | warps' own loads, 16 bytes a lane and four rows an instruction, then stores; a producing warp holds TWO batches of 32 entries where the lean readout frees it the registers, one otherwise | 3.5 cycles a row from four warps, 10.6 from one (a row a lane's 4 bytes: 8.5 and 33.0); a warp's rate rises with the entries it holds up to about a batch | `load_rate` (record `data:records/fsla/measure/lab/load_rate.run/20261112T053432Z-1be3338f/output.json`), `value_gather` (record `data:records/fsla/measure/lab/value_gather.run/20261112T050823Z-259d5810/output.json`), `carry_window` (record `data:records/fsla/measure/lab/carry_window.run/20261118T222237Z-5dbd39e4/output.json`) |
| an output row summed into global memory | one atomic add of the row's whole 128-byte line, from warps that do nothing else | 12.2 cycles a line a warp alone on the SXM, 10.2 on the PCIe card, and with every SM adding some 10 an SM: the card's
limit, some 13 lines a cycle, a vector add's lines the same; the issuing warp is held until the SM passes the add | `data:records/fsla/measure/lab/add_rate.run/20261115T223232Z-1d3a5b7b/output.json`, `carry_window` |
| a register state published as a wgmma's shared-memory operand | the major whose 16-byte line is one thread's own values (K-major for a fold's accumulators) | 4 stores a thread a tile group; a few percent of a window (the page's row with the image's stores out) | `carry_window` |
| registers moved between a CTA's roles | `setmaxnreg`, one count a whole warpgroup, each role's body in its own branch; the counts sum to what the kernel enters with, which goes by whole warpgroups (128 a thread at 512 threads, 96 at 640) | about 200 cycles a warp, once | `data:records/fsla/measure/lab/reg_trade.run/20261111T044002Z-68cff01d/output.json`, `reg_five` (record `data:records/fsla/measure/lab/reg_five.run/20261113T002849Z-abe7c49c/output.json`) |
| the register A operands of several asynchronous steps | TWO sets reused (depth 2, KERNEL_STANDARDS 4's two stages), a digit's steps a commit group, the freed 16 registers a thread to the producers, which then hold two batches; with suspended waits the fastest composed form | 4 words a thread a set held through its group's wait; the extra commit groups' round trips, paid back by the producers' second batch: the two are NOT ISOLATED from each other | `carry_window` |

FORMS THAT LOST there or bought nothing, with what each was measured against (a row stays until a later measurement
overturns it; one that says NOT ISOLATED or OPEN is open). The cycles are on each lab's page, which a session
re-measures whole; a row here states the size of the difference, not the session's figures:

| the form | what it lost to | by how much | measured in |
|---|---|---|---|
| a scattered row by the bulk copy engine, one request a row | four warps' own loads | several times the cycles a row | `data:records/fsla/measure/lab/state_move.run/20261111T200624Z-c185b6a1/output.json`, `value_gather` |
| four producers each holding one value instruction's four entries (40 registers a thread) | two producers each holding a batch | slower on the fold's side alone, with twice the warps | `carry_window` |
| the readout adding its own rows after its steps | two drain warps beside it | the window 4 to 7% longer across records: its adds hold it, and the window becomes the readout's | `carry_window` |
| every step's A in its own registers, one commit group of 8 (depth 8) | two sets reused with the registers to the producers | 1 to 4% composed with suspended waits across records (NOT ISOLATED from the producers' second batch); depth 8 stands only where no one can use the 16 registers | `carry_window` |
| the den's fold as a step a list, A a tile of ones in the list's row (16 steps a window, a 17th accumulator set of 8) | the coefficients as A -- 8 lists' bricks on 8 digits by a descriptor a pool tile apart -- and B a column of ones: four 8-column steps a window into 4 registers a thread | an eighth of the composed window: the 17th set does not fit a 160-register fold, which took 168 from the producers | `carry_window` (the losing form's session is the experiment's at an earlier commit; its record was replaced) |
| an image tile pitch of an even count of lines | an odd count | 5% of the composed window: a warp's lanes store to four tiles two apart, and two of them share banks | `carry_window` |
| a fifth warpgroup (640 threads) of serve warps | four warpgroups (512) | the window a tenth longer: 61,440 registers leave the serve warps 40 a thread | `carry_window`, `reg_five` |
| a role's long wait as a plain polled `test_wait` loop | the suspending poll (`mbarrier.try_wait`), or a sleep at a named barrier | 2 to 3% of the composed window; the suspending poll is the faster replacement (the sleep buys under 1%) | `carry_window` |
| the readout's coefficient bytes as 4-byte loads, a lane the word it needs (8 instructions a chunk of 64 tokens) | one wide load a warp a chunk, a lane a row's 16 bytes, relaid through the warp's scratch | the wide load is the read side alone without those loads; composed the two are within a session's noise | `carry_window` |

<a id="ledger"></a>
## Ledger

Stated lines against measured counts, by lab. A miss over 1.3x means the table was wrong somewhere; its correction is
the entry's last column.

| lab | stated | measured | correction |
|---|---|---|---|
| the carry's fold, an issue (static, the fold's deleted part harness's build, sm_90a) | ~71 | ~85 one share block, ~92 two | the offsets' unpack (4: the price above, held packed for the fold's fit at 184), the descriptor's `R2UR` pair (2: above), the uniform switch's dispatch and the count's exits (~8 against the line's 3: the price above): restated ~85, 1.0 and 1.08 times |
| the carry's readout, a k-step and a slot (static, the readout's deleted part harness's build, sm_90a) | a k-step 48 wide, 40 narrow; a slot ~95 | a k-step ~56 wide, ~48 narrow; a slot ~155 | the read slots' turned rows, an XOR an address (~4 a k-step: the price above), the k-steps restated 52 and 44, 1.07 and 1.08 times; a reader's output lines ~13 a row, not ~5, and the row groups' votes (the prices above); the slot's head ~57 against ~40 (its scales' and the first expansion's addresses and turns): the slot restated ~131, 1.18 times |
| `read_image` readout (instructions an MMA) | ~9 | 18.7 -> 8.2 | the §29.9 source patterns; ptxas's additions priced above |
| `color_union` serial (a box-window) | ~45 a token + 1.15K | ~64 a token + 2.6K | `REDUX` moves, uniform-index counters, `BRA.DIV`; the fixed part itemized |
| `color_union` batched (a box-window) | 1.8K / 3.7K / 1.1K | 3.8K / 7.8K / 1.6K | the warp's longest lane, swizzled addresses, both-sided selects, conditional stores |
| `handoff` 16-byte form, integer/address (a CTA-window) | 960 | 1,085 -> budget 1,088 | each scale's float bits are one instruction (16 a warp), priced first as address forms a held base removes |
| the carry's hand-off at carry-alt-k4-256x256-T65536 (a CTA-window: keys, exponents, stores) | 4,360 | 4,431 | the exponents 10 -> 14 a warp: the two parities' addresses, the warp's sync |
| the decode step's whole written atom's trip (static, a leaf a lane group) | ~115 | 208 | a channel's deposit is ~13, not ~7: two conversions, the clamp and the scale (the price above) |
| the decode step's stage chunk (static) | ~26 | 88 | the operand views' 64-bit strides (the price above) and the side's view selected a chunk |
| the decode step's open + resolve (a position, `D` 2) | ~45 | 54 | two static shared tenants' bases formed inside the walk's loop: ~6 (the price above), the line ~51 |
| the planning launch's writers, an item at `w_l` 256 (issue cycles over four schedulers, 16 warps) | 180 (a memory operation one instruction) | ~2,840 (~710 a warp; the H100's 2.0 us an item at the design is 1.4 times that) | a guarded load ~12, a selected staged place ~13, the OR 10 a digit (the prices above); restated at ~1,900 (~480 a warp) |
| the decode step's claim (a position, its latency) | "hidden: used a position later" | a trip of ~4.7K cycles at the scattered-read cell (H100, `decode_step`, 64 heads) | the one-lane `add`'s aggregation exposes its round trip at once (the price above); the claim became a take of a block, read a block later (`decode_kernel.md#claim`) |
| the decode step's prologue (a visit: the stage, the lists, the terms, three barriers) | ~1,300 cycles | 2,000 to 3,000 (`decode_step`'s stamps: 2,028 at the setup, 2,825 at the scattered cell) | the stage's round trip, priced an L2 hit (~600): the card's global round trip measures ~700 cycles unloaded (the step's own atomics) and a DRAM read's ~1,015 (`data:records/fsla/measure/lab/clock_time.run/20261118T074318Z-3aaf9f55/output.json`), so the stage's is 700 to 1,000; and three CTA barriers, each the CTA's slowest warp's arrival, priced at nothing -- the price list's row for a visit's prologue is the measured span (above) until a stamped row splits the rest |
| the decode step's finish (a visit, after the slowest walk) | two barriers, one atomic round trip | 5.1K to 6.4K cycles (`decode_step`'s stamps) | the round trips in turn: the adds' fence, the join, the last visit's fence and reads, the next ticket, the exit's fence and count; a one-wave grid takes no ticket or exit count, a lone visit no join |
| the producer's projection at the cell, the 256-wide class (warp instructions a CTA) | ~7.0K (~22 a stage a warp) | ~25K (145 a stage a warp, built SASS; the bias 165 a job a warp) | the steps' descriptors' `R2UR` (64 a stage at 64-column steps) and the ring base rematerialized a trip (~10): the prices above; issue does not bind (~290 cycles a scheduler of a stage's 1,024-1,150) |
| the producer's value job at the cell (warp instructions a CTA) | ~1.7K (~215 a warp at the exact 64-wide class) | ~9.9K at the 128-wide class it took beside the gain's column (~1,240 a warp), then ~2.8K at its own 64-wide class once the gain moved to write level 0's job (~355 a warp) | a value slot ~11, not ~6: the token guards and a store's address a channel pair (the price above) |
| the producer's gain part at the cell (warp instructions a CTA) | ~3.3K (~104 a stage a warp) | ~3.8K (~119 a stage a warp, built SASS) | the chunk's swizzled address, ~4 a chunk pair (the price above) |
| the producer's format and masks at the cell, the 256-wide class (warp instructions a CTA) | ~32.6K (~1,020 a warp a job, the design's line written after the code) | ~39.5K with its helpers (~1,220 a warp a job, built SASS) | the block stores' uniform branches and their 64-bit addresses (~200 a warp a job); the divergent fallbacks it first compiled to (the price above) |
