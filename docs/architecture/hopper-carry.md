# The hopper carry: the design its kernel is built from

## What the library does today

<a id="today"></a>THE CARRY'S DEVICE CODE IS THE RULED FORM'S CTA, EVERY COMPONENT BUILT AT DEPTH 2 AND 64 CHANNELS, NONE RUN; THE LIBRARY
LAUNCHES IT through its op, `fsla.ops.carry.carry`, from a zero state ([`carry.md`](../internals/carry/carry.md)), and the labs compile it in their part
harnesses. The code is walked end to end,
every claim a string to search for, on its page ([`carry_kernel.md`](../internals/carry/carry_kernel.md#today)); this
section is the status, and the sections after it are the design the kernel is built toward, each form marked BUILT or
NOT BUILT against this one.

- BUILT: THE SKELETON ([`KERNEL_STANDARDS.md` section 19](../KERNEL_STANDARDS.md#s19)) -- [the CTA](#the-cta)'s four roles at their
  registers through the carry's entry, the fold's accumulators set aside first, the tenants at their sizes (the two fold rings, the
  readout's ring, the image and its den plane, the supply's word blocks and level tables: 225 KB), the rings' full and empty barriers, the image's two named-barrier edges, and
  [the folds' share of the tiles](#fold-share) -- so that each component is built into the shape it will live in
  ([`carry_kernel.md`](../internals/carry/carry_kernel.md)).
- BUILT, NOT RUN: THE LIGHT SUPPLY ([`carry_supply.md`](../internals/carry/carry_supply.md)) -- a (tile, window)'s list from the range words,
  64 a slot, each read head's in turn, the value lines and staged rows copied -- its part harness written
  ([`lab/carry_supply.md`](../lab/carry_supply.md)). ITS SASS PRICE is 5.6 warp instructions a listed token on the read ring
  and 7.3 on the fold's, 1.08 and 1.07 times its line restated from the price list (the first line, 2.2, priced a copy at about 3 and the lay at
  its mean), each (tile, head)'s range words preloaded a head ahead ([`carry_supply.md`](../internals/carry/carry_supply.md#budget)) -- and it builds at 64 registers a thread beside the
  readout's 80, not the table's 32 to 40 ([`carry_supply.md`](../internals/carry/carry_supply.md#registers)).
- BUILT, NOT RUN: THE FOLDS ([`carry_fold.md`](../internals/carry/carry_fold.md)) at depth 2 -- a slot's coefficients expanded from the staged
  bytes into register A, stepped on its value lines, the den the fragment sum, the image and its den plane published a window in the readout's
  order -- their part harness written, checking the image against the oracle's state ([`lab/carry_fold.md`](../lab/carry_fold.md)). ITS SASS
  PRICE about 85 warp instructions an issue (92 with two share blocks a fold) against a line of 71 restated to 85 with its causes, 1.0 and
  1.08 times; a publish about 197 a window a thread, which the desk does not price ([`carry_fold.md`](../internals/carry/carry_fold.md#budget)).
  It builds at 184 registers a thread, not 176 ([`carry_fold.md`](../internals/carry/carry_fold.md#registers)).
- BUILT, NOT RUN: THE READOUT ([`carry_read.md`](../internals/carry/carry_read.md)) at depth 2 -- a read slot's 64 readers' coefficients
  expanded from the staged bytes into register A, stepped on the image's rows and on its den plane (an 8-column step: the readout's den, the
  build's form) over the read tile's leaves, two compiled forms by the inner level's tile width, the sums added from registers on the fp32 line
  -- its part harness written, checking `num` and `den` against the oracle's readout ([`lab/carry_read.md`](../lab/carry_read.md)). ITS SASS
  PRICE a k-step about 56 warp instructions (the wide form) and 48 (the narrow) against lines of 48 and 40 restated to 52 and 44 with the
  read slots' turned rows (conflict-free staged loads), 1.07 and 1.08 times; a slot about 155 against 95 restated to about 131 with its causes,
  1.18 times ([`carry_read.md`](../internals/carry/carry_read.md#budget)). It builds in
  the readout's 80 registers (R0 to R76), its adds on the fp32 line ([the output's line](#output-line)).
- BUILT AND RUN ON AN H100 (2026-11-29, stored; [`lab/carry_plan.md`](../lab/carry_plan.md)): THE PLANNING LAUNCH ([the mask
  form](#mask-pass)) -- the carve's search in a kernel of its own once a call, writing the plan's record and the per-level range words into
  the workspace ([`carry_plan.md`](../internals/carry_plan/carry_plan.md)) -- and THE CARRY'S ENTRY as its dependent: the carry's arguments,
  its prologue as designed, each role's wait and plan read ([`carry_entry.md`](../internals/carry/carry_entry.md)), whose body the skeleton is.
- BUILT, NOT RUN: THE CARRY'S OP in the library, from a zero state -- its checks and refusals by name before any launch, the planning
  launch, the carry launched dependent on it ([`carry.md`](../internals/carry/carry.md)), its stamped variant's launch edges, its oracle
  tier and its perf-cell row written for a GPU session.
- NOT BUILT: the state at entry and exit, the CTAs of a wider value, a value width other than 64, and calls of depth 3 and 4.
- <a id="fold-registers"></a>THE FOLD'S REGISTERS DO NOT FIT BESIDE ITS ACCUMULATORS IN THE FOLD SUPPLYING ITSELF, WHICH IS WHY THE SUPPLY IS
  A WARPGROUP APART (Blake, 2026-11-29: "i remember why we wanted the supply warpgroup, its becasue we did not have enough registers even
  with the leaf-group mask pass"): the leaf-group fold's operand code wanted about 105 to 110 registers beside its 128 accumulators (the
  leaf-group supply's experiment, `data:records/fsla/measure/lab/carry_supply.run/20261126T012949Z-94fcac9b/output.json`); the form that
  answers it is [the light supply](#supply), which holds the schedule and builds no coefficient, and the skeleton holds the accumulators
  aside from the start ([`carry_kernel.md`](../internals/carry/carry_kernel.md#registers)).
- MEASURED of the parts that carry over (an H100): a scattered value line fetched by token index lands whole in 2.70 cycles a line a CTA
  with 16 warps issuing (`value_fetch`, record `data:records/fsla/measure/lab/value_fetch.run/20261125T044026Z-f8441cd2/output.json`); the listing's cost by live tokens
  ([`lab/carry_list.md`](../lab/carry_list.md)). THE FLOOR of the built kernel is NOT COMPUTED: no model of its timeline exists
  ([Target](#target)).

## The design

STATUS: THE RULED TARGET OF 2026-11-29, BUILT AT DEPTH 2 AND 64 CHANNELS FROM A ZERO STATE, NOT RUN ([today](#today)). The carry kernel is built from this page and then optimized as a
hill climb (Blake, 2026-11-23: "if we know the general design then we should just implement it and optimize it as a
hill climb rather than optimizing a lab kernel"). THE FORM (RULED 2026-11-29; Blake: "we need to drop the
concept of groups"): no groups, an execution tile a side, the coefficients register A on both sides, the values and the
image B. The code [today](#today) is not yet this form; the internals pages walk the code as it is. Every form says what it
stands on: RULED (a ruling of the owner's, with his words), MEASURED (a lab's page holds the record), DESK MODEL
(priced by the carry's desk model, [`measure/floors/carry_model/`](../../measure/floors/carry_model/desk.py): `desk.py` the cells, the box
and the tiles, `refine.py` the CTA's layout below, `layouts.py` the two supply layouts, held by `test_desk.py` in the gate, and reproduced by the C++ work function, `test_carry_work.py`;
its counts ESTIMATED, no H100 row yet), PROPOSED or TO TRY (the owner's direction, not a ruling), or OPEN.

What the carry computes is [`ARCHITECTURE.md` section 6.3](../ARCHITECTURE.md#63-the-carry--the-inter-window-term): a
window at a time, the readout of the state as of the window's start by the window's readers, into `num` and `den`,
then the fold of the window's writes into the state.

## The call's shape

- <a id="no-groups"></a>NO GROUPS (RULED 2026-11-29; Blake: "we need to drop the concept of groups ... the density
  tells you the average change in the number of tensor steps per minor loop ... and cant you apply this same heuristic
  to reaodut, in terms of balencing tokens into its M=64 granularity"). No side has a group size, a leaf group, a set
  or a least set: a CTA owns a BOX, and each side executes it by its own [execution tile](#the-execution-tile). The
  code holds no group.
- <a id="box"></a>THE BOX (RULED 2026-11-29): each CTA owns a carve of the state, an extent a level, in its fold
  warpgroups' accumulator registers for the call. The state is leaves x `d_v`, so THE LEAF BUDGET IS THE ACCUMULATORS
  OVER `d_v`: at `d_v` 64 the two folds' 2 x 128 threads x 128 accumulator registers are 512 leaves, at `d_v` 32 they
  are 1,024. The storage-innermost level gets at least 16 digits, so a CTA's leaves are whole pages
  ([`CONSTITUTION.md` R20](../CONSTITUTION.md#r20), R13).
- <a id="carve"></a>THE CARVE IS CHOSEN BY THE CARRY'S ONE COST MODEL (RULED 2026-11-29; Blake: "that sounds good to
  me, and the floor tests also keep us honest and ensure our model is actually accurate, which makes the carve work
  better"): an exhaustive search over the budget-filling box shapes -- the extents' product the leaf budget, the
  storage-innermost level at least 16 digits -- each priced with its sides' execution tiles by the carry's WORK
  FUNCTION on the card's rates, the least floor taken, the wave tail included. The work function is ONE C++ text,
  compiled for host and device (`carry_work.h`); the carve is computed on the device once a call into the
  workspace; the floor gate prices the same function through warpline, so the floor tests keep the model honest and a
  measured miss corrects the carve and the floor together. The desk model's Python (`desk.py`'s `best_box`) is the reference the C++
  reproduces cell for cell. BUILT: the work function and its search, `csrc/fsla/src/common/plan/carry_work.h`, the search run on the
  device once a call by [the planning launch](#mask-pass)
  ([`carry_work.md`](../internals/common/plan/carry_work.md)), the box of every cell of the desk's in every form it prices the desk's,
  its numbers within 1e-9 (5.8e-12 at most), held in the gate by `test_carry_work.py`; the box holds the state's storage-innermost
  level at 16 digits (R20), which the desk's search now holds too. THE CARD'S RATES COME FROM warpline's public facts module through
  fsla's hardware descriptor (RULED 2026-11-29; Blake: "then its fine for us to use those in our descriptor system"); the work
  function reads them through one accessor, `carry_card_rates()`, whose numbers are the desk's literal ones until the descriptor
  carries them (NOT BUILT). It needs warpline rows that do not exist yet: the combined shared-memory, the summed tensor and the L2
  adds rows. THE SEARCH'S COST ON THE DEVICE was PREDICTED from the build's SASS ([`lab/carry_carve.md`](../lab/carry_carve.md#prediction)):
  about 5,000 cycles a call at the design cell, 3,600 to 15,200 over the desk's cells; recounted at the current build, about 6,700 at the
  design and 5,300 to 19,300 over the cells. MEASURED on an H100 (the production body's stored record, sample
  `20261129T184046Z-772263-22500115`): 10,708 to 36,449 cycles, 14,331 at the design -- 2.3 to 3.0 times the first prediction on every cell
  (1.7 to 2.2 times the recount), the price that missed named only in part (every thread computes the cell before the factors; KERNEL_STANDARDS
  section 32.2): 5.4 to 18.4 us at the card's clock.
  The host's half is the arm, a CTA's leaves and the grid ([`prefill_launch.md`](../internals/common/plan/prefill_launch.md#the-launch):
  the channel share a stand-in rule, the box's leaves the share's budget). NOT BUILT: the matcher's comparison of arms (by
  `carry_call_floor`, the wave tail its; the arms' compiled facts from the registry), the floor gate
  pricing the function through warpline.
- A SIDE'S DENSITY on a level is its share of live digit-token pairs there, the prefill call's own input beside the
  masks; a density byte `b` is `(b + 1) / 256` of the level's digits (RULED 2026-11-29; Blake: "(b+1)/256 is fine
  then"), 255 every digit live ([`api.md`](../api.md#density)). A level-side whose activation cannot make exact zeros has
  no mask and is dense. The host reads no density ([`prefill_launch.md`](../internals/common/plan/prefill_launch.md);
  R24). THE DECLARED ASSUMPTION (RULED 2026-11-29; Blake: "yeah this is our declared assumption, its related to our idea
  that per level, the sparsity patterns are independent per digit"): within a level, the digits' liveness is
  independent given the density -- routing is randomly initialized, and nearness implies nothing -- so a tile's
  expected token list is computed from the density tensor alone.
- EACH SIDE HAS ITS OWN LOOP ORDER over the levels, by its own densities (Blake, 2026-11-25: "Obviously each side has
  its own loop order. That's why publish has to order the smem state in a different orientation than the registers"):
  the fold's by the write side's, the readout's by the read side's, and the image a fold publishes is laid in the
  readout's.
- ONE CTA A MULTIPROCESSOR (R15), a CTA a (box, batch-head). Where a call has more CTAs than the card has
  multiprocessors they run in waves (the carve prices the tail); carry CTAs meet each other only at the output's adds
  (R22). THE SCHEDULE -- which CTAs run together -- is OPEN: its form of 2026-11-25 ordered the write side's leaf groups
  and went with the groups. MEASURED (`data:records/fsla/measure/lab/drain_rate.run/20261112T015827Z-bc35ef7c/output.json`): a line of adds is 19.2 cycles into a
  CTA's own rows, 24.8 spread over a window, 46.7 with every CTA on the same 64 rows.
- THE WINDOW is the card's (1,024 tokens on hopper, provisional), global to every CTA.
- <a id="d-v"></a>THE VALUE WIDTH IS ON N (the owner's side note of 2026-11-29): with the values on B the channels are
  the step's N, whose granule is 8, so `d_v` is any multiple of 8 -- no 64-channel value tile and no zeroed channels
  -- and the box grows as `d_v` falls (at `d_v` 32 twice the leaves at the same 128 accumulator registers). DESK
  MODEL: at `d_v` 32 a step is `m64n32k16`, 24 cycles. <a id="channel-share"></a>A CTA'S CHANNEL SHARE IS AT MOST 64 TO START (RULED
  2026-11-30; Blake: "dv 128 why cant planner pick it in the right cases, anyway 64 max dv per cta is fine initially"): a head with
  `d_v` above 64 runs as slices of 64 channels, and the carve's share axis searches shares of at most 64. A 128-channel arm
  (`m64n128`, 256 leaves) is a later compiled form the planner then picks where it wins, once a register split and its shared memory
  fit. PRICED IN THE DESK MODEL (refine's square form, each share's best box, a write head's floor as its slices' sum): at `d_v` 64 the
  64-channel share wins at all eleven desk cells (32 channels in two slices 1.16 to 2.40 times, 16 in four 1.90 to 4.68); at `d_v` 128
  the 128-channel arm is 0.52 to 0.99 of two 64-channel slices at nine of the eleven and 1.43 times at the design cell, where the adds
  bind -- a leaf's coefficients expanded once for twice the channels, the box half the leaves so a reader's adds come from twice the
  boxes. What it would need: the readout's `m64n128` holds 64 sums a thread (about 112 registers against its 80, past the split), and a
  fold slot's value rows double (16 KB more over the fold rings, against 225 of 227 KB). NOT BUILT: the code's CTA takes 64 channels
  (`kChannels`), a head's other shares refused by name at the op's launch.

## The execution tile

EACH SIDE RE-CARVES THE BOX INTO AN EXECUTION TILE -- THE MINOR LOOP -- AND A MAJOR LOOP
OVER THE TILES (RULED 2026-11-29, with [no groups](#no-groups)). The tile grows in the side's density order, from the
density tensor alone:

- FREE UP TO THE STEP'S GRANULARITY: the fold's tile is its leaves on M, to 64; the readout's is its readers on M, to
  64, the G read heads of one write head counted together (they read one image).
- PAST IT, A TILE DOUBLES ALONG A LEVEL ONLY WHILE THE BINDING RESOURCE'S TOTAL FALLS: a doubling halves the tiles and
  grows each tile's token list by the expected union growth `g` from the density tensor (the [declared
  assumption](#the-calls-shape)); it is taken while the bound unit's total over the box falls.
- SKIPPING HAPPENS ONLY IN THE MAJOR LOOP: a tile with no live token in a window is not visited; inside a tile every
  listed token is stepped.
- DESK MODEL (`refine.py`): at the design cell (two levels of 256, write sparse on one level and the read side on the
  other) the box is 32 x 16, the fold tile 4 x 16 and the read tile 32 x 4; the fold tile is not capped by [the CTA's](#the-cta) register pool: the A
  ring is one three-buffer ring (12 registers) over every step's M blocks whatever the tile, and the cost model picks the
  tile (up to one fold warpgroup's 256 leaves, the dense cell's, below).

## What a CTA makes

THERE IS NO GATHER KERNEL (Blake, 2026-11-25: "if we can drop the gather that would be great. If it is actually
possible to do the in cta scatter loads for both sides it's ideal"). A carry CTA makes everything it uses, on both
sides -- its tiles' token lists, its value lines and its coefficients -- from the bundle's planes and the planning launch's range words ([the mask form](#mask-pass)).

- <a id="mask-pass"></a>THE MASK FORM IS THE PLANNING LAUNCH (RULED 2026-11-29, Blake's conditional pick fired by the repriced rows: "if
  it turns out the best mask form is the one i am biased towards, just pick it"): ONE LAUNCH A CALL, between the producer and the carry, runs the
  carve's search, writes the plan (the box, each side's tile) and the per-level range words for exactly the plan's ranges; THE CARRY LAUNCHES
  DEPENDENT ON IT (programmatic dependent launch) so that the search would hide behind the carry's prologue (measured, it does not: below); the supply consumes the plan, ANDing one range
  word a masked level a (tile, window) into the tile's list words, and the carry runs no search. It replaced the open choice between no mask pass
  (the supply reading the producer's masks itself) and a per-level mask pass (RULED 2026-11-29; Blake: "for mask, i recall saying we are either
  choosing between no mask pass, or per level mask pass, both of which supply will consume and convert into tokens and async loads for the other
  warpgroups to consume (readout is the only that needs acutal tokens, the rest just read the operands from smem)"): THERE IS NO PASS KEYED BY
  THE TILE and no line a tile. THE PRICE (DESK MODEL, `refine.py`'s `mask_rows`, its `plan_over_no_pass_us`; the launch at
  the H100 record `data:records/fsla/measure/lab/launch_gap.run/20261129T160255Z-875986-2955c04e/output.json`: a programmatic consumer's first read of the plan
  0.77 us after the producer ends eager, 0.51 in a graph, its prologue hidden behind the search): THE SEARCH DOES NOT HIDE (the pair's rows below,
  whose checks passed: the carry's prologue 0.42 us), so it is on the plan form's path and on no pass's alike, and the plan form's call is no pass's
  less the no-pass carry and plus the per-level carry, 0.77 us and past the search the writers' tail or its pass's floor, the larger (`desk.py`'s
  `writers_tail`: the default writers from the items, an item 1.3 us) -- lower on the four sparse cells of the 12 (-3.1 to -124.7 us: (256,256)
  sparse at 8 read heads), higher by 0.77 to 8.4 us on the others, the design +3.2 us and the design at 16K +1.9. The ruling owed this check; the
  search not hiding, its cost is the owner's to re-examine.
  BUILT AND RUN on an H100 (2026-11-29, stored; [`lab/carry_plan.md`](../lab/carry_plan.md#attribution)): the launch ([`carry_plan.md`](../internals/carry_plan/carry_plan.md): CTA 0 the search, the other CTAs, the writers, the
  range words, one cooperative grid, every CTA letting the carry launch at its entry) and the carry's entry with its prologue before its wait
  ([`carry_entry.md`](../internals/carry/carry_entry.md)). PREDICTED NOT TO HIDE: the carry's prologue as designed reads nothing of the plan only
  in its barriers and its roles' registers (its box's state load, its tiles' lists and its output line all read the plan), a few hundred
  nanoseconds, against the search's 5.4 to 18.4 us on the H100 -- MEASURED (the stored record): the prologue 416 ns, the carry's wait past it 12.7 to
  13.2 us at the design under the programmatic launch at 33 writers, the plan's work about 13.6 us there (the search 7.24, the writers' tail 6.4); at
  the default writers since (one item a writer) predicted about 9.6. AT 128 WRITERS, a CTA each, the carry's first CTAs take the H100's other 3 SMs (132 less the writers and the search's CTA) and
  pass their prologue under the plan's work; the rest launch as the writers exit and pay theirs after it, so the carry's start is the plan's end and
  a prologue, 0.4 to 0.6 us (PREDICTED; the programmatic launch starts no CTA early on an SM a writer holds). BUILT, NOT RUN: the
  supply's reading of the range words, a head ahead ([`carry_supply.md`](../internals/carry/carry_supply.md#words)).
- <a id="supply"></a>THE LIGHT SUPPLY HOLDS THE SCHEDULE (RULED 2026-11-29; Blake: "Record your four design ideas as rulings",
  "ok"; the DESK MODEL's layout): four warps doing only the major loop's bookkeeping
  -- the planning launch's range words ANDed a tile ([the mask form](#mask-pass)), the live tokens compacted into each (tile, window)'s list -- and issuing EVERY
  ASYNCHRONOUS COPY itself, each step's operands landed in list order into ring slots: the value lines (the fold's B)
  and the raw routing bytes and scales (both sides' A, expanded by the consumers). It builds no coefficient and holds
  no accumulator. THE CONSUMERS HOLD NO LIST STATE: the fold takes its slots in order (a slot's barrier; the last
  step's valid count beside it, or zero bytes in its pad places); the readout's slot also carries its readers' token
  indices, 2 bytes each, the one list datum its adds need. If the fold's coefficient has a per-token positional term (a
  decay in the window), the supply folds it into the staged scale: OPEN, to check against the source. DESK MODEL (`refine.py`): the
  supply, priced from its SASS ([`carry_work.md`](../internals/common/plan/carry_work.md#supply)), is 19 to 28% busy on its four warps at the
  two-level cells (the read ring's one warp 24 to 76%) and 23% at the design, where it makes the issue stream bind (the floor 187.6 us); its lists alone built at 32 to 40 registers a thread
  (the roles' compile (ptxas, sm_90a, commit 4d267748)), and with its copies it builds at 64 ([`carry_supply.md`](../internals/carry/carry_supply.md#registers)). RULED 2026-11-29: the supply stages
  the RAW routing bytes and scales in shared memory once, and the consumers' warps read and expand them there (the
  one-load-many-readers effect); "no coefficient touches shared memory" means the EXPANDED coefficients only. The fold
  supplying itself is the form this is priced against ([the registers](#fold-registers)), and the desk model (`layouts.py`,
  layout A) fits no 512-thread CTA with it.
- ITS VALUE LINES. A tile's live tokens' value lines, fetched by token index straight into a ring slot in shared
  memory by asynchronous copies, 8 lanes a line, in list order. MEASURED ALONE
  (`value_fetch`): 16 warps fetch a scattered line in 2.70 cycles where it lands as
  its 128 bytes whole, and in 16.6 where it lands as a step's tile; so A LINE LANDS WHOLE, a row of the slot in the
  order the step's 128-byte swizzle reads ([`carry_values.md`](../internals/carry/carry_values.md#tile)).
- <a id="fold-operands"></a>THE FOLD'S OPERANDS (RULED 2026-11-29; Blake, asked "The fold's form: under the new model,
  is it coefficients as register A, leaves on M, with values on B?": "yes"): THE COEFFICIENTS ARE REGISTER A, the
  tile's leaves on M, expanded in the issuing warpgroup's own registers and double-buffered; THE VALUES ARE B, read from
  shared memory through the step's descriptor, the channels on N ([the value width](#d-v)); the window's tokens are
  the K of both. A short step is padded on the coefficient side, a zero byte, never by zero value lines (RULED
  2026-11-19). A coefficient is a token's bytes on the tile's digits multiplied out by its row's scale and rounded to
  bf16 (RULED 2026-11-23: "the reason that coefficnets can afford to scatter is because we already need to load them
  into registers to expand them anyway"). BUILT, NOT RUN ([`carry_fold.md`](../internals/carry/carry_fold.md)).
- <a id="readout-form"></a>THE READOUT'S OPERANDS (RULED 2026-11-29; Blake: "thats why i am saying we change readout
  to have image on B."): THE IMAGE IS B, the state the folds publish, in shared memory by descriptor; THE COEFFICIENTS
  ARE REGISTER A, the readers on M, expanded in the readout warpgroup's registers -- so the readout's step is 32 tensor cycles against 16
  wavefronts of the image's B, and no coefficient touches shared memory (the build adds its staged bytes' loads and the den step's B: 42 wavefronts a
  k-step at the wide form, 34 at the narrow, against about 40 tensor cycles, [`carry_read.md`](../internals/carry/carry_read.md#access)). The read side's
  coefficient form (RULED 2026-11-14, chosen by measurement): a reader's byte on its digit multiplied into its
  coefficients, or applied to its sums after the step: the build multiplies every byte into the coefficients. BUILT, NOT RUN
  ([`carry_read.md`](../internals/carry/carry_read.md)): its staged loads are one wavefront each, a read slot's rows turned for them
  ([`carry_read.md`](../internals/carry/carry_read.md#access): by its access table, not measured on a card).
- <a id="output-adds"></a>THE OUTPUT'S ADDS ARE ISSUED BY THE READOUT (TO TRY FIRST; Blake, 2026-11-29: "probably the
  first thing to try"): the readout's warps add their sums straight from registers at the readers' output lines, each
  warp owning whole channel spans so an add is a full 32-byte sector (`red` of 2 or 4 values); NO PANEL AND NO DRAIN
  RING. THE FALLBACK, if the adds' back-pressure idles the readout's own steps: a small ring and one or two drain warps.
  MEASURED (`data:records/fsla/measure/lab/drain_rate.run/20261112T015827Z-bc35ef7c/output.json`): an SM takes a 128-byte line of adds about every 9.6 cycles,
  whatever the warps issuing. DESK MODEL (`refine.py`, on the drain rate's 9.6 cycles a line, which the adds' record below puts at about 15.9): the adds exceed the readout's steps in 9 of 12 cells (1.6 to 3.9 times)
  and bind the design cell's window; elsewhere they fit beside the steps only if a block's adds overlap the next
  block's steps -- MEASURED (`data:records/fsla/measure/lab/wgmma_selfpipe.run/20261129T151729Z-499682-5159e5ae/output.json`): a block's 8 steps alone 340 cycles, its 64 readers' adds alone 2,036 and the steps then the adds before the next block's steps 1,846 (predicted 430, 1,230 and 1,290 if they overlap or 1,660 if they serialize: the adds alone cost two thirds more than the drain rate prices them (1.66 times), about 15.9 cycles a 128-byte line, and the steps hide wholly beside them). BUILT, NOT RUN, on the fp32 line
  ([`carry_read.md`](../internals/carry/carry_read.md#adds)): a slot's adds after its last step, before the next slot's steps.
- SHARED MEMORY IS CONFLICT-FREE BY CONSTRUCTION ([`KERNEL_STANDARDS.md` section 30](../KERNEL_STANDARDS.md#s30)): the
  layout picks every address a value line, a staged byte or an image entry is stored at: the slots' and the image's access table is
  [`carry_form.md`](../internals/carry/carry_form.md#access) and the readout's reads of its slots [`carry_read.md`](../internals/carry/carry_read.md#access).

## The CTA

THE DESK MODEL'S LAYOUT (`refine.py`), 512 threads at the multiprocessor's whole register file, its registers
COMPILED by the roles' compile (ptxas, sm_90a, commit 4d267748) at depth 2; no device run yet; NOT BUILT:

| the role | threads | registers a thread | what it holds |
|---|---|---|---|
| a FOLD warpgroup, two | 128 each | 184 (128 the box's accumulators, 8 the den's sums, 48 the rest: the build's) | half the box's state; it expands its tiles' coefficients from the staged bytes and steps them on the slots' value lines |
| the READOUT warpgroup | 128 | 80 (the build's split; its body built within it, R0 to R76, one block of sums; the roles' compile built a form of two reader blocks at 96 to 104) | a read tile's sums; it expands its readers' coefficients, steps them on the image and issues the [adds](#output-adds) |
| the SUPPLY, four warps | 128 | 64 (the build's, its copies included; 32 to 40 its lists alone) | [the schedule](#supply): the range words, the compacted lists, every copy |

THE POOL: the build's 184 / 80 / 64 is the 65,536 (the fold's run-time tiles spill it at 176:
[`carry_fold.md`](../internals/carry/carry_fold.md#registers)); the roles' compile's 176 / 104 / 40 is 63,488 and 176 / 96 / 32 is 61,440, both building with no spill at
both mappings; 168 a fold thread spills, and a ones-column den would need 184 (MEASURED by compile,
the roles' compile (ptxas, sm_90a, commit 4d267748)). DESK MODEL: at depth 3 and 4 the fold counts 184 (63,488 at 96 / 32);
the mapping of a fold warp's rows -- SQUARE (a 4 x 4 piece of the tile) or LINE (along the tile's inner level) -- is an
issue trade at equal registers: equal floors where the adds or the shared-memory port bind, the line mapping faster where issue binds
(524 against 642 us at the four-level alternating cell). THE FOLD SUPPLYING ITSELF fits no 512-thread CTA in any cell (`layouts.py`, 192 to 200 a
fold thread). A warpgroup's registers are set once, at its role's head; two counts in one warpgroup hang the CTA. The
next step's register A is written after the wait that retires the step two back, never between a step's commit and
its wait: inside the open stage ptxas serializes every step (the roles' compile (ptxas, sm_90a, commit 4d267748), C7513).

<a id="fold-share"></a>THE TWO FOLD WARPGROUPS SHARE ONE EXECUTION CARVE (RULED 2026-11-29; Blake: "if the execution carve is bigger than M,
split it across the warpgroups. sure, thats fine. but if its equal to M, you need to split the major loop and not the execution carve"): a
fold tile of two M blocks or more is split by its blocks between them -- the same token list and B tile, equal steps, each warpgroup holding
its blocks' state, half the box; a tile of one block splits the major loop, the warpgroups alternating the tiles (the imbalance of unequal
token lists the cost model's to price). BUILT in the skeleton ([`carry_form.md`](../internals/carry/carry_form.md#share)).

A STEP IS NEVER WIDER THAN THE TILE: a fold step is the tile's 64 leaves (M) by `d_v` channels (N) by 16 tokens (K); a
readout step is 64 readers (M) by the image's channels (N) by 16 leaves (K).

## A window

1. THE IMAGE. Each fold warpgroup publishes its half of the state as of the window's start, bf16, in the readout's
   loop order, the readout's B, behind the readout's read of the window before.
2. THE READOUT, a read tile at a time in its major loop: its slots in order, its readers' coefficients expanded into
   register A, the steps on the image's B into the tile's sums, the sums added at the readers' output lines from
   registers ([the adds](#output-adds)).
3. THE FOLD, a fold tile at a time in its major loop: its slots in order as [the supply](#supply) lands them, the
   next step's coefficients expanded into the second A buffer while this step runs, the steps on the slot's value
   lines (B) into the box's accumulators. A slot is a tenant the copies write and the steps read (R21): its completion
   edge is its barrier and its release edge the step's commit that last reads it. <a id="no-ping-pong"></a>THE TWO FOLD
   WARPGROUPS DO NOT TAKE TURNS on the tensor pipe (RULED 2026-11-29; Blake: "ideally that is handled by each warp
   pipelining itself and preloading it snext operand instead o actual ping pong"): each warp pipelines itself, its next
   operands preloaded while its steps run. (The intra's consumers do ping-pong, as FA3's: that ruling is the carry's
   folds only, [`hopper-intra.md`](hopper-intra.md#the-rulings-it-stands-on).)

BUILT, NOT RUN: the image, the fold ([`carry_fold.md`](../internals/carry/carry_fold.md)) and the readout ([`carry_read.md`](../internals/carry/carry_read.md)).

## Entry and exit

A CTA loads its box from the state's plane at entry and stores what it wrote at exit
([`ARCHITECTURE.md` section 3](../ARCHITECTURE.md#3-the-state)). MEASURED apart from the carry
(`data:records/fsla/measure/lab/state_move.run/20261111T200624Z-c185b6a1/output.json`, `data:records/fsla/measure/lab/state_image.run/20261112T024635Z-cfc3f940/output.json`); not composed with it.

## The scales, the den and the output's line

- THE SCALES. A row's bytes are multiplied by the row's fp32 scale where its coefficient is formed, on both sides: a
  read row is a simplex's ([`api.md`](../api.md#simplex)), so a reader's weights sum to one up to the digits' rounding
  and its readout is a weighted average of state entries. The values are raw bf16, `v_proj`'s output as it is, with no
  scale ([`api.md`](../api.md#values)). No lab ran on scaled operands: it is built with the kernel and checked against
  the oracle.
- <a id="den"></a>THE FOLD'S DEN IS THE PER-THREAD FRAGMENT SUM, EVERYWHERE, TO START (RULED 2026-11-29; Blake: "\"The
  fragment sum everywhere\" is ok to start with"): each fold thread sums its A fragment's bf16-rounded coefficients --
  the values the step uses -- reduced across the threads sharing a row; one form at every depth, no accumulator
  register. A ones column in B (N = 72) would add 16 accumulator registers a fold thread and overflow the pool at depth
  3 and 4. DESK MODEL (`refine.py`): the sum costs about 2 instructions a value on the issue slots -- a priced trade,
  reported, not reopened. THE READOUT'S DEN under the new operands is NOT RULED: the build steps the readers' A on the den plane (an 8-column step, column 0 the leaves' den)
  in the same commit group as the image's step, 4 accumulators a thread ([`carry_read.md`](../internals/carry/carry_read.md#steps)).
- <a id="output-line"></a>THE OUTPUT'S LINE across CTAs is FP32 (CONSTITUTION R17): every
  CTA adds its pieces of a token's line in fp32, by the widest vector reduction its channel span allows
  (`red.global.add.v4.f32` where a warp owns 4 contiguous channels a lane: a vector add costs by the lines it touches, so
  it saves issued instructions, not L2 work: `data:records/fsla/measure/lab/add_rate.run/20261115T223232Z-1d3a5b7b/output.json`); the readout's lane owns two contiguous channels of its
  m64nN accumulator, so its adds are `red.global.add.v2.f32` ([`carry_read.md`](../internals/carry/carry_read.md#adds)). An f16 line is a
  follow-up, taken only if a measurement shows the adds bind.
  THE INTRA ADDS INTO THE SAME PLANE (RULED 2026-11-29; Blake: "ok"), fp32 likewise.
- THE FINISH. `num` and `den` are summed in fp32, and a finish step divides and writes the op's
  `y` once, in bf16 ([`api.md`](../api.md#output)). It is likely a tiny kernel of its own; a last-arriver finisher in
  the carry's CTAs is the other form, a free axis. NOT BUILT.

## Target

<a id="target"></a>THE CARRY'S TARGET IS THIS DESIGN'S HARDWARE FLOOR WITH EVERY UNIT PERFECTLY OVERLAPPED, approached
as closely as the build can (Blake, 2026-11-15: "we want to hit the floor of the current design's hardware when
perfectly overlapped, as close as possible"). The floor is the binding unit's time a CTA window for the work this
design issues -- the shared-memory pipe, the issue slots, the output's adds, the tensor pipe -- read from the model
that reproduces the kernel's measured timeline ([`KERNEL_STANDARDS.md`](../KERNEL_STANDARDS.md#stepped)), no phase
idling the binding unit ([section 28](../KERNEL_STANDARDS.md#s28)). Going under it by changing the design is not the
climb's aim: the climb removes what keeps the units from overlapping.

DESK MODEL (`refine.py`, 2.04 GHz; no model of a measured timeline yet, so these are not the floor the target names):
the design cell 148 us at 64K tokens, the adds binding (37 at 16K, 593 at 256K); the sparse cell 54 us, the shared-memory
port binding; at `d_v` 32 the design cell 85 us. THE DENSE CELL IS THE SLOW ONE, about 1,650 us, issue-bound: its
fold tile is 256 leaves (one A ring over the tile's M blocks), so a tile reads each once, and the coefficient expansion
and the den's sum fill the issue stream.

## The order of the build

Skeleton first ([`KERNEL_STANDARDS.md` section 19](../KERNEL_STANDARDS.md#s19)): every component as a stub with its
real signature, shared-memory tenants and barriers, the composition correct in shape; then one component at a time,
each exact against the fp64 oracle at the skeleton's cell before the next.

0. Owed before the build: the H100 rows of the roles timed (a new experiment measuring one thing), and the desk model repriced
   to the self-pipelined step's record (its adds 2,036 cycles a block, and `data:records/fsla/measure/lab/wgmma_selfpipe.run/20261129T151729Z-499682-5159e5ae/output.json`: 40 cycles a lone warpgroup's step with A held, 42 with A expanded under the running
   step, `desk.py`'s `PREDICTED_LONE_STEP` still the predicted 48); the compile at depth 2 is the roles' compile (ptxas, sm_90a, commit 4d267748).
1. The carve: the work function in C++, reproducing `desk.py`'s `best_box` cell for cell (BUILT, [the carve](#carve)), and the
   floor gate pricing it through warpline; the search cut to a cost a call can carry (BUILT; its stored H100 record 2.3 to 3.0 times its
   SASS-priced prediction, [the carve](#carve), [`lab/carry_carve.md`](../lab/carry_carve.md)); the prefill launch function's half on the host is the arm, a CTA's leaves and the grid, and the
   window ([`prefill_launch.md`](../internals/common/plan/prefill_launch.md)).
2. The mask form, the planning launch ([the mask form](#mask-pass)): BUILT, its rows stored on an H100 ([`lab/carry_plan.md`](../lab/carry_plan.md);
   the narrow tiles' ORs and the writers from the items since, their rows owed); then the supply's reading of its range
   words, and the carry's prologue measured against the search.
3. The carry's skeleton in the layout above at the cell, then its components, the state zero at entry: the supply's
   lists and copies; the fold's expansion and steps; the image; the readout's expansion, steps and adds -- `num` exact
   at the skeleton's cell; then the scales; then the den.
   WHERE THE BUILD STANDS ([what the library does today](#today)): the skeleton in the layout above, its supply, folds
   and readout built at depth 2, none run. What carries over from the form before is the measured parts: the value lines' copy by token index, the inline
   count, the expansion's arithmetic.
4. The intra beside it ([`hopper-intra.md`](hopper-intra.md#build)), and the op's two halves against
   `tests/oracle/test_prefill_vs_oracle.py`; then the producer.
5. The state at entry and exit, over the dense plane.
6. The contract's width: value widths, level widths, depth 3 and 4, every pattern of listed and whole levels (R10).
7. The climb.

## Answered in the kernel, not before it

- THE MAPPING of a fold warp's rows on its tile, square or line, a cell at a time where the pool allows.
- THE ADDS' OVERLAP: whether a readout warp's reds overlap its next block's steps, and so where the fallback ring
  pays.
- THE MEMORY PATH'S BUDGET: the value lines', the routing bytes' and the scales' copies and the output's adds share an
  SM's one path; by the desk model (`refine.py`) the adds are the largest where they bind.
- READER LISTS WRITTEN ONCE A HEAD BY ANOTHER KERNEL are NOT A FALLBACK the build may take (Blake, 2026-11-23: "if we
  run into that you need to stop nad let me know before doing it").
- A PATTERN THAT IS SLOW (Blake, 2026-11-25: "we shouldn't overfit on one pattern, it's supposed to be generic. And if
  some patterns are bad, it's because those patterns themselves are bad, not the kenrel"): the kernel is one generic
  form for every pattern of masked and whole levels; how slow a pattern is decides whether it is worked on.
