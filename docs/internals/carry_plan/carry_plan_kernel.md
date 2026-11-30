# The planning launch's device code (`csrc/fsla/src/carry_plan/carry_plan_kernel.cuh`, `carry_plan_launch.cuh`)

The device half of [the planning launch](carry_plan.md), in a header of its own so that the library's unit (`carry_plan.cu`) and the lab's
(`measure/lab/experiments/carry_carve.cu`, which times `search_cta` alone, and `carry_plan.cu`, which runs the whole launch) compile ONE TEXT. The search
is the work function's ([`../common/plan/carry_work.md`](../common/plan/carry_work.md)). `carry_plan_launch.cuh` holds the launch on the host
([`carry_plan_launch.md`](carry_plan_launch.md)).

Symbols as [`../common/plan/carry_plan.md`](../common/plan/carry_plan.md); `W` the writers.

## <a id="launch"></a>The launch

`carry_plan_kernel<LEVELS>`, 512 threads, ONE CTA AN SM, a grid of `1 + W` CTAs, compiled for the call's levels (1 to 4: a loop over levels holds the
call's alone). LAUNCHED COOPERATIVELY (`cudaLaunchAttributeCooperative`): every CTA is resident at once, so a writer that waits for CTA 0's flag cannot
hold CTA 0 out of the card. EVERY CTA'S FIRST ACT IS `griddepcontrol.launch_dependents` ([`dependents_launch`](../common/atoms/barrier.md#dependent-launch)):
the carry, launched with the programmatic attribute after it, may enter once every CTA of the plan has issued it, and its threads' waits hold their reads
of the plan until the plan's grid has ended. The dynamic shared memory is the card's budget for one CTA less the kernel's own tiles (`Smem<Bt>`'s `Part`,
[`carry_plan_launch.md`](carry_plan_launch.md)), the same for every CTA (it also keeps one CTA an SM).

## <a id="args"></a>The launch's facts

`Args` (a `__grid_constant__` parameter): the masks a (row, level) -- read head `g`'s row `g`, the write side's `G`, null where absent -- each
row's and each side's masked levels, each side's batch-heads, the levels' width bits, the levels, the
storage-innermost level, the read heads a write head, the arm's channel share and its leaf budget (the host's `carry_leaf_budget`: the device divides by
nothing at run time), the tokens and the masks' token words, the workspace's layout, the search's form (`carry_ruled_form` with the per-level range
words, `CarryMask::kLevelPass`), its codes (`carry_codes_of`, the host's magic), its shared part (`Sizes`), the writers, each level-side's first item and
a batch-head's 32-word blocks. `args_of` makes them from the call's shape alone.

## <a id="search"></a>The search (CTA 0)

`search_cta<LEVELS>`: THE CELL first -- the density's `(1 + G) x LEVELS` bytes, a lane a byte, into shared memory, then every thread's `carry_plan_cell` --
then the carve's phases behind barriers, as the lab measured them ([`../../lab/carry_carve.md`](../../lab/carry_carve.md)): the factors, the keys (and the
boxes, claimed by one 64-bit scan of the CTA a pass), THE CHUNKS AND THE JOINS IN BATCHES, the entries, the boxes (a warp a box: its free tiles, its grows
over its lattices), the least; then THE RECORD, written by one thread (the winner's box and the folds' half, both tiles, its cycles and stream,
the levels and the read heads), and THE FLAG released (`flag_release`, [`barrier.md`](../common/atoms/barrier.md#grid-flag)) where the
launch has writers.

<a id="smem"></a>THE SHARED PART (`Sizes`, `sizes_of`): every array exactly its count -- the spare line (32 doubles, where a lane's store that is not
real goes), the factor tables, the table (a row at a time over every item, `carry_table_at`), the items' and the keys' words (a key's binomial at its
slot), the boxes' cycles, tiles and streams, a warp's lattice words -- then THE CHUNKS' THREE ARRAYS at the room the launch's bytes leave, the neutral chunk last. The chunks' count is the
density's (a key's binomial span), so the host cannot size them: THE KEYS ARE JOINED IN BATCHES, each the most keys from the first not yet joined whose
chunks fit the room (a search over the slots' first chunks, the same steps in every thread), a key's chunks never split (the room holds at least 64, more
than a key's most, 47 at eight read heads). At every desk cell the chunks fit in one batch (the most, 1,041, at (64,64,16) sparse, against a room of
several thousand).

## <a id="writers"></a>The writers (CTAs 1 .. W)

THE RANGE WORDS NEED THE PLAN'S TILES, the masks' rows do not: so a writer does everything that reads no plan while the search runs -- its items' rows
prefetched into L2 by one bulk instruction an item ([`prefetch_l2`](../common/atoms/copy.md#prefetch-l2)), its first item staged in shared memory -- and
waits on the flag only for the OR. Writer `w` of `W` takes the items `w, w + W, ...` in slot order (`Walk`: no division). A read side's
batch-heads are its query heads, head-major: batch-head `(b H_w + w) G + g` reads read head `g`'s mask at its row `b H_w + w` (the walk carries `g`
and the row as it steps, so nothing divides), and a read head with no mask on a masked level (dense) has every token live -- its words formed by
selects, its loads predicated off, no branch -- so each read head's range words are its own and no OR crosses heads. After the flag, an item's
range words are the OR of each range's `t_l` digits on each of its 32 rows, a lane a token word (its row) so a warp's 32 words of a range are one
128-byte store. THE ITEM'S DIGITS ARE SPLIT EVENLY OVER THE 16 WARPS (`Ranges`, `ranges_of`): a warp's share is `w_l / 16` digits (one below 16
digits, the warps past the width idle), so every warp ORs the same digits whatever the tile. A range within a share is ORed and stored by its warp
(`or_item`, four digits a trip from one base); a range wider than a share is ORed by the warps it spans, a share each, into their partials (a word a
lane after the rows), which the range's warp ORs after the barrier the item ends with (`combine_item`). A range of ONE OR TWO DIGITS in a share of four
or more (a level of 64 digits or more) is ORed four digits a trip from one base with the trip's ranges stored in it (`or_narrow`), not a trip a
range. No range is one warp's serial walk: at a tile of the whole level (`t_l = w_l`, one range) a single warp walked all 256 digits, about 19,000
cycles an item on the H100 (2026-11-29), where every other tile took about 4,000. The next item's loads are in flight under the ORs. The last writer
to finish clears the flag words. THE WRITERS' COUNT is the call's items' ([`carry_plan.md`](carry_plan.md#writers)).

<a id="wait"></a>WHY A WRITER WAITS ON CTA 0 (CONSTITUTION R22: a CTA waiting on another's progress states its reason with its numbers): the ruling
is ONE LAUNCH A CALL; the range words' other form, a second launch after the search, pays a launch gap between them -- under a programmatic launch the
dependent kernel's first read 0.77 us after the first's last CTA exits eager and 0.51 in a graph, its prologue hidden behind a search of 6.4 us; a
plain launch's entry 1.54 us after it eager and 0.77 in a graph, the prologue then after it (`data:records/fsla/measure/lab/launch_gap.run/20261129T160255Z-875986-2955c04e/output.json`'s stored record,
sample `20261129T160255Z-875986-2955c04e`, H100; the desk model's `PLAN_LAUNCH_US`) -- and
loses the masks' prefetch and first item staged under the search, against the flag's one acquire and the writers' SMs held through the search
([`carry_plan.md`](carry_plan.md#writers)). Measured beside it (the planning launch's stored record of 2026-11-29,
[`../../lab/carry_plan.md`](../../lab/carry_plan.md#attribution)): the writers' tail past the search has a fixed part of about 1.1 us -- the flag's
hand-off, the last item's barrier and the exit -- the same order as the gap the one launch saves. Safe only because the grid is cooperative (CTA 0 is
resident whatever the writers do).

<a id="access"></a>THE WRITERS' ACCESSES (KERNEL_STANDARDS sections 20 and 30). An item's rows are loaded as a warp's contiguous words (a load a
lane, 32 consecutive words of the mask: one 128-byte line). They are staged (`staged_at`) at row stride `w_l + 1` at 32 digits or more; below, at stride
`w_l`, a row's digits rotated by its place among the `w_l` rows that share its banks (`row >> (5 - log2 w_l)`), so:

| instruction | lanes | address (words) | banks |
|---|---|---|---|
| LDG.32, a stage's load | 32 consecutive words of the item's rows | `row w_l + digit` | one 128-byte line |
| STS.32, a stage's store, `w_l` 32 or more | 32 consecutive digits of one row | `row (w_l + 1) + digit` | consecutive: 32 banks |
| STS.32, a stage's store, below 32 digits | the `32 / w_l` rows a warp's words span, each its `w_l` digits | `row w_l + (digit + row >> (5 - log2 w_l)) mod w_l`, the rotation one value in the warp | each row its own `w_l` banks: 32 banks |
| LDS.32, a run's OR or a narrow tile's trip (four a trip from one base) | the 32 rows, at one digit of the warp's share | `staged_at(lane, digit)` | stride `w_l + 1` odd, or below 32 digits a bank class's `w_l` rows each rotated apart: 32 banks |
| STS.32 / LDS.32, a wide range's partials | a warp's 32 lanes | `rows + warp x 32 + lane` | consecutive: 32 banks |
| STG.32, a range's words | the 32 token words of one range | `region + (head ranges + r) words + word` | one 128-byte line |

A stage's trip is the thread's word `kThreads` on: its load the item's base and an immediate, its staged place the thread's first and a stride (whole
rows a trip, so the digit and the rotation are the first trip's); a trip past a narrower item's words loads and stores nothing (predicated).

THE SEARCH'S PART, by the kind of address a warp's 32 lanes give. EVERY STORE IS CONFLICT-FREE BY CONSTRUCTION; the reads the data addresses are
gathers (section 30.2), their spread the codes':

| instructions | lanes | address | banks |
|---|---|---|---|
| the items' words (ratio, span, chunks, first chunk, slot), the table's share and binomial at an item, an entry's five streams, the chunks' sums, a key's binomial at its slot (STS.32 / STS.64) | 32 consecutive items, codes, chunks or slots | the lane's index in its array (the table a row at a time over every item, so an instruction's items are consecutive doubles) | consecutive: conflict-free (a 64-bit store two wavefronts) |
| the same instructions' lanes whose store is not real (`or_spare`) | the others | the spare line's word in the real address's bank | the real lanes' banks: conflict-free |
| the factors (STS.64, predicated: the other lanes store nothing) | 18 lanes: a side's 9 extents at a level | `side x 41 + level x 9 + extent` | each half-warp's lanes on distinct double-banks (the second side 9 past a line) |
| the claims (a slot's item and first chunk, a box's code) and one lane's records (a box's cycles, tiles, stream; the scan's warp sum) | the claiming lanes, or lane 0 / 31 | the lane's place in the scan's count | predicated: the others store nothing; the claims' places consecutive |
| a warp's lattice words (STS) | 32 nodes of a slot | `slot x 32 + lane` | consecutive: conflict-free |
| GATHERS: an item's key's share and binomial, a node's tile's streams, the slots' search, the keys' words through a slot, a join's chunks from its key's top, a jump's next | 32 items, chunks, keys or nodes | the lane's key, probe, chunk or node | DATA-DEPENDENT (the codes' spread), as the lab measured them |

## <a id="budget"></a>The budget (KERNEL_STANDARDS sections 19, 29, 32.2: before code)

THE SEARCH: the lab's stored medians on an H100 ([`carry_carve`](../../lab/carry_carve.md)'s sample `20261129T184046Z-772263-22500115`, the production
body at the table's row-major form), 10,708 (the dense cell) to 36,449 (four sparse levels of 16) cycles, 14,331 at the design (15,571 at
eight read heads alt, 13,353 / 15,486 sparse at one / eight, 16,308 / 20,011 at (64,64,16) alt / sparse, 34,253 at four alt levels of 16); its
SASS-priced prediction (about 5,000 at the
design, recounted at this build to about 6,700, [`../../lab/carry_carve.md`](../../lab/carry_carve.md#prediction)) MISSED BY 2.3 TO 3.0 TIMES on every
cell (1.7 to 2.2 against the recount), the missed price named only in part (every thread computes the cell before the factors)
(section 32.2: the rows resting on those prices wait for it; this launch's prediction rests on the measured medians). The production body adds the
cell's byte loads (one global load's latency, about 600 cycles exposed) and the record's write and release (about 700 cycles to visibility), and its
batches' search over the slots (once at every desk cell).

THE WRITERS, an item a (level-side, batch-head, 32 words). THE FLOORS at `w_l` 256: L2 to the SM 32 KB at about 64 bytes a cycle, 512 cycles; the
shared port 256 store and 256 load wavefronts, 512 cycles. THE ISSUE, from the SASS (sm_90a, 2026-11-29): a warp's item is about 480 instructions at the
design's tiles -- the walk and the item's setup about 200, the next item's loads 2 a trip (16 trips, the widest level's: a compare and the load at an
immediate) and their setup, the stores 3 a trip, the ORs 26 instructions four digits and an outer trip of 43 a range -- so 16 warps over four
schedulers issue about 1,900 cycles: ISSUE BINDS, at about 3.8 times the L2 and shared floors. The form it replaced priced a memory operation as one
instruction (180 cycles an item) and missed: its loads and stores took 12 to 13 instructions each (a guarded 64-bit address a trip, the staging's
select as a branch a trip), about 710 a warp, 2,840 issue cycles, and the H100 measured 2.0 to 2.4 us an item at the design's tiles (1.4 times its
issue price) and 1.6 us at 16 digits, where its 16 trips ran predicated off; a tile of a whole level (one range) took about 9.5 us, a warp's serial walk
(KERNEL_STANDARDS section 32.2: the missed price, named). The cut that answered it was priced "1.0 to 1.4 us an item, any tile", and the stored
record of 2026-11-29 (sample `20261129T184120Z-011567-0540838d`, H100) held it at the design's tiles (1.3 us an item, 1.5 times the issue price) and
MISSED at a tile of one or two digits: the sparse cells' items (a fold tile of one digit at level 0, a read tile of one or two) took about 15,100 warp
instructions at one digit against the design's 6,800 (the counted launches), 2.9 us an item, because the ORs went A TRIP A RANGE -- a range of one
digit was one trip of `or_run`, a vote, a branch, four loads of which three were predicated off, and its store, about 43 instructions a range, 16 ranges a
warp's share. THE MISSED PRICE (section 32.2, named): the item's issue priced by its digits where it was its ranges' trips. NOW: a range of one or two
digits is ORed four digits a trip with the trip's ranges stored in it (`or_narrow`, 33 instructions four digits, the SASS of 2026-11-29), so a warp's
share of 16 digits is about 180 instructions at any tile, as at the design's, and an item about 6,800 warp instructions at every tile: PREDICTED 1.2
to 1.4 us an item at 64 digits or more, 0.9 to 1.0 at 16 (the four-level cells' two writer counts measured 0.93 to 0.97).

THE LAUNCH'S SPAN, the stored record (H100): about 5.9 us before the kernel's work -- the dense cell, which has no writers, spans 10.9 to 11.3 us
around a search of 5.4 -- the cooperative launch's own cost from an idle card, which a chain's launch does not pay in full (a pair's span is the
carry's, the plan's work and the launch gap); the search, the carve's cycles ([`../../lab/carry_carve.md`](../../lab/carry_carve.md), 14,331 at the
design: 7.24 us); the writers' tail, about 1.1 us and an item's price for each item the slowest writer takes (the desk model's `writers_tail`), at
the call's writers ([`carry_plan.md`](carry_plan.md#writers): one item a writer at the design, 2.4 us of tail). Predicted
([`../../lab/carry_plan.md`](../../lab/carry_plan.md#prediction)).

## <a id="sass"></a>As compiled (sm_90a)

No local memory; 83 registers live at the search's hot loop (the gate's `loop_held`). The SASS gate's findings this kernel keeps, DECLARED beside its
unit (`csrc/fsla/BUILD.bazel`): the work function's 64-bit counts (`expansion_wide_integer`: one at two levels, up to eight at three and four -- `carry_product`'s
leaves and the binomial's trials, the one text with the host's search, a few a box) and the writers' spin on the flag (`load_in_trip` 1: the load is the
wait). The form keeps the gate's other rules by construction: the device divides by nothing at run time (the leaf budget is the host's, a writer's item
walk adds and wraps, a read batch-head's read head and write batch-head carried with it, `carry_scales`' reciprocals are `carry_rcp`'s), the writers' offsets are 32-bit (the op checks a mask holds fewer than 2^31 words), and
a writer's loop reads the plan's tiles once and issues the next item's loads before this item's ORs, so no load waits behind another. 95 to 127 registers
over the four level counts, no stack.

## <a id="flag"></a>The flag

The writers spin while CTA 0 searches: correct only because the launch is cooperative (CTA 0 is resident whatever the writers do). The flag words are
the record's next line ([`../common/plan/carry_plan.md`](../common/plan/carry_plan.md#flag)), zero between calls.
