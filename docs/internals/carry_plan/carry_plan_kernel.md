# The planning launch's device code (`csrc/fsla/src/carry_plan/carry_plan_kernel.cuh`, `carry_plan_launch.cuh`)

The device half of [the planning launch](carry_plan.md), in a header of its own so that the library's unit (`carry_plan.cu`) and the lab's
(`measure/lab/experiments/carry_carve.cu`, which times `search_cta` alone, and `carry_plan.cu`, which runs the whole launch) compile ONE TEXT. The search
is the work function's ([`../common/plan/carry_work.md`](../common/plan/carry_work.md)) as the lab's carve experiment had it, moved here whole: there is
no lab copy. `carry_plan_launch.cuh` holds the launch on the host (the shared bytes, the cooperative launch), apart so that a unit that runs the search
alone instantiates no launch's kernel.

Symbols as [`../common/plan/carry_plan.md`](../common/plan/carry_plan.md); `W` the writers.

## <a id="launch"></a>The launch

`carry_plan_kernel<LEVELS>`, 512 threads, ONE CTA AN SM, a grid of `1 + W` CTAs, compiled for the call's levels (1 to 4: a loop over levels holds the
call's alone). LAUNCHED COOPERATIVELY (`cudaLaunchAttributeCooperative`): every CTA is resident at once, so a writer that waits for CTA 0's flag cannot
hold CTA 0 out of the card. EVERY CTA'S FIRST ACT IS `griddepcontrol.launch_dependents` ([`dependents_launch`](../common/atoms/barrier.md#dependent-launch)):
the carry, launched with the programmatic attribute after it, may enter once every CTA of the plan has issued it, and its threads' waits hold their reads
of the plan until the plan's grid has ended. The dynamic shared memory is the card's budget for one CTA less the kernel's own tiles (`Smem<Bt>`'s `Part`,
[`carry_plan_launch.md`](carry_plan_launch.md)), the same for every CTA (it also keeps one CTA an SM).

## <a id="args"></a>The launch's facts

`Args` (a `__grid_constant__` parameter): the masks a slot, each side's masked levels and batch-heads, the levels' width bits, the levels, the
storage-innermost level, the read heads a write head, the arm's channel share and its leaf budget (the host's `carry_leaf_budget`: the device divides by
nothing at run time), the tokens and the masks' token words, the workspace's layout, the search's form (`carry_ruled_form` with the per-level range
words, `CarryMask::kLevelPass`), its codes (`carry_codes_of`, the host's magic), its shared part (`Sizes`), the writers, each level-side's first item and
a batch-head's 32-word blocks. `args_of` makes them from the call's shape alone.

## <a id="search"></a>The search (CTA 0)

`search_cta<LEVELS>`: THE CELL first -- the density's `2 x LEVELS` bytes, a lane a byte, into shared memory, then every thread's `carry_plan_cell` --
then the carve's phases behind barriers, as the lab measured them ([`../../lab/carry_carve.md`](../../lab/carry_carve.md)): the factors, the keys (and the
boxes, claimed by one 64-bit scan of the CTA a pass), THE CHUNKS AND THE JOINS IN BATCHES, the entries, the boxes (a warp a box: its free tiles, its grows
over its lattices), the least; then THE RECORD, written by one thread (the winner's box and the folds' half, both tiles, its cycles, stream, piece count
and output line, the levels and the read heads), and THE FLAG released (`flag_release`, [`barrier.md`](../common/atoms/barrier.md#grid-flag)) where the
launch has writers.

<a id="smem"></a>THE SHARED PART (`Sizes`, `sizes_of`): every array exactly its count -- a word a thread (where a store no thread owns goes), the factor
tables, the table's rows (an entry a side's code, 64 bytes), the items' and the keys' words, the boxes' cycles, piece counts, tiles, streams and output
lines, a warp's lattice words -- then THE CHUNKS' THREE ARRAYS at the room the launch's bytes leave, the neutral chunk last. The chunks' count is the
density's (a key's binomial span), so the host cannot size them: THE KEYS ARE JOINED IN BATCHES, each the most keys from the first not yet joined whose
chunks fit the room (a search over the slots' first chunks, the same steps in every thread), a key's chunks never split (the room holds at least 64, more
than a key's most, 47 at eight read heads). At every desk cell the chunks fit in one batch (the most, 1,041, at (64,64,16) sparse, against a room of
several thousand).

## <a id="writers"></a>The writers (CTAs 1 .. W)

THE RANGE WORDS NEED THE PLAN'S TILES, the masks' rows do not: so a writer does everything that reads no plan while the search runs -- its items' rows
prefetched into L2 by one bulk instruction an item ([`prefetch_l2`](../common/atoms/copy.md#prefetch-l2)), its first item staged in shared memory -- and
waits on the flag only for the OR. Writer `w` of `W` takes the items `w, w + W, ...` in slot order (`Walk`: no division). After the flag, an item's
range words are the OR of each range's `t_l` digits on each of its 32 rows, a thread a (range, token word) so a warp's 32 words of a range are one
128-byte store; the next item's loads are in flight under them. The last writer to finish clears the flag words.

<a id="wait"></a>WHY A WRITER WAITS ON CTA 0 (CONSTITUTION R22: a CTA waiting on another's progress states its reason with its numbers): the ruling
is ONE LAUNCH A CALL; the range words' other form, a second launch after the search, pays a launch gap between them -- 4 to 8 us between dependent
kernels on one stream in [`facts_two`](../../lab/facts_two.md)'s stored record, the desk model's `LAUNCH_US` estimate (what a graph or a programmatic
launch leaves of it is [`launch_gap`](../../lab/launch_gap.md)'s question, its record owed) -- and loses the masks' reads under the search, against the
flag's one acquire and the writers' SMs held through the search ([`carry_plan.md`](carry_plan.md#writers)). Safe only because the grid is cooperative (CTA 0 is resident whatever
the writers do).

<a id="access"></a>THE WRITERS' SHARED ACCESSES (KERNEL_STANDARDS section 30), an item's rows at row stride `w_l + 1` words:

| instruction | lanes | address (words) | banks |
|---|---|---|---|
| STS.32, a row's stage | 32 consecutive digits of a row (below 32 digits a row, a row's digits then the next's) | `row (w_l + 1) + digit` | 32 banks at `w_l` of 32 or more; below, the rows' one-word gaps wrap the lanes past 32 words, up to 2-way |
| LDS.32, a range's OR | the 32 rows, at one digit of the range | `lane (w_l + 1) + r t_l + j` | `w_l + 1` is odd, so `lane (w_l + 1)` mod 32 is a bijection: 32 banks |
| STS.32, a trip past a narrower item's words | every lane | the word past the rows, one address | one wavefront (one address) |
| STG.32, a range's words | the 32 token words of one range | `region + (head ranges + r) words + word` | one 128-byte line |

THE SEARCH'S PART (the lab's layout, [`../../lab/carry_carve.md`](../../lab/carry_carve.md)), by the kind of address a warp's 32 lanes give:

| instructions | lanes | address | banks |
|---|---|---|---|
| the items' ratios, spans and chunks counts, the factors, the chunks' sums (STS.32 / STS.64) | 32 consecutive threads, items or chunks, those whose store is real | the lane's own index | consecutive: conflict-free (a 64-bit store two wavefronts) |
| EVERY PREDICATED STORE'S other lanes (`or_own`: a store no thread owns; the rows above and below, the entries' stores and the claims included) | the lanes whose predicate is false | the thread's own double, `own + tid`, an 8-byte stride | a 64-bit store's fallback consecutive doubles; a 32-bit store's at every second word, so lanes 16 apart share a bank: up to 2-way, beside the real lanes' wavefronts |
| the table's entries, stored: an item's share and binomial (keys, joins at their key), an entry's five streams (entries) | 32 consecutive codes | `entry(code) + k`, an entry 64 bytes | 64-BYTE STRIDE: two lanes a 128-byte line, 16 wavefronts a store (16-way) |
| the table's entries, read (LDS.128 x 2, LDS.64): an item's key's share, a node's tile | 32 items or lattice nodes | the entry of the lane's key or node | DATA-DEPENDENT: the codes' spread |
| the slots' and boxes' claims, stored | the claiming lanes | the lane's place in the scan's count | distinct, increasing: at most the gaps' spread |
| the slots' search, the keys' words through a slot, a join's chunks from its key's top, a jump's next | 32 chunks, keys or nodes | the lane's probe, key or node | DATA-DEPENDENT |
| a warp's lattice words, stored | 32 nodes of a slot | `slot x 32 + lane` | consecutive: conflict-free |

THE TABLE'S STRIDED STORES AND EVERY DATA-DEPENDENT ACCESS ARE A DEPARTURE from section 30's conflict-free by construction, declared here: the
search runs once a call, and their cost is inside the lab's measured span. The entries' stores are 16-way by the entry's 64-byte stride: a priced line
the SASS-priced prediction did not hold (it took a store as a wavefront), a candidate for its miss, not yet attributed.

## <a id="budget"></a>The budget (KERNEL_STANDARDS sections 19, 29, 32.2: before code)

THE SEARCH: the lab's measured medians on an H100 (the run of the lab's form of 2026-11-29, not stored: its counted row failed on the profiler's
export), 10,595 (the dense cell) to 34,579 (four sparse levels of 16) cycles, 13,737 at the design; its SASS-priced prediction (about 5,000 at the
design, [`../../lab/carry_carve.md`](../../lab/carry_carve.md#prediction)) MISSED BY 2.2 TO 2.9 TIMES on every cell, the missed price not yet named
(section 32.2: the rows resting on those prices wait for it; this launch's prediction rests on the measured medians). The production body adds the
cell's byte loads (one global load's latency, about 600 cycles exposed) and the record's write and release (about 700 cycles to visibility), and its
batches' search over the slots (once at every desk cell).

THE WRITERS, an item a (level-side, batch-head, 32 words) at `w_l` 256: L2 to the SM 32 KB at about 64 bytes a cycle, 512 cycles; the shared port 256
store and 256 load wavefronts, 512 cycles; about 700 warp instructions over four schedulers, 180 cycles: about 512 cycles an item, L2 and the shared port
tied. At the design cell (128 items: two masked level-sides of 2,048 words), the tail after the flag is about 2,300 cycles (1.2 us) at the default 33
writers (4 items each, the first staged under the search) and about 700 cycles (0.35 us) at 131 (one item each); the masks' 4 MB are read from HBM
under the search by the prefetch.

THE LAUNCH'S SPAN, PREDICTED: the search (5.4 to 17.5 us at the card's 1.98 GHz) and the writers' tail (0.35 to 1.2 us at the design), the cooperative
launch's own cost unmeasured.

## <a id="sass"></a>As compiled (sm_90a)

No local memory; 83 registers live at the search's hot loop (the gate's `loop_held`). The SASS gate's findings this kernel keeps, DECLARED beside its
unit (`csrc/fsla/BUILD.bazel`): the work function's 64-bit counts (`expansion_wide_integer`: two at two levels, six at three, seven at four -- `carry_product`'s
leaves and the binomial's trials, the one text with the host's search, a few a box) and the writers' spin on the flag (`load_in_trip` 1: the load is the
wait). The form keeps the gate's other rules by construction: the device divides by nothing at run time (the leaf budget is the host's, a writer's item
walk adds and wraps, `carry_scales`' reciprocals are `carry_rcp`'s), the writers' offsets are 32-bit (the op checks a mask holds fewer than 2^31 words), and
a writer's loop reads the plan's tiles once and issues the next item's loads before this item's ORs, so no load waits behind another. 96 to 123 registers
over the four level counts, no stack.

## <a id="flag"></a>The flag

The writers spin while CTA 0 searches: correct only because the launch is cooperative (CTA 0 is resident whatever the writers do). The flag words are
the record's next line ([`../common/plan/carry_plan.md`](../common/plan/carry_plan.md#flag)), zero between calls.
