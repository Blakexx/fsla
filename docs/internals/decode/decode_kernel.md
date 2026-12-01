# `csrc/fsla/src/decode/decode_kernel.cuh` — the step's components

The decode step's device code, one struct `Step<Bt, DV, LEVELS, GROUP>` whose methods are its components and whose
`run` composes them ([below](#run)); the kernel around `run`, its launch and its host entry are [`decode.md`](decode.md), the floor its bytes are priced against
[`decode_floor.md`](decode_floor.md). Symbols as `decode.md`'s: `B_l` a level's width, `D` the levels, `G` the read heads a
write head, `DV` the arm's value width, an atom 16 leaves.

## <a id="components"></a><a id="shape"></a>The components, and the budget each is held to

`decode_kernel.cuh` holds the step's device code as one struct, `Step<Bt, DV, LEVELS, GROUP>`: the arm's shape, its
shared memory and a method a component (`docs/KERNEL_STANDARDS.md#s19`: a component is a device function of one job).
`run` composes them ([below](#run)): a CTA takes a visit (a write head) -- its first its own index, the later ones by
the queue's cursor where the grid is under its visits ([`decode.md#queue`](decode.md#queue)) -- runs the PROLOGUE (the
stage, the lists, the terms, a CTA barrier after each), then every warp WALKS on its own (no CTA barrier inside the
walk), then the FINISH. Symbols: `S = 1 + G` sides (the write head and its `G` read heads); `R = sum_l B_l` a side's
digits; a CHUNK is 32 digits of one level (`C = sum_l ceil(B_l / 32)` a side); `kLanes = DV / 8` lanes hold a leaf
(eight channels a lane) and `kGroups = 32 / kLanes` leaves a warp holds at once, a LANE GROUP each (4 at `DV` 64, 8 at
32); a POSITION is what a warp claims; an ITEM is what one ring slot holds.

THE BUDGET LINES are the design's, stated before its code (`#s19`, `#s29` by class, `#s32` item 2): each line is the component's
trips at its cell times the SASS price of its primitives, by warpline's classes (global, shared load, shared store,
shuffle and vote, float, conversion unit, integer and address, control), and who executes it how many times. The
prices are the step's own SASS on the desk, the corrected ones in the price list
([`../tools/budgets.md#prices`](../tools/budgets.md#prices), its ledger the misses) (`bazel build //csrc/fsla:decode_sass`, the arm `(64, 2, 1)`), read at
the [SASS reading](#sass-read) below; a missing price was read there before it was used. The reference cell is the
alternating routing at `(256, 256)`, `G = 1`, `d_v` 64, `k_w = k_r = 16` (the floor page's): the write term is 256
whole written atoms, the read term 3,840 scattered read-only leaves on 3,840 atoms (`(256 - 16) x 16` runs of one
live leaf, the read side's 16 live digits spread over the inner level's 16 runs).

The lines below are AS STATED before the code; the SASS reading ([below](#sass-read)) measures them, and where a line
missed, the price that was wrong is corrected in the price list and the miss is its ledger's row.

| component | who, how often | trips at the reference cell | instructions (by class) | floor it is held to |
|---|---|---|---|---|
| `geometry` | every thread, once a kernel | `D` levels | ~10 a level: integer | none (once) |
| `stage` | every warp, a visit | `ceil(S / 2) D` = 2 chunks a warp (a chunk of each level of its side, every one unrolled) | ~38 a chunk: 2 global loads (the digit, the scale), 1 float conversion by the float pipe (IADD + `FADD`), 2 `FMUL`, 1 shared store, 1 vote, 1 shared store by lane 0; the side's two views selected by the warp (half the CTA stages the write side, half a read head): 4 LDC of each view's fields by a computed address and the address 2, a view's offset 3 `IMAD` and the 64-bit add 2 (IADD3 + LEA.HI.X), the masks' and amplitudes' addresses and the chunk's predicates ~8; the value's channel once (~10) | latency: ONE global round trip a visit (every load issued before any is used): ~700 cycles, ~1,000 where the rows are read from DRAM, and the loads' issue |
| `make_lists` | warp `w < 4 D`, a list each, a visit | an outer level's 8 chunks, unrolled (past `ceil(B_l / 32)` dropped); the inner level one pass | ~17 a chunk: `1 + G` shared loads, 2 logic for the kind, 1 for the prefix's mask, 1 bit test, 2 POPC, 2 adds (the place, the count), 1 shared store predicated in the instruction, the tail's compare and select 2, the addresses 3; NO vote (the chunk's word is every lane's); the inner pass ~27 (a run's word stored: its number above its kind mask) | latency: one shared round trip (the chunks' loads independent), ~100 cycles |
| `make_terms` | warp 0, a lane a term, a visit | `D` levels a lane | ~8 a level: 1 shared load (the length), 1 constant load (its inverse, from the compile-time table; none for the outermost, which takes no split), 6 integer; the scan 5 x 3; the entry's stores by every lane (the lanes past the terms the last term's words) | latency: `D` dependent constant reads, ~150 cycles |
| `open` + `resolve` | every lane, a position | 1 a position | the position's term: one shared load of the terms' ends (two at `D` 4), `kTerms` compares (the last the cursor's validity) and their select, ~8 with its vote; the term's words, 3 shared loads; the two mode votes 4; the unit's number and its hold ~5; `D - 1` exact splits of 3 integer each (`IMAD.HI`, `IMAD`, `IMAD`: the outermost level's digit is the quotient left); a level's list entry 1 shared load and 2 address; an outer level's `1 + G` amplitude loads and `FMUL`s, its row and stride ~4; the inner run's word unpacked to its number and its live leaves 2; the inner level's first row 2; the page's number in 32 bits ~2 (its address one 32-by-32 wide multiply at each use, `page_at`, in `issue` and `consume`): ~43 at `D` 2; and the terms' and the lists' shared-window bases, which the assembler forms each position inside the walk's loop (~6, [`../tools/budgets.md#prices`](../tools/budgets.md#prices)): ~49 | issue |
| `open`'s unit row | every lane, a position | 1 | the unit's write product, its `G` read products, its inner row and its page's number stored to the lane group's row (`G + 3` shared stores, the same words by its lanes), each item's issue reading them back (`G + 3` loads): the registers the accumulators take at `G` 4 ([below](#registers)), a re-derivation priced here (`#s32` item 3) | issue |
| `resolve`'s live leaves, `G > 1` | every lane, a unit | 1 | the run's `G` mask words (`G` shared loads off one address, ~3), a shift, a compare of the head's outer product to zero and an OR each: ~4G + 4; the write term keeps its list's mask (one select) | issue |
| `take` | lane 0, a block of positions, a block ahead ([below](#claim)) | 1 a block (4 positions at the reference cell's 64 heads); ~3 a trip, the block's vote and count | 1 global atomic (`atom.inc` with a limit, predicated on lane 0: not aggregated, a branch region), its shuffle at the next block; the block's first position and the next take ~15; the block's words read where it opens | latency: one round trip a block, under the block's trips; a head of no more positions than its warps none past its first |
| `issue`, whole written | every lane, an atom | `ceil(198 / 32)` = 7 copies | the page's address from its number (`page_at`, one 32-by-32 wide multiply ~2); 7 unpredicated `LDGSTS` + ~2 address each (past the page's chunks a lane copies its last chunk again), the header by every lane (~6 shared stores) | HBM: 3,168 B read |
| `issue`, whole read | every lane, an atom | `ceil(134 / 32)` = 5 copies | the page's address ~2; 5 unpredicated `LDGSTS` + ~3 address each (the tail's select; past the atom's chunks a copy reads nothing and zero-fills unread bytes), the header; at `G > 1` a copy's leaf bit from the live leaves, ~2 a copy (a hi line no head reads zero-filled, a dead atom's every copy) | HBM: 2,208 B; at `G > 1` the live hi lines and the tail |
| `issue`, pieces | every lane, an item of `kGroups` leaves | 1 round | the unit row's page number and inner row (2 loads) and the page's address (~2), FLO/POPC for the next leaf, 2 unpredicated `LDGSTS` a lane (chunk `j`, the hi line; chunk `kLanes + j`, the lo line or the exponents' or the masses' 16 bytes, a dead copy zero-filling the piece's padding), ~12 address, the entry by every lane of the group (`2 + G` amplitude loads and multiplies, ~8 shared stores) | HBM: 272 B a read leaf, 427 + 249 a written leaf (64-byte grain) |
| `consume`, whole written | every lane, an atom | `16 / kGroups` = 4 trips | the entry's page number and the page's address once an atom (~3); ~115 a trip: 4 shared loads (hi, lo, exponent, mass), 2 amplitude loads; the deposit 8 `PRMT` + 8 I2F + 8 `FFMA`; the group's max 8 `FMNMX` + 2 `SHFL`; the exponent 4; 8 x (`FMUL`, `F2I`, 2 clamps); the pack 6 `PRMT`; 2-4 stores; the read 8 I2F + `G` x 9 `FFMA` | the copy stream: 6,336 B an atom at 2,899 GB/s |
| `consume`, whole read | every lane, an atom | 4 trips | ~30 a trip: 3 shared loads, 1 amplitude load, 8 I2F, 1 exponent build, `G` x 9 `FFMA` (a head's weight, 2 shared loads and an `FMUL`, formed at its use); at `G > 1` a trip none of whose `kGroups` leaves lives skipped by a vote on the atom's live leaves (the header word's top half): a dead trip ~5 | HBM: 2,208 B at 3,218 GB/s |
| `consume`, pieces | every lane, an item | 1 | read ~35, written ~123 (the trip's above, one leaf a lane group; a written piece's page address from its entry ~3) | as `issue`'s |
| the walk's loop | every lane, an item | 1 | commit, wait, 2 `__syncwarp`, slot rotation, the exit vote: ~12 | none |
| `finish` | every warp, a visit | `log2(kGroups)` = 2 rounds | `2 x (8 G + ceil(G / kLanes))` shuffles (a head's mass held by one lane of the group, [below](#registers)); the fold row's `9 G` shared stores by every lane (a channel's lanes the same words); `G (DV + 1) / 512` threads' 16 shared loads and 1 `RED` (unrolled over the CTA's trips, predicated past the sums); the join (fence, barrier, warp 0's atomic, its first lane's add); the head's last visit `G d_v / 512` outputs (`__fdividef`, the store predicated) | latency: after the CTA's slowest walk, two barriers, and a head of several visits three round trips in turn (the adds' fence, the join's atomic, the last visit's fence and its reads); a head of one visit writes from the fold's rows, none |

AT THE REFERENCE CELL, a warp's walk per unit (the lines above, summed), against the SM's issue at the unit's bytes:
- a WHOLE WRITTEN ATOM: ~53 (open) + 3 (the take) + 22 (issue) + 463 (consume, its page's number and address ~3) + 12 (loop) = ~550 warp instructions for
  6,336 bytes; the SM moves those bytes in 571 cycles at the copy stream's 11.10 B a cycle (2,899 GB/s over 132 SMs at
  1.98 GHz, warpline's `h100-80gb-hbm3` rates), whose 4 schedulers issue 2,284: 0.24 of the issue. Bound by bytes.
- a SCATTERED READ ITEM (4 leaves of 4 atoms): ~53 + 3 + 42 + 35 + 12 = ~145 for 4 x 272 = 1,088 bytes, 88 cycles at
  the read stream's 12.42 B a cycle, 351 issue slots: 0.41 of the issue. Bound by bytes and latency (decode_ring's
  READ_ONE PIECES: 0.80 of its floor at the 64-byte grain).
- THE PROLOGUE: 2,000 to 3,000 cycles a visit, as `decode_step`'s stamps measure it
  (`data:records/fsla/measure/lab/decode_step.run/20261129T183318Z-734520-8add206a/output.json`): the stage's round trip and issue, the
  lists', the terms', three barriers. The parts' line (one global round trip ~700 to 1,000, the lists' ~100, the terms' ~150, the barriers' arrivals unpriced) is
  its ledger's row ([`../tools/budgets.md#ledger`](../tools/budgets.md#ledger)); until a row stamps the parts, the
  measured span is the prologue's price, the fixed cost the step's setup floor is.

## <a id="smem"></a><a id="ring"></a>Its shared memory

ONE `SmemLayout` (`Step::Smem`), every tenant sized at compile time from the card's budget (R12): the amplitudes
(`S x D x 256` fp32), the mask words (`S x D x 8`), the lists (`4 x D x 256` bytes, a kind and a storage level each),
the value (`DV` fp32), the term table (`D + 1` terms), the lane groups' UNIT ROWS (`G + 3` words a lane group: the open
unit's weights, inner row and page number, [below](#registers)), the control words (each term's end, the last the head's positions;
the call's geometry -- each level's first mask word, each storage level's atom stride -- the ticket, the lists' lengths
and fullness), and THE RINGS in what the budget leaves
(`Rest`): a ring a warp of `K` slots, `K` the slots the rest holds over the 16 warps, at most 8 (decode_ring's
measured form) and at least 2. A slot is a unit's bytes -- a page (the widest item, 3,168 B at `DV` 64) -- and a
header: a kind word (present, written, whole) and an ENTRY a lane group (the page's number, the leaf's row, its write
weight and its `G` read weights), words at a 32-bit shared address. At `(64, 2, 1)` on the H100, `K` = 4 (7 at `d_v`
32); at `G = 8`, 3 (6 at `d_v` 32). A wide call runs a shallower ring,
never a fallback. Every tenant states its two edges (R21): the tables are written in the prologue and read after its
barriers; a slot's COMPLETION edge is the warp's copy-group wait `K - 1` items after its issue, its ISSUE edge the
warp's own `__syncwarp` after its last read, before the next copy into it (the ring is the warp's own); the fold's rows
take the rings' bytes after the CTA barrier that ends every warp's walk.

## <a id="geometry"></a>The geometry

Once a kernel, every thread computes the call's level geometry from its arguments and stores it (the same words, so no
thread's work is a branch): each declared level's first mask word and each storage level's ATOM STRIDE,
`prod_{k' > k} B_{stored[k']} / 16` (the innermost's 1: its run is the atom's low part). An atom of the plane is `sum_{k < D - 1} d_k x stride_k + run`.

## <a id="stage"></a>The stage

A warp a chunk of each level: in round `r` warp `w` stages chunk `c = w mod 8` (a level holds at most 8 chunks of 32
digits) of every level of side `2 r + w / 8`, the rounds `ceil(S / 2)` and the levels unrolled, a chunk past its level's
or a side past the `S` sides dropped. Lane `i` loads digit `32 c + i` of its side's row (an unconditional load inside the
row; past it, the row's last digit, its value dropped) and the row's scale, every load of the warp issued before any is
used (one round trip a visit); it writes its AMPLITUDE `digit / 255 x scale` (the byte made fp32 on the float pipe:
`0x4B000000 | digit` less 2^23) at its side's row offset, and the chunk's ballot of `digit != 0` is a MASK WORD (the
step takes no masks: it ballots the digits it loads, Blake, 2026-11-27). Every thread loads a channel of the value (past
`d_v`, its last) and the first `DV` store it as fp32, zero past the call's `d_v`. A view's offset is formed in 32 bits
(`b s_b + h s_h + x s_w`, the entry's bound: [`decode.md#offsets`](decode.md#offsets)).

## <a id="lists"></a>The lists

From the masks, a level's KIND words: the write side's `W`, the read union `U = OR_g R_g`, `U & W` and `U & ~W`. A warp
a (kind, storage level): an OUTER level's list is its kind's digits in order, its chunks unrolled (each set bit's place
its prefix count; the chunk's word is every lane's, so no ballot), a kind's word two logic operations,
`(U | any_u) & ((W ^ flip_w) | any_w)`; the INNERMOST level's list is its 16-digit RUNS whose kind mask is not empty, a word
a run (its number above its 16-bit kind mask, the mask a unit's live leaves without a second reading of the masks), and
the list records whether every listed run is FULL (all 16 bits). The read union is the ruled first form (Blake, 2026-11-28): each claimed
atom loads only the union's leaves and each head computes over its own weights; at `G = 1` the union is the read side.

## <a id="terms"></a>The terms

The touched set `prod_l W_l  U  prod_l U_l` is `D + 1` DISJOINT PRODUCTS over the storage levels `0 .. D - 1`: term 0
`prod_k W_k` (the only term that writes), and read term `t` (1 to `D`) `prod_{k < t - 1} (U & W)_k x (U & ~W)_{t - 1} x
prod_{k > t - 1} U_k`; each leaf of the union is in exactly one. A term's UNITS are the atoms of its lists' product
(the outer digits and an inner run), numbered `0 .. prod_k n_k - 1`, the innermost fastest (consecutive units are
neighbouring pages). A term is WHOLE when every run of its inner list is full: a POSITION is then one atom, copied whole;
otherwise a position is `kGroups` consecutive atoms, a lane group's each, its live leaves copied as pieces (the two
measured patterns of decode_ring: WRITE_ALL / READ_ALL and WRITE_ONE / READ_ONE by the PIECES ring). Warp 0 builds the
term table, a lane a term: its lists, the split levels' lengths and their inverses (every level's but the outermost,
[below](#exact)), its units, its first position and whether it is whole; its positions (a whole atom each, or a lane
group's atom each) give its END, its inclusive count, which goes into the control words, the terms' ends side by side so
a position finds its term in 16-byte loads (one to `D` 3, two at `D` 4); the last term's end is the head's positions.

## <a id="exact"></a><a id="resolve"></a>Exact mixed radix

A unit's digits are split from its number by EXACT MIXED RADIX (Blake, 2026-11-27: no padded fields, no holes): `q / n`
is the high word of `q x m`, `m = ceil(2^32 / n)` held as a low word and a high bit (`n = 1`'s `m` is `2^32`), so a
split costs `IMAD.HI`, `IMAD` (the high bit's `q`) and `IMAD` (the remainder). A unit takes `D - 1` splits, innermost
first: the quotient the last leaves is the outermost level's digit, under that level's length because the unit is under
its term's units. It is exact while `q (n - 1) < 2^32`:
the innermost split's `q` is under `N / 16 <= 2^28` and its `n` at most 16 runs; an outer split's `q` is under the
product of the levels outside it, at most `2^24`, and its `n` at most 256 -- so it is exact over the whole contract
(`D <= 4`, `B_l <= 256`; `tests/unit/test_decode_terms.py` checks the bound and the split). The inverses are a
compile-time table, `(2^32 - 1) / n + 1` for every `n` from 2 to 256 (`kInverses`, constant memory), read once a visit a
term's level: the path has no device division (a visit's head and sequence are split by the host's divisors,
[`decode.md#decodeparams`](decode.md#decodeparams)).

RESOLVED, a unit is its page's number, `head x atoms + atom` in 32 bits (its address `plane + number x page_bytes` formed at each use), its LIVE leaves (the term's 16-bit kind
mask on its run: `W`, `U`, or `U & ~W` for the last read term, read with the run from the inner list's word), its inner level's first row and its outer levels'
amplitude products (the write side's and each read head's). At `G > 1` a read term's live leaves are that mask under
the OR of each head's own 16 bits on the run, over the heads whose outer product is not zero (the ruled first form,
Blake, 2026-11-28: each claimed atom loads only the OR of the heads' exact masks): a leaf of the union's product that no
head reads is copied by no lane, and a unit none of whose leaves a head reads -- a DEAD ATOM, where the heads' sparse
levels disagree -- is claimed and dropped with no load (a whole read atom's dead hi lines and a dead atom's every copy
zero-fill; its slot holds no unit). The write term writes its every listed leaf whatever the heads read. A leaf's weight is
the unit's product times its inner digit's amplitude: zero for a head whose digit is dead. `tests/unit/test_decode_terms.py`
holds the loads, on the host, to exactly the written and read leaves at `G` 1, 2 and 4.

<a id="accesses"></a>THE SHARED ACCESSES of the lists and the terms (`docs/KERNEL_STANDARDS.md#s30`), each list 256 bytes on
a 256-byte boundary in its tenant:

| access | lanes and addresses | banks |
|---|---|---|
| an outer list's digit, stored (`make_lists`) | a set bit's lane stores its byte at the list's byte `prefix`: distinct bytes of one chunk's 32 consecutive | at most 8 words: conflict-free (bytes of a word one access) |
| the inner list's run word, stored (`make_lists`) | a listed run's lane stores its word at word `prefix` of the list: distinct words, at most 16, of one 64-byte span | 16 distinct banks: conflict-free |
| the terms' ends, the term's words (`open`, `resolve`) | every lane the same 16-byte words (the term is the warp's) | a broadcast |
| a run's word (`resolve`) | a lane group's unit's, of one term's inner list: at most 16 words, 64 bytes | the same word a broadcast, distinct words distinct banks: conflict-free |
| an outer list's digit (`resolve`) | a lane group's unit's: a position's units are consecutive, so a level's digits are consecutive bytes, or where the level wraps its last and its first | conflict-free but at a wrap whose last digit's word is the 33rd (a length of 129 to 132): 2-way, once |
| a head's mask word of the run (`resolve`, `G > 1`) | a lane group's unit's run: head `g`'s word `(1 + g) kWords` words past the run's, a position's runs consecutive, so a head's words are at most two consecutive words for the warp | a broadcast or two banks: conflict-free |
| the unit row, stored (`open`) and read (`issue`) | lane group `k`'s `G + 3` words at `(warp kGroups + k)(G + 3)`, every lane of a group the same word | the groups' strides 4, 5, 7, 11 words: `kGroups` distinct banks a word, each a broadcast within its group: conflict-free |
| a slot's header entry, stored (`issue`) and read (`consume`) | lane group `k`'s words at `16 + k kEntry` bytes past the header (`kEntry = 12 + 4 G`), every lane of a group the same word; a whole atom's entry the one at `k = 0` | strides of 4, 5, 7 or 11 words: distinct banks across the groups, a broadcast within one: conflict-free |


## <a id="walk"></a><a id="issue"></a><a id="consume"></a>The walk

A warp's own pipeline (`//: @barrier-free`): it takes BLOCKS of positions from the head's word ([below](#claim)), opens
each position (its term by the terms' ends, its unit for each lane group, resolved), and
streams ITEMS through its ring: a whole atom is one item; a pieces position is as many items as its lane groups' most
live leaves, each item a lane group's next live leaf. Every branch of the walk is on a vote (the cursor's validity, its modes, the
next position), so each is the warp's. A trip ISSUES item `n`'s copies into slot `n % K` (16-byte `cp.async`,
unpredicated: a dead copy reads nothing and zero-fills bytes no consumer reads, or repeats the page's last chunk) and
its header, commits a copy group, and once `n >= K -
1` waits the group of item `n - K + 1`, syncs the warp, CONSUMES that item from shared memory and syncs the warp again
(the slot's issue edge). Consuming: a whole written atom's sixteen leaves (a lane group a leaf, `16 / kGroups` trips
of its own loop, a whole read atom's another) are each deposited, re-rounded to their group's exponent, stored from registers into the page and read by every head
([update first, then read](decode.md#update-then-read)); a whole read atom's leaves are read from the hi plane (at `G > 1` its trips with no live leaf skipped); a pieces item's
lane groups compute their own leaf, a lane group with none made inert (its exponent and mass zero, its weights zero, its
stores predicated off in the instruction). When the takes run out the warp commits empty items until its last real one is consumed.

<a id="claim"></a>THE TAKES. The head's claimed word counts TAKES, each its first lane's `atom.inc` (a limit of
`2^31 - 1`, never reached), and take `t` claims a BLOCK: positions `[t b, t b + b)` while `t` is under the visit's
`blocks`, past them the one position `blocks (b - 1) + t`. `make_terms` sets the block `b` from the head's positions `P`
and its warps `V x 16` (`V` its visits): 4 where `P >= 32 V 16` (each warp takes 8 blocks or more), 2 where `P >= 16 V 16`,
else 1; and `blocks = (P - 2 V 16) / b`, so the head's last two positions a warp are taken one at a time and its warps end
within a trip or two of each other. A head of no more positions than its warps (`P <= 16 V`) takes nothing past the
warps' first takes: they hand out exactly `[0, 16 V)`, which covers its positions, so no warp waits a round trip for a
take that can hold none (the setup's slowest walk, `data:records/fsla/measure/lab/decode_step.run/20261129T183318Z-734520-8add206a/output.json`). A visit's every warp takes before the prologue (that round trip under it); a block's
first trip reads the take made when the block before it opened and takes the next -- a round trip a block, under the
block's trips -- unless the block reaches the head's end, so every take is read before the walk ends and the head's
reset follows them all. THE FORM THE ASSEMBLER ALLOWS: a one-lane `atom.add`, or an `inc` without a limit (`-1`), is
aggregated over the warp by ptxas, whose broadcast shuffle waits on the round trip four instructions later, wherever the
source reads the value; an `inc` with a limit cannot be aggregated, and its old value is written into the register the
loop carries (the atom's `old` operand), so the only wait on its scoreboard is the shuffle at the next block (the desk's
SASS, `timed<64, 2, 0>`: one `SHFL.IDX` in the walk's loop waits on the take's scoreboard, which nothing else in the loop
writes).

The walk is built at `G` 1, 2 and 4 ([`decode.md#build-order`](decode.md#build-order)); the arms of `G = 8` compile
the prologue and the finish over the read union and a stub walk ([below](#registers)).

## <a id="run"></a>The composition, `run`

`Step::run(tracer)` is the step's body: the kernel `decode_step_kernel` is its launch's two edges around it. Each visit's parts -- the prologue, the walk, the finish (`Phase`) -- are
marked by `tracer.phase(part)` -- the prologue's three (the stage, the lists, the terms), the walk and the finish's three
(the fold and its adds, the head's join, the outputs) -- the kernel's tracer (`NoPhases`) marks nothing; the visits' stamps in the stamped variant are owed, to be read by the
kernel's perf-cell row's stamped run. The visits' loop, the queue's words and the exit are
[`decode.md#queue`](decode.md#queue)'s.

## <a id="sass-read"></a>The SASS, read on the desk

The arm `(64, 2, 1)` as built (`bazel build //csrc/fsla:decode_sass` and `//:static_manifest`, sm_90a, the pinned
toolkit; the components by the inline line marks of a build of the same composition, since deleted): 1,747 instructions, 105 registers, no spill and no stack at any of the 32 arms (the `G = 8`
arms' walk a stub, [below](#registers)). A loop's count is static (a loop's instructions, not its trips).

| component | read | the budget's line |
|---|---|---|
| the stage | no loop: 90 for its two chunks and the value, ~40 a chunk; one round trip | ~38: held (1.05x) |
| the lists' chunk | 8 chunks unrolled, ~19 a chunk executed (209 static over the outer and inner forms) | ~17: held (1.1x) |
| the terms | 51, with the take's block and its blocks (6) | ~8 a level: held |
| open and resolve | 54 (one site; 57 at `d_v` 32): the validity's load, compare, vote and branch 4; the term's compares and select 6; the term's words 3 loads and an address; the mode votes 4; the unit's number and hold 5; the inner split 4, its list word 3 and its unpacking 2; the outer level's digit 2, its row, stride and amplitudes 7; the inner row 2; the page 4; the shared window's base (the terms', the lists') 6; the next region's mark 1 | ~51, the tenants' bases at their price (the ledger's row, [`../tools/budgets.md#ledger`](../tools/budgets.md#ledger)): held (1.06x) |
| the walk's item loop (issue, consume and the cursor, every mode) | 769 (1,103 at `G = 4`): the unit row's stores and loads, the page's number made an address at each use | -- |
| the take, a block | the vote on the block's count, its number shuffled, the block's first position and count, the vote on the head's end, the take and its branch region: ~18, a trip's share ~3 at a block of 4 | ~15: held |
| a whole written atom's trip (a leaf a lane group) | 161 (its own loop; the read atom's 39; at `G = 4` 194 and 78) | ~150 at the deposit's price (~13 a channel, [`../tools/budgets.md#prices`](../tools/budgets.md#prices)): held. At 4 trips an atom ~610 of the copy stream's 2,284 issue slots, 0.27 of the issue: bound by bytes |
| the finish's fold sum | unrolled over the CTA's trips (16 shared loads, the adds, 1 `RED` a sum); the head's last visit's output loop 34; a lone visit's outputs unrolled over its trips (32 shared loads, the adds, the division, the store: ~75) | ~20 a column: held |

THE SASS GATE'S DECLARATIONS (`arms.bzl`, the largest count over the arms): `loop_convergence` 14 (the arms of `G` 1, 2
and 4; 6 to 10 at `G = 8`'s stub, [below](#convergence)) and `load_in_trip` 2 (the head's last visit reads its sums after the join, one
round trip a head). No expansion is declared: the views' strides and the page's number are 32-bit
([`decode.md#offsets`](decode.md#offsets)), the inverses a table and the ticket's split the host's divisors, the
output's division `__fdividef` (2 ulp, inside its bf16 rounding); `load_behind_load` holds at 0.

<a id="convergence"></a>THE CONVERGENCE SWEEP. Every convergence instruction (`BSSY`, `BSYNC`, `BRA.DIV`) the visit loop
holds was read to its cause; the visit loop holds the whole visit, so a once-a-visit branch counts as a hot loop's does.
The forms that hold none: a branch on a value the assembler cannot see is the warp's made a vote (the walk's cursor modes)
or a ballot's (the warp's index, `uniform_warp`); a lane's conditional store or load becomes the same word stored by every
lane, or the load unconditional inside its row and its value selected; a store predicated in the instruction; a loop
bounded by the call's width (the lists' chunks) unrolled to the level's 8 chunks; every `cp.async` unpredicated, a dead one
zero-filling unread bytes or repeating the page's last chunk; the whole atom's written and read trips two loops; the
finish's sums and its zeroing unrolled over the CTA's trips (bounded by the warp's index, those loops cost a region each
and an arm a stack frame); the head's last visit's output loop is bounded by the warp's index, its two loads the loop's
own (the `load_in_trip` declared). A one-lane atomic in inline assembly, predicated or added by every lane, is
branched by the assembler as an `if` around `atomicAdd` is (and aggregated, but an `inc` with a limit, [above](#claim)).
LEFT, 14 at `G` 1, 2 and 4, each a convergence region the assembler places:

| site | count | cause |
|---|---|---|
| the two takes (the visit's first, before its prologue, and the walk's) | 2 + 2 | a one-lane global atomic predicated in the instruction: the assembler branches its lane around it |
| a whole atom's two trip loops (written, read) | 2 + 2 | each loop's region under the item's mode (a vote) |
| the lone visit's finish (`visits == 1`) | 2 | its early return from the finish: the paths' join is a region |
| the CTA's sums (`G (DV + 1)` over 512 threads) | 2 | the threads past the sums branched around their loads and their `RED` |
| the head's join (warp 0's atomic) | 2 | a one-lane atomic, aggregated |

The step's time and phase timeline are `decode_step`'s rows (`data:records/fsla/measure/lab/decode_step.run/20261129T183318Z-734520-8add206a/output.json`):
measured on the H100 at the composition before the takes and the lone visit, and owed again at this one.

## <a id="registers"></a>The registers a lane holds, by `G`

THE LINE (`docs/KERNEL_STANDARDS.md#s32` item 3, a lane at the walk's peak, 128 the cap at 512 threads): `8 G` channel
sums and `ceil(G / kLanes)` masses (head `g`'s mass is lane `g mod kLanes` of its group's, so a group's lanes split the
heads' masses rather than each holding all), a leaf's working set (~16: its hi and lo words, its exponent and mass, eight
converted channels), the cursor's live leaves and modes (~4), the loop's own (~10: the position, the block's count, the
take, the slot, the trip counts) and the item's addresses and an issue's or a resolve's transients. The cursor's weights,
inner row and page number live in the lane group's unit row in shared memory, read back at each item's issue (the line's
re-derivation, priced in [the components](#components)); a head's weight is formed at its use; the block's words are
read where a block opens.

| `G` | the line's sums | measured registers over the arms (`//:static_manifest`) |
|---|---|---|
| 1 | 9 | 105 to 112 |
| 2 | 17 | 104 to 119 |
| 4 | 33 | 123 to 126 |
| 8 | 65 | over 128: the walk spills 16 to 48 bytes at every arm |

AT `G = 8` the walk does not fit: with no consume at all its open, resolve and issue hold ~114 registers beside the
sums, and the whole written atom's deposit then passes the cap. Its arms compile a stub walk and the entry refuses the
call by name. The register shape at `G = 8` is the owner's choice, each a measured trade: 384 threads at `G = 8` (170
registers a lane; twelve warps, so the lists' sixteen warps at `D = 4` take two rounds), four channels a lane at `G = 8`
(a leaf over `DV / 4` lanes, half the leaves a warp holds at once), a declared spill of a few words a lane in L1, or a
producer warp feeding consumers that hold the sums alone (`decode_ring`'s PRODUCER form, `data:records/fsla/measure/lab/decode_ring.run/20261128T101237Z-308146-858cf01b/output.json`).
