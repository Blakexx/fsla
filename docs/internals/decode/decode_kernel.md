# `csrc/fsla/src/decode/decode_kernel.cuh` — the step's components

The decode step's device code, one struct `Step<Bt, DV, LEVELS, GROUP>` whose methods are its components and whose
`run` composes them ([below](#run)); the kernel around `run`, its launch and its host entry are [`decode.md`](decode.md), the floor its bytes are priced against
[`decode_floor.md`](decode_floor.md). Symbols as `decode.md`'s: `B_l` a level's width, `D` the levels, `G` the read heads a
write head, `DV` the arm's value width, an atom 16 leaves.

## <a id="components"></a><a id="shape"></a>The components, and the budget each is held to

`decode_kernel.cuh` holds the step's device code as one struct, `Step<Bt, DV, LEVELS, GROUP>`: the arm's shape, its
shared memory and a method a component (`docs/KERNEL_STANDARDS.md#s19`: a component is a device function of one job).
`run` composes them ([below](#run)): a CTA takes a visit (a write head) by the queue's cursor, runs the PROLOGUE (the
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
| `geometry` | thread 0, once a kernel | `D` levels | ~10 a level: integer | none (once) |
| `stage` | every warp, a visit | `ceil(S C / 16)` = 2 chunks a warp | ~26 a chunk: 2 global loads (the digit, the scale), 1 float conversion by the float pipe (`LOP3` + `FADD`), 1 `FMUL`, 1 shared store, 1 vote, 1 shared store by lane 0, ~18 integer and address | latency: one L2 round trip a chunk (the producer's rows are resident): ~2 x 600 cycles |
| `make_lists` | warp `w < 4 D`, a list each, a visit | an outer level's `ceil(B_l / 32)` = 8 chunks; the inner level one pass | ~16 a chunk: `1 + G` shared loads, 3 logic, 1 vote, 2 POPC, 1 shared store; the inner pass ~25 | latency: 8 dependent shared round trips, ~400 cycles |
| `make_terms` | warp 0, a lane a term, a visit | `D` levels a lane | ~35 a level: 1 shared load, a 32-bit division (`(2^32 - 1) / n`, the expansion's ~20), 6 integer; the scan 5 x 3 | latency: `D` divisions, ~300 cycles |
| `open` + `resolve` | every lane, a position | 1 a position | `kTerms - 1` x 2 shared loads + compares; ~14 a level (3 integer for the exact split -- `IMAD.HI`, `IMAD`, `IMAD` -- 1 shared load of the list's digit, `1 + G` shared loads and `FMUL`s of the amplitudes, 1 shared load of the stride, 2 address); the inner run's `1 + G` mask words; the page's 64-bit address: ~55 at `D` 2 | issue |
| `claim` | lane 0, a position, a position ahead | 1 | 1 global atomic, 1 shuffle, a branch (3) | latency hidden: used a position later |
| `issue`, whole written | every lane, an atom | `ceil(198 / 32)` = 7 copies | 7 `LDGSTS` + ~2 address each, the header by lane 0 (~6 shared stores) | HBM: 3,168 B read |
| `issue`, whole read | every lane, an atom | `ceil(134 / 32)` = 5 copies | 5 `LDGSTS` + ~3 address each (the tail's select), the header | HBM: 2,208 B |
| `issue`, pieces | every lane, an item of `kGroups` leaves | 1 round | FLO/POPC for the next leaf, 3 (read) or 4 (written) predicated `LDGSTS`, ~12 address, the entry by `j == 0` (`2 + G` amplitude loads and multiplies, ~8 shared stores) | HBM: 272 B a read leaf, 427 + 249 a written leaf (64-byte grain) |
| `consume`, whole written | every lane, an atom | `16 / kGroups` = 4 trips | ~115 a trip: 4 shared loads (hi, lo, exponent, mass), 2 amplitude loads; the deposit 8 `PRMT` + 8 I2F + 8 `FFMA`; the group's max 8 `FMNMX` + 2 `SHFL`; the exponent 4; 8 x (`FMUL`, `F2I`, 2 clamps); the pack 6 `PRMT`; 2-4 stores; the read 8 I2F + `G` x 9 `FFMA` | the copy stream: 6,336 B an atom at 2,899 GB/s |
| `consume`, whole read | every lane, an atom | 4 trips | ~30 a trip: 3 shared loads, 1 amplitude load, 8 I2F, 1 exponent build, `G` x 9 `FFMA` | HBM: 2,208 B at 3,218 GB/s |
| `consume`, pieces | every lane, an item | 1 | read ~35, written ~120 (the trip's above, one leaf a lane group) | as `issue`'s |
| the walk's loop | every lane, an item | 1 | commit, wait, 2 `__syncwarp`, slot rotation, the exit vote: ~12 | none |
| `finish` | every warp, a visit | `log2(kGroups)` = 2 rounds | `2 x 9 G` shuffles; the fold row's `9 G` shared stores by `kLanes` lanes; `G (DV + 1) / 512` threads' 16 shared loads and 1 `RED`; the join (fence, barrier, 1 atomic); the head's last visit `G d_v / 512` outputs | latency: two barriers, one atomic round trip |

AT THE REFERENCE CELL, a warp's walk per unit (the lines above, summed), against the SM's issue at the unit's bytes:
- a WHOLE WRITTEN ATOM: ~55 (open) + 3 (claim) + 20 (issue) + 460 (consume) + 12 (loop) = ~550 warp instructions for
  6,336 bytes; the SM moves those bytes in 571 cycles at the copy stream's 11.10 B a cycle (2,899 GB/s over 132 SMs at
  1.98 GHz, warpline's `h100-80gb-hbm3` rates), whose 4 schedulers issue 2,284: 0.24 of the issue. Bound by bytes.
- a SCATTERED READ ITEM (4 leaves of 4 atoms): ~55 + 3 + 40 + 35 + 12 = ~145 for 4 x 272 = 1,088 bytes, 88 cycles at
  the read stream's 12.42 B a cycle, 351 issue slots: 0.41 of the issue. Bound by bytes and latency (decode_ring's
  READ_ONE PIECES: 0.80 of its floor at the 64-byte grain).
- THE PROLOGUE: ~2,000 cycles a visit (two L2 round trips, the lists' ~400, the terms' ~300, three barriers), the
  fixed cost the step's setup floor is.

## <a id="smem"></a><a id="ring"></a>Its shared memory

ONE `SmemLayout` (`Step::Smem`), every tenant sized at compile time from the card's budget (R12): the amplitudes
(`S x D x 256` fp32), the mask words (`S x D x 8`), the lists (`4 x D x 256` bytes, a kind and a storage level each),
the value (`DV` fp32), the term table (`D + 1` terms), the control words, and THE RINGS in what the budget leaves
(`Rest`): a ring a warp of `K` slots, `K` the slots the rest holds over the 16 warps, at most 8 (decode_ring's
measured form) and at least 2. A slot is a unit's bytes -- a page (the widest item, 3,168 B at `DV` 64) -- and a
header: a kind word (present, written, whole) and an ENTRY a lane group (the page, the leaf's row, its write weight and
its `G` read weights). At `(64, 2, 1)` on the H100, `K` = 4; at `G = 8, D = 4`, 3. A wide call runs a shallower ring,
never a fallback. Every tenant states its two edges (R21): the tables are written in the prologue and read after its
barriers; a slot's COMPLETION edge is the warp's copy-group wait `K - 1` items after its issue, its ISSUE edge the
warp's own `__syncwarp` after its last read, before the next copy into it (the ring is the warp's own); the fold's rows
take the rings' bytes after the CTA barrier that ends every warp's walk.

## <a id="geometry"></a>The geometry

Once a kernel, thread 0 writes the call's level geometry from its arguments: each declared level's first mask word, the
stage's chunks (a level and its first digit each), and each storage level's ATOM STRIDE, `prod_{k' > k} B_{stored[k']} / 16`
(the innermost's 1: its run is the atom's low part). An atom of the plane is `sum_{k < D - 1} d_k x stride_k + run`.

## <a id="stage"></a>The stage

A warp a chunk: lane `i` loads digit `32 c + i` of its side's row (an unconditional load inside the row; past a
16-wide level, the row's last digit, its value dropped), writes its AMPLITUDE `digit / 255 x scale` (the byte made
fp32 on the float pipe: `0x4B000000 | digit` less 2^23) at its side's row offset, and the chunk's ballot of
`digit != 0` is a MASK WORD (the step takes no masks: it ballots the digits it loads, Blake, 2026-11-27). The first
`DV` threads stage the value as fp32, zero past the call's `d_v`.

## <a id="lists"></a>The lists

From the masks, a level's KIND words: the write side's `W`, the read union `U = OR_g R_g`, `U & W` and `U & ~W`. A warp
a (kind, storage level): an OUTER level's list is its kind's digits in order, a ballot a chunk (each set bit's place
its prefix count); the INNERMOST level's list is its 16-digit RUNS whose kind mask is not empty, and the list records
whether every listed run is FULL (all 16 bits). The read union is the ruled first form (Blake, 2026-11-28): each claimed
atom loads only the union's leaves and each head computes over its own weights; at `G = 1` the union is the read side.

## <a id="terms"></a>The terms

The touched set `prod_l W_l  U  prod_l U_l` is `D + 1` DISJOINT PRODUCTS over the storage levels `0 .. D - 1`: term 0
`prod_k W_k` (the only term that writes), and read term `t` (1 to `D`) `prod_{k < t - 1} (U & W)_k x (U & ~W)_{t - 1} x
prod_{k > t - 1} U_k`; each leaf of the union is in exactly one. A term's UNITS are the atoms of its lists' product
(the outer digits and an inner run), numbered `0 .. prod_k n_k - 1`, the innermost fastest (consecutive units are
neighbouring pages). A term is WHOLE when every run of its inner list is full: a POSITION is then one atom, copied whole;
otherwise a position is `kGroups` consecutive atoms, a lane group's each, its live leaves copied as pieces (the two
measured patterns of decode_ring: WRITE_ALL / READ_ALL and WRITE_ONE / READ_ONE by the PIECES ring). Warp 0 builds the
term table, a lane a term: its lists, their lengths and the lengths' inverses, its units, its positions and its first
position; the head's positions are their sum.

## <a id="exact"></a><a id="resolve"></a>Exact mixed radix

A unit's digits are split from its number by EXACT MIXED RADIX (Blake, 2026-11-27: no padded fields, no holes): `q / n`
is the high word of `q x m`, `m = ceil(2^32 / n)` held as a low word and a high bit (`n = 1`'s `m` is `2^32`), so a
level costs `IMAD.HI`, `IMAD` (the high bit's `q`) and `IMAD` (the remainder). It is exact while `q (n - 1) < 2^32`:
the innermost split's `q` is under `N / 16 <= 2^28` and its `n` at most 16 runs; an outer split's `q` is under the
product of the levels outside it, at most `2^24`, and its `n` at most 256 -- so it is exact over the whole contract
(`D <= 4`, `B_l <= 256`; `tests/unit/test_decode_terms.py` checks the bound and the split). The inverses are made once
a visit, `(2^32 - 1) / n + 1`, one 32-bit division a term's level: this path's only device division.

RESOLVED, a unit is its page (`plane + (head x atoms + atom) x page_bytes`), its LIVE leaves (the term's 16-bit kind
mask on its run: `W`, `U`, or `U & ~W` for the last read term), its inner level's first row and its outer levels'
amplitude products (the write side's and each read head's). A leaf's weight is that product times its inner digit's
amplitude: zero for a head whose digit is dead, so a dead leaf of the union costs a multiply and no byte.

## <a id="walk"></a><a id="issue"></a><a id="consume"></a>The walk

A warp's own pipeline (`//: @barrier-free`): it claims positions from the head's word (`atomicAdd`, issued a position
ahead of its use), opens each (its term by the terms' first positions, its unit for each lane group, resolved), and
streams ITEMS through its ring: a whole atom is one item; a pieces position is as many items as its lane groups' most
live leaves, each item a lane group's next live leaf. A trip ISSUES item `n`'s copies into slot `n % K` (16-byte
`cp.async`, each predicated on the instruction, never a branch) and its header, commits a copy group, and once `n >= K -
1` waits the group of item `n - K + 1`, syncs the warp, CONSUMES that item from shared memory and syncs the warp again
(the slot's issue edge). Consuming: a whole written atom's sixteen leaves (a lane group a leaf, `16 / kGroups` trips)
are each deposited, re-rounded to their group's exponent, stored from registers into the page and read by every head
([update first, then read](decode.md#update-then-read)); a whole read atom's leaves are read from the hi plane; a pieces item's
lane groups compute their own leaf, a lane group with none made inert (its exponent and mass zero, its weights zero, its
stores predicated off). When the claims run out the warp commits empty items until its last real one is consumed.

The walk at `G = 1` is the one built ([`decode.md#build-order`](decode.md#build-order)); the arms of `G > 1` compile
the prologue and the finish over the read union and a stub walk.

## <a id="run"></a>The composition, `run`

`Step::run(tracer)` is the step's body: the kernel `decode_step_kernel` is its launch's two edges around it, and the
lab's `decode_step` runs it under a clock. Each visit's parts -- the prologue, the walk, the finish (`Phase`) -- are
marked by `tracer.phase(part)`: the kernel's tracer (`NoPhases`) marks nothing, the lab's stamps a warp's timeline, so
the lab times the library's composition itself. The visits' loop, the queue's words and the exit are
[`decode.md#queue`](decode.md#queue)'s.

## <a id="sass-read"></a>The SASS, read on the desk

The arm `(64, 2, 1)` as built (`bazel build //csrc/fsla:decode_sass`, sm_90a, the pinned toolkit): 1,896 instructions,
no spill and no stack at any of the 32 arms (the `G > 1` arms' walk is a stub: its `G` accumulators and its cursor's `G`
weights are owed their register budget, which at `G = 8` the walk as written exceeds). Its loops, static counts (a loop's instructions, not its
trips):

| loop | instructions | the budget's line |
|---|---|---|
| the walk's item loop (issue, consume and the cursor, every mode) | 755 | -- |
| a whole written atom's trip (a leaf a lane group: the deposit, the re-rounding, the stores, the read) | 208 | ~115: OVER, 1.8x. The price that was wrong: the deposit converts each channel twice (`I2FP` of the stored mantissa, then of the rounded one for the read: 16 `I2FP`, not 8), clamps it twice (VIMNMX, 16) and scales it by a multiply (`FMUL`, 20 with the weights); the line priced one conversion and no scale. At 4 trips an atom that is ~830 of the copy stream's 2,284 issue slots an atom: 0.36 of the issue, still bound by bytes |
| the stage's chunk loop | 88 | ~26: OVER, 3.4x. The operand views' 64-bit strides (`Span`, torch's) cost `IMAD.WIDE` pairs and `LDC`s of the view a chunk, and the side's view is selected a chunk; at 2 chunks a warp a visit, ~180 instructions a warp, inside the prologue's latency |
| the lists' chunk loop | 35 | ~16: OVER, 2.2x (the kind's select over its `1 + G` mask words, and the convergence the per-bit store keeps) |
| the finish's fold sum | 47 | ~20 a column (16 shared loads, 16 adds, 1 `RED`): held |

The SASS gate's findings each arm keeps are declared in `arms.bzl` with their reasons, at the largest count over the
arms: `loop_convergence` 63, `load_in_trip` 4, `expansion_integer_division` 6, `expansion_wide_integer` 11,
`expansion_float_division` 1. `load_behind_load` holds at 0 with no declaration: the stage issues its scale and its
digit before either is used, and its stores are predicated (a store under `if` let the assembler sink the scale's load
behind the digit's wait). The convergence count is the walk's lane-chosen stores and claims and the visit loop's joins:
OWED, a sweep that predicates each site or justifies it (predicating the walk's stores through inline assembly raises
the count: the sweep needs the compiler's own predication, a lab row's question). No device row has run: the step's time and phase timeline are `decode_step`'s rows ([`../../lab/decode_step.md`](../../lab/decode_step.md)), written with their floors and predictions and owed to the H100.

