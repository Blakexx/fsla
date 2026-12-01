# Decode's floor: a step's bytes by side, and the page's layout priced

The work function [`measure/floors/decode_step_work.py`](../../../measure/floors/decode_step_work.py) gives decode's
step's work on a cell for warpline's floor ([`floor.md`](../../guides/floors.md)). No gate reads it yet: no run manifest of the
step on a perf cell is stored, and no device row of the built step has run. This page reads the work function and answers the owner's layout
question (2026-11-28) from it. It is evidence only: the page's layout is Blake's decision.

Every price here is a byte cost measured by `decode_ring`'s records (`data:records/fsla/measure/lab/decode_ring.run/20261128T101237Z-308146-858cf01b/output.json`,
its measured section), or a layout's bytes priced at the measured grain where no row measures them (MODEL). `d_v` 64;
the state `(256, 256)`, 65,536 leaves, 4,096 atoms a write head. A STREAM is one write head of one sequence (`B x H_w`
of them).

## A step's bytes, by side

A written leaf is read, deposited, re-rounded and stored, then read by every head. A read-only leaf is read. Each is in
a WHOLE ATOM (its page's 16 leaves all touched, the page moved whole) or SCATTERED (one leaf of its page touched, its
pieces moved alone). The measured costs, by the PIECES ring (the walk's form), at the device's fetch granularity (64
bytes) and held to 32 bytes (`cudaLimitMaxL2FetchGranularity`, the caller's process-wide opt-in
`fsla.set_l2_fetch_grain(32)`, which no op sets: Blake, 2026-11-29). The work function prices a cell at the grain it
states (`l2_fetch_grain`, the fact decode's descriptor reads from the grain in force, `fsla.l2_fetch_grain()`), the
device's 64 bytes where it states none:

| touched | bytes a unit, 64-byte grain | at the 32-byte grain |
|---|---|---|
| a whole atom written | 3,168 read + 3,168 written | the same (whole sectors) |
| a scattered leaf written | 427 read + 249 written (REG: 366 + 249) | 316 + 249 (REG: 256 + 249, its sectors) |
| a whole atom read | 2,208 (138 a leaf) | the same |
| a scattered leaf read | 272 | 192 |

A partial sector's store reads nothing at its write-back: storing a leaf's exponents and mass by whole sectors
(WRITE_SECTORS) reads and runs as the partial stores do, within 0.4%. The rings' written leaf reads about 60 bytes over
REG's at either grain, a price not yet named.

The side a leaf falls on follows the state's LEVEL ORDER ([state.md](../state.md#level-order)): the levels ordered by
how many parties read them dense, the fewest outermost. At the alternating routing (the write side sparse on level A
with `k_w` live digits, every read head sparse on level B with `k_r`, each dense on the other level):

- G = 1: A and B each have one dense party, a tie kept in the declared order, so B is innermost: the write side's
  `k_w x 256` leaves fill `16 k_w` whole atoms; the read side's `(256 - k_w) k_r` read-only leaves are scattered.
- G = 8: A is dense for the eight read heads, B for the write side alone, so A is innermost: the write side's
  `256 k_w` leaves are scattered, and the read side's `16 k_r` atoms are whole (the heads sparse on one level, so the
  read union is `k_r` digits; where the heads disagree it grows to at most `8 k_r`, and the read bytes with it).

At `k_w = k_r = 16` (1/16 density on each side), a stream's step:

| `G` | written | read only | bytes, 64-byte grain | 32-byte grain |
|---|---|---|---|---|
| 1 | 256 whole atoms: 1.622 MB | 3,840 scattered leaves: 1.044 MB | 2.67 MB | 2.36 MB |
| 8 | 4,096 scattered leaves: 2.769 MB | 256 whole atoms but their written leaves: 0.530 MB | 3.30 MB | 2.84 MB |

At G = 8 the same step under the declared order (writes whole, reads scattered) moves 2.67 MB (2.36 at 32 bytes): the
party count puts the scattered leaves on the side whose leaf costs 2.5x (676 bytes written against 272 read), 1.24x a
step's bytes. Evidence for the order's rule; the rule is ruled and not changed here.

## Whether the step is bandwidth-bound

A step's bytes at the card's read rate are about 0.8 us (G 1) to 1.0 us (G 8) a stream. Its fixed cost, the launch and
a visit's prologue and finish, is MEASURED on the H100 by `decode_step` (`data:records/fsla/measure/lab/decode_step.run/20261129T183318Z-734520-8add206a/output.json`):
13.0 us at the composition that waited its claims and its finish's round trips (4.2 us outside the kernel, a prologue
of 2,000 to 3,000 cycles), predicted 8.8 us at the composition now (its second run owed); taken as 5 to 13 us, the bytes
equal it at about 6 to 16 streams and are 90% of the step past about 60 to 160.

- 1 to ~10 streams: the step is bound by its fixed cost and its latency (a stream's 2.7 MB is 20 KB an SM, about one
  ring's flight). The layout moves under a few percent of a step.
- ~100 to ~1,000 streams: the bytes bind. Warpline's floor on the work function at the shipped H100 rates
  (`h100-80gb-hbm3`) prices 1,000 streams at 0.82 ms (G 1) and 1.01 ms (G 8), the copy stream binding. A byte saved
  is time saved only where the walk holds its bytes' rate: whole atoms (0.88 of the floor at G 1; 0.6 to 0.7 at G 8,
  the G = 8 drop, unnamed). Scattered reads are not byte-bound in the walk's forms: held to the 32-byte grain their
  bytes fall 1.42x and their rate rises 1.11x.

## Three layouts, priced

1. SPLIT (today): `[16 hi lines 128 B][16 lo lines 64 B][32 B exponents][64 B masses]`, 3,168 bytes a page. 3,168 is not
   a multiple of 64, so every other page starts 32 bytes into a block: a scattered read leaf reads 272 bytes against
   256 aligned.
2. FOLDED plane: a leaf's hi and lo side by side (192 bytes), the same tail; 3,168 bytes. MODEL: a scattered leaf
   (read or written) as split's; a whole atom read (hi alone) reads the lo's blocks where the page's phase splits
   them, 2,656 bytes against 2,208 at the 64-byte grain, 2,144 at 32.
3. RECORDS, 3,328 bytes a page (52 blocks, every page block-aligned): (a) a 144-byte read record (hi, exponents, mass;
   16-byte aligned) and a lo plane of 64-byte lines, or (b) a 208-byte folded record (exponents and mass first, then
   hi, then lo, so a read takes its first 144 bytes). MODEL: a scattered read leaf 192 bytes at the 64-byte grain (the
   measured RECORD reads its 160-byte record's three blocks), 160 at 32; a scattered written leaf 256 read + 224
   written at 64 (224 + 224 at 32), plus the rings' measured excess (75 bytes at 64, 60 at 32, carried as split's); a
   whole atom read 2,304 (a) or 3,072 (b) at 64 (2,304 and 2,560 at 32); a whole atom written 3,328 + 3,328.

A stream's step at `k_w = k_r = 16`, and the carry's call (prefill reads and writes the whole state once, whole atoms,
hi and lo):

| layout | G 1, 64-byte grain | G 8, 64-byte grain | G 1, 32-byte grain | G 8, 32-byte grain | the carry |
|---|---|---|---|---|---|
| split | 2.67 MB | 3.30 MB | 2.36 MB | 2.84 MB | 25.95 MB |
| folded | 2.67 (1.00) | 3.41 (1.03) | 2.36 (1.00) | 2.83 (0.99) | 25.95 (1.00) |
| 144-byte record + lo plane | 2.44 (0.92) | 2.83 (0.86) | 2.32 (0.98) | 2.63 (0.93) | 27.26 (1.05) |
| 208-byte folded record | 2.44 (0.92) | 3.01 (0.91) | 2.32 (0.98) | 2.70 (0.95) | 27.26 (1.05) |

WHICH REGIME FAVOURS WHICH:

- Small batch (1 to ~10 streams), any G: no layout moves a step by more than about 3%. Split stands.
- Serving batch (~100 to ~1,000 streams): the caller's 32-byte fetch grain takes most of what a record
  would buy, on split's own page: 12% of a G = 1 step's bytes and 14% of a G = 8 step's, against a record's further 2%
  (G 1) and 7% (G 8, the 144-byte record). Without it, a record saves 8% (G 1) and 14% (G 8). Folded is neutral at
  G 1 and costs up to 3% at G 8. Where the scattered leaves bind, these byte shares are upper bounds on time: the walk
  turns a 1.42x byte cut into a 1.11x rate.
- The carry: split and folded move the same bytes; a record pays its padding, 5% of the carry's state traffic (25.95
  against 27.26 MB a head a call).
- A smaller change on split's page: padding it to 3,200 bytes (+1%) aligns every page to the block, a scattered read
  leaf 256 bytes against 272 at the 64-byte grain.

WHAT WOULD DECIDE IT, NOT YET MEASURED: a record page's whole-atom read and write and its scattered written leaf (the
MODEL rows); whether the step's own walk holds the 32-byte grain's prices (the stored rows hold it for the experiment's
launch alone); and the G = 8 drop's price, which bounds how much of the whole atoms' bytes turn into time.
