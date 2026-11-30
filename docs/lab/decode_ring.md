# `decode_ring`

Mirrors `measure/lab/experiments/decode_ring.cu`, an experiment of the lab
([`docs/internals/tools/lab.md`](../internals/tools/lab.md)).

What form of decode's walk holds the card's HBM rate on the state's pages? A decode step's bytes are the touched pages'
alone, scattered over a plane far larger than the cache, so the walk's form is decided by the bytes it holds in flight
and what it costs a byte. Four forms walk five patterns of a step's touched leaves:

- REG: a warp loads its position's pieces into registers and computes from them: one position in flight a warp (the
  walk as the library builds it today).
- BULK: a ring of `K` slots a warp in shared memory, each position's pieces landed by bulk copies (`cp.async.bulk`,
  issued by the warp's first lane, a slot's mbarrier counting its bytes) `K - 1` positions ahead of its use.
- PIECES: the same ring landed by 16-byte `cp.async` copies, every lane its chunks, a position a copy group.
- PRODUCER: warp 0 fills fifteen consumer warps' rings by bulk copies, a full and an empty barrier a slot.

The patterns: WRITE_ALL (an atom written whole: its page read, every leaf deposited, re-rounded to its group exponent
and stored, then read by every head); READ_ALL (an atom's sixteen leaves read only: its hi plane, exponents and masses);
WRITE_ONE and READ_ONE (one leaf an atom, scattered, written or read only; a position is one atom a lane group); and
RECORD (READ_ONE on a page laid out with a leaf's exponents and mass beside its hi line, a 160-byte record a leaf at
`d_v` 64 and 96 at 32: the layout a scattered read would want, measured and not adopted: the state's page is the owner's format). Each
at G = 1 and 8 read heads (`G x 9` accumulators a lane) and `d_v` 64, and at G = 8 and `d_v` 32; the `d_v` 64, G = 8
rows of REG, BULK and PIECES again with every warp's timeline stamped (PRODUCER's are not: its one warp's stamps
overflow its timeline row).

THE FORM. A CTA an SM of 512 threads; the plane 2^21 pages at `d_v` 64 and 2^22 at 32 (6.6 and 6.8 GB). Position `q` of
CTA `b` is its items `(b Q + q) L + k` (`L` the atoms a position), each item's atom an odd multiple of its index over
the plane, so a launch touches an atom at most once and every form walks the same atoms. The ring's depth is the slots
a warp's share of the 227 KB holds, at most 8: at `d_v` 64 WRITE_ALL 4, READ_ALL 6 (7 under the producer), the ONE
patterns 8; at `d_v` 32 every pattern 8. The plane holds small integers (an s16 hi at exponent -8, a zero lo plane, a
mass of 1 to 8) and every weight is 1 or 2, so every sum is exact whatever its order: the check sums every thread's
accumulators by head and channel against the host's, and compares every leaf CTA 0 wrote, byte for byte, against the
host's codec (WRITE_SECTORS: with every other leaf's exponents and masses of the page, against the fill). A row is GB/s the device: the bytes the pattern moves (its 32-byte sectors: a WRITE_ALL page in and out, a
READ_ALL page's hi plane and tail, a scattered leaf's hi line, lo line where written, and one sector each of exponents
and masses) over the launch's time, a timed row (a timed row: the timing session's, [`lab.md#timed`](../internals/tools/lab.md#timed)), the plane filled again in the row's layout before each call, untimed.

## The floors and the prices they rest on

| price | the record | figure |
|---|---|---|
| P1 HBM read | warpline's H100 rates, its floor fixture of the H100 80GB HBM3 (the row `hbm.read`) | 12.415 bytes a cycle an SM at 1.963 GHz: 3,218 GB/s |
| P2 HBM copy | the same, `hbm` (the bytes read and written) | 11.097 at 1.979 GHz: 2,899 GB/s |
| P3 a scattered row | `gather_rate` (`data:records/fsla/measure/lab/gather_rate.run/20261120T235122Z-a6009362/output.json`), a 2 GB table, 512 rows in flight a CTA | 9.71 cycles a 128-byte row a CTA: a scattered line at the stream's rate when 64 KB a CTA are in flight |
| P4 the copy engine's requests | `tma_box`'s record in the pinned data, `data:records/fsla/measure/lab/tma_box.run/20261128T034956Z-802475-98afad64/output.json` (a 48 KB stage by tensor copies, its rows `a tensor copy, 16-byte lines` and `a tensor copy, 128-byte lines swizzled`) | a 16-byte-line box 5.55x the 128-byte box (5,360 against 966 cycles a stage): about 0.57 requests a cycle an SM |
| P5 a dependent DRAM load | `clock_time` (`data:records/fsla/measure/lab/clock_time.run/20261118T172613Z-8072ad45/output.json`), four chained scattered loads of a 64 MB table | 2,069 ns: about 517 ns, 1,015 cycles at 1.963 GHz, unloaded |
| P6 issue | warpline's H100 rates, `issue` | 3.18 warp instructions a cycle an SM |

A row's FLOOR is its bytes at P1 (a read-only pattern) or P2 (a written one). HYPOTHESIS H-L, no record: under a
full card's load a scattered DRAM load's latency `L` is 1,000 to 2,000 cycles (P5 unloaded, up to twice it queued), so
a CTA holds its floor only with `12.4 L` = 12 to 25 KB in flight. REG's rows measure `L`: a REG warp holds one
position, so its rate is `16 x` the position's bytes over `L` plus its compute.

A position's instructions (counted from the source, G = 8, `d_v` 64; each class's share approximate): a leaf a lane
group read by every head, about 117 warp instructions a trip (8 conversions, a scale and 8 FMAs and a mass FMA a head, 8
table reads); written first, about 190 (the deposit's 90 and the reads'). Per SM: READ_ALL 4 trips a page, 2,144 bytes,
about 2.9 instructions a cycle at P1 (0.91 of P6); READ_ONE about 150 a position of 768 bytes, about 2.4 (0.76); BULK's
READ_ONE adds its first lane's 12 copies a position, about 100 instructions, 4.0 a cycle: over P6. WRITE_ALL about 1.4,
WRITE_ONE about 1.2. The producer's one warp issues a position's copies alone: about 100 instructions a READ_ONE position,
130 a WRITE_ONE one, 30 a WRITE_ALL page.

PREDICTION (written 2026-11-28, before the experiment's first run). A row's band is a fraction of its floor; the
prices each band rests on are named, so a miss stops only the rows that rest on the missed price.

| pattern | form | G 1, `d_v` 64 | G 8, `d_v` 64 | G 8, `d_v` 32 | rests on |
|---|---|---|---|---|---|
| WRITE_ALL | REG | 0.85-1.00 | not run | not run | P2, P5, H-L (16 x 3,168 bytes in flight is 50 KB) |
| WRITE_ALL | BULK, PIECES | 0.85-1.00 | 0.85-1.00 | 0.85-1.00 | P2, P3 (3 or 7 pages in flight a warp) |
| WRITE_ALL | PRODUCER | 0.85-1.00 | 0.85-1.00 | 0.85-1.00 | P2, P3, P6 (one copy a page) |
| READ_ALL | REG | 0.85-1.00 | not run | not run | P1, P5, H-L |
| READ_ALL | BULK, PIECES, PRODUCER | 0.85-1.00 | 0.70-0.95 | 0.70-0.95 | P1, P3, P6 (0.91 of the issue) |
| WRITE_ONE | REG | 0.75-1.00 | 0.75-1.00 | 0.75-1.00 | P2, P5, H-L (16 KB in flight, half the floor's bytes reads) |
| WRITE_ONE | BULK, PIECES | 0.80-1.00 | 0.80-1.00 | 0.80-1.00 | P2, P3, P4 |
| WRITE_ONE | PRODUCER | 0.35-0.80 | 0.35-0.80 | 0.35-0.80 | P2, P4, P6 (one warp's 16 copies a position) |
| READ_ONE | REG | 0.45-0.90 | 0.45-0.90 | 0.55-1.00 | P1, P5, H-L (12 KB in flight; 16 at `d_v` 32) |
| READ_ONE | BULK | 0.55-0.80 | 0.55-0.80 | 0.55-0.80 | P1, P4, P6 (its issue over P6) |
| READ_ONE | PIECES | 0.75-1.00 | 0.75-1.00 | 0.75-1.00 | P1, P3, P6 (0.84 of the issue) |
| READ_ONE | PRODUCER | 0.15-0.45 | 0.15-0.45 | 0.15-0.45 | P1, P4, P6 (one warp's 12 copies a position) |
| RECORD | REG | 0.45-0.90 | 0.45-0.90 | 0.55-1.00 | as READ_ONE's REG: its leaves a second 0.90-1.10 of READ_ONE's (latency, not bytes, binds) |
| RECORD | PIECES | 0.75-1.00 | 0.75-1.00 | 0.75-1.00 | as READ_ONE's PIECES: its leaves a second 1.10-1.30 of READ_ONE's (192 bytes against 160, at the sector's grain) |

NOT RUN, A FACT OF THE BUILD: REG holds a whole atom's pieces in registers, and beside G = 8 heads' 72 accumulators a
thread's 128 registers (512 threads on the 64K-register SM) do not hold them: ptxas spilled REG's WRITE_ALL and READ_ALL
at G = 8 at both widths (20 to 208 bytes of spill stores a thread, the experiment's build at its first commit), which the
lab refuses. The rings' trips are not unrolled, so no trip's shared loads are hoisted into another's registers, and they
hold G = 8 with no spill. Today's register-loaded walk cannot be widened to G = 8 heads a lane as it is.

THE SECTORS (`-- ncu --metric dram__bytes_read.sum --metric dram__bytes_write.sum`, a kernel's first launch): every
row's DRAM bytes within 10% of the bytes its pattern declares (its 32-byte sectors), so a scattered leaf moves 192 bytes
on the ruled page and 160 as a record at `d_v` 64 (128 and 96 at 32). Rests on: the L2 fetching a miss at the sector's
32 bytes. A row over by about a third would say the L2 fetches 64 bytes a miss (256 and 224), and every scattered
pattern's floor would then be priced on 64-byte grains.

Across the bands: the ring a warp by PIECES holds 0.75 of its floor or more in every pattern; REG falls under 0.9 on a
scattered read only; the producer falls on the scattered patterns, its one warp's issue the bound. G = 8 against G = 1
costs nothing but where the issue binds (READ_ALL, READ_ONE). The stamped rows' windows lie within 5% of their twins'.

WHAT IT WILL DECIDE: the walk's form (a free choice, made by measurement); whether a page laid out by leaf records
would pay on a scattered read (the page's format is the owner's: the row is his evidence); and `L`, the price every
decode prediction after it rests on.

## The second run: the separating rows, predicted

PREDICTION (written 2026-11-28, before the run the measured section reads). The stamped rows are REG's, BULK's and
PIECES': PRODUCER's one warp stamps a position's waits and copies, which at READ_ONE's 3,072 positions a CTA overflow
its timeline row, so PRODUCER's rows are unstamped alone. The bands above stand; those of the ONE patterns and RECORD
rest on the 32-byte sector, which the counters refute, and are read against the bytes the counters measure (the
measured section's OF THE FLOOR, BYTES MOVED). Three questions, each a row:

| row | the question | prediction | if it misses |
|---|---|---|---|
| the profiler's counters on every row: `smsp__inst_executed.sum`, `smsp__issue_active.sum`, `sm__cycles_elapsed.avg` and the issue stalls (`smsp__average_warps_issue_stalled_{long_scoreboard,short_scoreboard,mio_throttle,wait,math_pipe_throttle,not_selected}_per_issue_active.ratio`) | does the issue (P6) bind the rings at G = 8 (READ_ALL 0.70x and WRITE_ALL 0.81x of G = 1)? | the executed instructions a position are the compiled loop's (the static ledger, `-- ledger --static`) within 10%: READ_ALL by PIECES 229 at G 1 (the steady trip's 85 and four leaf trips of 36) and 564 at G 8 (84 and four of 120); WRITE_ALL by PIECES about 773 and 1,115 (117 and four of 164; 127 and four of 247). At G 8 the SM issues about 2.0 instructions a cycle on READ_ALL and 1.4 on WRITE_ALL, at most 0.70 of P6: the issue does not bind, and the leading stall is a leaf trip's shared loads (`short_scoreboard`) | over 0.90 of P6, or instructions 1.5x the compiled count: P6 binds, and my count of a trip is the wrong price |
| WRITE_SECTORS, REG, `d_v` 64, G 1 and 8 | does a partial sector's store (a leaf's 2 exponent bytes and 4 mass bytes) cost a DRAM read at its write-back? | as WRITE_ONE by REG within 5% in bytes read (366 a leaf) and in rate: the tail's sectors are read by the leaf's own loads before its stores, so their merge reads nothing | its reads fall by 32 bytes a leaf or more and its rate rises 10% or more: a partial sector's write-back reads its sector, and the scattered write is priced by whole sectors |
| the scattered patterns with the L2's fetch granularity held to 32 bytes, REG and PIECES, `d_v` 64 G 1 and `d_v` 32 G 8 | is the 64-byte grain the device's fetch granularity (`cudaLimitMaxL2FetchGranularity`, the run prints the device's own)? | the reads fall to the sectors: READ_ONE 192 to 216 bytes a leaf at `d_v` 64 (from 272; the odd atoms' hi lines start 32 bytes into a block, a 3,168-byte page), RECORD 160 (from 192); at `d_v` 32 READ_ONE 128 to 160, RECORD 96. PIECES' READ_ONE rises 1.15-1.30x in leaves a second, REG's less (one position in flight, latency binds) | the reads stand at the 64-byte grain: the grain is the L2's own, not a limit a step sets |

MEASURED (the timed run: NVIDIA H100 80GB HBM3, Nebius preemptible VM bench-20261128-095947, driver 580.196.07; 2026-11-28, the experiment
at 5ef1f15c; 7 repetitions; the counters: 2026-11-28, the experiment at 9bd551f7,
`-- ncu`, each kernel's median over its launches in one repetition, a launch 132 CTAs). A row's GB/s is its declared
bytes (its 32-byte sectors) over the launch's time; OF THE FLOOR is that against P1 (a read-only row) or P2 (a written
one); OF THE FLOOR, BYTES MOVED is the DRAM bytes the counters measured over the same time against the same floor. The
counters' columns: the DRAM bytes against the declared (a read-only row's written bytes, which it declares none of, in
MB: the sums, and a stamped row's timeline), the executed warp instructions a position, the SM's issue (executed
instructions over its cycles) and the issue stall with the most warps a cycle:

| pattern | form | `d_v`, G | GB/s | of the floor | of the floor, bytes moved | read, of declared | written, of declared | read a leaf, bytes (declared) | instructions a position | issue a cycle an SM | leading stall |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| WRITE_ALL | REG | 64, 1 | 2,580 | 0.89 | 0.88 | 1.01 | 0.96 | 200 (198) | 516 | 0.83 | long_scoreboard |
| WRITE_ALL | BULK | 64, 1 | 2,591 | 0.89 | 0.88 | 1.01 | 0.96 | 200 (198) | 783 | 1.27 | long_scoreboard |
| WRITE_ALL | PIECES | 64, 1 | 2,584 | 0.89 | 0.88 | 1.01 | 0.96 | 200 (198) | 778 | 1.24 | short_scoreboard |
| WRITE_ALL | PRODUCER | 64, 1 | 2,562 | 0.88 | 0.87 | 1.01 | 0.96 | 200 (198) | 845 | 1.35 | short_scoreboard |
| READ_ALL | REG | 64, 1 | 2,829 | 0.88 | 0.91 | 1.03 | (3 MB) | 138 (134) | 122 | 0.62 | long_scoreboard |
| READ_ALL | BULK | 64, 1 | 2,820 | 0.88 | 0.90 | 1.03 | (3 MB) | 138 (134) | 245 | 1.26 | long_scoreboard |
| READ_ALL | PIECES | 64, 1 | 2,848 | 0.89 | 0.91 | 1.03 | (3 MB) | 138 (134) | 230 | 1.19 | short_scoreboard |
| READ_ALL | PRODUCER | 64, 1 | 1,224 | 0.38 | 0.39 | 1.03 | (2 MB) | 138 (134) | 467 | 1.02 | long_scoreboard |
| WRITE_ONE | REG | 64, 1 | 1,426 | 0.49 | 0.59 | 1.43 | 0.97 | 366 (256) | 155 | 0.42 | long_scoreboard |
| WRITE_ONE | BULK | 64, 1 | 1,274 | 0.44 | 0.58 | 1.67 | 0.97 | 427 (256) | 648 | 1.58 | long_scoreboard |
| WRITE_ONE | PIECES | 64, 1 | 1,241 | 0.43 | 0.56 | 1.67 | 0.97 | 426 (256) | 240 | 0.57 | short_scoreboard |
| WRITE_ONE | PRODUCER | 64, 1 | 400 | 0.14 | 0.17 | 1.43 | 0.97 | 366 (256) | 1,192 | 0.88 | long_scoreboard |
| READ_ONE | REG | 64, 1 | 1,666 | 0.52 | 0.73 | 1.42 | (3 MB) | 272 (192) | 52 | 0.43 | long_scoreboard |
| READ_ONE | BULK | 64, 1 | 1,506 | 0.47 | 0.66 | 1.42 | (3 MB) | 272 (192) | 404 | 3.03 | wait |
| READ_ONE | PIECES | 64, 1 | 1,811 | 0.56 | 0.80 | 1.42 | (3 MB) | 272 (192) | 89 | 0.82 | mio_throttle |
| READ_ONE | PRODUCER | 64, 1 | 184 | 0.06 | 0.08 | 1.42 | (3 MB) | 272 (192) | 862 | 0.79 | long_scoreboard |
| RECORD | REG | 64, 1 | 1,802 | 0.56 | 0.67 | 1.20 | (3 MB) | 192 (160) | 54 | 0.58 | long_scoreboard |
| RECORD | PIECES | 64, 1 | 2,212 | 0.69 | 0.83 | 1.20 | (3 MB) | 192 (160) | 64 | 0.86 | mio_throttle |
| WRITE_SECTORS | REG | 64, 1 | 1,419 | 0.49 | 0.59 | 1.43 | 0.97 | 366 (256) | 188 | 0.51 | long_scoreboard |
| WRITE_ALL | BULK | 64, 8 | 2,101 | 0.72 | 0.73 | 1.01 | 1.00 | 200 (198) | 1,101 | 1.45 | short_scoreboard |
| WRITE_ALL | PIECES | 64, 8 | 2,111 | 0.73 | 0.73 | 1.01 | 1.00 | 200 (198) | 1,124 | 1.47 | long_scoreboard |
| WRITE_ALL | PRODUCER | 64, 8 | 2,098 | 0.72 | 0.73 | 1.01 | 1.00 | 200 (198) | 1,218 | 1.57 | short_scoreboard |
| READ_ALL | BULK | 64, 8 | 1,977 | 0.61 | 0.63 | 1.03 | (3 MB) | 138 (134) | 584 | 2.12 | not_selected |
| READ_ALL | PIECES | 64, 8 | 2,010 | 0.62 | 0.64 | 1.03 | (4 MB) | 138 (134) | 566 | 2.12 | not_selected |
| READ_ALL | PRODUCER | 64, 8 | 913 | 0.28 | 0.29 | 1.04 | (7 MB) | 139 (134) | 795 | 1.29 | long_scoreboard |
| WRITE_ONE | REG | 64, 8 | 1,196 | 0.41 | 0.50 | 1.43 | 1.01 | 367 (256) | 257 | 0.58 | long_scoreboard |
| WRITE_ONE | BULK | 64, 8 | 1,073 | 0.37 | 0.50 | 1.68 | 1.01 | 430 (256) | 730 | 1.47 | long_scoreboard |
| WRITE_ONE | PIECES | 64, 8 | 1,053 | 0.36 | 0.49 | 1.68 | 1.02 | 429 (256) | 334 | 0.67 | short_scoreboard |
| WRITE_ONE | PRODUCER | 64, 8 | 375 | 0.13 | 0.16 | 1.44 | 1.02 | 369 (256) | 1,281 | 0.89 | long_scoreboard |
| READ_ONE | REG | 64, 8 | 1,121 | 0.35 | 0.50 | 1.42 | (5 MB) | 273 (192) | 139 | 0.80 | long_scoreboard |
| READ_ONE | BULK | 64, 8 | 930 | 0.29 | 0.41 | 1.42 | (4 MB) | 273 (192) | 497 | 2.34 | wait |
| READ_ONE | PIECES | 64, 8 | 1,217 | 0.38 | 0.54 | 1.42 | (4 MB) | 272 (192) | 181 | 1.14 | mio_throttle |
| READ_ONE | PRODUCER | 64, 8 | 172 | 0.05 | 0.08 | 1.43 | (7 MB) | 275 (192) | 957 | 0.81 | long_scoreboard |
| RECORD | REG | 64, 8 | 1,081 | 0.34 | 0.41 | 1.21 | (5 MB) | 193 (160) | 141 | 0.95 | long_scoreboard |
| RECORD | PIECES | 64, 8 | 1,265 | 0.39 | 0.47 | 1.20 | (4 MB) | 192 (160) | 153 | 1.23 | mio_throttle |
| WRITE_SECTORS | REG | 64, 8 | 1,191 | 0.41 | 0.50 | 1.43 | 1.01 | 367 (256) | 294 | 0.66 | long_scoreboard |
| WRITE_ALL | BULK | 32, 8 | 1,605 | 0.55 | 0.57 | 1.05 | 1.01 | 106 (101) | 589 | 1.17 | long_scoreboard |
| WRITE_ALL | PIECES | 32, 8 | 1,577 | 0.54 | 0.56 | 1.05 | 1.01 | 106 (101) | 586 | 1.14 | short_scoreboard |
| WRITE_ALL | PRODUCER | 32, 8 | 1,443 | 0.50 | 0.51 | 1.04 | 1.02 | 105 (101) | 752 | 1.29 | long_scoreboard |
| READ_ALL | BULK | 32, 8 | 1,401 | 0.44 | 0.47 | 1.09 | (4 MB) | 75 (69) | 334 | 1.69 | not_selected |
| READ_ALL | PIECES | 32, 8 | 1,442 | 0.45 | 0.49 | 1.09 | (4 MB) | 75 (69) | 303 | 1.61 | not_selected |
| READ_ALL | PRODUCER | 32, 8 | 540 | 0.17 | 0.19 | 1.10 | (7 MB) | 76 (69) | 526 | 0.98 | long_scoreboard |
| WRITE_ONE | REG | 32, 8 | 934 | 0.32 | 0.49 | 1.86 | 1.19 | 297 (160) | 250 | 0.35 | long_scoreboard |
| WRITE_ONE | BULK | 32, 8 | 731 | 0.25 | 0.48 | 2.60 | 1.19 | 415 (160) | 1,117 | 1.23 | long_scoreboard |
| WRITE_ONE | PIECES | 32, 8 | 719 | 0.25 | 0.47 | 2.60 | 1.19 | 415 (160) | 321 | 0.35 | short_scoreboard |
| WRITE_ONE | PRODUCER | 32, 8 | 275 | 0.09 | 0.14 | 1.83 | 1.18 | 293 (160) | 2,055 | 0.84 | long_scoreboard |
| READ_ONE | REG | 32, 8 | 1,119 | 0.35 | 0.59 | 1.69 | (6 MB) | 216 (128) | 137 | 0.59 | long_scoreboard |
| READ_ONE | BULK | 32, 8 | 842 | 0.26 | 0.44 | 1.69 | (4 MB) | 216 (128) | 812 | 2.59 | wait |
| READ_ONE | PIECES | 32, 8 | 1,120 | 0.35 | 0.59 | 1.69 | (6 MB) | 216 (128) | 175 | 0.75 | mio_throttle |
| READ_ONE | PRODUCER | 32, 8 | 138 | 0.04 | 0.07 | 1.70 | (6 MB) | 217 (128) | 1,571 | 0.81 | long_scoreboard |
| RECORD | REG | 32, 8 | 1,143 | 0.36 | 0.48 | 1.34 | (5 MB) | 129 (96) | 135 | 0.80 | long_scoreboard |
| RECORD | PIECES | 32, 8 | 1,249 | 0.39 | 0.52 | 1.34 | (4 MB) | 128 (96) | 152 | 0.99 | mio_throttle |
| WRITE_ALL | BULK | 64, 8, stamped | 2,075 | 0.72 | 0.72 | 1.01 | 1.01 | 200 (198) | 1,165 | 1.49 | short_scoreboard |
| WRITE_ALL | PIECES | 64, 8, stamped | 2,067 | 0.71 | 0.72 | 1.01 | 1.01 | 201 (198) | 1,199 | 1.52 | short_scoreboard |
| READ_ALL | BULK | 64, 8, stamped | 1,884 | 0.59 | 0.60 | 1.03 | (14 MB) | 138 (134) | 622 | 2.16 | not_selected |
| READ_ALL | PIECES | 64, 8, stamped | 1,897 | 0.59 | 0.61 | 1.03 | (15 MB) | 138 (134) | 614 | 2.17 | not_selected |
| WRITE_ONE | REG | 64, 8, stamped | 1,181 | 0.41 | 0.51 | 1.43 | 1.05 | 367 (256) | 278 | 0.62 | long_scoreboard |
| WRITE_ONE | BULK | 64, 8, stamped | 1,014 | 0.35 | 0.48 | 1.68 | 1.06 | 431 (256) | 751 | 1.44 | long_scoreboard |
| WRITE_ONE | PIECES | 64, 8, stamped | 982 | 0.34 | 0.46 | 1.68 | 1.06 | 431 (256) | 371 | 0.69 | long_scoreboard |
| READ_ONE | REG | 64, 8, stamped | 1,041 | 0.32 | 0.46 | 1.42 | (17 MB) | 273 (192) | 152 | 0.81 | long_scoreboard |
| READ_ONE | BULK | 64, 8, stamped | 871 | 0.27 | 0.38 | 1.42 | (19 MB) | 272 (192) | 526 | 2.31 | wait |
| READ_ONE | PIECES | 64, 8, stamped | 1,141 | 0.35 | 0.50 | 1.42 | (21 MB) | 272 (192) | 227 | 1.34 | mio_throttle |
| RECORD | REG | 64, 8, stamped | 996 | 0.31 | 0.37 | 1.20 | (17 MB) | 193 (160) | 154 | 0.95 | long_scoreboard |
| RECORD | PIECES | 64, 8, stamped | 1,191 | 0.37 | 0.45 | 1.20 | (20 MB) | 192 (160) | 197 | 1.48 | not_selected |
| WRITE_SECTORS | REG | 64, 8, stamped | 1,170 | 0.40 | 0.50 | 1.43 | 1.05 | 367 (256) | 314 | 0.70 | long_scoreboard |
| WRITE_ONE | REG | 64, 1, 32-byte grain | 1,488 | 0.51 | 0.51 | 1.00 | 0.97 | 256 (256) | 155 | 0.44 | long_scoreboard |
| WRITE_ONE | PIECES | 64, 1, 32-byte grain | 1,282 | 0.44 | 0.49 | 1.24 | 0.97 | 316 (256) | 240 | 0.59 | short_scoreboard |
| READ_ONE | REG | 64, 1, 32-byte grain | 1,857 | 0.58 | 0.58 | 1.00 | (2 MB) | 192 (192) | 52 | 0.48 | long_scoreboard |
| READ_ONE | PIECES | 64, 1, 32-byte grain | 2,017 | 0.63 | 0.63 | 1.00 | (3 MB) | 192 (192) | 89 | 0.92 | mio_throttle |
| RECORD | REG | 64, 1, 32-byte grain | 1,913 | 0.59 | 0.59 | 1.00 | (2 MB) | 160 (160) | 54 | 0.62 | long_scoreboard |
| RECORD | PIECES | 64, 1, 32-byte grain | 2,376 | 0.74 | 0.74 | 1.00 | (3 MB) | 160 (160) | 64 | 0.93 | mio_throttle |
| WRITE_SECTORS | REG | 64, 1, 32-byte grain | 1,485 | 0.51 | 0.51 | 1.00 | 0.97 | 256 (256) | 188 | 0.53 | long_scoreboard |
| WRITE_ONE | REG | 32, 8, 32-byte grain | 989 | 0.34 | 0.41 | 1.20 | 1.19 | 192 (160) | 250 | 0.38 | long_scoreboard |
| WRITE_ONE | PIECES | 32, 8, 32-byte grain | 728 | 0.25 | 0.39 | 1.94 | 1.19 | 310 (160) | 321 | 0.35 | short_scoreboard |
| READ_ONE | REG | 32, 8, 32-byte grain | 1,222 | 0.38 | 0.42 | 1.10 | (6 MB) | 140 (128) | 137 | 0.64 | long_scoreboard |
| READ_ONE | PIECES | 32, 8, 32-byte grain | 1,207 | 0.38 | 0.41 | 1.10 | (6 MB) | 140 (128) | 175 | 0.80 | mio_throttle |
| RECORD | REG | 32, 8, 32-byte grain | 1,194 | 0.37 | 0.37 | 1.01 | (5 MB) | 97 (96) | 135 | 0.83 | long_scoreboard |
| RECORD | PIECES | 32, 8, 32-byte grain | 1,306 | 0.41 | 0.41 | 1.00 | (5 MB) | 96 (96) | 152 | 1.03 | mio_throttle |

WHAT IT SHOWS.
- THE WHOLE ATOMS (WRITE_ALL, READ_ALL), `d_v` 64: every row within 4.4% of its declared bytes, read and written (the widest WRITE_ALL by PIECES, G 1): HELD.
- THE WHOLE ATOMS (WRITE_ALL, READ_ALL), `d_v` 32: every row within 10.3% of its declared bytes, read and written (the widest READ_ALL by PRODUCER, G 8): MISSED.
- READ_ONE, `d_v` 64: 272 bytes read a leaf against the 192 declared, 1.42x to 1.43x: MISSED. At the 64-byte block's grain a leaf reads 256, the measured 16 to 19 bytes over it.
- RECORD, `d_v` 64: 192 bytes read a leaf against the 160 declared, 1.20x to 1.21x: MISSED. At the 64-byte block's grain a leaf reads 192, the measured within 1 of it.
- READ_ONE, `d_v` 32: 216 bytes read a leaf against the 128 declared, 1.69x to 1.70x: MISSED. At the 64-byte block's grain a leaf reads 192, the measured 24 to 25 bytes over it.
- RECORD, `d_v` 32: 128 bytes read a leaf against the 96 declared, 1.34x: MISSED. At the 64-byte block's grain a leaf reads 128, the measured within 1 of it.
- The walk's form: PRODUCER runs 0.10x to 0.99x of PIECES' rate on every pattern both run.
- A stamped row's rate lies within 7.9% of its twin's (the widest RECORD by
  REG).

THE PREDICTION'S PRICE NAMED. Under the device's fetch granularity the L2 does not fetch a scattered miss at the sector's
32 bytes: the record's leaves read the 64-byte blocks their records span, within 1.2 bytes, and the ruled
page's scattered leaf reads its blocks and a residual beside them.

THE SECOND RUN'S QUESTIONS, AGAINST THEIR PREDICTIONS.
- THE ISSUE AT G = 8: READ_ALL by PIECES executes 230 instructions a position at G 1 and 566
  at G 8 (predicted 229 and 564), WRITE_ALL 778 and 1,124 (predicted about 773 and 1,115); at
  G 8 the SM issues 2.12 a cycle on READ_ALL and 1.47 on WRITE_ALL, 0.67 and
  0.46 of P6: HELD, the issue does not bind. The leading stall at G 8 on READ_ALL is
  `not_selected` (predicted `short_scoreboard`): MISSED. The G = 8 drop's price is still unnamed.
- A PARTIAL SECTOR'S STORE: WRITE_SECTORS by REG reads 366 bytes a leaf at G 1 against WRITE_ONE's
  366 and runs 1.00x its rate
  (1.00x at G 8): within 0.4% in both, HELD. A partial sector's
  store reads nothing at its write-back.
- THE FETCH GRANULARITY: held to 32 bytes, a scattered read leaf reads 192 bytes at `d_v` 64 (predicted 192 to
  216) and a record's 160 (predicted 160); at `d_v` 32 140 and
  96: HELD. The 64-byte grain is the device's limit, which a step sets. WRITE_ONE
  by REG reads 256 bytes a leaf there (1.00 of its declared sectors); by PIECES 316: the rings' excess over
  REG stands at either grain. The rates rise less than the bytes fall: PIECES' READ_ONE 1.11x (predicted 1.15 to
  1.30x): MISSED; REG's 1.11x; RECORD by PIECES 1.07x.

Records: `data:records/fsla/measure/lab/decode_ring.run/20261128T101237Z-308146-858cf01b/output.json` (the timed run) and `data:records/fsla/measure/lab/decode_ring.run/20261128T100741Z-556521-1c50af33/output.json` (the counters).
