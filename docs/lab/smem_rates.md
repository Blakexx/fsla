# `smem_rates`

Mirrors `measure/lab/experiments/smem_rates.cu`, an experiment of the lab
([`docs/internals/tools/lab.md`](../internals/tools/lab.md)).

What an SM's shared-memory pipe sustains and which global traffic takes its cycles, for the hardware configuration
(`measure/rates.json`): one CTA an SM, 8 or 16 warps, each issuing independent operations at addresses that change
every iteration (volatile asm; an address that repeats each iteration lets ptxas hoist a plain `ld.shared` out of the
loop, which would time a loop without its loads). A row is the block's span over the wavefronts the SM issued, in
cycles a wavefront, the wavefronts counted from the SASS (the run read no counters: not yet read on that host).

ROWS SCATTERED BY LANE (`ldmatrix.x4.trans`, a lane's row its own 16-byte line: consecutive; a random line; a random
line with a matrix's 8 rows on 8 bank groups; a matrix's 8 rows on one bank group, as a token-major line's same
brick lies unswizzled): what a step's operand read from a token-ordered view costs, priced in cycles a wavefront of
the 4 a conflict-free instruction is.

MEASURED ON THE H100 SXM (Nebius preemptible VM, driver 580, 2026-11-15, the experiment at 8de3aa6b; 7 repetitions;
every row a rate probe, its loads folded into a sink; cycles a wavefront, 8 warps and 16):

| operation | 8 warps | 16 warps |
|---|---|---|
| `ld.shared.v4` | 1.00 | 1.00 |
| `ldmatrix.x4` | 1.00 | 1.00 |
| `red.shared.add`, a lane a bank | 1.45 | 1.17 |
| the same, four lanes a bank | 1.00 | 1.00 |
| `st.shared.u32` | 1.45 | 1.17 |
| `st.shared.v4` | 1.00 | 1.00 |
| `ldmatrix.x4.trans`, rows consecutive | 1.00 | 1.00 |
| the same, rows scattered at random lines | 1.74 | 1.74 |
| the same, scattered, a matrix's 8 on 8 bank groups | 1.00 | 1.00 |
| the same, scattered, a matrix's 8 on one bank group | 8.00 | 8.00 |

THE PIPE: a wavefront a cycle for loads and 16-byte stores. A store of 4 bytes a lane takes 1.45 cycles for its one
wavefront at 8 warps and 1.17 at 16, as a shared atomic with a lane a bank does; 8 bytes a lane 1.13 and 1.00 a
wavefront, and an atomic of two or four lanes a bank a cycle a wavefront. A ROW'S PLACE IS ALL A SCATTERED READ PAYS:
rows anywhere in shared memory cost what consecutive rows do when a matrix's 8 fall on 8 bank groups, 1.74 times at
random lines (the collisions of 8 rows among 8 groups), and 8 times when all 8 share one -- a token-major line's
same brick laid unswizzled.

WHAT GLOBAL TRAFFIC TAKES FROM THE PIPE (the table below): 16 warps, 8 issuing `ldmatrix.x4` (alone 1.008 cycles a
wavefront) while 8 stream global data, 512 bytes a warp-instruction, in one form -- from a 16 KB table (L1 hits) or a
4 MB one (L2 hits) -- the stream's own rate beside them, and the pipe cycles it took: `1 - 1.008 / (ldmatrix's cycles a
wavefront)` over the stream's 128-byte units a cycle, a sample a repetition (recorded as `pipe cycles a 128 B: <stream>`;
the prices [hardware.md#shared](../internals/common/hardware.md#shared) cites), and what a line from L2 adds to a load
over an L1 hit (the `.cg` row less the L1 hits'). With no counters read, the banks' reads and writes a stream makes
are not in this record.

| stream | alone, B/cycle | beside, B/cycle | ldmatrix beside, cycles/wf | pipe cycles/128 B |
|---|---|---|---|---|
| `ld.global.nc.v4` (`__ldg`), L1 hits | 123.6 | 60.6 | 2.126 | 1.11 |
| `ld.global.nc.v4`, L2 hits (allocated in L1) | 48.4 | 33.2 | 1.445 | 1.16 |
| `ld.global.cg.v4`, L2 hits | 32.5 | 31.1 | 1.414 | 1.18 |
| `cp.async.cg` into shared memory, L2 hits | 32.4 | 31.7 | 1.077 | 0.26 |
| `cp.async.ca` into shared memory, L2 hits | 49.0 | 33.9 | 1.506 | 1.25 |

THE CARRY SUPPLY'S NARROW COPIES (forms 5 to 7, written 2026-11-30, NOT RUN: no H100 row yet): `cp.async.ca` of 4 bytes a lane with the
lanes adjacent (a slot's head-major scales, a warp's tokens one 128-byte line), of 4 bytes a lane at 16-byte places and of 8 (a narrow level's
word or two at each token's 16-byte line of the tile-major rows, a warp's tokens four lines), each streamed beside the `ldmatrix` warps as the
rows above, its pipe cycles a 128 bytes of what it copies. Until they run, the carry's model prices these copies at the 16-byte copy's 1.25
([`carry_work.md`](../internals/common/plan/carry_work.md#supply), ESTIMATED). The SASS is the form's: `LDGSTS.E` (4 bytes), `LDGSTS.E.64`,
`LDGSTS.E.128` (`.ca`) and `LDGSTS.E.BYPASS.128` (`.cg`).

A line from L2 adds 0.07 pipe cycles a 128 bytes to a load over an L1 hit. The `cp.async.cg` stream alone, every SM
streaming, takes 3.95 cycles a 128-byte line (~32 bytes a cycle an SM): the SM's global path's price of a line
([hardware.md#global](../internals/common/hardware.md#global)).

What it settles:

- `cp.async.cg` is the cheapest way in: its write into shared memory takes a quarter of a pipe cycle a 128 bytes.
- A load from L2 into registers takes 1.16-1.18 pipe cycles a 128 bytes, about what a `cp.async.cg` copy (0.26) and
  the `ldmatrix` that reads it (1.0) take together. Loading straight into MMA fragments saves no pipe cycles over
  staging; it saves the copier's instructions and the ring, and holds registers for the loads in flight.
- `cp.async.ca` fills L1 and holds the pipe 1.25 cycles a 128 bytes, about five times the `.cg` copy's, the `ldmatrix`
  beside it 1.5x slower. Never where the pipe binds.

Record: `data:records/fsla/measure/lab/smem_rates.run/20261115T223226Z-d0b5016e/output.json`.
