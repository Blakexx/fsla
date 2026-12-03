---
id: kernels/intra
spec: The intra is the within-window term, its own kernel launched dependent on the carry on one stream, in FlashAttention-3's form, adding into the carry's fp32 output plane.
applies-to:
  - "fsla/ops/intra.py"
  - "csrc/fsla/src/intra/**"
  - "fsla/ops/readout.py"
  - "csrc/fsla/src/readout/**"
---
## What

The causal term inside a window over the bundle: per tile pair each level's Gram accumulates exactly over its u8 digits
(<a id="exact-grams"></a>integer u8 MMAs on Hopper and B200 at the full INT8 rate; the form chosen per card where the primitive is defined), the
levels multiply in fp32, and the value product follows in bf16 against fp32 sums. The `[W x W]` matrix is never
materialized. It reads no state. Its ruled form:

- <a id="own-kernel"></a>ITS OWN KERNEL, AFTER THE PRODUCER, LAUNCHED DEPENDENT ON THE CARRY ON ONE STREAM (programmatic dependent
  launch, [the carry's platform features](carry.md#platform-features)): the call's launches are the planning launch, the carry
  dependent on it, the intra dependent on the carry and the readout after them ([readout](#readout)), in that order on
  the caller's stream with nothing between them (`fsla/ops/prefill.py`). Every carry CTA lets the intra launch at its entry, so the intra's CTAs start once every carry CTA
  has started, on the SMs the carry leaves, and wait on no grid: the intra reads nothing the carry writes, its sums
  reductions into the planes beside the carry's (`fsla.ops.intra.intra`'s `dependent`). Never two literal streams: a second
  stream would let the intra start during the planning launch and take SMs the carry needs. The prefill is never timed
  serially (the intra after the carry): the overlap is built and free, so what it buys is not measured. The intra launched
  alone (its oracle and its perf row) is launched without `dependent`.
- <a id="fa3"></a>FLASHATTENTION-3'S FORM: one producer warpgroup, two consumer warpgroups ping-ponging (one's arithmetic under the
  other's steps), and `P` relaid in place as the value step's register A.
- <a id="whole-width"></a>THE WHOLE VALUE WIDTH IN ONE CTA: up to 128 channels as one or two 64-channel slices, never carved across CTAs, so the
  level products are computed once; the value step's N is the call's channels rounded up to the granule of 8.
- <a id="same-plane"></a>THE SAME OUTPUT PLANE AS THE CARRY, in fp32, a read row's scale applied as the carry applies it.
- GROUPED FROM THE START: the write rows loaded once for the `G` read heads' products; tied read heads are materialized
  copies.
- THE LEVELS TILE-MAJOR, THE VALUES TOKEN-MAJOR, the values raw bf16, the den a ones column beside the values in the value
  product.
- <a id="free-axes"></a>ITS TILE SIZES, RING DEPTH AND REGISTER SPLIT are free axes, starting from FlashAttention-3's values and
  sized from the card's budget.
- A CONSTANT COST IS LAWFUL, and the masks are a suggestion: the intra reads no mask and no density for its sums.

<a id="contract"></a>THE KERNEL'S CONTRACT (`fsla.ops.intra.intra`, `csrc/fsla/src/intra/intra.cu`): it adds into planes its caller holds (the
carry's, or zeroed ones), from the bundle's tile-major rows, the write side's head-major scales and the raw values. It takes depth 1 to 4,
every level a power of two from 16 to 256 digits, the caller's `d_v` of whole 8-channel pieces up to 128 -- its values read
and its sums added at stride `d_v`, a brick past `d_v` never copied and a channel group past it never added
([true d_v](../interface/two-contracts.md#true-d-v)) -- and any `G`; it refuses every other form by name before any launch. Its sums leave
each reader's factor (its read scales' product) out, as the carry's do: the readout applies it ([readout](#readout)). An ARM
is its tile, the stored width (`d_v` to its 32-channel group, inside the CTA), and the window (`csrc/fsla/src/intra/arms.bzl`, one unit an arm), the one the intra's matcher picks from the
call's prefill descriptor ([descriptors](../interface/descriptors.md)); the depth, the widths and `G` are run time.

<a id="tolerances"></a>THE COMPOSED PREFILL'S TOLERANCES are ruled, derived from its arithmetic (`tests/oracle/tolerances.py`,
graded per slot against the fp64 recurrence on the bundle's own operands in `tests/oracle/test_prefill_vs_oracle.py`):
`PREFILL_READOUT`, `2^-6 / (1 - 2^-6)` of `(M + |y| den) / (den + eps)`, `M` the numerator's operand magnitude; `PREFILL_STATE`, `2^-7`
of the state's operand magnitude plus two s24 quanta; the chained call's readout adds the entry state's store rounding read through
each reader's leaf weights. The device run's margins (`--oracle-margins`) record the worst error each allows.

THE FIRST PASS AT FLASHATTENTION-3'S VALUES ([free axes](#free-axes)), each sized from the card's budget:

- <a id="grid"></a>THE CTA AND THE GRID: 384 threads, the two consumer warpgroups first and the producer warpgroup after. An ITEM is one read
  head's one 64-token row tile of a window, a consumer warpgroup's 64 rows (the step's m64); a window's items are ordered reader tile
  outer, read head inner, and a CTA takes two consecutive ones, a PAIR: FlashAttention-3's 128-row tile, which at `G` 1 is 128
  consecutive readers of one head and at even `G` two read heads of one reader tile sharing every writer piece. The grid is a window's
  pairs times the windows, the write heads and the sequences, one CTA an SM, a window's pairs longest first (FlashAttention-3's causal
  order); a pair past a partial window's last item leaves at its entry.
- THE WRITERS A TRIP: 128 (FlashAttention-3's causal tile at a head of at most 128), as two halves of 64, a row tile each. A pair runs the
  trips up to its later item's diagonal; an item's pairs past its own diagonal are masked whole.
- THE REGISTER SPLIT: the producer warpgroup 24 registers a thread (FlashAttention-3's at two consumer warpgroups), the consumers what the
  card's file leaves, 240 on the H100.
- <a id="ring"></a>THE RING: the two items' readers are held whole for the CTA (each level's row tile at its own place, the widest's
  room); every writer trip passes through a ring of PIECES, 8 KB each -- a level's chunk (four blocks of both its row tiles) or a value
  chunk (a slice's 64 channels over one half's 64 writers, as tensor-copy bricks of 8 channels) -- with a full and an empty barrier a
  slot, as deep as the budget leaves after the readers (11 on the H100). The trip's writer factors `c(s)`, the product of its write
  scales (zero past the call's tokens), are formed once by the producer warp's lanes into the first value chunk's row.
- <a id="trip"></a>A TRIP on a consumer: each level's products as integer steps `m64n64k32` u8 by u8 into s32, both operands straight
  from the tile-major rows (a lone block's second half reads a zeroed kilobyte of the reader's), the levels multiplied in fp32 in the
  accumulator's registers, the first times the DIGITS' UNIT `255^-2` a level (the rows unit-max, a digit `1 / 255` of its row's scale,
  [operands](../interface/operands.md); the host forms it to the call's depth), so the weight is in the operands' units; then the
  weight times `c(s)`, zero where the writer is after the reader, rounded to bf16 pairs in place as the value steps' register A; the
  value steps `m64nNk16` with B the values' bricks, N 64 a slice or the call's remainder.
- <a id="den"></a>THE DEN: a step `m64n8k16` on a constant brick of ones beside the first slice's, so it sums the same rounded weights
  `num` does.
- THE PING-PONG: FlashAttention-3's scheduler barriers (two named barriers), each consumer's level steps and value steps issued at its
  turn, so one's arithmetic runs under the other's steps.
- THE ADDS: an item's sums added from registers into the planes, a channel pair a reduction, once a slot.

<a id="readout"></a>THE READOUT IS ONE SMALL FINAL KERNEL, launched after the intra on the same stream (`fsla.ops.readout`,
`csrc/fsla/src/readout/`): from the planes and each token's read scales, `y = num / (den + eps / r)` in fp32, written bf16
([the op's output](../interface/op.md#bf16-output)), the call's last launch. Every kernel leaves the reading token's reader
factor `r` out of `num` and `den` and the readout applies it once; a token with `r` zero reads zero. Its form:

- A CTA one read head's tile of 64 tokens, the grid the tiles of every read head (the heads innermost, so a token's heads
  run together) over the sequences; a thread a token's 8 channels a step, `num` two 16-byte loads and `y` one 16-byte
  store, the CTA's 256 threads stepping the tile's token-heads in turn. The value width is the caller's `d_v`, a multiple
  of 8 ([true d_v](../interface/two-contracts.md#true-d-v)), any number of heads; an ARM is the levels, 1 to 4
  (`csrc/fsla/src/readout/arms.bzl`, one unit an arm), the reader factor's product unrolled.
- The arithmetic is `w = r / (den r + eps)` and `y = num w`, the same quotient with no infinity at `r` zero: the reader
  factor its scales multiplied in level order, every operation fp32 and rounded once, the reciprocal the approximation
  and one Newton step (the denominator is at least eps, so its reciprocal is normal). `fsla.ops.readout.model` is that
  arithmetic on the host and the kernel equals it bit for bit (`tests/oracle/test_readout_vs_model.py`).
- LAUNCHED PLAINLY, in the stream's order: the intra waits on no grid, so its grid's end does not mark the carry's, and
  the planes are whole only once both are done.
- Its work is a stream: every byte of `num`, `den` and the read scales in and of `y` out crosses HBM once
  (`measure/floors/readout_work.py`), its floor HBM's, summed with the planning launch's and the classed launch's of the
  carry and the intra into the call's (`measure/floors/prefill_work.py`'s `launches`). A per-tile last-finisher division
  in the intra replaces it only if it shows as a real share of the call.

## Why

Blake (2026-11-13): "So overlap at sm level ... Ok"; (2026-11-29) "intra should basically just follow fa3, its just factorized fa3 right";
the whole value width in one CTA, "Yes"; the shared plane, "ok"; "1. suggestion"; (2026-10-15) "we can also do grouped
queue attention, there is no reason we can't, the kernel just needs to support it"; (2026-09-30) "It's ok for intra to be
a constant cost for sparse and dense, as long as it's low"; (2026-11-13) "The layout should follow the optimal access
patterns."

Blake (2026-12-02), on the readout as its own kernel after the intra: "One small final kernel" is ok; on the reader
factor left out of every kernel's sums: "leave it out of the math for now i guess, in the future if we add non normalized
we might need to change, but for now finre".

Blake (2026-12-02): "start it after the carry, but like in a cuda stream way, so if carry doesnt need all SMs, intra can run
immediately"; the tile sizes, ring depth and register split as free axes from FlashAttention-3's values, "ok". Asked whether programmatic
dependent launch on one stream, not two literal streams, is the reading: "ok". The 11-13 "start with after carry to see it's
impact" (timing the prefill both ways) is amended: "ok but if the overlap is free its not worth bothering with that". The prefill's
tolerances, T250's derived rules: "ok".
