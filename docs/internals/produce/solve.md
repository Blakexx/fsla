# The producer's solve

`csrc/fsla/src/produce/solve.cuh` turns a level row's logits into its threshold and its scale. The row is the producer's
job's `wgmma` accumulators. The activation is entmax 1.5, entmax 2 or softmax. Two callers share the one body: the
producer's CTA ([`produce.md#solve`](produce.md#solve)), which runs it in each level job's epilogue, and the lab's
[`entmax_solve`](../../lab/entmax_solve.md), whose producer arms run the same functions so its cycles are the
producer's. The method is a free axis (the owner's ruling of 2026-11-28: any method, picked by measured speed, held to
the producer's accuracy class against the fp64 oracle). The form here is the climb's pick, BINS 16 JUMP
([`entmax_solve.md#climb-measured`](../../lab/entmax_solve.md#climb-measured)).

SYMBOLS. A ROW is one token's level-side logits. It lies across the four lanes of a quad, `V` values a lane, so a
thread holds two rows (`acc(j, v)` is row `j`'s value `v`, column `column(v, t)`, in `wgmma`'s accumulator layout).
`x = z - max` is the shifted row, `tau` the threshold. `n`, `P` and `Q` are the count, sum and sum of squares of
`{x > lo}` past a bound `lo`.

<a id="classes"></a>
## The width classes

A row's accumulators are an array whose size the compiler must know, so the solve is instantiated once for each WIDTH
CLASS: 16, 32, 64, 128 and 256 columns (`kClasses`, `class_of`). Sixteen is the narrowest because a lane's four bins
then hold one value each. Two hundred and fifty-six is `wgmma`'s widest n. A level of `w` columns runs in the
narrowest class that holds it. The class's columns from `w` on are PADS: `pad` sets them to `kPad` (-1e15), which is
below every threshold and has a finite square, so no pass counts a pad and no exponent sums one. A full-width class
skips the pad loop on one uniform branch. The producer's CTA picks the class with `uniform_switch`, so each class
compiles once.

<a id="entmax"></a>
## The entmax solve: bins 16 jump

1. THE START. Each lane takes the maxima of its four bins (each bin `V / 4` consecutive values, one FMNMX a value), and
   those 16 candidates per row are sorted by a bitonic network and merged across the quad. The quad's maximum is the
   row's, so the row is shifted by it. The candidates' exact threshold comes from their prefix sums and one closed
   form. The threshold of any subset of a row is at most the row's, so this start lies at or left of `tau*`.
2. THE PASSES. A pass is one sweep of a thread's `2 V` values: predicated adds of the count, the sum and (at entmax
   1.5) the square, plus one side's neighbour, shuffled across the quad. The closed form of `{x > lo}` is `tau*`
   exactly when no value lies between the bound and it. On even passes the LEAST MEMBER tests that from the left; on
   odd passes the GREATEST NON-MEMBER tests it from the right. Each test counts only where the bound is on its side.
   The next bound is the JUMP: at entmax 1.5, from the left it is the closed form (Newton's step where the root is
   not real); from the right it is the larger of Newton's step and the closed form. At entmax 2 the piece is linear,
   so the closed form `(P - 1) / n` is Newton's step from either side.
3. THE VOTE. A warp passes until all 16 of its rows settle, or until the cap (`kCap`, 16 passes).

The candidates' test is `Q_j + s_j (n_j s_j - 2 P_j) < 4` at entmax 1.5 and `1 + n_j s_j - P_j > 0` at entmax 2. The
SCALE is the level's max, the row's max's level: `tau^2 / 4` and `-tau`.

<a id="stop"></a>THE FP32-RESOLUTION STOP. A value within fp32's rounding of `tau*` has no side fp32 can place it on.
Each pass's closed form lands on the far side of it, and the side tests alternate around it forever. So a row also
settles where the bound is that close. At entmax 1.5 that is `|4 f| <= 1e-4` (the bound within 2.5e-5 of `tau*`, a
misplaced level under 2e-10). At entmax 2 it is `|f| <= 1e-6 n` (within 1e-6, a misplaced level under 1e-6, inside
`tests/oracle/tolerances.py`'s ENTMAX_VALUES clause). The lab's TIE kind is a random row whose greatest non-member sits
at its fp64 threshold. It is the fixture that stalls without the stop: the desk counts its rows that reach the cap
with the stop removed ([`entmax_solve.md#the-producer`](../../lab/entmax_solve.md#the-producer)).

<a id="softmax"></a>
## The softmax

The row's max, then `e = 2^(x log2 e - max log2 e)` in place (one FFMA and one MUFU a value), the sum across the quad,
and the scale `1 / sum`, which is the level's max (the max's `e` is 1). The design's form has no threshold and no
pass. Its price is the special-function unit's exponent, one a value.

## What the format reads

After the solve, the accumulators hold the shifted row (entmax) or `e` (softmax). The level is `((x - tau) / 2)_+^2`,
`(x - tau)_+` or `e` times the scale, and its digit is `rint(255 level / scale)`. The format component (a stub today)
reads them there.
