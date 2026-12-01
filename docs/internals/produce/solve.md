# The producer's solve

`csrc/fsla/src/produce/solve.cuh` turns a level row's logits into its threshold and its scale. The row is the producer's
job's `wgmma` accumulators. The activation is entmax 1.5, entmax 2 or softmax. Two callers share the one body: the
producer's CTA ([`produce.md#solve`](produce.md#solve)), which runs it in each level job's epilogue, and the deleted experiment of
`data:records/fsla/measure/lab/entmax_solve.run/20261129T184416Z-344628-fd886cf3/output.json`, whose producer arms run the same functions so its cycles are the
producer's. The method is a free axis (the owner's ruling of 2026-11-28: any method, picked by measured speed, held to
the producer's accuracy class against the fp64 oracle). The form here is the climb's pick, BINS 16 JUMP
(`data:records/fsla/measure/lab/entmax_solve.run/20261129T184416Z-344628-fd886cf3/output.json`).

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

WHY THIS FORM. A block pays its slowest token: a warp passes until its 16 rows settle, and a block's four warps wait
on the most. So the method aims at FEW PASSES A BLOCK at a cheap start, not at the fewest operations a row.

1. THE START is a SUBSET's exact threshold, which is never past `tau*` (dropping a member only lowers `f`). A lane's
   four bins' maxima cost one FMNMX a value, the row max's own price, and still place the start in or next to the
   support's piece; a lane's true top values would cost a sorting network for the same start (the climb's start 8).
   The quad's merge orders the 16 candidates so that their support is a prefix test, and that test yields their
   threshold in one closed form.
2. THE PASSES test a bound from EITHER SIDE. The closed form of `{x > lo}` is `tau*` exactly when no value lies
   between the bound and it. From the left, the least member says so; from the right, the greatest non-member does.
   The jump's bounds alternate sides, so a pass tests the side its parity names, and that stays five instructions a
   value. A row off its pass's side steps once more. The jump itself is the closed form, an upper bound from the left
   (Newton's step where its root is not real), and the larger of the two lower bounds from the right. At entmax 2
   the piece is linear, so the closed form is Newton's step from either side.
3. THE VOTE ends a warp's passes when its rows settle, or at the cap (`kCap`).

The candidates' test is `Q_j + s_j (n_j s_j - 2 P_j) < 4` at entmax 1.5 and `1 + n_j s_j - P_j > 0` at entmax 2. The
SCALE is the level's max, the row's max's level: `tau^2 / 4` and `-tau`.

<a id="stop"></a>THE FP32-RESOLUTION STOP. A value within fp32's rounding of `tau*` has no side fp32 can place it on.
Each pass's closed form lands on the far side of it, and the side tests alternate around it forever. So a row also
settles where the bound is that close. At entmax 1.5 that is `|4 f| <= 1e-4` (the bound within 2.5e-5 of `tau*`, a
misplaced level under 2e-10). At entmax 2 it is `|f| <= 1e-6 n` (within 1e-6, a misplaced level under 1e-6, inside
`tests/oracle/tolerances.py`'s ENTMAX_VALUES clause). The experiment's TIE kind is a random row whose greatest non-member sits
at its fp64 threshold. It is the fixture that stalls without the stop: the desk counts its rows that reach the cap
with the stop removed (`data:records/fsla/measure/lab/entmax_solve.run/20261129T184416Z-344628-fd886cf3/output.json`).

<a id="softmax"></a>
## The softmax

The row's max, then `e = 2^(x log2 e - max log2 e)` in place (one FFMA and one MUFU a value), the sum across the quad,
and the scale `1 / sum`, which is the level's max (the max's `e` is 1). The design's form has no threshold and no
pass. Its price is the special-function unit's exponent, one a value.

## What the format reads

After the solve, the accumulators hold the shifted row (entmax) or `e` (softmax). The level over the scale (the row's
max) is `(1 - x / tau)_+^2` at entmax 1.5, `(1 - x / tau)_+` at entmax 2 (`x` and `tau` the shifted row's), or `e`;
the job (`run_job`) makes each entmax value that ratio in place, and the format
([`produce.md#format`](produce.md#format)) takes each digit `rint(255 r)` and the mask from the accumulators there.
