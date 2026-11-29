# `entmax_solve`

Mirrors `measure/lab/experiments/entmax_solve.cu`, an experiment of the lab
([`docs/internals/tools/lab.md`](../internals/tools/lab.md)).

Which method solves the producer's entmax-1.5 threshold fastest on a `wgmma` m64n256 accumulator, held to fp64's
outputs? The solve's method is a free axis (Blake, 2026-11-28: any method, chosen by measured speed, held to the
producer's accuracy class against the fp64 oracle). This tree's library threshold sorts the row (`threshold` in
`csrc/fsla/src/entmax/entmax.cuh`); this experiment's `today` arm is Newton from the left -- from -2, the settled
count a second pass, both of a thread's tokens in one interleaved pass -- the baseline every other arm's cycles are
read against. The experiment times it beside the other arms on
the same tokens: a one-pass support test, Halley, two better starts, the SUPPORT-FIRST solve, and the hill climb's five
from start 8, the first run's fastest ([the climb](#the-climb)): Halley from it, THE JUMP from it, the jump from the
threshold of 16 or 32 BINS' maxima, and the 16 bins' jump steered by a HALF-PRECISION pass. Since the climb picked the 16
bins' jump, that arm is THE PRODUCER'S SOLVE, the library's one body (`csrc/fsla/src/produce/solve.cuh`), beside its entmax 2
and its softmax, at the width classes 256, 64 and 16 ([the producer's solve](#the-producer)).

SYMBOLS. A TOKEN here is one level-side's 256 logits of one token, a row of the m64n256 accumulator, held by the four
lanes of a quad (64 values a lane; a thread holds two tokens). `x = z - max` the shifted logits; the level is
`((x - tau) / 2)_+^2`; `f(tau) = sum level - 1`, convex, decreasing and piecewise quadratic, its root `tau*` in
`[-2, -0.125]`. At a bound `lo`, `n`, `P`, `Q` are the count, sum and sum of squares of the SUPPORT PAST `lo`,
`{x > lo}`; `F = Q - 2 P lo + n lo^2 - 4` is `4 f(lo)`, `G = P - n lo` is `-2 f'(lo)`; the CLOSED FORM `tau = (P -
sqrt(P^2 - n (Q - 4))) / n` is that piece's root. A PASS is one sweep over a thread's 128 values. `m` a lane's
candidates a token, `K = 4 m` a token's.

## The methods

THREE FACTS carry every arm:
1. Newton's step from the left, `lo + F / (2 G)`, never passes `tau*` (a tangent of a convex decreasing function lies
   under it), and the closed form on `{x > lo}` is an UPPER bound on `tau*` once `lo <= tau*`. So every pass brackets
   the root: `[Newton's step, the closed form]`.
2. The closed form IS `tau*` when no member of `{x > lo}` lies below it. Today's form decides that with a second pass
   (the count of `x >= tau` against `n`); the LEAST TEST decides it in the same pass: the support's least member, a
   predicated minimum beside the three predicated adds (five instructions a value, not four plus two), against `tau`.
3. THE SUBSET BOUND: the threshold of any subset of a token's values is at most `tau*` (dropping a member only lowers
   `f`). So the exact threshold of a few candidates is a safe start for Newton, and when every lane's `m`-th candidate
   is at or below it, no other value can be in the support and it is `tau*` itself (the FREE TEST: no pass at all).

THREE MORE carry the climb's arms:
4. FROM THE RIGHT (`lo > tau*`, `F < 0`) the closed form on `{x > lo}` is a LOWER bound (that set is a subset of the
   support, its threshold below `lo`), and so is Newton's step (the tangent of a convex function from its right lands
   left of the root). The closed form IS `tau*` when no value NOT past `lo` lies above it: the GREATEST NON-MEMBER, a
   predicated maximum under the complement, tests it as the least member does from the left. Either test passes for
   any bound in the gap between the values on each side of `tau*`, not only its left half.
5. THE JUMP: from the left the next bound is the closed form (an upper bound, where its root is real; Newton's step
   where it is not), from the right the larger of Newton's step and the closed form (both lower bounds). Its bounds
   alternate sides, so a pass tests ONE side by its parity -- the least member on even passes, the greatest non-member
   on odd ones, each valid only where `F` has that side's sign; a token off its pass's side steps once more -- and a pass
   stays five instructions a value. A token also settles where `|F| <= 1e-4`: the bound is then within `2.5e-5` of
   `tau*` (`G >= 2`), so a value it misplaces has a level under `2e-10`. A settled token's bound and threshold are kept.
6. BINS: the maxima of a lane's `m` bins (`64 / m` consecutive values each) are a subset of the token, so their exact
   threshold is a safe start (fact 3), at the max's own price -- one FMNMX a value -- where a lane's true top `m` costs a
   network (three a value for the top 2). No free test: a bin's other values are unknown.
THE ARMS (alpha 1.5, two warpgroups a CTA, a CTA an SM, the experiment's fixtures and fp64 oracle, which its desk, [`measure/lab/desks/entmax_solve.py`](../../measure/lab/desks/entmax_solve.py), holds too):

| arm | start | step | support test |
|---|---|---|---|
| today | -2 (the max alone at level 1) | Newton | a second pass counts `x >= tau` |
| least | -2 | Newton | the least member, one pass |
| Halley | -2 | Halley `lo + 2 F G / (4 G^2 - F n)` where `F >= 0`, clamped to the closed form; Newton where `F < 0` (the bracket) | least, and `F >= -1e-3` |
| start 4 | the exact threshold of the 4 lanes' maxima | Newton | least |
| start 8 | the exact threshold of the 4 lanes' top 2 | Newton | least |
| support-first 16 | the exact threshold of the 4 lanes' top 4 | none where the free test holds for the warp's 16 tokens, else Newton (bracketed) | free, then least |
| support-first 32 | the exact threshold of the 4 lanes' top 8 | the same | free, then least |
| start 8 Halley | start 8's | Halley, bracketed | least, and `F >= -1e-3` |
| start 8 jump | start 8's | the jump (fact 5) | the pass's side, or `|F| <= 1e-4` |
| bins 16 jump | the exact threshold of the 4 lanes' 4 bins' maxima | the jump | the same |
| bins 32 jump | the exact threshold of the 4 lanes' 8 bins' maxima | the jump | the same |
| bins 16 half | the 16 bins' threshold, then ONE f16x2 pass's closed form | the jump | both sides on the first fp32 pass, then by parity |

THE HALF-PRECISION STEER (bins 16 half): one pass before the first, each pair of values packed to f16x2, `y = relu(x -
lo)` by one `HFMA2.RELU`, `Q += y y`, `P += y`, `n += (y > 0)` in f16x2 (two chains), summed in fp32; the next bound
`lo` plus the piece's root in `y` (Newton's step where the root is not real), kept in `[lo, -1/16]`. It only places the
bound: fp16's sums land it within about `1e-3` of `tau*`, either side, so the first fp32 pass tests both sides and the
fp32 passes decide every threshold.

THE SUPPORT-FIRST SOLVE. (1) A lane's top `m` of its 64 values a token by a bitonic network: groups of `m` sorted, each
merged into the running top `m` (the larger of `A_i` and `B_(m-1-i)` is the union's top `m` as a bitonic sequence;
half-cleaners sort it). (2) The token's max from the four lanes' first candidates (two shuffles) and the shift. (3) The
quad's merge into one descending order of `K`, lane `t` holding positions `t m` on: pairs `(t, t^1)`, then `t` against
`t^3` reversed, then the half-cleaner across the pair and in the lane -- `3 m` shuffles a token. (4) The candidates'
exact threshold without a root a candidate: `s_j` is in their support exactly when `4 f_C(s_j) = Q_j + s_j (n_j s_j -
2 P_j) < 4` (`n_j`, `P_j`, `Q_j` the prefix up to `j`; the quad's exclusive scan of the lanes' totals is four
shuffles), and one closed form on that support. (5) The free test: each lane's own `m`-th candidate (before the merge)
at or below the threshold; the warp's vote over its 16 tokens skips every pass. (6) Else Newton passes from the
candidates' threshold, each bracketed by its closed form, settled by the least test.

A TOKEN STALLS AT fp32's RESOLUTION (found on the desk, `python measure/lab/desks/entmax_solve.py passes`, `near the boundary`, one token of 16,896 from the 4-candidate
start): a value 4e-7 below `tau*` stays a member, `F` rounds to 0, Newton's step no longer moves, and neither the least
test nor today's count passes -- the token reached the cap with its threshold 1.5 off. Every one-pass arm also settles
where `F <= 0`: the bound is then within rounding of `tau*` and the stalled member's level is ~0 on either side.
The `today` arm keeps its form without the settle, as the baseline; its -2 start meets no stall on these tokens.

## The floor, by class

A thread's instructions as compiled (`lab -- ledger --static --arch sm_90a`, the SASS's opcodes by region), a 64-token
block's cycles at the issue floor being a warp's instructions (four warps on four schedulers). FMA pipe: `FADD`,
`FFMA`, `FMUL`. ALU pipe: `FMNMX`, `FSETP`, `FSEL`.

| arm | outside the passes: all / FMA / ALU / shuffles / MUFU | a pass: all / FMA / ALU / shuffles / MUFU |
|---|---|---|
| today | 271 / 128 / 131 / 4 / 0 | 872 / 562 / 280 / 12 / 6 |
| least | 271 / 128 / 131 / 4 / 0 | 761 / 436 / 296 / 16 / 6 |
| Halley | 271 / 128 / 131 / 4 / 0 | 792 / 452 / 306 / 16 / 8 |
| start 4 | 393 / 188 / 161 / 28 / 4 | 761 / 436 / 296 / 16 / 6 |
| start 8 | 696 / 211 / 436 / 34 / 4 | 761 / 436 / 296 / 16 / 6 |
| support-first 16 | 1,182 / 259 / 858 / 46 / 4 | 761 / 436 / 296 / 16 / 6 |
| support-first 32 | 1,889 / 351 / 1,450 / 70 / 4 | 761 / 436 / 296 / 16 / 6 |
| start 8 Halley | 695 / 215 / 438 / 34 / 4 | 791 / 452 / 306 / 16 / 8 |
| start 8 jump | 698 / 211 / 438 / 34 / 4 | 796 / 437 / 331 / 16 / 6 (a side's) |
| bins 16 jump | 574 / 261 / 256 / 46 / 4 | 796 / 437 / 331 / 16 / 6 |
| bins 32 jump | 874 / 353 / 440 / 70 / 4 | 796 / 437 / 331 / 16 / 6 |
| bins 16 half | 1,076 / 598 / 336 / 58 / 10 (the steer 502 of it) | 796 / 437 / 331 / 16 / 6; the first, both sides, 949 / 437 / 477 / 20 / 6 |

The climb's rows are this tree's SASS split at its blocks (a pass is its loop's common blocks and one side's body; the
static ledger's region holds both sides' bodies), the FMA pipe here counting `HFMA2` and `HADD2`, the ALU pipe `FMNMX`,
`FSETP`, `FSEL`, `ISETP`, `LOP3` and `SEL`. The jump's pass is the least pass and 35 more (the kept bound and threshold,
the jump's selects); the steer's 502 are its 64 packs (`F2FP`), 320 packed operations a pair at five, and its sums' halves,
shuffles and step.

The support-first 32's fixed part is 1,414 `FMNMX` (the lane's network ~1,216, the quad's merge 144): two and a half
passes of work before the first pass, which it saves only where Newton needs more than ~3. THE ALU'S RATE IS THE
DECIDING PRICE: the CUDA C++ Programming Guide gives compare, minimum and maximum 64 a clock an SM at compute
capability 9.0, half the FMA pipe's 128, and it HOLDS for `FMNMX` on the H100 ([measured](#measured): support-first 32 on
the collapsed tokens, the network alone, takes 1.12 x its half-rate floor and 1.72 x its issue floor). At that rate a
pass stays issue-bound (296 ALU instructions, 592 cycles under its 761) and the networks do not (support-first 32's
1,450 are 2,900 cycles against its 1,889 issued).

## Accuracy against the fp64 oracle (desk)

The arms in float32 on the desk (`measure/lab/desks/entmax_solve.py accuracy`: numpy, the experiment's fixture generator bit for bit, the closed form's root and divide in
IEEE arithmetic where the device's are approximate), 16,896 tokens a kind, against the tree's fp64 oracle
(`fsla.routing.entmax.reference.entmax`, the entmax package's `entmax15`) under `tests/oracle/tolerances.py`'s
ENTMAX_VALUES clauses: 0 levels off for every arm and kind; the u8 digits (`rint(255 p / max)`) differ from fp64's at 0
places (1 on `near the boundary`, one off, inside its allowance); 0 mask bits differ. The threshold is within 1.8e-6
of fp64's. The climb's five arms the same: 0 levels off, 0 digits past their allowance, 0 mask bits, 0 tokens capped.
On the device the experiment's own check holds every variant to the same clauses (the check of the experiment's host).

## The prediction

Written before the first run (the seven arms before the climb's). PASSES (`measure/lab/desks/entmax_solve.py passes`, the desk's float32 iteration on the experiment's own tokens; the device's approximate
root and divide may move a token by a pass): a block's mean, its 4 warps' most, within 0.15 of the table. CYCLES a
block: `1.08 x (max(issued, 2 x ALU) outside the passes + S x max(issued, 2 x ALU) a pass)`, `S` the block's passes,
1.08 the issue efficiency, an UNMEASURED ASSUMPTION (the `today` arm's first run measures it); within 10%,
the collapsed tokens (one pass or none, its latency exposed) within 20%.

| tokens | arm | passes a block | cycles a block | of today |
|---|---|---|---|---|
| random | today | 6.01 | 5,950 | 1.00 |
| random | least | 6.01 | 5,230 | 0.88 |
| random | Halley | 4.48 | 4,130 | 0.69 |
| random | start 4 | 4.14 | 3,830 | 0.64 |
| random | start 8 | 3.17 | 3,550 | 0.60 |
| random | support-first 16 | 2.28 | 3,730 | 0.63 |
| random | support-first 32 | 1.10 | 4,040 | 0.68 |
| near the boundary | today | 6.60 | 6,510 | 1.00 |
| near the boundary | least | 6.60 | 5,720 | 0.88 |
| near the boundary | Halley | 5.00 | 4,570 | 0.70 |
| near the boundary | start 4 | 4.88 | 4,430 | 0.68 |
| near the boundary | start 8 | 3.89 | 4,140 | 0.64 |
| near the boundary | support-first 16 | 2.37 | 3,800 | 0.58 |
| near the boundary | support-first 32 | 1.00 | 3,950 | 0.61 |
| a collapsed support | today | 1 | 1,230 | 1.00 |
| a collapsed support | least | 1 | 1,120 | 0.90 |
| a collapsed support | Halley | 1 | 1,150 | 0.93 |
| a collapsed support | start 4 | 1 | 1,250 | 1.01 |
| a collapsed support | start 8 | 1 | 1,760 | 1.43 |
| a collapsed support | support-first 16 | 0 | 1,850 | 1.50 |
| a collapsed support | support-first 32 | 0 | 3,130 | 2.54 |
| five times the scale | today | 3.39 | 3,480 | 1.00 |
| five times the scale | least | 3.39 | 3,080 | 0.88 |
| five times the scale | Halley | 3.16 | 3,000 | 0.86 |
| five times the scale | start 4 | 2.49 | 2,470 | 0.71 |
| five times the scale | start 8 | 1.30 | 2,010 | 0.58 |
| five times the scale | support-first 16 | 0.59 | 2,340 | 0.67 |
| five times the scale | support-first 32 | 0 | 3,130 | 0.90 |
So the prediction's ORDER on random tokens: start 8 fastest (0.60 of today), then support-first 16 and start 4, then
support-first 32 and Halley; the least test alone 0.88. The verdict rests on the ALU's rate: were `FMNMX` full rate
(128 a clock an SM), the networks' arms would be 3,360 (start 8), 3,150 (support-first 16) and 2,940 (support-first 32,
0.49 of today) on random tokens and the collapsed support-first 32 2,040, not 3,130 -- the collapsed rows say which.
EVERY ARM'S CHECK HOLDS: 0 levels off the stored values' clause, 0 digits past their allowance, 0 tokens capped; the
digits that differ from fp64's 0-3 a variant.

THE PRICES EACH ROW RESTS ON (KERNEL_STANDARDS 32 item 2). (a) THE
DESK'S PASSES: every row's passes and, through `S`, every multi-pass row's cycles. (b) THE ISSUE EFFICIENCY, 1.08 at
two warpgroups (unmeasured, an assumption): every cycles row. (c) THE ALU AT HALF RATE (the guide's 64 a clock an SM,
unmeasured): the cycles of start 8, support-first 16 and support-first 32, the arms whose instructions outside the
passes put more than half on the ALU pipe; today, least, Halley and start 4 rest on (a) and (b) alone, so a miss of (c)
leaves them standing. The check's rows rest on none of these.

## <a id="measured"></a>Measured

MEASURED (H100 80GB HBM3, a Nebius box, driver 580.196.07, the experiment at `1bf0fc81`; 2026-11-29, 7 repetitions,
every one of the 28 checks ok; sample `20261129T151346Z-340550-237468a2`, cycles a block the median; the passes the
device's, a block's mean of its 4 warps' most):

| tokens | arm | passes a block | cycles a block | of today | of the prediction |
|---|---|---|---|---|---|
| random | today | 6.01 | 5,896 | 1.00 | 0.99 |
| random | least | 6.01 | 5,520 | 0.94 | 1.06 |
| random | Halley | 4.48 | 4,354 | 0.74 | 1.05 |
| random | start 4 | 4.14 | 4,063 | 0.69 | 1.06 |
| random | start 8 | 3.17 | 3,859 | 0.65 | 1.09 |
| random | support-first 16 | 2.28 | 3,936 | 0.67 | 1.06 |
| random | support-first 32 | 1.10 | 4,465 | 0.76 | 1.11 |
| near the boundary | today | 6.59 | 6,235 | 1.00 | 0.96 |
| near the boundary | least | 6.59 | 5,806 | 0.93 | 1.02 |
| near the boundary | Halley | 4.99 | 4,801 | 0.77 | 1.05 |
| near the boundary | start 4 | 4.86 | 4,469 | 0.72 | 1.01 |
| near the boundary | start 8 | 3.89 | 4,258 | 0.68 | 1.03 |
| near the boundary | support-first 16 | 2.37 | 3,909 | 0.63 | 1.03 |
| near the boundary | support-first 32 | 1.00 | 4,174 | 0.67 | 1.06 |
| a collapsed support | today | 1.00 | 1,359 | 1.00 | 1.11 |
| a collapsed support | least | 1.00 | 1,302 | 0.96 | 1.16 |
| a collapsed support | Halley | 1.00 | 1,344 | 0.99 | 1.17 |
| a collapsed support | start 4 | 1.00 | 1,436 | 1.06 | 1.15 |
| a collapsed support | start 8 | 1.00 | 2,012 | 1.48 | 1.14 |
| a collapsed support | support-first 16 | 0.00 | 2,050 | 1.51 | 1.11 |
| a collapsed support | support-first 32 | 0.00 | 3,257 | 2.40 | 1.04 |
| five times the scale | today | 3.39 | 3,440 | 1.00 | 0.99 |
| five times the scale | least | 3.39 | 3,236 | 0.94 | 1.05 |
| five times the scale | Halley | 3.16 | 3,145 | 0.91 | 1.05 |
| five times the scale | start 4 | 2.49 | 2,559 | 0.74 | 1.04 |
| five times the scale | start 8 | 1.30 | 2,290 | 0.67 | 1.14 |
| five times the scale | support-first 16 | 0.59 | 2,466 | 0.72 | 1.05 |
| five times the scale | support-first 32 | 0.00 | 3,260 | 0.95 | 1.04 |

Against the prediction. (a) THE DESK'S PASSES HOLD: every row's equal the desk's to 0.02. (c) THE ALU AT HALF RATE
HOLDS: support-first 32 on the collapsed tokens (no pass, 1,889 instructions, 1,450 on the ALU) takes 3,257, 1.12 x its
half-rate floor 2,900 and 1.72 x its issue floor. (b) THE ISSUE EFFICIENCY MISSES outside the passes: 25 of 28 rows within
their allowance (random support-first 32 at 1.11, five times start 8 at 1.14), every miss over, where a fixed part is
large or the passes few. The price that was wrong is the fixed part's: it carries a LATENCY TAIL, two warps a scheduler
waiting on its shuffles and roots, not 8% of its issue. From the rows: a least pass is 842 cycles a block (least's
random against collapsed, `(5,520 - 1,302) / (6.01 - 1)`), 81 over its 761; Halley's 865; and the part outside the
passes is `max(issued, 2 x ALU) + L`, `L` about 200 with no merge across the quad (least 460, start 4 594), 304 for the
merge of 2 a lane (start 8, its four kinds' 1,170-1,195 but near's 983), 313 for 4 (support-first 16) and 353 for 8
(support-first 32). Start 8 is the fastest on three kinds, support-first 16 on the near tokens (8% under it).

Record: `data:records/fsla/measure/lab/entmax_solve.run/20261129T151346Z-340550-237468a2/output.json`.

## <a id="the-climb"></a>The climb

THE SOLVE'S FLOOR, by its design's operations (one warp's instructions a block at one a cycle a scheduler, the ALU at
half rate, two warpgroups a CTA): an exact start and ONE verifying pass, the least any method of this family can do --
a thread's 128 values through the max (128 FMNMX), the shift (128 FADD) and one pass of five a value with its sums,
shuffles and roots (about 720) -- is about 980 cycles a block for every kind (issue-bound: 976 instructions, 808 cycles
of ALU).

START 8 AGAINST IT, by kind (cycles a block, random / near / collapsed / five): its design (its network three FMNMX a
value, its quad merge and candidates' threshold: 664 instructions, 424 ALU, so 848 cycles; a pass 717) at the desk's
passes, 3,121 / 3,637 / 1,565 / 1,780; its SASS (698 and 438 outside, 761 a pass), 3,288 / 3,836 / 1,637 / 1,865; measured
3,859 / 4,258 / 2,012 / 2,290 -- 1.24 / 1.17 / 1.29 / 1.29 x its design's, 1.17 / 1.11 / 1.23 / 1.23 x its SASS's (the
latency tails), and 3.9 / 4.3 / 2.1 / 2.3 x the solve's floor. The SASS is within 5% of the design; what start 8 pays past
the solve's floor is its passes (3.17 a block on random tokens where every token settles in 1.76) and its network.

THE BLOCK PAYS ITS SLOWEST TOKEN: a warp's pass loop runs until its 16 tokens settle and the block is its four warps'
most, so a start that settles most tokens at the first pass still pays the second wherever one of 64 does not. The
climb therefore aims at fewer passes a block, at the start's price. Each candidate, its SASS above, its desk passes and
its prediction (the corrected model: `max(issued, 2 x ALU) + L` outside, `S` passes at `max(issued, 2 x ALU) + 81`, the
jump's side pass 877, its both-sided pass 1,035, Halley's 865; start 8's outside part its measured 1,185):

| tokens | arm | passes a block (desk) | cycles a block, predicted | of start 8 measured |
|---|---|---|---|---|
| random | start 8 Halley | 2.96 | 3,744 | 0.97 |
| random | start 8 jump | 2.64 | 3,504 | 0.91 |
| random | bins 16 jump | 2.48 | 3,063 | 0.79 |
| random | bins 32 jump | 2.16 | 3,123 | 0.81 |
| random | bins 16 half | 1.62 | 3,046 | 0.79 |
| near the boundary | start 8 Halley | 3.07 | 3,839 | 0.90 |
| near the boundary | start 8 jump | 2.12 | 3,042 | 0.71 |
| near the boundary | bins 16 jump | 2.13 | 2,758 | 0.65 |
| near the boundary | bins 32 jump | 2.02 | 3,000 | 0.70 |
| near the boundary | bins 16 half | 1.88 | 3,272 | 0.77 |
| a collapsed support | start 8 Halley | 1 | 2,050 | 1.02 |
| a collapsed support | start 8 jump | 1 | 2,062 | 1.02 |
| a collapsed support | bins 16 jump | 1 | 1,764 | 0.88 |
| a collapsed support | bins 32 jump | 1 | 2,110 | 1.05 |
| a collapsed support | bins 16 half | 1 | 2,505 | 1.25 |
| five times the scale | start 8 Halley | 1.35 | 2,354 | 1.03 |
| five times the scale | start 8 jump | 1.29 | 2,315 | 1.01 |
| five times the scale | bins 16 jump | 1.65 | 2,336 | 1.02 |
| five times the scale | bins 32 jump | 1.42 | 2,478 | 1.08 |
| five times the scale | bins 16 half | 1.03 | 2,529 | 1.10 |

So the prediction's pick is BINS 16 JUMP: 0.79 / 0.65 / 0.88 / 1.02 of start 8, the lab's form until its row says
otherwise. Halley from start 8 saves a pass's tenth for a dearer pass. The jump is the climb's step: its both-sided
tests take near tokens from 3.89 passes to 2.12. The bins buy start 8's start at start 4's price. The half-precision steer
brings the passes to 1.62 but pays 502 instructions and a dearer first pass for them: even on random tokens it only ties.
Within 10% a row, the collapsed tokens within 20%; the near rows ran 4% under the model in the first run (a block's most
overstates them).

THE PRICES THE CLIMB'S ROWS REST ON (KERNEL_STANDARDS 32 item 2): (a) the desk's passes, every row; (d) the latency tails
`L` and 81 measured by the first run, every row; (e) the jump's pass at the least pass's tail (unmeasured: its 35 more
instructions are selects beside the same shuffles and roots), the jump rows; (f) the f16x2 operations at one issue each
on the FMA pipe and `F2FP` on the ALU (unmeasured), bins 16 half alone, which no other row rests on.

THE ROW: `bazel build //measure/lab:entmax_solve.store` (the timed and counted actions on an sm_90a box, 48 variants).

<a id="climb-measured"></a>MEASURED, THE CLIMB (H100 80GB HBM3, a Nebius box, the experiment at `42bd040e`; 2026-11-29, 48 variants, every one of
the 48 checks ok; sample `20261129T184416Z-344628-fd886cf3`, cycles a block the median; start 8 re-timed in the same
sample at 3,859 / 4,258 / 2,014 / 2,290, the first run's to 0.1%):

| tokens | arm | cycles a block | predicted | of the prediction | of start 8 |
|---|---|---|---|---|---|
| random | start 8 Halley | 3,695 | 3,744 | 0.99 | 0.96 |
| random | start 8 jump | 3,601 | 3,504 | 1.03 | 0.93 |
| random | bins 16 jump | 3,187 | 3,063 | 1.04 | 0.83 |
| random | bins 32 jump | 3,329 | 3,123 | 1.07 | 0.86 |
| random | bins 16 half | 3,510 | 3,046 | 1.15 | 0.91 |
| near the boundary | start 8 Halley | 3,852 | 3,839 | 1.00 | 0.90 |
| near the boundary | start 8 jump | 3,131 | 3,042 | 1.03 | 0.74 |
| near the boundary | bins 16 jump | 2,827 | 2,758 | 1.03 | 0.66 |
| near the boundary | bins 32 jump | 3,150 | 3,000 | 1.05 | 0.74 |
| near the boundary | bins 16 half | 3,570 | 3,272 | 1.09 | 0.84 |
| a collapsed support | start 8 Halley | 2,058 | 2,050 | 1.00 | 1.02 |
| a collapsed support | start 8 jump | 2,084 | 2,062 | 1.01 | 1.03 |
| a collapsed support | bins 16 jump | 1,756 | 1,764 | 1.00 | 0.87 |
| a collapsed support | bins 32 jump | 2,175 | 2,110 | 1.03 | 1.08 |
| a collapsed support | bins 16 half | 2,549 | 2,505 | 1.02 | 1.27 |
| five times the scale | start 8 Halley | 2,373 | 2,354 | 1.01 | 1.04 |
| five times the scale | start 8 jump | 2,443 | 2,315 | 1.06 | 1.07 |
| five times the scale | bins 16 jump | 2,357 | 2,336 | 1.01 | 1.03 |
| five times the scale | bins 32 jump | 2,736 | 2,478 | 1.10 | 1.19 |
| five times the scale | bins 16 half | 2,614 | 2,529 | 1.03 | 1.14 |

THE PICK IS CONFIRMED: bins 16 jump held its prediction within 5% on every kind and is 0.83 / 0.66 / 0.87 / 1.03 of
start 8 -- the fastest arm on three kinds, start 8 still 3% faster on five times the scale; at the cell about 101 us
against start 8's 122 (predicted 97). Halley from start 8 held its prediction; start 8 jump ran 1-6% over its own and bins 32
jump 3-10%. BINS 16 HALF MISSED: 15% over on random tokens, 9% on near; the one price it rests on alone is (f), the
f16x2 operations' issue, unmeasured, and no other row waits on it (the arm is not the pick). Accuracy: every arm 0 mask bits off fp64's, and the one differing digit on the near tokens
every arm shares (the desk's, as before). Record:
`data:records/fsla/measure/lab/entmax_solve.run/20261129T184416Z-344628-fd886cf3/output.json`.

<a id="the-producer"></a>
## The producer's solve

THE FORM. The climb's pick, the 16 bins' jump, is the library's `entmax` in `csrc/fsla/src/produce/solve.cuh`
([`solve.md`](../internals/produce/solve.md)). The producer's CTA and this experiment's `produce<ARM, N>` kernel call the
same functions, and the lab's other arms use its helpers (the bins, the quad's merge, the candidates' threshold, the
jump's pass). Three of the experiment's arms run the library body: the 16 bins' jump at entmax 1.5 (the climb's row
names, unchanged at 256 columns), the same jump at entmax 2 (no squares; the closed form `(P - 1) / n` is Newton's step
on the linear piece), and the softmax (the exponent and its sum). Each runs at three widths: 256 (its class whole), 64
(the class of 64 whole) and 13 (the class of 16, three columns pads). The kinds are the four above plus, for the entmax
arms, THE TIE: a random row whose greatest non-member is moved to the fp32 value nearest its fp64 threshold. The check
holds each variant's levels, digits and mask bits as above, every row's scale (the level's max, the producer's
output) within the levels' clause, and no row capped.

THE SASS (the library body in the clock, by its blocks; outside the passes / a pass, one side / the pad loop):

| activation | 256 columns (V 64) | 64 (V 16) | 16 (V 4) |
|---|---|---|---|
| entmax 1.5 | 575 / 792 / 200 | 385 / 312 / 56 | 337 / 192 / 15 |
| entmax 2 | 504 / 610 / 199 | 312 / 226 / -- | 265 / 130 / 12 |
| softmax | 531 (128 MUFU), with the pad 723 | 147 (32), 195 | 51 (8), 59 |

At 256 columns the library's entmax 1.5 is the climb's arm to 1% (574 / 796): the same body. A pass at entmax 2 is 610
against 792: no FFMA a value, one shuffle pair fewer.

THE DESK (`measure/lab/desks/entmax_solve.py producer`, 16,896 tokens a kind, the library's form in numpy, against the
tree's fp64 entmax and softmax under ENTMAX_VALUES). Every activation, width and kind: 0 levels off, 0 scales off, 0
digits more than one off, 0 tokens capped. Digits differing at a half-point, one off and inside their allowance: entmax
1.5 near 1 / 1 / 2 (256 / 64 / 13); softmax 0 to 22. One mask bit differs: entmax 1.5 at 64 columns, near. THE TIE IS
THE FIXTURE THAT STALLS WITHOUT THE FP32-RESOLUTION STOP ([`solve.md#stop`](../internals/produce/solve.md#stop)): with
the stop removed, 879 / 767 / 954 of its tokens reach the cap at entmax 1.5 and 81 / 735 / 813 at entmax 2; with it,
none. Passes a block (a block's most, the cost): entmax 1.5 at 256 columns 2.48 / 2.13 / 1 / 1.65 / 3.01 (random /
near / collapsed / five / tie), at 64 2.18 / 2.01 / 1 / 1.43 / 2.88, at 13 one on every kind (its 16 candidates are the
whole row); entmax 2 at 256 3.00 / 2.95 / 1 / 1.63 / 2.79, at 64 2.96 / 2.82 / 1 / 1.37 / 2.54, at 13 one.

THE PREDICTION (written 2026-11-29, before the row; the climb's model: outside the passes `max(I, 2 A) + L`, `L` 313 for
the quad's merge of 4 a lane, a pass `max(I, 2 A) + 81`, at the desk's passes a block; the softmax at its exponent's
rate, 16 a clock an SM, a 256-column block 1,024 cycles of MUFU, and a tail of 200). Cycles a block, random / near /
collapsed / five / tie:

| arm | 256 columns | 64 | 13 |
|---|---|---|---|
| entmax 1.5 (bins 16 jump) | 3,063 / 2,758 / 1,764 / 2,336 / 3,516 | 1,555 / 1,488 / 1,091 / 1,260 / 1,830 | 923 every kind |
| entmax 2 | 2,932 / 2,897 / 1,522 / 1,966 / 2,784 | 1,575 / 1,530 / 946 / 1,065 / 1,440 | 803 every kind |
| softmax | 1,224 every kind | 456 | 264 |

Bands: within 10% a row; the collapsed and 13-column rows within 20%; the softmax within 25%. Entmax 1.5 at 256 columns
repeats the climb's measured 3,187 / 2,827 / 1,756 / 2,357 within 5%. THE PRICES THE ROWS REST ON: (a) the desk's
passes; (d) the latency tails `L` and 81 (the first run's); (g) the MUFU's exponent rate, 16 a clock an SM (the CUDA
guide's, UNMEASURED), the softmax rows alone. A miss of (g) stops no entmax row.

THE ROW (written, not run): `bazel build //measure/lab:entmax_solve.store`, the timed and counted actions on an sm_90a
box, 89 variants: the lab's 11 other arms on the four kinds (44), and the producer's three arms at three widths on
their kinds (45). About 17 device minutes (timed ~6, counted ~11), plus the box's start.
