# `entmax_solve`

Mirrors `measure/lab/experiments/entmax_solve.cu`, an experiment of the lab
([`docs/internals/tools/lab.md`](../internals/tools/lab.md)).

Which method solves the producer's entmax-1.5 threshold fastest on a `wgmma` m64n256 accumulator, held to fp64's
outputs? The solve's method is a free axis (Blake, 2026-11-28: any method, chosen by measured speed, held to the
producer's accuracy class against the fp64 oracle). Today's is Newton from the left (the producer's interleaved form: from -2, the settled count a second pass); it is this
experiment's own `today` arm, the baseline every other arm's cycles are read against. The experiment times it beside five other arms on
the same tokens: a one-pass support test, Halley, two better starts, and the SUPPORT-FIRST solve.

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
Today's form, kept as it is in the producer, has the same latent stall; its -2 start does not meet one on these tokens.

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

The support-first 32's fixed part is 1,414 `FMNMX` (the lane's network ~1,216, the quad's merge 144): two and a half
passes of work before the first pass, which it saves only where Newton needs more than ~3. THE ALU'S RATE IS THE
DECIDING PRICE: the CUDA C++ Programming Guide gives compare, minimum and maximum 64 a clock an SM at compute
capability 9.0, half the FMA pipe's 128; ASSUMED here to hold for `FMNMX` and `FSETP` (no lab row measures it). At
that rate a pass stays issue-bound (296 ALU instructions, 592 cycles under its 761) and the networks do not
(support-first 32's 1,450 are 2,900 cycles against its 1,889 issued). The collapsed tokens decide it: the free test
settles every warp there, so the support-first rows time the network alone.

## Accuracy against the fp64 oracle (desk)

The arms in float32 on the desk (`measure/lab/desks/entmax_solve.py accuracy`: numpy, the experiment's fixture generator bit for bit, the closed form's root and divide in
IEEE arithmetic where the device's are approximate), 16,896 tokens a kind, against the tree's fp64 oracle
(`fsla.routing.entmax.reference.entmax`, the entmax package's `entmax15`) under `tests/oracle/tolerances.py`'s
ENTMAX_VALUES clauses: 0 levels off for every arm and kind; the u8 digits (`rint(255 p / max)`) differ from fp64's at 0
places (1 on `near the boundary`, one off, inside its allowance); 0 mask bits differ. The threshold is within 1.8e-6
of fp64's. On the device the experiment's own check holds every variant to the same clauses (the check of the experiment's host).

## The prediction

Written before any run. PASSES (`measure/lab/desks/entmax_solve.py passes`, the desk's float32 iteration on the experiment's own tokens; the device's approximate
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

NOT MEASURED: the experiment has not run (it runs on the next hold).
