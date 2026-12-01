# The liveness contract: the digits and the rows' layout

Mirror doc for the liveness the masks state. The Hopper design reads
the digits in its planning launch (`docs/specs/kernels/planning-launch.md`); this page holds the digits' statement and the rows'
layout. No per-atom activity byte is folded from the masks: the state is the dense plane and every atom is resident ([`../state.md`](../state.md#dense-state)).

Vocabulary, defined here and used unqualified below: `D` = routing depth;
`B_l` = level `l`'s PADDED width (a power of two at or above 16 — the descriptor's,
K50); `b_l` = its LOGICAL width, which never leaves the host; `L` = tokens in the call;
`BH` = batch × heads; `N = prod_l B_l` = leaves.

## <a id="max"></a>The digits: each against its row's max

Python's statement of the digits is `fsla.routing.quant` (`AMP_LEVELS`, the `ROWS` form);
`fsla.routing.quant.AMP_LEVELS` is that 255 (the decode step's own digit ballots, when they land, read the same u8 digits).

Every level's row is stored unit-max: u8 digits with the row's largest at 255 (`fsla.routing.quant.AMP_LEVELS`), the row's max beside
it as an fp32 scale. A digit `b` is the amplitude `b / 255 × scale`. An all-zero row, its scale 0, is a dead token at
that level.

## <a id="alignment"></a>The rows' layout

Every level's rows are TILE-MAJOR ([`docs/specs/interface/bundle.md``](../../specs/interface/bundle.md)): u8 `[B, H, ceil(T / 64), ceil(b_l / 16),
64, 16]`, contiguous, a (sequence, head)'s 64-token tiles one after another, each tile its 16-digit blocks, each block its
tokens' 16-byte lines; a padded token and a padded digit are zeros. `RouteFactors`' check holds the shape and the
contiguity (`fsla.routing.quant.ScaledBlock`). A token's block is one 16-byte line on a 16-byte boundary and a tile's
block one 1 KB run, so a kernel moves a tile's level as whole lines (the intra one copy a tile, the decode step a line a
block of the token's tile 0) with no alignment of its own to ask.

## <a id="digits"></a>The digits, dense or sparse

Every level's rows are u8 against the row max (`AMP_LEVELS` = 255), on either side, and a zero digit is an exact
zero: there is no floor under a row ([`docs/specs/interface/operands.md`](../../specs/interface/operands.md)). A DENSE level is one
whose activation has no exact zeros (softmax, not entmax); it differs from a sparse
one only in that its support is not worded -- no pass reads or writes its rows -- and, in the prefill layout, it has no mask: its
entry is absent (`None`), and absent means dense, every digit of every token live (decode's masks are made for every level, a dense one all-live). A dead row (scale 0) is zero everywhere, including where a consumer divides the row by
its own sum (the decay's shares).
