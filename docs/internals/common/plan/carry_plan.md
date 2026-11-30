# The carry's plan (`csrc/fsla/src/common/plan/carry_plan.h`)

THE PLAN IS WHAT THE PLANNING LAUNCH WRITES ONCE A CALL AND THE CARRY READS (RULED 2026-11-29, Blake's conditional pick fired by the repriced rows: "if
it turns out the best mask form is the one i am biased towards, just pick it"): the carve's search runs in a launch of its own before the carry
([`carry_plan_kernel.md`](../../carry_plan/carry_plan_kernel.md)), which writes the plan's RECORD and each masked level-side's RANGE WORDS at the
record's tiles into the call's workspace; the carry launches dependent on it (programmatic dependent launch) and reads both
([`carry_entry.md`](../../carry/carry_entry.md)). This header is the one statement of where they lie, for the host (the layout's bytes) and the device
(the kernel's writes and the carry's reads): pure, `constexpr`, total, one text for both (`FSLA_CARRY_FN`, as [`carry_work.h`](carry_work.md)).

Symbols: a call's `levels` levels, level `l` `w_l` digits (`width_bits[l]` its log2); a side's tile `t_l` digits on it; `T` tokens a head; a WORD 32
tokens, `words` a range's token words; `G` the read heads a write head; a level-side's SLOT `side * 4 + level`, the read side first (a region's
place); a ROW of the density and the masks, read head `g` at `g` and the write side at `G` (a (row, level)'s mask slot to the op `row * 4 + level`).

## <a id="record"></a>The record

`CarryPlan`, 96 bytes at the workspace's start, read as whole 16-byte words: `box[l]`, `fold_box[l]` (the folds' half, `carry_fold_box`),
`fold_tile[l]` and `read_tile[l]`, a level's extent in digits each (1 past the call's levels); `cycles`, the binding stream's cycles a (CTA, window) by
the work function, and `stream`, which stream binds (`CarryStream`); `kmax`, the readout's piece count, and `f16`, the work function's line choice, which the fp32 line
([the output's line](../../../architecture/hopper-carry.md#output-line)) does not take and the carry's rewrite deletes; `levels` and `read_heads`, the call's. Every field is the
search's winner's ([`carry_work.md`](carry_work.md#tile-rule): the least binding cycles, the first in code order on a tie); `carry_plan_is` holds a record to a host solve, every field exact and the cycles within 1e-9 (the device's
reciprocals are `carry_rcp`'s). The record's line is 128 bytes (`kPlanRecordBytes`).

## <a id="flag"></a>The flag words

The line after the record: `ready` (offset 128), set by the search's CTA once the record is written (a release at GPU scope), and `done` (132), the
writers that have finished. BOTH ARE ZERO BETWEEN CALLS: the last writer to finish clears them, so no host reset and no launch of its own precedes a
call, and a captured graph replays without one; a workspace starts zeroed (`fsla.ops.carry_plan.plan_carry` makes it so). A call with no masked
level-side has no writer and never sets `ready`.

## <a id="layout"></a>The layout

`carry_plan_layout(levels, width_bits, masked, heads, tokens, window)` (`CarryPlanLayout`): the record and its flag line (`kPlanHeadBytes`, 256),
then a REGION a masked level-side in slot order, on a 128-byte line, `region[slot]` its byte offset (-1 where the level-side has no mask: a dense
level-side has no range words, and neither the writers nor the carry's supply read one). A region holds, for each of its side's batch-heads, its
level's RANGES -- `w_l / t_l` of them, `carry_plan_ranges` -- each `words` words, `words` the call's token words rounded up to whole windows
(`windows x window / 32`), so a supply reads a window's 32 words a lane each and never past the region. `carry_range_word(words, ranges, head, range,
word)` is a word's place in its region: `(head x ranges + range) x words + word`. THE HOST SIZES A REGION AT ITS MOST RANGES, a tile of one digit's `w_l`,
since the tile is the device's: the plan's ranges use its first `w_l / t_l` ranges' worth, and the bytes depend on no density
(`plan_tool --carry-plan`, [`plan_tool.md`](plan_tool.md); `fsla::carry_plan_bytes`). `items` is the writers' work: a (masked level-side, batch-head,
32 token words), `heads x words / 32` a level-side.

A RANGE WORD is the OR, over its range's `t_l` digits, of the producer's mask words of those digits at its 32 tokens (the masks' PREFILL layout,
[`fsla/routing/masks.py`](../../../../fsla/routing/masks.py): int32 `[B, H, ceil(T / 32), w_l]`): bit `j` is 1 where token `32 x word + j` is live on
some digit of the range. The supply ANDs a tile's range words across its masked levels into the tile's list words
([the light supply](../../../architecture/hopper-carry.md#supply)); words past the masks' token words are zero.

At the design cell (two levels of 256, the write side masked on level 0, the read side on level 1, 64K tokens): 2,048 words a range, the read side's
region at 256 and the write side's at 256 + 2 MB, 128 items; the plan's tiles (4 x 16 and 32 x 4) take 64 ranges a side, 512 KB each of the regions'
2 MB (the header's `plan_proof`).

## <a id="cell"></a>The cell

`carry_plan_cell(levels, width_bits, inner, masked, density, read_heads, tokens, dv, budget)` is the `CarryCell` the search reads: the widths and
the storage-innermost level the host's (the state's order, [`prefill_launch.md`](prefill_launch.md)), each (row, level)'s density from the density's
`1 + G` rows of bytes (`carry_density`: `(b + 1) / 256` where the row has a mask on the level, whole where it has none, whatever its byte; `masked` a
row's masked levels, a bit each), the write side's its row `G`'s and the read side's THE G READ HEADS' MEAN: the readers are `G` x window rows,
head-major, never a union, so the expected live readers are the sum of the G read densities (the owner's ruling of 2026-11-30, "the planning cell
reads the G read heads head-major"), the arm the host's (its
channel share `dv` and leaf budget `budget`, `carry_leaf_budget(dv)`, passed in so the device divides by nothing at run time). The device builds it
from the density it reads; the host builds the same cell from the same bytes in the tests and the lab, and from whole densities to count the codes and
the boxes, which are the widths', the order's and the arm's alone.
