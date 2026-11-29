# `carry_roles`

Mirrors `measure/lab/experiments/carry_roles.cu`, an experiment of the lab
([`docs/internals/tools/lab.md`](../internals/tools/lab.md)).

Do the carry's four roles in the layout the carry's desk model chose
([`measure/floors/carry_model/refine.py`](../../measure/floors/carry_model/refine.py),
[`hopper-carry.md`](../architecture/hopper-carry.md#the-cta)) -- two fold warpgroups, the readout warpgroup and a
light 4-warp supply, no drain -- fit a 512-thread CTA's registers under `setmaxnreg`?

THE FORM. One composed kernel a split, `__launch_bounds__(512, 1)` (128 registers a thread at entry), each role's
whole body in its own branch with its `setmaxnreg`. A FOLD warpgroup holds its half of the box (256 leaves, 4 tiles
of 64) as 4 x 32 accumulators and 4 x 2 den sums; a step is an `m64n64k16` with register A -- the tile's leaves on M,
expanded from the routing bytes the supply staged (a PRMT to 2^23 + byte, an FFMA by the prefix less its bias, a
rounding pair) -- and B the slot's value tile by descriptor (channels on N); the den is the thread's sum of its A
fragment's bf16-rounded coefficients a row. THE TILE is 64, 128 or 256 leaves (1, 2 or 4 `m64` blocks on M, the cost
model's choice): a step is that many wgmmas sharing the step's B and token list, and ONE ring of three A buffers turns
over every (step, block) issue -- issue i reads buffer i % 3, and after its commit and the wait that retires issue i - 1,
issue i + 1's fragment is expanded into the buffer issue i - 2 read: 12 A registers whatever the tile. THE ARM'S FORM is one instantiation with the
tile's blocks a RUN-TIME count (`block_bits`, 1, 2 or 4 blocks): a slot's issues one run of (step, block) pairs, the
issue loop unrolled by the ring's period (3) so the buffer index is static, a run-time exit at the run's end, and the
issue's accumulators chosen by a uniform switch whose every case is the whole issue (its fence, the wgmma, its commit). Two row-to-leaf mappings: `line` (a warp's 16 rows along the tile's inner
level) and `square` (a 4 x 4 piece a warp). The READOUT holds two reader blocks' accumulators (`m64n72k16`, the image
B carrying the den state as its 65th channel), expands its readers' staged bytes the same way, and adds each block's
lines from its registers by `red.global.add.v2.f32`, its readers' token indices read from the slot. The SUPPLY ANDs a
tile's two levels' range words, compacts the live tokens by a ballot, and issues every copy (16-byte `cp.async`: a
value line's 8 pieces, a fold token's 3 staged chunks, a reader's 4) into the consumers' two-slot rings. Every input is
ones, so every accumulator and output line is a count: the lists, the slots, the expansion and the steps are checked
against the host's; the operands' layouts are not (an all-ones tile reads the same in any order).

WHAT THE COMPILER SAYS (ptxas of the pinned toolkit, sm_90a; no device). The splits the experiment holds build with no
spill and no serialization notice: the fold at 176 beside the readout's 104 and the supply's 40 (63,488 of 65,536
registers) at fold tiles of 64, 128 and 256 leaves -- as three instantiations and as the one of a run-time count --
and beside 96 and 32 (61,440) at 64, at both mappings; no local memory. COMPILE OBSERVATIONS, NOT ROWS (a split that spills does not build), 2026-11-29:

| the split (fold / readout / supply) | the fold's den | ptxas |
|---|---|---|
| 168 / 104 / 40 | the fragment sum, N 64 | 8 bytes spilled, both mappings |
| 160 / 104 / 40 | the fragment sum, N 64 | 380 (line) and 432 (square) bytes spilled; the steps serialized for want of registers (C7512) |
| 176 / 88 / 24 | the fragment sum, N 64 | 8 bytes spilled |
| 184 / 104 / 40 | a ones column, N 72 | no spill |
| 176 / 104 / 40 | a ones column, N 72 | 192 (line) and 320 (square) bytes spilled, C7512 |
| 168 / 104 / 40 | a ones column, N 72 | 1,300 bytes spilled, C7512 |
| any | the next A expanded between the commit and the wait | the steps serialized (C7513: "non wgmma instructions defining input registers of a wgmma between start and end of the pipeline stage") |
| 176 / 104 / 40, the run-time block count | the fence outside the switch that picks the issue's accumulators | the steps serialized (C7519): each case is the whole issue |
| 176 / 104 / 40, tiles of 128 and 256 | one fence before a step's blocks, the next block's A written after it | the steps serialized (C7519: "program dependence on compiler-inserted WG.AR in divergent path"; C7520, C7511): a fence an issue is the form |

So the fold's code needs 176 registers a thread with the fragment-sum den (128 of the box's accumulators, 8 of the den,
40 the rest) at every tile up to the half box's 256 leaves, 184 with the ones column; the readout and the supply fit 96 and 32. The next step's register A is
written after the wait, never between a step's commit and its wait: inside the open stage ptxas serializes every step.

NOT MEASURED: the rows' timing (no device yet).
