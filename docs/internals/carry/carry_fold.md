# `carry/carry_fold.cuh` — the carry's folds

Mirrors `csrc/fsla/src/carry/carry_fold.cuh`: A FOLD WARPGROUP of the carry's CTA ([`carry_kernel.md`](carry_kernel.md)), in the ruled form
([`../../architecture/hopper-carry.md`](../../architecture/hopper-carry.md#fold-operands): the coefficients register A with the tile's leaves on M,
the values B, the den the fragment sum). BUILT, NOT RUN: its part harness is written ([`../../lab/carry_fold.md`](../../lab/carry_fold.md)), no
H100 row exists. Depth 2 alone (`fold_role`'s `static_assert`; depth 1, 3 and 4 NOT BUILT: at depth 3 the bytes' product passes 2^23).

- <a id="state"></a>THE STATE (`FoldState`): a fold thread's four blocks of 64 leaves by the 64 channels (`kFoldBlocks`, 32 accumulators each)
  and its two rows' den a block, 136 registers held for the call ([`carry_kernel.md`](carry_kernel.md#registers)); zero at entry (the state's
  load at entry is NOT BUILT, [entry and exit](../../architecture/hopper-carry.md#entry-and-exit)).
- <a id="rows"></a>A TILE'S ROWS. Row `m` of a fold tile is its leaf `m`, the tile's levels MSB-first (`tile_digit`, [`carry_form.md`](carry_form.md#place): the levels after a level its
  low bits), so where the inner level is 16 digits or more a warp's 16 rows lie along it (the desk's `line` mapping). A fold's blocks are its tiles'
  share blocks: block `b` is the fold's tile `b / kMB` and its share's block `b % kMB` ([the share](carry_form.md#share)); the box's 512 leaves are
  8 blocks, so a fold's tiles a window are `4 / kMB`, the role's loop a compiled count. A tile is 64 leaves or more (the plan's free tile) and at
  most 256 (its `fold_cap`), so `kMB` is 1 or 2.
- <a id="lanes"></a>A THREAD'S OFFSETS (`FoldLanes`, `fold_lanes`): the staged bytes of its rows `g` and `g + 8` of the first share block, a level
  each, at the lane's first token's row (`kFoldStagedAt` + `t` rows), two to a register (each under 2^15: unpacked at use, 4 instructions an
  issue, the price of the fold's fit); a second share block's rows are the first's and 64 on, a bit one level's digit holds (`kAlt`, compiled:
  `fold_role` picks it), so its offsets differ on that level alone (`alt`); its scales' offset. A tile with a level of under 4 digits (staged from
  the word that holds its digits, [`carry_supply.md`](carry_supply.md#copies)) moves the offsets by its first digit's byte in that word: the
  tile's shift, read from the fold's facts at the tile's start and taken off after its last slot (`shift_by`).
- <a id="facts"></a>THE FOLD'S FACTS (`fold_facts`, `kFoldFactsAt`: 160 bytes a fold in the readout ring's word block past its supply warp's
  words, [`carry_form.md`](carry_form.md#smem)), written once before the first publish behind a fold-local named barrier (`kFoldPlacesId` +
  fold): its blocks' parts of their image rows, its lanes' parts, its tiles' shifts. An image row is a permutation of the leaf's bits, so a block's
  part (its tile's and its share block's bits) and a lane's (its row's in the block) are ORed (`image_place`).
- <a id="expand"></a>A STEP'S REGISTER A (`expand`): a thread's 8 coefficients, its two rows by its 4 tokens of the step (`2 t`, `2 t + 1`,
  `2 t + 8`, `2 t + 9`), each a token's bytes on the rows' digits multiplied as integers (`IMAD` adding `2^23`'s bits: the product under 2^23 is
  the float `2^23 + P`), times the token's scales' product in one rounding (`FFMA` with `-2^23 s`), narrowed to bf16 by pairs. A step's token
  `k` lies at staged row `staged_row(k)` ([`carry_form.md`](carry_form.md#access)), a lane's `t` in its offsets and the step's rows an immediate.
  A pad place's scales are zero (the supply's), so its coefficients are; the fold holds no count but its slot's steps, `ceil(count / 16)`.
- <a id="steps"></a>A SLOT'S STEPS (`fold_slot`): its steps by its share's blocks, an issue's block chosen by a uniform switch so no accumulator
  is indexed at run time (`issue_on`), A from registers on the value rows (`step_ra_rows`); each warp pipelines itself ([no ping-pong](../../architecture/hopper-carry.md#no-ping-pong)):
  A a ring of two, the next issue's expanded under the step in flight, after the wait that retires the one before. The value rows the supply's copies landed are read by the steps' asynchronous proxy behind a proxy fence after the slot's wait. THE
  DEN (ruled 2026-11-29, the fragment sum, `den_add`): each issue adds its A's bf16 values a row, the row's four threads reduced at the publish.
- <a id="image"></a>THE IMAGE (`publish`, `publish_block`): a window's state as of its start, behind the readout's release of the window before:
  a block's accumulators packed to bf16 and stored by four matrix stores (`store_matrix_x4`), a lane addressing its row (`lane % 16` of its warp's)
  at its place -- the readout's order: the read tiles in their index's order, a tile's leaves MSB-first, a 128-byte row a leaf in the rows form,
  its pieces turned by the place's low 3 bits; the den reduced over a row's threads, gathered to lanes 0 to 15 and stored bf16 in the den plane's
  column 0 (K-major, `kDenStep` a 16-leaf step, its 8 leaves on `kDenCore` on; columns 1 to 7 zeroed at entry, `zero_values`). A store's 8 rows
  meet on a bank where two of a fold warp's 8 rows share a place's low 3 bits: the places are the readout's order, which its own reads fix
  (a read tile's inner level of 4 digits gives 2-way at the design plan), and the publish is once a window -- 16 matrix stores a warp, 32
  wavefronts at 2-way against the window's ~1,600 issue -- so the order is kept and the conflict priced; NOT MEASURED. THE DEN PLANE's stores:
  lanes 0 to 15, 2 bytes each at their places' column 0; places a 16-leaf step apart share a bank (a step is 256 bytes), so a store is one to
  8 wavefronts by the plan's places (NOT COMPUTED a plan at a time), 4 stores a warp a window.
- <a id="role"></a>THE ROLE (`fold_role`, `fold_blocks`): the fold's compiled form (`kMB`, `kAlt`) chosen once by a uniform switch, its
  offsets and facts formed from the place before its state is set so the place's registers are free first; a window is the image's hand-off to
  the readout, then the fold's tiles' slots as the supply fills them.
- <a id="registers"></a>ITS REGISTERS: BUILT AT 184 A THREAD with no spill (R0 to R181 at the harness's build), beside the readout's 80 and the
  supply's 64 (the 65,536). At 176 it spills: its run-time tile's offsets, the facts it reads and its loop over the 136 state and 8 of A; the
  roles' lab's fold built at 176 on one tile shape's compiled offsets (the roles' compiled counts (ptxas, sm_90a, commit 4d267748)).
- <a id="budget"></a>ITS BUDGET. THE LINE STATED BEFORE CODE (KERNEL_STANDARDS sections 19, 29; warp instructions an issue, the desk's
  `refine.py` at depth 2: 7 a value and `D + 1` loads a token): AN ISSUE ABOUT 71 -- 20 shared loads, 24 float and integer, 4 packs, 16 the den, 4
  the step's edges, 3 the switch; a publish about 200 a window a thread, which the desk does not price. ITS WAVEFRONTS (section 30.4): an
  issue's 20 shared loads one wavefront each ([`carry_form.md`](carry_form.md#access): conflict-free), its step's B 16 (the value rows, the
  descriptor's); a publish's 16 matrix stores 2 each at the design plan and 4 den stores 1 to 8 each, a warp a window. PRICED FROM ITS SASS (the harness's build,
  the paths of an issue): AN ISSUE ABOUT 85 with one share block a tile, ABOUT 92 with two -- 1.20 and 1.30 times the line; THE LINE RESTATED with
  its causes (section 32.2: the offsets' unpack, 4, the price of the fit at 184; the descriptor's two moves to uniform registers, 2; the uniform switch's
  dispatch and the count's exits, about 8 against the line's 3: [`budgets.md`](../tools/budgets.md#prices)) ABOUT 85, 1.0 and 1.08 times; A PUBLISH 195 TO 199 (16 matrix stores, 61 to 64 packs, 21 to 22 shuffles), 0.99 times its line. THE TENSOR FLOOR an issue 32 cycles
  of the SM's one pipe; two folds' warps share a scheduler, so issue binds (about 170 issue against 64 tensor cycles a pair of issues).
 ITS WARPLINE REGION (KERNEL_STANDARDS #stepped-component): the part harness's stamped row ([`../../lab/carry_fold.md`](../../lab/carry_fold.md)),
  the launch's span from every warp's entry to its exit through `measure/lab/carry_harness.cuh`, a window the span over the call's windows; its floor band,
  warpline's floor of the carry's work function at the design plan, is NOT BUILT (owed with the op's floor gate).