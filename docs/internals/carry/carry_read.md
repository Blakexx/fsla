# `carry/carry_read.cuh` — the carry's readout

Mirrors `csrc/fsla/src/carry/carry_read.cuh`: THE READOUT WARPGROUP of the carry's CTA ([`carry_kernel.md`](carry_kernel.md)), in the ruled
form ([`../../architecture/hopper-carry.md`](../../architecture/hopper-carry.md#readout-form): the image B by descriptor, the readers'
coefficients register A with the readers on M; the adds from registers, [the output's adds](../../architecture/hopper-carry.md#output-adds)).
BUILT, NOT RUN: its part harness is written ([`../../lab/carry_read.md`](../../lab/carry_read.md)), no H100 row exists. Depth 2 alone
(`read_role`'s `static_assert`).

- <a id="share"></a>THE CHANNEL SHARE (`ReadStep<kN>`, ruled 2026-11-29: the channel share is a box axis): the readout is written in a
  compile-time `kN`, its sums `64 kN / 128` a thread, its adds `kN / 8` a reader, its step chosen by `kN`. The arm is built at 64
  (`kChannels`): the image's rows form holds a 64-channel row of 128 bytes, so another share is refused at compile time until its image
  layout and its step are built (NOT BUILT).
- <a id="slots"></a>A READ SLOT is one block of 64 readers on M -- a (token, read head) of the write head's, its place `token | head << 10` --
  their staged rows (the supply's: a reader's bytes on the read tile's digits a level, its levels' scales; a reader `m` at row `m`, 288 bytes
  apart) and their places ([`carry_form.md`](carry_form.md#slots)). A thread's readers are its A fragment's rows `g` and `g + 8` of its warp's 16,
  the second an immediate 2,304 bytes on.
- <a id="tile"></a>A READ TILE (`read_tile_of`), once a tile: its INNER level the tile's last of 2 digits or more, its OUTER the other (a level of one
  digit in the tile is the outer, its digit 0 at every leaf); each level's place in a staged row, a level of under 4 digits moved by its first
  digit's byte in the word that holds it (`staged_at`, the supply's word copy); the inner level's tile bits; its k-steps, the tile's leaves over
  16 (1 to 32); the image's descriptor at the tile's first row (the read tiles in their index's order, a tile's leaves MSB-first: the order the folds
  publish, [`carry_fold.md`](carry_fold.md#image)) and the den plane's (K-major, a k-step's two 8-leaf cores 128 bytes apart).
- <a id="expand"></a>A K-STEP'S REGISTER A (`read_expand`): a thread's two readers by its leaves `16 s + 2 t`, `+ 1`, `+ 8`, `+ 9`, a reader's
  coefficient its inner and outer bytes multiplied as integers (`IMAD` adding `2^23`'s bits), times its scales' product in one rounding (`FFMA`
  with `-2^23 s`, `s` a reader's a slot), narrowed to bf16 by pairs -- the fold's arithmetic ([`carry_fold.md`](carry_fold.md#expand)). TWO
  COMPILED FORMS by the inner level's tile bits (`kReadForms`, one `uniform_switch` a call): WIDE (16 digits or more: a k-step's leaves lie along
  the inner level, a reader's two 2-byte loads 8 bytes apart and one outer byte, the k-step's `16 s >> bits`) and NARROW (2 to 8 digits: the
  inner bytes the slot's, loaded once, two outer bytes a k-step). A pad reader's coefficients are zero below the supply's padding to 32 places (its
  scales zero); a row past that padding holds a slot's earlier bytes, its sums never added ([the adds](#adds)).
- <a id="steps"></a>A SLOT'S STEPS (`read_slot`, `read_issue`): the tile's k-steps on the slot's readers, each a commit group of two steps from
  the same A -- the image's rows (`step_ra_rows`, 64 by `kN` by 16) and the den plane (`step_ra_n8`: column 0 the leaves' den) -- the first
  writing the sums whole. A a ring of two: each warp pipelines itself ([no ping-pong](../../architecture/hopper-carry.md#no-ping-pong)), the
  next k-step's A expanded under the step in flight after the wait that retires the one before; the loop rolled by pairs at fixed registers
  (KERNEL_STANDARDS section 27.4), a one-step tile apart, the last pair's next A formed past the tile and unread (its loads inside the slot).
- <a id="adds"></a>THE ADDS (`read_adds`, the fp32 line): after the slot's last step, a reader's sums from registers at its output line --
  `num` fp32 `[B, T, H_r, d_v]` at the supply's reader row (32 bits, as the supply's), a `red.global.add.v2.f32` a (reader, 8-channel group), so a
  reader's four threads fill a 32-byte sector, and the den step's column a thread at `den` fp32 `[B, T, H_r]` (column 0 the den; the others'
  are exact zeros, the den plane's zeroed columns). A warp's 8 rows add nothing where all are at or past the slot's count, by a vote (a predicate
  on each add compiles to a branch and a convergence region an add); a row past the count within a warp's 8 lies below the supply's padding to
  32 places, so its place is 0 and its scales zero ([`carry_supply.md`](carry_supply.md#copies)): it adds zeros at the window's first token.
  THE LINE IS fp32 (ruled 2026-11-30, [the output's line](../../architecture/hopper-carry.md#output-line)). THE VECTOR IS v2, THE WIDEST THE
  SPAN ALLOWS: a thread owns its row's channel pairs `8 q + 2 t`, `+ 1`, so a `v4` needs a pair exchange (two shuffles and six selects a
  pair of groups); PRICED FROM THE HARNESS'S SASS (the `v4` form built and read, then removed): the function's `RED`s 36 to 20, `SHFL` 168 to
  200, `SEL` 212 to 311, 8,039 to 8,229 instructions -- about 29 more a row half, 58 a slot a thread, on the readout's issue that binds; a `v4`
  add costs the L2 by its lines as the `v2` does (`data:records/fsla/measure/lab/add_rate.run/20261115T223232Z-1d3a5b7b/output.json`), so it buys nothing there.
- <a id="role"></a>THE ROLE (`read_role`, `read_windows`): the form chosen once; a window behind the folds' image (`kImageReadyId`),
  its read tiles' slots in order, a slot released after its adds' places are read, the image after the window's last slot (`kImageReadId`).
- <a id="access"></a>ITS SHARED ACCESSES (KERNEL_STANDARDS section 30.1): a staged load's lanes are 8 readers' rows (`g`) by the 4 `t`; at the
  288-byte pitch (72 words, 8 mod 32) rows `g` and `g + 4` would share banks at any order of the slot's rows (the 8 rows fall in 4 bank classes),
  so a READ SLOT'S ROWS ARE TURNED (`staged_turn`, [`carry_form.md`](carry_form.md#access)): row `m`'s 16-byte pieces exchanged in pairs where
  `m`'s bit 2 is set, the supply's copies and the readout's loads XORing their offsets alike. A load's 8 rows then sit on 16 banks: each staged
  load ONE WAVEFRONT (a reader's bytes of a load lie in one piece: the wide form's 16 leaves are one 16-byte piece of the inner level, a narrow
  level's bytes one word). The steps' B: 16 wavefronts the image's rows, 2 the den plane's, a k-step.
- <a id="registers"></a>ITS REGISTERS: BUILT IN THE READOUT'S 80 with no spill (R0 to R76 at the harness's build,
  [`carry_entry.md`](carry_entry.md#prologue)): 36 sums (32 and the den step's 4), 8 of A, its readers' scales and biases, the tile's facts.
- <a id="budget"></a>ITS BUDGET. THE LINE STATED BEFORE CODE (KERNEL_STANDARDS sections 19, 29; warp instructions): A K-STEP, WIDE about 48 --
  addresses 4, shared loads 6, the bytes' unpack 8, `IMAD` 8, `FFMA` 8, packs 4, the steps' edges about 10 (the fence, two steps, their
  descriptors' moves to uniform registers, the commit, the wait, the descriptors' adds); NARROW about 40 (addresses 6, loads 4, no unpack). A SLOT
  about 95: its wait, word and release about 10, its readers' scales 8, the unread expansion about 35, the adds about 32 (two places, two rows'
  addresses, 16 vector adds and 2 den adds). THE TENSOR FLOOR a k-step 32 cycles (the 64-column step) and the 8-column step's (unmeasured). ITS
  WAVEFRONTS a k-step a warpgroup ([the access table](#access)): the staged loads' 24 (wide) or 16 (narrow) and the steps' 18 -- 42 or 34
  against about 40 tensor cycles.
  PRICED FROM ITS SASS (the harness's build, a loop body by pairs of k-steps): A K-STEP ABOUT 56 (wide: 6 shared loads, 8 unpacks, 8 `IMAD`,
  8 `FFMA`, 4 packs, the rows' turns, the steps' edges and their descriptors on the uniform path) and 48 (narrow: 4 loads, no unpack); THE
  LINES RESTATED with their cause (the turns: an XOR an address, about 4 a k-step, [`budgets.md`](../tools/budgets.md#prices)) 52 and 44,
  1.07 and 1.08 times. A SLOT ABOUT 155 -- its head about 57 (the wait, the word, the scales, the first expansion), its adds about 57 (18
  vector and den adds, a row's lines about 13, the row groups' votes), its loop's tail 12, and the unread expansion about 28 -- against its line
  of 95, 1.6 times; THE LINE RESTATED with its causes (section 32.2: a reader's two output lines about 13 a row against the line's 5; the row
  groups' votes; the head's addresses and turns, [`budgets.md`](../tools/budgets.md#prices)) ABOUT 131, 1.18 times. At the design plan
  (8 k-steps a slot) a slot's share is about 19 instructions a k-step. ITS WARPLINE REGION: the part harness's stamped row
  ([`../../lab/carry_read.md`](../../lab/carry_read.md)), the launch's span from every warp's entry to its exit, a window the span over the
  call's windows; its floor band, warpline's floor of the carry's work function at the design plan, is NOT BUILT (owed with the op's floor gate). THE DEN'S ADDS, BOTH FORMS PRICED: every thread of a reader's four adds
  its den step's column (three of them exact zeros) at the reader's den word, one instruction a row group. The add predicated on `t == 0`
  (`red_global_add_f32_if`, one `@p RED` in its assembly) compiles to a branch around the add inside a convergence region of its own (the
  harness's build: 100 and 101 `BSSY` a variant become 104 and 105), about 3 instructions an add, 6 a slot a warp, about 4% of the slot's
  155 on the readout's issue, which binds its step; it saves 3 of a reader's 4 lane adds, 192 a slot beside the num's 1,024 lane floats, at
  most about 15% of the adds' L2 operations where same-word lanes of one request cost an operation each and nothing where they merge (NOT
  MEASURED: the adds' device row reads it). THE UNPREDICATED FORM STANDS: it spends no issue, which binds.
