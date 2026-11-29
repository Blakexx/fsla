# `carry/carry_form.cuh` — the carry's form

Mirrors `csrc/fsla/src/carry/carry_form.cuh`: WHAT EVERY ROLE OF THE CARRY'S CTA SHARES -- its constants, its tenants, a slot's word, the
CTA's place on the plan and the folds' share of the tiles -- so the roles ([`carry_kernel.md`](carry_kernel.md)) and the supply
([`carry_supply.md`](carry_supply.md)) read one statement of each.

- <a id="roles"></a>THE ROLES. A CTA is 512 threads, four warpgroups of 128 (the tensor step's unit): FOLD warpgroups 0 and 1
  (`kFolds`), the READOUT's (`kReadRole`), and the SUPPLY's four warps (`kSupplyRole`). Their registers are the entry's
  ([`carry_entry.md`](carry_entry.md#prologue): 176, 88, 72), each set once at its role's head.
- <a id="slots"></a>THE SLOTS. A slot is 64 of a (tile, window)'s listed tokens (`kSlotTokens`): four fold steps of 16, or one block of
  64 readers. A FOLD SLOT holds their value lines as the step's B (64 rows of 128 bytes, a token a row, on a 1,024-byte boundary), their
  staged rows and the slot's word; a READ SLOT their staged rows, their places (2 bytes a reader) and the word. A STAGED ROW is a token's
  routing bytes on the tile's digits a level and its levels' scales (`kStagedRow`, a 304-byte pitch over its 288 bytes ([the access table](#access)): the widest level's 256 digits whole, a word
  for each other level, the four scales at `kStagedScalesAt`); a level's bytes are its tile's extent, at least a 4-byte word
  (`staged_bytes`), and lie at `Tiling::stage`, the levels of 16 digits or more first, then 8, then 4 or fewer, so each copy lands on its
  size's boundary. A fold slot's LIST (`kFoldListAt`) is the supply's own, 2 bytes a listed token. THE SLOT'S WORD (`SlotWord`) is what the supply tells the consumer beside the copies: the slot's
  listed count and whether it is its (tile, window)'s last, so a consumer holds no list state
  ([the supply](../../architecture/hopper-carry.md#supply)). A ring is two slots (`kSlots`; the depths are NOT DESIGNED).
- <a id="access"></a>THE ACCESS TABLE ([`../../KERNEL_STANDARDS.md` section 30](../../KERNEL_STANDARDS.md#s30)), every tenant's writers and readers:
  (i) A SLOT'S VALUE ROWS: the supply's copies write whole 16-byte pieces of 4 rows an instruction, the rows form's turn putting a row's 8
  pieces on 8 bank groups: conflict-free; the fold's step reads them through its descriptor. (ii) A SLOT'S STAGED ROWS: the supply's copies
  write a lane a token, 32 rows an instruction at the 304-byte pitch (76 words, 12 past a multiple of the banks), so the rows' first words turn
  the banks by 12 and 8 rows cover them: a 16-byte copy's instruction is 4 wavefronts, the least; a 4-byte copy's is 4 where the least is 1, the
  pitch's 16-byte alignment the cause (a 16-byte copy needs it). The consumers' reads of the staged rows are their expansion's, NOT BUILT. (iii) A
  SLOT'S PLACES: the supply's `lay` stores at the data's ranks, the owner's one exception ([`carry_list.md`](carry_list.md#lay)); the copies read
  4 consecutive places an instruction (the value lines) and 32 (the staged rows): conflict-free. (iv) THE SLOT'S WORD: one lane's store, a
  warpgroup's read of one word, a broadcast. (v) THE LEVEL TABLE: lanes 0 to 3 store 32 bytes apart, on distinct banks; every lane reads the
  same entry, a broadcast. (vi) THE IMAGE: NOT BUILT, its layout is the folds' publish's to design.
- <a id="smem"></a>THE CTA'S SHARED MEMORY is one tenant block (`Smem`, [`../common/smem_layout.md`](../common/smem_layout.md), its base
  the reserved bytes' first 1,024-byte boundary, `tenants`): the two fold rings (28 KB a slot), the readout's ring (20 KB a slot), the
  image (the box's 512 leaves, a 128-byte row each, 64 KB) and its den plane (8 KB), and the supply's level tables (`kTablesAt`, 128 bytes a ring) -- 225 KB of an H100's 227. The slots' barriers (the entry's
  `kBarriers`) are the layout's other tile (`Barriers`, its own object).
- <a id="place"></a>THE CTA'S PLACE (`place_of`, after the plan's read): its write batch-head (the grid's z its batch, y its write head) and its box (the grid's x)
  (a level's first digit and extent, the boxes along a level its width over the extent, level 0 the most significant), and each side's
  TILING (`Tiling`: a tile's extents and the box's tiles along each level, as log2) from the plan's `fold_tile` and `read_tile`
  ([`../common/plan/carry_plan.md`](../common/plan/carry_plan.md#record)).
- <a id="share"></a>THE FOLDS' SHARE OF THE TILES (`fold_share`; ruled 2026-11-29, "if the execution carve is bigger than M, split it
  across the warpgroups ... if its equal to M, you need to split the major loop and not the execution carve"): a fold tile of two blocks
  or more is split by its blocks, half to each fold, both reading one list from fold ring 0; a tile of one block alternates the tiles,
  fold `f` taking tiles `f`, `f + 2`, ..., each from its own ring.
- <a id="image"></a>THE IMAGE'S TWO EDGES (`kImageReadyId`, `kImageReadId`, their 384 threads `kImageThreads`) are named barriers of the folds' and the readout's 384 threads (`kImageReadyId`,
  `kImageReadId`): a fold warpgroup publishes the state as of the window's start (`publish`, STUB) behind the readout's release of the
  window before, fences and arrives; the readout syncs on it, reads its window and arrives on the release. A hand-off between roles is a
  named barrier because on the earlier skeleton a window's 16 such hand-offs cost 528 cycles against 849 as shared barriers with
  suspending waits (H100, 2026-11-25, `data:records/fsla/measure/lab/carry_skeleton.run/20261126T012951Z-5d116c8a/output.json`); a copy's
  landing is not one -- it stays the copies' own barrier, a slot's.
- <a id="trace"></a>THE TRACER (`Tr`, a template parameter of `carry_cta` and of each consumer role): told each slot a consumer thread
  takes (`slot`). The library's is `NoTrace`; the lab's counts them.
