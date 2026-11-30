# `carry/carry_form.cuh` — the carry's form

Mirrors `csrc/fsla/src/carry/carry_form.cuh`: WHAT EVERY ROLE OF THE CARRY'S CTA SHARES -- its constants, its tenants, a slot's word, the
CTA's place on the plan and the folds' share of the tiles -- so the roles ([`carry_kernel.md`](carry_kernel.md)) and the supply
([`carry_supply.md`](carry_supply.md)) read one statement of each.

- <a id="roles"></a>THE ROLES. A CTA is 512 threads, four warpgroups of 128 (the tensor step's unit): FOLD warpgroups 0 and 1
  (`kFolds`, [`carry_fold.md`](carry_fold.md)), the READOUT's (`kReadRole`), and the SUPPLY's four warps (`kSupplyRole`). Their registers are the entry's
  ([`carry_entry.md`](carry_entry.md#prologue): 184, 80, 64), each set once at its role's head.
- <a id="slots"></a>THE SLOTS. A slot is 64 of a (tile, window)'s listed tokens (`kSlotTokens`): four fold steps of 16, or one block of
  64 readers. A FOLD SLOT holds their value lines as the step's B (64 rows of 128 bytes, a token a row, on a 1,024-byte boundary), their
  staged rows and the slot's word; a fold slot's place `k` lies at staged row `staged_row(k)` ([the access table](#access)); a READ SLOT their staged rows, their places (2 bytes a reader) and the word. A STAGED ROW is a token's
  routing bytes on the tile's digits a level and its levels' scales (`kStagedRow`, 288 bytes, its pitch ([the access table](#access)): the widest level's 256 digits whole, a word
  for each other level, the four scales at `kStagedScalesAt`); a level's bytes are its tile's extent, at least a 4-byte word
  (`staged_bytes`), and lie at `Tiling::stage`, the levels of 16 digits or more first, then 8, then 4 or fewer, so each copy lands on its
  size's boundary. A fold slot's LIST (`kFoldListAt`) is the supply's own, 2 bytes a listed token. THE SLOT'S WORD (`SlotWord`) is what the supply tells the consumer beside the copies: the slot's
  listed count and whether it is its (tile, window)'s last, so a consumer holds no list state
  ([the supply](../../architecture/hopper-carry.md#supply)). A ring is two slots (`kSlots`; the depths are NOT DESIGNED).
- <a id="access"></a>THE ACCESS TABLE ([`../../KERNEL_STANDARDS.md` section 30](../../KERNEL_STANDARDS.md#s30)), every tenant's writers and readers:
  (i) A SLOT'S VALUE ROWS: the supply's copies write whole 16-byte pieces of 4 rows an instruction, the rows form's turn putting a row's 8
  pieces on 8 bank groups: conflict-free; the fold's step reads them through its descriptor. (ii) A SLOT'S STAGED ROWS: the supply's 4-, 8- and
  16-byte copies write a lane a token, 32 rows an instruction at the 288-byte pitch; an asynchronous copy's wavefronts are the global lines it
  reads ([`../../KERNEL_STANDARDS.md` section 22](../../KERNEL_STANDARDS.md#s22) item 8, sm_86's calibration: a line a lane 32 of an ideal 4),
  so each of these instructions is 32 whatever the pitch or a swizzle, and no pitch buys the supply a wavefront -- on sm_86; THE H100'S IS NOT
  MEASURED (no counters row of the supply's harness is written yet; owed with its device rows). The pitch is the row's bytes, 16-byte aligned for the
  16-byte copies; THE FOLD'S READS ([`carry_fold.md`](carry_fold.md#expand)) take a row's byte a lane, a load's four `t` lanes four tokens of a step:
  at the 288-byte pitch (72 words) tokens `2 t` would lie 16 words apart a `t` and meet two to a bank, so a fold slot lays a step's place
  `8 a + 2 t + b` at row `8 a + 4 b + t` (`staged_row`), its four a row apart, 8 banks: conflict-free. THE READOUT'S READS ([`carry_read.md`](carry_read.md#access)) take a reader's bytes by 8 rows `g` an
  instruction, banks `8 g` apart at the pitch, so rows `g` and `g + 4` would meet: a READ slot's row `m` is TURNED (`staged_turn`: its 16-byte
  pieces exchanged in pairs where `m`'s bit 2 is set, the supply's copies and the readout's loads XORing their offsets alike), its 8 rows of a load
  on 16 banks: conflict-free; a fold slot's rows are not turned. (iii) A
  SLOT'S PLACES: the supply's `lay` stores at the data's ranks, the owner's one exception ([`carry_list.md`](carry_list.md#lay)); the slot's close
  reads 32 consecutive places an instruction (a lane's two tokens' rows, from which the value lines and staged rows are copied):
  conflict-free. (iv) THE SLOT'S WORD: one lane's store, a
  warpgroup's read of one word, a broadcast. (v) THE LEVEL TABLE: lanes 0 to 3 load and store their levels' entries 80 bytes (20 words) apart, so
  their 8- and 16-byte accesses meet on no bank; every copy's and word's read of an entry is the warp's, a broadcast. (vi) A WORD BLOCK: a lane's 4-byte copy and its read of its own word, 32 consecutive words an instruction: conflict-free; the words table's entries a lane each (`level_tile`, distinct 32-byte entries) and every lane's read of one, a broadcast. (vii) THE IMAGE: the folds' matrix stores, 8 rows of 16 bytes a matrix, a row's piece turned by its place's low 3 bits: conflict-free where a fold warp's 8 rows' places differ there, 2-way at the design plan ([`carry_fold.md`](carry_fold.md#image)); the readout's steps read it through their descriptor. THE DEN PLANE: the folds' lanes 0 to 15 store 2 bytes each a block, one to 8 wavefronts by the places ([`carry_fold.md`](carry_fold.md#image)); the readout's den step reads it through its descriptor; columns 1 to 7 zeroed once. (viii) THE FOLDS' FACTS ([`carry_fold.md`](carry_fold.md#facts)): written once, read a window (a lane's halfword, a block's words: broadcasts) and a tile (a word).
- <a id="smem"></a>THE CTA'S SHARED MEMORY is one tenant block (`Smem`, [`../common/smem_layout.md`](../common/smem_layout.md), its base
  the reserved bytes' first 1,024-byte boundary, `tenants`): the two fold rings (27 KB a slot), the readout's ring (19 KB a slot), the
  image (the box's 512 leaves, a 128-byte row each, 64 KB) and its den plane (8 KB), the supply's word blocks (`kWordsBufAt`, 2 KB a ring: two heads' prefetched range words and the words table; the readout ring's block's tail the folds' facts, `kFoldFactsAt`) and its level tables (`kTablesAt`, 320 bytes a ring) -- 225 KB of an H100's 227. The slots' barriers (the entry's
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
  takes (`slot`, with the consumer's count of slots before it, so a tracer holds no register across a role's loop) and, on the readout's threads,
  each window's image as it reads it (`image`). The library's is `NoTrace`; the labs' count the slots, log them or log the images.
