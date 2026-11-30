# `carry/carry_supply.cuh` — the carry's supply

Mirrors `csrc/fsla/src/carry/carry_supply.cuh`: THE LIGHT SUPPLY ([`../../architecture/hopper-carry.md`](../../architecture/hopper-carry.md#supply)),
BUILT: a warp a ring, each (tile, window)'s live tokens from the planning launch's range words compacted 64 a slot, and every copy a slot's
consumer reads. Its part harness is [`../../lab/carry_supply.md`](../../lab/carry_supply.md) (written, not run).

- <a id="warps"></a>THE WARPS (`supply_role`): warp 0 fills fold ring 0 (both folds' where they share the tiles,
  [`carry_form.md`](carry_form.md#share)), warp 1 fold ring 1 (where the folds alternate them), warp 2 the readout's ring; warp 3 holds
  no ring.
- <a id="facts"></a>A SIDE'S FACTS: the side's tiling and the box's first digits are read once into the ring's level table (below), a
  lane its level's by a select a level (`level_pick`, so no fact is indexed at run time); the ring holds only the side's tile count. The side's heads,
  the read heads a write head and the CTA's heads are read where used (`heads_of`, `group_of`, `write_head`: the grid's y is the write
  head, z the batch).
- <a id="table"></a>THE LEVEL TABLE (`kTablesAt`, a ring's 4 levels, a level's entry 80 bytes on, its offsets `kScalesAt` to `kRankAt`):
  THE SIDE'S FACTS written once (`level_facts`, lane `l` level `l`) -- the scales plane, the rows plane's tile skip ([the rows](#rows)), the place the level's
  bytes take in a staged row, its copy's kind (a 4-byte copy, an 8-byte one, or its count of 16-byte copies), what a tile's facts are formed from (the rows plane, the range words of the CTA's
  first side head, a range's stride of them and the level's place in a tile's index and in the box), and a masked level's entry in the
  words table (`kRankAt`, its rank among the side's masked levels), where its head's stride of the range words and its place in a half are. A TILE'S FACTS rewritten each tile (`level_tile`, behind a `__syncwarp`
  so the last tile's copies have read them): the first byte the copies read from a token's line of block 0 (`digit_byte`: the digit's block 1 KB a
  block, its place in the 16-byte line; a tile of under 4 digits from the word that holds them), and
  in the words table the tile's range words and the next tile's. The 80-byte pitch (20 words) puts the 4 lanes' 8- and 16-byte accesses on
  distinct banks; every copy's read of an entry is the warp's, a broadcast.
- <a id="words"></a>A (TILE, WINDOW)'S WORDS, PRELOADED A HEAD AHEAD (each warp pipelines itself, RULED 2026-11-29): a ring's WORD BLOCK
  (`kWordsBufAt`, 2,048 bytes a ring) holds two heads' halves of a lane's word a level and its WORDS TABLE, the side's masked levels'
  entries in order (this tile's range words, the next tile's, a head's stride and the level's place in a half) and their count.
  `issue_words` copies, for the next (tile, head) -- this tile's next head, or the next tile's first (its byte of the next window's words
  where this tile is the window's last) -- a lane's word of each masked level by a 4-byte asynchronous copy into the other half, committed
  as a group, as the current head is listed, laid and copied; ITS TWO EDGES (CONSTITUTION R21): a copy into a half is issued behind that half's last read, the previous
  head's `tile_word` by the same lane (its words read and ANDed into the listing the head before this one was laid from, in the lane's
  program order); and `tile_word` waits for every committed group (the words, and the slots' copies committed with them, issued a head
  before) and ANDs the half's four words, a level with no mask a whole word set once, with the call's
  own tokens (`tail`). So no listing waits on a round trip its warp's issue has not covered. The read side lists each read head's tokens in
  turn into the same slots, a reader's place its token and its head (`kPlaceHeadShift`), so the readout's M is its G read heads' readers
  together.
- <a id="ring"></a>THE RING (`supply_ring`, one per consumer kind, its slot's layout compiled; a fold ring every other tile from its fold's,
  or every tile where the folds share them): a window a trip, its count the warp's byte of the window in a range's words (one register for
  the window and the lane's word), a (tile, window) at a time -- its tile's facts, its first head's listing and the next head's words
  issued, the wait for its first slot's release (fold ring 0's both folds' empty barriers where they share it; a fresh barrier's phase
  before its first is complete, so a ring's first fills pass at once with no branch) -- then trips that lay what fits
  ([`carry_list.md`](carry_list.md#lay)); a full slot or the last head's end closes the slot (`close_slot`: its list padded with place 0 to
  the next 32, a lane's two tokens' rows, its copies, its word stored by lane 0, every lane's arrival as its copies land,
  `mbar_arrive_landed`, and behind its stores, `mbar_arrive`: 64 a full barrier), and a head's end lists the next head and issues the one
  after. A (tile, window) with no live token is one slot of none.
- <a id="copies"></a>THE COPIES, a lane a token, the slot's first 32 tokens and, past 32, its next 32 (two compiled forms, so no copy
  holds a branch on the count; a pad place is place 0, a real row, so its value line's and bytes' copies are unpredicated and land in a row
  past the count, and only a scale's copy is predicated on the count, the pad's a zero store): a fold slot's value lines ([`carry_values.md`](carry_values.md#copies), the token's row its line) and every slot's
  staged rows (`copy_staged`; a read slot's row turned for the readout's loads, [`carry_form.md`](carry_form.md#access)): A LEVEL AT A TIME, its facts the table's and its copy's kind the warp's, a branch a level -- the token's
  bytes on the tile's digits by a 4-, 8- or 16-byte copy a chunk and the row's scale by a 4-byte one; A PAD PLACE's scale (past the count to
  the next 32) is a zero store, not a copy, so its coefficients are zero, the pad the consumers step over (ruled: zero bytes in its pad places), and
  a slot's stores are fenced to the asynchronous proxy before its arrivals; on a fold ring a place's row is `staged_row`'s
  ([`carry_form.md`](carry_form.md#access)). Every source is its plane's base and
  an index by its stride, one widening multiply-add (`gather_wide`): a plane may pass 2^32 bytes, an index may not.
- <a id="rows"></a>THE BUNDLE'S FORMS AS THE SUPPLY READS THEM (docs/api.md): a level-side's rows TILE-MAJOR, u8
  `[B, H, ceil(T / 64), ceil(width / 16), 64, 16]` -- a token's 16 digits of a block one 16-byte line of its 64-token tile, a tile's blocks
  1 KB apart -- its scales HEAD-MAJOR fp32 `[B, H, T]`, the values raw bf16 `[B, T, H_w, d_v]`. `close_slot` forms a token's three places
  once: its TILE PLACE `q = (b H + h) ceil(T / 64) 64 + t` (the window's first of the CTA's first side head, `tile0`, plus the list's place, and
  on the read side its head's `ceil(T / 64) 64`), its scale's `(b H + h) T + t` (`scale0` the same) and, on the fold side, its value row
  `(b T + t) H_w + w`. A level's copies take the token's line of block 0, `q + (q >> 6) skip` with `skip = 64 (ceil(width / 16) - 1)`
  (`tile_skip`, the table's), as a 16-byte-line index of the plane; a tile's later 16-digit blocks are 1 KB on. PRICED FROM SASS (the supply
  harness's build against the token-major form it replaces): the function 8,039 to 8,074 instructions, a ring's slot loop 204 to 209 and
  207 to 212 (the slot's places), its copies' loop 630 to 640 (a level's line, a shift and a multiply-add a half) -- about 15 a slot of the 358 and 450
  ([the budget](#budget)), 3 to 4%; no spill at 64. A warp's copies of a tile's consecutive tokens now read adjacent 16-byte lines (the
  token-major rows were `H width` bytes apart).
- <a id="registers"></a>ITS REGISTERS: BUILT AT 64 A THREAD beside the folds' 184 and the readout's 80 (184 / 80 / 64 fills the
  multiprocessor's 65,536: the folds' fit, [`carry_fold.md`](carry_fold.md#registers)), no stack frame. What fits it: a value line's source by a shuffle at an immediate lane (no source lane held: with the 8 a lane would use
  held, the ring spills 12 to 16 bytes), and the ring holding only its tile count, its side's facts in the table. THE TABLE OF [the CTA](../../architecture/hopper-carry.md#the-cta) priced the supply at 32 to 40 a thread, a list's
  bookkeeping alone: the copies are what the price left out. The range words' prefetch holds no register (its words land in the
  ring's word block, the masks are the block's preset whole words and the words table's count), and the ring counts its windows by the
  lane's byte of the window, forms the call's tokens of a lane's word (`lane_tail`) and the next head's byte where it uses them, its tiles
  from its fold's share: so it builds at 64.
- <a id="budget"></a>ITS BUDGET. THE LINE STATED BEFORE THE FIRST CODE (KERNEL_STANDARDS sections 19, 29; a slot of 64 listed tokens, the design
  cell, warp instructions): about 140 a slot, 2.2 a listed token. THE FIRST BUILD (0790ad5d) PRICED FROM ITS SASS at 3.1 times it. THE LINE
  RESTATED TWICE (section 32.2), each time from the price list ([`../tools/budgets.md`](../tools/budgets.md#prices)), whose rows the line had
  priced below: (1) a copy is 4 issue with ptxas's three never-executed `LDS` at a block's first copy, and a gathered row's source 3, not 1
  (`gather_wide`, ptxas's split); (2) the lay is a lane-divergent loop, its body times the warp's longest lane (12 a trip, the cell's
  longest lane about 5.5 of a head's 62 listed tokens), not 8 a trip at the mean; (3) the tile's facts are a lane-predicated region (a
  conditional single-lane store's branch and join), the listing 5 shuffles and their selects, a slot's turn a warp reduction (2) and a
  collective ptxas cannot prove convergent (a divergence branch each), and the prefetch a copy and its source a masked level. RESTATED: A
  READ SLOT ABOUT 330 (5.3 a listed token), A FOLD SLOT ABOUT 420 (6.8). PRICED FROM ITS SASS (static counts of the paths the design cell
  takes, the harness's build, sm_90a): THE READ RING a (tile, window) of the cell's 2 heads of about 62 listed tokens each, 2 slots: the
  tile's facts, first listing, next head's words and wait 133, the ring's 3 iterations about 36 each, the lay about 12 trips of 12, the
  second head's listing and words about 45, and each slot's close about 136 (its pad and rows about 30, its staged rows 92 -- level 0's 32
  digits two 16-byte copies a token, about 60 with its scale; level 1's word about 32 -- its word and arrivals 14): ABOUT 716, 358 A SLOT,
  1.08 TIMES THE LINE. THE FOLD RING a (tile, window) of one slot of about 62: the tile 146, its iteration 35, the lay about 6 trips of 12,
  the close about 196 (the value lines 81: 16 copies of a shuffle, two address instructions and the copy, ptxas's three `LDS` twice; the
  staged rows 76; pad, rows, word and arrivals about 39): ABOUT 450 A SLOT, 1.07 TIMES THE LINE. THE GATE (1.3 times) HOLDS against the
  line restated; against the first line's 2.2 a listed token, the supply is 5.6 and 7.3.
  ITS WAVEFRONTS (section 30.4), the copies' landing counted by the global lines they read ([section 22](../../KERNEL_STANDARDS.md#s22) item 8):
  a slot's staged rows at most 32 an instruction (a sparse list's, a line a token), 4 instructions a level (bytes and scale, two halves) --
  at most 256 a slot at two levels, the read tile's 32-digit level's second chunk 64 more; a run of consecutive listed tokens reads fewer
  under the tile-major rows and head-major scales ([the rows](#rows)): 32 tokens' bytes 4 lines, their scales 1; a fold slot's value lines 16 instructions of 4 whole lines, 64; a (tile, head)'s words 32 a masked
  level; the list's places 2 loads an instruction's 32, and its stores a trip's (the owner's exception, [`carry_list.md`](carry_list.md#lay)).
  NOT MEASURED (no H100 row).
  ITS SCHEDULE: a (tile, head)'s range words are issued a head ahead, under the head before's lay and copies (about 300 to 450 instructions
  of the warp's issue), so its listing's wait is what that issue leaves of one L2 round trip; PREDICTED, the read ring's window issue-bound
  at about 2,900 of its warp's instructions a window (4 tiles), a window of a CTA 3,000 to 4,000 cycles with every other component a stub
  ([`../../lab/carry_supply.md`](../../lab/carry_supply.md)).
 ITS WARPLINE REGION (KERNEL_STANDARDS #stepped-component): the part harness's stamped row ([`../../lab/carry_supply.md`](../../lab/carry_supply.md)),
  the launch's span from every warp's entry to its exit through `measure/lab/carry_harness.cuh`, a window the span over the call's windows; its floor band,
  warpline's floor of the carry's work function at the design plan, is NOT BUILT (owed with the op's floor gate).