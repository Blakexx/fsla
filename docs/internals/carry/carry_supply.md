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
- <a id="table"></a>THE LEVEL TABLE (`kTablesAt`, a ring's 4 levels, a level's entry 80 bytes on, its offsets `kScalesAt` to `kPlaceAt`):
  THE SIDE'S FACTS written once (`level_facts`, lane `l` level `l`) -- the scales plane, the rows plane's row stride, the place the level's
  bytes take in a staged row, its copy's kind (a 4-byte copy, an 8-byte one, or its count of 16-byte copies), a head's stride of its
  range words (0 where the level-side has no mask), and what a tile's facts are formed from: the rows plane, the range words of the CTA's
  first side head, a range's stride of them and the level's place in a tile's index and in the box. A TILE'S FACTS rewritten each tile
  (`level_tile`, behind a `__syncwarp` so the last tile's copies have read the entry): the tile's first digit on the level, the first byte
  the copies read (a tile of under 4 digits from the word that holds them) and the tile's range words. The 80-byte pitch (20 words) puts
  the 4 lanes' 8- and 16-byte accesses on distinct banks; every copy's read of an entry is the warp's, a broadcast.
- <a id="words"></a>A (TILE, WINDOW)'S WORDS (`tile_word`): a lane's word, the AND of the tile's range word on each masked level
  (the side's masks, a bit a level, held by the ring) from the table at the head (`gather_wide` by the head's stride on the read side)
  and the lane's word of the window, and of the call's own tokens (`tail`, a window's, held); a level with no mask is whole. The read
  side lists each read head's tokens in turn into the same slots, a reader's place its token and its head (`kPlaceHeadShift`), so the
  readout's M is its G read heads' readers together.
- <a id="ring"></a>THE RING (`supply_ring`, one per consumer kind, its slot's layout compiled): a (tile, window) at a time -- its tile's
  facts, its first head's listing, the wait for its first slot's release (both folds' empty barriers where they share the ring; a fresh
  barrier's phase before its first is complete, so a ring's first fills pass at once with no branch) -- then trips that lay what fits
  ([`carry_list.md`](carry_list.md#lay)); a full slot or the last head's end closes the slot (`close_slot`: its list padded with place 0 to
  the next 32, a lane's two tokens' rows, its copies, its word stored by lane 0, every lane's arrival as its copies land,
  `mbar_arrive_landed`, and behind its stores, `mbar_arrive`: 64 a full barrier), and a head's end lists the next head. A (tile, window)
  with no live token is one slot of none.
- <a id="copies"></a>THE COPIES, a lane a token, the slot's first 32 tokens and, past 32, its next 32 (two compiled forms, so no copy
  holds a branch on the count; a pad place is place 0, a real row, so every copy of a form is unpredicated and a pad copy lands in a row
  past the count): a fold slot's value lines ([`carry_values.md`](carry_values.md#copies), the token's row its line) and every slot's
  staged rows (`copy_staged`): A LEVEL AT A TIME, its facts the table's and its copy's kind the warp's, a branch a level -- the token's
  bytes on the tile's digits by a 4-, 8- or 16-byte copy a chunk and the row's scale by a 4-byte one. Every source is its plane's base and
  the row by its stride, one widening multiply-add (`gather_wide`): a plane may pass 2^32 bytes, a row index may not.
- <a id="registers"></a>ITS REGISTERS: BUILT AT 64 A THREAD beside the readout's 96, the readout's own compile (96 to 104 in the roles'
  lab, [`../../lab/carry_roles.md`](../../lab/carry_roles.md)) (176 / 96 / 64 fills the multiprocessor's 65,536), no
  stack frame. What fits it: a value line's source by a shuffle at an immediate lane (no source lane held: with the 8 a lane would use
  held, the ring spills 12 to 16 bytes), and the ring holding only its tile count, its side's facts in the table. THE TABLE OF [the CTA](../../architecture/hopper-carry.md#the-cta) priced the supply at 32 to 40 a thread, a list's
  bookkeeping alone: the copies are what the price left out. At 64 the cut's form builds with no stack frame and its slots' loops
  about 3% longer than at 72 (the fold ring's 637 static instructions against 617): the rest of a 64-register budget is what the
  range words' prefetch may take.
- <a id="budget"></a>ITS BUDGET. THE LINE STATED BEFORE THE FIRST CODE (KERNEL_STANDARDS sections 19, 29; a slot of 64 listed tokens, the design
  cell, warp instructions): about 140 a slot, 2.2 a listed token -- the (tile, window)'s words and listing about 25, the lay about 30, the
  value lines 16 copies at about 4, the staged rows 2 trips of about 12, the word and the arrivals about 5. THE FIRST BUILD (0790ad5d) PRICED
  FROM ITS SASS at 3.1 times it: a level's copy a token 39 instructions where about 6 were budgeted, the value lines 8 trips of 43.
  THE LINE RESTATED (section 32.2) BEFORE THE CUT, priced from the price list
  ([`../tools/budgets.md`](../tools/budgets.md#prices)), its cause the first line's: a copy is 4 issue with ptxas's three never-executed
  `LDS` and 1 to 3 for its address, which the line priced at about 3 with none, and the value lines' copies need an address each -- a read
  slot about 185 (2.9 a listed token), a fold slot about 300 (4.7). THE CUT (this build; static SASS counts of the paths the design cell
  takes, the harness's build, sm_90a): THE READ RING a (tile, window) of the cell's 2 heads of about 62 listed tokens each, 2 slots: the
  tile's facts, words, listing and waits 119, the ring's 3 iterations about 36 each, the lay about 12 trips of 12, the next head's words
  and listing 50 and a slot's wait 14, and each slot's close about 136 (its pad and rows about 30, its staged rows 92 -- level 0's 32 digits
  two 16-byte copies a token, about 60 with its scale; level 1's word about 32 -- its word and arrivals 14): about 712, 356 A SLOT, 5.7 A
  LISTED TOKEN. THE FOLD RING a (tile, window) of one slot of about 62: the tile 128,
  its iteration 35, the lay about 6 trips of 12, the close about 196 (the value lines 81: 16 copies of a shuffle, two address instructions
  and the copy, ptxas's three `LDS` twice; the staged rows 76; pad, rows, word and arrivals about 39): about 436 A SLOT, 7.0 A LISTED TOKEN. AGAINST THE RESTATED LINE: THE READ RING 1.9 TIMES, THE FOLD RING 1.45: THE GATE (1.3 times) IS NOT MET. THE
  REMAINING PRICE (section 32.2): the (tile, window)'s bookkeeping, about 120 a tile and 36 an iteration, which the line amortized over many
  slots and the cell's (tile, head)s fill about one; and the lay's trips, the most tokens a lane holds (about 5.5 of a head's 62), 12 each.
  ITS WAVEFRONTS (section 30.4), the copies' landing counted by the global lines they read ([section 22](../../KERNEL_STANDARDS.md#s22) item 8):
  a slot's staged rows 32 an instruction, 4 instructions a level (bytes and scale, two halves) -- 256 a slot at two levels, the read tile's
  32-digit level's second chunk 64 more; a fold slot's value lines 16 instructions of 4 whole lines, 64; the list's places 2 loads an
  instruction's 32, and its stores a trip's (the owner's exception, [`carry_list.md`](carry_list.md#lay)). NOT MEASURED (no H100 row).
  THE SCHEDULE'S OPEN RISK: each (tile, head)'s listing waits on its range words' round trip (no prefetch: one to four loads a lane, then
  the listing's shuffles), 8 a window on the read ring -- a latency of about 5,000 cycles a window beside its 2,850 of issue; the next
  (tile, head)'s words issued before the current one's copies is the cut that answers it (NOT BUILT).
