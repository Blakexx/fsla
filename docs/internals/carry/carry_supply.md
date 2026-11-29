# `carry/carry_supply.cuh` — the carry's supply

Mirrors `csrc/fsla/src/carry/carry_supply.cuh`: THE LIGHT SUPPLY ([`../../architecture/hopper-carry.md`](../../architecture/hopper-carry.md#supply)),
BUILT: a warp a ring, each (tile, window)'s live tokens from the planning launch's range words compacted 64 a slot, and every copy a slot's
consumer reads. Its part harness is [`../../lab/carry_supply.md`](../../lab/carry_supply.md) (written, not run).

- <a id="warps"></a>THE WARPS (`supply_role`): warp 0 fills fold ring 0 (both folds' where they share the tiles,
  [`carry_form.md`](carry_form.md#share)), warp 1 fold ring 1 (where the folds alternate them), warp 2 the readout's ring; warp 3 holds
  no ring.
- <a id="feed"></a>A SIDE'S FEED (`Feed`, `feed_of`): the side's tiling and the box's first digits, packed a byte a level, the staged
  places 16 bits a level. The side's heads, the read heads a write head and the CTA's heads are read where used (`heads_of`,
  `group_of`, `write_head`: the grid's y is the write head, z the batch).
- <a id="words"></a>A (TILE, WINDOW)'S WORDS (`tile_word`): a lane's word, the AND of the tile's range word on each masked level at
  the plan's tile on that level-side ([`../common/plan/carry_plan.md`](../common/plan/carry_plan.md#layout)) and of the call's own tokens;
  a level with no mask is whole. The read side lists each read head's tokens in turn into the same slots, a reader's place its token
  and its head (`kPlaceHeadShift`), so the readout's M is its G read heads' readers together.
- <a id="ring"></a>THE RING (`supply_ring`, one per consumer kind, its slot's layout compiled): a (tile, window) at a time -- its level
  table, its first head's listing, the wait for its first slot's release (both folds' empty barriers where they share the ring; a fresh
  barrier's phase before its first is complete, so a ring's first fills pass at once with no branch) -- then trips that lay what fits
  ([`carry_list.md`](carry_list.md#lay)); a full slot or the last head's end closes the slot (`close_slot`: its copies, its word stored
  by lane 0, every lane's arrival as its copies land, `mbar_arrive_landed`, and behind its stores, `mbar_arrive`: 64 a full barrier), and
  a head's end lists the next head. A (tile, window) with no live token is one slot of none.
- <a id="copies"></a>THE COPIES: a fold slot's value lines ([`carry_values.md`](carry_values.md#copies)) and every slot's staged rows
  (`copy_staged`): a lane a token, two a lane, a level at a time from the tile's LEVEL TABLE (`level_table`, written once a tile in shared
  memory, `kTablesAt`, by lane `l` for level `l`: the level's rows and scales of the side, the width's shift, the first byte the copies
  read -- a tile of under 4 digits from the word that holds them -- and the place its bytes take in a staged row), the bytes by a 4-, 8- or
  16-byte copy a chunk and the row's scale by a 4-byte one. Every source is a 32-bit offset from its plane (`gather_ptr`): a plane
  of 2^32 bytes or more is outside the form (the carry's op, NOT BUILT, is to refuse it).
- <a id="registers"></a>ITS REGISTERS: BUILT AT 72 A THREAD, the readout lowered to 88 (176 / 88 / 72 fills the multiprocessor's 65,536). At
  40 and at 56 the supply spilled (296 bytes at 56 with the call's facts hoisted out of its loops; with them re-read where used, an opaque
  level index, 8 to 48 bytes), and at 64 beside the readout's 96 it spilled once its tracer changed: the ring's loop state, the
  listing's carried word and rank and a level's copy are more than 64 at once. THE TABLE OF [the CTA](../../architecture/hopper-carry.md#the-cta)
  priced the supply at 32 to 40 a thread, a list's bookkeeping alone: the copies are what the price left out. The readout at 88 is its build's to
  prove (NOT BUILT).
- <a id="budget"></a>ITS BUDGET, stated before the code (KERNEL_STANDARDS sections 19, 29; a slot of 64 listed tokens, the design cell's fold
  tile 4 x 16, warp instructions): the (tile, window)'s words and listing about 25; the lay about 30 (the most tokens a lane has, 2 to 6, about
  8 a trip); the value lines 16 copies at about 4; the staged rows 2 trips of about 12 (2 levels a copy and a scale each); the word and the
  arrivals about 5 -- about 140 a slot, 2.2 a listed token. PRICED FROM ITS SASS (the part harness's build, sm_90a, static counts of the loop
  bodies): the staged rows 2 trips of about 115 (a level's trip 39 instructions beside its 16-byte copies' 14: the level table's three loads,
  the 64-bit pointers' assembly, three predicated copy sizes and the loop), the lay's trip 16, the (tile, window)'s loop about 160 beside its
  copies: about 440 a slot, 6.9 a listed token -- 3.1 TIMES ITS LINE. THE MISSED PRICE (section 32.2): a level's copy a token, budgeted at
  about 6 and built at 39. THE GATE (1.3 times) IS NOT MET; the components whose prices rest on the supply's issue (none yet built) wait on it.
