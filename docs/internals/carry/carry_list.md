# `carry/carry_list.cuh` — the carry's listing

Mirrors `csrc/fsla/src/carry/carry_list.cuh`: the light supply's list of a (tile, window)'s live tokens
([`../../architecture/hopper-carry.md`](../../architecture/hopper-carry.md#supply)), called by the supply's ring
([`carry_supply.md`](carry_supply.md#ring)) on the AND of the tile's range words; the lab checks and times the listing alone
([`../../lab/carry_list.md`](../../lab/carry_list.md)) and in the supply ([`../../lab/carry_supply.md`](../../lab/carry_supply.md)).

WHY THIS FORM. A window's token words are a warp's lanes; the owner asked for the count inline and one form whether a side
has one masked level or several (25 November 2026: "the counts are useless anyway? We need to find a way to do the counting
inline anwyay"), and shared memory is conflict-free by construction ([`../../KERNEL_STANDARDS.md` section
30](../../KERNEL_STANDARDS.md#s30)) but for the owner's one exception, this list's stores (2026-11-26: "list as built seems
fine then right? the conflicts are minor, its not a lot of traffic, and a small portion of the window? ok, fine").

- <a id="listing"></a>`listing_of<WORDS>(word)`: the window as the warp holds it -- a lane's word, the live tokens before it
  and through it (a popcount and a running sum across the lanes, 5 shuffles), and the window's total, the last lane's,
  broadcast. `WORDS` is the window's words; it is a warp's lanes or the header does not compile.
- <a id="lay"></a>`lay(rest, rank, from, to, place, high, list)`: THE TOKENS OF RANK `from` TO `to` at a slot's places, the token
  of rank `r` at place `place + r - from`, a place 2 bytes (the token of the window, and `high`: the supply's read head). A
  slot takes a span of the listing at a time, so a lane's `rest` (its word left to lay) and `rank` (the rank of its next
  token) carry from span to span. A TRIP stores one token a lane, its lowest left; the trips are the most tokens a lane has
  in the span (a warp reduction, `__reduce_max_sync`), so no trip votes, and a lane with none left stores nothing
  (`store_shared_u16_if`). The word is held bit-reversed, its lowest token the highest bit, so a trip is the bit's place
  (`last_set`), the token as the lane's last token less it, the store at the lane's first place on by the trip, and the
  bit cleared: 12 instructions a trip in the supply's build. THE ACCESS TABLE: a trip's 32 lanes store at their ranks' places, which the data picks: two lanes
  meet on a bank where their places are 64 apart or share a word -- at worst 16 lanes a bank with every word full. NOT
  MEASURED: the store's wavefronts (the exception above). A slot's close loads the places 32
  consecutive an instruction, a lane's two ([`carry_supply.md`](carry_supply.md#copies)): conflict-free.
