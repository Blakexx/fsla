# The per-level facts (`csrc/fsla/src/common/plan/levels.h`)

`level_width_bits(d, l)` and `level_stored_at(d, k)` read a kernel's `Facts` through its `Reader` (`F::Read`), one lookup a fact for the launch
functions ([`decode_launch.md`](decode_launch.md), [`prefill_launch.md`](prefill_launch.md)); a level or position beyond the fourth reads the fourth.
`level_width_bits(d, l)` is level `l`'s (0-based) width fact, the log2 of its width.

<a id="level-stored-at"></a>`level_stored_at(d, k)` is the call's `stored_level_k` fact of storage position `k` (0-based, outermost first): the declared
level, counted from 1, that the state stores at that position (the state's level order, [`../../state.md#level-order`](../../state.md#level-order)), and 0
beyond the call's depth. Decode's launch function reads it into the arguments' `stored` ([`decode_launch.md`](decode_launch.md)).

They are templates over the facts type, each instantiated by the kernel whose launch function reads it. They live in a hand-written header of their own
because `rules.h` is the rule language and cannot include a kernel's `facts.h` (which includes it), and `Reader` is in the generated `facts.h`.

`levels.h` also holds the cards' constants and the rule that maps a card to its window: `kHopperCc` (900), `kHopperWindow` (1,024 tokens, provisional until the Hopper carry's design picks it) and `window_of_cc(cc)`, THE WINDOW OF A CARD in tokens (`kHopperWindow` at `kHopperCc`, 0 where no window is derived for the card), the one statement of it ([`prefill_launch.md`](prefill_launch.md#window)).

## <a id="rows"></a>The rows' grains

A level-side's rows are tile-major ([`docs/specs/interface/bundle.md``](../../../specs/interface/bundle.md)): `kRowTileTokens` (64) a (sequence,
head)'s tile, `kRowBlockDigits` (16) a token's block, `kRowBlockBytes` a block's 64 lines of 16 bytes -- the format's, on
every card, stated once here for every reader and writer: the producer's format (a warpgroup's 64 tokens one tile, a token's
block one line), the decode step's row address (a digit's block `kRowBlockBytes` on in its token's tile-0 line) and a step's
operand bytes (a level's width rounded up to its blocks, `segments.h`).
