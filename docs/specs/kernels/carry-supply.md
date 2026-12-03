---
id: kernels/carry-supply
spec: A light supply of four warps holds the schedule: it ANDs the planning launch's range words a tile, compacts each (tile, window)'s live tokens, and issues every asynchronous copy; there is no gather pass.
applies-to:
  - "csrc/fsla/src/carry/carry_supply.cuh"
  - "csrc/fsla/src/carry/carry_list.cuh"
  - "csrc/fsla/src/carry/carry_values.cuh"
---
## What

A carry CTA makes everything it uses, on both sides -- its tiles' token lists, its value lines and its coefficients'
inputs -- from the bundle's planes and the planning launch's range words. THE SUPPLY does only the major loop's
bookkeeping: the range words ANDed a tile, the live tokens compacted into each (tile, window)'s list, and EVERY
ASYNCHRONOUS COPY, each step's operands landed in list order into ring slots: the value lines (the fold's B) and <a id="raw-bytes"></a>the RAW
routing bytes (both sides' A) and the write side's scales, staged once in shared memory, which the consumers' warps read and expand there.
It builds no coefficient and holds no accumulator; no expanded coefficient touches shared memory. THE CONSUMERS HOLD NO
LIST STATE: each takes its slots in order, each slot's WORD beside its copies -- its listed count (the pads' places zero
bytes), its tile's place among the ring's tiles, whether it is its tile's last slot of the window and whether it ends the
window; the readout's slot also carries its readers' token indices, 2 bytes each. A TILE WITH NO LIVE TOKEN IN A WINDOW
CLOSES NO SLOT ([execution tile](carry-execution-tile.md)): a tile's last slot is held until the ring's next slot closes
or the window ends, so its word can say it ends the window, and a window in which no tile has a live token ends in one
empty slot.

ITS VALUE LINES: a tile's live tokens' value lines of the CTA's slice, fetched by token index straight into a ring slot by
asynchronous copies, a lane a 16-byte piece (8 lanes a line at a 64-channel share, 4 at 32), in list order; a line lands
whole, a row of the slot in the order the step's swizzle reads (128-byte at 64 channels, 64-byte at 32); a token's line
is read at the caller's stride `d_v` ([true d_v](../interface/two-contracts.md#true-d-v)), and a piece past the head's
`d_v` is never copied, its zeros the slot's from the CTA's start.

THE TOKEN LIST'S STORES are the one store whose places the data picks: each lane stores a token of its mask word at the
token's rank, a trip a token of the fullest word, so at worst 16 lanes meet on a bank. Blake accepts this conflict; its
conflict-free forms cost more instructions.

## Why

Blake (2026-11-25): "if we can drop the gather that would be great. If it is actually possible to do the in cta scatter
loads for both sides it's ideal"; (2026-11-29) "Record your four design ideas as rulings", "ok"; (2026-11-26) "list as
built seems fine then right? the conflicts are minor, its not a lot of traffic, and a small portion of the window? ok,
fine".
