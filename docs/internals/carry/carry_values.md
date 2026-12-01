# `carry/carry_values.cuh` — the carry's value lines

Mirrors `csrc/fsla/src/carry/carry_values.cuh`: a fold slot's value lines, the step's B
([`../../architecture/hopper-carry.md`](../../architecture/hopper-carry.md#supply)), copied by the supply
([`carry_supply.md`](carry_supply.md#copies)); an experiment's own copies by token index, not the supply's `lay`, were timed alone
(`data:records/fsla/measure/lab/carry_fetch.run/20261125T053037Z-4d67ac68/output.json`, value_fetch (record `data:records/fsla/measure/lab/value_fetch.run/20261125T044026Z-f8441cd2/output.json`)).

- <a id="tile"></a>A SLOT'S VALUES ARE 64 ROWS, a token's 128-byte line each as it lies in global memory, in the rows form
  ([`../common/atoms/tensor.md`](../common/atoms/tensor.md#rows)): piece `j` of row `p` at `j ^ (p & 7)`. WHY WHOLE LINES: 16
  warps fetch a scattered line in 2.70 cycles where it lands as its 128 bytes whole, and in 16.6 where it lands as a step's
  tile (value_fetch).
- <a id="copies"></a>`copy_lines<kTwo>(rows, lines, values)`: a slot's listed lines, the first 32 and, where `kTwo` (the count past
  32), the next 32, 8 lanes a line and 4 lines an instruction (a lane a 16-byte piece). `lines` is a lane's two tokens' lines, the
  supply's rows of the list's places at the lane and 32 on (a pad past the count is place 0, a real line, so no copy is predicated).
  INSTRUCTION `m` OF A HALF copies its places `8 g + m` (`g` the lane's 8-lane group): each line its group's lane `m`'s, by a shuffle
  within the group at an immediate lane, so no source lane is held, and its row's swizzle turns the piece by `m` alone -- a lane's
  place is one base, XORed and displaced by constants. A copy: the shuffle, its source's two address instructions (`gather_wide`),
  the copy; ptxas's three never-executed `LDS` stand before a half's first copy and its last, not each (the deleted part harness's SASS:
  [`carry_supply.md`](carry_supply.md#budget)). The places' stores are the supply's; each instruction's 4 lines are 4 whole rows,
  their 8 pieces on 8 bank groups.
