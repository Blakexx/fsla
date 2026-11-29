# `carry/carry_values.cuh` — the carry's value lines

Mirrors `csrc/fsla/src/carry/carry_values.cuh`: a fold slot's value lines, the step's B
([`../../architecture/hopper-carry.md`](../../architecture/hopper-carry.md#supply)), copied by the supply
([`carry_supply.md`](carry_supply.md#copies)); the lab times the copies by token index alone
([`../../lab/carry_fetch.md`](../../lab/carry_fetch.md), [`../../lab/value_fetch.md`](../../lab/value_fetch.md)).

- <a id="tile"></a>A SLOT'S VALUES ARE 64 ROWS, a token's 128-byte line each as it lies in global memory, in the rows form
  ([`../common/atoms/tensor.md`](../common/atoms/tensor.md#rows)): piece `j` of row `p` at `j ^ (p & 7)`. WHY WHOLE LINES: 16
  warps fetch a scattered line in 2.70 cycles where it lands as its 128 bytes whole, and in 16.6 where it lands as a step's
  tile ([`../../lab/value_fetch.md`](../../lab/value_fetch.md)).
- <a id="copies"></a>`copy_lines(rows, list, values, from, stride, count)`: the slot's `count` listed lines, 8 lanes a line and 4
  lines an instruction (a lane a 16-byte piece), each copy predicated on its place's being listed; the source a 32-bit offset
  from `values` (`gather_ptr`). A copy's place in the rows form is formed at the copy: the two places a lane could hold across
  the trips cost the supply's ring a register it does not have ([`carry_supply.md`](carry_supply.md#registers)).
