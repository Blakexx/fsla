---
id: semantics/recurrence
spec: The family computes a gated linear-attention recurrence over a factored sparse leaf space, defined by the fp64 oracle.
applies-to:
  - "fsla/ops/naive.py"
  - "fsla/ops/prefill.py"
  - "fsla/ops/decode.py"
---
## What

Once the routing is materialized it is textbook gated linear attention: one state row a leaf, a diagonal gate, a
rank-one deposit, a linear readout. `fsla/ops/naive.py`'s `naive_fsla`, in fp64, is written as exactly that and is the
executable specification; every kernel is an optimization of it, never a second definition.

Symbols: `B` batch, `H` read (query) heads, `H_w` write heads, `G = H / H_w`, `T` tokens, `D` routing levels, `B_l` the
width of level `l`, `N = prod_l B_l` leaves, `d_v` the value width, `W` the window in tokens. Per token `t` and leaf `n`:

    W[t,n] = prod_l k[t,l,d_l(n)]          R[t,n] = prod_l q[t,l,d_l(n)]
    keep[t,n] = (1 - rate[n]) ^ c[t,n]                       the diagonal gate
    S[t,n,:]  = keep[t,n] S[t-1,n,:] + W[t,n] v~[t,:]        the rank-one deposit
    r[t,:]    = sum_n R[t,n] S[t,n,:]                         the readout, read after write
    y[t,:]    = r[t, 0:d_v] / (r[t, d_v] + eps)               the ratio

`d_l(n)` is leaf `n`'s digit at level `l`; `v~` is the value row with a column of ones, so the denominator is the same
recurrence run on ones -- one state, one readout, `d_v + 1` logical columns. `rate` is the per-leaf decay built from per-level
dials and `c` the leaf's share of the token's write ([decay](../interface/decay.md)). There is no query, key or feature map
apart from the routing: the routing is the addressing.

A call's tokens are cut into fixed windows of `W`, global to every unit of work. The carry computes each window's readout
against the state as of the window's start and then folds the window's writes; the pairs inside one window are the
intra's. `inter(W) + intra(W)` is `W`-invariant and equals the oracle, the identity that licenses two kernels.

## Why

The oracle is the truth: the fp64 oracle and the kernel-against-oracle test are the project's two most important
artifacts, protected and written plainly (Blake, 2026-08-04).
