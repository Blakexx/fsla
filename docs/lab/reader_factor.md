# `reader_factor`

Mirrors `measure/lab/experiments/reader_factor.cu`, an experiment of the lab
([`docs/internals/tools/lab.md`](../internals/tools/lab.md)).

Does the prefill readout's reader factor read the producer's scales head-major no slower than token-major? The owner ruled the scales' layout a free axis on 2026-11-28 (the fastest, where no consumer is slower); the producer writes them head-major `[B, H, T]` about 36 us faster than token-major `[B, T, H]` at its cell ([`write_pattern`](write_pattern.md)), and the readout (`fsla/ops/prefill.py`'s `reader_factor`) is the one built reader of a whole call's scales: each token's read levels' scales multiplied, into `[B H, T]`. Decode reads one token's scale a (sequence, head) through its tensor's strides, the same bytes in either layout at one token, and no other built kernel reads the scales (`csrc/fsla/src`).

THE FORM. The factor at the cell (B 1, T 65,536, the read side's 4 heads, two levels), a thread a (head, token), the token fastest, its levels' two scales read and their product stored: from the scales token-major (a head's tokens 16 bytes apart) and head-major (a head's tokens contiguous). Every product is checked against the host's exactly.

PREDICTION, the run to come (written 2026-11-28, before it ran; its basis: the factor reads two levels' 1 MB of scales and writes 1 MB, ~3 MB at HBM's ~3 TB/s, ~1 us, so a launch is its fixed cost (~2-3 us of launch and drain) plus that. TOKEN-MAJOR, a warp's 32 tokens of one head are 16 bytes apart, 4 useful bytes a 16 (the other heads' warps read the same sectors from L2); HEAD-MAJOR, a warp reads 128 contiguous bytes. So head-major is no slower: token-major 2.5-8 us, head-major 2-6 us, head-major over token-major 0.6-1.05. A ratio above 1.05 would say a consumer of the head-major form is slower and stop the form):

- the reader factor at the cell, the scales token-major: 2.50-8.00 us.
- the reader factor at the cell, the scales head-major: 2.00-6.00 us.
- the reader factor at the cell, the scales head-major: over token-major: 0.60-1.05 times.
