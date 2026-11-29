# The L2 fetch grain, read and set

Mirror doc for `csrc/fsla/src/common/l2_grain.cu` (its declarations `common/l2_grain.cuh`), a runtime unit (it defines
no kernel), and its Python surface `fsla/l2_grain.py`: `fsla.set_l2_fetch_grain(bytes)` and `fsla.l2_fetch_grain()`
([`../../api.md#l2-fetch-grain`](../../api.md#l2-fetch-grain)).

`l2_fetch_grain(device)` reads the device's `cudaLimitMaxL2FetchGranularity`, the bytes its L2 fetches from memory in
a block, with that device current and the caller's restored after; `set_l2_fetch_grain(bytes, device)` sets it, and
refuses any grain but 32, 64 or 128 bytes. Both are bound as `torch.ops.fsla` ops ([`../fsla_api.md`](../fsla_api.md)).

THE LIMIT IS THE PROCESS'S, NOT A CALL'S: every kernel launched on the device after it is set fetches at that grain. So
no op sets it (Blake, 2026-11-29): `fsla.set_l2_fetch_grain` sets every visible device once, a caller's opt-in, and the
decode step reads the grain in force into its descriptor (the `l2_fetch_grain` fact), which no arm and no launch
argument reads: the step's work function prices its bytes at the fact a cell states
([`../decode/decode_floor.md`](../decode/decode_floor.md)). A read is a driver query, which touches no device memory
and is legal inside a stream's capture.
