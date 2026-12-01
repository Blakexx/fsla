---
id: interface/l2-fetch-grain
spec: The L2 fetch grain is the caller's opt-in, set once process-wide by `fsla.set_l2_fetch_grain`; no op ever sets it.
applies-to:
  - "fsla/l2_grain.py"
  - "csrc/fsla/src/common/l2_grain.cuh"
---
## What

```python
fsla.set_l2_fetch_grain(bytes: int) -> None      # 32, 64 or 128: every visible device, process-wide
fsla.l2_fetch_grain(device=None) -> int          # the grain in force on a device
```

The device's L2 fetches from memory in blocks of `cudaLimitMaxL2FetchGranularity` bytes (64 by default), and the limit is
process-wide: every kernel launched after it fetches at that grain. A caller opts in once; any grain but 32, 64 or 128 is
refused. Decode's step reads the grain in force into its descriptor as the `l2_fetch_grain` fact, which no arm reads: its
floor prices its bytes at that grain.

## Why

Blake (2026-11-29): no op ever sets the process-wide limit; the caller opts in.
