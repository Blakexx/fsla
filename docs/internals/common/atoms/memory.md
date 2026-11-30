# `common/atoms/memory.cuh` — the loads and stores

Mirrors `csrc/fsla/src/common/atoms/memory.cuh`, a concern of the baseline operations ([`../ops.md`](../ops.md)): shared and global accesses addressed rather than indexed, plain and predicated in the instruction.

- <a id="storef32"></a>`store_f32`: a summand stored at fp32, unrounded, for a buffer whose consumer is a fan-in
  ([`reduce.md#fan-in-add`](reduce.md#fan-in-add)).

- <a id="store-shared-u16"></a>`store_shared_u16`, <a id="storesharedu32"></a>`store_shared_u32`,
  <a id="loadsharedu16"></a>`load_shared_u16`, `load_shared_f32`, <a id="store-shared-f32x2"></a>`store_shared_f32x2`,
  <a id="load-shared-v4"></a>`load_shared_v4`: shared accesses ADDRESSED rather than indexed. A swizzled or
  dynamically indexed address is not an affine function of an index, and `dst[k++]` through a typed pointer
  re-derives a widening multiply every iteration (measured: a loop of one `STS.U16` a live bit ran as `IMAD:114,
  IADD3:69` with no `STS` in its top opcodes); a 32-bit shared address advanced by the element size costs one add.
  <a id="store-shared-f32-if"></a>`store_shared_f32_if` is the fp32 store predicated in the instruction (`@p STS`):
  an `if (live) x[i] = v` inside a step compiles to a branch and a convergence barrier around the store (the den's
  result store, measured on sm_80, 2026-11-01), which the SASS gate reds. `store_shared_u16_if`, `store_shared_u32_if`, `store_shared_u64_if` and `store_shared_f32x2_if` are
  the half-word, the word and the pair the same way (the carry supply's places, `lay`).
  The pair and quad forms are aligned single accesses (`st.shared.v2.f32`, `ld.shared.v4.u32`); a quad every lane
  reads at one address is a broadcast. (`store_shared_u16`, `store_shared_u32`, `load_shared_u16`,
  `store_shared_f32x2`, `load_shared_v4` and `load_shared_f32`: no shipped caller)

<a id="load-shared-if"></a>`load_shared_u32_if`, `load_shared_u64_if` and `load_shared_f32_if` are the loads predicated
the same way (`@p LDS`, 0 where `live` is false). A read-modify-write whose store is predicated off predicates its
load too, so a dead lane reads no word a live lane of its warp writes (the carry's panel adds: a tile's rows past its
run alias its first row's slot). `load_global_u32_if(p, live, otherwise)` is the
same from global memory (`@p LDG`): where `live` is false no address is read and the word is `otherwise` -- a
value every lane holds picks whether a word is read with no branch on it.

- <a id="store-global-if"></a>`store_global_u8_if`, `store_global_u16_if`, `store_global_u32_if`, `store_global_u64_if`
  and `store_global_u128_if` are global stores of 1 to 16 bytes predicated in the instruction (`@p STG`), the address
  converted to the global window; `store_shared_u8_if` is the shared byte's (the decode step's leaf stores and its lists'
  bytes, [`../../decode/decode_kernel.md#convergence`](../../decode/decode_kernel.md#convergence)). The assembler may
  still form a branch around a predicated store whose address only the live lanes need: the address is formed
  unconditionally where it can be.

- <a id="store-matrix"></a>`store_matrix_x4(a, r0, r1, r2, r3)`: FOUR 8 BY 8 MATRICES OF 16-BIT VALUES into shared memory from an
  accumulator's layout (`stmatrix` x4, sm_90): register `i` a thread's two values of matrix `i` (row `lane / 4`, columns `2 (lane % 4)` and on), lane
  `l` the address of matrix `l / 8`'s row `l % 8`, 16 bytes; a matrix's 8 rows meet on no bank where their 16-byte pieces lie on 8 bank groups. The
  carry's fold publishes its image by it ([`../../carry/carry_fold.md`](../../carry/carry_fold.md#image)).
- <a id="store-bf16"></a>`store_bf16`: one fp32 to one bf16, rounded as `pack_bf16x2` rounds each half, for a
  transposed accumulator whose adjacent pair is adjacent in TOKEN and so in different rows of a [token][d_v] buffer.

- <a id="l2-policy"></a>`l2_evict_first()`, `l2_evict_last()`, `load_global_v4_hinted(p, policy)`: an L2 policy over a
  whole access (`createpolicy.fractional`, fraction 1) and a 16-byte load under it. MEASURED
  (H100, 2026-11-28, `data:records/fsla/measure/lab/l2_policy.run/20261128T050251Z-715035-6e09bfc4/output.json`): a read-once 1 GiB stream evict-first beside a 16 MB table evict-last
  takes a trip 1.27x faster than plain loads (the table's L2 hit rate ~48% to ~78%), at 40 MB 1.14x (~18% to ~40%):
  every SM's shared table holds about 25 MB of the 50 MB L2.
