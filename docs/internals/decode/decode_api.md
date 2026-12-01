# `csrc/fsla/src/decode/decode_api.cuh` — the decode path's host-facing declarations

<a id="note-l3"></a>The ONLY decode header `csrc/fsla/fsla_api.cpp` includes. It declares four symbols and carries no definitions: the build
stamp, the arm list, the launch a descriptor means and `fsla_decode_forward`. The decode path itself is documented in [`decode.md`](decode.md);
this file exists for a compilation reason, and the reason is the whole content of this doc.

---

## <a id="why-split"></a>1. Why it is split from `decode.cuh`

`fsla_api.cpp` is HOST-ONLY and is compiled by the HOST compiler, not by `nvcc`. `decode.cuh` carries the plan's device-side types and
`__device__` code a later step adds, which the host compiler cannot parse. A binding TU that included `decode.cuh` would fail to compile.

Guarding them with `#ifdef __CUDACC__` would work, and would be worse: the header would mean two different things to two compilers.
**One header per audience instead.**

## <a id="bound-surface"></a>2. The bound surface

<a id="arm-subset"></a><a id="fsladecodearms"></a>**THE ARM LIST IS DATA, AND A BUILD COMPILES THE ARMS ITS CONTRACT REACHES.** The decode
family's instantiation matrix is the product `d_v(2) x D(4) x G(4)`: 32 arms, each `[d_v, D, group]`. `fsla_decode_arms()`
returns the arms the loaded binary carries (`fsla.ops.decode.arms()`); a full build carries all 32 and an iteration build only the arms its narrowed
contract reaches ([`../../build.md#narrowed`](../../build.md#narrowed)). **A SUBSET BINARY IS NOT SHIPPABLE** and its record says so.

<a id="fsla-decode-launch"></a>**THE LAUNCH IS THE DESCRIPTOR'S.** `fsla_decode_forward` takes the descriptor's words
(`fsla.ops.descriptor.descriptor`, [`../common/plan/environment.md`](../common/plan/environment.md)), has the planner check them against the
contract and the device the call runs on, and launches what `plan::decode_launch` says ([`../common/plan/decode_launch.md`](../common/plan/decode_launch.md)):
the arm, the CTA's threads, the grid. `v` must be the arm's value width less the launch function's padding. `fsla_decode_launch(descriptor, device)`
returns that launch to Python: the arm's `d_v`, levels and group, the padding, the level widths and the stored levels.

<a id="build-stamp"></a>
<a id="fsladecodebuildstamp"></a>`fsla_decode_build_stamp()` is a DEVICE-SIDE FACT a stale `.so` at the right path cannot fake: it launches a one-thread
kernel, compiled with this translation unit, that folds the parameter block's size and the plan's warps into one `int64_t`:

    stamp = sizeof(DecodeParams) * 1000003 + DecodePlan<B>::kWarps

A path check or a hash of the sources checks what is ON DISK; this checks what the LOADED BINARY actually built from, the fact a stale extension
can silently disagree about. It is bound because a Python-side recomputation of the same quantities would be a second mirror with its own drift.

<a id="the-step"></a><a id="note-l43"></a>`fsla_decode_forward` is the single data-plane entry and launches ONE kernel. Its signature is `(read, write,
read_scale, write_scale, v, state, yacc, queue, ctas, eps, descriptor)`. Its operands are the caller's RAW `[B, 1, H, *]` views — `read`,
`write` and the raw bf16 `v` — and their scales' `[B, H, 1]` (head-major, [`docs/specs/interface/bundle.md`](../../specs/interface/bundle.md)), because the step takes no masks and has no operand plane to hand its digits through. `heads` is not an
argument: the read rows' own shape carries `H`, `v`'s carries `H_w`. The level widths, their row offsets and the stored levels come from the launch
function, so the entry takes none of them. Its argument checks are [`decode.md#launch`](decode.md#launch).

## <a id="dense-state"></a>3. `state` — the one dense plane

`state` is the dense `[B H_w, N / 16, page bytes]` uint8 plane in the state's level order, and `N` comes from the level widths of the descriptor. The
entry checks its extents (`B H_w` write heads, `N / 16` pages a head, the page's bytes for the arm's `d_v`); the state itself is constructed for the call
([`../state.md`](../state.md)).

`yacc` is `[B H, DV + 1]` fp32 and `queue` is `[3 B H_w + 2]` int32: the work queue's sums and counters, allocated once per sequence and reset by the
kernel itself ([`decode.md#queue`](decode.md#queue)).
