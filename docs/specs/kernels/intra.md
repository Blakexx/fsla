---
id: kernels/intra
spec: The intra is the within-window term, its own kernel beside the carry on two streams, in FlashAttention-3's form, adding into the carry's fp32 output plane.
applies-to:
  - "fsla/ops/intra.py"
---
## What

The causal term inside a window over the bundle: per tile pair each level's Gram accumulates exactly over its u8 digits
(<a id="exact-grams"></a>integer u8 MMAs on Hopper and B200 at the full INT8 rate; the form chosen per card where the primitive is defined), the
levels multiply in fp32, and the value product follows in bf16 against fp32 sums. The `[W x W]` matrix is never
materialized. It reads no state. Its ruled form:

- <a id="own-kernel"></a>ITS OWN KERNEL, AFTER THE PRODUCER, BESIDE THE CARRY, the two launched concurrently on two streams:
  the intra is launched after the carry, stream-style, so where the carry does not need every multiprocessor the intra
  runs at once.
- <a id="fa3"></a>FLASHATTENTION-3'S FORM: one producer warpgroup, two consumer warpgroups ping-ponging (one's arithmetic under the
  other's steps), and `P` relaid in place as the value step's register A.
- <a id="whole-width"></a>THE WHOLE VALUE WIDTH IN ONE CTA: up to 128 channels as one or two 64-channel slices, never carved across CTAs, so the
  level products are computed once; the value step's N is the call's channels rounded up to the granule of 8.
- <a id="same-plane"></a>THE SAME OUTPUT PLANE AS THE CARRY, in fp32, a read row's scale applied as the carry applies it.
- GROUPED FROM THE START: the write rows loaded once for the `G` read heads' products; tied read heads are materialized
  copies.
- THE LEVELS TILE-MAJOR, THE VALUES TOKEN-MAJOR, the values raw bf16, the den a ones column beside the values in the value
  product.
- <a id="free-axes"></a>ITS TILE SIZES, RING DEPTH AND REGISTER SPLIT are free axes, starting from FlashAttention-3's values and
  sized from the card's budget.
- A CONSTANT COST IS LAWFUL, and the masks are a suggestion: the intra reads no mask and no density for its sums.

## Why

Blake (2026-11-13): "We can start with after carry to see it's impact, if it's very cheap we can avoid explicit overlap";
"So overlap at sm level ... Ok"; (2026-11-29) "intra should basically just follow fa3, its just factorized fa3 right";
the whole value width in one CTA, "Yes"; the shared plane, "ok"; "1. suggestion"; (2026-10-15) "we can also do grouped
queue attention, there is no reason we can't, the kernel just needs to support it"; (2026-09-30) "It's ok for intra to be
a constant cost for sparse and dense, as long as it's low"; (2026-11-13) "The layout should follow the optimal access
patterns."

Blake (2026-12-02): "start it after the carry, but like in a cuda stream way, so if carry doesnt need all SMs, intra can run
immediately"; the tile sizes, ring depth and register split as free axes from FlashAttention-3's values, "ok".
