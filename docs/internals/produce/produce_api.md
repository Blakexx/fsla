# The producer's entry (`csrc/fsla/src/produce/produce_api.cuh`)

`fsla::produce::produce_forward` is the op `produce_forward` (`csrc/fsla/fsla_api.cpp`), the producer's one launch over a
call: the host half that checks its operands, builds the plan and encodes the tensor maps, and the launch of the CTA
([`produce.md`](produce.md#launch)). Its Python face is `fsla.ops.produce.launch`
([`fsla/ops/produce.py`](../../../fsla/ops/produce.py)), which allocates every plane the call's bundle is a view of and the
tickets' workspace, zeroed once a (device, batch-write-heads, value width) and left zero by every launch.

The entry is apart from `produce.cuh` so the lab's unit, which compiles the CTA under its own launch, includes no host seam.
