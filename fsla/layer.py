# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The FSLA layer: the declared routing, its weights, the producer and the op.

    FSLA(Routing(topology=(...), write=(...), read=(...)), hidden_size=..., num_heads=..., d_v=..., decay=..., layer_idx=...)

The routing is DECLARED (:class:`~fsla.routing.producer.Routing`): data the producer reads. The layer owns every weight the
declaration implies -- the packed routing projection, its bias, the write gain's bias, ``v_proj`` and ``o_proj`` -- and one
producer call (:func:`fsla.ops.produce.produce_prefill`) turns a stretch of tokens into the bundle the op takes. ``num_heads``
are the WRITE heads, the state's owners; ``group`` (``G``) query heads read each, ``num_heads * group`` in all, read head ``g``
of a write head reading by the routing's ``g``-th read tuple (or by its one tuple). ``d_v`` is the per-head value width, which
is the LAYER's: it sizes ``v_proj`` and ``o_proj``, and the routing carries no value geometry at all. ``decay`` is a decay
SOURCE (:mod:`fsla.routing.decay`), the slot that decides where the recurrence's forgetting rates come from. Everything else
the layer used to take was either one of those facts spelled out flat, or a launch decision the op makes.

**Continuation is a container the layer owns** (:class:`LayerContinuation`). It drops
``value_conv``/``route_conv`` and the conv-ring half of the old ``(state, conv_rings)``
pair -- they were never reviewed as a mechanism and are
not paper-1 scope. What is left of the pair is one field, ``state``, and the container
exists anyway rather than collapsing back to a bare :class:`~fsla._state.FSLAState`:
future layer-level recurrences become fields on this container, never on the op's, and
the membership rule (docs/specs/state/format.md §7) needs a place to land them.

**Execution backends: two arms, and the choice is STRUCTURAL.** ``'prefill'`` is the
prefill arm through :func:`fsla.prefill` (the planning launch, the carry and the intra): a call its kernels do not
build yet is refused by name (:class:`~fsla.ops._ext.KernelNotBuilt`); ``'decode'`` is the
``T = 1`` sibling kernel, which bypasses selection architecturally (at one token
there is no tile to choose, no split, a statistics population of one) and carries
its own envelope -- BC-blind and general in the topology, so it is never gated on
the prefill matrix.

**THE BUILT ENVELOPE IS THE WHOLE SURFACE** (docs/specs/interface/op.md). Everything outside it
raises: training mode and any grad-bearing call (the backward arrives with the native
backward), a CPU device, decay, a jagged topology, ``d_v != 64``, an unbuilt
``(D, B)``. The layer's own clause is ``self.training``, which
has no meaning for a free function -- reentrant checkpointing runs its first pass under
``torch.no_grad()`` with ``module.training`` still ``True``, and that pass must refuse
too rather than produce a forward no backward can follow.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from fsla._inference_copy import InferenceCopy, reads_copy
from fsla._state import DenseState, dense_state
from fsla.engine.decode_step import decode_step
from fsla.engine.facts.call import refuse_backward
from fsla.interface import (
    BackwardNotImplemented,
    prefill,
    requires_backward,
)
from fsla.ops.prefill import op_value_width
from fsla.ops.produce import (
    ProducerWeights,
    produce_decode,
    produce_prefill,
    projection_dtype,
)
from fsla.routing.decay import validate_decay_source
from fsla.routing.producer import Routing, _init_packed_router
from fsla.routing.side_gain import init_side_gain_bias
from fsla.routing.types import LeafMassDecay
from fsla.segmentation import (
    DEFAULT_SEGMENTS,
    HeadBlock,
    SegmentContext,
    SegmentHandle,
    SegmentPlan,
    SegmentPolicy,
    segment_plan,
)

if TYPE_CHECKING:
    from fsla._state import FSLAState

__all__ = ["FSLA", "LayerContinuation"]


def _value_rows(heads: int, d_v: int, width: int):
    """The value projection's rows as the producer reads them: each head's ``d_v`` rows and ``width - d_v`` zero rows after
    them, so the producer's one GEMM writes each head's values at ``width`` with exact zero channels past ``d_v`` -- in
    the same pass, no copy of the values (the weight itself where ``width`` is ``d_v``)."""
    def rows(W: torch.Tensor) -> torch.Tensor:
        if width == d_v:
            return W
        per_head = W.reshape(heads, d_v, W.shape[-1])
        return nn.functional.pad(per_head, (0, 0, 0, width - d_v)).reshape(heads * width, W.shape[-1])
    return rows


def _output_columns(heads: int, d_v: int, width: int):
    """The output projection's weight as the layer reads it: each read head's ``d_v`` columns and ``width - d_v`` zero
    columns after them, so the op's ``y`` (``width`` a head) is the GEMM's operand as it stands -- no copy of ``y``, and the
    zero columns meet the zero channels (the weight itself where ``width`` is ``d_v``)."""
    def columns(W: torch.Tensor) -> torch.Tensor:
        if width == d_v:
            return W
        per_head = W.reshape(W.shape[0], heads, d_v)
        return nn.functional.pad(per_head, (0, width - d_v)).reshape(W.shape[0], heads * width)
    return columns


@dataclass(frozen=True)
class LayerContinuation:
    """The LAYER's own recurrence bundle -- everything ``FSLA.forward`` needs handed
    back to continue a sequence, and nothing the op already owns.

    ``state`` is the op's state (:class:`~fsla._state.FSLAState`) or ``None``
    for a fresh sequence. It is the only field today; a future layer-level recurrence
    is a field on THIS container, never on the op's state, per the membership rule
    (docs/specs/state/format.md §7): an object holds exactly the recurrences its own
    level introduced.
    """

    state: FSLAState | None = None


def _unpack_continuation(continuation):
    """The op's state out of the pair a forward returns, or ``None``.

    A bare :class:`~fsla.FSLAState` and the retired ``(state, conv_rings)`` tuple are
    both refused by name rather than adopted: :class:`LayerContinuation` is the
    contract in both directions, so accepting a lookalike would make it silently
    optional to carry.
    """
    if continuation is None:
        return None
    if not isinstance(continuation, LayerContinuation):
        raise TypeError(
            "FSLA.forward's `continuation` is a LayerContinuation -- the container a "
            f"previous forward returned -- got {type(continuation).__name__}. A bare "
            "fsla.dense_state() is the OP's half: pass LayerContinuation(state=layer.new_state(batch, device)) "
            "for a fresh sequence, and hand back what forward returned for a "
            "continuation. The old (state, conv_rings) tuple is retired.")
    return continuation.state


class FSLA(nn.Module):
    """Factored sparse linear attention.

    Args:
        routing: the declared routing (:class:`~fsla.routing.producer.Routing`): the
            topology, its activations, the write gain and the projection bias. Data the layer compiles
            into its producer; the weights it implies are the layer's.
        hidden_size / num_heads: the source stream's width and the write heads (the state's, the values' and the
            decay's heads).
        d_v: per-head value width, any from 1. It sizes ``v_proj`` and ``o_proj``; the default is the width the chunk
            matrix is built at. The op takes a whole number of 8-channel pieces, so the producer writes the values at
            ``d_v`` rounded up to 8 (``op_d_v``: zero channels from zero rows of the value projection, in the same pass)
            and ``o_proj``'s weight is read padded per head with zero columns to ``op_d_v``, so the op's ``y`` feeds it as it
            stands; the layer's state is the op's, at ``op_d_v``.
        decay: a decay source (:mod:`fsla.routing.decay`), or ``None`` for a
            non-decaying recurrence. Validated against the topology at construction.
        layer_idx: index into the recurrent cache.
        segments: a :class:`~fsla.SegmentPolicy` (the most tokens and write heads a step may hold; :func:`fsla.max_tokens`
            makes one), a segment handle (:func:`fsla.max_memory`, or any function from a
            :class:`~fsla.segmentation.SegmentContext` to a policy or ``None``), or ``None`` (one prefill is one op call).
            The default is 64 windows a step of every head, ``SegmentPolicy(max_tokens=65_536)``. The layer's, not the op's:
            the plan of a call is made once (:func:`fsla.segment_plan`), and the layer loops over its head blocks and, in
            each, its token steps, carrying the block's state (docs/specs/interface/segments.md).
    """

    def __init__(
        self,
        routing: Routing,
        *,
        hidden_size: int,
        num_heads: int,
        d_v: int = 64,
        decay=None,
        layer_idx: int | None = None,
        segments: SegmentPolicy | SegmentHandle | None = DEFAULT_SEGMENTS,
    ) -> None:
        super().__init__()
        if not isinstance(routing, Routing):
            raise TypeError(
                "FSLA's first argument is the declared routing, a fsla.Routing -- got "
                f"{type(routing).__name__}. The routing is data the layer compiles into its producer; a "
                "callable feature map is not taken (docs/specs/interface/bundle.md).")
        if type(d_v) is not int or d_v < 1:
            raise ValueError(f"d_v must be a positive exact int, got {d_v!r}")
        if segments is not None and type(segments) is not SegmentPolicy and not callable(segments):
            raise TypeError(
                f"segments is a fsla.SegmentPolicy, a segment handle (fsla.max_memory, a function of the call's context "
                f"returning a policy or None), or None; got {type(segments).__name__}"
            )
        for name, value in (("hidden_size", hidden_size), ("num_heads", num_heads)):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive exact int, got {value!r}")
        columns = routing.columns()
        if decay is not None:
            validate_decay_source(decay, routing.topology, num_heads)

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.group = routing.topology.G
        self.d_v = d_v
        #: THE OP'S VALUE WIDTH: d_v rounded up to the op's 8-channel piece
        #: (docs/specs/interface/two-contracts.md#unaligned-edge)
        self.op_d_v = op_value_width(d_v)
        self.routing = routing
        self.decay = decay
        self.layer_idx = layer_idx
        self.segments = segments

        #: ONE ROUTING PARAMETER a write head, and the write gain's columns are its trailing span: the gain is a function
        #: of the same stream as the routing logits, so its column is one more column of the same GEMM.
        self.route_W = nn.Parameter(torch.empty(num_heads, columns, hidden_size))
        _init_packed_router(self.route_W)
        #: ONE BIAS A COLUMN: `route_bias` the routing columns' alone, `gain_bias` the gain columns' only bias
        if routing.bias:
            self.route_bias = nn.Parameter(torch.zeros(num_heads, columns - routing.gain_columns))
        else:
            self.register_parameter("route_bias", None)
        gain_bias = 0.0 if routing.gain_bias_init is None else init_side_gain_bias(routing.gain_bias_init)
        self.gain_bias = nn.Parameter(torch.full((num_heads, routing.gain_columns), gain_bias))
        self.value_dim = num_heads * d_v
        self.v_proj = nn.Linear(hidden_size, self.value_dim, bias=False)
        self.o_proj = nn.Linear(self.query_heads * d_v, hidden_size, bias=False)
        #: the weights' copies for a step no gradient flows through (fsla/_inference_copy.py).
        self._route_copy = InferenceCopy()
        #: the value projection's rows as the producer reads them, each head's padded with zero rows to `op_d_v`
        self._value_rows = _value_rows(num_heads, d_v, self.op_d_v)
        self._v_copy = InferenceCopy(self._value_rows)
        #: the output projection's columns as the layer reads them, each read head's padded with zero columns to `op_d_v`
        self._output_columns = _output_columns(self.query_heads, d_v, self.op_d_v)
        self._o_copy = InferenceCopy(self._output_columns)

        #: Which kernel the last forward took. A plain attribute, not a buffer:
        #: diagnostic state must not enter a state_dict and must not be cast by
        #: `_apply`. It is PUBLISHED for the measurement guards -- a benchmark process
        #: cannot spy on the call it is timing, and wall-clock cannot tell two arms
        #: apart.
        self.last_execution_backend: str | None = None

    # --- accessors ----------------------------------------------------------

    @property
    def topology(self):
        """The routing topology, the declaration's."""
        return self.routing.topology

    @property
    def head_v_dim(self) -> int:
        return self.d_v

    @property
    def query_heads(self) -> int:
        """The read side's heads, ``num_heads * group``: query head ``w * G + g`` is read head ``g`` of write head ``w``."""
        return self.num_heads * self.group

    def new_state(self, batch: int, device) -> DenseState:
        """A zeroed state for ``batch`` sequences of this layer (:func:`fsla.dense_state` over its routing, write heads
        and value width): only a convenience over the constructor."""
        return dense_state(self.routing, batch=batch, write_heads=self.num_heads, d_v=self.op_d_v, device=device)

    def validate_decode_envelope(self, *operation_inputs) -> None:
        """THE DECODE ARM'S OWN CLAUSE: it is forward-only and has no node.

        The gated decode step is a bare extension call with no autograd node on it, so a
        grad-bearing continuation step would return a tensor whose graph is severed
        and say nothing -- the layer-dispatch autograd gap, on the one path that
        still has it. Training mode alone is enough: reentrant checkpointing runs its
        first pass under `no_grad` with `training` still True, and a decode step
        taken there must refuse too.
        """
        if self.training:
            raise BackwardNotImplemented(
                "the FSLA DECODE arm is forward-only and this layer is in TRAINING "
                "mode. Single-token continuation has no reverse pass -- the two-pass "
                "backward is the chunk arm's -- so call `.eval()` for inference, or "
                "take the prefill arm.")
        if requires_backward(*[t for t in operation_inputs if t is not None]):
            raise BackwardNotImplemented(
                "a FSLA DECODE step carrying a gradient: the single-token arm is "
                "forward-only and has no autograd node, so this would sever the "
                "graph silently. Run under torch.no_grad(), or freeze the operands.")

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        continuation: LayerContinuation | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, LayerContinuation]:
        """``(y, LayerContinuation)`` -- ALWAYS the container. CONTINUATION IS LAYERED.

        ``continuation`` is ``None`` (a stateless call) or the container a previous
        forward returned. The op's state lives on it as ``.state``; a bare
        :class:`~fsla.FSLAState` or the retired ``(state, conv_rings)`` tuple is
        refused by name (docs/specs/interface/continuation.md).
        """
        if attention_mask is not None and attention_mask.dim() != 2:
            raise ValueError(
                "attention_mask must be a [batch, seq_len] 0-1 padding matrix; "
                "[batch, seq_len, seq_len] masks are not supported.")
        for key in kwargs:
            # READ WHAT YOU SUPPORT, RAISE ON THE REST. A swallowed keyword is a knob
            # that silently does nothing, which is how a caller comes to believe a model
            # was configured a way it never was.
            raise TypeError(
                f"FSLA.forward got an unsupported keyword {key!r}. Variable-length packing "
                "(`cu_seqlens`) and attention-probability outputs are not implemented; FSLA "
                "has no attention matrix to return.")

        state = _unpack_continuation(continuation)
        x = hidden_states
        B, L, _ = x.shape
        H = self.query_heads
        decay = None if self.decay is None else self.decay()
        #: one token against a state is a decode step: the state is constructed zeroed, so a step from a fresh one
        #: is the sequence's first token, the same recurrence the prefill computes
        if L == 1 and state is not None:
            projected = self._step(x, state)
            self.last_execution_backend = "decode"
            return projected, LayerContinuation(state=state)

        out, state = self._prefill(x, state, decay)
        self.last_execution_backend = "prefill"
        return self._project(out.reshape(B, L, H * self.op_d_v), x.dtype), LayerContinuation(state=state)

    def _step(self, x: torch.Tensor, state) -> torch.Tensor:
        """ONE DECODED TOKEN WITH NO HOST READ INSIDE: the decoded token (`_decode`) and the output projection,
        ``x [B, 1, hidden]`` to the projected ``[B, 1, hidden]`` -- CUDA-graph capturable: the step builds its
        descriptor on every call (memoized process-wide: no device read after the first).
        """
        out = self._decode(x, state)
        return self._project(out.reshape(x.shape[0], 1, self.query_heads * self.op_d_v), x.dtype)

    def _decode(self, x: torch.Tensor, state) -> torch.Tensor:
        """The decoded token before the output projection: the producer's launch and the decode step, the state
        advanced in place; the op's ``y [B, 1, H, op_d_v]``."""
        decay = None if self.decay is None else self.decay()
        routes, values = produce_decode(x, self.routing, self._weights(x))
        #: decode's envelope is its own -- general in the topology -- so it is never asked the PREFILL matrix's questions.
        self.validate_decode_envelope(values, *routes.tensors(), *(() if decay is None else decay.dials))
        out, _state = decode_step(routes, values, state, decay=decay)
        return out

    def _project(self, out: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """The output projection, bf16 operands, in the caller's dtype: ``out`` is the op's ``y`` at ``op_d_v`` a head,
        read as it stands against the weight's zero-padded columns (``_output_columns``)."""
        W = self.o_proj.weight
        W = self._o_copy(W, torch.bfloat16) if reads_copy(W) else self._output_columns(W.to(torch.bfloat16))
        return nn.functional.linear(out.to(torch.bfloat16), W).to(dtype)

    def _produce(self, x: torch.Tensor, weights: ProducerWeights | None = None):
        """One stretch of tokens into the format: ``(routes, values, masks, density)``, from one producer call over the heads
        ``weights`` hold (every head's, the layer's own, where left out), the masks in the prefill's layout and their density.
        The forward's one producer path: each step calls it with its head block's weights."""
        return produce_prefill(x, self.routing, self._weights(x) if weights is None else weights)

    def _weights(self, x: torch.Tensor) -> ProducerWeights:
        """The layer's weights as the producer reads them: the reused copies when no gradient flows."""
        dtype = projection_dtype(x)
        route_W = self._route_copy(self.route_W, dtype) if reads_copy(self.route_W) else self.route_W.to(dtype)
        v_W = self.v_proj.weight
        v_W = self._v_copy(v_W, torch.bfloat16) if reads_copy(v_W) else self._value_rows(v_W.to(torch.bfloat16))
        return ProducerWeights(route_W=route_W, route_bias=self.route_bias, gain_bias=self.gain_bias, v_W=v_W)

    @staticmethod
    def _bf16(W: torch.Tensor, copy: InferenceCopy) -> torch.Tensor:
        """A projection weight in bf16: the reused copy when no gradient flows, else the cast in the graph."""
        return copy(W, torch.bfloat16) if reads_copy(W) else W.to(torch.bfloat16)

    def _prefill(self, x: torch.Tensor, state, decay):
        """THE PREFILL (docs/specs/interface/segments.md). A call the plan does not cut is one op call: the producer's one call
        and :func:`fsla.prefill`, which builds its own descriptor and workspace. Else the plan is made once
        (:func:`fsla.segment_plan`), and for each head block, for each token range, the step projects only that block's heads
        over that stretch of tokens, runs the op on it and writes the output's block, carrying the block's state to its next
        step, so the projections are bounded with the op. Stateless: a block that spans steps carries a fresh state of its own
        and nothing is handed back. Stateful, over more than one block: each block runs on a view of the caller's state's rows,
        so its update lands in the caller's plane in place."""
        plan = self._segment_plan(x)
        weights = self._weights(x)
        blocks = plan.blocks()
        if len(blocks) == 1 and plan.steps == 1:
            y, state = self._prefill_step(x, weights, state, decay)
            return y, state
        G = self.group
        out = torch.empty(plan.batch, plan.length, plan.heads * G, self.op_d_v, dtype=torch.float32, device=x.device)
        for block in blocks:
            #: a block's write heads, and the query heads reading them: G consecutive a write head
            sequences, heads = slice(*block.batch), slice(block.heads[0] * G, block.heads[1] * G)
            carried = state if len(blocks) == 1 or state is None else state._view(block.batch, block.heads)
            if carried is None and plan.steps > 1:
                carried = dense_state(self.routing, batch=block.batch[1] - block.batch[0],
                                      write_heads=block.heads[1] - block.heads[0], d_v=self.op_d_v, device=x.device)
            block_weights, block_decay = self._block_weights(weights, block), self._block_decay(decay, block)
            for start, end in plan.bounds():
                y, carried = self._prefill_step(x[sequences, start:end], block_weights, carried, block_decay)
                out[sequences, start:end, heads] = y
        return out, state

    def _prefill_step(self, x: torch.Tensor, weights: ProducerWeights, state, decay):
        """One step: one stretch of tokens through the producer, over the heads ``weights`` hold, and the op."""
        routes, values, masks, density = self._produce(x, weights)
        refuse_backward(
            routes, values, decay
        )  #: the gradient clause speaks before the descriptor's, so a training call is told why
        return prefill(routes, values, masks, density, state=state, decay=decay)

    def _block_weights(self, weights: ProducerWeights, block: HeadBlock) -> ProducerWeights:
        """The weights of a head block's write heads: each per-head weight's rows of those heads, ``v_W``'s ``op_d_v`` rows a
        head. A write head's ``route_W`` slice holds its read heads' columns too, so its query heads come with it."""
        first, last = block.heads
        if (first, last) == (0, self.num_heads):
            return weights
        heads = slice(first, last)
        return ProducerWeights(route_W=weights.route_W[heads],
                               route_bias=None if weights.route_bias is None else weights.route_bias[heads],
                               gain_bias=weights.gain_bias[heads],
                               v_W=weights.v_W[first * self.op_d_v:last * self.op_d_v])

    def _block_decay(self, decay, block: HeadBlock):
        """The decay dials of a head block's write heads."""
        first, last = block.heads
        if decay is None or (first, last) == (0, self.num_heads):
            return decay
        return LeafMassDecay(dials=tuple(dial[first:last] for dial in decay.dials))

    def _segment_context(self, x: torch.Tensor) -> SegmentContext:
        """What a handle is told of this call: the levels' digits, each side's maskable levels (a read level any read head of
        which can make zeros), the batch, the write and query heads a sequence, the value width and the device."""
        topology = self.routing.topology
        masked = tuple(sum(1 << level for level in range(topology.D) if topology.can_zero(side, level))
                       for side in ("read", "write"))
        #: the ALIGNED widths: a step's bytes are its data's (docs/specs/state/format.md#two-topologies)
        return SegmentContext(widths=tuple(self.routing.topology.padded_widths), masked=masked, batch=x.shape[0],
                              write_heads=self.num_heads, query_heads=self.query_heads, value_width=self.op_d_v,
                              device=x.device)

    def _segment_plan(self, x: torch.Tensor) -> SegmentPlan:
        """The plan of this call: one op call with no segments, or where a handle returns no policy; else the plan under the
        policy, or under the policy the handle returns for the call's context."""
        batch, length = x.shape[0], x.shape[1]
        policy = self.segments
        if policy is not None and type(policy) is not SegmentPolicy:
            policy = policy(self._segment_context(x))
            if policy is not None and type(policy) is not SegmentPolicy:
                raise TypeError(f"a segment handle returns a fsla.SegmentPolicy or None, got {type(policy).__name__}")
        if policy is None:
            return SegmentPlan.whole(length, batch, self.num_heads)
        return segment_plan(length, policy, batch=batch, heads=self.num_heads, device=x.device)

    # --- state accounting (zoology's Hybrid.state_size reads these) ----------

    def get_stats(self):
        cols = self.head_v_dim + 1  # the mass column is unconditional
        return {
            "d_v": self.head_v_dim,
            "n_heads": self.num_heads,
            "num_chunks": self.topology.N,
            "state_floats": self.num_heads * self.topology.N * cols,
        }

    def state_size(self, sequence_length: int = None, **kwargs) -> int:
        return self.get_stats()["state_floats"]
