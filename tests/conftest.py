import inspect
import os
import pathlib
import re
import sys
from unittest.mock import patch

# Set before torch can initialize CUDA: expandable segments stop fragmentation from
# pushing RESERVED memory past the allocator cap below (the gradcheck lesson).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import pytest
import torch
from hypothesis import settings

# no `.hypothesis` example database in the tree the tests run in
settings.register_profile("fsla", database=None)
settings.load_profile("fsla")

# `measure/` on the path, so the bench PACKAGES import by their own names -- the
# repository's existing convention (`measure/bench_regression.py` inserts the same
# directory and imports `bench.cells`). What still needs it is `bench.cells` and the
# bench drivers; the planner CALIBRATION package no longer does -- it moved to
# `fsla/planner/calibration/` (post-merge, 2026-08-02) because an installed wheel has
# no `measure/` sibling and every relocated name raised `ModuleNotFoundError` there.
# The runtime still imports none of it: `fsla.planner.schedule` holds lazy call
# proxies, and the subprocess probe in `tests/unit/test_planner.py` asserts
# `import fsla` leaves `sys.modules` free of the package.
_BENCHMARKS = pathlib.Path(__file__).resolve().parents[1] / "measure"
if _BENCHMARKS.is_dir() and str(_BENCHMARKS) not in sys.path:
    sys.path.insert(0, str(_BENCHMARKS))

# `tools/` -- the repository's instruments (the dev config among them); conftest imports them like any other
# caller, not as a package.
_TOOLS = pathlib.Path(__file__).resolve().parents[1] / "tools"
if _TOOLS.is_dir() and str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))

# The GPU also drives the WSL display: a test process at the memory cap freezes the
# machine, not just the run. The cap turns an oversized run into a loud OOM instead.
if torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(0.70)

try:
    from torch.compiler import is_compiling
except ImportError:
    def is_compiling():
        return False

# The device's torch submodule (`torch.cuda`), resolved without depending on the
# fork's `fla.utils`: `fsla` supports NVIDIA CUDA only, and the ratification gate
# is what decides which CUDA devices at that.
device_torch_lib = torch.cuda

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------


def one_read_head(out: dict) -> dict:
    """A carve of ONE read head as `plan_tool --cta-carve` prints it, each read field its one head's: the tool prints a read
    field as a list, an entry a read head (`read_heads` of them)."""
    assert out["read_heads"] == 1, out["read_heads"]
    per_head = {"read_density", "read_size_bits", "read_group_bits", "read_set_leaves", "read_sets"}
    return {key: value[0] if key in per_head or key.startswith("read_leaf_") else value for key, value in out.items()}


def reference_produce(layer, x):
    """THE REFERENCE PRODUCER: ``(routes, values, masks)`` of a layer's prefill producer by the torch composition
    (`fsla.ops.produce._composition`, the fp64, host and gradient path), never the CUDA produce kernel: the values a
    ScaledBlock in the VALUES form, the masks token-packed. A test that makes operands for a kernel it tests takes them
    from here; a test of the producer calls `layer._produce`."""
    from fsla.ops.produce import _composition, _masks
    from fsla.routing import quant

    layout = layer.routing.layout(layer.group)
    routes, v, read_levels, write_levels, support = _composition(x, layer.routing, layout, layer._weights(x))
    masks = _masks(layout, read_levels, write_levels, support, B=x.shape[0], H_w=routes.write_heads)
    return routes, quant.ScaledBlock.quantize(v, quant.VALUES), masks


def _kernels_of(item) -> list[str]:
    mark = item.get_closest_marker("requires_kernel")
    return [] if mark is None else list(mark.args)


def pytest_collection_modifyitems(items):
    """`@pytest.mark.requires_kernel("carry", ...)`: the test needs kernels not built on this line, and is a STRICT XFAIL
    on the not-built refusal (`fsla.ops._ext.KernelNotBuilt`), its reason naming the kernels: the refusal is the expected
    failure, a pass is a failure (XPASS strict: the kernel is built, remove the marker), and any other exception is a
    failure (:func:`_refusal_names_the_kernel` holds the refusal to the marker's own kernels)."""
    from fsla.ops._ext import KernelNotBuilt

    for item in items:
        kernels = _kernels_of(item)
        if kernels:
            item.add_marker(pytest.mark.xfail(strict=True, raises=KernelNotBuilt,
                                              reason=f"{', '.join(kernels)} not built"))


@pytest.hookimpl(hookwrapper=True)
def pytest_pyfunc_call(pyfuncitem):
    """A refusal that names a kernel other than the marker's is not the expected one: it becomes a failure."""
    outcome = yield
    kernels = _kernels_of(pyfuncitem)
    refusal = outcome.excinfo[1] if outcome.excinfo else None
    if kernels and refusal is not None:
        from fsla.ops._ext import KernelNotBuilt

        if isinstance(refusal, KernelNotBuilt) and not any(re.search(rf"\b{re.escape(k)}\b", str(refusal)) for k in kernels):
            outcome.force_exception(AssertionError(f"the refusal names none of {kernels}: {refusal}"))


def pytest_terminal_summary(terminalreporter):
    """The strict xfails of `requires_kernel` counted by kernel: `owed (carry: a, produce: b)`."""
    owed: dict[str, int] = {}
    for report in terminalreporter.stats.get("xfailed", []):
        reason = getattr(report, "wasxfail", "")
        if reason.endswith(" not built"):
            for kernel in reason[: -len(" not built")].split(", "):
                owed[kernel] = owed.get(kernel, 0) + 1
    if owed:
        terminalreporter.write_sep("-", "owed (" + ", ".join(f"{k}: {n}" for k, n in sorted(owed.items())) + ")")


def pytest_addoption(parser):
    parser.addoption("--oracle-margins", metavar="FILE", default=None,
                     help="append each per-slot oracle comparison's margins to FILE, one JSON line apiece "
                          "(tests/oracle/tolerances.py)")


def pytest_configure(config):
    from tests.oracle import tolerances

    tolerances.MARGINS_FILE = config.getoption("--oracle-margins")


_ORIGINAL_EMPTY = torch.empty
_ORIGINAL_EMPTY_LIKE = torch.empty_like
_ORIGINAL_NEW_EMPTY = torch.Tensor.new_empty


def _is_called_from_fla():
    """Check if the call is from the `fsla` package."""
    frame = inspect.currentframe()
    try:
        # Skip the current frame and go up the call stack
        while frame:
            frame = frame.f_back
            if frame is None:
                break

            if hasattr(frame, 'f_code') and hasattr(frame.f_code, 'co_filename'):
                filename = frame.f_code.co_filename
                # Skip conftest.py frames (where the guarded functions are defined)
                if 'conftest.py' in filename:
                    continue
                # Check if this frame is from a test file
                # Look for 'tests/' or 'test_' in the file path
                if 'tests/' in filename or 'test_' in filename:
                    return False

            module = inspect.getmodule(frame)
            if module and hasattr(module, '__name__'):
                # If call is from the `fsla` package, apply guard
                if module.__name__.split('.')[0] == 'fsla':
                    return True
    finally:
        del frame
    # Default to not guarding if we can't determine
    return False


def _poison(result):
    """Fill a scratch tensor with NaN. Skip requires_grad leaves: inductor's lazy init (e.g. pad_mm)
    allocates grad-leaf scratch via torch.empty, and an in-place fill_ on a leaf-that-requires-grad
    raises — so with torch.compile defaulted on, poisoning those would break compilation, not catch a
    real uninitialized-read bug. (Those tensors are inductor's, not fla buffers.)"""
    if result.requires_grad:
        return result
    if result.is_floating_point():
        result.fill_(float('nan'))
    elif result.is_complex():
        result.fill_(complex(float('nan'), float('nan')))
    return result


def _guarded_empty(*args, **kwargs):
    """Create a tensor filled with NaN instead of uninitialized values."""
    dtype = kwargs.get('dtype') or torch.get_default_dtype()

    if not (dtype.is_floating_point or dtype.is_complex):
        return _ORIGINAL_EMPTY(*args, **kwargs)

    if is_compiling() or not _is_called_from_fla():
        return _ORIGINAL_EMPTY(*args, **kwargs)

    return _poison(_ORIGINAL_EMPTY(*args, **kwargs))


def _guarded_empty_like(input, **kwargs):
    """Create a tensor filled with NaN instead of uninitialized values."""
    if is_compiling() or not _is_called_from_fla():
        return _ORIGINAL_EMPTY_LIKE(input, **kwargs)

    if kwargs.get('dtype') is None:
        kwargs['dtype'] = input.dtype

    dtype = kwargs['dtype']
    if not (dtype.is_floating_point or dtype.is_complex):
        return _ORIGINAL_EMPTY_LIKE(input, **kwargs)

    return _poison(_ORIGINAL_EMPTY_LIKE(input, **kwargs))


def _guarded_new_empty(self, *args, **kwargs):
    """Create a tensor filled with NaN instead of uninitialized values."""
    if is_compiling() or not _is_called_from_fla():
        return _ORIGINAL_NEW_EMPTY(self, *args, **kwargs)

    if kwargs.get('dtype') is None:
        kwargs['dtype'] = self.dtype

    dtype = kwargs['dtype']
    if not (dtype.is_floating_point or dtype.is_complex):
        return _ORIGINAL_NEW_EMPTY(self, *args, **kwargs)

    return _poison(_ORIGINAL_NEW_EMPTY(self, *args, **kwargs))


#: The tiers whose tests exercise `fsla`'s tensor math directly. The unit tier is
#: host-side logic and is deliberately outside the guard. A directory named here that
#: does not exist silently disables the guard, which is what
#: `tests/integration/test_poison_guard_vacuity_probe.py` exists to catch.
_POISON_TIERS = ('tests/oracle/', 'tests/integration/')


@pytest.fixture(scope="function", autouse=True)
def poison_torch_memory(request):
    # Only apply the guard to the tiers that reach fsla's tensor math.
    path = str(request.node.fspath)
    if not any(tier in path for tier in _POISON_TIERS):
        yield
        return

    with patch('torch.empty', new=_guarded_empty), \
            patch('torch.empty_like', new=_guarded_empty_like), \
            patch('torch.Tensor.new_empty', new=_guarded_new_empty):
        yield
        if hasattr(device_torch_lib, 'synchronize'):
            device_torch_lib.synchronize()


# -----------------------------------------------------------------------------
# THE GPU LOCK -- the battery takes it itself; a caller never wraps
# `pytest` in an external `flock` again (docs/setup.md, docs/testing.md).
# -----------------------------------------------------------------------------
#
# Which tests need it: `_POISON_TIERS` above is already the tier/marker split
# this repo draws between host-side logic (`tests/unit/`) and tests that reach
# `fsla`'s CUDA kernels (`tests/oracle/`, `tests/integration/`) -- reused here
# rather than re-derived, since marker coverage alone (the `cuda` marker) is
# NOT exhaustive: only 6 of 21 files under `tests/oracle/` carry it today, the
# rest rely on the DIRECTORY being GPU work by convention. So a test takes the
# lock if its own tier is one of `_POISON_TIERS`, OR it carries the `cuda`
# marker directly (the `tests/unit/` rows that launch a kernel without living
# in a GPU tier).
#
# The lock itself is SESSION-scoped and lazily acquired: the first GPU test in
# a run pulls `_gpu_lock_held` into existence, which opens `gpu_lock()` once
# and holds it for the rest of the pytest process -- so two concurrent
# batteries on this box serialize against each other (the shared gate), and every
# GPU test after the first in ONE battery pays no repeated lock/unlock cost.
def _touches_gpu(request) -> bool:
    path = str(request.node.fspath)
    if any(tier in path for tier in _POISON_TIERS):
        return True
    return request.node.get_closest_marker("cuda") is not None


@pytest.fixture(scope="session")
def _gpu_lock_held():
    from fsla_devtools.locks.gpu import gpu_lock

    #: SHARED mode: a pytest battery is correctness
    #: work (oracle/integration/cuda-marked unit tests), not a measurement --
    #: it can share the device with another correctness run (up to
    #: `host.gpu_shared_slots` of them) rather than excluding every other
    #: GPU-touching tool, which only measured work (`compare`, `ncu`, the
    #: bench harness) needs.
    with gpu_lock(mode="shared"):
        yield


#: THE QUIET LOCK, PER PARALLEL PROCESS: an xdist worker (`PYTEST_XDIST_WORKER`,
#: never the controller) or one of a sharded tier's shards (`--bazel-shard`,
#: fsla_devtools.graph.pytest_shards) of a CPU tier (no device visible) is CPU-heavy
#: work, kept from a measurement as a build is (shared); its CPU and memory are the
#: Bazel server's to schedule and the build limit's to hold. A device tier's process
#: takes none: the GPU lock already keeps it apart, and a quiet hold taken before
#: the GPU would invert the lock order (the GPU first). A single process takes none.
@pytest.fixture(scope="session", autouse=True)
def _quiet_worker(request):
    worker = os.environ.get("PYTEST_XDIST_WORKER") or request.config.getoption("--bazel-shard", None)
    if worker is None or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        yield
        return
    from fsla_devtools.locks import host

    with host.quiet(label=f"pytest-worker:{worker}"):
        yield


@pytest.fixture(autouse=True)
def _take_gpu_lock(request):
    if _touches_gpu(request):
        request.getfixturevalue("_gpu_lock_held")
    yield


# -----------------------------------------------------------------------------
# Building a model, in one place
# -----------------------------------------------------------------------------
#
# The public surface is the reduction theorem: a feature map, and linear attention.
# Assembling one is three lines -- producers, the producer, the layer -- and every test
# that needs a model needs the same three, so they live here rather than being spelled
# out per file. A test that is ABOUT construction (validation, refusal)
# calls the real constructors directly; these are for the tests that need a model to
# have something to run.


def alternating_routing(depth):
    """THE ALTERNATING SPLIT, one ``(write, read)`` pair a level for ``build_routing``/``build_layer``: entmax on the
    write side at the even levels (read-dense) and on the read side at the odd (write-dense), so every side has a dense
    level and, from depth two, a sparse one (docs/api.md section 2.1). At depth one the one level is softmax on both
    sides."""
    from fsla import entmax, softmax

    if depth == 1:
        return [(softmax(), softmax())]
    return [(entmax(1.5), softmax()) if level % 2 == 0 else (softmax(), entmax(1.5)) for level in range(depth)]


def build_routing(*, widths=(16,), routing=None, gain=True, bias=False, gain_bias_init=None, gain_config=None):
    """One declared :class:`fsla.Routing` over ``widths``, one read head's tuple for every head; ``routing`` is one
    ``(write, read)`` pair for every level (``None``: softmax on both), or a list with one a level
    (`alternating_routing`); a read entry may be ``fsla.tied()``."""
    from fsla import Routing, softmax

    per_level = routing if isinstance(routing, list) else [routing] * len(widths)
    pairs = [(softmax(), softmax()) if pair is None else pair for pair in per_level]
    return Routing(topology=tuple(widths), write=tuple(w for w, _ in pairs), read=(tuple(r for _, r in pairs),),
                   gain=gain, bias=bias, gain_bias_init=gain_bias_init, gain_config=gain_config)


def build_layer(*, hidden_size=64, num_heads=4, d_v=32, widths=(16,), routing=None,
                decay=None, decay_rate=2.0 ** -8, gain=True,
                bias=False, layer_idx=None, **kwargs):
    """A :class:`fsla.FSLA` over :func:`build_routing`.

    ``decay`` takes ``None`` (no decay), ``'learned'`` or ``'constant'`` -- the two
    shipped decay SOURCES -- rather than a rate, because which source a model uses is
    the choice the slot exists to express. A test that needs a bundle takes it from
    the layer's producer: ``layer._produce(x)``.
    """
    from fsla import FSLA, ConstantDecay, LearnedDecay

    declared = build_routing(widths=widths, routing=routing, gain=gain, bias=bias, **kwargs)
    sources = {"learned": LearnedDecay, "constant": ConstantDecay}
    source = None if decay is None else sources[decay](
        decay_rate, widths=declared.widths, num_heads=num_heads)
    return FSLA(declared, hidden_size=hidden_size, num_heads=num_heads, d_v=d_v, decay=source,
                layer_idx=layer_idx)


# -----------------------------------------------------------------------------
# Driving the producer from bare parameter tensors
# -----------------------------------------------------------------------------
#
# The low-level producer gates in tests/oracle/test_producer.py and
# tests/integration/test_production_levels.py drive raw parameter tensors directly
# (route_W, gain_W, ... as bare leaves) rather than a module's parameters, which
# is what lets them isolate a backward-through-every-tensor gate. The producer is a
# primitive over bare tensors (`fsla.ops.produce.produce_prefill`), so `produce_routing`
# calls it with the caller's tensors: the graph reaches the caller's leaves and the
# numerics are the REAL producer's, not a second derivation of them.


def layout_of(topology, group=1):
    """The `RouterLayout` of a `Topology` at ``group`` -- exactly what a declared `Routing` lays out
    (`Routing.layout`)."""
    from fsla.routing.projection import RouterLayout

    return RouterLayout(topology=topology, group=group)


def fuse_gain_columns(route_W, gain_W):
    """`route_W` with `gain_W` as its trailing columns -- THE fused parameter's layout.

    THE GAIN'S WEIGHT IS `route_W`'s TRAILING SPAN. `gain_W` arrives in its own
    `[H, sides, hidden]` layout because that is what these gates hold; defined once here
    so a gate that needs the pre-fold gain builds the same tensor the producer runs on.
    """
    return torch.cat([route_W, gain_W.transpose(-1, -2)], dim=-1)


def raw_side_gain(x, route_W, gain_W, gain_bias, layout):
    """The producer's write gain ``[B, T, H]``, through the library's own two pieces.

    Not a second implementation: the projection is `router_logits`' gain span
    and the nonlinearity is `softplus_side_gain`, which is exactly what the producer
    composes -- what the producer does NOT expose is the gain apart from write level 0's
    scale (docs/CONSTITUTION.md#r23), which is what a gate on that fold has to see.
    """
    from fsla.routing.projection import router_logits
    from fsla.routing.side_gain import WRITE_GAIN, softplus_side_gain

    columns = gain_W.shape[1]
    _, gain_logits = router_logits(
        x, fuse_gain_columns(route_W, gain_W), layout, route_bias=None,
        projection_dtype=x.dtype, gain_columns=columns)
    if not columns:
        return torch.ones(x.shape[0], x.shape[1], gain_W.shape[0], dtype=x.dtype, device=x.device)
    biased = gain_logits + gain_bias.to(gain_logits.dtype)[None, None, :, :]
    return softplus_side_gain(biased[..., WRITE_GAIN]).to(x.dtype)


def produce_routing(x, v, route_W, route_bias, gain_W, gain_bias, topology):
    """The producer, run over bare parameter tensors -> a plain namespace.

    ``v`` sizes the value half the producer also computes (from a zero weight: these gates read the routing) and is
    the callers' input to the oracle afterwards. The return carries the levels those gates read, dequantized
    (`read_levels`/`write_levels`): as the solve produced them, the write gain in write level 0
    (docs/CONSTITUTION.md#r23).
    """
    from types import SimpleNamespace

    from fsla import Routing
    from fsla.ops.produce import ProducerWeights, hidden_contiguous, produce_prefill, projection_dtype

    H, hidden_size, _ = route_W.shape
    d_v = v.shape[-1]
    routing = Routing(topology=topology.widths, write=topology.write, read=topology.read,
                      bias=route_bias is not None, gain=bool(gain_W.shape[1]))
    bias = None if route_bias is None else torch.cat([route_bias, route_bias.new_zeros(H, gain_W.shape[1])], dim=-1)
    #: THE WEIGHTS IN THE PRODUCER'S CONTRACT FORM: the projection's dtype, and on the kernel's path (CUDA, no fp64)
    #: the hidden axis contiguous
    fused = fuse_gain_columns(route_W, gain_W).to(projection_dtype(x))
    weights = ProducerWeights(route_W=hidden_contiguous(fused) if fused.dtype is torch.bfloat16 else fused,
                              route_bias=bias, gain_bias=gain_bias,
                              v_W=torch.zeros(H * d_v, hidden_size, dtype=torch.bfloat16, device=x.device))
    routes, _values, _masks, _density = produce_prefill(x, routing, weights)
    read_levels, write_levels = routes.dequantized()
    return SimpleNamespace(read_levels=read_levels, write_levels=write_levels)
