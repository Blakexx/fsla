# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE PLANNER ON ENVIRONMENTS THAT ARE NOT THIS MACHINE'S (`csrc/fsla/src/common/plan/planner.h`, `decode_launch.h`,
docs/specs/interface/descriptors.md): `plan_tool` is the library's own planner on device facts and a call given by hand,
with no GPU. A device in the contract's ranges plans; one outside it is refused naming the facts, as is a call outside
it; the launch function maps a call's `d_v` into its arm's; the call's stored level order is the launch's."""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from hardware import registry  # noqa: E402

TOOL = ROOT / "csrc" / "fsla" / "plan_tool"

#: the Hopper device the registry's part describes, every integer fact a point (a range at its upper end)
HOPPER = registry.device_point()


def _full(call: str, kernel: str = "decode") -> str:
    """The call with the facts it does not name given a lawful value: a call over one batch-head, 16-wide levels
    (`width_bits_k` 4) for the levels it has, stored in the declared order (`stored_level_k` k), one query head a write
    head (decode's `group`) at the device's own L2 fetch grain (decode's `l2_fetch_grain`); the prefill's call also has
    one token and a state."""
    named = dict(cell.split("=") for cell in call.split(",") if "=" in cell)
    levels = int(named.get("levels", 0))
    rest = {"batch_heads": 1,
            **({"tokens": 1, "stateful": 1} if kernel == "prefill" else {"group": 1, "l2_fetch_grain": 64}),
            **{f"width_bits_{k}": 4 if k <= levels else 0 for k in (1, 2, 3, 4)},
            **{f"stored_level_{k}": k if k <= levels else 0 for k in (1, 2, 3, 4)}}
    return ",".join([call, *(f"{k}={v}" for k, v in rest.items() if k not in named)])


def _plan(device: dict | None = None, call: str = "d_v=64,levels=2", *extra: str, kernel: str = "decode"):
    facts = {**HOPPER, **(device or {})}
    run = subprocess.run(
        [
            str(TOOL),
            "--kernel",
            kernel,
            "--device",
            ",".join(f"{k}={v}" for k, v in facts.items()),
            "--call",
            _full(call, kernel),
            *extra,
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    return run


def _lines(run) -> dict:
    assert run.returncode == 0, run.stderr
    return {line.split(": ", 1)[0]: line.split(": ", 1)[1] for line in run.stdout.splitlines()}


def test_a_device_of_other_facts_in_the_ranges_plans_with_its_own_numbers():
    for sms in (114, 120, 132):
        out = _lines(_plan({"sm_count": sms}))
        assert out["args"] == f"cc=900 threads=512 pad=0 sms={sms}"
        assert out["arm"] == "d_v=64 levels=2 group=1"


#: the registers a thread at each group (`decode_regs_per_thread`, docs/specs/kernels/decode.md#the-launch), each
#: rounded up to the ISA's grain of eight: 128 up to G 4, 255 (256 held) at G 8
HELD = {1: 128, 2: 128, 4: 128, 8: 256}


@pytest.mark.parametrize("group", sorted(HELD))
@pytest.mark.parametrize("d_v, levels", [(64, 2), (32, 4)])
def test_the_ctas_threads_are_the_whole_warps_the_register_file_holds_at_the_arms_registers(group, d_v, levels):
    out = _lines(_plan(None, f"d_v={d_v},levels={levels},group={group}"))
    threads = HOPPER["regs_per_sm"] // HELD[group] // 32 * 32
    assert out["arm"] == f"d_v={d_v} levels={levels} group={group}"
    assert out["args"] == f"cc=900 threads={threads} pad=0 sms={HOPPER['sm_count']}"
    assert threads == (256 if group == 8 else 512)


@pytest.mark.parametrize("call, widths, offsets, stored", [
    ("d_v=64,levels=1,width_bits_1=8", "256", "0", "0"),
    ("d_v=64,levels=2,width_bits_1=5,width_bits_2=4", "32,16", "0,32", "0,1"),
    ("d_v=64,levels=2,width_bits_1=5,width_bits_2=4,stored_level_1=2,stored_level_2=1", "32,16", "0,32", "1,0"),
    ("d_v=64,levels=4,width_bits_1=4,width_bits_2=5,width_bits_3=6,width_bits_4=7", "16,32,64,128", "0,16,48,112", "0,1,2,3"),
])
def test_the_launch_function_takes_each_levels_width_row_offset_and_stored_position_from_the_calls_facts(
    call, widths, offsets, stored
):
    out = _lines(_plan(None, call))
    assert out["levels"] == f"widths={widths} row_offsets={offsets} stored={stored}"


@pytest.mark.parametrize("call, named", [
    ("d_v=64,levels=2,width_bits_1=3", "width_bits_1=3 (the contract: 4..8)"),
    ("d_v=64,levels=2,width_bits_2=9", "width_bits_2=9 (the contract: 4..8)"),
    ("d_v=64,levels=2,width_bits_3=4", "width_bits_3=4 (the contract: 0)"),
    ("d_v=64,levels=2,group=3", "group=3 (the contract: "),
    ("d_v=64,levels=2,stored_level_1=3", "stored_level_1=3 (the contract: "),
])
def test_a_width_or_an_action_outside_the_contract_is_refused_naming_the_fact(call, named):
    run = _plan(None, call)
    assert run.returncode == 1 and "the call lies outside FSLA's decode contract" in run.stderr and named in run.stderr
    assert run.stdout == ""


def test_a_device_out_of_a_range_is_refused_naming_the_fact_and_its_range():
    for sms in (113, 133):
        run = _plan({"sm_count": sms})
        assert run.returncode == 1
        assert (
            f"sm_count={sms} (the contract: 114..132)" in run.stderr
            and "the device lies outside FSLA's decode contract" in run.stderr
        )


@pytest.mark.parametrize("fact, value", [
    ("cc", 800), ("regs_per_sm", 32768), ("smem_per_sm", 166912), ("smem_per_cta_optin", 166912), ("max_threads_per_sm", 1536),
])
def test_a_device_whose_point_fact_differs_is_refused_naming_it(fact, value):
    run = _plan({fact: value})
    assert run.returncode == 1 and f"{fact}={value} (the contract: {HOPPER[fact]})" in run.stderr


def test_the_model_key_names_the_device_in_a_refusal_and_is_never_the_match():
    model = "cc=900 pci=0x2330 name=NVIDIA H100 80GB HBM3"
    run = _plan({"sm_count": 100}, "d_v=64,levels=2", "--model", model)
    assert run.returncode == 1 and f"the device: {model}" in run.stderr
    assert _plan(None, "d_v=64,levels=2", "--model", "a name that matches nothing").returncode == 0


@pytest.mark.parametrize("d_v, arm, pad", [(2, 32, 30), (31, 32, 1), (32, 32, 0), (33, 64, 31), (48, 64, 16), (64, 64, 0)])
def test_the_launch_function_maps_a_value_width_to_the_arm_that_holds_it(d_v, arm, pad):
    out = _lines(_plan(None, f"d_v={d_v},levels=3"))
    assert out["arm"] == f"d_v={arm} levels=3 group=1"
    assert f"pad={pad} " in out["args"]


@pytest.mark.parametrize("call, named", [
    ("d_v=65,levels=2", "d_v=65 (the contract: 2..64)"),
    ("d_v=1,levels=2", "d_v=1 (the contract: 2..64)"),
    ("d_v=128,levels=2", "d_v=128 (the contract: 2..64)"),
    ("d_v=64,levels=5", "levels=5 (the contract: "),
])
def test_a_call_outside_the_contract_is_refused_before_any_launch_naming_the_fact(call, named):
    run = _plan(None, call)
    assert run.returncode == 1 and "the call lies outside FSLA's decode contract" in run.stderr and named in run.stderr
    assert run.stdout == ""


@pytest.mark.parametrize("call, why", [
    ("d_v=64", "the call states no value for 'levels'"),
    ("d_v=64,levels=2,decay=0", "the call names 'decay', which is no fact a decode call supplies"),
    ("d_v=64,d_v=32,levels=2", "the call supplies 'd_v' twice"),
    ("d_v=64,levels=2,warps=4", "the call names 'warps', which is no fact a decode call supplies"),
    ("d_v=64,levels=2,cc=900", "the call names 'cc', which is no fact a decode call supplies"),
    ("d_v=64,levels=2,tokens=1", "the call names 'tokens', which is no fact a decode call supplies"),
    ("d_v=64,levels=2,stateful=1", "the call names 'stateful', which is no fact a decode call supplies"),
    ("d_v=64,levels=2,read_listed_1=1", "the call names 'read_listed_1', which is no fact a decode call supplies"),
    ("d_v=64,levels=2,write_listed_1=0", "the call names 'write_listed_1', which is no fact a decode call supplies"),
    ("d_v=64,levels=2,prefill=0", "the call names 'prefill', which is no fact a decode call supplies"),
])
def test_a_call_that_misstates_its_facts_is_refused_by_name(call, why):
    run = _plan(None, call)
    assert run.returncode == 1 and why in run.stderr


def test_a_device_read_that_misstates_its_facts_is_refused_by_name():
    run = subprocess.run(
        [str(TOOL), "--kernel", "decode", "--device", "cc=900,regs_per_sm=65536", "--call", "d_v=64,levels=2"],
        capture_output=True,
        text=True,
    )
    assert run.returncode == 1 and "the device read states no value for the schema's fact" in run.stderr
    run = subprocess.run(
        [
            str(TOOL),
            "--kernel",
            "decode",
            "--device",
            ",".join(f"{k}={v}" for k, v in {**HOPPER, "d_v": 64}.items()),
            "--call",
            "d_v=64,levels=2",
        ],
        capture_output=True,
        text=True,
    )
    assert run.returncode == 1 and "the device read names 'd_v', which is no integer fact the device supplies" in run.stderr


@pytest.mark.cuda  # reads the loaded extension, which links the driver
def test_the_depth_is_one_number_the_launch_header_and_the_width_facts_agree_on():
    """Decode's depth is stated by `kDecodeMaxLevels` (the launch header, which sizes the per-level arrays of
    `DecodeArgs` and, through `decode.cuh`, the kernel's) and by the call's `width_bits_k` facts (which
    `fsla.ops.produce._decode_descriptor` reads from the planner): adding a fact without raising the constant, or the
    reverse, fails here; a call of the deepest level plans, one level deeper is outside the contract."""
    from fsla.ops._ext import extension

    constant = int(
        re.search(
            r"kDecodeMaxLevels = (\d+);", (ROOT / "csrc" / "fsla" / "src" / "common" / "plan" / "decode_launch.h").read_text()
        ).group(1)
    )
    facts = [name for name in extension().fsla_call_facts("decode").split(",") if name.startswith("width_bits_")]
    assert facts == [f"width_bits_{k}" for k in range(1, constant + 1)]
    deepest = _lines(_plan(None, f"d_v=64,levels={constant}"))
    assert deepest["levels"].startswith(f"widths={','.join(['16'] * constant)} ")
    assert _plan(None, f"d_v=64,levels={constant + 1}").returncode == 1


#: the supported B times H of a decode step (docs/specs/interface/op.md): within what its work queue of 3 B H + 2 int32
#: counters indexes
BATCH_HEADS_MAX = 536870911


def test_the_batch_heads_the_contract_states_plan_at_both_ends_and_one_beyond_either_is_refused():
    """`batch_heads` is a range of the contract: its two ends plan, the point below and the point above are refused
    naming the fact and the range."""
    for bh in (1, BATCH_HEADS_MAX):
        out = _lines(_plan(None, f"d_v=64,levels=2,batch_heads={bh}"))
        assert out["arm"] == "d_v=64 levels=2 group=1"
    for bh in (0, BATCH_HEADS_MAX + 1):
        run = _plan(None, f"d_v=64,levels=2,batch_heads={bh}")
        assert run.returncode == 1 and f"batch_heads={bh} (the contract: 1..{BATCH_HEADS_MAX})" in run.stderr
        assert run.stdout == ""


def test_the_documented_batch_heads_bound_is_the_contracts():
    """The sentence of docs/specs/interface/op.md states the bound the contract's range holds."""
    assert f"{BATCH_HEADS_MAX}" in (ROOT / "docs" / "specs" / "interface" / "op.md").read_text()


PREFILL = "d_v=64,levels=2,decay=0,tokens=4096,batch_heads=8,stateful=0"


def test_a_prefill_call_the_composition_builds_is_held_by_the_contract():
    """The composed prefill (the planning launch, the carry and the intra) builds a head of 64 channels: a call of it is
    held, its descriptor spelled."""
    run = _plan(None, PREFILL, kernel="prefill")
    assert run.returncode == 0, run.stderr
    assert run.stdout.startswith("descriptor: ") and "OWED" not in run.stderr


def test_a_prefill_call_inside_an_owed_descriptor_is_refused_naming_each_owed_kernel():
    """A value width the carry builds no share of is OWED (hardware/kernels/prefill/descriptors/owed): a call inside one
    is held by no context of its contract, and the planner says which kernels it waits on rather than that it lies
    outside the contract."""
    run = _plan(None, PREFILL.replace("d_v=64", "d_v=32"), kernel="prefill")
    assert run.returncode == 1 and run.stdout == ""
    assert "OWED descriptors ('hopper_prefill_narrow_d2" in run.stderr and "not built: carry." in run.stderr
    assert "lies outside FSLA's prefill contract" not in run.stderr


@pytest.mark.parametrize("call, named", [
    ("d_v=1,levels=2,decay=0,tokens=4096,batch_heads=8,stateful=0", "d_v=1 (the contract: "),
    ("d_v=64,levels=2,decay=0,tokens=0,batch_heads=8,stateful=0", "tokens=0 (the contract: "),
])
def test_a_prefill_call_in_no_owed_descriptor_is_outside_the_contract_naming_the_fact(call, named):
    run = _plan(None, call, kernel="prefill")
    assert run.returncode == 1 and "the call lies outside FSLA's prefill contract" in run.stderr and named in run.stderr


def _cell_prefill_calls():
    """Every call a prefill test builds: each central carry cell's prefill, as the planner's `--call` states it (the
    facts are the call's extents, its levels' widths and its kind: no weight is a fact)."""
    from measure.cells import carry_cells

    for cell in carry_cells():
        levels = cell.routing.D
        facts = [
            f"d_v={cell.dv}",
            f"levels={levels}",
            "decay=0",
            f"tokens={cell.tokens}",
            f"batch_heads={cell.H * cell.group}",
            f"stateful={int(cell.state != 'none')}",
        ]
        facts += [f"width_bits_{k}={width.bit_length() - 1}" for k, width in enumerate(cell.routing.topology, 1)]
        yield pytest.param(",".join(facts), id=cell.name)


@pytest.mark.parametrize("call", _cell_prefill_calls())
def test_every_cell_a_prefill_test_builds_is_held_or_owed_naming_the_carry_never_outside_the_contract(call):
    """THE CLASS OF FAILURE THE CPU TIER MUST SEE: a prefill test runs a cell the contract holds, or is marked
    `requires_kernel("carry")` and is a strict xfail only if the call's descriptor is refused as `KernelNotBuilt` naming
    the carry. A cell neither held nor owed would be refused as outside the contract instead (a RuntimeError), and the
    test would fail on a device. Every central carry cell is planned here against the synthetic Hopper device."""
    run = _plan(None, call, kernel="prefill")
    if call.startswith("d_v=64,"):
        assert run.returncode == 0 and run.stdout.startswith("descriptor: "), run.stderr
        return
    assert run.returncode == 1 and run.stdout == "", run.stdout
    assert "OWED descriptors" in run.stderr and "not built: carry." in run.stderr, run.stderr
    assert "lies outside FSLA's prefill contract" not in run.stderr
