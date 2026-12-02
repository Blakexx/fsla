"""THE RUNTIME UNITS: the hand units under `src/common/` that define no kernel -- the card's facts and the
selection that every kernel's host side calls. The library links them. `tests/unit/test_units_list.py` holds this list to
`tools/kernels.py`'s `runtime_units`, which derives it from the source."""

RUNTIME_UNITS = [
    "src/common/arch_runtime.cu",
    "src/common/l2_grain.cu",
    "src/common/plan/environment.cu",
    "src/common/select.cu",
]

#: EVERY HAND UNIT of `src/` (the runtime's and the dispatch units, the device stamp's and the planner's), for each unit's SASS target
#: (`:<unit>_sass`); `tests/unit/test_units_list.py` holds this list to the sources
HAND_UNITS = [
    "src/carry/carry.cu",
    "src/carry_plan/carry_plan.cu",
    "src/common/arch_runtime.cu",
    "src/common/build_stamp.cu",
    "src/common/l2_grain.cu",
    "src/common/plan/environment.cu",
    "src/common/select.cu",
    "src/common/sm_clock.cu",
    "src/decode/decode.cu",
    "src/intra/intra.cu",
    "src/produce/produce.cu",
    "src/readout/readout.cu",
]
