"""EVERY PERF-CELL ROW of this package (`perf_run` in BUILD.bazel), whose trees (`<row>.perf_run_tree`: bazel/perf_run.bzl) the CPU tier carries so
`tests/unit/test_perf_run_tree.py` can lay each out as the device action does (it holds this list to BUILD.bazel's rows)."""

PERF_RUN_ROWS = ["decode_step", "decode_step_g1", "decode_step_g4", "decode_step_stalls", "decode_step_g4_stalls", "carry", "carry_stalls", "produce", "produce_stalls", "intra", "intra_stalls", "prefill", "carry_plan"]
