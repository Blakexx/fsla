"""THE DECODE FAMILY'S ARM KEY (docs/specs/kernels/decode.md). Its arms are not listed here: they are what `decode_reach`
(`common/plan/decode_launch.h`) reaches over the contract (`hardware/`), which `arms_gen` writes as the rows file `arm_family` reads, an arm's
index its row's in canonical order. The decode step's kernel is not built: its family has no unit and an empty selection (bazel/arms.bzl's
`arm_family` with `built = False`), and the op refuses by name (`fsla.ops._ext.not_built`).
"""

DECODE_KEY = ("d_v", "levels", "group")
