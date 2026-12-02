"""A TEST FILE AS ONE TARGET (docs/guides/testing.md#running-it): `bazel/defs.bzl`'s `pytest_tier` over one file, depending on what the file reads
and nothing else, so an edit reruns the files that read it. A CPU test is the file's rows that launch nothing, run with no device visible; a device
test is its rows marked `cuda`, on the first platform that serves the build's architecture."""

load("//bazel:defs.bzl", "pytest_tier")
load("//bazel:flags.bzl", "BUILT_ARCHS")

#: WHAT A DEVICE TEST NEEDS of its execution platform (fsla-devtools' README.md#gpu-routing): the build's architecture (`BUILT_ARCHS`)
DEVICE_NEEDS = ["sm_%s" % arch for arch in BUILT_ARCHS]

#: fsla-devtools' shared pins (the toolkit pin tests/unit/test_cuda_toolkit_pin.py reads, the action environment's image tests/unit/test_devbox_base.py
#: holds `devbox_base` to), and the pinned toolchain's root, whose c++filt tools/kernels.py's `demangle` runs
DEVTOOLS_PINS = {
    "@fsla_devtools//pins:cuda_toolkit_pin.json": "FSLA_DEVTOOLS",
    "@fsla_devtools//pins:devbox_base_pin.json": "FSLA_DEVTOOLS",
}
HOST_TOOLCHAIN = {"@host_toolchain//:binaries": "FSLA_HOST_TOOLCHAIN"}

def cpu_test(name, data, repos = {}, **kwargs):
    """The CPU rows of `tests/unit/<name>.py`: the file and `data`, which is what it reads (its trace)."""
    pytest_tier(
        name = name,
        size = "medium",
        tests = ["tests/unit/%s.py" % name],
        marks = "not cuda",
        data = ["//tests/unit:%s.py" % name] + data,
        repos = repos,
        **kwargs
    )

def device_test(name, file, data, **kwargs):
    """The rows of `tests/unit/<file>.py` marked `cuda`, on a device: the file and `data`."""
    pytest_tier(
        name = name,
        size = "large",
        #: about three times its measured run on an H100 (11 s, 2026-11-30) with the solve's check on the producer's floor cell (its host model ~25 s on this
        #: box's CPU, unmeasured on the H100's host) or more
        timeout = "moderate",
        tests = ["tests/unit/%s.py" % file],
        marks = "cuda",
        needs = DEVICE_NEEDS,
        data = ["//tests/unit:%s.py" % file] + data,
        **kwargs
    )

def dir_device_test(name, dir, timeout = "long", **kwargs):
    """A device test file of `tests/<dir>/` (the oracle tier, the integration tier): the file, the built library and the tree, which a device
    test reads whole (its data is owed a device session's trace, as the unit tests' CPU rows' are traced here)."""
    pytest_tier(
        name = name,
        size = "large",
        timeout = timeout,
        tests = ["tests/%s/%s.py" % (dir, name)],
        needs = DEVICE_NEEDS,
        data = [
            "//tests/%s:%s.py" % (dir, name),
            "//:library",
            "//:tree",
            #: the registry reads the device parts' architecture facts from warpline's (`hardware/registry.py`'s `warpline_facts_dir`)
            "@warpline//:facts_files",
        ],
        **kwargs
    )
