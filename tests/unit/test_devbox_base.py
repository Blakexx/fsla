"""The pinned devbox_base image is every worker's action environment (fsla-devtools' pins/devbox_base_pin.json,
FSLA_DEVTOOLS the module's root; fsla_devtools.graph.worker): MODULE.bazel's `devbox_base` names the image, by the digest
and for the platform, whose shell, coreutils and C library every action runs on, on the router's workers and on
BuildBuddy (a CI runner's, through fsla-devtools' graph action), so every executor runs on one glibc. No CUDA, no GPU."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_devbox_base_is_the_action_environment_s_image():
    pin = json.loads((Path(os.environ["FSLA_DEVTOOLS"]) / "pins" / "devbox_base_pin.json").read_text())
    pull = re.search(r'oci\.pull\(\s*name = "devbox_base",(.*?)\n\)', (ROOT / "MODULE.bazel").read_text(), re.S).group(1)
    assert re.search(r'digest = "([^"]+)"', pull).group(1) == pin["digest"]
    assert re.search(r'image = "([^"]+)"', pull).group(1) == pin["image"]
    assert re.search(r'platforms = \["([^"]+)"\]', pull).group(1) == pin["platform"]
