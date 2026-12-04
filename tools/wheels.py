"""THE WHEELS: the graph's library of a clean commit, packaged as `fsla` (pure Python) and `fsla-cu13` (the binary
plugin).

    bazel run //:wheels                          # dist/fsla-<v>-py3-none-any.whl,
    dist/fsla_cu13-<v>-cp310-abi3-linux_x86_64.whl bazel run //tools:wheels -- --check dist     # install both into a scratch
    venv and prove what each one does alone

Wheel naming D (docs/guides/building.md#wheels): `pip install "fsla[cu13]"` installs both at one version. The binary in
`fsla-cu13` is `//:library`'s, which its gates passed, and the build's record must name this version and the toolchain
and be no iteration build. The metadata is `pyproject.toml`'s `[project]`, with the `cu13` extra
pinned to this version. Docs: docs/guides/tools/wheels.md.
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import tomllib

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_record  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TOOLCHAIN = "cu13"
PLUGIN = f"fsla_{TOOLCHAIN}"
PLUGIN_TAG = "cp310-abi3-linux_x86_64"  #: the limited API torch builds against (3.10), and the host's platform
EPOCH = (1980, 1, 1, 0, 0, 0)  #: every member's timestamp, so one commit's wheels are the same bytes
#: a package's files are its tracked files but these placeholders, which keep an empty directory in git
PLACEHOLDERS = (".gitkeep",)


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def _clean_commit() -> str:
    dirty = _git("status", "--porcelain")
    if dirty.strip():
        raise SystemExit(f"refusing: a wheel is a commit, and this tree has changes:\n{dirty}")
    return _git("rev-parse", "HEAD").strip()


def _record(path: Path) -> dict:
    scope: dict = {}
    exec(path.read_text(), scope)  # noqa: S102 -- the build's own generated record
    return scope["BUILD_CONFIG"]


def _verify(record: dict, version: str) -> None:
    """The record is this version's build under this toolchain, and no iteration build (an arm or architecture set other
    than the declared one is never a wheel), no stamped variant and no decode eight-warps build (measurements' binaries)."""
    wrong = {"version": (record["version"], version), "toolchain": (record["toolchain"], TOOLCHAIN),
             "iteration": (record["iteration"], False), "stamped": (record["stamped"], False),
             "decode_eight_warps": (record["decode_eight_warps"], False)}
    wrong = {k: v for k, v in wrong.items() if v[0] != v[1]}
    if wrong:
        raise SystemExit(f"refusing: the build's record is not a shippable {TOOLCHAIN} build of fsla {version} "
                         f"(field: recorded, required): {wrong}")


def _package(name: str) -> dict[str, bytes]:
    """A package's tracked files, its placeholders left out."""
    return {path: (ROOT / path).read_bytes() for path in _git("ls-files", "--", name).splitlines()
            if Path(path).name not in PLACEHOLDERS}


def _wheel_file(members: dict[str, bytes], dist_info: str, out: Path) -> Path:
    """`members` plus a RECORD, stored in name order with fixed timestamps."""
    rows = [[name, "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode(),
             str(len(data))] for name, data in sorted(members.items())]
    table = io.StringIO()
    csv.writer(table, lineterminator="\n").writerows([*rows, [f"{dist_info}/RECORD", "", ""]])
    members = {**members, f"{dist_info}/RECORD": table.getvalue().encode()}
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as whl:
        for name in sorted(members):
            info = zipfile.ZipInfo(name, EPOCH)
            info.external_attr = (0o755 if name.endswith(".so") else 0o644) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            whl.writestr(info, members[name])
    return out


def _wheel_meta(tag: str, purelib: bool) -> bytes:
    return (f"Wheel-Version: 1.0\nGenerator: fsla tools/wheels.py\nRoot-Is-Purelib: {str(purelib).lower()}\n"
            f"Tag: {tag}\n").encode()


#: the licence files a project's metadata names, by setuptools' patterns, in its order
LICENCE_PATTERNS = ("LICEN[CS]E*", "COPYING*", "NOTICE*", "AUTHORS*")


def _licence_files() -> list[str]:
    found: list[str] = []
    for pattern in LICENCE_PATTERNS:
        found += sorted(p.name for p in ROOT.glob(pattern) if p.is_file() and p.name not in found)
    return found


def metadata(project: dict, version: str) -> tuple[str, list[str]]:
    """`fsla`'s METADATA from `[project]` (core metadata 2.4, as setuptools writes it: the licence's text folded under
    `License`, the README its body), with its one extra, `cu13`, pinned to this version; and the licence files it
    names."""
    licences = _licence_files()
    extras = {TOOLCHAIN: [f"{PLUGIN.replace('_', '-')}=={version}"]}
    licence = (ROOT / project["license"]["file"]).read_text().replace("\n", "\n" + " " * 8)
    lines = ["Metadata-Version: 2.4", f"Name: {project['name']}", f"Version: {version}",
             f"Summary: {project['description']}", *(f"Author: {a['name']}" for a in project["authors"]),
             f"License: {licence}", f"Keywords: {','.join(project['keywords'])}",
             *(f"Classifier: {c}" for c in project["classifiers"]), f"Requires-Python: {project['requires-python']}",
             "Description-Content-Type: text/markdown", *(f"License-File: {name}" for name in licences),
             *(f"Requires-Dist: {d}" for d in project["dependencies"])]
    for extra, requirements in extras.items():
        lines += [f"Provides-Extra: {extra}", *(f'Requires-Dist: {r}; extra == "{extra}"' for r in requirements)]
    lines += ["Dynamic: license-file", "Dynamic: provides-extra", "", (ROOT / project["readme"]).read_text()]
    return "\n".join(lines), licences


def build(library: Path, record_path: Path, out: Path, version: str) -> list[Path]:
    """`fsla` takes the `fsla` package and the project's metadata; `fsla-cu13` takes the plugin package, the graph's
    library and record, and metadata of its own."""
    record = _record(record_path)
    _verify(record, version)
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    text, licence_files = metadata(project, version)

    info = f"fsla-{version}.dist-info"
    core = _package("fsla")
    core.update({f"{info}/licenses/{name}": (ROOT / name).read_bytes() for name in licence_files})
    core[f"{info}/METADATA"] = text.encode()
    core[f"{info}/WHEEL"] = _wheel_meta("py3-none-any", purelib=True)
    core[f"{info}/top_level.txt"] = b"fsla\n"

    plugin_info = f"{PLUGIN}-{version}.dist-info"
    plugin = _package(PLUGIN)
    plugin[f"{PLUGIN}/_C.abi3.so"] = library.read_bytes()
    plugin[f"{PLUGIN}/_build_config.py"] = record_path.read_bytes()
    plugin.update({f"{plugin_info}/licenses/{name}": (ROOT / name).read_bytes() for name in licence_files})
    #: the core's single-line fields that describe the plugin as well, in the core's order; `License` is not one (it
    #: holds the licence's whole text), the License-File entries name the same files
    lines = text.split("\n\n", 1)[0].splitlines()
    header = [line for line in lines if line.split(":", 1)[0] in ("Author", "Author-email", "License-File", "Classifier",
                                                                   "Requires-Python")]
    torch = next(line for line in lines if re.match(r"Requires-Dist: torch\b", line))
    plugin[f"{plugin_info}/METADATA"] = "\n".join([
        "Metadata-Version: 2.4", f"Name: fsla-{TOOLCHAIN}", f"Version: {version}",
        f"Summary: FSLA's kernels built by the {TOOLCHAIN} toolchain; "
        f"install as fsla[{TOOLCHAIN}]", *header, f"Requires-Dist: fsla=={version}", torch, ""]).encode()
    plugin[f"{plugin_info}/WHEEL"] = _wheel_meta(PLUGIN_TAG, purelib=False)
    plugin[f"{plugin_info}/top_level.txt"] = f"{PLUGIN}\n".encode()

    out.mkdir(parents=True, exist_ok=True)
    return [_wheel_file(core, info, out / f"fsla-{version}-py3-none-any.whl"),
            _wheel_file(plugin, plugin_info, out / f"{PLUGIN}-{version}-{PLUGIN_TAG}.whl")]


_PROBE = """
import fsla
from fsla.ops import _ext
try:
    _ext.extension()
    print("LOADED", _ext.extension().fsla_call_facts("decode"))
except ImportError as e:
    print("REFUSED", str(e).splitlines()[0], "|", [l.strip() for l in str(e).splitlines() if "pip install" in l])
"""


def check(wheels: Path) -> int:
    """A scratch venv over this interpreter's torch: `fsla` alone refuses a kernel naming the extra, and with
    `fsla-cu13` beside it the binary loads and names the decode kernel's call facts."""
    (core,) = wheels.glob("fsla-*-py3-none-any.whl")
    (plugin,) = wheels.glob(f"{PLUGIN}-*.whl")
    torch_site = Path(subprocess.run([sys.executable, "-c", "import torch, pathlib; print(pathlib.Path(torch.__file__)"
                                      ".parents[1])"], capture_output=True, text=True, check=True).stdout.strip())
    with tempfile.TemporaryDirectory() as tmp:
        venv = Path(tmp) / "venv"
        subprocess.run(["uv", "venv", "--python", f"{sys.version_info.major}.{sys.version_info.minor}", "--seed",
                        str(venv)], check=True, capture_output=True)
        py = str(venv / "bin" / "python")
        site = Path(subprocess.run([py, "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                                   capture_output=True, text=True, check=True).stdout.strip())
        (site / "zz_torch.pth").write_text(f"{torch_site}\n")
        verdicts = []
        for wheel in (core, plugin):
            subprocess.run([py, "-m", "pip", "install", "--no-deps", "-q", str(wheel)], check=True)
            probe = subprocess.run([py, "-c", _PROBE], cwd=tmp, capture_output=True, text=True)
            verdicts.append(probe.stdout.strip() or probe.stderr.strip()[-600:])
            print(f"{wheel.name}: {verdicts[-1]}")
    ok = verdicts[0].startswith("REFUSED") and f"fsla[{TOOLCHAIN}]" in verdicts[0] and verdicts[1].startswith("LOADED")
    print("wheels check", "OK" if ok else "FAIL")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=ROOT / "dist")
    ap.add_argument("--check", type=Path, metavar="DIR", help="check the wheels in DIR instead of building")
    ap.add_argument("--library", type=Path, help="the graph's library (`bazel run //:wheels` passes it)")
    ap.add_argument("--record", type=Path, help="the graph's build record")
    a = ap.parse_args()
    if a.check:
        return check(a.check)
    if not (a.library and a.record):
        raise SystemExit("the wheels package the graph's build: `bazel run //:wheels`")
    sha = _clean_commit()
    version = build_record.version(ROOT / "fsla" / "__init__.py")
    for wheel in build(a.library, a.record, a.out, version):
        print(f"{wheel}  ({wheel.stat().st_size / 1e6:.1f} MB)  commit {sha[:12]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
