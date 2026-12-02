"""`fsla` loads its kernels from the binary plugin at exactly its own version, and refuses otherwise by naming the extra.

No GPU: the plugin's modules are planted, so what is tested is the loader's decision (`fsla.ops._ext._load`), never the
binary.
"""
from __future__ import annotations

import types

import pytest

from fsla import __version__
from fsla.ops import _ext


def _plant(monkeypatch, record_version=None, library_error=None):
    """`importlib.import_module` as a machine with this plugin: no record when `record_version` is None."""
    def import_module(name):
        if name == f"{_ext.PLUGIN}._build_config":
            if record_version is None:
                raise ImportError(f"No module named {_ext.PLUGIN!r}")
            return types.SimpleNamespace(BUILD_CONFIG={"version": record_version})
        if name == f"{_ext.PLUGIN}._C":
            if library_error:
                raise ImportError(library_error)
            return types.SimpleNamespace(loaded=True)
        raise AssertionError(f"the loader imported {name}")
    monkeypatch.setattr(_ext.importlib, "import_module", import_module)


def test_a_plugin_at_this_version_loads(monkeypatch):
    _plant(monkeypatch, record_version=__version__)
    module, why = _ext._load()
    assert module.loaded and why is None


def test_no_plugin_is_named(monkeypatch):
    _plant(monkeypatch)
    module, why = _ext._load()
    assert module is None and f"no `{_ext.PLUGIN}` binary plugin is installed" in why


def test_another_version_never_loads_its_library(monkeypatch):
    _plant(monkeypatch, record_version="0.0.0", library_error="the library must not be reached")
    module, why = _ext._load()
    assert module is None and "0.0.0" in why and __version__ in why


def test_the_refusal_names_the_extra_at_this_version():
    message = _ext._MISSING.format(why="no plugin", extra=_ext.EXTRA, version=__version__)
    assert f'pip install "fsla[{_ext.EXTRA}]=={__version__}"' in message
    with pytest.raises(ImportError):
        raise ImportError(message)


def test_importing_fsla_loads_no_extension_until_a_kernel_is_called():
    """The pure-Python parts import and run with no binary: `import fsla` leaves the plugin's modules unimported, and the first
    `extension()` call (a kernel's) is what loads them."""
    import subprocess
    import sys
    from pathlib import Path

    probe = ("import sys, fsla; assert not [m for m in sys.modules if m.startswith('fsla_cu13')], 'loaded at import'; "
             "from fsla.ops import _ext; assert _ext._loaded.cache_info().currsize == 0; _ext.is_available(); "
             "assert _ext._loaded.cache_info().currsize == 1")
    root = Path(__file__).resolve().parents[2]
    done = subprocess.run([sys.executable, "-c", probe], cwd=root, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
