"""Unit tests for compiler cache launcher detection and wrapping in setup.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


def _load_setup_module():
    setup_path = Path(__file__).resolve().parent.parent / "setup.py"
    spec = importlib.util.spec_from_file_location("gliner2_setup_ccache_under_test", setup_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _clear_cache_env(monkeypatch):
    for key in ("GLINER2_NO_CCACHE", "GLINER2_CCACHE", "GLINER2_COMPILER_LAUNCHER"):
        monkeypatch.delenv(key, raising=False)


def test_detect_launcher_unix_prefers_available(monkeypatch):
    setup_mod = _load_setup_module()
    _clear_cache_env(monkeypatch)
    monkeypatch.setattr(setup_mod.sys, "platform", "linux")

    monkeypatch.setattr(
        setup_mod.shutil,
        "which",
        lambda name: "/usr/bin/ccache" if name == "ccache" else None,
    )
    assert setup_mod._detect_compiler_launcher() == "/usr/bin/ccache"

    monkeypatch.setattr(
        setup_mod.shutil,
        "which",
        lambda name: "/usr/bin/sccache" if name == "sccache" else None,
    )
    assert setup_mod._detect_compiler_launcher() == "/usr/bin/sccache"

    monkeypatch.setattr(setup_mod.shutil, "which", lambda _name: None)
    assert setup_mod._detect_compiler_launcher() is None


def test_detect_launcher_windows_only_autodetects_sccache(monkeypatch):
    setup_mod = _load_setup_module()
    _clear_cache_env(monkeypatch)
    monkeypatch.setattr(setup_mod.sys, "platform", "win32")

    seen: list[str] = []

    def fake_which(name: str):
        seen.append(name)
        return f"C:/tools/{name}.exe" if name == "ccache" else None

    monkeypatch.setattr(setup_mod.shutil, "which", fake_which)
    assert setup_mod._detect_compiler_launcher() is None
    assert seen == ["sccache"]

    monkeypatch.setattr(
        setup_mod.shutil,
        "which",
        lambda name: "C:/tools/sccache.exe" if name == "sccache" else None,
    )
    assert setup_mod._detect_compiler_launcher() == "C:/tools/sccache.exe"


@pytest.mark.parametrize(
    ("env_name", "env_val"),
    [
        ("GLINER2_NO_CCACHE", "1"),
        ("GLINER2_NO_CCACHE", "true"),
        ("GLINER2_NO_CCACHE", "yes"),
        ("GLINER2_CCACHE", "0"),
        ("GLINER2_CCACHE", "false"),
        ("GLINER2_CCACHE", "no"),
    ],
)
def test_detect_launcher_opt_out(monkeypatch, env_name, env_val):
    setup_mod = _load_setup_module()
    _clear_cache_env(monkeypatch)
    monkeypatch.setattr(setup_mod.sys, "platform", "linux")
    monkeypatch.setenv(env_name, env_val)
    monkeypatch.setenv("GLINER2_COMPILER_LAUNCHER", "/usr/bin/ccache")
    monkeypatch.setattr(setup_mod.shutil, "which", lambda name: name)

    assert setup_mod._detect_compiler_launcher() is None


def test_detect_launcher_explicit_override(monkeypatch):
    setup_mod = _load_setup_module()
    _clear_cache_env(monkeypatch)
    monkeypatch.setattr(setup_mod.sys, "platform", "win32")
    monkeypatch.setenv("GLINER2_COMPILER_LAUNCHER", "custom-cache")

    monkeypatch.setattr(
        setup_mod.shutil,
        "which",
        lambda name: "/opt/bin/custom-cache" if name == "custom-cache" else None,
    )
    assert setup_mod._detect_compiler_launcher() == "/opt/bin/custom-cache"

    # Unresolvable explicit launcher does not crash or fall back silently
    monkeypatch.setattr(setup_mod.shutil, "which", lambda _name: None)
    assert setup_mod._detect_compiler_launcher() is None


def test_build_extensions_wraps_compiler_cmds_without_double_wrapping(monkeypatch):
    setup_mod = _load_setup_module()
    _clear_cache_env(monkeypatch)
    monkeypatch.setattr(setup_mod, "_detect_compiler_launcher", lambda: "/usr/bin/ccache")

    super_called = False

    def fake_super_build_extensions(self):
        nonlocal super_called
        super_called = True

    monkeypatch.setattr(setup_mod.build_ext, "build_extensions", fake_super_build_extensions)

    cmd = setup_mod.OptionalBuildExt.__new__(setup_mod.OptionalBuildExt)
    cmd.compiler = SimpleNamespace(
        compiler=["gcc", "-O3"],
        compiler_so=["/usr/bin/ccache", "gcc", "-O3", "-fPIC"],
        compiler_cxx=["g++", "-O3"],
        compiler_so_cxx=["sccache", "g++", "-O3", "-fPIC"],
    )

    cmd.build_extensions()

    assert super_called
    assert cmd.compiler.compiler == ["/usr/bin/ccache", "gcc", "-O3"]
    assert cmd.compiler.compiler_so == ["/usr/bin/ccache", "gcc", "-O3", "-fPIC"]
    assert cmd.compiler.compiler_cxx == ["/usr/bin/ccache", "g++", "-O3"]
    assert cmd.compiler.compiler_so_cxx == ["sccache", "g++", "-O3", "-fPIC"]
