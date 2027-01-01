"""Unit tests for C++ warning and warnings-as-errors flags in setup.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


def _load_setup_module():
    setup_path = Path(__file__).resolve().parent.parent / "setup.py"
    spec = importlib.util.spec_from_file_location("gliner2_setup_under_test", setup_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ext_modules_unix_default_enables_warnings_and_werror(monkeypatch):
    setup_mod = _load_setup_module()
    monkeypatch.delenv("GLINER2_BUILD_CPP", raising=False)
    monkeypatch.delenv("GLINER2_WERROR", raising=False)
    monkeypatch.setattr(setup_mod.sys, "platform", "linux")

    exts = setup_mod._ext_modules()
    assert len(exts) == 1
    args = exts[0].extra_compile_args
    assert "-O3" in args
    assert "-std=c++17" in args
    assert "-Wall" in args
    assert "-Wextra" in args
    assert "-Wpedantic" in args
    assert "-Werror" in args


@pytest.mark.parametrize("value", ["0", "false", "no", "FALSE", " 0 "])
def test_ext_modules_unix_werror_disabled(monkeypatch, value):
    setup_mod = _load_setup_module()
    monkeypatch.delenv("GLINER2_BUILD_CPP", raising=False)
    monkeypatch.setenv("GLINER2_WERROR", value)
    monkeypatch.setattr(setup_mod.sys, "platform", "linux")

    exts = setup_mod._ext_modules()
    assert len(exts) == 1
    args = exts[0].extra_compile_args
    assert "-Wall" in args
    assert "-Wextra" in args
    assert "-Wpedantic" in args
    assert "-Werror" not in args


def test_ext_modules_windows_default_enables_warnings_and_wx(monkeypatch):
    setup_mod = _load_setup_module()
    monkeypatch.delenv("GLINER2_BUILD_CPP", raising=False)
    monkeypatch.delenv("GLINER2_WERROR", raising=False)
    monkeypatch.setattr(setup_mod.sys, "platform", "win32")

    exts = setup_mod._ext_modules()
    assert len(exts) == 1
    args = exts[0].extra_compile_args
    assert "/O2" in args
    assert "/std:c++17" in args
    assert "/W4" in args
    assert "/external:anglebrackets" in args
    assert "/external:W0" in args
    assert "/WX" in args


@pytest.mark.parametrize("value", ["0", "false", "no"])
def test_ext_modules_windows_werror_disabled(monkeypatch, value):
    setup_mod = _load_setup_module()
    monkeypatch.delenv("GLINER2_BUILD_CPP", raising=False)
    monkeypatch.setenv("GLINER2_WERROR", value)
    monkeypatch.setattr(setup_mod.sys, "platform", "win32")

    exts = setup_mod._ext_modules()
    assert len(exts) == 1
    args = exts[0].extra_compile_args
    assert "/W4" in args
    assert "/external:anglebrackets" in args
    assert "/external:W0" in args
    assert "/WX" not in args


def test_ext_modules_build_cpp_disabled(monkeypatch):
    setup_mod = _load_setup_module()
    monkeypatch.setenv("GLINER2_BUILD_CPP", "0")
    assert setup_mod._ext_modules() == []
