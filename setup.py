"""Optional C++17 extension build for GLiNER2.

Set ``GLINER2_BUILD_CPP=0`` to force a pure-Python install. By default,
attempts to build the optional ``gliner2._fast_core`` C++17 extension and falls
back cleanly to pure Python if a C++17 compiler is unavailable.

When available, a compiler cache launcher (``ccache`` or ``sccache``) is
automatically prepended to compiler invocations. Set ``GLINER2_COMPILER_LAUNCHER``
to override the launcher binary, or set ``GLINER2_NO_CCACHE=1`` /
``GLINER2_CCACHE=0`` to disable compiler caching.
"""

from __future__ import annotations

import os
import shutil
import sys

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

_FALSY_VALUES = ("0", "false", "no")
_TRUTHY_VALUES = ("1", "true", "yes")
_CACHE_LAUNCHERS = frozenset({"ccache", "sccache", "ccache.exe", "sccache.exe"})
_COMPILER_CMD_ATTRS = ("compiler", "compiler_so", "compiler_cxx", "compiler_so_cxx")


def _detect_compiler_launcher() -> str | None:
    if os.environ.get("GLINER2_NO_CCACHE", "").strip().lower() in _TRUTHY_VALUES:
        return None
    if os.environ.get("GLINER2_CCACHE", "1").strip().lower() in _FALSY_VALUES:
        return None

    explicit = os.environ.get("GLINER2_COMPILER_LAUNCHER", "").strip()
    if explicit:
        return shutil.which(explicit)

    candidates = ("sccache",) if sys.platform == "win32" else ("ccache", "sccache")
    for candidate in candidates:
        resolved = shutil.which(candidate)
        if resolved:
            return resolved
    return None


def _is_launcher_wrapped(cmd: list[str], launcher: str) -> bool:
    if not cmd:
        return False
    first = os.path.basename(cmd[0]).lower()
    launcher_name = os.path.basename(launcher).lower()
    return first in _CACHE_LAUNCHERS or first == launcher_name


class OptionalBuildExt(build_ext):
    """Build C++ extension when possible, falling back to pure Python."""

    def build_extensions(self):
        launcher = _detect_compiler_launcher()
        if launcher and self.compiler is not None:
            for attr in _COMPILER_CMD_ATTRS:
                cmd = getattr(self.compiler, attr, None)
                if isinstance(cmd, list) and cmd and not _is_launcher_wrapped(cmd, launcher):
                    setattr(self.compiler, attr, [launcher, *cmd])
        super().build_extensions()

    def build_extension(self, ext):
        try:
            super().build_extension(ext)
        except Exception as exc:
            print(
                f"WARNING: Could not build optional C++ extension {ext.name!r} "
                f"({exc}); falling back to pure Python.",
                file=sys.stderr,
            )


def _ext_modules():
    if os.environ.get("GLINER2_BUILD_CPP", "1").strip().lower() in _FALSY_VALUES:
        return []
    compile_args = ["/O2", "/std:c++17"] if sys.platform == "win32" else ["-O3", "-std=c++17"]
    return [
        Extension(
            "gliner2._fast_core",
            sources=["csrc/fast_core.cpp"],
            include_dirs=["csrc"],
            depends=["csrc/combining_marks.h"],
            language="c++",
            extra_compile_args=compile_args,
        )
    ]


if __name__ == "__main__":
    setup(
        ext_modules=_ext_modules(),
        cmdclass={"build_ext": OptionalBuildExt},
    )
