"""Optional C++17 extension build for GLiNER2.

Set ``GLINER2_BUILD_CPP=0`` to force a pure-Python install. By default,
attempts to build the optional ``gliner2._fast_core`` C++17 extension with
compiler warnings treated as errors (set ``GLINER2_WERROR=0`` to disable
warnings-as-errors) and falls back cleanly to pure Python if a C++17 compiler
is unavailable.
"""

from __future__ import annotations

import os
import sys

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

_FALSY_VALUES = ("0", "false", "no")


def _env_enabled(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in _FALSY_VALUES


class OptionalBuildExt(build_ext):
    """Build C++ extension when possible, falling back to pure Python."""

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
    if not _env_enabled("GLINER2_BUILD_CPP"):
        return []
    werror = _env_enabled("GLINER2_WERROR")
    if sys.platform == "win32":
        compile_args = [
            "/O2",
            "/std:c++17",
            "/W4",
            "/external:anglebrackets",
            "/external:W0",
        ]
        if werror:
            compile_args.append("/WX")
    else:
        compile_args = ["-O3", "-std=c++17", "-Wall", "-Wextra", "-Wpedantic"]
        if werror:
            compile_args.append("-Werror")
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
