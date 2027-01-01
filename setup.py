"""Optional C++17 extension build for GLiNER2.

Set ``GLINER2_BUILD_CPP=0`` to force a pure-Python install. By default,
attempts to build the optional ``gliner2._fast_core`` C++17 extension and falls
back cleanly to pure Python if a C++17 compiler is unavailable.
"""

from __future__ import annotations

import os
import sys

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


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
    if os.environ.get("GLINER2_BUILD_CPP", "1").strip().lower() in ("0", "false", "no"):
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


setup(
    ext_modules=_ext_modules(),
    cmdclass={"build_ext": OptionalBuildExt},
)
