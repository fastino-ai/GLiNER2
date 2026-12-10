"""Optional C++17 native acceleration loader with transparent Python fallback.

The compiled extension ``gliner2._fast_core`` is strictly optional: if it is not
built or if the runtime Python Unicode version differs from the combining-mark
table compiled into the extension, callers transparently fall back to the pure
Python implementations with identical semantics.
"""

from __future__ import annotations

import os
import unicodedata
from typing import Any, Optional


def _load_fast_core() -> Optional[Any]:
    if os.environ.get("GLINER2_DISABLE_CPP", "").strip().lower() in ("1", "true", "yes"):
        return None
    try:
        from gliner2 import _fast_core  # type: ignore[attr-defined]
    except ImportError:
        return None
    return _fast_core


FAST_CORE: Optional[Any] = _load_fast_core()

# Whitespace word splitting relies on Unicode combining-mark tables; only use
# the C++ whitespace splitter when the compiled table matches Python's Unicode
# database version. Other C++ kernels (overlap resolution, NMS, buffer scan)
# are Unicode-version independent.
FAST_WHITESPACE_AVAILABLE: bool = (
    FAST_CORE is not None
    and getattr(FAST_CORE, "UNICODE_VERSION", None) == unicodedata.unidata_version
)
