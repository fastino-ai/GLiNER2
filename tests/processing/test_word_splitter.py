"""Regression and parity tests for WhitespaceTokenSplitter (including issue #178)."""

from __future__ import annotations

import re
import time

import pytest

from gliner2._native import FAST_CORE, FAST_WHITESPACE_AVAILABLE
from gliner2.processing.word_splitter import (
    WhitespaceTokenSplitter,
    _build_combining_mark_ranges,
)


def _reference_whitespace_pattern() -> re.Pattern[str]:
    combining_marks = _build_combining_mark_ranges()
    word = rf"[\w{combining_marks}\u200c\u200d]"
    return re.compile(
        rf"""(?:https?://[^\s]+|www\.[^\s]+)
        |[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{{2,}}
        |@[a-z0-9_]+
        |{word}+(?:[-_]{word}+)*
        |\S""",
        re.VERBOSE | re.IGNORECASE,
    )


EMAIL_EDGE_CASES = [
    "",
    "   \t\n\r\u00a0 ",
    "....",
    "a.a.a.",
    "user@example.com",
    "a.b+c%d-e_f@sub.domain.co.uk",
    "...user@host.com",
    "a@b.com+x@d.ef",
    "a@b.com.c@d.ef",
    "@foo.bar@baz.com",
    "a@b.123@c.com",
    "a@b.c@d.ef",
    "ab@c.d@e.fg",
    "a.b@c.d@e.fg",
    "café-a.user@example.com",
    "https://user:pass@example.com/path",
    "www.user@example.com",
    "www.a@b.com/foo",
    "a@b.com.123",
    "a@b.cdef12",
    "a@.com",
    "a@b@c.com",
    "İ.a@b.com",
    "a@İ.com",
    "a@b.İİ",
    "ſ.K@a.bc",
    "a@b.c user@example.com",
    "http://a@b.com c@d.ef",
]


@pytest.mark.parametrize("lower", [True, False])
def test_whitespace_splitter_matches_reference_regex_on_email_edge_cases(lower: bool):
    reference = _reference_whitespace_pattern()
    splitter = WhitespaceTokenSplitter()

    for text in EMAIL_EDGE_CASES:
        expected = [
            (m.group().lower() if lower else m.group(), m.start(), m.end())
            for m in reference.finditer(text)
        ]
        assert list(splitter._iter_python(text, lower=lower)) == expected

        tokens, starts, ends = splitter.split_lists(text, lower=lower)
        assert list(zip(tokens, starts, ends, strict=True)) == expected

        if FAST_WHITESPACE_AVAILABLE:
            cpp_t, cpp_s, cpp_e = FAST_CORE.split_whitespace(text, lower)
            assert list(zip(cpp_t, cpp_s, cpp_e, strict=True)) == expected


@pytest.mark.parametrize(
    "text,expected_count",
    [
        ("." * 30_000, 30_000),
        ("a." * 15_000, 30_000),
        ("a." * 15_000 + "@", 30_001),
        ("a." * 15_000 + "@b.c user@example.com", 30_004),
        ("a." * 10_000 + "@" + "b." * 10_000, 40_000),
        ("a@b.c." * 5_000, 25_000),
    ],
)
def test_whitespace_splitter_linear_time_on_adversarial_email_inputs(
    text: str, expected_count: int
):
    splitter = WhitespaceTokenSplitter()

    t0 = time.perf_counter()
    py_tokens = list(splitter._iter_python(text, lower=True))
    py_elapsed = time.perf_counter() - t0
    assert len(py_tokens) == expected_count
    assert py_elapsed < 1.0, f"Python splitter took {py_elapsed:.3f}s (expected linear time)"

    if FAST_WHITESPACE_AVAILABLE:
        t0 = time.perf_counter()
        cpp_t, cpp_s, cpp_e = FAST_CORE.split_whitespace(text, True)
        cpp_elapsed = time.perf_counter() - t0
        assert len(cpp_t) == expected_count
        assert list(zip(cpp_t, cpp_s, cpp_e, strict=True)) == py_tokens
        assert cpp_elapsed < 0.5, f"C++ splitter took {cpp_elapsed:.3f}s (expected linear time)"
