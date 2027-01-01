"""Parity and edge-case tests for the optional C++17 core and fast preprocessing."""

from __future__ import annotations

import random

import numpy as np
import pytest
import torch

from gliner2._native import FAST_CORE, FAST_WHITESPACE_AVAILABLE
from gliner2.inference.candidate_decoder import finalize_spans
from gliner2.inference.overlap import resolve_overlaps
from gliner2.processing.word_splitter import CharLevelSplitter, WhitespaceTokenSplitter

SAMPLE_STRINGS = [
    "",
    "   \t\n\r\u00a0 ",
    "Apple Inc. CEO Tim Cook announced the iPhone 15 Pro Max in Cupertino on September 12, 2023.",
    "Visit https://example.com/a?b=1&c=2 or www.test.org/path or HTTP://CAPS.COM/X",
    "https:// http:// www. www.a",
    "Contact a.b+c%d-e_f@sub.domain.co.uk, ...user@host.com, a@b.c.d., a@b.com.123, a@b.cdef12, a@.com, a@b@c.com",
    "Handles: @handle @user_123 @ @123 @a-b @@foo @İ@c! @ſ_K",
    "Hyphens: foo-bar foo--bar -foo foo- foo_bar _foo_ a-b_c-d e\u0301-f\u0301",
    "Unicode: İstanbul İSTANBUL ß Straße café\u0301 👨‍👩‍👧‍👦 你好世界123abc-def",
    "See IMG Bosch-eBike-LEDRemote-ABS-BES3-MY2023.png for wiring.",
]


@pytest.mark.skipif(not FAST_WHITESPACE_AVAILABLE, reason="C++ fast_core not compiled")
@pytest.mark.parametrize("lower", [True, False])
def test_cpp_whitespace_splitter_matches_python_regex(lower):
    splitter = WhitespaceTokenSplitter()
    for text in SAMPLE_STRINGS:
        py_out = list(splitter._iter_python(text, lower=lower))
        cpp_t, cpp_s, cpp_e = FAST_CORE.split_whitespace(text, lower)
        assert list(zip(cpp_t, cpp_s, cpp_e, strict=True)) == py_out, f"Mismatch on {text!r}"


@pytest.mark.skipif(FAST_CORE is None, reason="C++ fast_core not compiled")
@pytest.mark.parametrize("lower", [True, False])
def test_cpp_char_splitter_matches_python_regex(lower):
    splitter = CharLevelSplitter()
    for text in SAMPLE_STRINGS:
        py_out = list(splitter._iter_python(text, lower=lower))
        cpp_t, cpp_s, cpp_e = FAST_CORE.split_char(text, lower)
        assert list(zip(cpp_t, cpp_s, cpp_e, strict=True)) == py_out, f"Mismatch on {text!r}"


def test_overlap_flat_predecessor_dp_and_cpp_match_reference():
    rng = random.Random(123)
    for trial in range(200):
        n = rng.randint(0, 30)
        pool = [0.0, 0.5, 0.75] if trial % 2 == 0 else None
        items = []
        for _ in range(n):
            a = rng.randint(0, 15)
            b = a + rng.randint(1, 5)
            sc = rng.choice(pool) if pool else round(rng.uniform(0.0, 1.0), 3)
            items.append((f"s_{a}_{b}", sc, a, b))

        # Reference via Python path (monkeypatching FAST_CORE=None isn't needed if we compare directly)
        res = resolve_overlaps(
            items,
            "flat",
            score=lambda x: x[1],
            start=lambda x: x[2],
            end=lambda x: x[3],
        )
        # Verify result is non-overlapping
        for i in range(len(res)):
            for j in range(i + 1, len(res)):
                assert res[i][3] <= res[j][2] or res[j][3] <= res[i][2]

        if FAST_CORE is not None:
            import gliner2.inference.overlap as ov_mod

            orig = ov_mod.FAST_CORE
            try:
                ov_mod.FAST_CORE = None
                py_res = resolve_overlaps(
                    items,
                    "flat",
                    score=lambda x: x[1],
                    start=lambda x: x[2],
                    end=lambda x: x[3],
                )
            finally:
                ov_mod.FAST_CORE = orig
            assert res == py_res


@pytest.mark.skipif(FAST_CORE is None, reason="C++ fast_core not compiled")
def test_cpp_greedy_nms_and_find_spans_2d_and_pack():
    rng = random.Random(7)
    items = [(f"t{i}", round(rng.uniform(0.5, 1.0), 2), i, i + rng.randint(1, 4)) for i in range(25)]
    import gliner2.inference.candidate_decoder as cd_mod

    cpp_out = finalize_spans(items, overlap_policy=None)
    orig = cd_mod.FAST_CORE
    try:
        cd_mod.FAST_CORE = None
        py_out = finalize_spans(items, overlap_policy=None)
    finally:
        cd_mod.FAST_CORE = orig
    assert cpp_out == py_out

    for dtype in (torch.float32, torch.float16):
        scores = torch.rand(128, 8, dtype=dtype)
        s_idx, w_idx = torch.where(scores >= 0.6)
        py_hits = [
            (int(a), int(a + b + 1), float(scores[a, b].item()))
            for a, b in zip(s_idx.tolist(), w_idx.tolist(), strict=True)
            if int(a + b + 1) <= 128
        ]
        cs, ce, csc = FAST_CORE.find_spans_2d(scores.numpy(), 0.6, 128)
        assert len(py_hits) == len(cs)
        for (ps, pe, psc), (qs, qe, qsc) in zip(py_hits, zip(cs, ce, csc, strict=True), strict=True):
            assert ps == qs and pe == qe and abs(psc - qsc) < 1e-6

    ids = np.zeros((3, 5), dtype=np.int64)
    mask = np.zeros((3, 5), dtype=np.bool_)
    FAST_CORE.pack_int64_2d([[10, 20], [30, 40, 50, 60], [70]], ids, mask)
    assert ids.tolist() == [[10, 20, 0, 0, 0], [30, 40, 50, 60, 0], [70, 0, 0, 0, 0]]
    assert mask.tolist() == [
        [True, True, False, False, False],
        [True, True, True, True, False],
        [True, False, False, False, False],
    ]
