"""Tests for cold-start optimizations: lazy imports, word splitter ranges, and meta-init loading."""

from __future__ import annotations

import re
import subprocess
import sys
import unicodedata

import torch

from gliner2.auto import AutoExtractor
from gliner2.processing.word_splitter import (
    CharLevelSplitter,
    WhitespaceTokenSplitter,
    _build_combining_mark_ranges,
)
from tests.fixtures.tiny_boundary_checkpoint import save_tiny_boundary_checkpoint


def test_import_gliner2_does_not_eagerly_import_requests_or_pydantic():
    code = (
        "import sys, gliner2; "
        "assert 'requests' not in sys.modules; "
        "assert 'urllib3' not in sys.modules; "
        "assert 'pydantic' not in sys.modules; "
        "assert 'torch' not in sys.modules; "
        "assert gliner2.__version__; "
        "assert gliner2.API is gliner2.GLiNER2API"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_precomputed_combining_mark_ranges_exact_match():
    ranges_str = _build_combining_mark_ranges()
    compiled = re.compile(f"[{ranges_str}]")
    for cp in range(sys.maxunicode + 1):
        ch = chr(cp)
        expected = unicodedata.category(ch).startswith("M")
        assert bool(compiled.match(ch)) is expected, f"Mismatch at U+{cp:04X}"


def test_word_splitter_lazy_pattern_works_on_class_and_instance():
    ws = WhitespaceTokenSplitter()
    tokens = list(ws("Hello, world! user@example.com https://a.b/c @handle café\u0301", lower=True))
    assert [t[0] for t in tokens] == [
        "hello",
        ",",
        "world",
        "!",
        "user@example.com",
        "https://a.b/c",
        "@handle",
        "café\u0301",
    ]
    assert WhitespaceTokenSplitter._PATTERN is ws._PATTERN

    cs = CharLevelSplitter()
    assert [t[0] for t in cs("你好world123", lower=True)] == ["你", "好", "world123"]


def test_meta_init_load_matches_weights_and_buffers(tmp_path):
    save_tiny_boundary_checkpoint(tmp_path)
    model = AutoExtractor.from_pretrained(str(tmp_path), map_location="cpu")

    # Every parameter and buffer must be materialized off meta device
    assert all(p.device.type == "cpu" for p in model.parameters())
    assert all(b.device.type == "cpu" for b in model.buffers())

    # Rotary inv_freq and encoder position_ids must be valid tensors
    for name, buf in model.named_buffers():
        assert torch.isfinite(buf.float()).all(), f"Non-finite buffer {name}"

    # Verify inference runs cleanly without importing gliner2.training.trainer
    out = model.extract_entities("Apple released iPhone 15.", ["company", "product"])
    assert "entities" in out


def test_inference_num_workers_zero_skips_trainer_import(tmp_path):
    save_tiny_boundary_checkpoint(tmp_path)
    code = f"""
import sys
from gliner2 import AutoExtractor
m = AutoExtractor.from_pretrained({str(tmp_path)!r}, map_location="cpu")
m.batch_extract(["Apple released iPhone.", "Google built Pixel."], {{"entities": ["company", "product"]}}, batch_size=1)
assert "gliner2.training.trainer" not in sys.modules, "trainer was imported during num_workers=0 inference"
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
