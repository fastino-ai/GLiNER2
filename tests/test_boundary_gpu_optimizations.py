"""Tests for BoundaryExtractor GPU optimizations and explicit-span batching."""

from __future__ import annotations

import math

import pytest
import torch

from gliner2 import AttributeGroup
from gliner2.configuration import BoundaryHeadSettings
from gliner2.models.boundary.indexing import gather_rows
from gliner2.models.boundary.model import BoundaryHead
from gliner2.models.boundary.pool import DocumentCandidatePool
from tests.fixtures.tiny_boundary_checkpoint import build_tiny_boundary_model


def _make_shared_head(
    hidden: int = 32,
    boundary_dim: int = 16,
    pair_dim: int = 16,
    *,
    pool_size: int = 32,
    candidate_attention_layers: int = 0,
    query_attention_layers: int = 0,
    enable_span_content: bool = True,
    build_candidate_states: bool = True,
) -> BoundaryHead:
    settings = BoundaryHeadSettings(
        boundary_dim=boundary_dim,
        pair_dim=pair_dim,
        candidate_pool="shared",
        pool_boundary_top_k=8,
        pool_size=pool_size,
        min_pool_per_query=4,
        candidate_attention_layers=candidate_attention_layers,
        candidate_attention_heads=4,
        query_attention_layers=query_attention_layers,
        enable_span_content=enable_span_content,
        content_dim=8,
        dropout=0.0,
    )
    head = BoundaryHead(
        hidden,
        settings,
        query_dim=hidden,
        build_candidate_states=build_candidate_states,
    )
    head.eval()
    return head


def test_document_candidate_pool_bmm_matches_dense_gather():
    torch.manual_seed(0)
    b, n, d, q = 3, 18, 16, 4
    pool = DocumentCandidatePool(
        d, pool_boundary_top_k=8, pool_size=24, min_pool_per_query=4
    ).eval()
    boundary_states = torch.randn(b, n, d)
    boundary_mask = torch.ones(b, n, dtype=torch.bool)
    boundary_mask[1, 14:] = False
    query_mask = torch.ones(b, q, dtype=torch.bool)
    query_mask[2, 3] = False
    start_logits = torch.randn(b, q, n)
    end_logits = torch.randn(b, q, n)

    pooled = pool(boundary_states, boundary_mask, query_mask, start_logits, end_logits)

    # Verify compat_logits against direct per-pair dot product
    start_all = pool.start_projection(boundary_states)
    end_all = pool.end_projection(boundary_states)
    gs = gather_rows(start_all, pooled.indices[..., 0])
    ge = gather_rows(end_all, pooled.indices[..., 1])
    expected_compat = torch.where(
        pooled.mask,
        (gs * ge).sum(-1) / math.sqrt(d),
        torch.zeros_like(pooled.compat_logits),
    )
    torch.testing.assert_close(pooled.compat_logits, expected_compat, atol=1e-5, rtol=1e-5)


def test_shared_explicit_spans_direct_matches_pool_builder():
    torch.manual_seed(7)
    b, seq_len, h, q = 2, 12, 32, 3
    head = _make_shared_head(hidden=h, pool_size=32, enable_span_content=True)
    text_states = torch.randn(b, seq_len, h)
    text_mask = torch.ones(b, seq_len, dtype=torch.bool)
    text_mask[1, 9:] = False
    query_states = torch.randn(b, q, h)
    query_mask = torch.ones(b, q, dtype=torch.bool)

    def reference_score(indices, valid_mask=None):
        # Force the fallback pool-builder path by temporarily adding a dummy layer flag
        orig_layers = head.shared_pool_scorer.candidate_layers
        try:
            # Score using the fallback pool builder directly
            text_lengths = text_mask.sum(dim=1).long()
            starts, ends = indices[..., 0], indices[..., 1]
            legal = (
                (starts >= 0)
                & (ends > starts)
                & (ends <= text_lengths.view(b, 1, 1))
                & query_mask[:, :indices.shape[1]].unsqueeze(-1)
            )
            if valid_mask is not None:
                legal = legal & valid_mask
            enc = head.boundary_encoder(text_states, text_mask)
            marg = head.boundary_query_head(
                enc.states, enc.mask, text_states, text_mask,
                query_states[:, :indices.shape[1]], query_mask[:, :indices.shape[1]],
            )
            pooled = head.shared_pool_builder(
                enc.states, enc.mask, query_mask[:, :indices.shape[1]],
                marg.start_logits, marg.end_logits,
                gold_pairs=indices, gold_mask=legal, gold_injection_prob=1.0,
            )
            logits, _ = head.shared_pool_scorer(
                enc.states, query_states[:, :indices.shape[1]], query_mask[:, :indices.shape[1]],
                pooled, marg.start_logits, marg.end_logits,
                marg.inside_prefix if head.use_inside_evidence else None,
                text_lengths, text_states, text_mask,
                inside_prefix_mean=marg.inside_prefix_mean,
            )
            match = (
                (indices.unsqueeze(3) == pooled.indices[:, None, None]).all(-1)
                & pooled.mask[:, None, None]
            )
            pos = match.long().argmax(-1)
            return logits.transpose(1, 2).gather(2, pos).masked_fill(~legal, -1e4)
        finally:
            head.shared_pool_scorer.candidate_layers = orig_layers

    with torch.no_grad():
        # Case 1: Q == 1 (choice fields)
        idx_q1 = torch.tensor([
            [[[0, 1], [1, 2], [2, 3], [0, 0]]],
            [[[0, 1], [2, 4], [5, 7], [0, 0]]],
        ])
        mask_q1 = torch.tensor([[[True, True, True, False]], [[True, True, True, False]]])
        fast_q1 = head.score_explicit_spans(
            text_states, text_mask, query_states[:, :1], query_mask[:, :1], idx_q1, mask_q1
        )
        ref_q1 = reference_score(idx_q1, mask_q1)
        torch.testing.assert_close(fast_q1, ref_q1, atol=1e-4, rtol=1e-4)

        # Case 2: Q > 1, expanded spans (stride(1) == 0, entity attributes)
        base_spans = torch.tensor([[[0, 2], [3, 5]], [[1, 3], [4, 6]]])
        idx_shared = base_spans.unsqueeze(1).expand(b, q, 2, 2)
        fast_shared = head.score_explicit_spans(
            text_states, text_mask, query_states, query_mask, idx_shared
        )
        ref_shared = reference_score(idx_shared)
        torch.testing.assert_close(fast_shared, ref_shared, atol=1e-4, rtol=1e-4)

        # Case 3: Q > 1, distinct spans per query (Q * C <= pool_size)
        idx_distinct = torch.tensor([
            [[[0, 1], [1, 2]], [[2, 4], [3, 5]], [[0, 3], [4, 6]]],
            [[[0, 2], [1, 3]], [[2, 3], [4, 5]], [[1, 4], [5, 8]]],
        ])
        fast_distinct = head.score_explicit_spans(
            text_states, text_mask, query_states, query_mask, idx_distinct
        )
        ref_distinct = reference_score(idx_distinct)
        torch.testing.assert_close(fast_distinct, ref_distinct, atol=1e-4, rtol=1e-4)


def test_shared_explicit_spans_still_enforces_pool_size_limit():
    torch.manual_seed(1)
    head = _make_shared_head(hidden=16, boundary_dim=8, pair_dim=8, pool_size=4)
    text_states = torch.randn(1, 10, 16)
    text_mask = torch.ones(1, 10, dtype=torch.bool)
    query_states = torch.randn(1, 1, 16)
    query_mask = torch.ones(1, 1, dtype=torch.bool)
    # 6 distinct legal spans > pool_size=4
    indices = torch.tensor([[[[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6]]]])
    with pytest.raises(ValueError, match="exceed the shared candidate pool"):
        head.score_explicit_spans(
            text_states, text_mask, query_states, query_mask, indices
        )


def test_need_candidate_states_false_skips_candidate_encoder():
    torch.manual_seed(2)
    head = _make_shared_head(hidden=24, boundary_dim=16, pair_dim=16, build_candidate_states=True)
    text_states = torch.randn(2, 10, 24)
    text_mask = torch.ones(2, 10, dtype=torch.bool)
    query_states = torch.randn(2, 3, 24)
    query_mask = torch.ones(2, 3, dtype=torch.bool)

    with torch.no_grad():
        out_full = head(text_states, text_mask, query_states, query_mask, need_candidate_states=True)

        called = {"count": 0}
        orig_ce = head.candidate_encoder.forward

        def spy(*args, **kwargs):
            called["count"] += 1
            return orig_ce(*args, **kwargs)

        head.candidate_encoder.forward = spy
        try:
            out_skip = head(
                text_states, text_mask, query_states, query_mask, need_candidate_states=False
            )
        finally:
            head.candidate_encoder.forward = orig_ce

    assert called["count"] == 0
    assert out_full.candidates.candidate_states is not None
    assert out_skip.candidates.candidate_states is None
    torch.testing.assert_close(out_skip.candidates.pair_logits, out_full.candidates.pair_logits)
    assert torch.equal(out_skip.candidates.indices, out_full.candidates.indices)
    assert torch.equal(out_skip.candidates.valid_mask, out_full.candidates.valid_mask)


def test_intermediates_reuse_matches_fresh_explicit_scoring():
    torch.manual_seed(3)
    b, seq_len, h, q = 2, 10, 24, 3
    head = _make_shared_head(hidden=h, boundary_dim=16, pair_dim=16)
    text_states = torch.randn(b, seq_len, h)
    text_mask = torch.ones(b, seq_len, dtype=torch.bool)
    query_states = torch.randn(b, q, h)
    query_mask = torch.ones(b, q, dtype=torch.bool)

    intermediates = {}
    with torch.no_grad():
        head(
            text_states, text_mask, query_states, query_mask,
            need_candidate_states=False,
            intermediates_out=intermediates,
        )
        indices = torch.tensor([[[[0, 1], [1, 2]]], [[[2, 3], [3, 4]]]])
        q_idx = torch.tensor([1, 2])
        b_idx = torch.tensor([0, 1])

        from gliner2.models.boundary.heads import BoundaryMarginals
        marg = intermediates["marginals"]
        sub_marg = BoundaryMarginals(
            start_logits=marg.start_logits[b_idx, q_idx].unsqueeze(1),
            end_logits=marg.end_logits[b_idx, q_idx].unsqueeze(1),
            inside_logits=marg.inside_logits[b_idx, q_idx].unsqueeze(1),
            inside_prefix=marg.inside_prefix[b_idx, q_idx].unsqueeze(1),
            inside_prefix_mean=marg.inside_prefix_mean[b_idx, q_idx].unsqueeze(1),
        )
        reused = head.score_explicit_spans(
            text_states, text_mask,
            query_states[b_idx, q_idx].unsqueeze(1),
            query_mask[b_idx, q_idx].unsqueeze(1),
            indices,
            encoding=intermediates["encoding"],
            marginals=sub_marg,
            content_prefix=intermediates["content_prefix"],
        )
        fresh = head.score_explicit_spans(
            text_states, text_mask,
            query_states[b_idx, q_idx].unsqueeze(1),
            query_mask[b_idx, q_idx].unsqueeze(1),
            indices,
        )
    torch.testing.assert_close(reused, fresh, atol=1e-5, rtol=1e-5)


def test_batched_choice_and_attribute_extraction_parity():
    from gliner2 import ExtractorConfig
    from gliner2.inference.engine import BoundaryExtractor
    from tests.fixtures.tiny_boundary_checkpoint import TINY_BOUNDARY_HEAD
    from tests.fixtures.tiny_encoder import build_tiny_encoder_config
    from tests.fixtures.tiny_tokenizer import build_tiny_tokenizer

    tokenizer = build_tiny_tokenizer()
    encoder_config = build_tiny_encoder_config(vocab_size=len(tokenizer))
    config = ExtractorConfig(
        model_name="tiny-bert-fixture",
        architecture="boundary",
        boundary_head={
            **TINY_BOUNDARY_HEAD,
            "candidate_pool": "shared",
            "enable_records": True,
            "enable_span_content": True,
        },
        token_pooling="first",
    )
    torch.manual_seed(17)
    model = BoundaryExtractor(config, encoder_config=encoder_config, tokenizer=tokenizer).eval()
    texts = [
        "Alice bought a laptop from Acme in Austin for positive review.",
        "Bob sold a phone at Beta Corp in Denver with neutral feedback.",
        "Carol visited Gamma Labs in Seattle with negative sentiment.",
    ]
    schema_struct = (
        model.create_schema()
        .structure("order")
        .field("buyer", dtype="str")
        .field("tier", dtype="str", choices=["basic", "premium", "enterprise"])
        .field("sentiment", dtype="str", choices=["positive", "negative", "neutral"])
    )
    schema_attr = (
        model.create_schema()
        .entities(["person", "organization"])
        .entity_attributes(
            {
                "sentiment": AttributeGroup(
                    ["positive", "negative", "neutral"],
                    applies_to=["person"],
                )
            }
        )
    )

    # Compare batched extraction vs per-sample extraction with monkeypatched unbatched path
    batched_struct = model.batch_extract(
        texts, schema_struct, batch_size=3, threshold=0.0, include_confidence=True
    )
    orig_score = model.boundary_head.score_explicit_spans
    # Instance-attribute wrapper disables batching & intermediate reuse, forcing reference path
    model.boundary_head.score_explicit_spans = lambda *a, **kw: orig_score(*a, **kw)
    try:
        ref_struct = model.batch_extract(
            texts, schema_struct, batch_size=3, threshold=0.0, include_confidence=True
        )
        ref_attr = model.batch_extract(
            texts, schema_attr, batch_size=3, threshold=0.0, include_confidence=True
        )
    finally:
        del model.boundary_head.score_explicit_spans

    batched_attr = model.batch_extract(
        texts, schema_attr, batch_size=3, threshold=0.0, include_confidence=True
    )

    assert len(batched_struct) == len(ref_struct) == 3
    for got, exp in zip(batched_struct, ref_struct, strict=True):
        assert got.keys() == exp.keys()
        for k in got:
            assert len(got[k]) == len(exp[k])
            for g_inst, e_inst in zip(got[k], exp[k], strict=True):
                for field in g_inst:
                    if isinstance(g_inst[field], dict) and "confidence" in g_inst[field]:
                        assert g_inst[field]["text"] == e_inst[field]["text"]
                        assert g_inst[field]["confidence"] == pytest.approx(
                            e_inst[field]["confidence"], abs=1e-4
                        )
                    else:
                        assert g_inst[field] == e_inst[field]

    assert len(batched_attr) == len(ref_attr) == 3
    for got, exp in zip(batched_attr, ref_attr, strict=True):
        assert got.keys() == exp.keys()
        g_ent = got.get("entities", {})
        e_ent = exp.get("entities", {})
        assert g_ent.keys() == e_ent.keys()
        for label in g_ent:
            assert len(g_ent[label]) == len(e_ent[label])
            for gi, ei in zip(g_ent[label], e_ent[label], strict=True):
                assert gi["text"] == ei["text"]
                assert gi["confidence"] == pytest.approx(ei["confidence"], abs=1e-4)
                if "sentiment" in gi:
                    assert gi["sentiment"]["label"] == ei["sentiment"]["label"]
                    assert gi["sentiment"]["confidence"] == pytest.approx(
                        ei["sentiment"]["confidence"], abs=1e-4
                    )


def test_preprocessed_batch_to_noop_when_same_device():
    model = build_tiny_boundary_model()
    batch = model.processor.collate_fn_inference([("Alice works at Acme", {"entities": {"person": ""}})])
    moved = batch.to(torch.device("cpu"))
    assert moved is batch
