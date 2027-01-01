"""Numerical parity and correctness tests for batched count_embed and packed span scoring."""

from __future__ import annotations

import pytest
import torch

from gliner2.layers import CountLSTM, CountLSTMoE, CountLSTMv2, SpanMarkerV0


@pytest.mark.parametrize("cls", [CountLSTM, CountLSTMv2, CountLSTMoE])
def test_count_embed_forward_batched_matches_single(cls):
    torch.manual_seed(42)
    mod = cls(hidden_size=32).eval()
    batch = [torch.randn(5, 32) for _ in range(6)]
    counts = [1, 3, 2, 5, 1, 4]
    stacked = torch.stack(batch, dim=0)
    with torch.inference_mode():
        batched = mod.forward_batched(stacked, max(counts))
        for i, (emb, c) in enumerate(zip(batch, counts, strict=True)):
            single = mod(emb, c)
            torch.testing.assert_close(batched[i, :c], single, rtol=1e-5, atol=1e-5)
            # Entity count=1 short-circuit parity
            torch.testing.assert_close(mod(emb, 1), single[:1], rtol=1e-5, atol=1e-5)


def test_span_marker_score_queries_packed_matches_padded():
    torch.manual_seed(17)
    layer = SpanMarkerV0(hidden_size=32, max_width=8, dropout=0.0).eval()
    lengths = [64, 5, 12, 3, 8, 19, 4, 7]
    q_counts = [5, 3, 5, 2, 5, 4, 5, 5]
    tokens = [torch.randn(L, 32) for L in lengths]
    queries = [torch.randn(Q, 32) for Q in q_counts]

    max_l = max(lengths)
    max_q = max(q_counts)
    padded_t = torch.zeros(len(lengths), max_l, 32)
    padded_q = torch.zeros(len(lengths), max_q, 32)
    for i, (t, q) in enumerate(zip(tokens, queries, strict=True)):
        padded_t[i, : lengths[i]] = t
        padded_q[i, : q_counts[i]] = q

    with torch.inference_mode():
        ref = layer.score_queries(
            padded_t, padded_q, torch.tensor(lengths), mask_invalid=True
        )
        packed = layer.score_queries_packed(tokens, queries, mask_invalid=True)

    assert len(packed) == len(lengths)
    for i, (tl, ql) in enumerate(zip(lengths, q_counts, strict=True)):
        torch.testing.assert_close(
            packed[i], ref[i, :ql, :tl, :], rtol=1e-5, atol=1e-5, equal_nan=False
        )
