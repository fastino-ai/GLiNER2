"""Entity schemas decode as one instance whatever the count head predicts.

Training never supervises ``count_pred`` on entity schemas, so a prediction of
zero there must not drop the entity task. Relations and structures are trained
with instance counts and keep following the head.
"""

from __future__ import annotations

import pytest
import torch

from tests.fixtures.tiny_span_checkpoint import build_tiny_span_model


def _force_count(model, count: int) -> None:
    last = [module for module in model.count_pred.modules() if isinstance(module, torch.nn.Linear)][-1]
    with torch.no_grad():
        last.weight.zero_()
        last.bias.fill_(-10.0)
        last.bias[count] = 10.0


@pytest.fixture
def zero_count_model():
    model = build_tiny_span_model()
    _force_count(model, 0)
    return model


@pytest.fixture
def one_count_model():
    model = build_tiny_span_model()
    _force_count(model, 1)
    return model


@pytest.mark.parametrize("label_count", [1, 83, 100])
def test_entities_keep_every_label_when_the_count_head_predicts_zero(
    zero_count_model, label_count
):
    text = "Ann went to Rome."
    labels = [f"label_{index}" for index in range(label_count - 1)] + ["person"]

    result = zero_count_model.extract_entities(
        text, labels, threshold=0.0, include_spans=True
    )

    entities = result["entities"]
    assert list(entities) == labels
    assert entities["person"]
    for spans in entities.values():
        for span in spans:
            assert 0 <= span["start"] < span["end"] <= len(text)
            assert text[span["start"] : span["end"]] == span["text"]


def test_batched_entities_keep_every_label_when_the_count_head_predicts_zero(
    zero_count_model,
):
    labels = [f"label_{index}" for index in range(99)] + ["person"]

    results = zero_count_model.batch_extract_entities(
        ["Ann went to Rome.", "Bob"], labels, threshold=0.0
    )

    assert [list(result["entities"]) for result in results] == [labels, labels]


def test_one_word_input_spans_stay_inside_the_input(one_count_model):
    result = one_count_model.extract_entities(
        "Tom", ["person"], threshold=0.0, include_spans=True
    )

    assert result["entities"]["person"] == [{"text": "Tom", "start": 0, "end": 3}]


def test_relations_still_follow_a_zero_count_prediction(zero_count_model):
    result = zero_count_model.extract_relations(
        "Ann works at Acme.", ["works_at"], threshold=0.0
    )

    assert result == {"relation_extraction": {"works_at": []}}


def test_structures_still_follow_a_zero_count_prediction(zero_count_model):
    result = zero_count_model.extract_json(
        "Ann works at Acme.", {"employment": ["person::str", "company::str"]}, threshold=0.0
    )

    assert result == {"employment": {}}
