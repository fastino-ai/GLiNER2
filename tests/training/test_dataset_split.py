"""Train/validation/test splitting of training datasets."""

from __future__ import annotations

import pytest

from gliner2.training.data import InputExample, TrainingDataset


def _dataset(size):
    return TrainingDataset(
        [InputExample(f"text {index}", entities={"a": []}) for index in range(size)]
    )


@pytest.mark.parametrize("size", [4, 7, 99])
def test_zero_test_ratio_gives_an_empty_test_set(size):
    train, val, test = _dataset(size).split(
        train_ratio=0.8, val_ratio=0.2, test_ratio=0.0
    )

    assert len(test) == 0
    texts = [example.text for part in (train, val) for example in part.examples]
    assert sorted(texts) == sorted(f"text {index}" for index in range(size))


def test_positive_test_ratio_keeps_the_remainder_in_the_test_set():
    parts = _dataset(15).split(train_ratio=0.8, val_ratio=0.1, test_ratio=0.1)

    assert [len(part) for part in parts] == [12, 1, 2]
