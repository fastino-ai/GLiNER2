"""Validation and sanitization of training examples."""

from __future__ import annotations

import json

from gliner2.training.data import (
    DataLoader_Factory,
    InputExample,
    Structure,
    TrainingDataset,
)


TEXT = "Pushkin street runs past the Pushkin monument."


def test_validate_accepts_a_gold_span():
    example = InputExample(
        text=TEXT,
        entities={"street": [{"text": "Pushkin", "start": 0, "end": 7}]},
        structures=[
            Structure("place", name={"text": "monument", "start": 37, "end": 45})
        ],
    )

    assert example.validate() == []
    warnings, is_valid = example.sanitize()
    assert (warnings, is_valid) == ([], True)
    assert example.entities == {"street": [{"text": "Pushkin", "start": 0, "end": 7}]}
    assert example.structures[0]._fields == {
        "name": {"text": "monument", "start": 37, "end": 45}
    }


def test_validate_rejects_a_span_whose_offsets_miss_its_text():
    example = InputExample(
        text=TEXT, entities={"street": [{"text": "Pushkin", "start": 1, "end": 8}]}
    )

    assert any("not found in text" in error for error in example.validate())
    warnings, is_valid = example.sanitize()
    assert any("dropping entity type" in warning for warning in warnings)
    assert not is_valid
    assert example.entities == {}


def test_text_schema_rows_load_like_input_output_rows(tmp_path):
    output = {"entities": {"street": ["Pushkin"], "city": ["Kazan"]}}
    rows = {
        "input": [{"input": TEXT, "output": output}],
        "text": [{"text": TEXT, "schema": output}],
    }
    validated, loaded = {}, {}
    for name, records in rows.items():
        path = tmp_path / f"{name}.jsonl"
        path.write_text(json.dumps(records[0]) + "\n", encoding="utf-8")
        loaded[name] = TrainingDataset.load(path).to_records()
        validated[name] = DataLoader_Factory.load(
            path, validate=True, shuffle=False
        )

    assert loaded["text"] == loaded["input"]
    assert validated["text"] == validated["input"]
    assert validated["text"][0]["output"]["entities"] == {"street": ["Pushkin"]}
