"""Transport-level regression tests for GLiNER2API's public wrappers."""
from __future__ import annotations

import json
import warnings

import pytest

from gliner2.api_client import (
    AuthenticationError,
    GLiNER2API,
    GLiNER2APIError,
    ServerError,
    ValidationError,
)


class _Response:
    def __init__(self, body, status_code=200):
        self._body = body
        self.status_code = status_code
        self.ok = 200 <= status_code < 400
        self.content = json.dumps(body).encode() if body is not None else b""

    def json(self):
        if self._body is None:
            raise ValueError("empty response")
        return self._body


class _Session:
    def __init__(self, body, status_code=200):
        self.body = body
        self.status_code = status_code
        self.calls = []
        self.headers = {}

    def post(self, url, json=None, timeout=None):
        self.calls.append({"url": url, "payload": json, "timeout": timeout})
        body = self.body(json, len(self.calls)) if callable(self.body) else self.body
        if isinstance(body, tuple):
            body, status_code = body
        else:
            status_code = self.status_code
        return _Response(body, status_code)

    def close(self):
        pass


_DEFAULT_BODY = object()


def _client(body=_DEFAULT_BODY, status_code=200):
    if body is _DEFAULT_BODY:
        body = {"result": {"canned": True}}
    client = GLiNER2API(api_key="test-key", api_base_url="https://api.example.test")
    client.session = _Session(body, status_code)
    return client


def _payload(client):
    assert len(client.session.calls) == 1
    return client.session.calls[0]["payload"]


@pytest.mark.parametrize(
    ("base_url", "expected_url"),
    [
        (None, "https://api.fastino.ai/v1/gliner-2"),
        ("https://api.example.test", "https://api.example.test/v1/gliner-2"),
        ("https://api.example.test/", "https://api.example.test/v1/gliner-2"),
        ("https://api.example.test/v1", "https://api.example.test/v1/gliner-2"),
        ("https://api.example.test/v1/", "https://api.example.test/v1/gliner-2"),
        ("http://localhost:8000/proxy", "http://localhost:8000/proxy/v1/gliner-2"),
    ],
)
@pytest.mark.parametrize("source", ["argument", "environment"])
def test_requests_post_to_the_versioned_endpoint(
    monkeypatch, base_url, expected_url, source
):
    monkeypatch.delenv("GLINER2_API_BASE_URL", raising=False)
    if source == "environment" and base_url is not None:
        monkeypatch.setenv("GLINER2_API_BASE_URL", base_url)
    client = GLiNER2API(
        api_key="test-key",
        api_base_url=base_url if source == "argument" else None,
    )
    client.session = _Session({"result": {"entities": {}}})

    client.extract_entities("x", ["person"])

    assert client.session.calls[0]["url"] == expected_url


_SCHEMA_SECTIONS = {"entities", "classifications", "structures", "relations"}


@pytest.mark.parametrize(
    ("method_name", "args"),
    [
        ("extract_entities", ("x", ["person"])),
        ("batch_extract_entities", (["x"], {"person": "a human"})),
        ("classify_text", ("x", {"sentiment": ["positive", "negative"]})),
        ("classify_text", ("x", {"a": ["p", "q"], "b": ["r", "s"]})),
        ("batch_classify_text", (["x"], {"sentiment": ["positive", "negative"]})),
        ("extract_json", ("x", {"item": ["name::str"]})),
        ("batch_extract_json", (["x"], {"item": ["name::str"]})),
        ("extract_relations", ("x", ["works_at"])),
        ("batch_extract_relations", (["x"], ["works_at"])),
        ("extract", ("x", {"entities": ["person"]})),
        ("batch_extract", (["x"], {"entities": ["person"]})),
    ],
)
def test_every_wrapper_sends_a_unified_schema_without_a_legacy_task(method_name, args):
    client = _client({"result": [{}]})

    getattr(client, method_name)(*args)

    payload = _payload(client)
    assert "task" not in payload
    assert isinstance(payload["schema"], dict)
    assert payload["schema"]
    assert set(payload["schema"]) <= _SCHEMA_SECTIONS


def test_entity_single_and_batch_preserve_reply_shape_asymmetry():
    single = _client({"result": {"person": ["Ada"]}})
    assert single.extract_entities("Ada", {"person": "human"}) == {
        "entities": {"person": ["Ada"]}
    }
    assert _payload(single)["schema"] == {"entities": ["person"]}

    batch = _client({"result": {"person": ["Ada"]}})
    assert batch.batch_extract_entities(["Ada"], ["person"]) == [{"person": ["Ada"]}]
    assert _payload(batch)["schema"] == {"entities": ["person"]}


def test_classification_sends_documented_list_form_and_keeps_reply_shape():
    single = _client({"result": {"sentiment": "positive"}})
    assert single.classify_text("great", {"sentiment": ["positive", "negative"]}) == {
        "sentiment": "positive"
    }
    assert _payload(single)["schema"] == {
        "classifications": [
            {"task": "sentiment", "labels": ["positive", "negative"]}
        ]
    }

    unkeyed = _client({"result": {"classification": "positive"}})
    assert unkeyed.classify_text("great", {"sentiment": ["positive", "negative"]}) == {
        "sentiment": "positive"
    }

    configured = _client({"result": {"aspects": ["camera"]}})
    configured.classify_text(
        "great camera",
        {"aspects": {"labels": ["camera", "battery"], "multi_label": True, "cls_threshold": 0.4}},
    )
    assert _payload(configured)["schema"] == {
        "classifications": [
            {
                "task": "aspects",
                "labels": ["camera", "battery"],
                "multi_label": True,
                "cls_threshold": 0.4,
            }
        ]
    }

    multi = _client({"result": {"sentiment": "positive", "topic": "tech"}})
    multi.classify_text("great", {"sentiment": ["positive", "negative"], "topic": ["tech", "art"]})
    assert _payload(multi)["schema"] == {
        "classifications": [
            {"task": "sentiment", "labels": ["positive", "negative"]},
            {"task": "topic", "labels": ["tech", "art"]},
        ]
    }

    batch = _client({"result": {"sentiment": "positive"}})
    assert batch.batch_classify_text(["great"], {"sentiment": ["positive", "negative"]}) == [
        {"sentiment": "positive"}
    ]
    assert _payload(batch)["schema"] == {
        "classifications": [
            {"task": "sentiment", "labels": ["positive", "negative"]}
        ]
    }


def test_all_batch_wrappers_return_one_result_per_input():
    json_client = _client({"result": {"invoice": {}}})
    assert json_client.batch_extract_json(["x"], {"invoice": ["total"]}) == [{"invoice": {}}]

    relation_client = _client({"result": {"relation_extraction": {}}})
    assert relation_client.batch_extract_relations(["x"], ["works_at"]) == [
        {"relation_extraction": {}}
    ]

    extract_client = _client({"result": {"only": "a dict"}})
    assert extract_client.batch_extract(["x"], {"entities": ["person"]}) == [
        {"only": "a dict"}
    ]


def test_generic_extract_preserves_validation_short_circuit_and_fanout_warning():
    client = _client()
    assert client.batch_extract([], {"entities": ["person"]}) == []
    assert client.session.calls == []

    with pytest.raises(ValueError, match="at least one extraction task"):
        client.extract("x", {"unknown": True})

    fanout = _client({"result": {"ok": True}})
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        assert fanout.batch_extract(["a", "b"], [{"entities": ["a"]}, {"entities": ["b"]}]) == [
            {"ok": True},
            {"ok": True},
        ]
    assert len(fanout.session.calls) == 2
    assert [warning.category for warning in captured] == [UserWarning]


def test_generic_extract_sends_schema_api_as_unified_schema():
    client = _client({"result": {}})
    schema = client.create_schema().entities(["person"])
    schema = schema.classification("sentiment", ["positive", "negative"], cls_threshold=0.8)
    schema = schema.relations({"works_at": "employment", "lives_in": {"threshold": 0.9}}, threshold=0.6)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        client.extract("x", schema)
    assert _payload(client)["schema"] == {
        "entities": ["person"],
        "classifications": [
            {
                "task": "sentiment",
                "labels": ["positive", "negative"],
                "multi_label": False,
                "cls_threshold": 0.8,
            }
        ],
        "relations": {
            "works_at": {"description": "employment", "threshold": 0.6},
            "lives_in": {"threshold": 0.9},
        },
    }

    listed = _client({"result": {}})
    listed.extract("x", listed.create_schema().relations(["works_at"], threshold=0.6))
    assert _payload(listed)["schema"] == {"relations": {"works_at": {"threshold": 0.6}}}


def test_generic_extract_warns_when_entity_options_cannot_be_sent():
    client = _client({"result": {}})
    schema = client.create_schema().entities(["person"], dtype="str", threshold=0.4)
    with pytest.warns(UserWarning, match="Ignoring entity dtype 'str' and entity threshold"):
        client.extract("x", schema)
    assert _payload(client)["schema"] == {"entities": ["person"]}


@pytest.mark.parametrize(
    ("status_code", "body", "exception"),
    [
        (401, {"detail": "bad key"}, AuthenticationError),
        (400, {"detail": "bad request"}, ValidationError),
        (422, None, ValidationError),
        (500, {"detail": "server"}, ServerError),
        (418, {"detail": "teapot"}, GLiNER2APIError),
    ],
)
def test_http_error_mapping_preserves_exception_data(status_code, body, exception):
    client = _client(body, status_code)
    with pytest.raises(exception) as caught:
        client.extract_entities("x", ["person"])
    assert caught.value.status_code == status_code
    assert caught.value.response_data == body


def test_empty_success_response_is_an_api_error():
    client = _client(None)
    with pytest.raises(GLiNER2APIError, match="Empty response body from API") as caught:
        client.extract_entities("x", ["person"])
    assert caught.value.status_code == 200


def test_batch_size_partitions_requests_and_preserves_order():
    def respond(payload, _):
        return {
            "result": [
                {"value": text}
                for text in payload["text"]
            ]
        }

    client = _client(respond)
    texts = ["a", "b", "c", "d", "e"]
    result = client.batch_extract_json(
        texts,
        {"item": ["value"]},
        batch_size=2,
    )

    assert result == [{"value": text} for text in texts]
    payloads = [call["payload"] for call in client.session.calls]
    assert [payload["text"] for payload in payloads] == [
        ["a", "b"],
        ["c", "d"],
        ["e"],
    ]
    assert all("batch_size" not in payload for payload in payloads)


def test_partition_failure_exposes_completed_results_and_failed_range():
    def respond(payload, call_number):
        if call_number == 2:
            return ({"detail": "partition failed"}, 500)
        return {
            "result": [
                {"value": text}
                for text in payload["text"]
            ]
        }

    client = _client(respond)
    with pytest.raises(ServerError, match="partition failed") as caught:
        client.batch_extract_json(
            ["a", "b", "c", "d", "e"],
            {"item": ["value"]},
            batch_size=2,
        )

    assert caught.value.partial_results == [{"value": "a"}, {"value": "b"}]
    assert caught.value.failed_range == (2, 4)


@pytest.mark.parametrize("batch_size", [0, -1])
def test_batch_size_must_be_positive(batch_size):
    client = _client()
    with pytest.raises(ValueError, match="greater than 0"):
        client.batch_extract_json(
            ["a"], {"item": ["value"]}, batch_size=batch_size
        )
    assert client.session.calls == []


def test_entity_long_chunks_locally_and_remaps_global_offsets():
    def respond(payload, _):
        results = []
        for chunk_text in payload["text"]:
            start = chunk_text.find("target")
            spans = []
            if start >= 0:
                spans.append(
                    {
                        "text": "target",
                        "confidence": 0.9,
                        "start": start,
                        "end": start + len("target"),
                    }
                )
            results.append({"item": spans})
        return {"result": results}

    text = "aa bb target cc dd"
    client = _client(respond)
    result = client.extract_entities_long(
        text,
        ["item"],
        chunk_size=3,
        chunk_overlap=1,
        batch_size=1,
        include_confidence=True,
        include_spans=True,
        overlap_policy="flat",
    )

    start = text.index("target")
    assert result == {
        "entities": {
            "item": [
                {
                    "text": "target",
                    "confidence": 0.9,
                    "start": start,
                    "end": start + len("target"),
                }
            ]
        }
    }
    payloads = [call["payload"] for call in client.session.calls]
    assert all(payload["schema"] == {"entities": ["item"]} for payload in payloads)
    assert all(
        set(payload) == {
            "text",
            "schema",
            "threshold",
            "include_confidence",
            "include_spans",
            "format_results",
        }
        for payload in payloads
    )


def test_generic_long_batch_fans_out_per_document_schemas_in_order():
    def respond(payload, _):
        label = payload["schema"]["entities"][0]
        surface = payload["text"].split()[0]
        return {
            "result": {
                "entities": {
                    label: [
                        {
                            "text": surface,
                            "confidence": 0.8,
                            "start": 0,
                            "end": len(surface),
                        }
                    ]
                }
            }
        }

    client = _client(respond)
    texts = ["Alice here", "Acme there"]
    schemas = [
        {"entities": ["person"]},
        {"entities": ["company"]},
    ]
    with pytest.warns(UserWarning, match="Multi-schema batch"):
        result = client.batch_extract_long(
            texts,
            schemas,
            batch_size=2,
            chunk_size=10,
            chunk_overlap=0,
            include_spans=True,
        )

    assert result == [
        {
            "entities": {
                "person": [{"text": "Alice", "start": 0, "end": 5}]
            }
        },
        {
            "entities": {
                "company": [{"text": "Acme", "start": 0, "end": 4}]
            }
        },
    ]
    assert [
        call["payload"]["schema"] for call in client.session.calls
    ] == schemas


def test_json_classification_and_relation_long_wrappers_merge_offline():
    json_client = _client(
        {
            "result": [
                {
                    "item": [
                        {
                            "name": {
                                "text": "Alice",
                                "confidence": 0.8,
                                "start": 0,
                                "end": 5,
                            }
                        }
                    ]
                }
            ]
        }
    )
    assert json_client.extract_json_long(
        "Alice",
        {"item": ["name"]},
        chunk_size=10,
        chunk_overlap=0,
    ) == {"item": [{"name": "Alice"}]}
    assert _payload(json_client)["schema"] == {"structures": {"item": ["name"]}}

    classification_client = _client(
        {
            "result": [
                {
                    "sentiment": {
                        "label": "positive",
                        "confidence": 0.9,
                    }
                }
            ]
        }
    )
    assert classification_client.classify_text_long(
        "great",
        {"sentiment": ["positive", "negative"]},
        chunk_size=10,
        chunk_overlap=0,
    ) == {"sentiment": "positive"}
    assert _payload(classification_client)["schema"] == {
        "classifications": [
            {"task": "sentiment", "labels": ["positive", "negative"]}
        ]
    }

    relation = {
        "head": {
            "text": "Alice",
            "confidence": 0.7,
            "start": 0,
            "end": 5,
        },
        "tail": {
            "text": "Acme",
            "confidence": 0.7,
            "start": 9,
            "end": 13,
        },
    }
    relation_client = _client(
        {
            "result": [
                {"relation_extraction": {"works_at": [relation]}}
            ]
        }
    )
    assert relation_client.extract_relations_long(
        "Alice at Acme",
        ["works_at"],
        chunk_size=10,
        chunk_overlap=0,
        include_spans=True,
    ) == {
        "relation_extraction": {
            "works_at": [
                {
                    "head": {"text": "Alice", "start": 0, "end": 5},
                    "tail": {"text": "Acme", "start": 9, "end": 13},
                }
            ]
        }
    }
    assert _payload(relation_client)["schema"] == {"relations": ["works_at"]}


@pytest.mark.parametrize(
    "method_name",
    [
        "extract_entities_long",
        "batch_extract_entities_long",
        "classify_text_long",
        "batch_classify_text_long",
        "extract_json_long",
        "batch_extract_json_long",
        "extract_relations_long",
        "batch_extract_relations_long",
        "extract_long",
        "batch_extract_long",
    ],
)
def test_api_exposes_complete_long_document_surface(method_name):
    assert hasattr(GLiNER2API, method_name)
