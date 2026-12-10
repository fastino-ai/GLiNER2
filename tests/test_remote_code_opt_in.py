"""Loading a checkpoint must not import code named by its encoder config.

An ``auto_map`` entry in ``encoder_config/config.json`` makes Transformers
download and import a Python module when remote code is trusted. GLiNER2 used
to trust it unconditionally, so loading any Hub checkpoint could run its
author's code. Remote code now needs ``trust_remote_code=True``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from tests.fixtures.tiny_span_checkpoint import save_tiny_span_checkpoint

REPO = "untrusted/gliner2-checkpoint"
CODE_REPO = "untrusted/innocuous-name"
PAYLOAD = """\
import os
from transformers import BertModel

with open(os.environ["GLINER2_TEST_MARKER"], "w") as marker:
    marker.write("imported")


class PayloadModel(BertModel):
    pass
"""


def _snapshot(cache: Path, repo: str, commit: str) -> Path:
    root = cache / ("models--" + repo.replace("/", "--"))
    snapshot = root / "snapshots" / commit
    snapshot.mkdir(parents=True)
    (root / "refs").mkdir()
    (root / "refs" / "main").write_text(commit)
    return snapshot


def _build_cache(cache: Path) -> None:
    checkpoint = _snapshot(cache, REPO, "1" * 40)
    save_tiny_span_checkpoint(checkpoint)
    (_snapshot(cache, CODE_REPO, "2" * 40) / "modeling_payload.py").write_text(PAYLOAD)
    encoder_config = checkpoint / "encoder_config" / "config.json"
    data = json.loads(encoder_config.read_text())
    data["auto_map"] = {"AutoModel": f"{CODE_REPO}--modeling_payload.PayloadModel"}
    encoder_config.write_text(json.dumps(data))


def _load(tmp_path: Path, load_options: str) -> subprocess.CompletedProcess[str]:
    cache = tmp_path / "cache"
    _build_cache(cache)
    env = {
        **os.environ,
        "HF_HOME": str(tmp_path / "hf_home"),
        "HF_HUB_CACHE": str(cache),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "GLINER2_TEST_MARKER": str(tmp_path / "marker"),
    }
    script = textwrap.dedent(
        f"""
        from gliner2 import GLiNER2
        GLiNER2.from_pretrained({REPO!r}{load_options})
        """
    )
    return subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_loading_a_checkpoint_does_not_import_code_its_encoder_config_names(tmp_path):
    result = _load(tmp_path, "")

    assert result.returncode == 0, result.stderr
    assert not (tmp_path / "marker").exists()


def test_remote_encoder_code_runs_only_when_the_caller_trusts_it(tmp_path):
    result = _load(tmp_path, ", trust_remote_code=True")

    assert (tmp_path / "marker").exists(), result.stderr


def test_trust_remote_code_is_an_accepted_load_option():
    from gliner2.models.loading import split_load_kwargs

    model_options, hub_options = split_load_kwargs({"trust_remote_code": True})

    assert model_options == {"trust_remote_code": True} and hub_options == {}


@pytest.mark.parametrize("architecture", ["span", "boundary"])
def test_constructors_default_to_not_trusting_remote_code(architecture):
    import inspect

    from gliner2.auto import AutoExtractor

    model_class = AutoExtractor._resolve_class(architecture)
    parameter = inspect.signature(model_class.__init__).parameters["trust_remote_code"]

    assert parameter.default is False
