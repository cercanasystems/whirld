"""Text input contracts and public execution preserve order and ownership."""

from __future__ import annotations

import json
from pathlib import Path
from typing import NoReturn

import numpy as np
import pytest

import whirld
from tests.fixtures.text_embeddings import bind_text_models
from whirld import api
from whirld.core import text_embedding
from whirld.core.fetch import ModelStore
from whirld.core.session import ModelSession
from whirld.errors import InvalidInputError, UnsupportedOperationError


@pytest.mark.parametrize(
    "values",
    ["forest", [""], [" \n"], [1], [True], [None], ["x" * 8193]],
)
def test_bad_texts_fail_before_model_work(
    values: object, whirld_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject malformed lists instead of filtering, coercing or loading a model."""

    def unexpected(*args: object, **kwargs: object) -> NoReturn:
        """Expose construction attempted before input validation."""
        raise AssertionError("invalid texts reached model execution")

    monkeypatch.setattr(text_embedding, "ModelStore", unexpected)
    with pytest.raises(InvalidInputError):
        api.embed_text(values, model="remoteclip", write=False)  # type: ignore[arg-type]


@pytest.mark.parametrize("model", ["clay-v1", "clay-v1.5", "prithvi-flood"])
def test_unsupported_text_task_is_early(
    model: str, whirld_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unsupported providers reject before manifests, devices or loading."""

    def unexpected(*args: object, **kwargs: object) -> NoReturn:
        """Make an expensive unsupported execution boundary fail visibly."""
        raise AssertionError("unsupported text operation reached expensive work")

    monkeypatch.setattr(text_embedding, "detect_device", unexpected)
    monkeypatch.setattr(text_embedding, "load_backend", unexpected)
    monkeypatch.setattr(ModelStore, "load_manifest", unexpected)
    with pytest.raises(UnsupportedOperationError):
        api.embed_text(["forest"], model=model, write=False)


def test_order_duplicates_metadata_and_usage_privacy(
    whirld_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rows retain exact text identity; only result metadata contains the texts."""
    loaded = bind_text_models(monkeypatch)
    texts = [" Private orchard ", "water", " Private orchard "]
    result = whirld.embed_text(
        texts, model="remoteclip", device="cpu", batch_size=2, write=False
    )
    assert result.embeddings.shape == (3, 512)
    assert result.embeddings.dtype == np.float32
    np.testing.assert_array_equal(result.embeddings[0], result.embeddings[2])
    assert result.meta.texts == texts
    assert result.meta.embedding_space.architecture == "ViT-B-32"
    assert result.meta.embedding_space.normalization == "l2"
    assert result.meta.tokenizer_policy == "openclip-77-token-truncation"
    assert loaded["remoteclip"].calls == [(texts, 2)]
    assert result.output_path is None and result.meta_path is None
    assert not {"chips", "crs", "sensor"} & result.meta.model_dump().keys()
    usage = (whirld_home / "logs/usage.jsonl").read_text()
    assert "Private orchard" not in usage and "water" not in usage
    record = json.loads(usage.splitlines()[-1])
    assert record["command"] == "embed-text" and record["input_type"] == "text"


def test_empty_text_matrix_does_not_load_encoder(
    whirld_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Empty lists retain installed identity and correct width without inference."""
    loaded = bind_text_models(monkeypatch)
    result = api.embed_text([], model="remoteclip-rn50", device="cpu", write=False)
    assert result.embeddings.shape == (0, 1024)
    assert result.meta.texts == []
    assert result.meta.embedding_space.checkpoint_sha256
    assert loaded == {}


def test_warm_text_uses_session_snapshot_without_manifest_read(
    whirld_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cached text inference retains its snapshot after installation edits."""
    loaded = bind_text_models(monkeypatch)
    session = ModelSession(device="cpu")
    session.get("remoteclip", operation="embed_text")
    encoder = loaded["remoteclip"]

    def unexpected(*args: object, **kwargs: object) -> NoReturn:
        """Forbid fresh installation I/O for an already resident model."""
        raise AssertionError("warm text inference re-read an installation")

    monkeypatch.setattr(ModelStore, "load_manifest", unexpected)
    first = api.embed_text_session(
        ["forest"], model="remoteclip", session=session, batch_size=1
    )
    second = api.embed_text_session(["water"], model="remoteclip", session=session)
    assert encoder.calls == [(["forest"], 1), (["water"], None)]
    assert first.meta.embedding_space == second.meta.embedding_space
    assert session.loaded == ["remoteclip"]


@pytest.mark.parametrize("options", [{"batch_size": 0}, {"fmt": "csv"}])
def test_bad_execution_options_are_domain_errors(
    options: dict[str, object], whirld_home: Path
) -> None:
    """Invalid API options receive the standard input-domain error contract."""
    with pytest.raises(InvalidInputError):
        api.embed_text(["forest"], model="remoteclip", **options)  # type: ignore[arg-type]
