"""Text output serialization and rollback preserve published results."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tests.fixtures.text_embeddings import bind_text_models
from whirld import api
from whirld.errors import WhirldError
from whirld.io.text_embedding import TextEmbeddingWriter


@pytest.mark.parametrize("fmt", ["npy", "json"])
def test_text_output_round_trip(
    fmt: str, tmp_path: Path, whirld_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Serialize ordered text/vector identity without geographic placeholders."""
    bind_text_models(monkeypatch)
    result = api.embed_text(
        ["forest", "water"],
        model="remoteclip",
        output=tmp_path / f"prompts.{fmt}",
        fmt=fmt,
        device="cpu",
    )
    assert result.output_path is not None and result.meta_path is not None
    metadata = json.loads(result.meta_path.read_text())
    assert metadata["texts"] == ["forest", "water"]
    assert metadata["embedding_space"]["embed_dim"] == 512
    if fmt == "npy":
        assert metadata == result.meta.model_dump(mode="json")
        np.testing.assert_array_equal(
            np.load(result.output_path, allow_pickle=False), result.embeddings
        )
    else:
        np.testing.assert_array_equal(metadata["embeddings"], result.embeddings)
        assert result.output_path == result.meta_path
    assert not list(tmp_path.glob(".whirld-text-*"))


def test_text_publication_rolls_back_both_files(
    tmp_path: Path, whirld_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second-file replacement error restores prior data and metadata bytes."""
    bind_text_models(monkeypatch)
    result = api.embed_text(["forest"], model="remoteclip", device="cpu", write=False)
    target, meta = tmp_path / "prompts.npy", tmp_path / "prompts_meta.json"
    target.write_bytes(b"previous data")
    meta.write_bytes(b"previous metadata")
    replace = Path.replace

    def fail_metadata(source: Path, destination: Path) -> Path:
        """Inject one publication failure, leaving rollback replacements usable."""
        if source.name == "metadata.json":
            raise OSError("injected metadata publication failure")
        return replace(source, destination)

    monkeypatch.setattr(Path, "replace", fail_metadata)
    with pytest.raises(WhirldError, match="Could not write"):
        TextEmbeddingWriter().write(result, target, fmt="npy")
    assert target.read_bytes() == b"previous data"
    assert meta.read_bytes() == b"previous metadata"
    assert not list(tmp_path.glob(".whirld-text-*"))
