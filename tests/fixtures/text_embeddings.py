"""Deterministic text encoder fixture exercising public execution ownership."""

from __future__ import annotations

import numpy as np
import pytest

from whirld.core import session as session_module
from whirld.core import text_embedding
from whirld.core.fetch import Manifest, ModelStore
from whirld.core.options import InferenceOptions
from whirld.core.registry import ModelEntry
from whirld.models.base import InferenceContext, ModelBackend


class FixtureTextBackend(ModelBackend):
    """Small normalized encoder with observable per-call batching options."""

    provider_id = "remoteclip"

    def __init__(self, entry: ModelEntry, device: str) -> None:
        """Bind a checked RemoteCLIP entry without weights or optional frameworks."""
        super().__init__(entry.name, entry.version, device)
        self.dimension = entry.output_for("embed_text").embed_dim
        self.calls: list[tuple[list[str], int | None]] = []

    def embed(
        self, chips: np.ndarray, context: InferenceContext | None = None
    ) -> np.ndarray:
        """Keep fixture image execution deliberately outside these text tests."""
        raise AssertionError("text encoding attempted raster inference")

    def embed_text(
        self, texts: list[str], *, options: InferenceOptions | None = None
    ) -> np.ndarray:
        """Produce deterministic unit vectors, preserving every text and its order."""
        assert self.dimension is not None
        self.calls.append((list(texts), options.batch_size if options else None))
        values = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for index, text in enumerate(texts):
            values[index, sum(text.encode("utf-8")) % self.dimension] = 1.0
        return values


def bind_text_models(monkeypatch: pytest.MonkeyPatch) -> dict[str, FixtureTextBackend]:
    """Replace only model acquisition/encoding, retaining real registry/session APIs.

    Args:
        monkeypatch: Scoped patch owner supplied by pytest.

    Returns:
        Mapping populated when an actual API call requests a backend.
    """
    loaded: dict[str, FixtureTextBackend] = {}

    def manifest(store: ModelStore, model: str) -> Manifest:
        """Return installed identity matching the real bundled registry entry."""
        entry = store.registry.get(model)
        return Manifest(
            name=model,
            version=entry.version,
            source_type=entry.source.type,
            sha256=entry.distribution.sha256,
            weights_file=entry.source.files[0],
            entry_sha256=entry.fingerprint(),
        )

    def load(
        entry: ModelEntry,
        manifest: Manifest,
        device: str | None = None,
        *,
        store: ModelStore | None = None,
    ) -> FixtureTextBackend:
        """Construct the fake encoder only at the normal loading boundary."""
        backend = FixtureTextBackend(entry, device or "cpu")
        loaded[entry.name] = backend
        return backend

    monkeypatch.setattr(ModelStore, "load_manifest", manifest)
    monkeypatch.setattr(text_embedding, "load_backend", load)
    monkeypatch.setattr(session_module, "load_backend", load)
    return loaded
