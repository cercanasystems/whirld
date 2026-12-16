"""Embedding-space provenance distinguishes architectures and preprocessing."""

from __future__ import annotations

from pathlib import Path

import pytest

from whirld.core.embedding_space import EmbeddingSpace
from whirld.core.fetch import Manifest
from whirld.core.registry import Registry
from whirld.errors import BackendContractError


@pytest.mark.parametrize(
    "name,dimension",
    [("remoteclip-rn50", 1024), ("remoteclip", 512), ("remoteclip-vit-l14", 768)],
)
def test_embedding_identity_binds_installed_checkpoint_and_registry(
    whirld_home: Path, name: str, dimension: int
) -> None:
    """Identity contains reproducible contract data without cache paths or inputs."""
    entry = Registry().get(name)
    manifest = Manifest(
        name=name,
        version=entry.version,
        source_type="huggingface",
        sha256=entry.distribution.sha256,
        weights_file=entry.source.files[0],
    )
    space = EmbeddingSpace.from_model(entry, manifest)
    assert space.embed_dim == dimension and space.normalization == "l2"
    assert space.architecture == entry.model_name
    assert space.checkpoint_sha256 == manifest.sha256
    assert space.source_revision == entry.source.revision
    assert space.registry_sha256 == entry.fingerprint()
    assert str(whirld_home) not in space.model_dump_json()
    changed = entry.model_copy(update={"description": "changed registry contract"})
    assert EmbeddingSpace.from_model(changed, manifest) != space
    no_revision = entry.model_copy(
        update={"source": entry.source.model_copy(update={"revision": None})}
    )
    with pytest.raises(BackendContractError, match="lacks"):
        EmbeddingSpace.from_model(no_revision, manifest)


def test_plain_reference_embeddings_have_no_projected_text_space(
    whirld_home: Path,
) -> None:
    """Vector dimensionality alone cannot authorize cross-modal comparison."""
    entry = Registry().get("clay-v1")
    manifest = Manifest(
        name=entry.name,
        version=entry.version,
        source_type="reference",
        sha256="0" * 64,
        weights_file="weights.json",
    )
    with pytest.raises(BackendContractError, match="lacks"):
        EmbeddingSpace.from_model(entry, manifest)
