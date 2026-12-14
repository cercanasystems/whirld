"""Portable identity of a projected image/text embedding space."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field

from ..errors import BackendContractError

if TYPE_CHECKING:
    from .fetch import Manifest
    from .registry import ModelEntry


class EmbeddingSpace(BaseModel):
    """Checkpoint, preprocessing and projection identity required for comparisons.

    A model name or matching vector width alone does not identify a feature space.
    The registry fingerprint also binds the sensor/band normalization contract.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    architecture: str
    source_revision: str
    checkpoint_sha256: str
    registry_sha256: str
    normalization: Literal["l2"] = "l2"
    embed_dim: int = Field(gt=0)

    @classmethod
    def from_model(cls, entry: ModelEntry, manifest: Manifest) -> EmbeddingSpace:
        """Resolve identity from checked registry metadata and installed artifacts.

        Args:
            entry: Model entry declaring normalized projected image embeddings.
            manifest: Verified installation used for the current inference call.

        Returns:
            Portable feature-space identity containing no cache paths or inputs.

        Raises:
            BackendContractError: Architecture, pinned revision, embedding width
                or normalization is absent from the resolved operation contract.
        """
        output = entry.output_for("embed")
        if (
            output.normalization != "l2"
            or output.embed_dim is None
            or not entry.model_name
            or not entry.source.revision
        ):
            raise BackendContractError(
                f"Model '{entry.name}' lacks a normalized projected embedding space."
            )
        return cls(
            architecture=entry.model_name,
            source_revision=entry.source.revision,
            checkpoint_sha256=manifest.sha256,
            registry_sha256=entry.fingerprint(),
            embed_dim=output.embed_dim,
        )
