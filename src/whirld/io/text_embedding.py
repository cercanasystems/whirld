"""Typed text embedding metadata and owned NPY/JSON output publication."""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .._version import __version__
from ..core.embedding_space import EmbeddingSpace
from ..errors import WhirldError
from .output import _utc_now_iso


class TextEmbeddingMetadata(BaseModel):
    """Ordered prompt identity and checkpoint-specific feature-space provenance.

    Texts are included only in returned/saved results, never usage records. The
    OpenCLIP tokenizer truncates each text to its native 77-token context, just
    as it does during classification. This metadata has no raster geometry.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
    model: str
    model_version: str
    whirld_version: str = __version__
    timestamp: str = Field(default_factory=_utc_now_iso)
    operation: Literal["embed_text"] = "embed_text"
    embedding_space: EmbeddingSpace
    texts: list[str]
    tokenizer_policy: Literal["openclip-77-token-truncation"] = (
        "openclip-77-token-truncation"
    )


class TextEmbeddingDocument(TextEmbeddingMetadata):
    """JSON representation of a text embedding array and its typed metadata."""

    embeddings: list[list[float]]


class TextEmbedResult(BaseModel):
    """Float32 vectors in prompt order, with optional published output paths."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)
    embeddings: np.ndarray
    meta: TextEmbeddingMetadata
    model: str
    device: str
    output_path: Path | None = None
    meta_path: Path | None = None

    def as_document(self) -> TextEmbeddingDocument:
        """Return a typed JSON payload, retaining every row and original text."""
        return TextEmbeddingDocument(
            **self.meta.model_dump(), embeddings=self.embeddings.tolist()
        )


class TextEmbeddingWriter:
    """Stage and publish text outputs with rollback on ordinary replacement errors.

    Replaces existing destination files individually; publication is neither
    crash-atomic nor safe for concurrent writers to the same paths. Staging files
    are removed after successful publication or successful rollback.
    """

    def write(
        self, result: TextEmbedResult, output: Path, *, fmt: Literal["npy", "json"]
    ) -> tuple[Path, Path]:
        """Write a result, returning data and metadata paths.

        Args:
            result: Validated float32 embeddings and ordered text metadata.
            output: Destination filename; NPY output appends its missing suffix.
            fmt: NPY plus sidecar, or one JSON document containing both.

        Raises:
            WhirldError: Staging/publication fails. Failed rollback preserves
                backups and identifies their directory for manual recovery.
        """
        target = output.absolute()
        if fmt == "npy" and target.suffix != ".npy":
            target = target.with_suffix(target.suffix + ".npy")
        meta_path = (
            target.with_name(f"{target.stem}_meta.json") if fmt == "npy" else target
        )
        stage: Path | None = None
        preserve = False
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            stage = Path(tempfile.mkdtemp(prefix=".whirld-text-", dir=target.parent))
            pairs: list[tuple[Path, Path]] = []
            if fmt == "npy":
                with (stage / "embeddings.npy").open("wb") as handle:
                    np.save(handle, result.embeddings, allow_pickle=False)
                    handle.flush()
                    os.fsync(handle.fileno())
                (stage / "metadata.json").write_text(
                    result.meta.model_dump_json(indent=2), encoding="utf-8"
                )
                pairs = [
                    (stage / "embeddings.npy", target),
                    (stage / "metadata.json", meta_path),
                ]
            else:
                (stage / "document.json").write_text(
                    result.as_document().model_dump_json(indent=2), encoding="utf-8"
                )
                pairs = [(stage / "document.json", target)]
            backups: list[tuple[Path, Path]] = []
            published: list[Path] = []
            try:
                for index, (_, destination) in enumerate(pairs):
                    if destination.is_dir():
                        raise OSError("Text embedding destination is a directory.")
                    if destination.exists() or destination.is_symlink():
                        backup = stage / f"previous-{index}"
                        destination.replace(backup)
                        backups.append((backup, destination))
                for source, destination in pairs:
                    source.replace(destination)
                    published.append(destination)
            except BaseException:
                try:
                    for destination in reversed(published):
                        destination.unlink(missing_ok=True)
                    for backup, destination in reversed(backups):
                        backup.replace(destination)
                except OSError as exc:
                    preserve = True
                    raise WhirldError(
                        "Text output replacement and rollback failed; recovery "
                        f"files remain in {stage}."
                    ) from exc
                raise
            return target, meta_path
        except OSError as exc:
            raise WhirldError("Could not write text embedding outputs.") from exc
        finally:
            if stage is not None and not preserve:
                shutil.rmtree(stage, ignore_errors=True)
