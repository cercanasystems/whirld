"""Validated text embedding execution through owned model-store dependencies."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import ConfigDict, Field, field_validator

from ..errors import BackendContractError
from ..io.text_embedding import (
    TextEmbeddingMetadata,
    TextEmbeddingWriter,
    TextEmbedResult,
)
from ..logging_setup import configure_logging, record_usage
from ..models.base import BackendContract, detect_device
from ..models.loader import load_backend
from .embedding_space import EmbeddingSpace
from .fetch import ModelStore
from .options import InferenceOptions, RequestOptions
from .session import ModelSession


class TextEmbeddingInputs(RequestOptions):
    """Strict ordered texts and batching shared by Python, CLI and HTTP adapters.

    Empty lists produce an empty matrix; blank entries and non-string inputs are
    rejected without acquiring a model. Limits bound ordinary JSON requests;
    each text still follows OpenCLIP's documented 77-token truncation policy.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    texts: list[str] = Field(max_length=10000)
    batch_size: int | None = Field(default=None, gt=0)

    @field_validator("texts")
    @classmethod
    def meaningful_texts(cls, values: list[str]) -> list[str]:
        """Preserve text order/content, rejecting blanks and oversized entries."""
        if any(not value.strip() for value in values):
            raise ValueError("texts must not contain blank entries")
        if any(len(value) > 8192 for value in values):
            raise ValueError("each text must contain at most 8192 characters")
        return values


class TextEmbeddingOptions(TextEmbeddingInputs):
    """Text encoding inputs plus validated on-disk serialization selection."""

    fmt: Literal["npy", "json"] = "npy"


class TextEmbeddingRunner:
    """Own one-shot or resident-session execution without raster preparation.

    Args:
        store: Installation identity for one-shot use; defaults to active home.
        session: Optional warm owner used by the HTTP service.
        device: Explicit execution device, otherwise session/default selection.
    """

    def __init__(
        self,
        *,
        store: ModelStore | None = None,
        session: ModelSession | None = None,
        device: str | None = None,
    ) -> None:
        """Bind dependencies without acquiring weights or inspecting a device."""
        self._session = session
        self._store = session.store if session is not None else store or ModelStore()
        self._device = device

    def run(
        self,
        model: str,
        options: TextEmbeddingOptions,
        *,
        output: Path | None = None,
        write: bool = True,
    ) -> TextEmbedResult:
        """Encode texts in order and optionally publish NPY/JSON outputs.

        Args:
            model: Installed model supporting text embeddings.
            options: Validated texts, serialization and per-call batch size.
            output: Destination; defaults to MODEL_text_embeddings.npy/json.
            write: Whether to publish files; HTTP calls disable this.

        Returns:
            Float32 vectors and typed metadata with checkpoint/space identity.

        Raises:
            WhirldError: Unsupported operation, missing installation, malformed
                backend output or failed output publication. Capability checks
                precede device selection, manifests and model loading.
        """
        configure_logging()
        started = time.monotonic()
        version = ""
        quantized = False
        error: str | None = None
        device = self._device or "auto"
        try:
            entry = (
                self._session.require_operation(
                    model, "embed_text", device=self._device
                )
                if self._session is not None
                else self._store.registry.get(model)
            )
            spec = entry.output_for("embed_text")
            if spec.embed_dim is None:
                raise BackendContractError("Text embedding dimension is missing.")
            device = (
                self._session.device
                if self._session is not None and self._device in (None, "auto")
                else detect_device(self._device)
            )
            if options.texts and self._session is not None:
                loaded = self._session.get(model, self._device, operation="embed_text")
                entry, manifest, backend = (
                    loaded.entry,
                    loaded.manifest,
                    loaded.backend,
                )
            else:
                manifest = self._store.load_manifest(model)
                if options.texts:
                    backend = load_backend(entry, manifest, device, store=self._store)
            version, quantized = manifest.version, manifest.quantized
            space = EmbeddingSpace.from_model(entry, manifest)
            if options.texts:
                vectors = backend.embed_text(
                    options.texts,
                    options=InferenceOptions(batch_size=options.batch_size),
                )
            else:
                vectors = np.empty((0, spec.embed_dim), dtype=np.float32)
            BackendContract.create(model, embed_dim=space.embed_dim).embeddings(
                vectors, len(options.texts)
            )
            result = TextEmbedResult(
                embeddings=vectors,
                meta=TextEmbeddingMetadata(
                    model=entry.name,
                    model_version=version,
                    embedding_space=space,
                    texts=list(options.texts),
                ),
                model=entry.name,
                device=device,
            )
            if write:
                target = output or Path(f"{entry.name}_text_embeddings.{options.fmt}")
                data_path, meta_path = TextEmbeddingWriter().write(
                    result, target, fmt=options.fmt
                )
                result = result.model_copy(
                    update={"output_path": data_path, "meta_path": meta_path}
                )
            return result
        except BaseException as exc:
            error = type(exc).__name__
            raise
        finally:
            record_usage(
                command="embed-text",
                model=model,
                model_version=version,
                input_type="text",
                sensor_detected=None,
                chip_count=len(options.texts),
                device=device,
                quantized=quantized,
                duration_ms=int((time.monotonic() - started) * 1000),
                error=error,
            )
