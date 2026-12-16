"""Whirld — local-first geospatial foundation models (the Ollama for geospatial).

Public Python API (mirrors the CLI surface, PRD section 14)::

    import whirld

    whirld.pull("clay-v1")
    result = whirld.embed("scene.tif", model="clay-v1")
    result.embeddings  # np.ndarray, shape (n_chips, embed_dim)
    result.chips       # list of chip metadata with bounding boxes

    fc = whirld.classify("scene.tif", model="remoteclip", query="solar farm")
    fc.feature_collection  # GeoJSON FeatureCollection of per-chip scores

Imports are lazy: ``import whirld`` does not import numpy, rasterio, or torch.
Those are pulled in only when an operation actually runs, keeping startup fast.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ._version import __version__

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .api import (
        ClassifyResult,
        DiskClassifyResult,
        DiskEmbedResult,
        DiskSegmentResult,
        EmbedResult,
        SegmentResult,
        TextEmbedResult,
        classify,
        classify_to_disk,
        embed,
        embed_text,
        embed_to_disk,
        pull,
        segment,
        segment_to_disk,
    )
    from .core.options import CogOptions

__all__ = [
    "__version__",
    "CogOptions",
    "pull",
    "embed",
    "embed_to_disk",
    "embed_text",
    "classify",
    "classify_to_disk",
    "segment",
    "segment_to_disk",
    "EmbedResult",
    "DiskEmbedResult",
    "TextEmbedResult",
    "ClassifyResult",
    "DiskClassifyResult",
    "SegmentResult",
    "DiskSegmentResult",
]

_PUBLIC = {
    "pull",
    "embed",
    "embed_to_disk",
    "embed_text",
    "classify",
    "classify_to_disk",
    "segment",
    "segment_to_disk",
    "EmbedResult",
    "DiskEmbedResult",
    "TextEmbedResult",
    "ClassifyResult",
    "DiskClassifyResult",
    "SegmentResult",
    "DiskSegmentResult",
}


def __getattr__(name: str) -> Any:
    """Lazily resolve public API symbols from :mod:`whirld.api`.

    Args:
        name: Attribute being accessed on the ``whirld`` package.

    Returns:
        The resolved attribute.

    Raises:
        AttributeError: The attribute is not part of the public API.
    """
    if name == "CogOptions":
        from .core.options import CogOptions

        return CogOptions
    if name in _PUBLIC:
        from . import api

        return getattr(api, name)
    raise AttributeError(f"module 'whirld' has no attribute '{name}'")
