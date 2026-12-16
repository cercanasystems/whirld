"""Typed JSON adapter for POST /embed/text, with no raster-upload boundary."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from ...io.text_embedding import TextEmbeddingDocument
from ..dependencies import get_inference_service
from ..inference import InferenceService
from ..schemas import TextEmbedRequest

router = APIRouter()


@router.post("/embed/text", response_model=TextEmbeddingDocument)
async def embed_text_endpoint(
    request: TextEmbedRequest,
    service: Annotated[InferenceService, Depends(get_inference_service)],
) -> TextEmbeddingDocument:
    """Validate JSON and delegate text encoding to the owned async service.

    Args:
        request: Typed ordered text/model/batch options.
        service: Application-scoped service owning worker admission and models.

    Returns:
        Ordered normalized vectors and checkpoint-specific metadata, without
        invented geographic fields.

    Raises:
        WhirldError: Domain errors are mapped by the application's HTTP handler.
    """
    return await service.embed_text(request)
