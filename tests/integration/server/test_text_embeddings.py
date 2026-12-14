"""JSON text inference shares the HTTP service's warm, off-loop model owner."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import NoReturn

import numpy as np
import pytest
from fastapi.testclient import TestClient

from tests.fixtures.text_embeddings import FixtureTextBackend, bind_text_models
from whirld.core.fetch import ModelStore
from whirld.core.options import InferenceOptions
from whirld.core.session import ModelSession
from whirld.models.base import InferenceContext
from whirld.server.app import create_app
from whirld.server.inference import InferenceService


def test_text_rest_uses_warm_session_and_offloop_encoder(
    whirld_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ordered JSON vectors come from one cached backend on a worker thread."""
    loaded = bind_text_models(monkeypatch)
    session = ModelSession(device="cpu")
    session.get("remoteclip", operation="embed_text")
    backend = loaded["remoteclip"]
    encode = FixtureTextBackend.embed_text

    def offloop(
        owner: FixtureTextBackend,
        texts: list[str],
        *,
        options: InferenceOptions | None = None,
    ) -> np.ndarray:
        """Fail if blocking encoder code executes on FastAPI's event loop."""
        with pytest.raises(RuntimeError, match="no running event loop"):
            asyncio.get_running_loop()
        return encode(owner, texts, options=options)

    def unexpected(*args: object, **kwargs: object) -> NoReturn:
        """Warm text requests must not inspect an installation again."""
        raise AssertionError("warm REST text call re-read the manifest")

    monkeypatch.setattr(FixtureTextBackend, "embed_text", offloop)
    monkeypatch.setattr(ModelStore, "load_manifest", unexpected)
    with TestClient(create_app(service=InferenceService(session))) as client:
        response = client.post(
            "/embed/text",
            json={"model": "remoteclip", "texts": ["forest", "water"], "batch_size": 1},
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["texts"] == ["forest", "water"]
        assert np.asarray(body["embeddings"]).shape == (2, 512)
        assert body["embedding_space"]["architecture"] == "ViT-B-32"
        assert not {"crs", "sensor", "chips"} & body.keys()
        assert client.get("/health").json()["models_loaded"] == ["remoteclip"]
    assert backend.calls == [(["forest", "water"], 1)]
    assert session.loaded == []


@pytest.mark.parametrize(
    "payload",
    [
        {"model": "remoteclip", "texts": [" "]},
        {"model": "remoteclip", "texts": [1]},
        {"model": "remoteclip", "texts": "forest"},
        {"model": "remoteclip", "texts": ["forest"], "batch_size": 0},
        {"model": "remoteclip", "texts": ["forest"], "unexpected": True},
        {"model": "clay-v1", "texts": ["forest"]},
    ],
)
def test_text_rest_rejects_bad_or_unsupported_input_before_loading(
    payload: dict[str, object], whirld_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HTTP422 validation/capability errors cannot reach installation I/O."""

    def unexpected(*args: object, **kwargs: object) -> NoReturn:
        """Expose any manifest read attempted for a rejected HTTP request."""
        raise AssertionError("invalid REST text input read an installation")

    monkeypatch.setattr(ModelStore, "load_manifest", unexpected)
    with TestClient(create_app(device="cpu")) as client:
        response = client.post("/embed/text", json=payload)
        assert response.status_code == 422, response.text


def test_models_report_each_operation_without_reclassifying_remoteclip(
    whirld_home: Path,
) -> None:
    """Clients discover vector dimensions while existing category stays stable."""
    with TestClient(create_app(device="cpu")) as client:
        response = client.get("/models")
        assert response.status_code == 200
        models = {entry["name"]: entry for entry in response.json()["models"]}
        model = models["remoteclip-rn50"]
        assert model["category"] == "classification"
        assert model["operations"] == ["classify", "embed", "embed_text"]
        assert model["outputs"]["embed"]["embed_dim"] == 1024
        assert model["outputs"]["embed_text"]["normalization"] == "l2"
        assert models["clay-v1"]["operations"] == ["embed"]
        schema = client.get("/openapi.json").json()
        request = schema["paths"]["/embed/text"]["post"]["requestBody"]
        assert "application/json" in request["content"]


def test_image_and_text_rest_share_one_loaded_projection_space(
    s2_tif: Path, whirld_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Image/text requests reuse one backend with matching space provenance."""
    loaded = bind_text_models(monkeypatch)
    session = ModelSession(device="cpu")

    def image_vectors(
        owner: FixtureTextBackend,
        chips: np.ndarray,
        context: InferenceContext | None = None,
    ) -> np.ndarray:
        """Return normalized fixture vectors after the real RGB raster pipeline."""
        assert chips.dtype == np.float32 and chips.shape[1] == 3
        assert owner.dimension is not None
        result = np.zeros((chips.shape[0], owner.dimension), dtype=np.float32)
        result[:, 0] = 1.0
        return result

    monkeypatch.setattr(FixtureTextBackend, "embed", image_vectors)
    with TestClient(create_app(service=InferenceService(session))) as client:
        image = client.post(
            "/embed",
            files={"file": ("scene.tif", s2_tif.read_bytes(), "image/tiff")},
            data={"model": "remoteclip", "format": "json"},
        )
        assert image.status_code == 200, image.text
        backend = loaded["remoteclip"]
        text = client.post(
            "/embed/text", json={"model": "remoteclip", "texts": ["forest"]}
        )
        assert text.status_code == 200, text.text
        image_body, text_body = image.json(), text.json()
        assert image_body["embedding_space"] == text_body["embedding_space"]
        assert image_body["crs"] and image_body["chips"]
        assert not {"crs", "chips", "sensor"} & text_body.keys()
        assert loaded["remoteclip"] is backend
        assert session.get("remoteclip", operation="embed_text").backend is backend
        assert backend.calls == [(["forest"], None)]
