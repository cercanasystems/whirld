"""Projected feature, ordering, validation and batching contracts for RemoteCLIP."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from whirld.core.options import InferenceOptions
from whirld.errors import BackendContractError
from whirld.models.base import InferenceContext
from whirld.models.remoteclip import RemoteCLIPBackend

if TYPE_CHECKING:
    from torch import Tensor

torch = pytest.importorskip("torch")


class FeatureModel:
    """Deterministic projected features whose rows do not depend on batch size."""

    def __init__(self, dimension: int) -> None:
        """Bind the architecture width and record actual inference batch sizes."""
        self.dimension = dimension
        self.logit_scale = torch.tensor(0.7)
        self.image_batches: list[int] = []
        self.text_batches: list[int] = []
        self.fault: str | None = None

    def _features(self, values: Tensor) -> Tensor:
        """Create known directions, optionally injecting one invalid output."""
        width = self.dimension + (self.fault == "width")
        features = values[:, None] + torch.arange(width)[None, :] + 1
        if self.fault == "rows":
            return features[:0]
        if self.fault == "zero":
            return torch.zeros_like(features)
        if self.fault == "integer":
            return features.long()
        if self.fault in {"nan", "inf", "overflow"}:
            features[0, 0] = {
                "nan": float("nan"),
                "inf": float("inf"),
                "overflow": 1e38,
            }[self.fault]
        return features

    def encode_image(self, pixels: Tensor) -> Tensor:
        """Expose projected image features while retaining batch observations."""
        self.image_batches.append(len(pixels))
        return self._features(pixels.mean(dim=(1, 2, 3)))

    def encode_text(self, tokens: Tensor) -> Tensor:
        """Expose projected text features with identity encoded by the tokenizer."""
        self.text_batches.append(len(tokens))
        return self._features(tokens.float().sum(dim=1))


def tokenize(texts: list[str]) -> Tensor:
    """Produce stable, distinct token identities independent of batch position."""
    return torch.tensor([[len(text), sum(text.encode("utf-8"))] for text in texts])


def backend(arch: str, dimension: int) -> tuple[RemoteCLIPBackend, FeatureModel]:
    """Inject a correctly sized model without model acquisition or extra imports."""
    model = FeatureModel(dimension)
    return (
        RemoteCLIPBackend(
            "remoteclip-test",
            "1",
            "cpu",
            arch=arch,
            model=model,
            tokenizer=tokenize,
            batch_size=2,
        ),
        model,
    )


@pytest.mark.parametrize(
    "arch,dimension", [("RN50", 1024), ("ViT-B-32", 512), ("ViT-L-14", 768)]
)
def test_projected_image_and_text_vectors(arch: str, dimension: int) -> None:
    """Every architecture exports its exact projected width, order and unit norm."""
    encoder, model = backend(arch, dimension)
    chips = np.random.default_rng(4).normal(size=(5, 3, 8, 8)).astype(np.float32)
    original = chips.copy()
    texts = ["forest", "water", "forest", "urban area", "farmland"]
    images = encoder.embed(chips)
    words = encoder.embed_text(texts)
    assert model.image_batches == model.text_batches == [2, 2, 1]
    for values in (images, words):
        assert values.shape == (5, dimension) and values.dtype == np.float32
        np.testing.assert_allclose(np.linalg.norm(values, axis=1), 1, atol=1e-6)
    raw = chips.mean(axis=(1, 2, 3))[:, None] + np.arange(dimension) + 1
    np.testing.assert_allclose(
        images, raw / np.linalg.norm(raw, axis=1, keepdims=True), rtol=1e-6, atol=1e-7
    )
    np.testing.assert_array_equal(words[0], words[2])
    assert not np.array_equal(words[0], words[1])
    np.testing.assert_array_equal(chips, original)
    image_context = InferenceContext(
        "sentinel-2-l2a", 10, options=InferenceOptions(batch_size=1)
    )
    np.testing.assert_allclose(encoder.embed(chips, image_context), images, atol=1e-7)
    np.testing.assert_allclose(
        encoder.embed_text(texts, options=InferenceOptions(batch_size=3)),
        words,
        atol=1e-7,
    )
    model.image_batches.clear()
    encoder.embed(chips)
    assert model.image_batches == [2, 2, 1]


def test_embedding_cosines_reproduce_existing_classification() -> None:
    """Reusable features preserve the classifier's original scaled-softmax math."""
    encoder, model = backend("ViT-B-32", 512)
    chips = np.random.default_rng(7).normal(size=(3, 3, 8, 8)).astype(np.float32)
    prompts = ["forest", "water", "developed land"]
    image_vectors = encoder.embed(chips)
    text_vectors = encoder.embed_text(prompts)
    logits = np.exp(model.logit_scale.item()) * (image_vectors @ text_vectors.T)
    probabilities = np.exp(logits - logits.max(axis=1, keepdims=True))
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(
        encoder.classify(chips, prompts), probabilities, atol=1e-6
    )


@pytest.mark.parametrize(
    "arch,dimension", [("RN50", 1024), ("ViT-B-32", 512), ("ViT-L-14", 768)]
)
def test_empty_embeddings_do_not_load(arch: str, dimension: int) -> None:
    """Unloaded models still return exact empty output shapes without imports."""
    encoder = RemoteCLIPBackend("empty", "1", "cpu", arch=arch)
    assert encoder.embed(np.empty((0, 3, 8, 8), np.float32)).shape == (0, dimension)
    assert encoder.embed_text([]).shape == (0, dimension)


@pytest.mark.parametrize("texts", [None, "forest", [""], ["forest", " "], [1]])
def test_invalid_text_rejected_before_loading(texts: object) -> None:
    """Invalid lists never silently drop rows or cause runtime acquisition."""
    encoder = RemoteCLIPBackend("invalid", "1", "cpu", arch="RN50")
    with pytest.raises(BackendContractError, match="nonblank"):
        encoder.embed_text(texts)  # type: ignore[arg-type]


def test_invalid_text_options_rejected_before_loading() -> None:
    """Direct callers must use the typed batching contract."""
    encoder = RemoteCLIPBackend("invalid", "1", "cpu", arch="RN50")
    with pytest.raises(BackendContractError, match="InferenceOptions"):
        encoder.embed_text(["forest"], options={"batch_size": 1})  # type: ignore[arg-type]


@pytest.mark.parametrize("operation", ["embed", "embed_text"])
@pytest.mark.parametrize(
    "fault", ["width", "rows", "zero", "integer", "nan", "inf", "overflow"]
)
def test_bad_projected_features_rejected_and_batching_recovers(
    operation: str, fault: str
) -> None:
    """Malformed outputs fail before normalization; request defaults survive errors."""
    encoder, model = backend("RN50", 1024)
    model.fault = fault
    chips = np.ones((5, 3, 8, 8), np.float32)
    texts = ["forest"] * 5
    with pytest.raises(BackendContractError):
        if operation == "embed":
            encoder.embed(
                chips,
                InferenceContext("test", 10, options=InferenceOptions(batch_size=1)),
            )
        else:
            encoder.embed_text(texts, options=InferenceOptions(batch_size=1))
    model.fault = None
    model.image_batches.clear()
    model.text_batches.clear()
    if operation == "embed":
        result = encoder.embed(chips)
        assert model.image_batches == [2, 2, 1]
    else:
        result = encoder.embed_text(texts)
        assert model.text_batches == [2, 2, 1]
    assert result.shape == (5, 1024)
