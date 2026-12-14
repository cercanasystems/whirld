"""Opt-in comparison of actual projected vectors with independent OpenCLIP calls."""

from __future__ import annotations

import gc
import hashlib
import json
import os
from importlib.resources import files
from pathlib import Path

import numpy as np
import pytest

_HOME_ENV = "WHIRLD_TEST_REMOTECLIP_EMBEDDINGS_HOME"


@pytest.mark.skipif(
    not os.environ.get(_HOME_ENV), reason=f"set {_HOME_ENV} to installed weights"
)
@pytest.mark.parametrize(
    "name,dimension",
    [("remoteclip-rn50", 1024), ("remoteclip", 512), ("remoteclip-vit-l14", 768)],
)
def test_real_projected_vectors_and_classification(
    name: str,
    dimension: int,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Real public APIs reproduce raw encoder features, order and classifier math.

    Checkpoints must already be installed; this test never downloads them. The
    bundled hash-pinned real Sentinel-2 sample avoids remote-data variability.
    The oracle independently prepares RGB chips and loads OpenCLIP with strict
    checkpoint coverage. It does not call Whirld's encoder or normalization helper.
    """
    torch = pytest.importorskip("torch")
    open_clip = pytest.importorskip("open_clip")
    rasterio = pytest.importorskip("rasterio")
    import whirld
    from whirld.core.fetch import ModelStore

    monkeypatch.setenv("WHIRLD_HOME", os.environ[_HOME_ENV])
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        store = ModelStore()
        entry = store.registry.get(name)
        manifest = store.load_manifest(name)
        checkpoint = store.paths.model_file(name, manifest.weights_file)
        with checkpoint.open("rb") as handle:
            assert (
                hashlib.file_digest(handle, "sha256").hexdigest()
                == entry.distribution.sha256
            )
        sample = Path(str(files("whirld.demo").joinpath("data/starter-rgb.tif")))
        assert (
            hashlib.sha256(sample.read_bytes()).hexdigest()
            == "c058a03a0da3efe368c5517b2eb5c8778cab31bb219ab4b345579665971aca4e"
        )
        with rasterio.open(sample) as source:
            pixels = source.read(masked=True).astype(np.float32)
        means = np.asarray(entry.band_contract.normalization.mean, np.float32)[
            :, None, None
        ]
        stds = np.asarray(entry.band_contract.normalization.std, np.float32)[
            :, None, None
        ]
        normalized = (
            ((pixels * np.float32(0.0001) - means) / stds)
            .filled(entry.band_contract.nodata_fill)
            .astype(np.float32)
        )
        chips = np.stack(
            [
                normalized[:, row : row + 224, col : col + 224]
                for row in (0, 224)
                for col in (0, 224)
            ]
        )
        prompts = [
            "a satellite image of forest",
            "a satellite image of water",
            "a satellite image of farmland",
            "a satellite image of forest",
        ]
        official = open_clip.create_model_and_transforms(
            entry.model_name, pretrained=None, pretrained_hf=False
        )[0].eval()
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        coverage = official.load_state_dict(state, strict=True)
        assert not coverage.missing_keys and not coverage.unexpected_keys
        del state
        tokenizer = open_clip.get_tokenizer(entry.model_name)
        with torch.no_grad():
            images = official.encode_image(torch.from_numpy(chips)).float()
            words = official.encode_text(tokenizer(prompts)).float()
            images /= images.norm(dim=-1, keepdim=True)
            words /= words.norm(dim=-1, keepdim=True)
            expected_images = images.numpy().copy()
            expected_words = words.numpy().copy()
            expected_scores = (
                (official.logit_scale.exp() * (images @ words.T))
                .softmax(dim=-1)
                .numpy()
                .copy()
            )
        del official, images, words
        gc.collect()

        eager = whirld.embed(
            sample,
            model=name,
            sensor="sentinel-2-l2a",
            device="cpu",
            batch_size=3,
            no_warnings=True,
            write=False,
        )
        text = whirld.embed_text(
            prompts, model=name, device="cpu", batch_size=3, write=False
        )
        assert eager.embeddings.shape == text.embeddings.shape == (4, dimension)
        np.testing.assert_allclose(
            eager.embeddings, expected_images, rtol=1e-4, atol=1e-5
        )
        np.testing.assert_allclose(
            text.embeddings, expected_words, rtol=1e-4, atol=1e-5
        )
        np.testing.assert_allclose(
            text.embeddings[0], text.embeddings[3], rtol=1e-4, atol=1e-5
        )
        for vectors in (eager.embeddings, text.embeddings):
            assert vectors.dtype == np.float32
            np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-6)
        classifier = whirld.classify(
            sample,
            model=name,
            sensor="sentinel-2-l2a",
            query=prompts,
            top_k=4,
            device="cpu",
            no_warnings=True,
        )
        np.testing.assert_allclose(
            classifier.scores, expected_scores, rtol=1e-4, atol=1e-5
        )
        for batch_size in (1, 3):
            streamed = whirld.embed_to_disk(
                sample,
                model=name,
                sensor="sentinel-2-l2a",
                device="cpu",
                batch_size=batch_size,
                no_warnings=True,
                output=tmp_path / f"{name}-{batch_size}.npy",
            )
            np.testing.assert_allclose(
                np.load(streamed.output_path), expected_images, rtol=1e-4, atol=1e-5
            )
            metadata = json.loads(streamed.meta_path.read_text())
            assert metadata["chips"] == [chip.model_dump() for chip in eager.chips]
            assert metadata["embedding_space"] == eager.meta["embedding_space"]
            assert metadata["embedding_space"]["checkpoint_sha256"] == manifest.sha256
        report = {
            "model": name,
            "dimension": dimension,
            "chip_count": 4,
            "image_max_abs_error": float(
                np.max(np.abs(eager.embeddings - expected_images))
            ),
            "text_max_abs_error": float(
                np.max(np.abs(text.embeddings - expected_words))
            ),
            "classification_max_abs_error": float(
                np.max(np.abs(classifier.scores - expected_scores))
            ),
            "checkpoint_sha256": manifest.sha256,
        }
        (tmp_path / f"{name}-proof.json").write_text(json.dumps(report, indent=2))
    finally:
        torch.set_num_threads(previous_threads)
