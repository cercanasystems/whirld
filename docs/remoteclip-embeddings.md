# Reusable RemoteCLIP image and text embeddings

These operations are included in **Whirld 0.5.0**. Install the published wheel
below or follow the [quickstart](quickstart.md).
Existing `classify` behavior and model/checkpoint identities are preserved.

The same RemoteCLIP checkpoint can encode image chips and text descriptions into
a shared feature space. Store image vectors once, then compare other image chips
or new descriptions without repeating image inference. Whirld provides feature
extraction and spatial metadata; applications own searching and indexing results.

| Model | Architecture | Vector width | Checkpoint size |
|---|---|---:|---:|
| `remoteclip-rn50` | RN50 | 1024 | 408.4 MB |
| `remoteclip` | ViT-B/32 | 512 | 605.2 MB |
| `remoteclip-vit-l14` | ViT-L/14 | 768 | 1710.6 MB |

Both image and text outputs are projected, L2-normalized float32 vectors. The
dot product of two unit vectors is cosine similarity. Classification additionally
applies the checkpoint's learned logit scale and softmax over the supplied prompts.
Embedding similarity itself is not a probability or a calibrated land-cover score.

## Install and acquire weights

Install Python 3.13.7 and the pinned CPU runtime in a new directory with uv:

```bash
uv venv --python 3.13.7 .venv
uv pip install --python .venv/bin/python --torch-backend cpu \
  -r https://raw.githubusercontent.com/cercanasystems/whirld/da59e7dd828f784103e40507d391032eea7ed940/requirements-quickstart.txt \
  'whirld[remoteclip] @ https://github.com/cercanasystems/whirld/releases/download/v0.5.0/whirld-0.5.0-py3-none-any.whl'
.venv/bin/whirld pull remoteclip-rn50
.venv/bin/whirld info remoteclip-rn50
```

Weights download separately and are checksum verified. Image embedding, text
embedding and classification share the same installed checkpoint. Other providers
report an unsupported-operation domain error for text embedding before loading a
model. `info` exposes supported operations and their output contracts.

## Encode the Leonardtown scene and prompts

The public Sentinel-2 L2A scene below was acquired on 2024-08-27 and covers
Leonardtown, Maryland. Its geographic crop is in longitude/latitude EPSG:4326.
The image path selects RGB bands and preserves STAC scale/offset, nodata and
chip geometry using the same preparation as RemoteCLIP classification.

```bash
.venv/bin/whirld embed \
  'https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items/S2A_18SUH_20240827_0_L2A' \
  --model remoteclip-rn50 --sensor sentinel-2-l2a \
  --bbox=-76.67,38.26,-76.60,38.32 \
  --stream --batch-size 1 --device cpu \
  --output leonardtown-rn50.npy

.venv/bin/whirld embed-text --model remoteclip-rn50 \
  --text 'a satellite image of forest' \
  --text 'a satellite image of water' \
  --text 'a satellite image of developed land' \
  --batch-size 2 --device cpu --output landscape-prompts.npy
```

The image command writes one vector per chip and a geographic metadata sidecar.
The text command writes one vector per supplied string, in the same order, and
a metadata sidecar containing the ordered strings. Text metadata has no invented
geographic footprints. Sidecars contain an `embedding_space` identity including
architecture, source revision, checkpoint hash, registry fingerprint, normalization
and vector width. Text contents are saved in requested outputs, not usage logs.

OpenCLIP tokenization uses a 77-token context including start/end tokens and
truncates longer text, matching classification. Blank and non-string entries are
rejected; strings are never silently removed. An empty Python list returns an
empty `(0, width)` array after installation/provenance checks, without loading
the model. Per-call batching does not change the resident backend's defaults.

## Compare vectors in Python

```python
import json
import logging
from pathlib import Path

import numpy as np

images = np.load("leonardtown-rn50.npy", mmap_mode="r")
prompts = np.load("landscape-prompts.npy")
image_meta = json.loads(Path("leonardtown-rn50_meta.json").read_text())
text_meta = json.loads(Path("landscape-prompts_meta.json").read_text())
assert image_meta["embedding_space"] == text_meta["embedding_space"]

# Rows are image chips; columns follow the supplied prompt order.
similarities = images @ prompts.T
best_forest_chip = int(np.argmax(similarities[:, 0]))
logging.basicConfig(level=logging.INFO)
logging.info(
    "Best forest match: %s, similarity %.4f",
    image_meta["chips"][best_forest_chip],
    similarities[best_forest_chip, 0],
)
```

Chip bounds in image metadata use its declared scene CRS. The result identifies
the chip most similar to the forest prompt within this crop; inspect the imagery
to assess whether it is useful. For large collections, compute similarities in
batches rather than retaining a complete image-by-prompt matrix.

The Python API exposes `whirld.embed(...)`, `whirld.embed_to_disk(...)` and
`whirld.embed_text([...], model='remoteclip-rn50', write=False)`. REST retains
multipart `POST /embed` for images and adds JSON `POST /embed/text` with `model`,
`texts` and optional `batch_size`. Both use the service's shared model session and
inference admission controls. REST image streaming remains deferred.

## Compatibility and interpretation

- Compare vectors from the same checkpoint and preprocessing contract. Equal
  dimensions across different model families do not imply compatible spaces.
  Existing Clay vectors cannot be compared directly with RemoteCLIP text vectors.
- RemoteCLIP uses 224-pixel RGB chips at the registry's 10 m target resolution:
  approximately 2.24 km square for Sentinel-2. Partial edges are padded as usual.
- Sentinel-2 reflectance-to-RGB preparation is approximate relative to the RGB
  imagery used during training. No retrieval or land-cover accuracy is implied.
- Image streaming retains the existing grid restrictions and bounded raster/batch
  budgets. Total memory includes model/framework and source decoder buffers.
- Cached registry YAMLs retain their primary classification output. The trusted
  provider derives additional operation contracts without rewriting cached entries
  or creating duplicate model installations.

The authors demonstrate projected image/text encoding and retrieval in the
[official RemoteCLIP repository](https://github.com/ChenDelong1999/RemoteCLIP).
Checkpoint provenance and preprocessing details are in the
[model variant guide](model-variants.md).

## Verification

Unit tests cover architecture widths, feature validation, unit norms, empty
inputs, duplicate/order preservation, per-call batching and recovery after errors.
The opt-in actual-weight comparison uses the bundled hash-pinned Sentinel-2 sample
and independently loaded OpenCLIP encoders. To run after pulling all three models:

```bash
WHIRLD_TEST_REMOTECLIP_EMBEDDINGS_HOME="$HOME/.whirld" \
  .venv/bin/python -m pytest tests/integration/models/test_remoteclip_embeddings_real.py
```

It compares projected image/text vectors and classification probabilities with
the independent encoder, plus eager/streaming batches 1 and 3. These checks
establish execution and numerical agreement; they do not establish retrieval
quality or performance on other hardware.

### Recorded CPU verification — 2026-12-14

All three pinned checkpoints passed on Python 3.13.7 with two Torch threads and
the bundled real, masked Sentinel-2 sample. Comparisons use rtol=1e-4/atol=1e-5;
batch-size changes can produce small floating-point differences.

| Model | Maximum image-vector error | Maximum text-vector error | Classification probability error |
|---|---:|---:|---:|
| `remoteclip-rn50` | 0 | 3.02e-7 | 0 |
| `remoteclip` | 0 | 1.41e-7 | 0 |
| `remoteclip-vit-l14` | 2.38e-7 | 8.01e-8 | 0 |

Streaming batches 1 and 3 retain exact eager chip geometry and embedding-space
identity. The documented Leonardtown RN50 CLI additionally processed real remote
STAC/COG data into 12 vectors, and the three-prompt command produced a compatible
12-by-3 cosine matrix. Full normal suite: 1542 passed, 15 skipped, 93.75% coverage;
the three opt-in checkpoint comparisons were executed separately.
