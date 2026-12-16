# Releases

## Published 0.5.0

[Whirld 0.5.0](https://github.com/cercanasystems/whirld/releases/tag/v0.5.0)
was published on **2026-12-16 at 09:45:04 UTC**, after manual merge of PR #37
and explicit publication approval. The annotated tag object
`fb37db34f6d49cebf64b2832f06bb3b406391c27` peels to approved merge
`da59e7dd828f784103e40507d391032eea7ed940`. Merged-main CI is green, and that
merge's tree equals the tested preparation PR head. PyPI publication is separate.

This release adds reusable RemoteCLIP image/text embeddings while preserving
classification probabilities, existing checkpoints and dependency pins. See the
[changelog](../CHANGELOG.md) and [embedding guide](remoteclip-embeddings.md).

### Published 0.5.0 asset verification

All three public downloads, including `SHA256SUMS`, independently match the
sealed final artifacts byte for byte. Public checksum verification passes:

| Asset | SHA-256 |
|---|---|
| `whirld-0.5.0-py3-none-any.whl` | `508d18bab1fd11adb22571442bb9ebf3b57bdee03d71f00fcc5d566a31a0cf34` |
| `whirld-0.5.0.tar.gz` | `cbdd648a052b6922b6f9e5182c8d80ec3a6f9998cd5f6047a2b7f5f8b7b781e2` |

Final artifacts were built source first, then wheel from that archive, in a clean
detached worktree of the exact approved merge. Metadata, licenses/notices,
registry/schema, sample/profile and runtime resources match approved source;
secrets, caches and model weights are excluded. Every wheel member also equals
the tested candidate's uncompressed bytes. Fresh final wheel/source base installs
pass dependency/version/origin/lazy-import and archive clean-room checks. The
final pinned starter's doctor/demo/text commands pass; scores/geometry, text
vectors and preview PNG bytes match the tested candidate.

Both advertised public-wheel uv and Python-created pip quickstarts also pass in
fresh external Python 3.13.7 environments. Runtime/distribution versions are
0.5.0, imports resolve to site-packages, all 50 selected CPU pins match and
development/server/Prithvi packages are absent. Both dependency checks and all
doctor checks pass, with zero model-weight download required for the verified
cached RN50. All 112 installed package members match the downloaded wheel bytes;
pip's recorded archive hash matches the sealed wheel, while uv's URL-only origin
is backed by the independent installed-byte comparison.

Both public installations reproduce the final baseline's complete four-feature
scores/geometry, sample TIFF and preview PNG. The water text embedding is a
unit-normalized float32 1×1024 vector, bit-identical to the final baseline, with
matching metadata except timestamp. Internal demo times are 2.38 s (uv) and
2.33 s (pip), with dependency/model caches; these are execution/parity checks,
not cold-install, accuracy or GPU-performance measurements.

### Install 0.5.0 from release assets

Download wheel, source distribution and checksums from the
[0.5.0 release](https://github.com/cercanasystems/whirld/releases/tag/v0.5.0)
into one directory. Verify checksums before installation:

```bash
shasum -a 256 -c SHA256SUMS  # Linux: sha256sum -c SHA256SUMS
python3.13 -m venv .venv
.venv/bin/python -m pip install ./whirld-0.5.0-py3-none-any.whl
.venv/bin/python -m pip check
.venv/bin/python -c "import whirld; print(whirld.__version__)"
```

The source archive `whirld-0.5.0.tar.gz` is also installable. For actual model
execution, follow the published-wheel [quickstart](quickstart.md) and its pinned
CPU profile; the base package does not install model runtimes or weights.
Release builds can be reproduced from approved merge `da59e7d` using the source-
then-wheel commands below. Never replace published versioned assets with a
rebuild; final checksums identify the approved files.

## 0.5.0 candidate verification

**Historical preparation record.** The candidate added reusable RemoteCLIP
image/text embeddings from merged PR #36 (`8469bd6`). During preparation, 0.4.0
was the latest published release and its public quickstart was retained. That
stage created no release tag or assets. The author subsequently manually merged
PR #37 and explicitly approved the publication recorded above.

RN50, ViT-B/32 and ViT-L/14 share their existing classification checkpoints with
the new operations. Outputs are projected, L2-normalized float32 vectors with
architecture/checkpoint/preprocessing identities. Classification probabilities,
cached registry primary contracts and dependency pins remain unchanged. See the
[changelog](../CHANGELOG.md) and [embedding guide](remoteclip-embeddings.md).

### Build and install the candidate

Use Python 3.13.7 from the release-preparation checkout. Build a source archive
first, then build the wheel from it; verify local checksums before installation:

```bash
uv build --sdist --out-dir dist
uv build dist/whirld-0.5.0.tar.gz --wheel --out-dir dist
shasum -a 256 dist/whirld-0.5.0.tar.gz dist/whirld-0.5.0-py3-none-any.whl
```

From a new directory outside the checkout, substitute your built wheel's absolute
path below. The immutable CPU starter profile is unchanged from the merged source:

```bash
uv venv --python 3.13.7 .venv
uv pip install --python .venv/bin/python --torch-backend cpu \
  -r https://raw.githubusercontent.com/cercanasystems/whirld/8469bd67728bbdb16c4575f521f2e0337f6cf867/requirements-quickstart.txt \
  '/absolute/path/to/dist/whirld-0.5.0-py3-none-any.whl[remoteclip]'
.venv/bin/whirld doctor
.venv/bin/whirld demo --output quickstart-results
.venv/bin/whirld embed-text --model remoteclip-rn50 \
  --text 'a satellite image of water' --device cpu --output prompts.npy
```

The same candidate wheel/profile can be installed with Python-created venv/pip:

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  -r https://raw.githubusercontent.com/cercanasystems/whirld/8469bd67728bbdb16c4575f521f2e0337f6cf867/requirements-quickstart.txt \
  '/absolute/path/to/dist/whirld-0.5.0-py3-none-any.whl[remoteclip]'
.venv/bin/python -m pip check
.venv/bin/whirld doctor
.venv/bin/whirld demo --output quickstart-results
.venv/bin/whirld embed-text --model remoteclip-rn50 \
  --text 'a satellite image of water' --device cpu --output prompts.npy
```

Model weights download separately (408.4 MB for RN50). Cached weights are verified
and reused. Base wheel/source installations do not install model runtimes; the
source archive also includes `scripts/clean_room_test.py`. Candidate archives can
have different timestamps from the eventual final assets. Their checksums are
local verification evidence, not proof of publication.

### 0.5.0 verification results

Verified on **2026-12-16**, with Python 3.13.7. Full suite:
**1,542 passed / 15 skipped, 93.75% coverage**. Black (231 files), Ruff, mypy
(100 files including examples/scripts), all seven registry documents and merged
implementation CI pass. Three opt-in actual-weight RemoteCLIP cases also pass
separately: projected image/text vectors agree with independent OpenCLIP calls
within the documented tolerances, classification probability error is zero,
and eager/streaming batch geometry and feature-space identities agree.

The wheel built from the source archive reports 0.5.0, Python >=3.13.7,
Apache-2.0 and the project URLs. Independent inspection confirms every runtime
resource matches source, including registry/schema, sample/notice, starter
profile and vendored licenses/provenance. The source contains guides, examples,
profiles and the clean-room script; neither artifact contains secrets, caches
or model weights. Only the version changes in runtime source relative to merged
main; dependency pins and checkpoints are unchanged.

Fresh external base wheel and source installations pass dependency checks,
runtime/distribution version and site-packages origin checks, lazy imports and
the archive's installed clean-room workflows. Optional model/server libraries
and development tools are absent. A separate installed HTTP COG fixture verifies
bit-identical local/eager/disk reference embeddings (9×512), classification
GeoJSON and segmentation mask/grid/nodata parity. Classification/segmentation
use deterministic fixture backends with real curated contracts, readers,
preparation and writers. Six distinct request paths produce 16 ranged GETs;
this is routing/output coverage, not model-quality or memory/bandwidth evidence.

Both documented candidate starter paths pass in fresh uv and Python-created
pip environments outside the checkout. All 50 selected CPU-profile pins match;
imports resolve to site-packages and developer/server/Prithvi packages are absent.
Dependency checks and doctor pass. Real RN50 image embeddings are 4×1024 and
the documented text embedding is 1×1024, finite float32 with unit norms and
matching feature-space metadata. Eager/disk image embeddings are bit-identical.
Both demos reproduce the complete feature scores/geometry and embedded preview
PNG bytes of a freshly installed published 0.4.0 baseline. Verified cached RN50
weights are reused; some pinned runtime dependencies needed network downloads.
These are execution/parity checks, not cold-install benchmarks or GPU claims.

All three real-world example entry points pass with actual CPU weights, two
Torch threads and new output directories:

| Example | Elapsed | Independently checked result |
|---|---:|---|
| Clay v1.5 similarity | 124.04 s | 16×1024 float32 vectors; recomputed cosine ranking 5/2/4/9/8 and WGS84 footprints. |
| RemoteCLIP classification | 96.26 s | 16 four-prompt normalized score vectors and matching unique chip geometry. |
| Prithvi burn scar | 8.11 s | 512×512 grid/mask/nodata; 208,989 burned of 262,144 valid pixels. |

Image examples include fresh public STAC/COG reads. Clay and RemoteCLIP reuse
verified cached weights; the 1.30 GB BurnScars checkpoint was downloaded and
verified separately, outside the inference timings. An isolated Clay home uses
the existing verified weight bytes with current bundled registry/manifest
metadata; the user's older model home is untouched. Preview PNGs are visually
inspected, with embedded imagery, labels and footprints checked independently.
Prior complete standalone example arrays were unavailable; rank/count agreement
does not imply byte parity with those missing outputs.

The four-case labeled evaluation passes offline using verified retained data.
All prediction TIFFs are byte-identical to the retained baseline; independently
recomputed counts/metrics give IoU **0.7459745 validation / 0.8400137 test** with
prediction coverage 1.0. This remains a small fixed burn-scar evaluation rather
than a claim about other scenes, retrieval quality or model families.

## Published 0.4.0

[Whirld 0.4.0](https://github.com/cercanasystems/whirld/releases/tag/v0.4.0)
was published on **2026-11-30 at 10:58:23 UTC**, after manual merge of PR #34 and
explicit publication approval. Its annotated `v0.4.0` tag resolves to approved
commit `99a500df11e94e919dbe2c35bf61bb9c92c1bcb1`. PyPI publication is separate
and is not included in this GitHub release.

Version 0.4.0 groups local raster streaming (PR #30), labeled evaluation (#31),
installed doctor/demo (#32), and provider contract consistency (#33). See the
[changelog](../CHANGELOG.md) for compatibility notes. In particular,
unsupported operations use `UnsupportedOperationError` (CLI 7 / HTTP 422), and
malformed metadata or normalized float32 NCHW/backend output contracts fail
earlier; valid inference math and output formats remain unchanged.

The package version comes from `src/whirld/_version.py`; setuptools resolves it
without importing the inference stack.

## Published asset verification

The published annotated tag object is
`c46fe17a880ce5da045af7c7c8bd422296cf496f`; it peels to the approved commit
above. Public wheel, source distribution and `SHA256SUMS` downloads match the
sealed final artifacts byte for byte. The distribution SHA-256 values are:

| Asset | SHA-256 |
|---|---|
| `whirld-0.4.0-py3-none-any.whl` | `a16f46fab9c0d772473693d351664ce0a79bf9e5d741bac84258244a583f41a2` |
| `whirld-0.4.0.tar.gz` | `917ec05136cc04fb22a68fb08d47a35325ef11d23a594f91c0e4e1430a7cefb8` |

Both exact public-wheel uv and pip quickstart commands passed in separate fresh
Python 3.13.7 `.venv` environments outside the checkout. Runtime/distribution
versions are 0.4.0, imports resolve to each environment's `site-packages`, all 50
starter-profile pins match, and no development/server/Prithvi packages are
installed. Dependency checks and doctor pass. Installed origins identify the
public wheel URL; pip verifies its archive hash, while uv's installed package
bytes were independently compared with the sealed wheel.

Both real RN50 demos produce four features with scores, geometry, ranking and
preview PNG bytes/pixels identical to the retained baseline. Sample/checkpoint
identities match their pins. Dependencies came from existing caches and the
verified checkpoint was copied into each isolated model home; no weights were
downloaded. This verifies installed execution and output parity, not cold setup
time, prediction accuracy or GPU performance.

Historical preparation and model checks below remain labeled separately; their
archive installers and timings describe the candidate rather than the published
wheel installation.

## Candidate verification

Candidate checks use Python 3.13.7 and immutable source revision
`b817fe333be33a6ce96d417915a39a323e2aae37` for the original remote archive
installer. The release-preparation tree added documentation and this record;
its only runtime-source change from the preceding main was the version.

The full suite passes **1,472 tests / 12 skipped, 93.53% coverage**. Black (217
files), Ruff, mypy (91 files including scripts), all seven registry documents and
diff checks pass. Recompiling the universal CPU starter profile under its existing
constraints reproduces the exact pinned profile; no dependencies were changed.

A wheel built from the source distribution reports version 0.4.0, Python
>=3.13.7 and the Apache-2.0 license. Package resources and license/notices match
the source bytes; the source archive includes guides, examples, profiles and the
pinned baseline, excluding caches, secrets and weights. Separate fresh 25-package
base environments installed from wheel and source pass dependency checks and the
source archive's clean-room smoke outside the checkout.

Both fresh base installations also pass controlled HTTP-range COG routing checks
for all three public eager/disk workflows. The actual reference encoder produces
bitwise-equal local/HTTP eager/HTTP disk embeddings (9 × 512), with matching
geometry/metadata apart from timestamps. Classification and segmentation use
synthetic inference backends in these base-only checks, retaining real curated
capabilities, source readers, preprocessing and writers: eager/disk GeoJSON and
100 × 100 mask/grid/nodata outputs match exactly. The installed environments
contain no Torch, OpenCLIP, TerraTorch, FastAPI or pytest. Each observes 16 ranged
GETs across six HTTP API calls; these fixtures read the full extent, so this is
routing/output coverage, not a bandwidth or memory benchmark. Actual trained-model
inference is verified separately below.

The candidate uv remote archive/profile quickstart also passed in a fresh external
`.venv`, reusing dependency and verified model caches. Installed metadata, runtime
version, `site-packages` location and PEP 610 archive identity are correct; no
development/server/Prithvi packages are present. Doctor reports zero weight
download required. Actual RN50 scores and geometry match the prior baseline
apart from application version; preview PNG bytes are identical. uv reports 51
packages resolved in 2.14 s, three prepared in 0.27 s and 51 installed in 0.40 s;
these are internal phases, not total wall time or cold-install estimates.

The candidate pip archive/profile commands passed in a fresh
external `.venv` on macOS ARM64. Installed runtime and distribution versions are
both 0.4.0; imports resolve to that environment's `site-packages`, PEP 610 records
the pinned archive, and `pip check` passes. No development tools, server packages
or Prithvi runtime are installed.

| Candidate pip check | Elapsed |
|---|---:|
| Create `.venv` with an existing Python 3.13.7 | 0.97 s |
| Install remote archive/profile with an existing pip download cache | 23.04 s |
| Doctor with verified cached RN50 weights | 16.52 s |
| Real four-chip demo command with cached weights | 2.53 s |

The demo's internal elapsed time is 2.09 s. These measurements exclude
interpreter provisioning, model acquisition and a failed preliminary sandbox DNS
probe. Independent checks confirm the sample/checkpoint pins, finite normalized
scores, ranking, geometry and preview pixels; outputs match the previous baseline
apart from application version. They establish execution/parity, not prediction
accuracy or GPU performance.

The three documented real-world example entry points also passed on the 0.4.0
source runtime with CPU inference and verified cached model weights. The image
examples made fresh public STAC/COG reads; timings include their data access and
output publication and can vary with network/cache conditions.

| Real workflow | Elapsed | Independent output check |
|---|---:|---|
| Clay v1.5 similarity | 45.18 s | All 16 × 1024 float32 embeddings and matches equal the prior baseline. |
| RemoteCLIP classification | 10.18 s | All 16 four-prompt score vectors, ranking and geometry equal the prior baseline. |
| Prithvi burn-scar mapping | 8.52 s | 512 × 512 mask/grid/nodata equal the prior baseline; 208,989 of 262,144 valid pixels predict burn. |
| Packaged RN50 demo (internal report timer) | 2.41 s | Four features, ranking, geometry and pinned sample/model identities equal the prior baseline. |

Example previews were regenerated, visually inspected and match prior PNGs;
embedded HTML PNGs, geometry counts and label bounds were checked. No new full
browser-rendering claim is made. Application provenance records 0.4.0; prediction
values remain unchanged. Burn-scar source units were independently checked to
apply reflectance normalization once. These are execution/parity checks, not
calibrated land-cover accuracy claims.

The documented four-case labeled evaluation also passed offline with verified
cached imagery/labels and weights. Independently recomputed confusion counts,
metrics and prediction hashes exactly match the pinned baseline: aggregate IoU
**0.7459745 validation / 0.8400137 test**, prediction coverage 1.0, and no missing
predictions. This is a small fixed burn-scar sample; it establishes reproducibility
for those cases, not generalization to other regions, dates or model tasks. See
[evaluation](evaluation.md) for case-level metrics, data licenses and limitations.

Existing dated onboarding measurements remain in the
[quickstart](quickstart.md#recorded-onboarding-verification--2026-11-24). They are
historical observations; none of these timings is a performance promise.

## Previous release: 0.3.0

[Whirld 0.3.0](https://github.com/cercanasystems/whirld/releases/tag/v0.3.0)
was published from merged commit `58b9727`. Its wheel, source distribution and
`SHA256SUMS` were downloaded and verified after publication. Those artifacts
predate doctor/demo, local raster streaming and labeled evaluation.

Download all three assets from that release into one directory, then verify
before installing with Python 3.13.7:

```bash
shasum -a 256 -c SHA256SUMS  # Linux: sha256sum -c SHA256SUMS
python3.13 -m venv .venv
.venv/bin/python -m pip install ./whirld-0.3.0-py3-none-any.whl
.venv/bin/python -m pip check
.venv/bin/whirld --help
```

Model weights download separately. PyPI publication is separate from this GitHub
release; the GitHub wheel quickstart does not depend on a PyPI Whirld package.

## Reproduce the 0.4.0 build

Use Python 3.13.7 in a `.venv`. From the exact approved source commit
`99a500df11e94e919dbe2c35bf61bb9c92c1bcb1`, build the source distribution, then
build the wheel from that archive using an isolated PEP 517 build. With `uv`
available:

```bash
uv build --sdist --out-dir dist
uv build dist/whirld-0.4.0.tar.gz --wheel --out-dir dist
shasum -a 256 dist/whirld-0.4.0.tar.gz dist/whirld-0.4.0-py3-none-any.whl
```

Rebuilds are local verification files; never replace approved published assets
with a later rebuild. To install a locally built base wheel in a fresh external
directory:

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install /absolute/path/to/dist/whirld-0.4.0-py3-none-any.whl
.venv/bin/python -m pip check
.venv/bin/python -c "import whirld; print(whirld.__version__)"
.venv/bin/whirld --help
.venv/bin/whirld pull clay-v1
```

The source archive is also installable:

```bash
.venv/bin/python -m pip install /absolute/path/to/dist/whirld-0.4.0.tar.gz
```

For a starter wheel check, install the same pinned CPU profile used by the
quickstart, selecting a locally built wheel instead of the download URL:

```bash
uv venv --python 3.13.7 .venv
uv pip install --python .venv/bin/python --torch-backend cpu \
  -r https://raw.githubusercontent.com/cercanasystems/whirld/99a500df11e94e919dbe2c35bf61bb9c92c1bcb1/requirements-quickstart.txt \
  '/absolute/path/to/dist/whirld-0.4.0-py3-none-any.whl[remoteclip]'
.venv/bin/whirld doctor
.venv/bin/whirld demo --output wheel-check-results
```

Other model/server extras can be installed from a wheel path (`hf`, `prithvi`,
`serve`). Their packages and model weights are separate from the base/reference
installation; see README and the examples for prerequisites and attribution.

## Install 0.4.0 from release assets

Download the wheel, source archive and `SHA256SUMS` from the
[0.4.0 GitHub release](https://github.com/cercanasystems/whirld/releases/tag/v0.4.0)
into one directory. Verify checksums before installing:

```bash
shasum -a 256 -c SHA256SUMS  # Linux: sha256sum -c SHA256SUMS
python3.13 -m venv .venv
.venv/bin/python -m pip install ./whirld-0.4.0-py3-none-any.whl
.venv/bin/python -m pip check
.venv/bin/python -c "import whirld; print(whirld.__version__)"
```

The source distribution `whirld-0.4.0.tar.gz` is also installable. The base wheel
includes the offline reference encoder, but does not install RemoteCLIP's
runtime. For doctor/demo, follow the [quickstart](quickstart.md) with the pinned
CPU profile, or substitute the verified downloaded wheel path into the local
starter wheel check above. Model weights download separately.

## Procedure for future releases

Each subsequent release requires manual PR merge and separate publication
approval; approval for 0.5.0 does not authorize another version.

1. Start from reviewed main on a release preparation branch. Confirm CI on the
   merged implementation, then update the version, changelog, README, TODO and
   development log. Label unpublished release notes as pending.
2. Re-run the documented example entry points with actual pinned imagery and
   weights in new output directories. Check arrays/scores/masks, spatial metadata,
   model/version provenance and saved previews. Record cache conditions and
   execution evidence without claiming model accuracy or GPU support. Keep the
   small labeled evaluation separate from broad model-quality claims.
3. Run formatting, lint, typing, registry and >=80% coverage checks in the pinned
   `.venv`. Build source then wheel as above. Inspect version, Requires-Python,
   URLs, root/vendor licenses, registry/schema, imagery notice, bundled starter
   profile, source docs/examples and runtime resources; exclude secrets, caches
   and weights. Keep tested dependency pins unless verification requires a fix.
4. Install candidates in independent fresh `.venv` environments outside the
   checkout. Verify runtime/distribution versions, dependency integrity, lazy
   imports and source-archive `scripts/clean_room_test.py`. Exercise the exact
   uv/pip candidate quickstarts and real demo, plus direct COG disk workflows.
5. Commit/push preparation and open a PR with verification evidence. **Stop for
   the user's manual merge.** Never merge the PR automatically.
6. After manual merge, **wait for separate explicit publication approval**.
   Verify the merged tree matches candidate build inputs, create final artifacts
   and `SHA256SUMS`, then create/push the new annotated `vX.Y.Z` tag and publish the
   GitHub release with wheel, source archive and checksums. This preparation
   does not itself authorize any of those publication actions.
7. Download published assets, check checksums and tag identity, and record the
   release URL/hashes. Do not replace published versioned assets; use a patch
   release for corrections. Update pending status and advertised installation
   paths only when the assets are available and verified.

Candidate build timestamps can change archive bytes. Checksums identify the
approved final artifacts; a candidate checksum is not proof of publication.

## PyPI remains a separate publication step

No PyPI upload, account changes or Trusted Publishing configuration is included
in this GitHub release. The public `whirld` JSON endpoint returned HTTP 404
during a read-only preflight on 2026-11-24; this dated observation does not reserve
the name or establish current publishing rights.

Before an approved PyPI upload, verify ownership and package-name availability,
render package metadata/long description, make README navigation links absolute,
and repeat the installed starter path from the intended distribution. Configure
accounts or Trusted Publishing only with separate authorization. Model/data
licenses remain distinct from the application license. Never upload a different
payload under an already published version.

Compatible fixes to 0.5.0 use 0.5.x; later feature milestones use a new minor
version. Changes during 0.x must be explained in release notes. Version 1.0 will
require an explicit public API and output-format stability commitment.
