# Whirld — Development Progress Log

A running log of implementation passes against the MVP PRD (`whirld-prd-mvp.md`).
Each entry is timestamped in UTC and records what was implemented and what
remains.

---

## 2026-12-16 — Release 0.5.0 publication

PR #37 is manually merged at `da59e7dd828f784103e40507d391032eea7ed940`.
The approved merge tree equals tested head `1565c13` exactly. Created a clean
detached final-build worktree and separate `docs/0.5.0-publication` records
worktree, preserving the user's root checkout. The user explicitly approved
GitHub publication after the concrete final artifacts and release notes were ready.

Built final source then wheel from the exact approved merge. Independent audit
confirms metadata, licenses/resources/exclusions and approved-source bytes; every
uncompressed wheel member also equals the tested candidate. Final wheel SHA-256:
`508d18bab1fd11adb22571442bb9ebf3b57bdee03d71f00fcc5d566a31a0cf34`;
source SHA-256:
`cbdd648a052b6922b6f9e5182c8d80ec3a6f9998cd5f6047a2b7f5f8b7b781e2`.
Prepared SHA256SUMS and concrete GitHub release notes; sealed all three assets
read-only locally. Published
[Whirld 0.5.0](https://github.com/cercanasystems/whirld/releases/tag/v0.5.0)
at 2026-12-16T09:45:04Z. Annotated tag object
`fb37db34f6d49cebf64b2832f06bb3b406391c27` peels to the approved merge. All
three independently downloaded public assets match the sealed files byte for
byte and public SHA256SUMS verifies.

Fresh final base wheel/source installs pass version/origin/lazy-import,
dependency and clean-room checks. Final starter doctor/demo/text commands pass;
scores, geometry, text-vector bytes and preview PNG bytes match the tested
candidate. Verified cached weights are reused. Merged-main CI passes all jobs
(run 49765940165).

Fresh public-wheel uv and Python-created pip quickstarts pass on Python 3.13.7:
all 50 selected pins match; imports resolve to isolated site-packages and no
development/server/Prithvi packages are present. All 112 installed package members
match the public wheel bytes; pip records the sealed archive hash, and uv's public
origin is backed by independent byte comparison. Dependencies and all doctor
checks pass. Both real RN50 demos reproduce the final baseline's complete scores,
geometry, sample TIFF and preview PNG bytes. Water text embeddings are identical
unit-normalized float32 1×1024 arrays, with metadata equal apart from timestamp.
Internal demo times are 2.38 s (uv) / 2.33 s (pip) with cached weights/dependencies,
not cold-install, accuracy or GPU claims. No model weights were downloaded.

Updated README/public quickstarts, model/embedding guides, changelog, release
evidence and TODO on `docs/0.5.0-publication`. Independent live-release/docs review
passes; 60 relative file links and 31 shell blocks validate. Committed publication
documentation as `bcb1e86`, pushed matching upstream
`origin/docs/0.5.0-publication` and opened
[PR #38](https://github.com/cercanasystems/whirld/pull/38), awaiting the user's
manual merge. No PyPI upload, blog change or automatic PR merge occurred.

## 2026-12-16 — Release 0.5.0 preparation

Created `release/0.5.0` from manually merged PR #36 at main `8469bd6` and
re-read AGENTS.md/lessons. Merged-main CI is green. Version 0.5.0 is the next minor
for reusable RemoteCLIP image/text embeddings. Dedicated compliance/package,
actual-example and regression checks run independently; no blog/WordPress edits
are part of release preparation.

Updated the single version source, pending changelog/release notes and candidate
uv/pip wheel instructions. Feature/model docs now describe the candidate rather
than an unmerged feature branch. Existing public 0.4.0 wheel quickstart and dated
publication evidence remain intact. No dependency/model pins or inference code
changed. Full suite passes **1542 tests / 15 skipped, 93.75% coverage**; Black
(231 files), Ruff, mypy (100 files including scripts/examples), seven registry
documents and merged-main CI pass.

Built source then wheel and independently inspected metadata, package/source
contents, licenses/notices, sample/profile/registry resources and exclusions.
Fresh outside-checkout base wheel/source installs pass version/origin, lazy
imports, dependency integrity and the archive's clean-room workflows. Independent
installed HTTP COG parity checks pass for actual reference embeddings and
controlled classification/segmentation backends with real readers/preparation/
writers. Both exact fresh uv and Python-created pip starter paths verify all
50 selected CPU pins, installed origins, dependency integrity and doctor. Actual
RN50 eager/disk image embeddings are identical (4×1024); the text command writes
1×1024 compatible finite normalized values. Both real demos' complete feature
scores/geometry and PNG bytes equal a fresh published 0.4.0 installation.

All three RemoteCLIP actual-checkpoint oracles pass, with zero classification
probability error. Real Clay/classification/burn examples pass in 124.04/96.26/
8.11 seconds including fresh source reads where applicable. Clay yields 16×1024
vectors with independently recomputed ranks 5/2/4/9/8; classification has 16 valid
four-score features; burn has 208,989 burned / 262,144 valid pixels. Preview PNGs are
visually inspected and embedded imagery/labels/footprints checked. Prior complete
standalone example arrays were unavailable, so guide claims distinguish documented
rank/count agreement from retained byte parity. The offline four-case labeled
evaluation reproduces all prediction TIFF bytes/counts/metrics exactly, including
IoU 0.7459745 validation / 0.8400137 test, coverage 1.0.

Clay/RemoteCLIP weights are reused and rehashed; BurnScars required a separate
verified 1.30 GB acquisition outside reported inference timing. An isolated Clay
home uses current curated metadata and the same verified weight bytes, leaving
the older user cache untouched. These checks establish execution/parity for the
recorded cases, not broad retrieval quality, cold setup or GPU performance.
Candidate source/wheel and SHA256SUMS are sealed locally. Independent final diff/
artifact review approves preparation; refreshed final base/source installs pass
again. Committed preparation as `d33132b`, pushed matching upstream
`origin/release/0.5.0` and opened
[PR #37](https://github.com/cercanasystems/whirld/pull/37). Hosted PR checks are
tracked on GitHub; the user manually reviews/merges before separately approving
publication.

Stop at the preparation PR for the user's manual merge. Publication requires
separate approval afterward; no release tag, GitHub/PyPI upload or automatic
merge is authorized by preparation.

## 2026-12-14 — Pass 21: RemoteCLIP image and text embeddings

Branch: `feat/remoteclip-embeddings`, from manually merged main `3db7a31`.
Re-read AGENTS.md/lessons, recorded the plan before implementation and assigned
independent provider, public-interface and ongoing OOP/compliance work. Feature
edits live in an isolated worktree; the original main checkout and its user-owned
HTML/Leonardtown output remain unchanged. Implementation stayed local until the
user subsequently authorized commit, a new matching upstream and a PR. The user
merges manually; release publication requires separate approval.

RemoteCLIP's three existing checkpoints now support projected image and text
embeddings: RN50 1024, ViT-B/32 512 and ViT-L/14 768 dimensions. Outputs are
L2-normalized float32 vectors in input order. Provider objects own typed
per-operation output contracts, while existing classification category/output,
registry YAMLs, fingerprints, model installations and trust/architecture controls
remain intact. The classification method's AST is unchanged from main.

Image extraction uses existing eager/session/streaming/CLI/REST pipelines. Added
typed `whirld.embed_text()`, `embed-text` and JSON `POST /embed/text`; text requests
reuse the service's warm model and off-loop admission owner. Model discovery
exposes operations and dimensions. Sidecars identify checkpoint, source revision,
architecture, registry fingerprint and normalization, enabling explicit matching
of image/text spaces. Ordered texts appear in requested outputs, not usage logs;
text metadata has no artificial raster geometry. Empty text arrays skip model
loading after installation/provenance checks. Tokenization retains OpenCLIP's
77-token truncation policy. Explicit resource owners preserve
batch defaults, malformed-output errors and ordinary output-publication rollback.

All three installed pinned checkpoints pass independent direct OpenCLIP feature
extraction on the bundled hash-pinned, masked Sentinel-2 sample. Maximum image
errors are 0 / 0 / 2.38e-7 for RN50 / ViT-B/32 / ViT-L/14; text errors are
3.02e-7 / 1.41e-7 / 8.01e-8. Classification probability error is zero for all
three. Eager/streaming batches 1 and 3 agree within rtol=1e-4/atol=1e-5 with exact
geometry/provenance. This verifies execution and numerical agreement, not
retrieval accuracy. The documented Leonardtown RN50 command reads real public
STAC/COG data and produces 12 by 1024 vectors; three prompt vectors produce a
12 by 3 cosine matrix with identical feature-space identity. Maximum image/text
unit-norm errors are 2.98e-7 / 1.19e-7 on that run.

Thirty new public boundary/output tests pass, including one shared-backend image
REST request followed by text inference, early unsupported rejection, ordering,
privacy, empty inputs, cached snapshots and two-file rollback. Independent
functional/OOP review is clear. Black, Ruff, mypy and all seven registry checks
pass; a fresh 25-package base wheel environment exposes the new CLI/contracts
without optional model libraries. Its dependency check and all existing installed
clean-room local/STAC eager/streaming workflows pass outside the checkout.

Final full suite: **1542 passed / 15 skipped, 93.75% coverage**; the three new
gated actual-weight cases pass separately. Black checks 231 files, Ruff passes,
mypy checks 100 source files including examples/scripts, and all seven registry
documents plus diff checks pass. New documentation links, shell syntax and Python
snippet formatting pass. Independent final functional/OOP/compliance review is
clear; protected original user-file hashes are unchanged. The first sandboxed
full-suite attempt could not bind local HTTP fixtures; the completed run used the
required localhost/subprocess permissions. Dependencies and version are unchanged.
After the user's explicit approval, committed the implementation as `e1692b6`,
pushed the matching `origin/feat/remoteclip-embeddings` upstream and opened
[PR #36](https://github.com/cercanasystems/whirld/pull/36). Hosted checks are tracked
on the PR. Stop for manual review and merge; release approval remains separate.

## 2026-11-30 — Release 0.4.0 published

The user manually merged PR #34, then explicitly approved publication.
[Whirld 0.4.0](https://github.com/cercanasystems/whirld/releases/tag/v0.4.0)
is a stable GitHub release, published at `2026-11-30T10:58:23Z`. Its annotated tag
object `c46fe17a880ce5da045af7c7c8bd422296cf496f` peels to reviewed merge
`99a500df11e94e919dbe2c35bf61bb9c92c1bcb1`; merged-main CI passed. Built source
then wheel in a clean detached worktree. Published wheel SHA-256 is
`a16f46fab9c0d772473693d351664ce0a79bf9e5d741bac84258244a583f41a2`;
source SHA-256 is
`917ec05136cc04fb22a68fb08d47a35325ef11d23a594f91c0e4e1430a7cefb8`.
Downloaded all three public assets, including SHA256SUMS: every byte equals its
sealed original and checksum verification passes. Metadata, package bytes,
licenses, notices and resources match the approved source; local drafts, model
weights, environments and unrelated files are excluded.

Fresh final-wheel and source base installs pass dependency checks and the
archive-provided clean-room workflows. Fresh Python 3.13.7 uv and pip environments
install the live wheel using the documented commands and immutable starter
profile at the approved merge. Runtime/distribution version is 0.4.0; imports
resolve to site-packages; all 50 selected dependency pins match. Developer,
server and Prithvi packages remain absent. Pip records the public URL and wheel
hash; uv records the public URL, and every installed package resource is compared
with the sealed wheel. Both dependency checks and doctor pass. Actual CPU RN50
returns the exact retained four-score vectors, geometry, ranking and PNG bytes/
pixels. The sample and cached checkpoint hashes are freshly verified; no model
weights are downloaded. Demo runtime is 2.40 s for uv and 10.41 s for pip in these
runs, with dependency/model caches; these are not cold-install benchmarks or
accuracy measurements. The previously validated candidate code and reviewed
merge are identical, so the full **1472 passed / 12 skipped, 93.53% coverage**
result remains applicable without rerunning the suite for publication docs.

Updated current install/status documentation on `docs/0.4.0-publication`, keeping
candidate measurements historical. Independent release/tag/assets review passes;
all 19 protected root workspace files retain their original hashes. The blog
branch remains local without an upstream. Committed/pushed the matching docs
upstream and opened [PR #35](https://github.com/cercanasystems/whirld/pull/35),
awaiting manual merge. No PyPI upload or automatic PR merge.

## 2026-11-25 — Release 0.4.0 preparation

Branch: `release/0.4.0`, from main `30eb838` after the user's manual PR #33
merge. Merged-main CI is green. Re-read AGENTS.md/lessons, recorded the release
plan and assigned independent docs, actual-example and release-compliance work.
This is preparation for manual review/merge; no tag, GitHub/PyPI upload or
automatic merge is included. Publication needs separate approval after merge.

Set the single version source to 0.4.0 and synchronized the `.venv` distribution
metadata. Candidate code is pinned at `b817fe333be33a6ce96d417915a39a323e2aae37`
for runnable immutable uv/pip archive instructions without a checkout. Notes and
guides cover local streaming, labeled evaluation, first-result setup/demo and
provider-contract hardening since 0.3.0. All 0.4 assets remain explicitly pending;
published 0.3.0 and historical measurements remain distinct. Compatibility notes
describe stricter metadata/float32 NCHW/output validation and early unsupported-
operation CLI7/HTTP422 errors while preserving valid inference arithmetic.

Exact fresh external uv and pip archive installs pass on Python3.13.7, report
0.4.0 in runtime/distribution metadata and identify the pinned archive in PEP610
origin data. Imports resolve to site-packages, dependency checks pass, and no
developer/server/Prithvi packages are installed. Doctor and actual cached RN50
produce four scores, geometry and preview pixels exactly matching prior output
apart from application version. Pip install took 23.04 s, doctor 16.52 s and demo
2.53 s with existing dependency/model caches; uv reports 2.14 s resolution,
0.27 s preparation and 0.40 s installation internal phases, not total wall time.
Universal CPU dependency resolution under the existing constraints reproduces
every starter pin exactly; no dependency upgrades are included.

All three documented primary example entry points re-run with real pinned
weights, CPU/two threads and application version 0.4.0. Clay returns exact
16-by-1024 embeddings and reference ranking 5/2/4/9/8 (45.18 s, 2599.9 MiB peak
RSS); RemoteCLIP returns exact 16-by-4 scores/geometry apart from the version
field (10.18 s, 1588.8 MiB); burn-scar returns the exact 512-square mask/grid/nodata
with 208989 burn / 262144 valid pixels (8.52 s, 3049.5 MiB). RN50 demo reproduces
its four-score result (2.41 s). Weights are cached and verified; public imagery is
read afresh. PNG bytes and HTML image/footprint structure match prior previews.
The four cached evaluation cases also reproduce every prediction hash, count and
split metric, with independent confusion-matrix recomputation: validation/test IoU
0.7459745025 / 0.8400137229, coverage 1.0. Guides record cache/timing boundaries and
small-sample limits; these execution checks do not establish general accuracy.

Full candidate suite: **1472 passed / 12 skipped, 93.53% package/example coverage**.
Black (217 files), Ruff, mypy (91 including scripts), seven registry entries and
diff checks pass. Source-built wheel metadata reports 0.4.0, Python>=3.13.7 and
Apache-2.0; every package file/resource matches source. Root/vendor licenses,
imagery notice, profiles, evaluation data/baseline and all docs/examples ship;
caches, secrets and weights are excluded. Independent fresh 25-package wheel and
source installs pass dependency checks and archive-provided clean-room workflows.
Independent release/OOP/resource/license review is clear. Both installed base
environments also pass controlled HTTP-range COG checks without optional model
frameworks: actual reference local/eager/stream embeddings (nine-by-512), synthetic
classification eager/stream GeoJSON (four features), and synthetic segmentation
eager/stream masks/grid/nodata (100-square, six invalid pixels) agree exactly.
Each environment observes 16 GETs, all ranged; the small full-extent fixture makes
no subset-bandwidth or memory claim. Actual optional-model inference is covered
by the separate real examples above. Candidate source commit `b817fe3` hosted CI
passes. Committed the release documentation as `c955e97`, pushed the matching
upstream and opened [PR #34](https://github.com/cercanasystems/whirld/pull/34).
GitHub reports it mergeable; current PR checks are tracked separately. Candidate
wheel/source/checksums are local review artifacts under `dist/0.4.0-candidate/`.
Stop for the user's manual merge and separate publication approval; no tag,
GitHub release, PyPI upload or automatic merge has been performed.

## 2026-11-25 — Pass 20: provider contract consistency

Branch: `fix/provider-contract-consistency`, from main `26cd93a` after the
user's manual PR #32 merge. Re-read AGENTS.md/lessons, recorded the plan before
implementation and assigned catalog, adapter and independent OOP/compliance
work. The user explicitly accepts unsupported methods on concrete providers;
retain the shared interface and enforce consistent errors before expensive work.
No model, dependency, version or release changes are included.

Added a closed catalog of immutable Pydantic provider definitions. Provider
objects own operations, runtime dependencies/extras, trusted lazy construction,
source/output compatibility and family metadata requirements. Registry entries,
the leased backend loader and doctor delegate to that owner. The schema's closed
backend enum is retained and tested against the catalog. Registry/catalog imports
remain free of NumPy, Rasterio and optional model frameworks.

All unsupported methods now raise `UnsupportedOperationError`, an input-domain
error with CLI exit 7 / HTTP 422. Eager APIs validate the checked entry before
device selection, installation reads or raster work; their closures reuse that
same store/entry. Streaming owners defer automatic device selection until after
capability validation. Sessions check the actual resident entry and recheck the
resolved cache/load boundary, including registry edits and automatic devices.
REST performs metadata inspection off-loop before reading or decoding uploads;
its error mapping respects domain-error inheritance. Normal multipart parsing
may still spool uploads before the service boundary.

Backend-owned frozen contracts check normalized NCHW float32 inputs and actual
tensor/array results before extraction, normalization or argmax can hide wrong
shapes, nonfinite values, dimensions or class counts. `BackendContractError`
retains ValueError compatibility and maps to the same input-domain status.
Metadata validation now checks fixed Clay architecture dimensions/patches and
wavelengths, nonnegative reference seeds, every sensor's normalization alignment,
provider-owned RGB/six-band counts, RemoteCLIP's local architecture allowlist and
trusted Prithvi artifacts/classes. Multiclass Prithvi remains supported up to
255 classes, with uint8 label 255 reserved for nodata. Inference arithmetic,
preprocessing and batching policy are unchanged.

Added 198 offline checks across catalog, adapters, doctor and public boundaries.
The 72-case public matrix covers every bundled model's unsupported tasks through
eager/session/stream/CLI/REST with explicit traps for device probes, model loading,
installation reads, raster reads and upload materialization. It also checks
resident-entry drift. Existing batching/concurrency tests retain their assertions;
their synthetic Prithvi inputs now have the documented six channels.

Actual cached-weight comparisons are exact: RN50 four score vectors/properties/
geometry, Clay eager/stream four-by-1024 embeddings and metadata except timestamps,
and Prithvi flood eager/stream 513-by-461 masks/grid/nodata all match saved
pre-change baselines. No weights were downloaded for these checks. A wheel built
from the source archive matches every packaged file; the archive includes the
new provider guide. A fresh 25-package base `.venv` passes dependency checks and
the archive's clean-room smoke, including eager/stream reference workflows and
evaluation-manifest loading. Installed catalog/registry remain lightweight;
unsupported installed API/CLI requests reject before expensive work without
Torch installed.

Final frozen verification: **1472 passed / 12 skipped, 93.53% package/example
coverage**; Black (217 files), Ruff, mypy (91 including scripts), all seven
registry entries and diff checks pass. Independent final design/OOP/security
review found no remaining blocker. The [provider guide](docs/providers.md)
documents ownership, valid unsupported methods, error/preflight boundaries and
extension requirements; README and changelog link/describe the changes. Work
remains on the feature branch for review; manual merge and release publication
remain separate.

At the user's request, committed the implementation as `ef1a882`, pushed
`origin/fix/provider-contract-consistency` and opened
[PR #33](https://github.com/cercanasystems/whirld/pull/33). GitHub confirms the PR
is mergeable; hosted checks are running. Local verification above remains
separate from hosted status. Stop for the user's manual review/merge.

## 2026-11-25 — PR #32 integration with updated main

The user manually merged PR #31 and pulled main `78622e5`, producing six
metadata/documentation conflicts in PR #32. Re-read AGENTS.md/lessons, recorded
the plan and assigned independent compliance review before resolving them on
`feat/first-run-onboarding`. Merge main into the existing feature branch without
rewriting history or changing main.

Retain both evaluation and onboarding changelog entries, ignored output paths,
TODO/progress histories and wheel package data. The source manifest now includes
both JSON evaluation reports and the PNG quickstart screenshot, alongside starter
constraints. Review the automatically merged README for both workflows. Runtime
source behavior is unchanged; verify the combined suite and installed artifacts
before committing/pushing the resolution. No release or automatic PR merge.

Combined verification: **1274 passed / 12 skipped, 93.30% package/example
coverage**. Black (212 files), Ruff, mypy (90 files including both new scripts),
all seven registry entries and conflict/diff checks pass. Independent review
confirms both histories and workflows survive, evaluation runtime bytes equal
main and onboarding/runtime bytes equal the previous PR head. A wheel built
from the source archive preserves every package file plus both sets of resources;
the archive retains the baseline JSON, guides, screenshot, profiles and scripts.
A fresh 25-package base environment passes dependency checks and the archive's
clean-room smoke, including loading the four-case evaluation manifest without
model extras. A separate 51-package starter environment passes doctor, a real
four-chip RN50 demo using verified cached weights and evaluation-manifest loading
outside the checkout. No new dependencies or runtime changes were necessary.

Committed/pushed the resolution as merge `26c025f` to the existing upstream;
GitHub confirms PR #32 is mergeable and fresh hosted checks have started. Main
remains `78622e5`. The PR tracks hosted results; manual merge/publication remain
with the user.

## 2026-11-24 — Pass 19: first-run onboarding

Branch: `feat/first-run-onboarding`, based on main `7ba2f4c` after PR #30.
PR #31 was open when this pass began; its merged evaluation baseline is now
integrated by the 2026-11-25 resolution recorded above.
Re-read AGENTS.md/lessons, recorded the plan before implementation and assigned
focused demo, diagnostics and ongoing compliance reviewers. No version change,
tag, release, PyPI upload or automatic merge is included.

Added installed `whirld doctor` and `whirld demo` commands. Typed diagnostics
inspect actual optional-runtime imports, Python, cache permissions/capacity,
active registry identity and verified cached weights without installing,
downloading or writing cache logs. Missing weights are a ready-to-download
warning; broken dependencies, stale identities and unsafe paths block the demo.
Repair commands target the active interpreter and installed source with bundled
starter constraints. Root/command imports remain lazy, including when native
Rasterio imports fail, so help and diagnostics still work.

The object-owned CPU RN50 demo uses existing acquisition and classification
APIs. Shared typed score/preview objects moved into the installed package with
compatibility re-exports for the three existing examples. A bundled 448-square
Sentinel-2 RGB crop needs no imagery login or runtime STAC request. Its manifest
pins source item/date/grid, explicit scale/offset-to-canonical-DN conversion,
internal mask, exact SHA/bytes and Copernicus attribution; a preparation script
documents regeneration. Preflight validates the standalone sample before the
408.4 MB model acquisition. Scoped runtime state and owned output cleanup
preserve existing results. Outputs include scores, source TIFF, self-contained
HTML/PNG and a typed provenance report.

Added an independently pinned CPU-only starter profile, README first-result
flow, actual rendered screenshot, detailed quickstart/troubleshooting and future
publication checklist. The preview installs from an immutable source archive,
without Git, a checkout or development tools; published 0.3.0 lacks these commands.
A new Ubuntu24.04 CI job installs only that runtime and runs actual RN50 outside
the checkout. Existing development and base-install jobs remain.

Fresh isolated macOS ARM64/Python3.13.7 provisioning took 2.54 s, dependency
installation 24.46 s, candidate-wheel installation 0.55 s, initial doctor 19.61 s,
first real demo including model download 35.54 s and cached repeat 3.09 s. These
exclude uv bootstrap/archive build and are measurements, not time guarantees.
Independent checks confirm four finite normalized score vectors, exact WGS84
chip geometry and all sample/checkpoint/registry identities. Cold/repeat TIFF,
GeoJSON and HTML/PNG are byte-identical; all four winning prompts are urban.

Linux x86_64/Python3.13.7 was independently tested under Docker emulation. The
minimal official image exposes a missing `libexpat1` runtime; help works and
doctor/demo give actionable errors without traceback or result writes. Adding
only that OS library enables the exact CPU starter profile, without system GDAL.
Runtime installation took 40.27 s; an installed real demo with verified preseeded
weights and networking disabled took 7.68 s. Geometry/ranks and input/model hashes
match macOS, with maximum probability error 3.85e-6. Neither starter environment
includes developer/server/Prithvi packages.

The exact documented uv and pip installations from immutable revision
`6b70aa931f4dc03bd4abf2e6345c224f4643b277` both pass in new external `.venv`s,
with installed imports resolving to site-packages and dependency checks passing.
The uv proof reused dependency/model caches; pip used a new download cache and
cached model. Pip archive/profile installation took 42.15 s, doctor 13.13 s and
actual demo 2.51 s. A separate fresh base-only wheel environment proves lazy help,
actionable missing-runtime diagnostics, zero network/cache writes and intact
sample/notice/constraint resources. The documented own-image streaming command
also executed successfully on the copied sample with two prompts.

Final verification: **1052 passed / 12 skipped, 92.71% package/example coverage**;
Black (195 files), Ruff, mypy (82 files), all seven registry entries and diff
checks pass. The existing restricted-license test now patches the public API
boundary and additionally proves the warning precedes acquisition. Hosted
validation caught an unsupported runner context in job-level environment setup;
moved it into a step and verified the workflow with checksummed actionlint1.7.12.
Dedicated final compliance review found no blocker. Committed to the matching
upstream and opened [PR #32](https://github.com/cercanasystems/whirld/pull/32).
Hosted checks are tracked separately; stop for manual merge and separately
approved release preparation/publication.

Hosted native Ubuntu24.04/x86_64 base/starter jobs pass. Independent inspection
of the actual starter artifact confirms exact macOS geometry/ranking/preview
pixels and pinned input/model identities, with maximum score error 6.86e-6 within
the declared tolerance. Pre-demo diagnostics show an empty model cache; the
reported 7.46 s demo includes real acquisition. The full Linux suite exposed
three terminal-rendering assumptions in the new CLI tests: ANSI sequences split
an option token, and narrow wrapping split an error phrase. Assertions normalize
rendered text while retaining the exit-status and no-acquisition/output checks;
the runtime behavior and immutable installer payload remain unchanged.
Also normalized three long-path human-output assertions found by the forced
probe. All 22 onboarding CLI tests pass with forced color, an 80-column terminal
and CI environment flags; formatting, lint, types and diff checks pass.

## 2026-11-23 — Pass 18: labeled burn-scar evaluation baseline

Branch: `feat/labeled-evaluation-baseline`, from main `7ba2f4c` after the user's
manual PR #30 merge. Re-read AGENTS.md and lessons, verified the branch before
edits, recorded the plan and assigned independent dataset, metric/test and
scientific/compliance work. Scope is one existing segmentation task; no new model,
inference-policy, REST, version, tag or release change.

Added a frozen four-case HLS Burn Scars suite, CC BY 4.0, with two validation and
two test pairs fixed before inspecting predictions. Individually downloadable
TIFFs at immutable dataset revision require 52,447,608 bytes rather than the full
archive. Every image, label and official model split list is size/hash pinned.
All selected groups are absent from fine-tuning training; test groups are also
absent from model validation. Exact identifiers and selected actual footprints
are checked. The data guide distinguishes the old dataset directory names from
the newer model splits, model-selection exposure, incomplete neighboring-training
footprint audits and unknown foundation pretraining exposure.

Typed immutable schemas describe the manifest, options, confusion counts and
reports. Asset, preparation, CPU-runtime, runner and scoring objects own their
resources. `scripts/evaluate_segmentation.py` calls the existing public
`segment_to_disk()` API with fixed threshold 0.5 and explicit CPU settings.
Unchanged six-band float64 reflectance is described through a scale-one STAC
adapter, preserving native UTM WKT, 30 m grid, actual nodata -1000 and valid zeros.
Labels use int16 0/1 with -1 and TIFF invalid observations ignored. Scoring rejects
grid/class errors and reads windows no larger than 256 pixels per dimension.

Per-case counts and separate split micro metrics include IoU, F1, precision,
recall, accuracy and coverage. Prediction-invalid positive/negative labels remain
explicit; ratios are conditional on scored pixels, and undefined denominators
become JSON null. Reports identify the original manifest, actual checkpoint and
deployment-config hashes, registry fingerprint, runtime/settings, exact grids and
prediction hashes. New outputs are reserved exclusively; failed runs remove owned
work and preserve existing results. CPU/Python/NumPy RNG, thread and Lightning seed
environment changes are scoped/restored; accelerator isolation is not claimed.

Real curated Prithvi inference and all documented evaluation commands pass on
Python 3.13.7, CPU/two threads, deployment seed 2. Validation/test IoU is
**0.7459745025 / 0.8400137229**, F1 **0.8545078997 / 0.9130515848**, with coverage
1.0 throughout. The first validation case's IoU 0.425889 remains visible alongside
the other cases. No threshold or source selection changed after inference. The
separate validation/test runs and four-case offline repeat produce identical
counts, metrics, grids and prediction SHA-256 values. Independent NumPy checks
against saved TIFFs reproduce every count and ratio without the production scorer.
The [guide](docs/evaluation.md), [data provenance](docs/evaluation-data.md) and
[reference report](docs/baselines/hls-burn-scars-mini.json) record the evidence.

Review found and reproduced an unpinned-sidecar loophole: an external label mask
could hide errors while its TIFF hash stayed unchanged. Standalone cached assets
now reject such companions, including orphan sidecars, before use. Regressions
retain the genuine raster mask behavior in generic scoring. Checkpoint/config
tampering, malformed split text, header and geographic partition errors,
abstentions, interrupted inference/publication and runtime restoration also have
offline tests retaining real streaming preprocessing and writers.

Final verification: **1154 passed / 12 skipped, 92.95% package/example coverage**,
including 222 new offline checks. Black (193 files), Ruff, mypy (80 including the
new script), all seven registry entries and diff checks pass. Independent final
scientific/AGENTS review is clear. A wheel built from the source archive installs
into a fresh base-only Python 3.13.7 `.venv`; all 25 dependencies and archive
clean-room workflows pass. Packaged Python files match the current source and
installed files byte-for-byte. The exact four-case manifest ships in wheel/source;
the source archive includes the script, guides and baseline JSON. Base-only
evaluation exits with an actionable extra-install message, zero network calls and
no residual output/cache. No new dependencies or version changes. Committed/pushed
to the matching upstream and opened
[PR #31](https://github.com/cercanasystems/whirld/pull/31). Hosted CI is tracked
separately; the user merges manually and release publication remains separate.

## 2026-11-22 — Pass 17: local GeoTIFF streaming

Branch: `feat/local-raster-streaming`, from manually merged PR #29/main
`58b9727`. Re-read AGENTS.md and lessons, verified the branch before edits,
recorded the plan and assigned independent I/O, integration and compliance work.
This pass implements local streaming; the labeled evaluation suite is a separate
next milestone. No version bump or feature release is included. The user merges
PRs manually and separately approves publication.

Local GeoTIFF/COG paths and safe absolute TIFF file URLs now work with all three
disk APIs and CLI `--stream` modes, without a STAC wrapper. `LocalSceneSource`
inspects typed headers only and reuses the existing sensor/band algorithms.
`LocalWindowReader` owns bounded windows, sidecar-aware GDAL environments and
lazy band views, sharing the existing inference coordinators and staged writers.
Protected reader policies preserve remote/STAC behavior while allowing local
grid tolerance, finite-sample filtering and eager downsampling kernels.

Local inputs retain eager native names/positional fallback, canonical DN values
(TIFF scale/offset ignored), nodata/internal/external masks, PAM metadata,
datetime, both pixel dimensions, 0.5% native-grid tolerance and ceil extents.
Tiny native VRT descriptors remove NaN/infinities before interpolation without
Python pixel callbacks or full-scene arrays. GTiff-only regular-file opens,
absolute path binding and URI validation prevent accidental virtual/remote
dispatch. Local streaming rejects bbox and remote-only COG overrides explicitly.
North-up projected meters remain required; reprojection #21 stays deferred.

Added 78 focused local I/O checks and 43 API/CLI/RSS integration checks, plus URI
routing coverage. They compare eager pixels, metadata, geometry, ranking, masks,
anisotropic/up/downsampling and edge chips; exercise cleanup, failures and
interrupts; and enforce window/batch bounds. Independent combined probes include
Float64 overflow, infinities, NaN, numeric nodata and external masks. Fresh workers
process 512/2048/4096-square tiled local scenes in every paradigm at fixed buffers,
passing 64 MiB warmup / 32 MiB final RSS-growth limits. Source decoder blocks still
matter: large untiled strips can require large buffers, so the guide recommends
tiled TIFFs for tighter bounds.

Nine actual-checkpoint eager/stream calls ran in fresh CPU/two-thread workers on
Python 3.13.7. Official projected flood imagery matches exactly at stream batches
1/2: 233029 valid and 109762 positive pixels, with identical invalid pixels and
grid. A pinned public Sentinel-2 subset was explicitly converted from declared
scale/offset to canonical DN for a local TIFF. Clay v1.5 produces bitwise identical
(4,1024) float32 embeddings and matching chip metadata. RemoteCLIP preserves all
six ranked features and geometry; maximum score error is 4.18e-6, within the
predeclared rtol=1e-4/atol=1e-5. Curated weight hashes were independently checked.
The [local guide](docs/local-streaming.md) records source, conversion and metrics.
Its setup, three CLI commands and three Python calls all ran unchanged; outputs
agree across interfaces, including the deliberately resampled synthetic HLS case.

Black (176 files), Ruff, mypy (72 source/example files), seven registry entries
and diff checks pass. An isolated wheel built from the source archive installs
into a fresh base-only Python 3.13.7 `.venv`; dependency checks and archive-provided
clean-room smoke pass, including lazy import and local/STAC eager/stream output
equivalence. Final full suite: **932 passed / 12 skipped, 92.26% package/example
coverage**. Dedicated final compliance/design review found no blocker. Committed
and pushed to the matching upstream and opened
[PR #30](https://github.com/cercanasystems/whirld/pull/30). Hosted CI is tracked
separately; stop for the user’s manual merge. No feature release or version bump.

## 2026-11-22 — Approved 0.3.0 publication

After the user confirmed manual PR #29 merge and main pull, completed their
earlier explicit publication approval from exact merged commit
`58b972701a2f9155fd3cc0bc523d693e84aa74fd`. Main CI passed, the merged source matches
the verified release candidates, and all packaged Python/resource files were
compared before publication. Local streaming feature changes are excluded.

Published [v0.3.0](https://github.com/cercanasystems/whirld/releases/tag/v0.3.0)
with the wheel, source distribution and SHA256SUMS; downloaded the published assets
and verified checksums and the annotated tag's peeled commit. Wheel SHA-256:
`a1e380626f3a66c58b0fa8eac95eeecfa86215765fe89ac6fd84f5b65410aaf2`;
source SHA-256:
`c082ca2a53929b4ae0e6b2e39265784ab01d1410353b6862f8651860f29d6ac9`.
README/release notes now distinguish the published release from unreleased local
streaming. No PyPI publication or automatic PR merge.

## 2026-11-22 — Release 0.3.0 preparation and example revalidation

Branch: `release/0.3.0`, from manually merged PR #28/main `afdbb6a`.
Re-read AGENTS.md and lessons, verified the branch, recorded the plan and assigned
independent example, artifact and compliance reviewers. The user authorized a
release-preparation PR, not publication. Stop at the PR for manual merge; tagging
and GitHub/PyPI publication require separate approval.

Set the single version source to 0.3.0, prepared pending release notes, updated
candidate/source installation instructions and model/streaming guides, and made
the release procedure explicitly separate preparation, user merge and publication
approval. Historical 0.1/0.2 notes remain intact. Candidate docs do not claim that
0.3.0 assets are already published. Corrected README sensor-precedence wording to
match the existing explicit-override-first behavior.

Actual example entry points run in fresh output directories with the pinned
weights and public imagery on Python 3.13.7, CPU/two threads. Default Clay produces
finite float32 (16,1024) embeddings, bitwise identical to earlier successful output,
with reference 0 ranking 5/2/4/9/8 and valid WGS84 footprints. Measured 105.65 s /
2573.7 MiB peak RSS reflects slower public IO on this run. RemoteCLIP retains 16
features/four probability scores, exact prior geometry/scores apart from the
0.3.0 version field, and 14 urban/one farmland/one water winners (11.43 s /1594.5 MiB).
Prithvi burn-scar retains its source SHA/reflectance arithmetic and exact 512² grid,
262144 valid/208989 burn predictions, class 0/1 and nodata 255 (7.27 s /2697.1 MiB).
Previews and independent spatial/numerical checks passed. The documented
reference-5 Clay invocation then ran with the final header policy: all 16 rows
remain bitwise-identical to fresh default/historical embeddings, ranking
0/2/9/10/1 while excluding reference 5 (158.90 s /2575.0 MiB). The classification
streaming snippet retained all 16 matches and exactly matched the fresh eager
GeoJSON (17.66 s). Final-policy runs have no blank read warnings. The four example
guides preserve historical data and distinguish candidate timings and actual
PNG/SVG inspection. No example script changed; all 33 example tests pass.

The fresh Clay run exposed spurious GDAL `Cannot read` warnings. A focused probe
returned the same real B02 value 357 with/without the setting and isolated the
cause: `GDAL_HTTP_HEADER_FILE=''` asks GDAL to open an empty filename. The existing
resource-owning credential policy now uses `os.devnull` as an actual readable empty
header source. It still clears inherited header files and restores the caller's
configuration on success/failure. A real HTTP regression first proves a supplied
auth file would be forwarded, then proves the scoped reader blocks it on every
request without the warning. Auth/range/redirect tests pass (19 cases). No example
script or model inference math was changed.

Post-fix full suite: **800 passed / 12 skipped, 91.95% package+example coverage**.
Black over 171 files, Ruff, mypy over 71 source/example files, seven-entry registry and
diff checks pass. Independent source→wheel builds and fresh Python 3.13.7 base-only
installs pass metadata/version/lazy-import/resource/license/dependency checks,
local/STAC/streamed-STAC clean-room workflows, controlled HTTP eager/stream masks
for both heads, and six classification equivalence cases. Final rebuilt candidates
include the policy correction, block inherited auth and preserve the tested source
payload. No optional model packages are installed in these base environments.
Candidates are verification artifacts outside tracked source, not published assets.

New-model checks also pass on the candidate: flood and burn-scar masks, grid,
counts and validity exactly match eager at batches 1/2. The actual flood
normalization/offline reference and RN50/ViT-L14 preprocessing/state-coverage/
public eager-stream checks pass separately (3 tests, 28.93 s). Numerical score
limits, class/nodata semantics and source metadata policies remain unchanged.
Saved example and model evidence is outside tracked source.

Dedicated release review is clear; final archives are rebuilt after documentation
and policy changes and checked against the tested package payload. Prepared
[PR #29](https://github.com/cercanasystems/whirld/pull/29) on the matching upstream
branch; hosted CI is tracked separately. Stop for manual merge; no tag or release
action. No new dependencies or model
versions; CPU execution and pipeline contracts are verified, not predictive
accuracy or GPU performance.

---

## 2026-11-22 — Pass 16: flood, streamed segmentation and model variants

Branch: `feat/flood-streaming-models`, from main `d4cb5f8` (v0.2.0). Re-read
AGENTS.md and lessons, created/verified the feature branch before implementation,
recorded the plan, and assigned dedicated compliance/model/writer reviews. The
user manually merges PRs and separately approves releases. This pass does not
change the version, create a tag, merge a PR or publish a release.

**Flood:** added the official Prithvi EO 2.0 300M TL Sen1Floods11 checkpoint as
`prithvi-flood`, with pinned revision/hash/config and an explicit six-band
Sentinel-2 L1C contract. Existing trusted offline deployment loads it with the
pinned TerraTorch environment; no model-loading adaptation was needed. Local
sensor detection rejects ambiguous/shared-family or L2A hints for this new L1C
contract unless the user explicitly selects L1C. Tests verify raw DN normalization,
band order, validity and processing-level boundaries.

The supported TL policy is metadata-free, matching the fine-tuning datamodule's
`use_metadata:false`. The upstream demo optionally supplies scene coordinates,
uses reflect padding, and writes visualization-scaled classes with nodata 0.
Whirld uses normalized-zero padding, raw class 0/1 and source-invalid 255; these
policies are explicitly documented rather than claiming unchanged-demo equality.
On the official India sample explicitly projected to UTM 10 m, independent raw
normalization and no-coordinate model argmax match the backend exactly with
network denied after installation. Output is 461 pixels wide by 513 high, with
233029 valid and 109762 water/flood predictions. Optional scene coordinates materially
change predictions, so no coordinate-conditioning equivalence is claimed.

**Segmentation streaming:** added `segment_to_disk()` / `DiskSegmentResult` and
`segment --stream`, with required output and configurable batch/cache bounds.
The shared reader now exposes its target grid and opt-in validity arrays derived
before normalized missing-value fill; default embedding/classification callers
avoid that allocation. `SegmentationStream` owns one backend run; a typed,
resource-owning writer clips native non-overlapping chips into a staged tiled LZW
GeoTIFF, using a bounded output cache and atomic final replacement. Valid class 0
survives, invalid pixels become 255, padded edges are cropped, and pixel counts
exclude nodata. Exceptions/interrupts before publication preserve prior output.

Controlled HTTP tests compare eager/stream mask bytes, CRS/affine/extent/validity
for both heads across thresholds, masks, non-square edges and fractional bbox
crops. Tests cover CLI aliases, options, backend/context bounds, failures and
interrupt cleanup. Fresh actual-COG workers scale 512²→2048²→4096² at native 512,
batch 2/cache 8 MiB with bounded RSS warmup and growth. Separate writer workers scale
2048²→4096²→8192² at native 256/batch 4: output 0.65/2.59/10.34 MB, peak RSS
72,761,344/72,728,576/73,596,928 bytes (about 69–70 MiB), with no full-scene mask array.

Actual flood and burn-scar CPU eager/stream comparisons at batches 1/2 produce
exactly equal masks, grids and validity. Flood's two-chip stream runs take 3.32/3.21 s;
burn-scar's official 512-square reflectance sample takes 3.03/2.11 s and retains
262144 valid/208989 burn predictions. These are cached-weight CPU execution checks,
not downstream accuracy or GPU performance claims.

**Variants:** added pinned `remoteclip-rn50` (408 MB) and `remoteclip-vit-l14`
(1.71 GB); existing ViT-B/32 identity/backend is unchanged. Actual checkpoint loads
have zero missing/unexpected keys and cover every learned parameter. Independent
OpenCLIP preprocessing checks match the RGB contract. On the pinned public
four-chip crop, stream batches 1/3 preserve ranking/WGS84 geometry. Maximum score
errors are 4.95e-6/6.26e-6 for RN50 and 1.91e-6/1.91e-6 for ViT-L/14, within the
predeclared rtol=1e-4 / atol=1e-5. Calls take 1.39/1.29 s and 2.69/2.43 s respectively.
The Sentinel-2-to-RGB tone-mapping caveat remains explicit; no accuracy gain is
claimed from model size or these execution checks.

**Verification:** 799 passed / 12 skipped, **91.95% package+example coverage**.
Three new opt-in actual-model checks passed separately; ordinary skips also
retain previous public-data/large-weight gates. Black over 170 files, Ruff, mypy
on 71 source/example files, seven-entry registry and diff checks pass. Independent
fresh wheel/source base-only Python 3.13.7 installs pass dependency/lazy-import,
local/STAC/streamed-STAC and actual HTTP eager/stream mask/grid/validity checks
for both heads, without torch/pytest/FastAPI installed. Dedicated final review
found no blockers after moving the new sensor tests under their source layout.
No dependencies added. README, Unreleased changelog and dedicated flood,
segmentation-streaming and variant guides record setup, contracts and limits.
Package builds here are verification artifacts, not release assets. Prepared
[PR #28](https://github.com/cercanasystems/whirld/pull/28) on the matching upstream
branch; hosted CI is tracked separately and the user manually merges. Overlap
blending, REST/local raster streaming and reprojection #21 remain deferred.

---

## 2026-11-22 — Pass 15: bounded-memory classification / 0.2.0

Branch: `feat/bounded-classification`, from released main `b66ee8f` (v0.1.0).
Re-read AGENTS.md and lessons, verified the feature branch before implementation,
recorded the plan and assigned dedicated coordinator, writer and compliance work.
User authorized the classification milestone and 0.2.0 GitHub release.

Added public `classify_to_disk()` / `DiskClassifyResult` and `classify --stream`.
STAC and direct remote COG readers prepare native-size non-overlapping chips for
one loaded classification backend, with configurable batch/cache limits. Eager
classification and REST behavior retain their existing defaults and return types.
CLI streaming requires `--output`; `--all` / Python `top_k=None` retains every
threshold-passing match, while default top-k remains five.

`ClassificationStream` owns inference and usage records; strict Pydantic schemas
validate options, queries, result summary and source provenance. The separate
`ClassificationStreamWriter` owns a staged SQLite database with bounded caches,
file-backed global sorting and cursor-based incremental GeoJSON serialization.
Output preserves eager fields, inclusive threshold behavior, descending primary
score and stable chip-index ties, including existing duplicate-query semantics.
Only a complete flushed output atomically replaces its destination. Failed or
interrupted runs close resources, remove staging and preserve prior output.
Memory stays independent of completed feature count; temporary disk usage grows
with qualifying features even for a small top-k.

**Verification evidence:** focused tests cover eager/stream equivalence for
single/multiple prompts, top-k/all/empty output, real authenticated HTTP reads,
reordered bands/radiometry, masks, fractional bbox windows and partial edges.
Writer tests cover invalid probabilities/shapes, geometry, ties, incomplete runs,
SQL/serialization/output failures and interrupts. Coordinator tests prove one
backend and bounded per-call contexts. Growing HTTP scenes use fixed native 224-pixel
chips, batch 4 and cache 8 MiB; cache warmup and subsequent RSS growth stay bounded.

A separate fresh-worker writer test generates 4,000/16,000/64,000 features in
batches of 64, with unsorted scores and ties. Output grows 1.55/6.22/24.96 MB while
RSS measures 73,646,080/74,334,208/74,596,352 bytes (about 70.2–71.2 MiB). It never loads
completed GeoJSON. This isolates external sorting; framework/model and raster
memory are covered separately and are not included in these writer measurements.

**Actual RemoteCLIP CPU comparison:** pinned public Sentinel-2 item
`S2A_10SFH_20240722_0_L2A`, bbox (-121.57, 38.53, -121.48, 38.60), four documented
landscape prompts, cached verified checkpoint, two CPU threads. Streaming batches
1 and 3 retained all 16 chips, identical rank and geometry, with maximum absolute
score errors 4.9472e-6/5.3644e-6 against eager, within predeclared rtol=1e-4 / atol=1e-5.
Stream runs took 6.53/7.01 s including source/model loading and publication; the
whole eager-plus-two-stream comparison took 21.30 s. This verifies execution and
numerical equivalence, not land-cover prediction accuracy or GPU performance.

Updated streaming/direct-COG/release guides, classification example instructions,
README, changelog and the single version source to 0.2.0. No new dependencies.
**Final checks:** 704 passed / 9 skipped, 91.53% coverage across package and
examples. Black (159 files), Ruff, mypy (69 files), registry and diff checks pass.
Independent fresh wheel/source installations on Python 3.13.7 pass dependency,
version, lazy-import, resource/license and local/STAC/streamed-STAC smoke checks.
Installed classification output exactly matches eager for all-results, top-k,
empty results and ties, with bounded calls, without torch/pytest/FastAPI installed.
Final review found one large positive top-k edge at SQLite's integer limit;
omitting unnecessary LIMIT clauses preserves eager behavior for arbitrary positive
Python integers, covered by a 2**80 regression. Dedicated compliance review is
clear after that correction. Final artifacts are rebuilt and rechecked against
the reviewed source before publication.
Segmentation streaming, local-file streaming, REST streaming and reprojection #21
remain deferred. GitHub publication follows green hosted checks; PyPI is separate.

---

## 2026-11-22 — Release 0.1.0 preparation

Branch: `release/0.1.0`, from PR #25's merged main (`fd47547`), whose hosted
verification passed. User authorized the initial GitHub release; publication to
PyPI is a separate decision. Re-read AGENTS.md and lessons, recorded the release
plan and assigned dedicated compliance and artifact reviewers.

Package version now comes from `whirld._version.__version__` through setuptools
static attribute resolution, preserving lazy import. Corrected package repository
URLs, added the Apache-2.0 license text and explicit license metadata, and included
release documentation, examples, requirements, scripts and tests in the source
archive. Vendored Clay code keeps its own license/notice/provenance unchanged.
The release declares Python >=3.13.7, matching the development baseline; tested
platforms are macOS ARM64 and Ubuntu 24.04 x86-64 CI on Python 3.13.7. Newer Python
versions and other platforms remain unverified.

Added `CHANGELOG.md`, artifact installation/checksum instructions and a release
procedure. Initial 0.x notes distinguish the offline reference encoder from real
models, explain separate weight downloads/licenses, and record memory, grid,
REST and deferred-feature limits. No inference behavior or runtime dependency
versions changed.

**Verification:** 605 passed / 9 skipped, 90.98% coverage across package and
examples; Black (153 files), Ruff, mypy (67 files), registry and diff checks pass.
Both wheel and source distribution install in independent fresh Python 3.13.7
`.venv` environments with 25 base packages and compatible dependencies. Runtime
and distribution versions agree at 0.1.0; lazy imports and packaged registry,
schema and vendor notices pass inspection. Local GeoTIFF, STAC and streamed-STAC
clean-room checks pass from outside the checkout. Direct HTTP COG eager/stream
reference outputs match exactly for both artifacts: finite `(9,512)` arrays,
maximum absolute difference 0.0, without torch/FastAPI/pytest installed.

Dedicated compliance review found no remaining blockers after correcting root
license attribution and adding the README-linked PRD to the source archive.
Final archive rebuilding verifies the unchanged package payload and corrected
license/docs. Release assets include wheel, source archive and SHA-256 checksums;
publication follows green hosted preparation CI and an annotated `v0.1.0` tag on
the merged commit. The GitHub release records final publication and asset hashes.

---

## 2026-11-22 — Pass 14: direct remote COG input

Branch: `feat/direct-cog-input`, from merged PR #24 (`d9686ae`). Re-read AGENTS.md
and lessons, recorded the plan before implementation, and assigned separate I/O,
integration and compliance reviews. Execution followed the written plan in Default
mode. Publication authorized on 2026-11-22.

The library and CLI now accept direct HTTP(S) GeoTIFF URLs for embed, classify,
and segment, plus bounded-memory embedding output through `embed_to_disk` and
`embed --stream`. Signed `.tif`/`.tiff` paths route automatically; explicit
`CogOptions` / `--cog` select extensionless endpoints. Public `CogOptions` remains
available through the lazy package entry point. CLI exposes source-order `--bands`,
scalar/per-band `--scale` and `--offset`, and `--token` as an alias for existing
origin-scoped credentials.

`RasterInput` owns dispatch; typed `RasterScene` and source adapters separate
metadata interpretation from the shared resource-owning `RasterWindowReader`.
`CogWindowReader` and the compatible `StacWindowReader` share grid, mask,
radiometry and bounded batch processing. No user-created STAC document or full-file
staging is needed. Direct inputs require an explicit sensor and unambiguous TIFF
descriptions or complete explicit source-order names. Per-field transforms override
TIFF metadata; nonidentity TIFF transforms declare reflectance conversion, while
implicit identity metadata preserves canonical DN. Explicit scale 1 declares
already-scaled reflectance. TIFF masks, nodata and acquisition time survive.

Controlled actual tiled COG fixtures verify byte ranges, bbox subsets, credential
scoping on lazy reads, redirect stripping, signed-URL diagnostics/output names,
reordered/per-band radiometry, edge geometry, and eager/stream/STAC equivalence.
Fresh workers with chip128/batch4 handle 512-, 2048- and 4096-square scenes within
the fixed RSS-growth limits (64 MiB warmup, then 32 MiB), with fixtures created
outside the measured workers. Ordinary eager APIs intentionally retain the selected
region in memory; source block size remains a decoder-memory constraint.

**Public evidence:** the opt-in pinned IBM/NASA HLS sample check passes for all
16 windows against independent reflectance normalization and geometry, without
model weights. The sample is a range-readable row-strip GeoTIFF, not a tiled COG.
A real Prithvi CPU run directly from that URL completed in **8.24 seconds** with
cached weights and produced a bitwise-identical mask and grid to the existing
STAC example: **208989 burned / 262144 valid pixels**, 512 × 512. This establishes
pipeline equivalence, not prediction accuracy. Reproduction instructions and exact
metadata rules are in [direct COG input](docs/direct-cog.md).

A malformed-TIFF probe exposed signed queries in Rasterio DEBUG logs despite
sanitized raised exceptions. `RasterDiagnostics` now owns thread-scoped filters
and GDAL diagnostic settings for the reader lifetime, redacting URL queries and
bearer values while restoring its exact settings/filters after success or failure.
Focused tests cover real header errors, lazy reads, nested cleanup and unrelated
threads. No logger levels or handlers are replaced.

A fresh **Python 3.13.7 base-only package install** passes dependency checks, lazy
import (including public `CogOptions`), local/STAC/streamed-STAC smoke checks, and
direct-URL eager/stream equivalence: nine 512-dimensional reference embeddings,
maximum absolute difference **0.0**, without torch, FastAPI or pytest installed.
The fixture server runs outside the measured/installed subprocess. Black over
153 files, Ruff, mypy over 67 source/example files and registry checks pass.
Final full suite: **605 passed / 9 skipped, 90.98% coverage across whirld + examples**.
The public pixel test and real Prithvi execution ran separately from opt-in skips.
Dedicated final compliance review found no blocking correctness or AGENTS.md
conformance issues. TODO and documentation reflect completion; prepared for PR
review with hosted CI tracked separately.

No new dependencies. North-up metric grids remain required; reprojection #21,
REST remote input, classification/segmentation streaming and local-file streaming
remain outside this pass.

---

## 2026-11-22 — Pass 13: three runnable real-world examples

Branch: `docs/real-world-examples`, from merged PR #23 (`e522f3f`). Re-read
AGENTS.md and lessons, recorded the plan before implementation, and assigned a
dedicated compliance reviewer. Execution followed the written plan in Default mode.

Added [three documented examples](examples/README.md), run from a repository
checkout with Python 3.13.7 and the pinned `.venv` dependencies:

- **Clay similarity:** stream real embeddings from a pinned July 22, 2024
  Sentinel-2 region near Sacramento; rank a reference chip by cosine similarity;
  export WGS84 matches and an imagery preview. Query chips are excluded, invalid
  vectors rejected, and ties ordered by chip index.
- **RemoteCLIP classification:** score the same region against farmland/forest/
  water/urban prompts; preserve all 16 chips and four scores in GeoJSON and a
  colored preview. The script verifies probabilities, chip identity and geometry.
- **Prithvi burn scar:** download the official 6.3 MB HLS demonstration sample
  with a pinned revision/SHA-256, declare already-scaled reflectance using a local
  STAC adapter, run the actual head, and export a binary GeoTIFF plus original and
  prediction-overlay previews. Output grid and validity match the source exactly.

Example orchestration and resource setup have explicit object owners. Pydantic
models define options, reports and parsed geospatial contracts. Shared setup checks
active entries against the bundled model registry, verifies checkpoint bytes, and
records CPU/model provenance. Previews are self-contained, require no new map or
plotting dependencies, escape text, and retain source attribution. New output
folders protect previous results; downloaded/generated data are not committed.

**Actual CPU runs:** Clay produced finite `(16,1024)` arrays and ranked chips
5/2/4/9/8 for reference 0 (**43.33 s / 2596.3 MiB peak RSS**). RemoteCLIP returned
16 features, four normalized scores each; winners were 14 urban, one farmland and
one water (**10.14 s / 1589.1 MiB**). Prithvi produced a valid 512-square mask with
208989 predicted burned pixels of 262144 valid (**8.60 s / 3101.0 MiB**). Timings
include imagery/model loading, inference and preview creation after checkpoint
setup; RSS is process-lifetime peak. These establish executable examples, not
prediction accuracy or GPU performance. Guides record exact sources, licenses,
versions, commands, expected outputs and limitations.

Live execution caught a public-API mismatch: `top_k=0` is invalid even though an
internal helper has permissive branching. The classification example now requests
and verifies the pinned region's 16 chips, with a regression test and lesson.
Browser inspection caught clipped edge-chip labels; previews now place labels in
the visible footprint with wrapping/scaling. Final saved arrays, probabilities,
geographic outputs, HLS normalization and previews were independently reviewed.

**Verification:** **523 passed / 8 skipped, 90.41% coverage across whirld + examples**;
33 new example tests, Black over 138 files, Ruff, mypy over 62 source/example files,
and diff checks pass. The coverage denominator now includes example code; the
package-only source coverage remains unchanged. CI includes examples in style,
typing and the >=80% coverage gate. Real model/data runs were executed separately;
ordinary opt-in integration tests remained skipped. No production inference or
dependency changes; unrelated package-install/GPU checks were not repeated.
Merged in [PR #24](https://github.com/cercanasystems/whirld/pull/24); main updated
to `d9686ae`. Reprojection issue #21 remains deferred.

---

## 2026-11-21 — Pass 12: real Clay streaming validation

Branch: `test/real-model-streaming-validation`, from PR #22's merged main
(`b863f4b`). Re-read AGENTS.md and lessons, recorded acceptance criteria before
implementation, and assigned a dedicated compliance reviewer. Work followed the
written plan in the session's Default mode.

Added `scripts/validate_clay_streaming.py`: `ClayStreamingValidation` owns pinned
checkpoint verification, sequential fresh CPU workers and persisted reports;
`InferenceWorker` owns each public API invocation; `EmbeddingComparison` checks
finite float32 (n,1024) arrays, strict metadata and predeclared tolerances. Pydantic
models define options, requests, measurements, checkpoint/runtime identity and
reports. The runner requires an installed model and a new output directory.
No production inference code or dependencies changed.

**Actual real-model evidence:** the curated Clay v1.5 checkpoint's size/SHA-256
matched the bundled registry. On the pinned public Sentinel-2 scene, all four-chip
streamed outputs at batch sizes 1, 2 and 3 matched eager exactly (maximum absolute
error and RMSE 0.0), inside the predeclared rtol=1e-4 / atol=1e-5. Metadata matched
except timestamps, and batch 3 exercised a partial final batch.

At fixed chip 256 / batch 1 / two CPU threads, enlarging the region from 4 to 16
chips measured peak process RSS **2625.5 -> 2625.8 MiB**, with API-call time
**13.96 -> 35.31 s**. Fresh-process RSS includes imports/model loading; elapsed time
includes loading, remote reads, inference and publication. These small-region
measurements complement the earlier reference scaling test, not a standalone
proof of asymptotic memory bounds. GPU inference was not run. Full runtime versions,
all measurements, pinned inputs and reproduction commands are in
[docs/real-model-streaming.md](docs/real-model-streaming.md).

**Verification:** **490 passed / 8 skipped, 93.09% coverage**; Black over 129 files,
Ruff, mypy over source plus new script (58 files), and diff checks pass. Added 18
hermetic validation tests plus a gated public API real-model test. The acceptance
matrix ran using the standalone runner; the pytest wrapper is intentionally skipped
in the ordinary suite. Independent compliance review also directly inspected the
saved arrays and sidecars and found no blockers. New tests mirror script/API
locations. No packaging/live unrelated model tests were repeated for this
validation-only change. Issue #21 remains deferred. Publication authorized on
2026-11-22; this pass was merged in PR #23 (`e522f3f`).

---

## 2026-11-21 — Pass 11 AGENTS.md conformance cleanup

Addressed the scoped audit findings before PR creation. The I/O-to-coordinator
acquisition boundary now carries an immutable Pydantic `AcquisitionMetadata` model,
which owns timestamp parsing, override/fallback rules and UTC normalization. The
existing eager tag-dictionary helper delegates to that model for compatibility.
Replaced the untyped warped handle with a minimal Rasterio read protocol and
explicit lifetime checks. Completed nontrivial method docstrings, moved new tests
into source-mirroring core/io/CLI folders, and added the detailed
[streaming guide](docs/streaming.md), retaining concise README examples.

**Verification:** **472 passed / 7 skipped, 93.09% coverage**; Black/Ruff, mypy over
57 source files, annotation/docstring inspection and diff checks passed. New tests
exercise timestamp fallback/override/UTC behavior, metadata immutability, and
unopened/closed VRT reads. Independent review found no new blocker. The earlier
live COG and base-install results remain recorded below; this cleanup reran the
full hermetic suite rather than repeating unaffected live-data checks.

Updated TODO and lessons to require a conformance audit before declaring PR
readiness. Legacy eager data containers, older flat tests, and GDAL adapter option
maps remain documented scope exceptions. Work followed a written plan in the
session's Default mode. This cleanup is included with the feature implementation
on `feat/bounded-memory-cog-inference`, merged in PR #22 (`b863f4b`); no
dependencies changed.

---

## 2026-11-21 — Pass 11: bounded-memory STAC COG embeddings

Branch: `feat/bounded-memory-cog-inference`, based on merged PR #20. Re-read
AGENTS.md and lessons, then committed the remediation status and implementation
plan first (`c2e0288`). Feature implementation and final documentation were merged
in PR #22 (`b863f4b`) with the conformance cleanup recorded above. The following
results record local verification evidence.

**Implementation:** `StacWindowReader` owns item selection, common-grid warped
assets, per-origin credentials, bounded I/O caches, and lazy chip layout. It reads
clipped windows, reuses band/radiometry normalization, then pads chips.
`EmbeddingStream` binds a `ModelStore`, loads one backend per run, passes batch-local
location and UTC acquisition metadata, and releases batches after writing.
`EmbeddingStreamWriter` writes NPY rows and JSON chip records sequentially into
staged files, validates completeness, and publishes with ordinary-error rollback.
Pydantic models define execution options, batches, metadata headers and disk results.

**Public surface:** `whirld.embed_to_disk(...)` returns `DiskEmbedResult` paths and
counts; `whirld embed --stream --batch-size 8` exposes the same disk workflow.
Existing `embed()` behavior and NPY/sidecar schemas remain available. Streaming is
STAC-item input, embedding models, NPY output; it accepts bbox, overlap, sensor,
CRS assignment, credentials and datetime overrides. Assets must share one CRS and
be north-up/unrotated, although resolutions and origins may differ. Ordinary
secondary-asset reprojection remains available in the eager reader.

**Numerical correction discovered by live testing:** GDAL's automatic bilinear
scale estimates varied with requested chunk dimensions. A fractional interior
window produced different pixels when split into small reads. Shared
`StacWarpPolicy` now supplies physical source/target pixel-size ratios for aligned
assets. Independent four-neighbor interpolation tests for 10/15/20 m sources verify
the correction; synthetic and live comparisons pass at their original tolerances.
This also corrects affected eager outputs, so some previous fractional-bbox results
can change. Cross-CRS/rotated secondary assets are rejected explicitly by streaming
until deterministic general reprojection is implemented.

**Verification:** **463 passed / 7 skipped, 93.07% coverage** on Python 3.13.7.
Black/Ruff, whole-package mypy (57 source files), four bundled registry entries,
dependency consistency and diff checks pass. Rebuilt base-only package passes lazy
import, offline pull, local GeoTIFF/STAC embedding and streamed-output equivalence;
the clean-room script now tests `--stream`. Two live public Sentinel-2 tests pass
for both Clay normalization contracts. Tests cover mixed resolutions, radiometry,
mask/nodata interactions, bbox, overlapping/partial chips, exact metadata/order,
UTC propagation, backend reuse, HTTP range bytes and origin-scoped lazy reads,
failure/interrupt cleanup, incomplete writes and publication rollback.

**Memory evidence:** `scripts/benchmark_streaming.py --sizes 2048 4096 8192` on this
macOS host with bundled GDAL 3.12.2, offline CPU reference encoder, chip 128/batch 4:

| Scene | Chips | Output bytes | Peak RSS |
|---|---:|---:|---:|
| 2048² | 256 | 544,398 | 146.9 MiB |
| 4096² | 1,024 | 2,177,638 | 147.6 MiB |
| 8192² | 4,096 | 8,714,214 | 151.9 MiB |

Fixtures are generated outside fresh measured subprocesses. Regression tests
verify cache warmup and the subsequent memory plateau. Memory still depends on
model/framework buffers, chip/batch/band sizes, source decoder blocks and bounded
cache budgets; tiled COGs are recommended. Publication of the two output files is
not crash-atomic or safe for concurrent writes to the same destination. Real
checkpoint/GPU inference remains opt-in and was not run. Direct remote TIFF,
classification/segmentation streaming and REST streaming remain follow-ups.

---

## 2026-11-21 — PR #20 OOP alignment (merged)

Revisited the remediation implementation against AGENTS.md's OOP requirement on
`fix/holistic-review-remediation`, retaining the 18 fixes and public Python/CLI/REST
behavior. Responsibilities now belong to explicit objects:

- `ModelEntry` owns registry document parsing, packaged-schema validation, and
  provenance fingerprints. Runtime registry loading and `scripts/check_registry.py`
  share its validated constructor.
- `ModelStore` owns cache paths, registry dependencies, acquisition, transactions,
  recovery, and artifact leases. `ModelSession` and backend loading use that same
  store. `CacheLock` coordinates independent stores without a global mutex or a
  signature-inspecting decorator; public cache functions remain thin delegates.
- `InferenceService` owns the application session, lifecycle, and admission policy.
  FastAPI routes consume an injected service. Separate apps retain independent
  concurrency limits; failed startup releases loaded models.
- Immutable `InferenceOptions` own per-call batch policy. Backend defaults remain
  unchanged across overrides, failures, and overlapping requests.
- `CheckpointReader`, `PrithviDeployment`, and `StacAccessPolicy` own trust-aware
  checkpoint loading, temporary offline deployment resources, and per-read
  credentials/GDAL scope. Pure transforms and response serializers remain functions.

Ownership review also exposed and corrected three boundary gaps: relative cache
roots drifting after a working-directory change; explicit STAC port `0` being
treated as a default port (plus malformed-origin error conversion); and RemoteCLIP
architecture selectors initiating unregistered downloads before checkpoint checks.
RemoteCLIP now permits only local `RN50`, `ViT-B-32`, and `ViT-L-14` definitions,
validated at registry ingestion and backend dispatch. README and registry
contribution guidance document that restriction.

**Verification:** 400 tests passed, 7 opt-in tests skipped, **92.46% coverage** on
Python 3.13.7. Black/Ruff, mypy over 53 source files, all four bundled registry
entries, dependency checks, and diff checks passed. A rebuilt base-only package
passed the clean-room script's lazy import, offline pull, local GeoTIFF, and local
STAC embedding checks. Two live public Sentinel-2 COG radiometry tests passed
separately. New regression coverage exercises cross-store thread/process locking,
fixed path identity, service injection and startup cleanup, actual per-call tensor
batch sizes including concurrent calls, credential restoration, and rejected
external RemoteCLIP sources. Large real-checkpoint/GPU tests were not run.

The TODO has completed, struck-through items and a review record; lessons capture
the requirement to preserve ownership when implementing security/correctness fixes.
Merged in PR #20 (`f85153e`); all four PR CI checks passed on `79fc69a`.

---

## 2026-11-21 — PR #20 hosted CI compatibility

Both CI jobs failed at Python setup for both push and pull-request runs:
`ubuntu-latest` selected Ubuntu 26.04, but setup-python has no Python 3.13.7 x64
build for that OS. Pinned both jobs to `ubuntu-24.04`, verified against the
published Python build manifest. The project Python version remains 3.13.7.

All four checks passed on `9f88c3e`: both the
[push run](https://github.com/cercanasystems/whirld/actions/runs/44903259658) and
[pull-request run](https://github.com/cercanasystems/whirld/actions/runs/44903263698).
Hosted Linux results: **347 passed / 7 skipped, 91.78% coverage**; Black/Ruff,
whole-package mypy (50 source files), registry validation, dependency installation,
and the separate fresh base-package smoke test all pass. No application changes
were needed for these CI failures.

---

## 2026-11-21 — Holistic review remediation (merged)

Branch: `fix/holistic-review-remediation`. Implemented all 18 findings in the R1–R5
sequence in [tasks/todo.md](tasks/todo.md), where each task links to its GitHub issue
(#2–#19). Changes are verified and merged in PR #20. Issues #2–#19 are closed.

**R1 — Security boundaries:** actual safetensors parsing with no pickle fallback;
explicit trust at executable checkpoint loading; cache/model/artifact path
containment; GTiff-only uploads; origin-scoped STAC credentials with safe redirect
handling; packaged JSON Schema and backend compatibility validation at runtime and
in the registry checker. Authenticated GDAL asset reads require GDAL >=3.10.

**R2 — Data correctness:** missing or duplicate named bands fail before inference;
unsupported geographic/non-meter/rotated grids are rejected; anisotropic metric
pixels and partial STAC edge cells retain their extents. Local/upload masks and
nodata survive resampling and normalization. Classification GeoJSON uses WGS84
with source CRS provenance. Segmentation reserves 255 for missing data, preserving
class 0. STAC/TIFF acquisition times are parsed and normalized to UTC.

**R3 — Offline and cache integrity:** Prithvi deployment disables redundant
pretrained-backbone downloads before loading the local task checkpoint. Model
pulls stage complete installations before replacement, retain usable installations
on failure, recover interrupted swaps, and validate required artifacts and recorded
sizes. Registry fingerprints detect changed contracts; backend loading holds a
lease through artifact consumption. Bundle upgrades add new models and refresh
unedited entries while preserving user overrides. Primary checksums are verified
during acquisition; ordinary installed-status checks do not rehash large files.

**R4 — API/server contracts:** blocking work runs outside the event loop with one
active inference per app and protected model state. `/models` status reads also
run off-loop. REST `/embed` defaults to an archive containing `embeddings.npy` and
`metadata.json`; explicit raw `.npy` omits the former unbounded metadata header.
Typed multipart models expose constraints in OpenAPI and reject invalid domains
with 422; Python/CLI paths enforce the same domains. URL-derived disk outputs use
safe local basenames. README documents migration and compatibility behavior.

**R5 — Verification:** **347 passed / 7 skipped, 91.78% coverage** on Python 3.13.7;
Black/Ruff pass; whole-package mypy passes all **50 source files**, resolving the
previous 25-error baseline. Bundled registry validation, dependency compatibility,
and diff checks pass. Two pinned live Sentinel-2 radiometry checks pass. Independent
pyogrio inspection confirms GeoJSON coordinates. New GitHub Actions jobs cover
tests with an 80% coverage gate, lint/format, typing, schema validation, and a
separate fresh base-install smoke test. FastAPI's serve extra now requires >=0.114
for validated multipart form models; JSON Schema and safetensors dependencies and
typing stubs are declared and pinned appropriately.

A fresh base-only package installation in an isolated `.venv` on this macOS host
passes lazy import, reference pull, local GeoTIFF embedding, and file-backed STAC
embedding with empty application/external-model caches. Regression tests use
harmless pickle payloads, temporary directories, real loopback HTTP/GDAL reads,
standard HTTP parsing, and concurrent requests. Independent review additionally
caught and fixed interrupted-backup resurrection, reserved artifact collisions,
blocking status reads, and races between manifest validation and weight loading.

**Validation limits:** no large checkpoints, GPU inference, or macOS VM run in this
pass. Linux CI subsequently passed after the runner fix logged above. Real-model
tests remain opt-in. Prithvi's ordinary offline
test inspects deployment behavior with a stand-in; its gated real-checkpoint test
now blocks network access with an empty external cache. GitHub issues #2–#19 are
closed after PR #20 merged. Pass 11 is implemented on its subsequent feature
branch; see the latest entry above.

---

## 2026-11-21 — Pass 10: STAC asset scale/offset handling

Merged in [PR #1 — Apply STAC asset radiometry before model normalization](https://github.com/cercanasystems/whirld/pull/1)
on 2026-11-21 at 11:31:55 UTC (`85894cf`, branch `feat/stac-asset-offsets`).

The STAC reader retains typed scale,
offset, nodata, and selected band indices. Raster extension v1 and v2 metadata
are supported. Conversion uses physical reflectance and the sensor's explicit
canonical DN convention before model normalization, preserving both real Clay's
DN-based means and the other bundled models' reflectance-based means. Existing
sensor entries cached before this change retain compatible unit defaults.

For example, a stored pixel value of 3000 with scale 0.0001 and offset -0.1
becomes reflectance 0.2, or canonical DN 2000 for real Clay, before normalization.
Absent transform metadata preserves the legacy DN interpretation. Multiband
assets retain the selected band's index and corresponding radiometric metadata.

Missing pixels stay excluded during interpolation and receive normalized padding
only afterward. Regression tests caught two GDAL behaviors: explicit nodata can
override internal masks, and multiband warps can consider nodata valid because
another band is valid. A lazy single-band VRT combines the selected sentinel and
explicit mask before warping, preserving remote range reads.

Validation: **218 passed / 7 skipped, 89.04% coverage** on Python 3.13.7; 48 new
unit cases, plus two passing opt-in tests against a pinned public Sentinel-2 item.
The live checks compare independently read pixels and arithmetic for both Clay
normalization conventions without downloading checkpoints. Black/Ruff, targeted
mypy for all five changed source modules, and dependency compatibility checks
passed during PR validation. These results do not establish whole-package typing
or real-checkpoint inference coverage.

Fresh installation exposed incompatible dependency versions. Updated Typer and
Rasterio pins, pinned TorchGeo 0.9.0, capped the Prithvi extra at TorchGeo <0.10,
and added development type-checking dependencies. No model checkpoints downloaded.

Scope limits: STAC radiometry assumes reflectance; item/collection inheritance and
local TIFF scale/offset tags are not interpreted. Remote range reads are preserved,
but inference still materializes the requested region in memory.

Next: complete the post-merge holistic review's 18 findings, tracked in GitHub
issues #2–#19 and linked individually in the [remediation roadmap](tasks/todo.md).
The R1–R5 security, correctness, offline/cache, API, and verification work now takes
priority. Pass 11 (bounded-memory COG embedding inference) is deferred until that
gate passes; the remediation findings are not fixes delivered by this PR.

---

## 2026-06-29T10:12:04Z — Clean-room install testing (Linux x86 + macOS ARM, PRD §17.3)

Stood up the **clean-machine "five-minute test"** the PRD's acceptance gate (§17.3)
calls for — a fresh OS with **only the published package + base deps, no system/Homebrew
GDAL** — across **both** target platforms. One OS-agnostic smoke test
([scripts/clean_room_test.py](scripts/clean_room_test.py)) is driven by two thin
environment provisioners (Docker for Linux, a Tart VM for macOS). It immediately earned
its keep by catching a real packaging gap that the dev machine masked. Grew out of the
Pass 9 STAC work (the live `/vsicurl/` path is one of the things it validates).

**Shared smoke test — `scripts/clean_room_test.py`**

OS-agnostic; depends only on the installed package (fixtures generated inline with
rasterio — never the repo's `tests/` tree). Steps: assert `import whirld` is lazy (fresh
interpreter) → `pull clay-v1` → `embed` a local GeoTIFF → `embed` a `file://` STAC item
(hermetic `/vsicurl/`) → optionally, if `WHIRLD_TEST_STAC_URL` is set, a *real* remote
STAC item (live HTTP range reads). Reports python/rasterio/bundled-GDAL versions; any
failure exits non-zero with the reason.

**Linux x86 — `docker/clean-room.Dockerfile`**

Fresh `python:3.13-slim`, base deps only, no system GDAL.
- **Finding (fixed):** `-slim` lacks `libexpat.so.1`, which rasterio's bundled GDAL needs
  to import — `apt-get install libexpat1` (the one syslib the wheel doesn't vendor);
  system GDAL stays uninstalled. Exactly the "works on my Mac" gap a clean room exists to
  catch.
- **Pass:** lazy import → pull → embed GeoTIFF → embed `file://` STAC item → all
  `(1, 512)`, on rasterio 1.5.0 / bundled **GDAL 3.12.1**.
- **Live `/vsicurl/`:** given a current Earth Search Sentinel-2 item (`S2B_43XEA_…_L2A`)
  + a small `--bbox`, fetched the item and range-read its COG assets from S3 (assets
  keyed by **common name** → resolved via the alias tier) → real embeddings. End-to-end
  on a clean Linux box.

**macOS ARM — `scripts/clean_room_macos.sh` + `scripts/_clean_room_macos_provision.sh`**

A throwaway **Tart** VM (Cirrus Labs' Apple-Silicon VM CLI) — the macOS half of the gate,
the leg most likely to expose the classic geospatial pain point (a clean Mac with **no
Homebrew GDAL**).
- Host driver clones/boots a `macos-sequoia-base` VM headless with the repo mounted
  (`--dir`), waits for IP + sshd, pipes the provisioner over SSH (admin/admin), and tears
  the VM down on exit (`KEEP_VM=1` to keep).
- In-guest: `brew install python@3.13` (no GDAL formula), venv, `pip install` (base deps),
  run the shared smoke test. Reuses `clean_room_test.py` verbatim, including the
  `WHIRLD_TEST_STAC_URL` passthrough.
- Scope: **local on-demand**, mirroring the Docker leg; **smoke only** (no full pytest in
  the VM). Both scripts are shellcheck-clean.
- **Honest status:** the scripts are statically validated (syntax + shellcheck) but the
  Tart run was **not executed in-session** (a ~30–40 GB macOS image pull + VM boot isn't a
  safe in-session action). First real run on an Apple-Silicon host is where any
  macOS-specific quirk would surface — and the smoke test prints versions + asserts, so it
  would report, not hide it (the same value the Linux leg delivered).

**Deferrals**

- **CI wiring.** Both legs are local-run today. A CI macOS leg needs **Cirrus CI**
  (Tart-native) or a **self-hosted Apple-Silicon runner** — GitHub-hosted runners can't
  run Tart (no nested virtualization). The Linux leg can run on any runner.
- Published wheel + `whirld[cuda]` validation + multi-version (3.10–3.12) CI remain (PRD
  §15).

---

## 2026-06-27T16:55:00Z — Pass 9: STAC item URL input (PRD §9)

Whirld now accepts a **STAC item URL** as input to `embed` / `classify` / `segment`,
not just a local GeoTIFF. The whole slice hangs off the seam that was already cut: each
command's `resolve()` built one `RasterSource`, and the three `_looks_like_url`
branches simply *raised* "not available in this build." Those raises are replaced with
one new reader; **nothing downstream changed** (sensor detection, alias band selection,
chipping, Clay metadata all run unmodified).

**What was implemented**

- **`io/stac.py` (new) — `read_stac_item()`.** Fetches the item JSON, resolves the
  sensor, maps each contract band to a STAC asset, reads the assets with COG range
  requests onto one grid, and returns a `RasterSource`:
  - **Fetch** uses the **standard library** (`urllib`) — *no new dependency*. Local
    paths / `file://` are read directly (so tests are fully offline); http(s) carries a
    bearer token when given.
  - **Sensor**: explicit `--sensor` → else inferred from item `properties`
    (platform/constellation/collection) → else a clear "pass --sensor" error.
  - **Band → asset matching** is 3-tier and alias-driven: native band id (`B04`) →
    `eo:bands[].name` → `eo:bands[].common_name` / asset key == the contract alias
    (`red`). Assembled band descriptions are the **native band names**, so the existing
    `_select_bands_by_alias` matches by name with zero special-casing.
  - **Assembly** opens each asset via rasterio `/vsicurl/` + `WarpedVRT`, reprojecting
    onto one grid at the contract's target resolution. GDAL is tuned for object stores
    (`GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR`, `VSI_CACHE`, bearer via
    `GDAL_HTTP_HEADERS`).
  - Two free reuses: the item's `datetime` → stamped as `TIFFTAG_DATETIME` (Clay gets
    real scene time); the platform → stamped so `_run`'s own sensor detection
    reproduces the answer.
- **`--bbox MIN_LON,MIN_LAT,MAX_LON,MAX_LAT` (EPSG:4326)** windows the read — the COG
  range-request fast path. Verified: a 300×300 fixture → a 209×227 windowed read
  (4 chips → 1). Without `--bbox` the full item is read (with a size warning for large
  scenes).
- **Auth**: `--stac-token` / `WHIRLD_STAC_TOKEN` (already read by `config.py`) →
  `Authorization: Bearer` on the fetch and the asset reads.
- **Wiring**: `api.embed/classify/segment` route URL/`.json`/`file://` inputs through a
  shared `_read_input` helper (lazy-imports `io.stac`); `usage.jsonl` now records
  `input_type="stac"` vs `"geotiff"`. CLI gains `--bbox`/`--stac-token` on all three
  commands (shared `cli/commands/_stac.py` parser).

**Verification**

- `whirld embed <local item.json> --model clay-v1` (file:// assets) → `(4, 512)`
  embeddings, exit 0, `usage` shows `input_type=stac`; sensor inferred from item
  metadata. Common-name-keyed assets resolve via the alias tier.
- `--bbox` reduces the chip count; a malformed `--bbox` → exit 7; an unreachable URL →
  `NetworkError` (proving the path is wired, vs the old deferred message).
- **170 passed, 5 skipped** (gated, incl. the new `WHIRLD_TEST_STAC_URL` real test),
  **89% coverage** (`io/stac.py` 91%). `black` + `ruff` clean. `import whirld` still
  imports no rasterio/numpy/torch (the reader is lazy).

(The clean-room install validation that grew out of this pass is logged as its own
entry, dated 2026-06-29.)

**Scope / deferrals (documented)**

- **Library + CLI only.** REST `/embed|/classify|/segment` STAC bodies still return
  `400` — a small follow-up.
- **Single item, not a search.** Multi-item STAC *search*/mosaic (pystac-client /
  stackstac) is a later slice; the `stac` extra is reserved for it (`pystac-client`).
  The item path itself needs no extra.
- **Bearer auth only.** Planetary-Computer URL *signing* is a follow-up.

---

## 2026-06-27T15:30:00Z — Pass 8: Registry governance (security + license posture)

Settled Whirld's **registry governance** as one policy before remote registry sync
(PRD §8) makes the registry a live attack surface. After the backend refactor a
model's YAML selects its **backend, weights, normalization, and license**, so
"schema-valid" is no longer a sufficient gate for what gets pulled and executed. This
pass decides and *enforces* the security and license posture together.

**Threat model.** The execution risk is **pickle deserialization** —
`torch.load(weights_only=False)` (`.ckpt`/`.pt`) and open_clip flat state_dicts run
arbitrary code on load. Today every entry is first-party/curated; the risk arrives
with community submissions + remote sync.

**What was implemented**

- **`core/governance.py` (new) — one source of truth**, reused by the runtime pull
  gate, the CLI license display, and the registry CI checker (no policy drift). Pure
  stdlib, so the lazy top-level-import promise holds.
  - `OSS_LICENSES` allowlist + `is_oss_license()` (case/space-normalized; unknown ⇒
    non-OSS, fail-safe).
  - `weights_are_pickle(entry)` — primary `source.files[0]` extension; `.safetensors`
    safe, `reference` safe, pickle exts **and anything unrecognized** unsafe.
  - `TRUSTED_SOURCE_ORGS` (`made-with-clay`, `chendelong`, `ibm-nasa-geospatial`) +
    `source_org()`.
  - `evaluate_automerge(entry)` → `AutomergeDecision(auto, reasons)`: **auto ⇔**
    community **∧** OSS license **∧** trusted org **∧** safetensors. First-party
    entries always route to review (maintainer-curated); pickle only ever ships via a
    reviewed first-party entry.
- **Runtime security gate** (`core/fetch.pull`): a **community + pickle** entry is
  refused *before download* with a new **`SecurityError` (exit code 9** — a documented
  Whirld extension beyond the PRD's 1–8). First-party pickle (our shipping models) is
  unaffected; sha256 verification stays.
- **Closed backend allowlist — locked by test.** `models/loader.load_backend` already
  dispatches by an allowlisted id to a hardcoded branch and never imports a module
  path from YAML. A new test asserts dynamic/module-path ids (`os.system`,
  `subprocess`, `whirld.models.clay`, `../etc/passwd`) are rejected and **nothing is
  imported**.
- **Schema + model.** `trust` (`first-party | community`) added — **required** in the
  schema, `ModelEntry.trust = "community"` (optional-at-parse so an older registry
  cache still loads). `license` description tightened to recommend SPDX. The four
  bundled YAMLs declare `trust: first-party`.
- **License surfaced prominently.** `whirld pull` prints the license **before**
  download and a yellow ⚠ terms warning for non-OSS; `whirld info` annotates the
  license `(OSS)` / `(non-OSS — review terms)` and shows the trust tier.
- **Merge-gate enforcement.** `scripts/check_registry.py` loads each entry
  (schema-valid) → `evaluate_automerge` → prints AUTO-MERGE / REVIEW / INVALID; exits
  **0** (all auto-mergeable) / **1** (any needs review) / **2** (schema error) — what
  the external registry repo's CI runs on community PRs.
  `registry_data/CONTRIBUTING.md` (new) replaces "merge on schema validation" with the
  real policy (schema-valid **AND** OSS-allowlist license **AND** trusted source
  **AND** safetensors; pickle only for first-party), the security rationale, the
  license posture with **OlmoEarth as the declined worked example**, and a GitHub
  Actions snippet wiring the checker.

**Verification**

- `whirld info clay-v1.5` → `License: Apache-2.0 (OSS)` + `Trust: first-party`.
- `check_registry.py` over all four bundled entries → REVIEW (maintainer-curated),
  exit 1; a crafted community + OSS + safetensors + trusted-org entry → AUTO-MERGE,
  exit 0; a schema-invalid entry → exit 2.
- A crafted **community + pickle** entry → pull raises `SecurityError` (exit 9) with
  the RCE refusal.
- **156 passed, 4 skipped** (gated real-model), **88% coverage**. `black --check` +
  `ruff` clean. `import whirld` still imports no torch/terratorch/numpy/open_clip/
  fastapi (governance is pure stdlib).

**Design notes / risks**

- **Trust is self-declared in YAML** — safe only because (a) the merge gate (CI +
  human) controls who can set `first-party` for auto-merge, and (b) the runtime
  refuses community pickle regardless. Defense in depth; documented in CONTRIBUTING.
- **License matching is best-effort** (SPDX recommended, not enforced) — conservative:
  unknown/odd strings fall outside the OSS allowlist → warn + no auto-merge.
- Pull **warns** (never blocks) on non-OSS license; the *block* is at merge time. The
  runtime *does* block execution of community pickle. Our bundled models are pickle but
  first-party, so they pass the runtime gate and are correctly "review" (not
  auto-merge) at the CI gate.

---

## 2026-06-27T13:48:34Z — Decision: OlmoEarth NOT integrated (license posture)

Evaluated adding **OlmoEarth** (Ai2's geospatial foundation model) as a 4th model. A
research spike proved it's fully runnable, but the **decision is not to integrate** —
its license does not fit Whirld's all-Apache-2.0 posture. Findings preserved here so a
future revisit needs no re-spike.

**Why declined:** OlmoEarth ships under the custom **"OlmoEarth Artifact License"**
(not OSS). Commercial use is allowed, but with use restrictions — **no
military/defense/surveillance, no extractive-industry use** (oil/gas/mining/
deforestation) — plus required Ai2 attribution and license-propagation on
redistribution. Shipping a use-restricted model in the default registry conflicts with
the project's open posture (the other three are Apache-2.0).

**Spike verdict (GREEN) — for the record:**
- Real, **ungated**, installs + runs on **Python 3.13** via `olmoearth-pretrain`
  (light inference deps: torch/einops/huggingface_hub/numpy; no vendoring, no torch
  downgrade). `[training]` extra is heavy and not needed for embeddings.
- Repos: `allenai/OlmoEarth-v1-{Nano,Tiny,Base,Large}` (+ v1_1/v1_2). Chosen Base rev
  `93589e2dee5b5c95a660d1e9365bc017ea7f35d6`: `weights.pth` 830 MB (sha256
  `551c1cc5…c8b6e11`) + `config.json` (sha256 `bd7759b9…d5512bf`). Plain `torch.save`
  state_dict (pickle, not safetensors).
- Load: `olmoearth_pretrain.model_loader.load_model_from_id(ModelID.OLMOEARTH_V1_BASE)`;
  0 missing/unexpected keys. **Embedding model**, dim **768**.
- Input: 12 S2 L2A bands, resolution-grouped order
  `[B02,B03,B04,B08,B05,B06,B07,B8A,B11,B12,B01,B09]` (omits B10); custom norm
  `(x − (mean−2·std))/(4·std)` — **expressible as our `per_band_zscore`** with derived
  `mean'=(mean−2·std)`, `std'=(4·std)`, `scale=1`. Unusual **BHWTC** tensor layout +
  a `MaskedOlmoEarthSample` (mask + timestamps); tile ≤128, patch 1–8. Output
  `(B,H',W',T,S,D=768)` → mean-pool → per-chip 768-vec.

**If revisited:** it'd be a clean drop-in under the registry-driven design — one new
`olmoearth` backend (BHWTC + masked-sample construction + pooling) + one dispatch line
+ a registry YAML (contract/normalization/output all expressible as data). Start with a
smaller variant (Nano/Tiny), Sentinel-2 only. The license posture is the only blocker.

---

## 2026-06-27T13:41:36Z — Refactor: registry-driven backend selection

**Why:** before adding a fourth model (OlmoEarth), make "everything goes through the
registry" actually true. Audit found the data was fully registry-driven, but backend
*selection* was hard-coded: `models/loader.py` held a `_BACKENDS` dict mapping each
model **name** → a backend, so adding a model — even one reusing an existing backend
— required a Python edit. The pipeline (contract, source, output, normalization) was
already pure data.

**Change:**
- Registry entries now declare a `backend:` id (schema + `core/registry.ModelEntry`).
  All four bundled YAMLs set it (`clay-reference`, `clay`, `remoteclip`, `prithvi`).
- `load_backend` dispatches by `entry.backend` (lazy-importing only that backend);
  the name→backend dict is **gone**. Adding a model that reuses a backend is now
  **pure YAML, zero code**; only a genuinely new architecture needs a new backend
  class + one branch.
- Schema *requires* `backend` (gates new submissions); `ModelEntry.backend` is kept
  optional-at-parse so a registry cache seeded by an older version still loads —
  the loader gives a clear "refresh the registry" error if it's actually missing.

**Verified:** 139 passed, 4 skipped, 88% coverage, black + ruff clean, lazy import
intact. New `unit/test_loader.py` locks in the behavior (every bundled model declares
a backend; unknown/missing backend → clear error).

---

## 2026-06-27T13:21:42Z — Pass 7: Prithvi segmentation (burn-scar first; the 3rd paradigm)

**Why:** the last capability paradigm and the final `501` route. It introduces a
new output modality — a dense **per-pixel mask GeoTIFF** with **tile reassembly**
(every prior model was chip→vector). A spike verified the real mechanics and
corrected the PRD twice. User chose **two models + `--head` alias** and **burn-scar
first**.

**Verified end-to-end (real weights, on this machine):**
- `whirld pull prithvi-burn-scar` → downloads the `.pt` + the TerraTorch config,
  sha256 `0c5f9334…62954d3` ✓.
- `whirld segment --model prithvi-burn-scar <hls>.tif` → TerraTorch loads the real
  weights, forward runs, writes a single-band **uint8 mask GeoTIFF** (320×320,
  EPSG:32613, nodata 0, classes {0,1}).
- `--model prithvi-eo-2 --head burn-scar` resolves to the same model; `POST
  /segment` returns `image/tiff`; gated real test passes.
- Suite: **135 passed, 4 skipped** (gated Clay/RemoteCLIP/Prithvi), **88% coverage**,
  black + ruff clean, `import whirld` imports no terratorch/torch.

### Ground-truth corrections to the PRD
- **TerraTorch installs cleanly on Python 3.13** (`terratorch==1.2.8`) — no vendoring.
- **Single-image (T=1), not before/after (T=2)** — the published flood/burn-scar
  heads are single-scene binary segmentation; the PRD's temporal stacking is wrong.
- **Two separate fine-tuned checkpoints**, not one switchable model — exposed as
  `prithvi-burn-scar` / `prithvi-flood`, with `prithvi-eo-2 --head X` as an alias.
- Real repo `ibm-nasa-geospatial/Prithvi-EO-2.0-300M-BurnScars` (rev `a3f2c410…`),
  Apache-2.0, ungated; needs **both** the `.pt` and a YAML config.

### What was implemented
- **New output modality.** `core/chips.reassemble_mask` (inverse of chipping:
  place per-tile masks, crop padding); `io/output.write_mask_geotiff` +
  `mask_to_geotiff_bytes` (single-band uint8 LZW GeoTIFF, nodata, carry CRS/transform;
  bytes for the REST `image/tiff`).
- **Backend.** `models/prithvi.py` `PrithviBackend.segment`: lazy `terratorch`, build
  via `LightningInferenceModel.from_config(yaml, ckpt).model`, feed our
  contract-normalized HLS tiles (add the T=1 dim), `argmax`/threshold the
  `(B,2,H,W)` logits → uint8 mask. `model` injectable for tests; `embed`/`classify`
  decline. `models/base.segment` finalized; `loader` maps `prithvi-*` → it.
- **Registry.** `prithvi-burn-scar.yaml` (real coords/sha256, HLS 6-band contract,
  reflectance scale + head means/stds, 512 tiles, `output: mask/geotiff/classes:2`).
  Schema + `core/registry.py` gained `config_file` (model) + `output.classes`.
- **Fetch.** `_pull_huggingface` now downloads **all** `source.files` (weight +
  config), verifying the primary sha256.
- **Surface.** `api.segment`/`segment_raster` + `SegmentResult` (reuse the generic
  `_run`); the `prithvi-eo-2 --head` resolver; `segment` CLI; real `POST /segment`
  (`image/tiff`); public `whirld.segment`.
- **Tests.** Fake-segmodel unit (`PrithviBackend`), reassembly + GeoTIFF writer
  unit, integration (API + CLI + `/segment` via monkeypatched backend), gated real
  (`test_prithvi_real.py`); new HLS fixture (`make_hls`).

### Deferred (documented)
`prithvi-flood` (fast follow-up — needs its config's exact normalization);
multi-temporal/before-after heads; tile overlap/blending (IBM's official script uses
non-overlapping tiles + reflect-pad, which we follow).

---

## 2026-06-26T23:16:46Z — Pass 6: Finish the paydown (CPU warning + RemoteCLIP softmax scoring)

**Why:** clear the last two cheap/uncoupled deferrals so the ledger holds only big
features. (1) The CPU full-precision runtime warning (PRD §12.2); (2) RemoteCLIP's
scoring — the last "shipped-but-not-fully-faithful" item (raw cosine → calibrated
0–1 probabilities).

**Verified:** non-gated **117 passed, 3 skipped, 89% coverage**, black + ruff clean,
`import whirld` still lazy. Real proof on this machine:
- `whirld classify --model remoteclip --query "solar farm"` → single-query 0–1
  **probability** (0.089 vs a neutral background prompt).
- `--query "solar farm" --query "forest" --query "airport"` → per-query softmax
  summing to **1.0** (forest 0.874, solar 0.116, airport 0.010 on the synthetic
  fixture). Gated real test asserts the same.
- `whirld embed --model clay-v1.5 --device cpu` prints the runtime warning
  ("…full-precision on CPU (1 chips)… estimate ~1s… --device mps/cuda…");
  `--no-warnings` silences it; the numpy reference `clay-v1` never warns.

### CPU full-precision warning (PRD §12.2)
- `api._maybe_warn_cpu(model, manifest, device, chip_count, no_warnings)`, called
  from `_run` after chipping. Fires only for real Hugging Face full-precision
  weights on CPU (reference/quantized stay silent); includes a rough
  `chip_count × ~1s` estimate (labeled an estimate) + a `--device` suggestion + a
  note that int8 quantization isn't available yet. Suppressed by `--no-warnings`
  (new option on `embed`/`classify`); the server path passes `no_warnings=True`.

### RemoteCLIP softmax scoring + multi-query
- `ModelBackend.classify` signature `query: str` → `queries: list[str]`, return
  `(n_chips, n_queries)` probabilities. `RemoteCLIPBackend.classify` now uses
  RemoteCLIP's own scoring: `logit_scale.exp() × cosine`, `softmax` over the
  prompts. A single query is softmaxed against a neutral `"background"` prompt
  (calibrated match probability); multiple queries form a true zero-shot
  multi-class. Returns the user-query columns.
- `io/output.build_feature_collection` takes `queries` + the `(n, q)` matrix; each
  Feature carries `score` (primary query) + a per-query `scores` map; FC adds
  `queries`. `api.classify` accepts `query: str | list[str]`; `ClassifyResult`
  gains `queries`. CLI `--query` is repeatable; `POST /classify` reads
  `form.getlist("query")`.

### Notable decision
The single-query score is a softmax against a neutral `"background"` prompt — a
documented, easily-revisited baseline. Multi-query is the unambiguous zero-shot
path. (On random-noise fixtures the absolute values are arbitrary but always valid
probabilities; the gated real test confirms real probabilities on real weights.)

### Tooling
Added `tool.ruff.lint.flake8-bugbear.extend-immutable-calls` for
`typer.Option`/`Argument`/`fastapi.File`/`Form` (their call-in-default is by design).

---

## 2026-06-26T22:45:24Z — Pass 5: Deferral paydown (Clay metadata fidelity + CLI completeness)

**Why:** four passes shipped real models fast, accruing deferrals. The user chose
to pay down two buckets before they accumulate: **Clay metadata fidelity** (the
biggest correctness debt — `clay-v1.5` fed zeros for `time`/`lat-lon`) and **cheap
CLI/IO completeness** (`rm`, `--crs`, `--batch-size`). RemoteCLIP scoring and the
feature-coupled deferrals stay deferred by the user's choice.

**Verified:** non-gated **109 passed, 3 skipped, 89% coverage**, black + ruff
clean, `import whirld` still lazy. Real proof on this machine:
- Gated real Clay test now also asserts metadata **changes** the embedding — and
  it does: `whirld embed --model clay-v1.5 --datetime 2024-06-01T10:00:00Z` differs
  from the no-datetime run (max abs diff 0.018). Proves the metadata is consumed.
- `whirld embed --model clay-v1 --crs EPSG:32630 <no-crs>.tif` succeeds; without
  `--crs` it fails with the clear "no CRS" error (exit 7).
- `whirld rm clay-v1` / `whirld rm --all` clear models; registry stays intact.

### Clay metadata fidelity (the real correctness win)
Verified Clay's **authoritative** formulas from `stacchip.processors.prechip`
(`normalize_timestamp`) and Clay's `inference.ipynb` (`normalize_latlon` /
`prep_datacube`), and reproduced them verbatim:
- `time = [sin(w), cos(w), sin(h), cos(h)]`, `w = isoweek·2π/52`, `h = hour·2π/24`
  (one acquisition datetime per scene).
- `latlon = [sin(la), cos(la), sin(lo), cos(lo)]` per chip (each chip's centroid).

Implementation:
- `models/_clay_metadata.py` (new) — pure-math `normalize_timestamp`/`normalize_latlon`
  + `time_vector`/`latlon_vector` (zeros fallback). Unit-tested against Clay's formula.
- `models/base.InferenceContext` gained `latlons` (per-chip) + `acquisition_datetime`.
- `api._run` computes both after chipping: `_chip_latlons` reprojects each chip's
  bbox centroid (source CRS → EPSG:4326 via `rasterio.warp.transform`);
  `_resolve_datetime` parses `--datetime` (ISO) › `TIFFTAG_DATETIME` › `None`.
- `models/clay_torch._build_datacube` now fills real per-chip `latlon` and scene
  `time`; missing datetime → `time` zeros (Clay's neutral value), lat/lon always
  derived. `usage.jsonl` stays geo/PII-free (metadata used for inference only).

### CLI / IO completeness
- **`rm`** — `core/fetch.remove_model` + `remove_all` (preserves the registry);
  `cli/commands/rm.py` (`whirld rm <model>` / `--all`); registered. Clean errors.
- **`--crs`** — `io/raster.read_raster`/`read_raster_from_bytes` accept a `crs`
  override assigned when the file declares none (still rejects when neither present);
  threaded through `api.embed`/`classify` + both CLI commands.
- **`--batch-size`** — `api.embed` sets `backend._batch_size` when the backend
  batches (Clay torch / RemoteCLIP); the numpy reference ignores it.

### Tests
`unit/test_clay_metadata.py` (formulas vs Clay's exact spec, `_chip_latlons`
reprojection, `_resolve_datetime` precedence, datacube zeros-vs-real),
`unit/test_rm.py`, `integration/test_cli_paydown.py` (rm / --crs / --batch-size),
extended `test_clay_real.py` (metadata changes the real embedding). New CRS-less S2
fixture (`make_sentinel2(crs=None)`).

---

## 2026-06-26T20:40:54Z — Pass 4: RemoteCLIP `classify` (second real model, new paradigm)

**Why:** the user chose RemoteCLIP `classify` as the next slice — the **second
real model** and a new capability paradigm (zero-shot text-driven classification),
which also lights up the dormant `classify` CLI command + REST route (was `501`)
and adds the GeoJSON output format. A research spike proved the real model
classifies correctly (4/4 real aerial images zero-shot).

**Verified end-to-end (real weights, on this machine):**
- `whirld pull remoteclip` → sha256 `60014e39…89af85c4` ✓, manifest written.
- `whirld classify --model remoteclip --query "solar farm" <s2>.tif` → real
  weights load (0 missing / 0 unexpected), GeoJSON FeatureCollection written with
  per-chip cosine scores (~0.17–0.25, the expected RS range) + bbox polygons.
- `POST /classify` over HTTP (TestClient, real weights) → 200 + FeatureCollection.
- Suite: **91 passed, 2 skipped** (gated real tests for Clay + RemoteCLIP),
  **88% coverage**, black + ruff clean, `import whirld` imports no torch/open_clip.

### Ground-truth corrections to the PRD
- **Repo:** the PRD's `BAAI/RemoteCLIP` is now **gated (HTTP 401)**. We use the lead
  author's public mirror `chendelong/RemoteCLIP` (pinned rev + sha256 verified).
- **No vendoring needed** (unlike Clay): `open_clip_torch` installs on Python 3.13.
- RemoteCLIP is **RGB (3-band)** with OpenAI-CLIP preprocessing (0..1 + CLIP mean/std,
  224px) and **512-dim** image/text features; score = image-text cosine similarity.

### What was implemented
- **No new preprocessing.** The band contract already does RemoteCLIP's
  preprocessing — select RGB by alias, scale to 0..1, CLIP-standardize, chip at
  224. `registry_data/models/remoteclip.yaml` expresses it directly
  (`scale: 0.0001`, CLIP mean/std, `chip_size_px: 224`, `model_name: ViT-B-32`,
  `output: {type: scores, format: geojson}`). Added optional `model_name` to the
  schema + `core/registry.py`.
- **Backend** — `models/remoteclip.py` `RemoteCLIPBackend.classify(chips, query)`:
  lazy `open_clip`, build ViT-B-32, load the flat state_dict, tokenize + encode +
  L2-normalize → per-chip cosine. `model`/`tokenizer` injectable for tests; `embed`
  declines (classification model).
- **GeoJSON output** — `io/output.py` `build_feature_collection` + `write_geojson`
  (one Feature/chip: footprint polygon in input CRS + score/query/model/chip_index).
- **Orchestration refactor** — `api.py` now has one generic `_run(..., compute)`;
  `embed` and the new `classify` (+ `classify_raster` for the server) share it,
  including the success/failure `usage.jsonl` recording. Added `ClassifyResult`.
- **Surface** — `classify` CLI command (`--query`/`--top-k`/`--threshold`/`--output`,
  stdout default), real `POST /classify` route (replacing the 501), public
  `whirld.classify`. `models/loader.py` maps `remoteclip` → the backend.
- **Tests** — `unit/test_remoteclip.py` + `unit/test_output_geojson.py` (fake model,
  no download); `integration/test_classify.py` (API + CLI via monkeypatched backend);
  `integration/test_remoteclip_real.py` (gated on `WHIRLD_TEST_REMOTECLIP_CKPT`);
  updated the server `/classify` test (now 422-on-missing-query, not 501).

### Bug found & fixed during the build
The server **double-loaded** models: `serve --models X` preloaded on the server's
device (e.g. cpu), but each request re-ran device auto-detection (→ mps) and loaded
a *second* copy, wasting the warm preload. Fixed in `api.py`: `embed_raster` /
`classify_raster` now default to `session.device`, so warm-preloaded models are
reused (verified: one load, 64 ms warm vs 2526 ms cold). Latent since Pass 2;
masked by the cheap reference backend.

### Deliberate deferral (documented)
Single `--query` → score = **cosine similarity** (multi-prompt softmax probabilities
deferred). S2-DN→RGB tone mapping is approximate (RemoteCLIP trained on 8-bit RGB);
mechanism is correct, absolute scores on Sentinel-2 reflectance are a known caveat.

---

## 2026-06-26T14:31:57Z — Pass 3: Real Clay v1.5 weights (proof-of-load, integrated)

**Why:** the user (correctly) noted the machine is networked, so "no network" was
never the blocker. A research subagent then proved the real Clay model loads and
runs end-to-end. The user chose **proof-of-load first**, so this pass integrates
real weights through the existing `huggingface` source path: `whirld pull
clay-v1.5` downloads + sha256-verifies the real 5.16 GB checkpoint and `whirld
embed --model clay-v1.5` runs the **actual Clay encoder** to produce genuine
1024-dim embeddings. Full metadata fidelity (time/lat-lon) is deliberately deferred.

**Verified end-to-end (real weights, on this machine):**
- `whirld pull clay-v1.5` → sha256 `21432069…d4798d0` ✓, manifest written
  (`weights_file: v1.5/clay-v1.5.ckpt`).
- `whirld embed --model clay-v1.5 <10-band S2>.tif` → encoder loads **265 tensors,
  0 missing / 0 unexpected**, forward runs, writes `(1, 1024)` finite embeddings.
- `whirld info clay-v1.5` renders the real 10-band contract.
- Suite: **77 passed, 1 skipped** (the gated real test, which **passes** when
  pointed at the checkpoint), **91% coverage**, black + ruff clean, and
  `import whirld` still imports no torch (lazy).

### Ground-truth corrections to the PRD (the real model ≠ the spec)
- **Repo:** the PRD's `made-with-clay/clay-v1` does not exist. Real repo is
  `made-with-clay/Clay`; only a **v1.5** checkpoint is published (`v1.5/clay-v1.5.ckpt`).
- **Embedding dim:** **1024** (encoder CLS token), not the PRD's 512.
- **Sentinel-2 bands:** **10** (adds red-edge B05/B06/B07 + narrow-NIR B8A), not 6.
- **Normalization:** per-band standardization of **raw DN** (scale 1.0) with Clay's
  published mean/std — not a reflectance z-score.
- **License:** Apache-2.0 (both code and weights), not the PRD's "MIT".

### What was implemented
- **Vendored encoder** — `models/_vendor/clay_v15/` (`encoder.py` + `backbone.py`,
  `factory.py`, `utils.py`), copied from `claymodel==1.5.0` (Apache-2.0) with
  imports adapted. Includes `LICENSE`, `NOTICE`, `PROVENANCE.md`. Reason for
  vendoring: `claymodel` pins torch 2.4.0 (no Python 3.13 wheel); the encoder alone
  needs only `torch + einops`. black/ruff/coverage exclude this dir (verbatim
  upstream code).
- **Real registry entry** — `registry_data/models/clay-v1.5.yaml`: `huggingface`
  source (real repo/rev/file), real sha256/size, 10-band S2 contract with
  `wavelengths` + `patch_size: 8`, DN mean/std, `embed_dim: 1024`. The offline
  `clay-v1` reference entry is untouched.
- **Schema + models** — `model.schema.json` and `core/registry.py` gained optional
  `wavelengths` (per sensor) and `patch_size` (band contract).
- **Real backend** — `models/clay_torch.py` `ClayTorchBackend`: lazy torch import,
  builds the large encoder, `torch.load(weights_only=False, mmap=True)`, strips the
  `model.encoder.` prefix, runs batched forwards, returns the CLS token as
  `(n, 1024)`. Encoder is injectable for tests.
- **Interface** — added `InferenceContext` (sensor/gsd/wavelengths) to
  `models/base.ModelBackend.embed`; the reference backend ignores it, `api._orchestrate`
  builds it from the detected sensor's contract. `models/loader.py` maps `clay-v1.5`
  → torch backend. `core/fetch.py` now records `weights_file` relative to the model
  dir (HF nests it under `v1.5/`).
- **Tests** — `unit/test_clay_torch.py` (tiny injected encoder: shapes, batching,
  empty, missing-wavelengths, registry values — no 5 GB needed);
  `integration/test_clay_real.py` (gated on `WHIRLD_TEST_CLAY_CKPT`); a 10-band S2
  fixture.

### Deliberate deferral (documented, not silently shipped)
`time` and `latlon` metadata embeddings are passed as **zeros** in
`ClayTorchBackend._build_datacube`. The weights, pixel normalization, wavelengths,
and GSD are faithful; deriving true acquisition time + scene lat/lon is the next
step toward metadata-faithful embeddings.

---

## 2026-06-25T20:37:15Z — Pass 2: `serve` REST API (over the working embed pipeline)

**Scope chosen with the user:** build the **`serve` REST API** next — the
highest-value, lowest-risk slice. It wraps the embed pipeline from Pass 1, runs
fully offline, serves the PRD's Tier-3 user (QGIS/Node via HTTP), and addresses
the "serve adoption" success metric (PRD §6, §5.8). Real HF weights were
explicitly deferred because they can't be downloaded/verified in this environment.

**Verification at time of writing:** 71 tests passing (20 new), **93% coverage**;
`black --check` and `ruff check` clean. Verified two ways: FastAPI `TestClient`
suite, **and** a live `uvicorn` server driven by `curl` (`/health`, `/models`,
multipart `/embed` → `.npy` + decoded `X-Whirld-Chips-Meta` header, `/segment`
501).

### What was implemented this pass

#### Warm model session — `core/session.py` (new)
- `ModelSession` caches loaded backends keyed by `(model, device)`; `get()`
  lazy-loads + caches, `preload()` eager-loads at startup, `loaded` lists resident
  models, `clear()` drops them. `LoadedModel(entry, manifest, backend)` bundle.
  Reuses `Registry`, `load_manifest`, and `load_backend` — one loading path.
  (Also the foundation for a future public `whirld.Session`, still deferred.)

#### Read uploaded bytes — `io/raster.py` (extended)
- `read_raster_from_bytes(data, label)` via `rasterio.MemoryFile` (no temp file).
  Refactored the dataset→`RasterSource` extraction into a shared `_extract()` used
  by both `read_raster` and the new bytes reader — same validation/CRS rules.

#### One shared pipeline — `api.py` (refactored, low-churn)
- Extracted the post-resolve pipeline into a single private `_orchestrate()` that
  records `usage.jsonl` on success and failure. `embed(path, ...)` (unchanged
  public behavior) and the new `embed_raster(raster, *, model, session, ...)`
  (warm-backend, `write=False`, used by the server) both feed it. CLI, library,
  and HTTP now share exactly one code path; HTTP requests are logged to
  `usage.jsonl` too.

#### Server — `server/`
- `app.py` — `create_app(device, preload)`: holds a `ModelSession` in
  `app.state`; a lifespan handler preloads requested models at startup and clears
  on shutdown. A single `WhirldError` exception handler maps exit codes → HTTP
  (2→404, 3→404, 4→422, 7→422, 5→502, 6→500, else 500) with a
  `{"error", "detail"}` envelope.
- `schemas.py` — Pydantic `HealthResponse`, `ModelInfo`, `ModelsResponse`,
  `ErrorResponse` (no raw dicts across the boundary).
- `routes/health.py` — `{status, device, models_loaded, version}` (§6.1).
- `routes/models.py` — every registry model with `installed`/`loaded` flags +
  metadata (§6.2).
- `routes/embed.py` — `POST /embed` multipart upload (`file` + form fields
  `model`, `chip_size?`, `overlap?`, `sensor?`, `format?`). Default response is
  `.npy` bytes (`application/octet-stream`) with chip metadata in
  `X-Whirld-Chips-Meta` (base64 JSON); `format=json` inlines the array. A JSON
  (STAC) body → `400` (deferred); wrong content type / missing fields → `422`.
- `routes/segment.py`, `routes/classify.py` — present but return `501` (their
  backends are deferred), so the documented surface is complete and honest.

#### CLI — `cli/commands/serve.py` (+ registered in `cli/__init__.py`)
- `whirld serve --host --port --models <csv> --device` builds the app and runs
  `uvicorn.run`. Lazy-imports uvicorn; a missing `serve` extra raises a clear
  install hint. Stays off the CLI startup path (no fastapi/uvicorn import unless
  `serve` runs).

#### Dependencies & tests
- Added `python-multipart` to the `serve` extra; pinned `fastapi`, `uvicorn`,
  `python-multipart`, `httpx` in `requirements-dev.txt`.
- New tests: `unit/test_session.py`, `unit/test_raster_bytes.py`,
  `integration/test_server.py` (health, models, embed npy + json, 404/422/400/501
  paths, not-installed). Silenced Starlette's benign TestClient httpx
  deprecation warning.

### Notable decisions
- **`/embed` is multipart-upload-only this pass.** A server can't read a client's
  local path, and STAC URL input is deferred — so a JSON `input` body returns a
  clear `400` rather than pretending. Honest surface.
- **Refactor over duplication.** Rather than copy the pipeline for the server, the
  one-shot and warm paths were unified behind `_orchestrate()`, keeping a single
  source of truth for translation, chipping, inference, and usage logging.
- **`uvicorn.run` blocks**, so the `serve` command itself is covered only by app
  construction; all routes are fully exercised via `TestClient` + a live curl
  smoke test.

---

## 2026-06-25T17:56:17Z — Pass 1: Offline walking skeleton (`pull` + Clay `embed`)

**Scope chosen with the user (via clarifying questions):** an **offline reference
backend** and a **minimal walking skeleton**. The environment cannot download the
real ~847 MB Hugging Face weights and the `github.com/whirld/registry` repo is
fictional, so this pass delivers a real, fully tested, end-to-end vertical slice
that runs entirely offline and proves the architecture. Only the model *math* is
a deterministic stand-in; everything around it is production-shaped.

**Verification at time of writing:** 51 tests passing, 93% coverage
(`pytest --cov=whirld`); `black --check` and `ruff check` clean; the offline
five-minute-test analog (`whirld pull clay-v1` → `whirld embed`) succeeds via the
installed console script with exit 0.

### What was implemented this pass

#### Project scaffold & tooling
- `pyproject.toml` (setuptools, `src/` layout, console-script entrypoint
  `whirld = whirld.cli:app`, optional extras `hf` / `serve` / `stac`, black/ruff/
  pytest/coverage config), pinned `requirements.txt` + `requirements-dev.txt`,
  `.gitignore`, `.env.example`, `README.md`, `tasks/todo.md`, `tasks/lessons.md`.
- `.venv` built on Python 3.13.14 (per CLAUDE.md; the machine default `python3`
  is 3.9 and was not used).

#### Foundation (`src/whirld/`)
- `_version.py` — single source of version truth (`0.1.0`), import-cheap.
- `config.py` — `WhirldPaths` + `WHIRLD_HOME` resolution; the single source of
  truth for the `~/.whirld/{registry,models,logs}` layout (PRD §11). Exposes the
  packaged bundled-registry path and reads `WHIRLD_LOG_LEVEL` / `WHIRLD_STAC_TOKEN`.
- `errors.py` — `WhirldError` hierarchy with `exit_code` attributes mapped exactly
  to PRD §13 (2 not-in-registry, 3 not-installed, 4 unsupported-sensor, 5 network,
  6 checksum, 7 invalid-input, 8 OOM).
- `logging_setup.py` — rotating app log (`whirld.log`, 10 MB × 3) + INFO-to-stderr,
  verbosity from `--verbose`/`--quiet`/`WHIRLD_LOG_LEVEL`; structured local
  `usage.jsonl` writer (1 MB × 2) with the exact PRD §16.2 field set and **no**
  paths/CRS/geo/PII (error field is the exception class name only).

#### Registry (PRD §7, §8)
- `registry_data/schema/model.schema.json` — JSON Schema for model entries
  (the community-submission gate per §19), extended with a `reference` source type.
- `registry_data/models/clay-v1.yaml` — full Clay v1 entry: metadata, source,
  distribution (sha256 + size), **band contract** (sensors, aliases, target
  resolution, chip size, per-band z-score normalization, scale, nodata), output
  spec, hardware, provenance.
- `core/registry.py` — typed **Pydantic** models (`ModelEntry`, `BandContract`,
  `SensorContract`, `Normalization`, `Source`, `Distribution`, `OutputSpec`) with
  validators (aliases↔bands and mean↔std length checks); `Registry` loads,
  validates, lists, and **seeds the cache from the package-bundled registry** on
  first use (guarantees offline availability).

#### Pull / fetch (PRD §5.2)
- `core/fetch.py` — the `pull` contract: resolve entry → acquire artifact →
  **sha256 verify** (abort + delete on mismatch) → write `manifest.json`. Two
  source backends behind one interface:
  - `reference` (offline): deterministically materializes a tiny canonical
    weights blob from the model's seed + embed_dim; its sha256 is what the
    registry declares, so checksum verification is meaningful with no network.
  - `huggingface` (wired, **not exercised**): lazy `huggingface_hub` import +
    download + verify, ready to switch on.
  - Helpers: `sha256_file`, `is_installed`, `load_manifest`, `Manifest` model.

#### Translation pipeline (PRD §7 — Whirld's core contribution)
- `io/raster.py` — rasterio reader → `RasterSource` (data, CRS, transform, band
  descriptions, TIFF tags, resolution); rejects missing/CRS-less inputs.
- `core/sensor.py` — sensor detection with the full precedence chain: explicit
  `--sensor` override → TIFF tags (`IMAGEDESCRIPTION`/`SOFTWARE`) → band
  descriptions → resolution; actionable `UnsupportedSensorError` otherwise.
- `core/contract.py` — `translate()`: validate sensor → **select bands by spectral
  alias** (not index) → resample to target resolution (bilinear) → apply scale
  factor → per-band z-score normalize → `TranslatedRaster`.
- `core/chips.py` — `chip_raster()`: tile into `chip_size` tiles (optional
  overlap), pad edge tiles with nodata fill, compute each chip's CRS bounding box;
  returns the float32 array plus a Pydantic `ChipSet`/`ChipMeta`.

#### Model backend & output
- `models/base.py` — `ModelBackend` ABC (`embed`, plus `segment`/`classify`
  raising `NotImplementedError` as deferred capabilities) + `detect_device`
  (CUDA→MPS→CPU precedence, lazy torch, CPU fallback).
- `models/clay.py` — **Clay offline reference backend**: deterministic 512-dim
  embedding = seeded random projection of per-band pooled stats → `tanh`;
  numpy-only, reproducible, no torch. The real-encoder code path is documented
  inline for drop-in replacement.
- `models/loader.py` — name→backend factory (the only place new models register).
- `io/output.py` — `.npy` writer (shape `(n_chips, embed_dim)`) + `_meta.json`
  sidecar (model, version, CRS, embed_dim, chip size, resolution, per-chip
  bbox/row/col) per PRD §10.1; optional inline `json` format.

#### Orchestration, CLI, public API
- `api.py` — `pull()` and `embed()` wiring the whole pipeline, timing each run and
  appending a `usage.jsonl` record on **both success and failure**; returns
  `EmbedResult` (embeddings, chips, meta, sensor, device, output paths).
- `cli/` (Typer) — `pull`, `list`, `info`, `embed`, with a global
  `--verbose/--quiet` callback and **centralized error→exit-code handling**
  (`WhirldError` → documented process exit code + actionable stderr message).
- `__init__.py` — lazy public API (`whirld.pull`, `whirld.embed`,
  `whirld.EmbedResult`); `import whirld` imports no numpy/rasterio/torch.

#### Tests (PRD §17)
- `tests/fixtures/make_fixtures.py` — generates tiny synthetic Sentinel-2 L2A and
  no-CRS GeoTIFFs (no network, no large files).
- Unit: `test_registry`, `test_fetch` (incl. checksum-mismatch + idempotent pull),
  `test_sensor` (all precedence branches), `test_contract` (shapes, normalization,
  alias-order independence, resampling, unsupported sensor), `test_chips`,
  `test_clay_backend` (determinism, distinctness, empty batch, device).
- Integration: `test_embed_clay` (full Python-API pipeline, default output naming,
  json format, not-installed/STAC/no-CRS errors, usage-record contents),
  `test_cli` (every command + error exit codes via Typer's `CliRunner`).

### Bug found & fixed during the build
The app/usage loggers cached handlers globally pinned to the first `WHIRLD_HOME`,
so a changed home (long-running process, or test isolation) wrote logs to a stale
path. Fixed in `logging_setup.py` by rebinding handlers when the target path
changes.

### Deliberate deviations from the PRD
- **NAIP omitted from the Clay band contract.** The PRD lists NAIP (4-band) for
  Clay but pairs it with a 6-value normalization — an inconsistent/invalid
  contract. Dropped with an explanatory comment; the three six-band sensors
  (Sentinel-2 L2A, Landsat-8/9 L2) are mutually consistent. Re-add once a
  per-sensor normalization block exists.
- **Added a `reference` source type** to the registry schema to support the
  offline deterministic backend, alongside the real `huggingface` type.
- **`requires-python >= 3.10`** in packaging (matches PRD §15.4) even though the
  venv is 3.13.

---

## Remaining PRD work (not yet implemented)

Ordered roughly by the PRD. "Extension point in place" means the interface/seam
already exists and the feature slots in without reworking existing code.
The [R1–R5 remediation gate](tasks/todo.md) passed and PR #20 is merged.
Historical entries retain the evidence and limits recorded for each pass.

### Models (PRD §4)
- [x] **Real Clay v1.5 weights** *(Pass 3)* — `clay-v1.5` runs the genuine encoder
      (1024-dim) via the `huggingface` source + `ClayTorchBackend`; pull verifies
      the real 5.16 GB checkpoint. The offline `clay-v1` reference remains for the
      no-network/fast path.
- [x] **Clay metadata fidelity** *(Pass 5)* — per-chip `lat/lon` (reprojected) +
      scene `time` (from `--datetime`/`TIFFTAG_DATETIME`) fed to the encoder, using
      Clay's exact formulas; verified the metadata changes the real embedding.
- [x] **RemoteCLIP (`remoteclip`)** *(Pass 4, scoring P6)* — real zero-shot
      text-driven classification (open_clip ViT-B/32); RGB contract; **logit-scale
      softmax probabilities**, single- or multi-query → GeoJSON.
- [x] **Prithvi EO 2.0 burn-scar** *(Pass 7)* — `prithvi-burn-scar` runs the real
      TerraTorch head → single-band mask GeoTIFF; HLS contract; `prithvi-eo-2
      --head burn-scar` alias. Single-image (T=1), not the PRD's before/after.
- [ ] **Prithvi flood** (`prithvi-flood`) — fast follow-up; needs its config's
      normalization. (Multi-temporal/before-after heads remain out of scope.)
- [~] **OlmoEarth** — *evaluated, declined* (see the 2026-06-27 decision entry).
      Fully runnable (768-dim embeddings, works on 3.13), but its custom
      use-restricted license doesn't fit Whirld's all-open posture. A clean drop-in
      under the registry-driven design if the posture ever changes.

### CLI commands (PRD §5)
- [x] `pull`, `list`, `info`, `embed`, `serve`, `classify`, `rm`
      *(serve P2, classify P4, rm P5)*
- [x] `embed` options: `--batch-size`, `--crs`, `--datetime` *(P5)*; `--no-warnings`
      + repeatable `classify --query` *(P6)*.
- [x] **`segment`** (PRD §5.6) *(Pass 7)* — `--model`/`--head`/`--threshold`/`--output`
      → single-band mask GeoTIFF. (Single input; multi-temporal deferred.)
- [ ] **`update`** (PRD §5.9) — refresh registry YAMLs from the remote repo.

### REST API (PRD §6) — `server/` package *(Pass 2)*
- [x] `GET /health`, `GET /models`
- [x] `POST /embed` (multipart upload → npy bytes + `X-Whirld-Chips-Meta`, or
      `?format=json`); models **warm-loaded and kept resident** via `ModelSession`;
      `WhirldError`→HTTP status mapping; per-request usage logging.
- [x] **`POST /classify`** *(Pass 4)* — multipart upload + `query` → GeoJSON
      FeatureCollection (warm `ModelSession`).
- [x] **`POST /segment`** *(Pass 7)* — multipart upload + `model`/`head` →
      `image/tiff` mask (warm `ModelSession`). Raster responses now exist.
- [ ] **STAC URL (JSON body) request handling** — currently returns a clear `400`.
      (The CLI/library STAC path landed in Pass 9; wiring it into the REST bodies is a
      small follow-up.)

### Band contract / sensors (PRD §7)
- [x] Alias-based selection, resample, scale, z-score normalize, chip, pad,
      sensor detection precedence.
- [x] `--crs` override for CRS-less inputs *(Pass 5)*.
- [ ] **NAIP** support (needs per-sensor normalization; see deviation above).
- [ ] Nearest-neighbor resampling for categorical data (only bilinear is wired).

### Registry architecture (PRD §8)
- [x] Local schema-validated loading + bundled seed.
- [x] **Registry-driven backend selection** *(refactor)* — each model declares a
      `backend:` id; `load_backend` dispatches by it (no name→backend dict). Adding a
      model that reuses an existing backend is **pure YAML**; only a new architecture
      needs a backend class + one dispatch branch.
- [x] **Registry governance** *(Pass 8)* — security + license posture as one policy
      (`core/governance.py`): `trust` tier, OSS-license allowlist, pickle/RCE refusal
      at pull (`SecurityError`, exit 9), closed backend allowlist (test-locked), and a
      machine-checkable auto-merge gate (`scripts/check_registry.py` + CONTRIBUTING).
      Settled *before* remote sync so the gate exists when community PRs arrive.
- [ ] **Remote registry sync** from `github.com/whirld/registry` (clone/pull into
      `~/.whirld/registry/`), the 24-hour auto-refresh window, `last_updated`
      tracking, and `--no-update` air-gapped flag.

### Input handling (PRD §9)
- [x] Local GeoTIFF (incl. COG).
- [x] ~~**STAC asset radiometry** *(Pass 10, [PR #1](https://github.com/cercanasystems/whirld/pull/1))* —
      per-band scale/offset/nodata and band-index metadata, conversion to model
      units before normalization, and mask-aware resampling; Raster extension
      v1/v2 supported, with legacy behavior when transforms are absent.~~
- [x] **STAC item URL** input *(Pass 9)* — fetch the item JSON, select only the
      required band assets (alias-matched), read them with COG **range requests**
      (`/vsicurl/` + WarpedVRT) onto one grid, assemble a `RasterSource`. Optional
      `--bbox` windows the read. Library + CLI (`embed`/`classify`/`segment`); REST
      bodies still `400` (deferred).
- [x] **`--stac-token` / `WHIRLD_STAC_TOKEN`** bearer auth *(Pass 9)* — sent on the
      item fetch and the `/vsicurl/` asset reads (via `GDAL_HTTP_HEADERS`).
      Planetary-Computer URL *signing* remains a documented follow-up.
- [x] ~~**Bounded-memory COG embedding inference** *(Pass 11)* — windowed chip
      batches, incremental NPY/JSON output, explicit Python/CLI streaming and
      verified memory plateau. See the current entry for supported grids and limits.~~

### Output handling (PRD §10)
- [x] Embeddings `.npy` + meta sidecar; optional inline JSON.
- [x] **Classification GeoJSON** FeatureCollection writer *(Pass 4)*.
- [x] **Segmentation GeoTIFF** writer (single-band uint8, LZW, nodata) *(Pass 7)*.

### Hardware / device (PRD §12)
- [x] Device auto-detection precedence (CUDA→MPS→CPU) + override.
- [x] CPU full-precision **runtime warning** + `--no-warnings` *(Pass 6)*. (Mentions
      int8 but the actual `--quantize` suggestion waits for quantization support.)
- [ ] **Quantized (int8) variants** — pull/convert/cache; `--quantize` at pull and
      inference time. *Currently raises a clear deferred-feature error.*

### Installation / packaging (PRD §15)
- [x] `pip install -e .`, console script, extras declared.
- [~] **Clean-machine five-minute test (PRD §17.3)** — both OS legs in place
      *(2026-06-29 entry)*, sharing one OS-agnostic smoke test (`scripts/clean_room_test.py`):
      **Linux x86** via `docker/clean-room.Dockerfile` (fresh `python:3.13-slim`, base
      deps only — surfaced + fixed the `libexpat1` syslib gap), and **macOS ARM** via
      `scripts/clean_room_macos.sh` (throwaway **Tart** VM, base deps only, no Homebrew
      GDAL — proves rasterio's bundled GDAL suffices on a clean Mac). Both run lazy
      import → pull → embed GeoTIFF → embed STAC item, plus an optional live Earth Search
      item. Still TODO: a published wheel, and CI wiring (macOS needs Cirrus CI or a
      self-hosted Apple-Silicon runner — Tart can't run on GitHub-hosted runners).
- [ ] Published distribution; `whirld[cuda]` validated; multi-version CI
      (3.10/3.11/3.12).

### Logging (PRD §16)
- [x] App log + `usage.jsonl` with the specified schema and privacy rules.
- [ ] Nothing outstanding for MVP scope; revisit opt-in telemetry post-launch (§19).

### Explicitly out of scope for MVP (PRD §2.2)
Fine-tuning/training, dataset management, GUI, cloud/managed inference,
multi-model comparison, eval/benchmarking, auth/multi-user, Windows.
The original MVP also excluded streamed tiles; Pass 11 now adds bounded-memory
STAC embedding output, with other streaming modes still deferred.
