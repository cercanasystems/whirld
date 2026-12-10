# Introducing Whirld: Geospatial Foundation Models, Running Locally

Working post package, prepared 2026-11-26 and revised 2026-11-28 on the local-only branch
`posts/geospatial-foundation-models-locally`. No upstream is configured.

- [Working draft](draft.md) — 608-word community introduction, followed by a concrete demo.
- [Editorial brief](editorial.md) — audience, angle, excerpt and publication checks.
- [Runnable setup snippet](snippets/quickstart.sh) — run from a fresh directory.
- [Media provenance](assets/provenance.json) — source/model identities and hashes.
- [Data attribution](assets/ATTRIBUTION.md) — credit to retain when sharing imagery.

## Media

| Asset | Size / format | Intended use |
|---|---|---|
| [Cover](assets/cover.png) · [editable SVG](assets/cover.svg) | 1200 × 630 | Post header or social preview. Original layout incorporating the real demo image, footprints and recorded labels. |
| [Actual result screenshot](assets/demo-result.png) | 1112 × 1200 PNG | Main article figure; unchanged copy of the repository's onboarding screenshot. |
| [Actual map SVG](assets/demo-map.svg) | 448 × 448 viewBox | Map-only figure extracted unchanged from the verified candidate's HTML preview. |
| [Self-contained demo preview](assets/demo-preview.html) | HTML with embedded imagery | Open directly in a browser; optional reader download. |
| [Example scores](assets/example-scores.geojson) | Four-feature GeoJSON | Optional reader download for GIS inspection. |
| [Workflow](assets/workflow.png) · [editable SVG](assets/workflow.svg) | 1400 × 500 | Original explanatory diagram of the implemented pipeline. |

The cover and workflow use editable vector artwork with embedded imagery where
needed. PNG exports are ready for platforms without SVG support. The diagram is
illustrative; the result screenshot, map and scores describe actual inference.
Cover labels/positions come from the candidate preview, without new inference or
invented classes. All four winning prompts are urban in this example.

## Captions and alt text

**Cover caption:** Whirld connects satellite imagery to georeferenced model output.
The inset shows a real RemoteCLIP RN50 result over Sacramento.

**Cover alt text:** Whirld title card with a satellite-image inset divided into
four chips; each chip's highest-scoring prompt is urban area.

**Result caption:** RemoteCLIP RN50 compares farmland, forest, water and urban
prompts over four chips from the bundled Sacramento Sentinel-2 crop. All four
chips select urban. Scores are relative to these prompts, not calibrated
land-cover confidence or ground-truth labels. Contains modified Copernicus
Sentinel data 2024, via Element 84.

**Result alt text:** Satellite imagery of Sacramento and its river with four pink
chip boundaries and urban-prompt scores of approximately 0.72–0.98.

**Workflow caption:** Whirld selects and normalizes bands, chips imagery, invokes
the selected model and preserves spatial metadata in its output. Disk workflows
can process bounded windows; total memory also includes model/framework/decoder
buffers.

**Workflow alt text:** Four connected boxes: imagery, band contract, model adapter,
and usable output. A lower strip describes reading windows, inferring and writing
incrementally.

## Review and publication status

Release status was checked on 2026-11-28: PR #34 is merged, while the latest
published release remains 0.3.0. The working draft therefore uses the verified
immutable **0.4.0 candidate**, not a nonexistent published wheel. Recheck status
and update installation wording before publishing, following the editorial brief.

The original screenshot predates the candidate; its numerical results and imagery
match the independently verified candidate output. HTML/map/GeoJSON copies come
from the verified 0.4.0 archive run. The private run report is deliberately omitted
because it contains machine-specific paths; provenance records portable source
identities instead.

Graphics were inspected at export size. Asset hashes, dimensions, SVG/XML,
GeoJSON probabilities/geometry, relative links and shell syntax are verified.
These checks do not rerun inference or establish model accuracy. This package
does not modify application code or publish any content.
