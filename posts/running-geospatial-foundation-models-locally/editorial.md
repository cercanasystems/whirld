# Editorial notes — private working material

Status: local draft prepared 2026-11-26, revised 2026-11-28. Nothing in this
folder is published.

Audience: developers and geospatial practitioners who want to run existing
foundation models against imagery and inspect usable spatial outputs.

Purpose: introduce Whirld to the community. Assume the reader has never heard
of the project and has not followed its implementation or releases.

Angle: establish what Whirld is, who it serves and the practical gap between a
model checkpoint and a useful geospatial result. Explain the supported workflows
before using the RN50 demo as evidence. Detailed installation belongs in the
linked snippet/guide, rather than interrupting the introduction.

Suggested excerpt:

> Introducing Whirld, an open-source CLI and Python library that handles imagery
> preparation and georeferenced output for existing geospatial foundation models.
> Start with a real demo, then explore the supported workflows with your own data.

Alternative titles:

- Introducing Whirld: Geospatial Foundation Models, Running Locally
- A Common Workflow for Geospatial Foundation Models
- From Satellite Imagery to Local Model Results with Whirld

Placement and assets:

- Use [cover.png](assets/cover.png) for the listing/social card; it is an original
  editorial graphic, not a satellite observation or model output.
- Place [demo-result.png](assets/demo-result.png) after the project/problem and
  supported-workflow introduction, alongside the concrete demo. Caption:
  “Actual RN50 scores over a predominantly urban Sacramento
  crop. All four chips rank the urban prompt highest; scores are relative to
  the four supplied prompts.” Preserve any attribution in the image.
- Use [workflow.svg](assets/workflow.svg) after the preparation/workflow explanation.
  Its purpose is to explain the pipeline, not to present an architecture benchmark.
- Link the [self-contained preview](assets/demo-preview.html) and
  [sample scores](assets/example-scores.geojson) so readers can inspect the
  underlying result. Use the source/attribution record in this folder's asset index.
- Keep code selectable. The [shell snippet](snippets/quickstart.sh) is a complete
  candidate installation; run it in a fresh directory with uv already installed.
- Review the article's relative repository links when moving it into a publishing
  system. Upload the linked assets together and convert guide links to their
  reviewed public locations; do not publish local filesystem paths.

## Publication gate

Checked 2026-11-28: the 0.4.0 release-preparation PR #34 is merged, but
**0.4.0 is not published**.
The latest published GitHub release remains 0.3.0. This draft deliberately names
the 0.4.0 candidate and uses immutable revision
`b817fe333be33a6ce96d417915a39a323e2aae37`, whose uv/pip installation and real
RN50 demo were verified outside the checkout. Do not change the installer to a
future wheel URL or an unverified PyPI command.

Before publication:

- Obtain the author's approval for the article and destination. A local draft
  does not authorize a push, PR, website upload, social post or release.
- Recheck current release status. If 0.4.0 is still unpublished, retain candidate
  wording. After separately approved publication, update status/install references
  only after downloading and verifying the announced assets.
- Rerun the exact advertised setup in a fresh environment if install references
  change. Retain explicit Python/runtime/model prerequisites and output paths.
- Confirm every linked asset renders, captions/alt text match the actual result,
  and model/data attribution survives export. Preserve all-four-urban and
  prompt-relative caveats, grid/memory limits, and the four-case evaluation limit.
- Obtain a final factual read, verify guide links at the destination, and record
  the publication date and exact source revision used.
