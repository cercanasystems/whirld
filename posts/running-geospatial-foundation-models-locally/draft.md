# Introducing Whirld: Geospatial Foundation Models, Running Locally

Whirld is an open-source command-line tool and Python library for running
geospatial foundation models locally. It connects satellite imagery to model
inference and carries spatial information through to the results, so those
results can be inspected in a browser, used in Python or opened in a GIS.

The project is for developers and geospatial practitioners who want to explore
existing models with a shared way to prepare imagery and run inference. A model
checkpoint is one part of that work. Getting the right pixels into the model,
and turning its response into something useful on a map, takes additional care.

Satellite products have different band names, resolutions, units and missing-data
rules. Models expect particular inputs: the right spectral bands in the right
order, normalized appropriately and divided into image chips. An apparently
successful inference call can still produce misleading results if those
preparation steps are wrong. Once inference finishes, the output also needs a
location so it can be compared with the source imagery.

Whirld handles that preparation through explicit sensor and model contracts.
It selects bands, resamples, applies radiometry and normalization, creates chips,
and writes georeferenced outputs. Model-specific requirements remain explicit,
while the surrounding workflow stays familiar as you move between models.

There are currently three supported workflows. Clay v1.5 produces embeddings for
image similarity. RemoteCLIP compares image chips with text descriptions, such as
forest or urban area. Prithvi produces segmentation masks using the supported
burn-scar and flood heads. The CLI and Python API provide access to these
workflows, with separate runtime dependencies and verified checkpoints for each
model family.

![Workflow from imagery through sensor and model preparation to georeferenced model outputs.](assets/workflow.svg)

To make a first run approachable, Whirld includes a small Sentinel-2 image and a
demo using the real RemoteCLIP RN50 model. It needs no imagery account or STAC
query. The [complete setup-and-demo snippet](snippets/quickstart.sh) creates an
environment in a fresh directory and includes these commands:

```bash
.venv/bin/whirld doctor
.venv/bin/whirld demo --output quickstart-results
```

The setup currently installs the verified **0.4.0 candidate**, pending publication.
The [quickstart guide](../../docs/quickstart.md) includes prerequisites and a pip
alternative. The first demo downloads 408.4 MB of model weights, in addition to
Python and runtime dependencies; allow at least 4 GB RAM and adequate disk space.
CPU is sufficient, and later runs reuse verified weights.

The result is four image chips over Sacramento, with scores for farmland,
forest, water and urban prompts. All four chips select urban in the recorded
run. Open `quickstart-results/preview.html` in a browser, or use `scores.geojson`
in a GIS.

![Actual RN50 demo: four chips over Sacramento, each with the urban prompt ranked highest.](assets/demo-result.png)

You can also open the [saved preview](assets/demo-preview.html) and
[example scores](assets/example-scores.geojson). These scores are relative to
the selected prompts, not calibrated land-cover confidence. Changing the prompts
changes the comparison. The imagery contains modified Copernicus Sentinel data
2024, via Element 84.

Whirld is still an early project with a deliberately limited set of models and
input contracts. Disk streaming supports local GeoTIFF, STAC and direct remote
COG inputs through bounded batches. Total memory still includes the model,
framework and decoder buffers. Streaming requires north-up projected grids in
metres, with streamed STAC assets sharing a CRS; general reprojection remains
outside that path.

A [four-case burn-scar evaluation](../../docs/evaluation.md) provides reproducible
quality measurements for those specific cases. Broader accuracy claims need
broader evaluation. The [real-world examples](../../examples/README.md) give
additional starting points for exploring the supported workflows.

The code, setup instructions and examples are in the
[Whirld repository](https://github.com/cercanasystems/whirld). If you work with
satellite imagery, try the demo and explore a workflow with your own data.
Feedback on setup, imagery compatibility and useful workflows is welcome through
[GitHub issues](https://github.com/cercanasystems/whirld/issues).
