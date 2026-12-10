# Media and data attribution

**Contains modified Copernicus Sentinel data 2024, via Element 84.**

The Sacramento imagery is a cropped RGB derivative of Sentinel-2 L2A item
`S2A_10SFH_20240722_0_L2A`, acquired 2024-07-22T19:03:53.453Z, accessed through
[Element 84 Earth Search](https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items/S2A_10SFH_20240722_0_L2A).
The packaged sample is 448 × 448 pixels at 10 m, EPSG:32610, in B04/B03/B02 order.
The exact crop, canonical-DN conversion, internal mask and hash are in the
[sample manifest](../../../src/whirld/demo/data/sample.json).

The [Copernicus Sentinel Data Legal Notice](https://sentinels.copernicus.eu/documents/247904/690755/Sentinel_Data_Legal_Notice)
governs the imagery. Retain the credit in the asset caption when reusing the
result screenshot, map, HTML or cover. The display applies a percentile stretch;
it is not a different input or an accuracy annotation.

The model is RemoteCLIP RN50 from `chendelong/RemoteCLIP`, revision
`bf1d8a3ccf2ddbf7c875705e46373bfe542bce38`. Its checkpoint and Whirld registry
identities are recorded in [provenance.json](provenance.json). Weights are not
included here. Predictions and scores are model outputs, not ground truth.

The cover and workflow are original editorial layouts. The layout/diagram follow
the repository's [Apache-2.0 license](../../../LICENSE); incorporated imagery
retains its separate data terms. No satellite pixels or predictions were
AI-generated for these assets. SVG and PNG exports illustrate the same data or
workflow; the diagram does not claim new model capabilities.
