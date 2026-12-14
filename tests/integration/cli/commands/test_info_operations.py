"""Model inspection reports alternate operation contracts without loading weights."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from whirld.cli import app


@pytest.mark.parametrize(
    ("model", "dimension"),
    [("remoteclip-rn50", 1024), ("remoteclip", 512), ("remoteclip-vit-l14", 768)],
)
def test_info_reports_embedding_capabilities_and_retains_primary_category(
    whirld_home: Path, model: str, dimension: int
) -> None:
    """CLI users can discover both encoders from an unchanged cached model id."""
    runner = CliRunner()
    result = runner.invoke(app, ["info", model, "--json"])
    assert result.exit_code == 0, result.output
    document = json.loads(result.output)
    assert document["category"] == "classification"
    assert document["output"]["type"] == "scores"
    assert document["operations"] == ["classify", "embed", "embed_text"]
    for operation in ("embed", "embed_text"):
        output = document["operation_outputs"][operation]
        assert output == {
            "type": "embedding",
            "format": "npy",
            "dtype": "float32",
            "embed_dim": dimension,
            "normalization": "l2",
        }
    assert not (whirld_home / "models" / model).exists()
    human = runner.invoke(app, ["info", model])
    assert human.exit_code == 0, human.output
    compact = " ".join(human.output.split())
    assert "Operations: classify, embed, embed_text" in compact
    assert f"{dimension}-dim float32 embeddings" in compact
    assert "l2-normalized" in compact


def test_info_keeps_reference_output_and_does_not_invent_normalization(
    whirld_home: Path,
) -> None:
    """Single-operation models retain their prior output description and identity."""
    result = CliRunner().invoke(app, ["info", "clay-v1", "--json"])
    assert result.exit_code == 0, result.output
    document = json.loads(result.output)
    assert document["operations"] == ["embed"]
    assert document["operation_outputs"]["embed"]["embed_dim"] == 512
    assert "normalization" not in document["operation_outputs"]["embed"]
