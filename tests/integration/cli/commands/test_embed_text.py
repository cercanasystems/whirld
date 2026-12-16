"""CLI text embedding output and domain errors use the public API boundary."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from tests.fixtures.text_embeddings import bind_text_models
from whirld.cli import app


def test_cli_writes_ordered_vectors_and_sidecar(
    tmp_path: Path, whirld_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Repeatable --text arguments map directly to the saved matrix row order."""
    bind_text_models(monkeypatch)
    output = tmp_path / "prompts.npy"
    result = CliRunner().invoke(
        app,
        [
            "embed-text",
            "--model",
            "remoteclip-rn50",
            "--text",
            "forest",
            "--text",
            "water",
            "--batch-size",
            "1",
            "--device",
            "cpu",
            "--output",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.output
    assert np.load(output, allow_pickle=False).shape == (2, 1024)
    metadata = json.loads(output.with_name("prompts_meta.json").read_text())
    assert metadata["texts"] == ["forest", "water"]
    assert metadata["embedding_space"]["normalization"] == "l2"


@pytest.mark.parametrize("model,text", [("clay-v1", "forest"), ("remoteclip", "   ")])
def test_cli_text_failures_are_actionable_domain_errors(
    model: str, text: str, tmp_path: Path, whirld_home: Path
) -> None:
    """Invalid or unsupported text requests exit7 without model acquisition."""
    target = tmp_path / "must-not-exist.npy"
    result = CliRunner().invoke(
        app,
        [
            "embed-text",
            "--model",
            model,
            "--text",
            text,
            "--output",
            str(target),
        ],
    )
    assert result.exit_code == 7, result.output
    assert "Traceback" not in result.output
    assert not target.exists()
