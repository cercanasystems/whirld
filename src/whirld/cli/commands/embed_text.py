"""CLI adapter for ordered text embeddings in RemoteCLIP's shared feature space."""

from __future__ import annotations

import typer
from rich.console import Console

console = Console()


def embed_text_command(
    model: str = typer.Option(..., "--model", help="Installed RemoteCLIP model."),
    text: list[str] = typer.Option(
        ..., "--text", help="Text to encode; repeat for additional ordered rows."
    ),
    output: str | None = typer.Option(None, "--output", help="Output NPY/JSON path."),
    fmt: str = typer.Option("npy", "--format", help="Output format: npy or json."),
    device: str | None = typer.Option(None, "--device", help="cpu, mps, cuda or auto."),
    batch_size: int | None = typer.Option(
        None, "--batch-size", help="Texts per inference batch; default is model-owned."
    ),
) -> None:
    """Write projected, L2-normalized text vectors without imagery input.

    Args:
        model: Installed model supporting text embeddings.
        text: Ordered, nonblank texts; OpenCLIP truncates to 77 tokens per text.
        output: Destination path, or the model-derived default.
        fmt: NPY plus metadata sidecar, or inline JSON.
        device: Execution device; None selects the normal automatic default.
        batch_size: Optional positive per-call batch size.

    Raises:
        WhirldError: Validation, capability, installation or inference fails;
            the CLI's shared domain-error boundary maps its exit status.
    """
    from ... import api

    result = api.embed_text(
        text,
        model=model,
        output=output,
        fmt=fmt,
        device=device,
        batch_size=batch_size,
    )
    console.print(
        f"Embedded {len(text)} texts into "
        f"{result.meta.embedding_space.embed_dim}-dimensional vectors."
    )
    console.print(f"Output: {result.output_path}")
    if result.meta_path != result.output_path:
        console.print(f"Metadata: {result.meta_path}")
