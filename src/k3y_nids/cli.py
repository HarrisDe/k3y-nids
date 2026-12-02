"""Command-line entry point: `k3y-nids --help`.

Later steps add sub-commands here (data, train, evaluate, serve) so every
pipeline stage is runnable the same way locally, in Docker and in Kubernetes.
"""

from __future__ import annotations

import importlib.metadata
import platform
from pathlib import Path
from typing import Annotated

import typer
import yaml
from rich.console import Console
from rich.table import Table

from k3y_nids import __version__
from k3y_nids.config import Settings, load_config, resolve_config_path
from k3y_nids.logging_utils import setup_logging

app = typer.Typer(help="k3y-nids: network intrusion detection, end to end.", no_args_is_help=True)
console = Console()

ConfigOpt = Annotated[
    Path | None, typer.Option("--config", "-c", help="YAML config file.", exists=True)
]
SetOpt = Annotated[
    list[str] | None,
    typer.Option("--set", "-s", help="Override a value, e.g. --set gpu.mixed_precision=false"),
]


def _load(config: Path | None, overrides: list[str] | None) -> Settings:
    try:
        settings = load_config(config, overrides or [])
    except ValueError as exc:  # includes pydantic.ValidationError
        console.print(f"[red]Invalid configuration:[/red]\n{exc}")
        raise typer.Exit(code=2) from exc
    setup_logging(settings.log_level)
    return settings


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


@app.command()
def info() -> None:
    """Show versions and environment — paste this into bug reports."""
    table = Table(title="k3y-nids environment", show_header=False)
    table.add_row("k3y-nids", __version__)
    table.add_row("python", platform.python_version())
    table.add_row("platform", platform.platform())
    for pkg in ("numpy", "pandas", "pyarrow", "pydantic", "tensorflow"):
        table.add_row(pkg, _pkg_version(pkg))
    table.add_row("config file", str(resolve_config_path() or "(built-in defaults)"))
    console.print(table)


@app.command("config")
def show_config(config: ConfigOpt = None, overrides: SetOpt = None) -> None:
    """Print the fully resolved configuration (file + env + --set)."""
    settings = _load(config, overrides)
    console.print(yaml.safe_dump(settings.model_dump(mode="json"), sort_keys=False))


@app.command("gpu-check")
def gpu_check(
    config: ConfigOpt = None,
    overrides: SetOpt = None,
    benchmark: Annotated[bool, typer.Option(help="Run a fp32 vs fp16 matmul benchmark.")] = True,
) -> None:
    """Configure TensorFlow's GPU settings and (optionally) benchmark throughput."""
    from k3y_nids.gpu import benchmark_matmul, configure_gpu

    settings = _load(config, overrides)
    gpus = configure_gpu(settings.gpu)
    if not gpus:
        console.print("[yellow]No GPU available to TensorFlow.[/yellow]")
        raise typer.Exit(code=1)
    console.print(f"[green]GPUs:[/green] {', '.join(gpus)}")
    if benchmark:
        for result in benchmark_matmul():
            console.print(f"  {result.dtype:>8}: {result.tflops:5.1f} TFLOPS")


if __name__ == "__main__":
    app()
