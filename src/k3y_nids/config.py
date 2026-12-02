"""Typed, validated configuration.

Precedence (lowest -> highest):
    1. defaults in the pydantic models below
    2. YAML file (configs/default.yaml, or $K3Y_NIDS_CONFIG, or --config)
    3. environment variables  K3Y_NIDS__SECTION__KEY=value
    4. explicit overrides      "section.key=value"   (CLI --set)

The same precedence is what you get from Hydra/pydantic-settings; it is written out
here in ~100 lines so every step is visible and testable.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

ENV_PREFIX = "K3Y_NIDS__"
CONFIG_ENV_VAR = "K3Y_NIDS_CONFIG"
DEFAULT_CONFIG_PATH = Path("configs/default.yaml")


class _Strict(BaseModel):
    # extra="forbid": an unknown key (typo) is an error, not a silently ignored setting.
    model_config = ConfigDict(extra="forbid", frozen=True)


class PathsConfig(_Strict):
    data_dir: Path = Path("data")
    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    models_dir: Path = Path("models")
    reports_dir: Path = Path("reports")


class GPUConfig(_Strict):
    memory_growth: bool = True
    memory_limit_mb: int | None = Field(default=None, gt=0)
    mixed_precision: bool = True


class Settings(_Strict):
    project_name: str = "k3y-nids"
    seed: int = Field(default=42, ge=0)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    paths: PathsConfig = PathsConfig()
    gpu: GPUConfig = GPUConfig()


def _set_nested(target: dict[str, Any], dotted_key: str, value: Any) -> None:
    keys = [k for k in dotted_key.split(".") if k]
    if not keys:
        raise ValueError(f"empty config key in override {dotted_key!r}")
    node = target
    for key in keys[:-1]:
        child = node.setdefault(key, {})
        if not isinstance(child, dict):
            raise ValueError(f"cannot set {dotted_key!r}: {key!r} is not a section")
        node = child
    node[keys[-1]] = value


def _parse_value(raw: str) -> Any:
    """Interpret a string the way YAML would: 'false' -> False, '12' -> 12, 'null' -> None."""
    return yaml.safe_load(raw) if raw.strip() else raw


def env_overrides(environ: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Collect K3Y_NIDS__GPU__MIXED_PRECISION=false style variables into a nested dict."""
    environ = os.environ if environ is None else environ
    result: dict[str, Any] = {}
    for name, raw in environ.items():
        if name.startswith(ENV_PREFIX):
            dotted = name.removeprefix(ENV_PREFIX).lower().replace("__", ".")
            _set_nested(result, dotted, _parse_value(raw))
    return result


def cli_overrides(pairs: Iterable[str]) -> dict[str, Any]:
    """Turn ["gpu.mixed_precision=false", "seed=7"] into a nested dict."""
    result: dict[str, Any] = {}
    for pair in pairs:
        key, sep, raw = pair.partition("=")
        if not sep:
            raise ValueError(f"override must look like key=value, got {pair!r}")
        _set_nested(result, key.strip(), _parse_value(raw))
    return result


def _deep_merge(base: dict[str, Any], update: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in update.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def resolve_config_path(path: Path | None = None) -> Path | None:
    """Explicit path > $K3Y_NIDS_CONFIG > configs/default.yaml (if it exists)."""
    if path is not None:
        return path
    if env_path := os.environ.get(CONFIG_ENV_VAR):
        return Path(env_path)
    return DEFAULT_CONFIG_PATH if DEFAULT_CONFIG_PATH.is_file() else None


def load_config(
    path: Path | None = None,
    overrides: Iterable[str] = (),
    environ: Mapping[str, str] | None = None,
) -> Settings:
    data: dict[str, Any] = {}
    config_path = resolve_config_path(path)
    if config_path is not None:
        loaded = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"{config_path} must contain a YAML mapping at the top level")
        data = loaded
    data = _deep_merge(data, env_overrides(environ))
    data = _deep_merge(data, cli_overrides(overrides))
    return Settings.model_validate(data)
