from pathlib import Path

import pytest
from pydantic import ValidationError

from k3y_nids.config import Settings, cli_overrides, env_overrides, load_config


@pytest.fixture
def no_default_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run from an empty dir so configs/default.yaml is not picked up implicitly."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("K3Y_NIDS_CONFIG", raising=False)


@pytest.mark.usefixtures("no_default_file")
def test_defaults_without_any_file() -> None:
    assert load_config(environ={}) == Settings()


def test_repo_default_yaml_is_valid() -> None:
    repo_default = Path(__file__).parents[1] / "configs" / "default.yaml"
    settings = load_config(repo_default, environ={})
    assert settings.seed == 42
    assert settings.gpu.mixed_precision is True


def test_precedence_file_then_env_then_cli(tmp_path: Path) -> None:
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("seed: 1\ngpu:\n  mixed_precision: true\n  memory_growth: true\n")
    env = {"K3Y_NIDS__SEED": "2", "K3Y_NIDS__GPU__MIXED_PRECISION": "false"}

    settings = load_config(cfg, overrides=["seed=3"], environ=env)

    assert settings.seed == 3  # CLI beats env beats file
    assert settings.gpu.mixed_precision is False  # env beats file
    assert settings.gpu.memory_growth is True  # untouched keys survive the merge


def test_typo_is_rejected(tmp_path: Path) -> None:
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("gpu:\n  mixed_precison: false\n")  # misspelled on purpose
    with pytest.raises(ValidationError, match="mixed_precison"):
        load_config(cfg, environ={})


@pytest.mark.usefixtures("no_default_file")
def test_invalid_value_is_rejected() -> None:
    with pytest.raises(ValidationError):
        load_config(overrides=["gpu.memory_limit_mb=-5"], environ={})


def test_values_are_parsed_like_yaml() -> None:
    assert cli_overrides(["a.b=false", "c=12", "d=null", "e=text"]) == {
        "a": {"b": False},
        "c": 12,
        "d": None,
        "e": "text",
    }


def test_env_overrides_ignore_unrelated_vars() -> None:
    assert env_overrides({"PATH": "/usr/bin", "K3Y_NIDS__LOG_LEVEL": "DEBUG"}) == {
        "log_level": "DEBUG"
    }


@pytest.mark.parametrize("bad", ["no-equals-sign", "=value", "seed.x=1"])
def test_malformed_overrides(bad: str) -> None:
    with pytest.raises(ValueError, match=r"."):
        load_config(overrides=["seed=1", bad], environ={})
