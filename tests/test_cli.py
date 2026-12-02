import yaml
from typer.testing import CliRunner

from k3y_nids.cli import app

runner = CliRunner()


def test_info_runs() -> None:
    result = runner.invoke(app, ["info"])
    assert result.exit_code == 0, result.output
    assert "k3y-nids" in result.output


def test_config_shows_resolved_values() -> None:
    result = runner.invoke(app, ["config", "--set", "seed=7", "--set", "gpu.mixed_precision=false"])
    assert result.exit_code == 0, result.output
    shown = yaml.safe_load(result.output)
    assert shown["seed"] == 7
    assert shown["gpu"]["mixed_precision"] is False


def test_config_rejects_bad_override_with_exit_code_2() -> None:
    result = runner.invoke(app, ["config", "--set", "not_a_field=1"])
    assert result.exit_code == 2
    assert "Invalid configuration" in result.output
