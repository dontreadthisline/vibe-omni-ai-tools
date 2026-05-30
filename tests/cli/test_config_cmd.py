from typer.testing import CliRunner
from omni.main import app

runner = CliRunner()


def test_config_show():
    result = runner.invoke(app, ["config", "show"])
    assert result.exit_code == 0
    assert "ollama" in result.stdout.lower()


def test_config_set_valid_key():
    result = runner.invoke(app, ["config", "set", "llm.default", "vllm"])
    assert result.exit_code == 0


def test_config_set_invalid_key():
    result = runner.invoke(app, ["config", "set", "nonexistent.key", "value"])
    assert result.exit_code == 0
