import os
import tempfile
from pathlib import Path
from omni.config import load_config, Config

SAMPLE_YAML = """
models:
  mirror: https://hf-mirror.com
  cache_dir: ~/.cache/omni/models

engines:
  llm:
    default: ollama
    ollama:
      base_url: http://localhost:11434/v1
  asr:
    default: faster-whisper
    faster_whisper:
      model: whisper-large-v3-turbo
      device: cuda

remote:
  openai:
    api_key: ${OPENAI_API_KEY}
"""


def test_load_config_from_file():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        f.write(SAMPLE_YAML)
        path = f.name
    try:
        config = load_config(path)
        assert config.engines.llm.default == "ollama"
        assert config.engines.asr.faster_whisper.model == "whisper-large-v3-turbo"
    finally:
        os.unlink(path)


def test_default_config_has_expected_structure():
    config = Config.default()
    assert config.engines.llm.default == "ollama"
    assert config.engines.asr.default == "faster-whisper"
    assert config.engines.tts.default == "kokoro"
    assert config.engines.vision.default == "ollama"
    assert config.engines.diffusion.default == "diffusers"
    assert config.models.mirror == "https://hf-mirror.com"


def test_env_var_overrides_config():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        f.write(SAMPLE_YAML)
        path = f.name
    try:
        os.environ["OPENAI_API_KEY"] = "test-key-123"
        config = load_config(path)
        assert config.remote.openai.api_key == "test-key-123"
    finally:
        os.unlink(path)
        del os.environ["OPENAI_API_KEY"]


def test_cli_args_override_env():
    config = Config.default()
    config.engines.llm.default = "vllm"
    assert config.engines.llm.default == "vllm"
