# vibe-omni-ai-tools v1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Python CLI that integrates ASR, TTS, LLM, Vision, and Diffusion with multi-engine support (1 local + 1 remote per capability minimum for v1).

**Architecture:** CLI Layer (Typer) -> Capability Modules -> Engine Abstraction (protocols per capability) -> Provider implementations. Each capability has independent providers; the CLI is a thin shell around the module API. Providers share a common HTTP client pattern for remote APIs and local services.

**Tech Stack:** Python 3.14, Typer, Rich, Pydantic, httpx, PyYAML. Providers: faster-whisper, kokoro, diffusers, openai SDK (for remote compat). Testing: pytest, pytest-httpx for HTTP mocking.

**File Structure:**
```
src/omni/
├── __init__.py
├── main.py                 # Typer app entry point
├── config.py               # Layered config loading
├── errors.py               # Error types with exit codes
├── types.py                # Shared data types
├── cli/
│   ├── __init__.py
│   ├── chat.py             # omni chat
│   ├── vision.py           # omni vision
│   ├── asr.py              # omni asr
│   ├── tts.py              # omni tts
│   ├── image.py            # omni image
│   ├── serve.py            # omni serve
│   └── config_cmd.py       # omni config
├── providers/
│   ├── __init__.py
│   ├── base.py             # Protocols + base classes
│   ├── asr/
│   │   ├── __init__.py
│   │   ├── faster_whisper.py
│   │   └── remote.py       # OpenAI-compatible STT
│   ├── tts/
│   │   ├── __init__.py
│   │   ├── kokoro.py
│   │   └── remote.py       # OpenAI-compatible TTS
│   ├── llm/
│   │   ├── __init__.py
│   │   ├── ollama.py
│   │   └── remote.py       # OpenAI-compatible chat
│   ├── vision/
│   │   ├── __init__.py
│   │   ├── ollama.py
│   │   └── remote.py       # OpenAI-compatible vision
│   └── diffusion/
│       ├── __init__.py
│       ├── diffusers.py
│       └── remote.py       # OpenAI-compatible image gen
├── serve/
│   ├── __init__.py
│   └── manager.py          # Service lifecycle
└── utils/
    ├── __init__.py
    └── mirror.py           # HF_ENDPOINT mirror setup
```


### Task 1: Project scaffold and dependencies

**Files:**
- Modify: `pyproject.toml`
- Create: `src/omni/__init__.py`
- Create: `src/omni/main.py`
- Create: `tests/__init__.py`

- [ ] **Step 1: Add dependencies via uv**

```bash
cd /home/zsl/projects/kinds_exer/vibe-demo/vibe-omni-ai-tools
uv add typer rich pyyaml httpx openai pydantic
uv add --dev pytest pytest-httpx pytest-asyncio
```

Expected: all packages install without error.

- [ ] **Step 2: Update pyproject.toml with entry point**

```toml
[project]
name = "vibe-omni-ai-tools"
version = "0.1.0"
description = "Unified AI CLI: ASR, TTS, LLM, Vision, Diffusion"
readme = "README.md"
requires-python = ">=3.14"
dependencies = [
    "typer>=0.15",
    "rich>=13",
    "pyyaml>=6",
    "httpx>=0.28",
    "openai>=1",
    "pydantic>=2",
]

[project.scripts]
omni = "omni.main:app"

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["src"]
```

- [ ] **Step 3: Create minimal Typer entry point**

Write `src/omni/main.py`:

```python
import typer

app = typer.Typer(
    name="omni",
    help="Unified AI CLI: ASR, TTS, LLM, Vision, Diffusion",
)


@app.callback()
def callback(
    ctx: typer.Context,
    output: str = typer.Option(
        "text", "--output", "-o", help="Output mode: text (default) or json"
    ),
    config_path: str = typer.Option(
        None, "--config", "-c", help="Path to config file"
    ),
):
    ctx.ensure_object(dict)
    ctx.obj["output"] = output
    ctx.obj["config_path"] = config_path


if __name__ == "__main__":
    app()
```

- [ ] **Step 4: Verify CLI loads**

```bash
uv run omni --help
```

Expected: Typer help text with callback options.

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml uv.lock src/ tests/ .gitignore
git commit -m "feat: project scaffold with Typer CLI entry point"
```

---

### Task 2: Config system

**Files:**
- Create: `src/omni/config.py`
- Create: `src/omni/utils/__init__.py`
- Create: `src/omni/utils/mirror.py`
- Create: `tests/test_config.py`
- Create: `tests/conftest.py`

- [ ] **Step 1: Write config loading tests**

Write `tests/test_config.py`:

```python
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
    config.engines.llm.default = "vllm"  # simulates CLI override
    assert config.engines.llm.default == "vllm"
```

- [ ] **Step 2: Run tests, verify they fail**

```bash
uv run pytest tests/test_config.py -v
```

Expected: FAIL — `Config` and `load_config` not defined.

- [ ] **Step 3: Implement config module**

Write `src/omni/config.py`:

```python
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml


@dataclass
class LLMEngineConfig:
    default: str = "ollama"
    ollama: dict = field(default_factory=lambda: {"base_url": "http://localhost:11434/v1"})
    vllm: dict = field(default_factory=lambda: {"base_url": "http://localhost:8000/v1"})
    sglang: dict = field(default_factory=lambda: {"base_url": "http://localhost:30000/v1"})
    litellm: dict = field(default_factory=lambda: {"base_url": "http://localhost:4000/v1"})


@dataclass
class ASREngineConfig:
    default: str = "faster-whisper"
    faster_whisper: dict = field(default_factory=lambda: {"model": "whisper-large-v3-turbo", "device": "cuda"})


@dataclass
class TTSEngineConfig:
    default: str = "kokoro"
    kokoro: dict = field(default_factory=lambda: {"voice": "af_heart", "device": "cuda"})


@dataclass
class VisionEngineConfig:
    default: str = "ollama"
    ollama: dict = field(default_factory=lambda: {"base_url": "http://localhost:11434/v1", "model": "llava"})


@dataclass
class DiffusionEngineConfig:
    default: str = "diffusers"
    diffusers: dict = field(default_factory=lambda: {"model": "stabilityai/stable-diffusion-3.5-large", "device": "cuda"})
    comfyui: dict = field(default_factory=lambda: {"base_url": "http://localhost:8188"})


@dataclass
class EnginesConfig:
    llm: LLMEngineConfig = field(default_factory=LLMEngineConfig)
    asr: ASREngineConfig = field(default_factory=ASREngineConfig)
    tts: TTSEngineConfig = field(default_factory=TTSEngineConfig)
    vision: VisionEngineConfig = field(default_factory=VisionEngineConfig)
    diffusion: DiffusionEngineConfig = field(default_factory=DiffusionEngineConfig)


@dataclass
class ModelsConfig:
    mirror: str = "https://hf-mirror.com"
    cache_dir: str = "~/.cache/omni/models"


@dataclass
class RemoteProviderConfig:
    api_key: str = ""
    base_url: str = ""


@dataclass
class RemoteConfig:
    openai: RemoteProviderConfig = field(default_factory=lambda: RemoteProviderConfig(base_url="https://api.openai.com/v1"))
    anthropic: RemoteProviderConfig = field(default_factory=RemoteProviderConfig)


@dataclass
class Config:
    models: ModelsConfig = field(default_factory=ModelsConfig)
    engines: EnginesConfig = field(default_factory=EnginesConfig)
    remote: RemoteConfig = field(default_factory=RemoteConfig)

    @classmethod
    def default(cls) -> "Config":
        return cls()


def _merge_dicts(base: dict, override: dict) -> dict:
    for key, value in override.items():
        if isinstance(value, dict) and key in base and isinstance(base[key], dict):
            base[key] = _merge_dicts(base[key], value)
        else:
            base[key] = value
    return base


def _resolve_env_vars(value):
    if isinstance(value, str) and value.startswith("${") and value.endswith("}"):
        var_name = value[2:-1]
        return os.environ.get(var_name, "")
    if isinstance(value, dict):
        return {k: _resolve_env_vars(v) for k, v in value.items()}
    return value


def _dict_to_dataclass(cls, data: dict):
    field_names = {f.name for f in cls.__dataclass_fields__.values()}
    kwargs = {}
    for key in field_names:
        val = data.get(key)
        field_type = cls.__dataclass_fields__[key].type
        if val is not None:
            if key.endswith("_url") or key.endswith("_key"):
                kwargs[key] = _resolve_env_vars(val)
            else:
                kwargs[key] = val
    return cls(**kwargs)


def load_config(path: Optional[str] = None) -> Config:
    config = Config.default()

    config_path = path or os.path.expanduser("~/.config/omni/config.yaml")
    if config_path and Path(config_path).exists():
        with open(config_path) as f:
            data = yaml.safe_load(f) or {}

        if "models" in data:
            config.models = ModelsConfig(**data["models"])

        if "engines" in data:
            engines_data = data["engines"]
            if "llm" in engines_data:
                config.engines.llm.default = engines_data["llm"].get("default", config.engines.llm.default)
                for engine_name in ["ollama", "vllm", "sglang", "litellm"]:
                    if engine_name in engines_data["llm"]:
                        getattr(config.engines.llm, engine_name).update(engines_data["llm"][engine_name])
            if "asr" in engines_data:
                config.engines.asr.default = engines_data["asr"].get("default", config.engines.asr.default)
                if "faster_whisper" in engines_data["asr"]:
                    config.engines.asr.faster_whisper.update(engines_data["asr"]["faster_whisper"])
            if "tts" in engines_data:
                config.engines.tts.default = engines_data["tts"].get("default", config.engines.tts.default)
                if "kokoro" in engines_data["tts"]:
                    config.engines.tts.kokoro.update(engines_data["tts"]["kokoro"])
            if "vision" in engines_data:
                config.engines.vision.default = engines_data["vision"].get("default", config.engines.vision.default)
                if "ollama" in engines_data["vision"]:
                    config.engines.vision.ollama.update(engines_data["vision"]["ollama"])
            if "diffusion" in engines_data:
                config.engines.diffusion.default = engines_data["diffusion"].get("default", config.engines.diffusion.default)
                if "diffusers" in engines_data["diffusion"]:
                    config.engines.diffusion.diffusers.update(engines_data["diffusion"]["diffusers"])

        if "remote" in data:
            for provider in ["openai", "anthropic"]:
                if provider in data["remote"]:
                    raw = data["remote"][provider]
                    getattr(config.remote, provider).api_key = _resolve_env_vars(raw.get("api_key", ""))
                    if "base_url" in raw:
                        getattr(config.remote, provider).base_url = raw["base_url"]

    return config
```

- [ ] **Step 4: Write mirror utility tests**

Write `tests/conftest.py`:

```python
import pytest


@pytest.fixture
def clean_env():
    import os
    old_hf_endpoint = os.environ.pop("HF_ENDPOINT", None)
    old_hf_home = os.environ.pop("HF_HOME", None)
    yield
    if old_hf_endpoint is not None:
        os.environ["HF_ENDPOINT"] = old_hf_endpoint
    if old_hf_home is not None:
        os.environ["HF_HOME"] = old_hf_home
```

- [ ] **Step 5: Write mirror utility**

Write `src/omni/utils/mirror.py`:

```python
import os


def setup_model_mirror(mirror_url: str = "https://hf-mirror.com", cache_dir: str = "~/.cache/omni/models"):
    if "HF_ENDPOINT" not in os.environ:
        os.environ["HF_ENDPOINT"] = mirror_url
    if "HF_HOME" not in os.environ:
        os.environ["HF_HOME"] = os.path.expanduser(cache_dir)
```

- [ ] **Step 6: Run config tests**

```bash
uv run pytest tests/test_config.py -v
```

Expected: all 4 tests PASS.

- [ ] **Step 7: Commit**

```bash
git add src/omni/config.py src/omni/utils/ tests/test_config.py tests/conftest.py
git commit -m "feat: layered config system with YAML and env var resolution"
```

---

### Task 3: Error types and shared data types

**Files:**
- Create: `src/omni/errors.py`
- Create: `src/omni/types.py`
- Create: `tests/test_errors.py`

- [ ] **Step 1: Write error tests**

Write `tests/test_errors.py`:

```python
from omni.errors import (
    OmniError,
    ServiceUnavailableError,
    ModelNotFoundError,
    ConfigError,
    APIError,
)


def test_service_unavailable_error_has_exit_code_2():
    err = ServiceUnavailableError("Ollama is not running")
    assert err.exit_code == 2


def test_model_not_found_error_has_exit_code_3():
    err = ModelNotFoundError("llava model not pulled")
    assert err.exit_code == 3


def test_config_error_has_exit_code_4():
    err = ConfigError("missing api_key")
    assert err.exit_code == 4


def test_api_error_has_exit_code_5():
    err = APIError("rate limit exceeded")
    assert err.exit_code == 5


def test_omni_error_default_exit_code_is_1():
    err = OmniError("something went wrong")
    assert err.exit_code == 1
```

- [ ] **Step 2: Run tests, verify they fail**

```bash
uv run pytest tests/test_errors.py -v
```

Expected: FAIL — imports not found.

- [ ] **Step 3: Implement errors and types**

Write `src/omni/errors.py`:

```python
class OmniError(Exception):
    exit_code: int = 1

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class ServiceUnavailableError(OmniError):
    exit_code = 2


class ModelNotFoundError(OmniError):
    exit_code = 3


class ConfigError(OmniError):
    exit_code = 4


class APIError(OmniError):
    exit_code = 5
```

Write `src/omni/types.py`:

```python
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class TranscriptionResult:
    text: str
    language: str = ""
    segments: list = field(default_factory=list)


@dataclass
class AudioResult:
    audio_path: str
    duration_ms: int = 0
    format: str = "wav"


@dataclass
class ChatMessage:
    role: str  # "user", "assistant", "system"
    content: str


@dataclass
class ChatResult:
    message: ChatMessage
    model: str = ""
    usage: dict = field(default_factory=dict)
    raw_response: dict = field(default_factory=dict)


@dataclass
class VisionResult:
    description: str
    model: str = ""
    raw_response: dict = field(default_factory=dict)


@dataclass
class ImageResult:
    image_path: str
    model: str = ""
    seed: int = 0
    raw_response: dict = field(default_factory=dict)
```

- [ ] **Step 4: Run error tests**

```bash
uv run pytest tests/test_errors.py -v
```

Expected: all 5 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/omni/errors.py src/omni/types.py tests/test_errors.py
git commit -m "feat: error types with exit codes and shared data types"
```

---

### Task 4: Provider base protocols

**Files:**
- Create: `src/omni/providers/__init__.py`
- Create: `src/omni/providers/base.py`
- Create: `tests/providers/__init__.py`
- Create: `tests/providers/test_base.py`

- [ ] **Step 1: Write provider interface tests**

Write `tests/providers/test_base.py`:

```python
from omni.providers.base import (
    ASRProvider,
    TTSProvider,
    LLMProvider,
    VisionProvider,
    DiffusionProvider,
    TranscriptionResult,
    AudioResult,
    ChatMessage,
    ChatResult,
    VisionResult,
    ImageResult,
)


def test_asr_provider_protocol_requires_transcribe():
    class BadASR(ASRProvider):
        pass
    try:
        BadASR()
        assert False, "should have raised TypeError"
    except TypeError:
        pass


def test_asr_provider_with_transcribe_works():
    class GoodASR(ASRProvider):
        def transcribe(self, audio_path, **kwargs):
            return TranscriptionResult(text="hello")
    provider = GoodASR()
    result = provider.transcribe("test.wav")
    assert result.text == "hello"


def test_llm_provider_with_chat_works():
    class GoodLLM(LLMProvider):
        def chat(self, messages, **kwargs):
            return ChatResult(message=ChatMessage(role="assistant", content="hi"))
    provider = GoodLLM()
    result = provider.chat([ChatMessage(role="user", content="hello")])
    assert result.message.content == "hi"


def test_tts_provider_with_synthesize_works():
    class GoodTTS(TTSProvider):
        def synthesize(self, text, voice=None, **kwargs):
            return AudioResult(audio_path="/tmp/out.wav")
    provider = GoodTTS()
    result = provider.synthesize("hello")
    assert result.audio_path == "/tmp/out.wav"


def test_vision_provider_with_analyze_works():
    class GoodVision(VisionProvider):
        def analyze(self, image_path, prompt=None, **kwargs):
            return VisionResult(description="a cat")
    provider = GoodVision()
    result = provider.analyze("photo.jpg", "what is this?")
    assert result.description == "a cat"


def test_diffusion_provider_with_generate_works():
    class GoodDiffusion(DiffusionProvider):
        def generate(self, prompt, **kwargs):
            return ImageResult(image_path="/tmp/image.png")
    provider = GoodDiffusion()
    result = provider.generate("a mountain")
    assert result.image_path == "/tmp/image.png"
```

- [ ] **Step 2: Run tests, verify they fail**

```bash
uv run pytest tests/providers/test_base.py -v
```

Expected: FAIL — imports not found.

- [ ] **Step 3: Implement provider base protocols**

Write `src/omni/providers/base.py`:

```python
from abc import ABC, abstractmethod
from typing import Optional

from omni.types import (
    TranscriptionResult,
    AudioResult,
    ChatMessage,
    ChatResult,
    VisionResult,
    ImageResult,
)


class ASRProvider(ABC):
    @abstractmethod
    def transcribe(self, audio_path: str, **kwargs) -> TranscriptionResult:
        ...


class TTSProvider(ABC):
    @abstractmethod
    def synthesize(self, text: str, voice: Optional[str] = None, **kwargs) -> AudioResult:
        ...


class LLMProvider(ABC):
    @abstractmethod
    def chat(self, messages: list[ChatMessage], **kwargs) -> ChatResult:
        ...


class VisionProvider(ABC):
    @abstractmethod
    def analyze(self, image_path: str, prompt: Optional[str] = None, **kwargs) -> VisionResult:
        ...


class DiffusionProvider(ABC):
    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> ImageResult:
        ...


__all__ = [
    "ASRProvider", "TTSProvider", "LLMProvider",
    "VisionProvider", "DiffusionProvider",
    "TranscriptionResult", "AudioResult", "ChatMessage",
    "ChatResult", "VisionResult", "ImageResult",
]
```

- [ ] **Step 4: Run base protocol tests**

```bash
uv run pytest tests/providers/test_base.py -v
```

Expected: all 6 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/omni/providers/ tests/providers/
git commit -m "feat: provider base protocols for all five capabilities"
```

---

### Task 5: LLM capability — Ollama provider

**Files:**
- Create: `src/omni/providers/llm/__init__.py`
- Create: `src/omni/providers/llm/ollama.py`
- Create: `tests/providers/test_llm_ollama.py`

- [ ] **Step 1: Write Ollama LLM tests**

Write `tests/providers/test_llm_ollama.py`:

```python
import pytest
import httpx
from omni.providers.llm.ollama import OllamaLLMProvider
from omni.types import ChatMessage


@pytest.fixture
def ollama_provider():
    return OllamaLLMProvider(base_url="http://localhost:11434/v1")


def test_ollama_chat_returns_result(httpx_mock, ollama_provider):
    httpx_mock.add_response(
        url="http://localhost:11434/v1/chat/completions",
        method="POST",
        json={
            "choices": [{"message": {"role": "assistant", "content": "Quantum computing is..."}}],
            "model": "llama3",
            "usage": {"total_tokens": 50},
        },
    )

    result = ollama_provider.chat([ChatMessage(role="user", content="What is quantum computing?")])

    assert result.message.role == "assistant"
    assert "Quantum" in result.message.content
    assert result.model == "llama3"


def test_ollama_chat_sends_correct_payload(httpx_mock, ollama_provider):
    httpx_mock.add_response(
        url="http://localhost:11434/v1/chat/completions",
        method="POST",
        json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
    )

    ollama_provider.chat(
        [ChatMessage(role="system", content="You are helpful."), ChatMessage(role="user", content="hi")],
        model="llava",
        temperature=0.7,
    )

    req = httpx_mock.get_request()
    body = httpx.parse_json(req.read())
    assert len(body["messages"]) == 2
    assert body["messages"][0]["role"] == "system"
    assert body["model"] == "llava"
    assert body["temperature"] == 0.7


def test_ollama_unavailable_raises_service_error(httpx_mock, ollama_provider):
    httpx_mock.add_exception(httpx.ConnectError("Connection refused"))

    from omni.errors import ServiceUnavailableError
    with pytest.raises(ServiceUnavailableError):
        ollama_provider.chat([ChatMessage(role="user", content="hello")])
```

- [ ] **Step 2: Run tests, verify they fail**

```bash
uv run pytest tests/providers/test_llm_ollama.py -v
```

Expected: FAIL — module not found.

- [ ] **Step 3: Implement Ollama LLM provider**

Write `src/omni/providers/llm/__init__.py`:

```python
from omni.providers.llm.ollama import OllamaLLMProvider
```

Write `src/omni/providers/llm/ollama.py`:

```python
from typing import Optional

import httpx
from openai import OpenAI

from omni.errors import ServiceUnavailableError, APIError
from omni.providers.base import LLMProvider
from omni.types import ChatMessage, ChatResult


class OllamaLLMProvider(LLMProvider):
    def __init__(self, base_url: str = "http://localhost:11434/v1", model: str = "llama3"):
        self.base_url = base_url
        self.model = model
        self._client = OpenAI(base_url=base_url, api_key="ollama")

    def chat(self, messages: list[ChatMessage], model: Optional[str] = None, **kwargs) -> ChatResult:
        payload = [
            {"role": m.role, "content": m.content}
            for m in messages
        ]
        try:
            response = self._client.chat.completions.create(
                model=model or self.model,
                messages=payload,
                **kwargs,
            )
        except httpx.ConnectError:
            raise ServiceUnavailableError(
                f"Cannot connect to Ollama at {self.base_url}. Is the service running?"
            )

        choice = response.choices[0]
        return ChatResult(
            message=ChatMessage(role=choice.message.role, content=choice.message.content or ""),
            model=response.model,
            usage={
                "prompt_tokens": response.usage.prompt_tokens if response.usage else 0,
                "completion_tokens": response.usage.completion_tokens if response.usage else 0,
            },
            raw_response=response.model_dump(),
        )
```

- [ ] **Step 4: Run Ollama provider tests**

```bash
uv run pytest tests/providers/test_llm_ollama.py -v
```

Expected: 3 tests PASS (all HTTP-mocked).

- [ ] **Step 5: Commit**

```bash
git add src/omni/providers/llm/ tests/providers/test_llm_ollama.py
git commit -m "feat: Ollama LLM provider with OpenAI-compatible client"
```

---

### Task 6: LLM capability — remote provider

**Files:**
- Create: `src/omni/providers/llm/remote.py`
- Create: `tests/providers/test_llm_remote.py`

- [ ] **Step 1: Write remote LLM tests**

Write `tests/providers/test_llm_remote.py`:

```python
import pytest
import httpx
from omni.providers.llm.remote import RemoteLLMProvider
from omni.types import ChatMessage


@pytest.fixture
def remote_provider():
    return RemoteLLMProvider(
        base_url="https://api.openai.com/v1",
        api_key="test-key",
    )


def test_remote_chat_returns_result(httpx_mock, remote_provider):
    httpx_mock.add_response(
        url="https://api.openai.com/v1/chat/completions",
        method="POST",
        json={
            "choices": [{"message": {"role": "assistant", "content": "Hello!"}}],
            "model": "gpt-4o",
            "usage": {"total_tokens": 30},
        },
    )

    result = remote_provider.chat([ChatMessage(role="user", content="hi")])

    assert result.message.content == "Hello!"
    assert result.model == "gpt-4o"


def test_remote_chat_sends_auth_header(httpx_mock, remote_provider):
    httpx_mock.add_response(
        url="https://api.openai.com/v1/chat/completions",
        method="POST",
        json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
    )

    remote_provider.chat([ChatMessage(role="user", content="hi")])

    req = httpx_mock.get_request()
    assert req.headers["Authorization"] == "Bearer test-key"


def test_remote_api_error_raises(httpx_mock, remote_provider):
    httpx_mock.add_response(
        url="https://api.openai.com/v1/chat/completions",
        method="POST",
        status_code=401,
        json={"error": {"message": "Invalid API key"}},
    )

    from omni.errors import APIError
    with pytest.raises(APIError):
        remote_provider.chat([ChatMessage(role="user", content="hello")])


def test_remote_connect_error_raises_service_error(httpx_mock, remote_provider):
    httpx_mock.add_exception(httpx.ConnectError("timeout"))

    from omni.errors import ServiceUnavailableError
    with pytest.raises(ServiceUnavailableError):
        remote_provider.chat([ChatMessage(role="user", content="hello")])
```

- [ ] **Step 2: Run tests, verify they fail**

```bash
uv run pytest tests/providers/test_llm_remote.py -v
```

Expected: FAIL — module not found.

- [ ] **Step 3: Implement remote LLM provider**

Write `src/omni/providers/llm/remote.py`:

```python
from typing import Optional

import httpx
from openai import OpenAI

from omni.errors import ServiceUnavailableError, APIError
from omni.providers.base import LLMProvider
from omni.types import ChatMessage, ChatResult


class RemoteLLMProvider(LLMProvider):
    def __init__(self, base_url: str = "https://api.openai.com/v1", api_key: str = ""):
        self.base_url = base_url
        self.api_key = api_key
        self._client = OpenAI(base_url=base_url, api_key=api_key)

    def chat(self, messages: list[ChatMessage], model: str = "gpt-4o", **kwargs) -> ChatResult:
        payload = [{"role": m.role, "content": m.content} for m in messages]
        try:
            response = self._client.chat.completions.create(
                model=model,
                messages=payload,
                **kwargs,
            )
        except httpx.ConnectError:
            raise ServiceUnavailableError(
                f"Cannot connect to remote API at {self.base_url}"
            )
        except Exception as e:
            if hasattr(e, "status_code") and getattr(e, "status_code", 200) >= 400:
                raise APIError(str(e))
            raise

        choice = response.choices[0]
        return ChatResult(
            message=ChatMessage(role=choice.message.role, content=choice.message.content or ""),
            model=response.model,
            usage={
                "prompt_tokens": response.usage.prompt_tokens if response.usage else 0,
                "completion_tokens": response.usage.completion_tokens if response.usage else 0,
            },
            raw_response=response.model_dump(),
        )
```

- [ ] **Step 4: Run remote LLM tests**

```bash
uv run pytest tests/providers/test_llm_remote.py -v
```

Expected: 4 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/omni/providers/llm/remote.py tests/providers/test_llm_remote.py
git commit -m "feat: remote LLM provider with OpenAI-compatible API"
```

---

### Task 7: LLM capability — provider dispatch and CLI

**Files:**
- Create: `src/omni/providers/llm/dispatch.py`
- Create: `src/omni/cli/__init__.py`
- Create: `src/omni/cli/chat.py`
- Modify: `src/omni/main.py`
- Create: `tests/cli/__init__.py`
- Create: `tests/cli/test_chat.py`

- [ ] **Step 1: Write dispatch and CLI tests**

Write `tests/cli/test_chat.py`:

```python
from typer.testing import CliRunner
from unittest.mock import patch, MagicMock
from omni.main import app
from omni.types import ChatMessage, ChatResult

runner = CliRunner()


def test_chat_command_exists():
    result = runner.invoke(app, ["chat", "--help"])
    assert result.exit_code == 0
    assert "chat" in result.stdout.lower()


def test_chat_sends_message(monkeypatch):
    mock_result = ChatResult(
        message=ChatMessage(role="assistant", content="mocked response"),
        model="test-model",
    )

    def mock_chat(self, messages, **kwargs):
        return mock_result

    monkeypatch.setattr("omni.providers.llm.ollama.OllamaLLMProvider.chat", mock_chat)

    result = runner.invoke(app, ["chat", "--engine", "ollama", "hello world"])
    assert result.exit_code == 0
    assert "mocked response" in result.stdout


def test_chat_json_output(monkeypatch):
    mock_result = ChatResult(
        message=ChatMessage(role="assistant", content="json response"),
        model="test-model",
    )

    def mock_chat(self, messages, **kwargs):
        return mock_result

    monkeypatch.setattr("omni.providers.llm.ollama.OllamaLLMProvider.chat", mock_chat)

    result = runner.invoke(app, ["--output", "json", "chat", "--engine", "ollama", "hello"])
    assert result.exit_code == 0
    assert "json response" in result.stdout
```

- [ ] **Step 2: Create provider dispatch module**

Write `src/omni/providers/llm/dispatch.py`:

```python
from omni.config import Config
from omni.errors import ConfigError
from omni.providers.llm.ollama import OllamaLLMProvider
from omni.providers.llm.remote import RemoteLLMProvider


def get_llm_provider(engine: str, config: Config):
    engines = config.engines.llm
    if engine == "ollama":
        cfg = engines.ollama
        return OllamaLLMProvider(base_url=cfg.get("base_url", "http://localhost:11434/v1"))
    elif engine == "remote":
        remote = config.remote.openai
        if not remote.api_key:
            raise ConfigError("Remote API key not configured. Set OPENAI_API_KEY or configure remote.openai.api_key")
        return RemoteLLMProvider(base_url=remote.base_url, api_key=remote.api_key)
    else:
        raise ConfigError(f"Unknown LLM engine: {engine}. Available: ollama, remote")
```

- [ ] **Step 3: Create CLI chat subcommand**

Write `src/omni/cli/chat.py`:

```python
from typing import Optional
import json

import typer

from omni.config import load_config
from omni.providers.llm.dispatch import get_llm_provider
from omni.types import ChatMessage

chat_app = typer.Typer()


@chat_app.command()
def chat(
    ctx: typer.Context,
    message: str = typer.Argument(..., help="Message to send"),
    engine: str = typer.Option("ollama", "--engine", "-e", help="LLM engine: ollama, remote"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Model name override"),
    system: Optional[str] = typer.Option(None, "--system", "-s", help="System prompt"),
):
    config = load_config(ctx.obj.get("config_path"))
    provider = get_llm_provider(engine, config)
    messages = []
    if system:
        messages.append(ChatMessage(role="system", content=system))
    messages.append(ChatMessage(role="user", content=message))
    kwargs = {}
    if model:
        kwargs["model"] = model

    result = provider.chat(messages, **kwargs)

    if ctx.obj.get("output") == "json":
        typer.echo(json.dumps({
            "role": result.message.role,
            "content": result.message.content,
            "model": result.model,
            "usage": result.usage,
        }, ensure_ascii=False))
    else:
        typer.echo(result.message.content)
```

- [ ] **Step 4: Wire chat into main app**

Edit `src/omni/main.py` to append after the callback:

```python
from omni.cli.chat import chat_app

app.add_typer(chat_app, name="chat")
```

- [ ] **Step 5: Run CLI tests**

```bash
uv run pytest tests/cli/test_chat.py -v
```

Expected: 3 tests PASS.

- [ ] **Step 6: Commit**

```bash
git add src/omni/providers/llm/dispatch.py src/omni/cli/ src/omni/main.py tests/cli/
git commit -m "feat: LLM chat CLI with ollama and remote provider dispatch"
```

---

### Task 8: ASR capability — faster-whisper and remote providers

**Files:**
- Create: `src/omni/providers/asr/__init__.py`
- Create: `src/omni/providers/asr/faster_whisper.py`
- Create: `src/omni/providers/asr/remote.py`
- Create: `src/omni/providers/asr/dispatch.py`
- Create: `src/omni/cli/asr.py`
- Modify: `src/omni/main.py`
- Create: `tests/providers/test_asr_faster_whisper.py`
- Create: `tests/providers/test_asr_remote.py`
- Create: `tests/cli/test_asr.py`

- [ ] **Step 1: Install ASR dependency**

```bash
uv add faster-whisper
```

- [ ] **Step 2: Write faster-whisper provider tests**

Write `tests/providers/test_asr_faster_whisper.py`:

```python
from unittest.mock import patch, MagicMock
from omni.providers.asr.faster_whisper import FasterWhisperProvider
from omni.config import Config


def test_faster_whisper_returns_transcription():
    config = Config.default()
    with patch("omni.providers.asr.faster_whisper.WhisperModel") as MockModel:
        mock_instance = MagicMock()
        mock_segments = [MagicMock(text="hello world")]
        mock_instance.transcribe.return_value = (mock_segments, {"language": "en", "duration": 2.0})
        MockModel.return_value = mock_instance

        provider = FasterWhisperProvider(config)
        result = provider.transcribe("test.wav")

        assert result.text == "hello world"
        assert result.language == "en"


def test_faster_whisper_with_custom_model():
    config = Config.default()
    config.engines.asr.faster_whisper["model"] = "distil-whisper"
    with patch("omni.providers.asr.faster_whisper.WhisperModel") as MockModel:
        mock_instance = MagicMock()
        mock_segments = [MagicMock(text="test")]
        mock_instance.transcribe.return_value = (mock_segments, {"language": "en", "duration": 1.0})
        MockModel.return_value = mock_instance

        provider = FasterWhisperProvider(config)
        provider.transcribe("test.wav")

        MockModel.assert_called_once()
        call_args = MockModel.call_args[0]
        assert "distil-whisper" in call_args[0]
```

- [ ] **Step 3: Write remote ASR provider tests**

Write `tests/providers/test_asr_remote.py`:

```python
import json
from pathlib import Path
from unittest.mock import patch
from omni.providers.asr.remote import RemoteASRProvider
from omni.types import TranscriptionResult


def test_remote_asr_transcribes_audio():
    config = type("Config", (), {"remote": type("R", (), {"openai": type("O", (), {"api_key": "k", "base_url": "https://x.com/v1"})()})()})()
    provider = RemoteASRProvider(config)

    mock_response = TranscriptionResult(text="transcribed text", language="en")
    with patch.object(provider._client.audio.transcriptions, "create", return_value=mock_response):
        result = provider.transcribe("audio.wav")
        assert result.text == "transcribed text"
```

- [ ] **Step 4: Implement faster-whisper provider**

Write `src/omni/providers/asr/faster_whisper.py`:

```python
from typing import Optional
from faster_whisper import WhisperModel
from omni.config import Config
from omni.providers.base import ASRProvider
from omni.types import TranscriptionResult
from omni.utils.mirror import setup_model_mirror


class FasterWhisperProvider(ASRProvider):
    def __init__(self, config: Config):
        setup_model_mirror(config.models.mirror, config.models.cache_dir)
        cfg = config.engines.asr.faster_whisper
        self._model_name = cfg.get("model", "whisper-large-v3-turbo")
        self._device = cfg.get("device", "cuda")
        self._compute_type = cfg.get("compute_type", "int8_float16")
        self._model: Optional[WhisperModel] = None

    @property
    def model(self) -> WhisperModel:
        if self._model is None:
            self._model = WhisperModel(
                self._model_name,
                device=self._device,
                compute_type=self._compute_type,
            )
        return self._model

    def transcribe(self, audio_path: str, **kwargs) -> TranscriptionResult:
        segments, info = self.model.transcribe(audio_path, **kwargs)
        text = " ".join(seg.text for seg in segments)
        return TranscriptionResult(
            text=text.strip(),
            language=info.language,
            segments=[{
                "start": seg.start,
                "end": seg.end,
                "text": seg.text,
            } for seg in segments],
        )
```

Write `src/omni/providers/asr/remote.py`:

```python
from openai import OpenAI
from omni.config import Config
from omni.providers.base import ASRProvider
from omni.types import TranscriptionResult


class RemoteASRProvider(ASRProvider):
    def __init__(self, config: Config):
        remote = config.remote.openai
        self._client = OpenAI(base_url=remote.base_url, api_key=remote.api_key)

    def transcribe(self, audio_path: str, **kwargs) -> TranscriptionResult:
        model = kwargs.pop("model", "whisper-1")
        with open(audio_path, "rb") as f:
            response = self._client.audio.transcriptions.create(
                model=model,
                file=f,
                **kwargs,
            )
        return TranscriptionResult(
            text=response.text,
            language=kwargs.get("language", ""),
        )
```

Write `src/omni/providers/asr/dispatch.py`:

```python
from omni.config import Config
from omni.errors import ConfigError
from omni.providers.asr.faster_whisper import FasterWhisperProvider
from omni.providers.asr.remote import RemoteASRProvider


def get_asr_provider(engine: str, config: Config):
    if engine == "faster-whisper":
        return FasterWhisperProvider(config)
    elif engine == "remote":
        if not config.remote.openai.api_key:
            raise ConfigError("Remote API key not configured")
        return RemoteASRProvider(config)
    else:
        raise ConfigError(f"Unknown ASR engine: {engine}. Available: faster-whisper, remote")
```

- [ ] **Step 5: Create CLI ASR subcommand**

Write `src/omni/cli/asr.py`:

```python
import json
from typing import Optional
import typer
from omni.config import load_config
from omni.providers.asr.dispatch import get_asr_provider

asr_app = typer.Typer()


@asr_app.command()
def asr(
    ctx: typer.Context,
    audio_path: str = typer.Argument(..., help="Path to audio file"),
    engine: str = typer.Option("faster-whisper", "--engine", "-e"),
    lang: Optional[str] = typer.Option(None, "--lang", "-l", help="Language code"),
):
    config = load_config(ctx.obj.get("config_path"))
    provider = get_asr_provider(engine, config)
    kwargs = {}
    if lang:
        kwargs["language"] = lang

    result = provider.transcribe(audio_path, **kwargs)

    if ctx.obj.get("output") == "json":
        typer.echo(json.dumps({"text": result.text, "language": result.language, "segments": result.segments}, ensure_ascii=False))
    else:
        typer.echo(result.text)
```

- [ ] **Step 6: Wire ASR into main app**

Edit `src/omni/main.py`, add after previous imports:

```python
from omni.cli.asr import asr_app
app.add_typer(asr_app, name="asr")
```

- [ ] **Step 7: Run all ASR tests**

```bash
uv run pytest tests/providers/test_asr_faster_whisper.py tests/providers/test_asr_remote.py -v
```

Expected: 3 tests PASS.

- [ ] **Step 8: Commit**

```bash
git add src/omni/providers/asr/ src/omni/cli/asr.py src/omni/main.py tests/providers/test_asr_*.py
git commit -m "feat: ASR capability with faster-whisper and remote providers"
```

---

### Task 9: TTS capability — Kokoro and remote providers

**Files:**
- Create: `src/omni/providers/tts/__init__.py`
- Create: `src/omni/providers/tts/kokoro.py`
- Create: `src/omni/providers/tts/remote.py`
- Create: `src/omni/providers/tts/dispatch.py`
- Create: `src/omni/cli/tts.py`
- Modify: `src/omni/main.py`
- Create: `tests/providers/test_tts_kokoro.py`
- Create: `tests/providers/test_tts_remote.py`

- [ ] **Step 1: Install TTS dependency**

```bash
uv add kokoro
```

- [ ] **Step 2: Write Kokoro provider tests**

Write `tests/providers/test_tts_kokoro.py`:

```python
from unittest.mock import patch, MagicMock
import tempfile
from pathlib import Path
from omni.providers.tts.kokoro import KokoroTTSProvider
from omni.config import Config


def test_kokoro_synthesizes_to_file():
    config = Config.default()
    with patch("omni.providers.tts.kokoro.KPipeline") as MockPipeline:
        mock_pipeline = MagicMock()
        mock_pipeline.generate.return_value = (b"\x00" * 1000, 24000)
        MockPipeline.from_single_speaker_default.return_value = mock_pipeline

        with tempfile.TemporaryDirectory() as tmpdir:
            config.models.cache_dir = tmpdir
            provider = KokoroTTSProvider(config)
            result = provider.synthesize("hello world", voice="af_heart")

            assert Path(result.audio_path).exists()
            assert result.format == "wav"
            assert result.audio_path.endswith(".wav")
```

- [ ] **Step 3: Write remote TTS provider tests**

Write `tests/providers/test_tts_remote.py`:

```python
import tempfile
from unittest.mock import patch
from omni.providers.tts.remote import RemoteTTSProvider
from omni.config import Config


def test_remote_tts_synthesizes_to_file():
    config = Config.default()
    config.remote.openai.api_key = "test"
    provider = RemoteTTSProvider(config)

    with tempfile.TemporaryDirectory() as tmpdir:
        with patch.object(provider._client.audio.speech, "create") as mock_create:
            mock_content = MagicMock()
            mock_content.stream_to_file = lambda f: f.write(b"mock_audio")
            mock_create.return_value = mock_content

            output = f"{tmpdir}/out.mp3"
            result = provider.synthesize("hello", voice="alloy", output=output)

            assert result.audio_path == output
```

- [ ] **Step 4: Implement TTS providers**

Write `src/omni/providers/tts/kokoro.py`:

```python
import tempfile
import wave
from pathlib import Path
from typing import Optional

from omni.config import Config
from omni.providers.base import TTSProvider
from omni.types import AudioResult
from omni.utils.mirror import setup_model_mirror


class KokoroTTSProvider(TTSProvider):
    def __init__(self, config: Config):
        setup_model_mirror(config.models.mirror, config.models.cache_dir)
        cfg = config.engines.tts.kokoro
        self._voice = cfg.get("voice", "af_heart")
        self._pipeline = None

    @property
    def pipeline(self):
        if self._pipeline is None:
            from kokoro import KPipeline
            self._pipeline = KPipeline.from_single_speaker_default()
        return self._pipeline

    def synthesize(self, text: str, voice: Optional[str] = None, output: Optional[str] = None, **kwargs) -> AudioResult:
        v = voice or self._voice
        samples, sample_rate = self.pipeline.generate(text, voice=v)

        if output is None:
            output = tempfile.mktemp(suffix=".wav", prefix="omni_tts_")

        # Kokoro outputs 24kHz mono float32 samples
        import numpy as np
        audio_data = (np.array(samples) * 32767).astype("int16")
        with wave.open(output, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(audio_data.tobytes())

        return AudioResult(audio_path=output, format="wav")
```

Write `src/omni/providers/tts/remote.py`:

```python
from typing import Optional
import tempfile
from pathlib import Path
from openai import OpenAI
from omni.config import Config
from omni.errors import APIError
from omni.providers.base import TTSProvider
from omni.types import AudioResult


class RemoteTTSProvider(TTSProvider):
    def __init__(self, config: Config):
        remote = config.remote.openai
        self._client = OpenAI(base_url=remote.base_url, api_key=remote.api_key)

    def synthesize(self, text: str, voice: Optional[str] = "alloy", output: Optional[str] = None, **kwargs) -> AudioResult:
        model = kwargs.pop("model", "tts-1")
        fmt = kwargs.pop("response_format", "mp3")
        if output is None:
            suffix = f".{fmt}"
            output = tempfile.mktemp(suffix=suffix, prefix="omni_tts_")

        response = self._client.audio.speech.create(
            model=model,
            voice=voice,
            input=text,
            response_format=fmt,
            **kwargs,
        )
        with open(output, "wb") as f:
            response.stream_to_file(f)

        return AudioResult(audio_path=output, format=fmt)
```

Write `src/omni/providers/tts/dispatch.py`:

```python
from omni.config import Config
from omni.errors import ConfigError
from omni.providers.tts.kokoro import KokoroTTSProvider
from omni.providers.tts.remote import RemoteTTSProvider


def get_tts_provider(engine: str, config: Config):
    if engine == "kokoro":
        return KokoroTTSProvider(config)
    elif engine == "remote":
        if not config.remote.openai.api_key:
            raise ConfigError("Remote API key not configured")
        return RemoteTTSProvider(config)
    else:
        raise ConfigError(f"Unknown TTS engine: {engine}. Available: kokoro, remote")
```

Write `src/omni/cli/tts.py`:

```python
import json
from typing import Optional
import typer
from omni.config import load_config
from omni.providers.tts.dispatch import get_tts_provider

tts_app = typer.Typer()


@tts_app.command()
def tts(
    ctx: typer.Context,
    text: str = typer.Argument(..., help="Text to synthesize"),
    engine: str = typer.Option("kokoro", "--engine", "-e"),
    voice: Optional[str] = typer.Option(None, "--voice", "-v", help="Voice name"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="Output file path"),
):
    config = load_config(ctx.obj.get("config_path"))
    provider = get_tts_provider(engine, config)
    kwargs = {}
    if voice:
        kwargs["voice"] = voice
    if output:
        kwargs["output"] = output

    result = provider.synthesize(text, **kwargs)

    if ctx.obj.get("output") == "json":
        typer.echo(json.dumps({"audio_path": result.audio_path, "format": result.format}))
    else:
        typer.echo(f"Saved: {result.audio_path}")
```

- [ ] **Step 5: Wire TTS into main app**

Edit `src/omni/main.py`, add:

```python
from omni.cli.tts import tts_app
app.add_typer(tts_app, name="tts")
```

- [ ] **Step 6: Run TTS tests**

```bash
uv run pytest tests/providers/test_tts_kokoro.py tests/providers/test_tts_remote.py -v
```

Expected: 2 tests PASS.

- [ ] **Step 7: Commit**

```bash
git add src/omni/providers/tts/ src/omni/cli/tts.py src/omni/main.py tests/providers/test_tts_*.py
git commit -m "feat: TTS capability with Kokoro and remote providers"
```

---

### Task 10: Vision capability — Ollama and remote providers

**Files:**
- Create: `src/omni/providers/vision/__init__.py`
- Create: `src/omni/providers/vision/ollama.py`
- Create: `src/omni/providers/vision/remote.py`
- Create: `src/omni/providers/vision/dispatch.py`
- Create: `src/omni/cli/vision.py`
- Modify: `src/omni/main.py`
- Create: `tests/providers/test_vision_ollama.py`
- Create: `tests/providers/test_vision_remote.py`

- [ ] **Step 1: Write vision provider tests**

Write `tests/providers/test_vision_ollama.py`:

```python
import pytest
import httpx
from pathlib import Path
from omni.providers.vision.ollama import OllamaVisionProvider
from omni.config import Config


@pytest.fixture
def vision_provider():
    config = Config.default()
    config.engines.vision.ollama["model"] = "llava"
    return OllamaVisionProvider(config)


def test_vision_analyzes_image(httpx_mock, vision_provider, tmp_path):
    img = tmp_path / "test.jpg"
    img.write_bytes(b"fake_image_data")

    httpx_mock.add_response(
        url="http://localhost:11434/v1/chat/completions",
        method="POST",
        json={
            "choices": [{"message": {"role": "assistant", "content": "This image shows a cat"}}],
            "model": "llava",
        },
    )

    result = vision_provider.analyze(str(img), "what is this?")

    assert "cat" in result.description
    assert result.model == "llava"


def test_vision_sends_base64_image(httpx_mock, vision_provider, tmp_path):
    img = tmp_path / "test.jpg"
    img.write_bytes(b"fake_image_data")

    httpx_mock.add_response(
        url="http://localhost:11434/v1/chat/completions",
        method="POST",
        json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
    )

    vision_provider.analyze(str(img))

    req = httpx_mock.get_request()
    body = httpx.parse_json(req.read())
    user_msg = body["messages"][-1]
    assert isinstance(user_msg["content"], list)
    assert user_msg["content"][0]["type"] == "image_url"
```

Write `tests/providers/test_vision_remote.py`:

```python
import pytest
import httpx
from pathlib import Path
from omni.providers.vision.remote import RemoteVisionProvider
from omni.config import Config


@pytest.fixture
def remote_vision():
    config = Config.default()
    config.remote.openai.api_key = "test-key"
    return RemoteVisionProvider(config)


def test_remote_vision_analyzes_image(httpx_mock, remote_vision, tmp_path):
    img = tmp_path / "test.jpg"
    img.write_bytes(b"fake_image_data")

    httpx_mock.add_response(
        url="https://api.openai.com/v1/chat/completions",
        method="POST",
        json={
            "choices": [{"message": {"role": "assistant", "content": "A beautiful landscape"}}],
            "model": "gpt-4o",
        },
    )

    result = remote_vision.analyze(str(img), "describe this")

    assert "landscape" in result.description
```

- [ ] **Step 2: Implement vision providers**

Write `src/omni/providers/vision/ollama.py`:

```python
import base64
from pathlib import Path
from typing import Optional
from openai import OpenAI
from omni.config import Config
from omni.errors import ServiceUnavailableError
from omni.providers.base import VisionProvider
from omni.types import VisionResult
import httpx


class OllamaVisionProvider(VisionProvider):
    def __init__(self, config: Config):
        cfg = config.engines.vision.ollama
        base_url = cfg.get("base_url", "http://localhost:11434/v1")
        self._model = cfg.get("model", "llava")
        self._client = OpenAI(base_url=base_url, api_key="ollama")

    def analyze(self, image_path: str, prompt: Optional[str] = None, model: Optional[str] = None, **kwargs) -> VisionResult:
        with open(image_path, "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode()

        ext = Path(image_path).suffix.lstrip(".").lower()
        mime_map = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png", "webp": "image/webp"}
        mime_type = mime_map.get(ext, "image/jpeg")

        messages = [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{img_b64}"}},
                {"type": "text", "text": prompt or "Describe this image."},
            ],
        }]

        try:
            response = self._client.chat.completions.create(
                model=model or self._model,
                messages=messages,
                max_tokens=kwargs.pop("max_tokens", 500),
                **kwargs,
            )
        except httpx.ConnectError:
            raise ServiceUnavailableError("Cannot connect to Ollama for vision. Is the service running?")

        return VisionResult(
            description=response.choices[0].message.content or "",
            model=response.model,
            raw_response=response.model_dump(),
        )
```

Write `src/omni/providers/vision/remote.py`:

```python
import base64
from pathlib import Path
from typing import Optional
from openai import OpenAI
from omni.config import Config
from omni.errors import ServiceUnavailableError
from omni.providers.base import VisionProvider
from omni.types import VisionResult
import httpx


class RemoteVisionProvider(VisionProvider):
    def __init__(self, config: Config):
        remote = config.remote.openai
        self._client = OpenAI(base_url=remote.base_url, api_key=remote.api_key)

    def analyze(self, image_path: str, prompt: Optional[str] = None, model: str = "gpt-4o", **kwargs) -> VisionResult:
        with open(image_path, "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode()

        ext = Path(image_path).suffix.lstrip(".").lower()
        mime_map = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png", "webp": "image/webp"}
        mime_type = mime_map.get(ext, "image/jpeg")

        messages = [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{img_b64}"}},
                {"type": "text", "text": prompt or "Describe this image."},
            ],
        }]

        try:
            response = self._client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=kwargs.pop("max_tokens", 500),
                **kwargs,
            )
        except httpx.ConnectError:
            raise ServiceUnavailableError(f"Cannot connect to remote API at {self._client.base_url}")

        return VisionResult(
            description=response.choices[0].message.content or "",
            model=response.model,
            raw_response=response.model_dump(),
        )
```

Write `src/omni/providers/vision/dispatch.py`:

```python
from omni.config import Config
from omni.errors import ConfigError
from omni.providers.vision.ollama import OllamaVisionProvider
from omni.providers.vision.remote import RemoteVisionProvider


def get_vision_provider(engine: str, config: Config):
    if engine == "ollama":
        return OllamaVisionProvider(config)
    elif engine == "remote":
        if not config.remote.openai.api_key:
            raise ConfigError("Remote API key not configured")
        return RemoteVisionProvider(config)
    else:
        raise ConfigError(f"Unknown vision engine: {engine}. Available: ollama, remote")
```

Write `src/omni/cli/vision.py`:

```python
import json
from typing import Optional
import typer
from omni.config import load_config
from omni.providers.vision.dispatch import get_vision_provider

vision_app = typer.Typer()


@vision_app.command()
def vision(
    ctx: typer.Context,
    image_path: str = typer.Argument(..., help="Path to image file"),
    prompt: Optional[str] = typer.Argument(None, help="Question about the image"),
    engine: str = typer.Option("ollama", "--engine", "-e"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Model name override"),
):
    config = load_config(ctx.obj.get("config_path"))
    provider = get_vision_provider(engine, config)
    kwargs = {}
    if model:
        kwargs["model"] = model

    result = provider.analyze(image_path, prompt, **kwargs)

    if ctx.obj.get("output") == "json":
        typer.echo(json.dumps({"description": result.description, "model": result.model}, ensure_ascii=False))
    else:
        typer.echo(result.description)
```

- [ ] **Step 3: Wire vision into main app**

Edit `src/omni/main.py`, add:

```python
from omni.cli.vision import vision_app
app.add_typer(vision_app, name="vision")
```

- [ ] **Step 4: Run vision tests**

```bash
uv run pytest tests/providers/test_vision_ollama.py tests/providers/test_vision_remote.py -v
```

Expected: 3 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/omni/providers/vision/ src/omni/cli/vision.py src/omni/main.py tests/providers/test_vision_*.py
git commit -m "feat: vision capability with Ollama and remote providers"
```

---

### Task 11: Diffusion capability — diffusers and remote providers

**Files:**
- Create: `src/omni/providers/diffusion/__init__.py`
- Create: `src/omni/providers/diffusion/diffusers.py`
- Create: `src/omni/providers/diffusion/remote.py`
- Create: `src/omni/providers/diffusion/dispatch.py`
- Create: `src/omni/cli/image.py`
- Modify: `src/omni/main.py`
- Create: `tests/providers/test_diffusion_diffusers.py`
- Create: `tests/providers/test_diffusion_remote.py`

- [ ] **Step 1: Install diffusion dependency**

```bash
uv add diffusers
```

- [ ] **Step 2: Write diffusers provider tests**

Write `tests/providers/test_diffusion_diffusers.py`:

```python
import tempfile
from unittest.mock import patch, MagicMock
from omni.providers.diffusion.diffusers import DiffusersProvider
from omni.config import Config


def test_diffusers_generates_image():
    config = Config.default()
    with tempfile.TemporaryDirectory() as tmpdir:
        config.models.cache_dir = tmpdir
        with patch("omni.providers.diffusion.diffusers.StableDiffusion3Pipeline") as MockPipeline:
            mock_pipeline = MagicMock()
            mock_image = MagicMock()
            mock_image.save = MagicMock()
            mock_pipeline.return_value = mock_image
            MockPipeline.from_pretrained.return_value = mock_pipeline

            provider = DiffusersProvider(config)
            result = provider.generate("a mountain lake at dawn")

            assert result.image_path.endswith(".png")
```

- [ ] **Step 3: Write remote diffusion tests**

Write `tests/providers/test_diffusion_remote.py`:

```python
import tempfile
from unittest.mock import patch, MagicMock
from omni.providers.diffusion.remote import RemoteDiffusionProvider
from omni.config import Config


def test_remote_diffusion_generates_image():
    config = Config.default()
    config.remote.openai.api_key = "test"
    provider = RemoteDiffusionProvider(config)

    with tempfile.TemporaryDirectory() as tmpdir:
        mock_response = MagicMock()
        mock_image = MagicMock()
        mock_image.b64_json = "iVBORw0KGgo="  # fake base64
        mock_response.data = [mock_image]

        with patch.object(provider._client.images, "generate", return_value=mock_response):
            output = f"{tmpdir}/out.png"
            result = provider.generate("a cat", output=output)
            assert result.image_path == output
```

- [ ] **Step 4: Implement diffusion providers**

Write `src/omni/providers/diffusion/diffusers.py`:

```python
import tempfile
from typing import Optional
from omni.config import Config
from omni.providers.base import DiffusionProvider
from omni.types import ImageResult
from omni.utils.mirror import setup_model_mirror


class DiffusersProvider(DiffusionProvider):
    def __init__(self, config: Config):
        setup_model_mirror(config.models.mirror, config.models.cache_dir)
        cfg = config.engines.diffusion.diffusers
        self._model_name = cfg.get("model", "stabilityai/stable-diffusion-3.5-large")
        self._device = cfg.get("device", "cuda")
        self._pipeline = None

    @property
    def pipeline(self):
        if self._pipeline is None:
            from diffusers import StableDiffusion3Pipeline
            import torch
            self._pipeline = StableDiffusion3Pipeline.from_pretrained(
                self._model_name,
                torch_dtype=torch.float16 if self._device == "cuda" else torch.float32,
            )
            self._pipeline.to(self._device)
        return self._pipeline

    def generate(self, prompt: str, output: Optional[str] = None, **kwargs) -> ImageResult:
        if output is None:
            output = tempfile.mktemp(suffix=".png", prefix="omni_diffusion_")

        seed = kwargs.pop("seed", None)
        if seed is not None:
            import torch
            generator = torch.Generator(device=self._device).manual_seed(seed)
        else:
            generator = None

        result = self.pipeline(
            prompt=prompt,
            generator=generator,
            num_inference_steps=kwargs.pop("num_inference_steps", 28),
            guidance_scale=kwargs.pop("guidance_scale", 7.0),
            **kwargs,
        )
        result.images[0].save(output)

        return ImageResult(
            image_path=output,
            model=self._model_name,
            seed=seed if seed else 0,
        )
```

Write `src/omni/providers/diffusion/remote.py`:

```python
import base64
import tempfile
from typing import Optional
from openai import OpenAI
from omni.config import Config
from omni.providers.base import DiffusionProvider
from omni.types import ImageResult


class RemoteDiffusionProvider(DiffusionProvider):
    def __init__(self, config: Config):
        remote = config.remote.openai
        self._client = OpenAI(base_url=remote.base_url, api_key=remote.api_key)

    def generate(self, prompt: str, output: Optional[str] = None, **kwargs) -> ImageResult:
        model = kwargs.pop("model", "dall-e-3")
        size = kwargs.pop("size", "1024x1024")
        quality = kwargs.pop("quality", "standard")
        n = kwargs.pop("n", 1)

        response = self._client.images.generate(
            model=model,
            prompt=prompt,
            size=size,
            quality=quality,
            n=n,
            response_format="b64_json",
        )

        if output is None:
            suffix = ".png"
            output = tempfile.mktemp(suffix=suffix, prefix="omni_diffusion_")

        img_data = base64.b64decode(response.data[0].b64_json)
        with open(output, "wb") as f:
            f.write(img_data)

        return ImageResult(
            image_path=output,
            model=model,
        )
```

Write `src/omni/providers/diffusion/dispatch.py`:

```python
from omni.config import Config
from omni.errors import ConfigError
from omni.providers.diffusion.diffusers import DiffusersProvider
from omni.providers.diffusion.remote import RemoteDiffusionProvider


def get_diffusion_provider(engine: str, config: Config):
    if engine == "diffusers":
        return DiffusersProvider(config)
    elif engine == "remote":
        if not config.remote.openai.api_key:
            raise ConfigError("Remote API key not configured")
        return RemoteDiffusionProvider(config)
    else:
        raise ConfigError(f"Unknown diffusion engine: {engine}. Available: diffusers, remote")
```

Write `src/omni/cli/image.py`:

```python
import json
from typing import Optional
import typer
from omni.config import load_config
from omni.providers.diffusion.dispatch import get_diffusion_provider

image_app = typer.Typer()


@image_app.command()
def image(
    ctx: typer.Context,
    prompt: str = typer.Argument(..., help="Image generation prompt"),
    engine: str = typer.Option("diffusers", "--engine", "-e"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Model name override"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="Output file path"),
    seed: Optional[int] = typer.Option(None, "--seed", "-s", help="Random seed"),
):
    config = load_config(ctx.obj.get("config_path"))
    provider = get_diffusion_provider(engine, config)
    kwargs = {}
    if model:
        kwargs["model"] = model
    if output:
        kwargs["output"] = output
    if seed is not None:
        kwargs["seed"] = seed

    result = provider.generate(prompt, **kwargs)

    if ctx.obj.get("output") == "json":
        typer.echo(json.dumps({"image_path": result.image_path, "model": result.model, "seed": result.seed}))
    else:
        typer.echo(f"Saved: {result.image_path}")
```

- [ ] **Step 5: Wire image into main app**

Edit `src/omni/main.py`, add:

```python
from omni.cli.image import image_app
app.add_typer(image_app, name="image")
```

- [ ] **Step 6: Run diffusion tests**

```bash
uv run pytest tests/providers/test_diffusion_diffusers.py tests/providers/test_diffusion_remote.py -v
```

Expected: 2 tests PASS.

- [ ] **Step 7: Commit**

```bash
git add src/omni/providers/diffusion/ src/omni/cli/image.py src/omni/main.py tests/providers/test_diffusion_*.py
git commit -m "feat: diffusion capability with diffusers and remote providers"
```

---

### Task 12: Serve command — service lifecycle management

**Files:**
- Create: `src/omni/serve/__init__.py`
- Create: `src/omni/serve/manager.py`
- Create: `src/omni/cli/serve.py`
- Modify: `src/omni/main.py`
- Create: `tests/test_serve.py`

- [ ] **Step 1: Write serve manager tests**

Write `tests/test_serve.py`:

```python
import httpx
from unittest.mock import patch, MagicMock
from omni.serve.manager import ServiceManager, ServiceStatus


def test_service_manager_check_ollama_running(httpx_mock):
    httpx_mock.add_response(url="http://localhost:11434/v1/models", method="GET", json={"data": []})
    manager = ServiceManager()
    status = manager.check("ollama")
    assert status == ServiceStatus.RUNNING


def test_service_manager_check_ollama_stopped(httpx_mock):
    httpx_mock.add_exception(httpx.ConnectError("Connection refused"))
    manager = ServiceManager()
    status = manager.check("ollama")
    assert status == ServiceStatus.STOPPED


def test_service_manager_check_vllm_running(httpx_mock):
    httpx_mock.add_response(url="http://localhost:8000/health", method="GET", status_code=200)
    manager = ServiceManager()
    status = manager.check("vllm")
    assert status == ServiceStatus.RUNNING


def test_service_manager_status_all():
    manager = ServiceManager()
    with patch.object(manager, "check", return_value=ServiceStatus.RUNNING):
        statuses = manager.status_all()
        assert "ollama" in statuses
        assert "vllm" in statuses
        assert "sglang" in statuses
        assert "comfyui" in statuses
        assert all(s == ServiceStatus.RUNNING for s in statuses.values())


def test_service_manager_start_vllm():
    manager = ServiceManager()
    with patch("subprocess.Popen") as mock_popen:
        mock_proc = MagicMock()
        mock_proc.pid = 12345
        mock_popen.return_value = mock_proc

        result = manager.start("vllm", model="Qwen/Qwen3-VL-8B")
        assert result is True
        mock_popen.assert_called_once()
```

- [ ] **Step 2: Implement serve manager**

Write `src/omni/serve/manager.py`:

```python
import enum
import subprocess
import signal
import os
from pathlib import Path
from typing import Optional, Dict
import httpx


class ServiceStatus(enum.Enum):
    RUNNING = "running"
    STOPPED = "stopped"
    UNKNOWN = "unknown"


SERVICE_CONFIG = {
    "ollama": {
        "health_url": "http://localhost:11434/v1/models",
        "health_method": "GET",
        "port": 11434,
        "start_cmd": None,  # managed by systemd
        "systemd_unit": "ollama.service",
    },
    "vllm": {
        "health_url": "http://localhost:8000/health",
        "health_method": "GET",
        "port": 8000,
        "start_cmd": ["python", "-m", "vllm.entrypoints.openai.api_server"],
        "systemd_unit": None,
    },
    "sglang": {
        "health_url": "http://localhost:30000/health",
        "health_method": "GET",
        "port": 30000,
        "start_cmd": ["python", "-m", "sglang.launch_server"],
        "systemd_unit": None,
    },
    "comfyui": {
        "health_url": "http://localhost:8188/",
        "health_method": "GET",
        "port": 8188,
        "start_cmd": ["comfyui"],
        "systemd_unit": None,
    },
}


class ServiceManager:
    def __init__(self):
        self._processes: Dict[str, subprocess.Popen] = {}

    def check(self, service_name: str) -> ServiceStatus:
        cfg = SERVICE_CONFIG.get(service_name)
        if not cfg:
            return ServiceStatus.UNKNOWN

        url = cfg["health_url"]
        method = cfg["health_method"]
        try:
            client = httpx.Client(timeout=3)
            if method == "GET":
                resp = client.get(url)
            else:
                resp = client.post(url)
            return ServiceStatus.RUNNING if resp.status_code < 500 else ServiceStatus.STOPPED
        except httpx.ConnectError:
            return ServiceStatus.STOPPED
        except Exception:
            return ServiceStatus.UNKNOWN

    def start(self, service_name: str, model: Optional[str] = None, host: str = "0.0.0.0") -> bool:
        cfg = SERVICE_CONFIG.get(service_name)
        if not cfg or not cfg["start_cmd"]:
            return False

        if self.check(service_name) == ServiceStatus.RUNNING:
            return True

        cmd = list(cfg["start_cmd"])
        cmd.extend(["--host", host, "--port", str(cfg["port"])])
        if model and service_name in ("vllm", "sglang"):
            cmd.extend(["--model", model])

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            preexec_fn=os.setpgrp,
        )
        self._processes[service_name] = proc
        return True

    def stop(self, service_name: str) -> bool:
        if service_name in self._processes:
            proc = self._processes[service_name]
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            del self._processes[service_name]
            return True
        return False

    def status_all(self) -> Dict[str, ServiceStatus]:
        return {name: self.check(name) for name in SERVICE_CONFIG}
```

- [ ] **Step 3: Create serve CLI**

Write `src/omni/cli/serve.py`:

```python
from typing import Optional
import typer
from omni.serve.manager import ServiceManager

serve_app = typer.Typer()

VALID_SERVICES = ["vllm", "sglang", "comfyui"]


@serve_app.command()
def start(
    service: str = typer.Argument(..., help=f"Service to start: {', '.join(VALID_SERVICES)}"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Model to load on start"),
):
    if service not in VALID_SERVICES:
        typer.echo(f"Error: unknown service '{service}'. Available: {', '.join(VALID_SERVICES)}", err=True)
        raise typer.Exit(1)

    manager = ServiceManager()
    ok = manager.start(service, model=model)
    if ok:
        typer.echo(f"Started {service}")
    else:
        typer.echo(f"Failed to start {service}", err=True)
        raise typer.Exit(1)


@serve_app.command()
def stop(
    service: str = typer.Argument(..., help=f"Service to stop: {', '.join(VALID_SERVICES)}"),
):
    if service not in VALID_SERVICES:
        typer.echo(f"Error: unknown service '{service}'", err=True)
        raise typer.Exit(1)

    manager = ServiceManager()
    ok = manager.stop(service)
    if ok:
        typer.echo(f"Stopped {service}")
    else:
        typer.echo(f"{service} is not managed by this session", err=True)


@serve_app.command()
def status():
    manager = ServiceManager()
    for name, status in manager.status_all().items():
        symbol = "running" if status.value == "running" else "stopped" if status.value == "stopped" else "unknown"
        typer.echo(f"{name}: {symbol}")
```

Write `src/omni/cli/serve.py` top-level command correctly — serve_app already has start/stop/status as subcommands. That's fine.

- [ ] **Step 4: Wire serve into main app**

Edit `src/omni/main.py`, add:

```python
from omni.cli.serve import serve_app
app.add_typer(serve_app, name="serve")
```

- [ ] **Step 5: Run serve tests**

```bash
uv run pytest tests/test_serve.py -v
```

Expected: 5 tests PASS.

- [ ] **Step 6: Commit**

```bash
git add src/omni/serve/ src/omni/cli/serve.py src/omni/main.py tests/test_serve.py
git commit -m "feat: serve command for vllm/sglang/comfyui lifecycle management"
```

---

### Task 13: Config CLI and agent output mode

**Files:**
- Create: `src/omni/cli/config_cmd.py`
- Modify: `src/omni/main.py`
- Create: `tests/cli/test_config_cmd.py`

- [ ] **Step 1: Write config CLI tests**

Write `tests/cli/test_config_cmd.py`:

```python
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
    assert result.exit_code == 1
```

- [ ] **Step 2: Implement config CLI**

Write `src/omni/cli/config_cmd.py`:

```python
import typer
from omni.config import load_config

config_app = typer.Typer()


@config_app.command()
def show(
    ctx: typer.Context,
):
    config = load_config(ctx.obj.get("config_path"))
    import json
    from dataclasses import asdict
    typer.echo(json.dumps(asdict(config), indent=2, default=str))


@config_app.command()
def set(
    key: str = typer.Argument(..., help="Config key path, e.g. llm.default"),
    value: str = typer.Argument(..., help="Value to set"),
):
    import os
    import yaml
    from pathlib import Path

    config_path = Path(os.path.expanduser("~/.config/omni/config.yaml"))
    config_path.parent.mkdir(parents=True, exist_ok=True)

    if config_path.exists():
        with open(config_path) as f:
            data = yaml.safe_load(f) or {}
    else:
        data = {}

    keys = key.split(".")
    current = data
    for k in keys[:-1]:
        if k not in current:
            current[k] = {}
        current = current[k]
    current[keys[-1]] = value

    with open(config_path, "w") as f:
        yaml.dump(data, f, default_flow_style=False)

    typer.echo(f"Set {key} = {value}")
```

- [ ] **Step 3: Wire config into main app**

Edit `src/omni/main.py`, add:

```python
from omni.cli.config_cmd import config_app as cfg_app
app.add_typer(cfg_app, name="config")
```

- [ ] **Step 4: Run config CLI tests**

```bash
uv run pytest tests/cli/test_config_cmd.py -v
```

Expected: 3 tests PASS.

- [ ] **Step 5: Integration smoke test**

```bash
uv run omni --help
uv run omni chat --help
uv run omni asr --help
uv run omni tts --help
uv run omni vision --help
uv run omni image --help
uv run omni serve --help
uv run omni config --help
```

Expected: all subcommands show help text without error.

- [ ] **Step 6: Run full test suite**

```bash
uv run pytest tests/ -v
```

Expected: all tests PASS.

- [ ] **Step 7: Create default config directory**

```bash
mkdir -p ~/.config/omni
cat > ~/.config/omni/config.yaml << 'EOF'
models:
  mirror: https://hf-mirror.com
  cache_dir: ~/.cache/omni/models

engines:
  llm:
    default: ollama
  asr:
    default: faster-whisper
  tts:
    default: kokoro
  vision:
    default: ollama
  diffusion:
    default: diffusers
EOF
```

- [ ] **Step 8: Commit**

```bash
git add src/omni/cli/config_cmd.py src/omni/main.py tests/cli/test_config_cmd.py
git commit -m "feat: config CLI and full integration wiring"
```

---

### Task 14: Final integration verification

- [ ] **Step 1: Real Ollama chat test (if Ollama is running)**

```bash
systemctl --user start ollama 2>/dev/null || ollama serve &
sleep 3
uv run omni chat --engine ollama --model llava "say hello in one word"
```

Expected: a short response from the model.

- [ ] **Step 2: Verify HF_ENDPOINT mirror is set**

```bash
uv run python -c "
from omni.config import Config
from omni.utils.mirror import setup_model_mirror
import os
config = Config.default()
setup_model_mirror(config.models.mirror, config.models.cache_dir)
print('HF_ENDPOINT:', os.environ.get('HF_ENDPOINT'))
print('HF_HOME:', os.environ.get('HF_HOME'))
"
```

Expected: `HF_ENDPOINT=https://hf-mirror.com`, `HF_HOME=~/.cache/omni/models`.

- [ ] **Step 3: Verify agent JSON output mode**

```bash
uv run omni --output json chat --engine ollama "hello" 2>&1
```

Expected: JSON output to stdout (chat response), nothing on stderr.

- [ ] **Step 4: Commit any remaining files**

```bash
git add -A
git commit -m "chore: integration verification and cleanup"
```
