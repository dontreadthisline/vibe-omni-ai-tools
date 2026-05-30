import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml


class DotDict(dict):
    """A dict subclass that also supports attribute access."""
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__


@dataclass
class LLMEngineConfig:
    default: str = "ollama"
    ollama: DotDict = field(default_factory=lambda: DotDict({"base_url": "http://localhost:11434/v1"}))
    vllm: DotDict = field(default_factory=lambda: DotDict({"base_url": "http://localhost:8000/v1"}))
    sglang: DotDict = field(default_factory=lambda: DotDict({"base_url": "http://localhost:30000/v1"}))
    litellm: DotDict = field(default_factory=lambda: DotDict({"base_url": "http://localhost:4000/v1"}))


@dataclass
class ASREngineConfig:
    default: str = "faster-whisper"
    faster_whisper: DotDict = field(default_factory=lambda: DotDict({"model": "whisper-large-v3-turbo", "device": "cuda"}))


@dataclass
class TTSEngineConfig:
    default: str = "kokoro"
    kokoro: DotDict = field(default_factory=lambda: DotDict({"voice": "af_heart", "device": "cuda"}))


@dataclass
class VisionEngineConfig:
    default: str = "ollama"
    ollama: DotDict = field(default_factory=lambda: DotDict({"base_url": "http://localhost:11434/v1", "model": "llava"}))


@dataclass
class DiffusionEngineConfig:
    default: str = "diffusers"
    diffusers: DotDict = field(default_factory=lambda: DotDict({"model": "stabilityai/stable-diffusion-3.5-large", "device": "cuda"}))
    comfyui: DotDict = field(default_factory=lambda: DotDict({"base_url": "http://localhost:8188"}))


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


def _resolve_env_vars(value):
    if isinstance(value, str) and value.startswith("${") and value.endswith("}"):
        var_name = value[2:-1]
        return os.environ.get(var_name, "")
    if isinstance(value, dict):
        return {k: _resolve_env_vars(v) for k, v in value.items()}
    return value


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
