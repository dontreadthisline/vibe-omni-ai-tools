from omni.config import Config
from omni.errors import ConfigError
from omni.providers.vision.ollama import OllamaVisionProvider
from omni.providers.vision.vllm import VLLMVisionProvider
from omni.providers.vision.sglang import SGLangVisionProvider
from omni.providers.vision.transformers import TransformersVisionProvider
from omni.providers.vision.remote import RemoteVisionProvider


ENGINE_MAP = {
    "ollama": OllamaVisionProvider,
    "vllm": VLLMVisionProvider,
    "sglang": SGLangVisionProvider,
    "transformers": TransformersVisionProvider,
}


def get_vision_provider(engine: str, config: Config):
    if engine in ENGINE_MAP:
        return ENGINE_MAP[engine](config)
    elif engine == "remote":
        if not config.remote.openai.api_key:
            raise ConfigError("Remote API key not configured")
        return RemoteVisionProvider(config)
    else:
        raise ConfigError(f"Unknown vision engine: {engine}. Available: {', '.join(_available())}")


def _available():
    return list(ENGINE_MAP.keys()) + ["remote"]
