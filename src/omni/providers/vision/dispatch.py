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
