from omni.config import Config
from omni.errors import ConfigError
from omni.providers.diffusion.diffusers import DiffusersProvider
from omni.providers.diffusion.comfyui import ComfyUIProvider
from omni.providers.diffusion.remote import RemoteDiffusionProvider


ENGINE_MAP = {
    "diffusers": DiffusersProvider,
    "comfyui": ComfyUIProvider,
}


def get_diffusion_provider(engine: str, config: Config):
    if engine in ENGINE_MAP:
        return ENGINE_MAP[engine](config)
    elif engine == "remote":
        if not config.remote.openai.api_key:
            raise ConfigError("Remote API key not configured")
        return RemoteDiffusionProvider(config)
    else:
        raise ConfigError(f"Unknown diffusion engine: {engine}. Available: {', '.join(_available())}")


def _available():
    return list(ENGINE_MAP.keys()) + ["remote"]
