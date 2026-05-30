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
