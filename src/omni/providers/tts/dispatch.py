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
