from omni.config import Config
from omni.errors import ConfigError
from omni.providers.tts.kokoro import KokoroTTSProvider
from omni.providers.tts.transformers import TransformersTTSProvider
from omni.providers.tts.speaches import SpeachesTTSProvider
from omni.providers.tts.remote import RemoteTTSProvider


ENGINE_MAP = {
    "kokoro": KokoroTTSProvider,
    "transformers": TransformersTTSProvider,
    "speaches": SpeachesTTSProvider,
}


def get_tts_provider(engine: str, config: Config):
    if engine in ENGINE_MAP:
        return ENGINE_MAP[engine](config)
    elif engine == "remote":
        if not config.remote.openai.api_key:
            raise ConfigError("Remote API key not configured")
        return RemoteTTSProvider(config)
    else:
        raise ConfigError(f"Unknown TTS engine: {engine}. Available: {', '.join(_available())}")


def _available():
    return list(ENGINE_MAP.keys()) + ["remote"]
