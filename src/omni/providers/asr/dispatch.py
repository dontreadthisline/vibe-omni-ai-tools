from omni.config import Config
from omni.errors import ConfigError
from omni.providers.asr.faster_whisper import FasterWhisperProvider
from omni.providers.asr.transformers import TransformersASRProvider
from omni.providers.asr.speaches import SpeachesASRProvider
from omni.providers.asr.remote import RemoteASRProvider


ENGINE_MAP = {
    "faster-whisper": FasterWhisperProvider,
    "transformers": TransformersASRProvider,
    "speaches": SpeachesASRProvider,
}


def get_asr_provider(engine: str, config: Config):
    if engine in ENGINE_MAP:
        return ENGINE_MAP[engine](config)
    elif engine == "remote":
        if not config.remote.openai.api_key:
            raise ConfigError("Remote API key not configured")
        return RemoteASRProvider(config)
    else:
        raise ConfigError(f"Unknown ASR engine: {engine}. Available: {', '.join(_available())}")


def _available():
    return list(ENGINE_MAP.keys()) + ["remote"]
