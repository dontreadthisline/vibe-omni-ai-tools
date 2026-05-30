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
