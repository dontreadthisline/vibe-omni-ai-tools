from omni.config import Config
from omni.providers.base import ASRProvider
from omni.providers.local_service import BaseLocalServiceProvider
from omni.types import TranscriptionResult


class SpeachesASRProvider(BaseLocalServiceProvider, ASRProvider):
    """Speaches local service — OpenAI-compatible audio transcriptions."""

    def __init__(self, config: Config):
        cfg = config.engines.asr.speaches
        super().__init__(cfg.get("base_url", "http://localhost:8080/v1"))

    def transcribe(self, audio_path: str, **kwargs) -> TranscriptionResult:
        model = kwargs.pop("model", "whisper-1")
        with open(audio_path, "rb") as f:
            with self._handle_errors():
                response = self.client.audio.transcriptions.create(
                    model=model, file=f, **kwargs)
        return TranscriptionResult(
            text=response.text,
            language=kwargs.get("language", ""),
        )
