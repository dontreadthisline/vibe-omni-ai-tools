import tempfile
from typing import Optional
from omni.config import Config
from omni.providers.base import TTSProvider
from omni.providers.local_service import BaseLocalServiceProvider
from omni.types import AudioResult


class SpeachesTTSProvider(BaseLocalServiceProvider, TTSProvider):
    """Speaches local service — OpenAI-compatible audio speech synthesis."""

    def __init__(self, config: Config):
        cfg = config.engines.tts.speaches
        super().__init__(cfg.get("base_url", "http://localhost:8080/v1"))

    def synthesize(self, text: str, voice: Optional[str] = "alloy", output: Optional[str] = None, **kwargs) -> AudioResult:
        model = kwargs.pop("model", "tts-1")
        fmt = kwargs.pop("response_format", "mp3")
        if output is None:
            output = tempfile.mktemp(suffix=f".{fmt}", prefix="omni_tts_")

        with self._handle_errors():
            response = self.client.audio.speech.create(
                model=model, voice=voice, input=text, response_format=fmt, **kwargs)
        with open(output, "wb") as f:
            response.stream_to_file(f)

        return AudioResult(audio_path=output, format=fmt)
