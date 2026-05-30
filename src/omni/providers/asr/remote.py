from openai import OpenAI
from omni.config import Config
from omni.providers.base import ASRProvider
from omni.types import TranscriptionResult


class RemoteASRProvider(ASRProvider):
    def __init__(self, config: Config):
        remote = config.remote.openai
        self._client = OpenAI(base_url=remote.base_url, api_key=remote.api_key)

    def transcribe(self, audio_path: str, **kwargs) -> TranscriptionResult:
        model = kwargs.pop("model", "whisper-1")
        with open(audio_path, "rb") as f:
            response = self._client.audio.transcriptions.create(
                model=model, file=f, **kwargs)
        return TranscriptionResult(
            text=response.text,
            language=kwargs.get("language", ""),
        )
