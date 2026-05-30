import tempfile
from typing import Optional
from openai import OpenAI
from omni.config import Config
from omni.providers.base import TTSProvider
from omni.types import AudioResult


class RemoteTTSProvider(TTSProvider):
    def __init__(self, config: Config):
        remote = config.remote.openai
        self._client = OpenAI(base_url=remote.base_url, api_key=remote.api_key)

    def synthesize(self, text: str, voice: Optional[str] = "alloy", output: Optional[str] = None, **kwargs) -> AudioResult:
        model = kwargs.pop("model", "tts-1")
        fmt = kwargs.pop("response_format", "mp3")
        if output is None:
            output = tempfile.mktemp(suffix=f".{fmt}", prefix="omni_tts_")

        response = self._client.audio.speech.create(
            model=model, voice=voice, input=text, response_format=fmt, **kwargs)
        with open(output, "wb") as f:
            response.stream_to_file(f)

        return AudioResult(audio_path=output, format=fmt)
