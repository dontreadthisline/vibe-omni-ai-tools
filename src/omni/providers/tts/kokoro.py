import tempfile
import wave
from typing import Optional
import numpy as np
from omni.config import Config
from omni.providers.base import TTSProvider
from omni.types import AudioResult
from omni.utils.mirror import setup_model_mirror

SAMPLE_RATE = 24000


class KokoroTTSProvider(TTSProvider):
    """Kokoro TTS — 82M params, Apache 2.0, uses KPipeline from kokoro package."""

    def __init__(self, config: Config):
        setup_model_mirror(config.models.mirror, config.models.cache_dir)
        cfg = config.engines.tts.kokoro
        self._voice = cfg.get("voice", "af_heart")
        self._lang = cfg.get("lang", "a")
        self._pipeline = None

    @property
    def pipeline(self):
        if self._pipeline is None:
            from kokoro import KPipeline
            self._pipeline = KPipeline(lang_code=self._lang)
        return self._pipeline

    def synthesize(self, text: str, voice: Optional[str] = None, output: Optional[str] = None, **kwargs) -> AudioResult:
        v = voice or self._voice
        result = next(self.pipeline.generate_from_tokens(text, voice=v, speed=1))
        audio = result.audio

        if audio is None:
            raise RuntimeError("Kokoro returned no audio")

        if output is None:
            output = tempfile.mktemp(suffix=".wav", prefix="omni_tts_")

        audio_np = audio.cpu().numpy()
        audio_data = (audio_np * 32767).astype("int16")
        with wave.open(output, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(audio_data.tobytes())

        return AudioResult(audio_path=output, format="wav")
