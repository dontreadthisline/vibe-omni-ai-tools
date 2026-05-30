import tempfile
import wave
from pathlib import Path
from typing import Optional
from omni.config import Config
from omni.providers.base import TTSProvider
from omni.types import AudioResult
from omni.utils.mirror import setup_model_mirror


class KokoroTTSProvider(TTSProvider):
    def __init__(self, config: Config):
        setup_model_mirror(config.models.mirror, config.models.cache_dir)
        cfg = config.engines.tts.kokoro
        self._voice = cfg.get("voice", "af_heart")
        self._pipeline = None

    @property
    def pipeline(self):
        if self._pipeline is None:
            from kokoro import KPipeline
            self._pipeline = KPipeline.from_single_speaker_default()
        return self._pipeline

    def synthesize(self, text: str, voice: Optional[str] = None, output: Optional[str] = None, **kwargs) -> AudioResult:
        v = voice or self._voice
        samples, sample_rate = self.pipeline.generate(text, voice=v)

        if output is None:
            output = tempfile.mktemp(suffix=".wav", prefix="omni_tts_")

        import numpy as np
        audio_data = (np.array(samples) * 32767).astype("int16")
        with wave.open(output, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(audio_data.tobytes())

        return AudioResult(audio_path=output, format="wav")
