from typing import Optional
from faster_whisper import WhisperModel
from omni.config import Config
from omni.providers.base import ASRProvider
from omni.types import TranscriptionResult
from omni.utils.mirror import setup_model_mirror


class FasterWhisperProvider(ASRProvider):
    def __init__(self, config: Config):
        setup_model_mirror(config.models.mirror, config.models.cache_dir)
        cfg = config.engines.asr.faster_whisper
        self._model_name = cfg.get("model", "whisper-large-v3-turbo")
        self._device = cfg.get("device", "cuda")
        self._compute_type = cfg.get("compute_type", "int8_float16")
        self._model: Optional[WhisperModel] = None

    @property
    def model(self) -> WhisperModel:
        if self._model is None:
            self._model = WhisperModel(
                self._model_name,
                device=self._device,
                compute_type=self._compute_type,
            )
        return self._model

    def transcribe(self, audio_path: str, **kwargs) -> TranscriptionResult:
        segments, info = self.model.transcribe(audio_path, **kwargs)
        text = " ".join(seg.text for seg in segments)
        return TranscriptionResult(
            text=text.strip(),
            language=info.language,
            segments=[{
                "start": seg.start,
                "end": seg.end,
                "text": seg.text,
            } for seg in segments],
        )
