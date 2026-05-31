from omni.config import Config
from omni.providers.base import ASRProvider
from omni.providers.transformers_base import BaseTransformersProvider
from omni.types import TranscriptionResult


class TransformersASRProvider(BaseTransformersProvider, ASRProvider):
    """ASR via any HuggingFace model supporting automatic-speech-recognition pipeline."""

    task = "automatic-speech-recognition"

    def __init__(self, config: Config):
        cfg = config.engines.asr.transformers
        super().__init__(
            model_name=cfg.get("model", "openai/whisper-large-v3"),
            device=cfg.get("device", "cuda"),
            mirror_url=config.models.mirror,
            cache_dir=config.models.cache_dir,
        )

    def transcribe(self, audio_path: str, **kwargs) -> TranscriptionResult:
        result = self.pipeline(audio_path, **kwargs)
        return TranscriptionResult(text=result["text"].strip())
