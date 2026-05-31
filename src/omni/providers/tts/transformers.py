import tempfile
import wave
from typing import Optional
import numpy as np
from omni.config import Config
from omni.providers.base import TTSProvider
from omni.providers.transformers_base import BaseTransformersProvider
from omni.types import AudioResult


class TransformersTTSProvider(BaseTransformersProvider, TTSProvider):
    """TTS via any HuggingFace model supporting text-to-speech pipeline."""

    task = "text-to-speech"

    def __init__(self, config: Config):
        cfg = config.engines.tts.transformers
        super().__init__(
            model_name=cfg.get("model", "microsoft/speecht5_tts"),
            device=cfg.get("device", "cuda"),
            mirror_url=config.models.mirror,
            cache_dir=config.models.cache_dir,
        )

    def _get_speaker_embeddings(self):
        import torch
        model = self.pipeline.model
        dim = getattr(model.config, "speaker_embedding_dim", 512)
        return torch.randn(1, dim, device=model.device, dtype=model.dtype)

    def synthesize(self, text: str, voice: Optional[str] = None, output: Optional[str] = None, **kwargs) -> AudioResult:
        forward_params = kwargs.pop("forward_params", {})
        if "speaker_embeddings" not in forward_params:
            forward_params["speaker_embeddings"] = self._get_speaker_embeddings()
        result = self.pipeline(text, forward_params=forward_params, **kwargs)
        # HF TTS pipeline returns {"audio": np.ndarray, "sampling_rate": int}
        audio = result["audio"]
        sample_rate = result["sampling_rate"]

        if output is None:
            output = tempfile.mktemp(suffix=".wav", prefix="omni_tts_")

        if isinstance(audio, np.ndarray):
            audio_data = (audio * 32767).astype("int16")
            with wave.open(output, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                wf.writeframes(audio_data.tobytes())
        else:
            with open(output, "wb") as f:
                f.write(audio)

        return AudioResult(audio_path=output, format="wav")
