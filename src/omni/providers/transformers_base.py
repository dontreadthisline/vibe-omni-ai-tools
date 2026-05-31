from typing import Optional

from omni.utils.mirror import setup_model_mirror


class BaseTransformersProvider:
    """Shared HuggingFace pipeline loader for ASR, TTS, and Vision.

    Subclasses declare:
        task: str  # "automatic-speech-recognition", "text-to-speech", "image-to-text"

    The pipeline is lazily loaded on first access. All providers share the same
    model download path via HF_ENDPOINT mirror and HF_HOME cache dir.
    """

    task: str

    def __init__(self, model_name: str, device: str = "cuda", mirror_url: str = "https://hf-mirror.com", cache_dir: str = "~/.cache/omni/models"):
        setup_model_mirror(mirror_url, cache_dir)
        self._model_name = model_name
        self._device = device
        self._pipeline: Optional[object] = None

    @property
    def pipeline(self):
        if self._pipeline is None:
            from transformers import pipeline as hf_pipeline
            import torch
            device = 0 if self._device == "cuda" else -1
            self._pipeline = hf_pipeline(
                self.task,
                model=self._model_name,
                device=device,
                torch_dtype=torch.float16 if self._device == "cuda" else torch.float32,
            )
        return self._pipeline
