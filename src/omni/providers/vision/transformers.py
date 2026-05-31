from typing import Optional
from omni.config import Config
from omni.providers.base import VisionProvider
from omni.providers.transformers_base import BaseTransformersProvider
from omni.types import VisionResult


class TransformersVisionProvider(BaseTransformersProvider, VisionProvider):
    """Vision via any HuggingFace model supporting image-to-text pipeline."""

    task = "image-text-to-text"

    def __init__(self, config: Config):
        cfg = config.engines.vision.transformers
        super().__init__(
            model_name=cfg.get("model", "Qwen/Qwen3-VL-8B-Instruct"),
            device=cfg.get("device", "cuda"),
            mirror_url=config.models.mirror,
            cache_dir=config.models.cache_dir,
        )

    def analyze(self, image_path: str, prompt: Optional[str] = None, **kwargs) -> VisionResult:
        inputs = self.pipeline(image_path)
        # HF image-to-text pipeline can return different formats
        if isinstance(inputs, list) and len(inputs) > 0:
            text = inputs[0].get("generated_text", str(inputs[0])) if isinstance(inputs[0], dict) else str(inputs[0])
        else:
            text = str(inputs)
        return VisionResult(description=text.strip())
