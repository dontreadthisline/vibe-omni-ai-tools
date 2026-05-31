import tempfile
from typing import Optional
from omni.config import Config
from omni.providers.base import DiffusionProvider
from omni.types import ImageResult
from omni.utils.mirror import setup_model_mirror


class DiffusersProvider(DiffusionProvider):
    def __init__(self, config: Config):
        setup_model_mirror(config.models.mirror, config.models.cache_dir)
        cfg = config.engines.diffusion.diffusers
        self._model_name = cfg.get("model", "stabilityai/stable-diffusion-3.5-large")
        self._device = cfg.get("device", "cuda")
        self._pipeline = None

    @property
    def pipeline(self):
        if self._pipeline is None:
            from diffusers import AutoPipelineForText2Image
            import torch
            self._pipeline = AutoPipelineForText2Image.from_pretrained(
                self._model_name,
                torch_dtype=torch.float16 if self._device == "cuda" else torch.float32,
            )
            self._pipeline.to(self._device)
        return self._pipeline

    def generate(self, prompt: str, output: Optional[str] = None, **kwargs) -> ImageResult:
        if output is None:
            output = tempfile.mktemp(suffix=".png", prefix="omni_diffusion_")

        seed = kwargs.pop("seed", None)
        generator = None
        if seed is not None:
            import torch
            generator = torch.Generator(device=self._device).manual_seed(seed)

        result = self.pipeline(
            prompt=prompt,
            generator=generator,
            num_inference_steps=kwargs.pop("num_inference_steps", 28),
            guidance_scale=kwargs.pop("guidance_scale", 7.0),
            **kwargs,
        )
        result.images[0].save(output)

        return ImageResult(
            image_path=output,
            model=self._model_name,
            seed=seed if seed else 0,
        )
