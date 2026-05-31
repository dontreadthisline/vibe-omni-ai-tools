import base64
from pathlib import Path
from typing import Optional
from omni.config import Config
from omni.providers.base import VisionProvider
from omni.providers.local_service import BaseLocalServiceProvider
from omni.types import VisionResult


class OllamaVisionProvider(BaseLocalServiceProvider, VisionProvider):
    """Ollama vision via multimodal chat completions on port 11434."""

    def __init__(self, config: Config):
        cfg = config.engines.vision.ollama
        super().__init__(cfg.get("base_url", "http://localhost:11434/v1"))
        self._model = cfg.get("model", "llava")

    def analyze(self, image_path: str, prompt: Optional[str] = None, model: Optional[str] = None, **kwargs) -> VisionResult:
        img_b64, mime_type = _encode_image(image_path)
        messages = [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{img_b64}"}},
                {"type": "text", "text": prompt or "Describe this image."},
            ],
        }]
        with self._handle_errors():
            response = self.client.chat.completions.create(
                model=model or self._model, messages=messages,
                max_tokens=kwargs.pop("max_tokens", 500), **kwargs,
            )
        return VisionResult(
            description=response.choices[0].message.content or "",
            model=response.model,
            raw_response=response.model_dump(),
        )


def _encode_image(image_path: str) -> tuple[str, str]:
    with open(image_path, "rb") as f:
        img_b64 = base64.b64encode(f.read()).decode()
    ext = Path(image_path).suffix.lstrip(".").lower()
    mime_map = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png", "webp": "image/webp"}
    return img_b64, mime_map.get(ext, "image/jpeg")
