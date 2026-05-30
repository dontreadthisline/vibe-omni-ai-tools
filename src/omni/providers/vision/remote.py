import base64
from pathlib import Path
from typing import Optional
from openai import OpenAI
import httpx
from omni.config import Config
from omni.errors import ServiceUnavailableError
from omni.providers.base import VisionProvider
from omni.types import VisionResult


class RemoteVisionProvider(VisionProvider):
    def __init__(self, config: Config):
        remote = config.remote.openai
        self._client = OpenAI(base_url=remote.base_url, api_key=remote.api_key)

    def analyze(self, image_path: str, prompt: Optional[str] = None, model: str = "gpt-4o", **kwargs) -> VisionResult:
        with open(image_path, "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode()

        ext = Path(image_path).suffix.lstrip(".").lower()
        mime_map = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png", "webp": "image/webp"}
        mime_type = mime_map.get(ext, "image/jpeg")

        messages = [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{img_b64}"}},
                {"type": "text", "text": prompt or "Describe this image."},
            ],
        }]

        try:
            response = self._client.chat.completions.create(
                model=model, messages=messages, max_tokens=kwargs.pop("max_tokens", 500), **kwargs)
        except httpx.ConnectError:
            raise ServiceUnavailableError(f"Cannot connect to remote API at {self._client.base_url}")

        return VisionResult(
            description=response.choices[0].message.content or "",
            model=response.model,
            raw_response=response.model_dump(),
        )
