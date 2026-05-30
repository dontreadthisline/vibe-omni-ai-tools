import base64
import tempfile
from typing import Optional
from openai import OpenAI
from omni.config import Config
from omni.providers.base import DiffusionProvider
from omni.types import ImageResult


class RemoteDiffusionProvider(DiffusionProvider):
    def __init__(self, config: Config):
        remote = config.remote.openai
        self._client = OpenAI(base_url=remote.base_url, api_key=remote.api_key)

    def generate(self, prompt: str, output: Optional[str] = None, **kwargs) -> ImageResult:
        model = kwargs.pop("model", "dall-e-3")
        size = kwargs.pop("size", "1024x1024")
        quality = kwargs.pop("quality", "standard")
        n = kwargs.pop("n", 1)

        response = self._client.images.generate(
            model=model, prompt=prompt, size=size, quality=quality, n=n,
            response_format="b64_json",
        )

        if output is None:
            output = tempfile.mktemp(suffix=".png", prefix="omni_diffusion_")

        img_data = base64.b64decode(response.data[0].b64_json)
        with open(output, "wb") as f:
            f.write(img_data)

        return ImageResult(image_path=output, model=model)
