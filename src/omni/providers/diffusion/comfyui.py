import json
import time
import tempfile
import uuid
from typing import Optional
import httpx
from omni.config import Config
from omni.errors import ServiceUnavailableError
from omni.providers.base import DiffusionProvider
from omni.types import ImageResult


class ComfyUIProvider(DiffusionProvider):
    """ComfyUI local service for diffusion image generation.

    Uses ComfyUI's JSON API: submits a prompt workflow, polls for completion,
    downloads the output image.
    """

    def __init__(self, config: Config):
        cfg = config.engines.diffusion.comfyui
        self._base_url = cfg.get("base_url", "http://localhost:8188").rstrip("/")
        self._client_id = str(uuid.uuid4())

    def generate(self, prompt: str, output: Optional[str] = None, **kwargs) -> ImageResult:
        workflow = _build_txt2img_workflow(prompt, **kwargs)
        prompt_id = self._queue_prompt(workflow)
        filenames = self._wait_for_result(prompt_id)
        if output is None:
            output = tempfile.mktemp(suffix=".png", prefix="omni_comfy_")

        self._download_output(filenames[0], output)
        return ImageResult(image_path=output, model=kwargs.get("model", "comfyui"))

    def _queue_prompt(self, workflow: dict) -> str:
        try:
            resp = httpx.post(
                f"{self._base_url}/prompt",
                json={"prompt": workflow, "client_id": self._client_id},
                timeout=30,
            )
            resp.raise_for_status()
        except (httpx.ConnectError, httpx.TimeoutException):
            raise ServiceUnavailableError(
                f"Cannot connect to ComfyUI at {self._base_url}. Is it running?"
            )
        return resp.json()["prompt_id"]

    def _wait_for_result(self, prompt_id: str, timeout: int = 120) -> list[str]:
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                resp = httpx.get(f"{self._base_url}/history/{prompt_id}", timeout=10)
                resp.raise_for_status()
                history = resp.json()
                if prompt_id in history:
                    outputs = history[prompt_id]["outputs"]
                    filenames = []
                    for node_id, node_output in outputs.items():
                        for img in node_output.get("images", []):
                            filenames.append(img["filename"])
                    if filenames:
                        return filenames
            except (httpx.ConnectError, httpx.TimeoutException):
                pass
            time.sleep(1)
        raise ServiceUnavailableError(f"ComfyUI generation timed out after {timeout}s")

    def _download_output(self, filename: str, output_path: str):
        params = {"filename": filename, "subfolder": "", "type": "output"}
        resp = httpx.get(f"{self._base_url}/view", params=params, timeout=30)
        resp.raise_for_status()
        with open(output_path, "wb") as f:
            f.write(resp.content)


def _build_txt2img_workflow(prompt: str, negative: str = "", width: int = 1024, height: int = 1024, steps: int = 20, cfg: float = 7.0, seed: int = -1, model: str = "", **kwargs) -> dict:
    """Build a minimal text-to-image workflow for ComfyUI.

    Defaults to a standard SDXL/SD3 workflow with CLIPTextEncode -> KSampler -> VAEDecode.
    Users with custom workflows should use the ComfyUI web UI to export their workflow JSON
    and pass it via kwargs.
    """
    if "workflow" in kwargs:
        return kwargs["workflow"]

    if seed == -1:
        import random
        seed = random.randint(0, 2**32 - 1)

    return {
        "3": {
            "inputs": {"seed": seed, "steps": steps, "cfg": cfg, "sampler_name": "euler",
                       "scheduler": "normal", "denoise": 1.0,
                       "model": ["4", 0], "positive": ["6", 0], "negative": ["7", 0],
                       "latent_image": ["5", 0]},
            "class_type": "KSampler",
        },
        "4": {
            "inputs": {"ckpt_name": model or "sd_xl_base_1.0.safetensors"},
            "class_type": "CheckpointLoaderSimple",
        },
        "5": {
            "inputs": {"width": width, "height": height, "batch_size": 1},
            "class_type": "EmptyLatentImage",
        },
        "6": {
            "inputs": {"text": prompt, "clip": ["4", 1]},
            "class_type": "CLIPTextEncode",
        },
        "7": {
            "inputs": {"text": negative, "clip": ["4", 1]},
            "class_type": "CLIPTextEncode",
        },
        "8": {
            "inputs": {"samples": ["3", 0], "vae": ["4", 2]},
            "class_type": "VAEDecode",
        },
        "9": {
            "inputs": {"filename_prefix": "omni_comfy", "images": ["8", 0]},
            "class_type": "SaveImage",
        },
    }
