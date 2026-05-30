import json

import pytest
from pathlib import Path
from omni.providers.vision.ollama import OllamaVisionProvider
from omni.config import Config


@pytest.fixture
def vision_provider():
    config = Config.default()
    config.engines.vision.ollama["model"] = "llava"
    return OllamaVisionProvider(config)


def test_vision_analyzes_image(httpx_mock, vision_provider, tmp_path):
    img = tmp_path / "test.jpg"
    img.write_bytes(b"fake_image_data")

    httpx_mock.add_response(
        url="http://localhost:11434/v1/chat/completions",
        method="POST",
        json={
            "choices": [{"message": {"role": "assistant", "content": "This image shows a cat"}}],
            "model": "llava",
        },
    )

    result = vision_provider.analyze(str(img), "what is this?")
    assert "cat" in result.description
    assert result.model == "llava"


def test_vision_sends_base64_image(httpx_mock, vision_provider, tmp_path):
    img = tmp_path / "test.jpg"
    img.write_bytes(b"fake_image_data")

    httpx_mock.add_response(
        url="http://localhost:11434/v1/chat/completions",
        method="POST",
        json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
    )

    vision_provider.analyze(str(img))
    req = httpx_mock.get_request()
    body = json.loads(req.read())
    user_msg = body["messages"][-1]
    assert isinstance(user_msg["content"], list)
    assert user_msg["content"][0]["type"] == "image_url"
