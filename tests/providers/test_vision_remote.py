import pytest
from pathlib import Path
from omni.providers.vision.remote import RemoteVisionProvider
from omni.config import Config


@pytest.fixture
def remote_vision():
    config = Config.default()
    config.remote.openai.api_key = "test-key"
    return RemoteVisionProvider(config)


def test_remote_vision_analyzes_image(httpx_mock, remote_vision, tmp_path):
    img = tmp_path / "test.jpg"
    img.write_bytes(b"fake_image_data")

    httpx_mock.add_response(
        url="https://api.openai.com/v1/chat/completions",
        method="POST",
        json={
            "choices": [{"message": {"role": "assistant", "content": "A beautiful landscape"}}],
            "model": "gpt-4o",
        },
    )

    result = remote_vision.analyze(str(img), "describe this")
    assert "landscape" in result.description
