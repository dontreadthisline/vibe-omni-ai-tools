import tempfile
from unittest.mock import patch, MagicMock
from omni.providers.diffusion.remote import RemoteDiffusionProvider
from omni.config import Config


def test_remote_diffusion_generates_image():
    config = Config.default()
    config.remote.openai.api_key = "test"
    provider = RemoteDiffusionProvider(config)

    with tempfile.TemporaryDirectory() as tmpdir:
        mock_response = MagicMock()
        mock_image_data = MagicMock()
        mock_image_data.b64_json = "iVBORw0KGgo="
        mock_response.data = [mock_image_data]

        with patch.object(provider._client.images, "generate", return_value=mock_response):
            output = f"{tmpdir}/out.png"
            result = provider.generate("a cat", output=output)
            assert result.image_path == output
