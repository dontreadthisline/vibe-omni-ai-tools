import tempfile
from unittest.mock import patch, MagicMock
from omni.providers.diffusion.diffusers import DiffusersProvider
from omni.config import Config


def test_diffusers_generates_image():
    config = Config.default()
    with tempfile.TemporaryDirectory() as tmpdir:
        config.models.cache_dir = tmpdir
        with patch("diffusers.StableDiffusion3Pipeline") as MockPipeline:
            mock_pipeline = MagicMock()
            mock_image = MagicMock()
            mock_image.save = MagicMock()
            mock_pipeline.return_value = mock_image
            MockPipeline.from_pretrained.return_value = mock_pipeline

            provider = DiffusersProvider(config)
            result = provider.generate("a mountain lake at dawn")
            assert result.image_path.endswith(".png")
