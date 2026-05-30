from unittest.mock import patch, MagicMock, PropertyMock
import tempfile
from pathlib import Path
from omni.providers.tts.kokoro import KokoroTTSProvider
from omni.config import Config


def test_kokoro_synthesizes_to_file():
    config = Config.default()
    with tempfile.TemporaryDirectory() as tmpdir:
        config.models.cache_dir = tmpdir
        provider = KokoroTTSProvider(config)

        mock_pipeline = MagicMock()
        mock_pipeline.generate.return_value = ([0.0] * 1000, 24000)

        with patch.object(provider.__class__, "pipeline", new_callable=PropertyMock) as mock_prop:
            mock_prop.return_value = mock_pipeline
            result = provider.synthesize("hello world", voice="af_heart")

        assert Path(result.audio_path).exists()
        assert result.format == "wav"
        assert result.audio_path.endswith(".wav")
