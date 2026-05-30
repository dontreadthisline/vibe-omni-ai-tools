from unittest.mock import patch, MagicMock
from omni.providers.asr.faster_whisper import FasterWhisperProvider
from omni.config import Config


def test_faster_whisper_returns_transcription():
    config = Config.default()
    with patch("omni.providers.asr.faster_whisper.WhisperModel") as MockModel:
        mock_instance = MagicMock()
        mock_segments = [MagicMock(text="hello world")]
        mock_info = MagicMock()
        mock_info.language = "en"
        mock_instance.transcribe.return_value = (mock_segments, mock_info)
        MockModel.return_value = mock_instance

        provider = FasterWhisperProvider(config)
        result = provider.transcribe("test.wav")

        assert result.text == "hello world"
        assert result.language == "en"


def test_faster_whisper_with_custom_model():
    config = Config.default()
    config.engines.asr.faster_whisper["model"] = "distil-whisper"
    with patch("omni.providers.asr.faster_whisper.WhisperModel") as MockModel:
        mock_instance = MagicMock()
        mock_segments = [MagicMock(text="test")]
        mock_info = MagicMock()
        mock_info.language = "en"
        mock_instance.transcribe.return_value = (mock_segments, mock_info)
        MockModel.return_value = mock_instance

        provider = FasterWhisperProvider(config)
        provider.transcribe("test.wav")

        MockModel.assert_called_once()
        call_args = MockModel.call_args[0]
        assert "distil-whisper" in call_args[0]
