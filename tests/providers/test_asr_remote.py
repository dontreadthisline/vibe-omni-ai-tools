from unittest.mock import patch, MagicMock
from omni.providers.asr.remote import RemoteASRProvider
from omni.config import Config
from omni.types import TranscriptionResult


def test_remote_asr_transcribes_audio():
    config = Config.default()
    config.remote.openai.api_key = "test-key"

    with patch("omni.providers.asr.remote.OpenAI") as MockOpenAI:
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.text = "transcribed text"
        mock_client.audio.transcriptions.create.return_value = mock_response
        MockOpenAI.return_value = mock_client

        provider = RemoteASRProvider(config)

        with patch("builtins.open", new_callable=MagicMock):
            result = provider.transcribe("audio.wav")
        assert result.text == "transcribed text"
