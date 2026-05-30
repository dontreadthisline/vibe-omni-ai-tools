import tempfile
from unittest.mock import patch, MagicMock
from omni.providers.tts.remote import RemoteTTSProvider
from omni.config import Config


def test_remote_tts_synthesizes_to_file():
    config = Config.default()
    config.remote.openai.api_key = "test"

    with patch("omni.providers.tts.remote.OpenAI") as MockOpenAI:
        mock_client = MagicMock()
        mock_content = MagicMock()
        mock_content.stream_to_file = lambda f: f.write(b"mock_audio")
        mock_client.audio.speech.create.return_value = mock_content
        MockOpenAI.return_value = mock_client

        provider = RemoteTTSProvider(config)

        with tempfile.TemporaryDirectory() as tmpdir:
            output = f"{tmpdir}/out.mp3"
            result = provider.synthesize("hello", voice="alloy", output=output)
            assert result.audio_path == output
