from typer.testing import CliRunner
from omni.main import app
from omni.types import ChatMessage, ChatResult

runner = CliRunner()


def test_chat_command_exists():
    result = runner.invoke(app, ["chat", "--help"])
    assert result.exit_code == 0
    assert "chat" in result.stdout.lower()


def test_chat_sends_message(monkeypatch):
    mock_result = ChatResult(
        message=ChatMessage(role="assistant", content="mocked response"),
        model="test-model",
    )

    def mock_chat(self, messages, **kwargs):
        return mock_result

    monkeypatch.setattr("omni.providers.llm.ollama.OllamaLLMProvider.chat", mock_chat)

    result = runner.invoke(app, ["chat", "--engine", "ollama", "hello world"])
    assert result.exit_code == 0
    assert "mocked response" in result.stdout


def test_chat_json_output(monkeypatch):
    mock_result = ChatResult(
        message=ChatMessage(role="assistant", content="json response"),
        model="test-model",
    )

    def mock_chat(self, messages, **kwargs):
        return mock_result

    monkeypatch.setattr("omni.providers.llm.ollama.OllamaLLMProvider.chat", mock_chat)

    result = runner.invoke(app, ["--output", "json", "chat", "--engine", "ollama", "hello"])
    assert result.exit_code == 0
    assert "json response" in result.stdout
