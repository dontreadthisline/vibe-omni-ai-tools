import json
import pytest
import httpx
from omni.providers.llm.ollama import OllamaLLMProvider
from omni.types import ChatMessage


@pytest.fixture
def ollama_provider():
    return OllamaLLMProvider(base_url="http://localhost:11434/v1")


def test_ollama_chat_returns_result(httpx_mock, ollama_provider):
    httpx_mock.add_response(
        url="http://localhost:11434/v1/chat/completions",
        method="POST",
        json={
            "choices": [{"message": {"role": "assistant", "content": "Quantum computing is..."}}],
            "model": "llama3",
            "usage": {"total_tokens": 50},
        },
    )

    result = ollama_provider.chat([ChatMessage(role="user", content="What is quantum computing?")])

    assert result.message.role == "assistant"
    assert "Quantum" in result.message.content
    assert result.model == "llama3"


def test_ollama_chat_sends_correct_payload(httpx_mock, ollama_provider):
    httpx_mock.add_response(
        url="http://localhost:11434/v1/chat/completions",
        method="POST",
        json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
    )

    ollama_provider.chat(
        [ChatMessage(role="system", content="You are helpful."), ChatMessage(role="user", content="hi")],
        model="llava",
        temperature=0.7,
    )

    req = httpx_mock.get_request()
    body = json.loads(req.read())
    assert len(body["messages"]) == 2
    assert body["messages"][0]["role"] == "system"
    assert body["model"] == "llava"
    assert body["temperature"] == 0.7


def test_ollama_unavailable_raises_service_error(httpx_mock, ollama_provider):
    httpx_mock.add_exception(httpx.ConnectError("Connection refused"))

    from omni.errors import ServiceUnavailableError
    with pytest.raises(ServiceUnavailableError):
        ollama_provider.chat([ChatMessage(role="user", content="hello")])
