import pytest
import httpx
from omni.providers.llm.remote import RemoteLLMProvider
from omni.types import ChatMessage


@pytest.fixture
def remote_provider():
    return RemoteLLMProvider(
        base_url="https://api.openai.com/v1",
        api_key="test-key",
    )


def test_remote_chat_returns_result(httpx_mock, remote_provider):
    httpx_mock.add_response(
        url="https://api.openai.com/v1/chat/completions",
        method="POST",
        json={
            "choices": [{"message": {"role": "assistant", "content": "Hello!"}}],
            "model": "gpt-4o",
            "usage": {"total_tokens": 30},
        },
    )

    result = remote_provider.chat([ChatMessage(role="user", content="hi")])

    assert result.message.content == "Hello!"
    assert result.model == "gpt-4o"


def test_remote_chat_sends_auth_header(httpx_mock, remote_provider):
    httpx_mock.add_response(
        url="https://api.openai.com/v1/chat/completions",
        method="POST",
        json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
    )

    remote_provider.chat([ChatMessage(role="user", content="hi")])

    req = httpx_mock.get_request()
    assert req.headers["Authorization"] == "Bearer test-key"


def test_remote_api_error_raises(httpx_mock, remote_provider):
    httpx_mock.add_response(
        url="https://api.openai.com/v1/chat/completions",
        method="POST",
        status_code=401,
        json={"error": {"message": "Invalid API key"}},
    )

    from omni.errors import APIError
    with pytest.raises(APIError):
        remote_provider.chat([ChatMessage(role="user", content="hello")])


def test_remote_connect_error_raises_service_error(httpx_mock, remote_provider):
    httpx_mock.add_exception(httpx.ConnectError("timeout"))

    from omni.errors import ServiceUnavailableError
    with pytest.raises(ServiceUnavailableError):
        remote_provider.chat([ChatMessage(role="user", content="hello")])
