from typing import Optional
import httpx
from openai import APIError, APIConnectionError, OpenAI
from omni.errors import APIError as OmniAPIError, ServiceUnavailableError
from omni.providers.base import LLMProvider
from omni.types import ChatMessage, ChatResult


class RemoteLLMProvider(LLMProvider):
    def __init__(self, base_url: str = "https://api.openai.com/v1", api_key: str = ""):
        self.base_url = base_url
        self.api_key = api_key
        self._client = OpenAI(base_url=base_url, api_key=api_key, max_retries=0, http_client=httpx.Client(trust_env=False))

    def chat(self, messages: list[ChatMessage], model: str = "gpt-4o", **kwargs) -> ChatResult:
        payload = [{"role": m.role, "content": m.content} for m in messages]
        try:
            response = self._client.chat.completions.create(
                model=model,
                messages=payload,
                **kwargs,
            )
        except (httpx.ConnectError, APIConnectionError):
            raise ServiceUnavailableError(
                f"Cannot connect to remote API at {self.base_url}"
            )
        except APIError as e:
            raise OmniAPIError(str(e))

        choice = response.choices[0]
        return ChatResult(
            message=ChatMessage(role=choice.message.role, content=choice.message.content or ""),
            model=response.model,
            usage={
                "prompt_tokens": response.usage.prompt_tokens if response.usage else 0,
                "completion_tokens": response.usage.completion_tokens if response.usage else 0,
            },
            raw_response=response.model_dump(),
        )
