from typing import Optional
from omni.providers.base import LLMProvider
from omni.providers.local_service import BaseLocalServiceProvider
from omni.types import ChatMessage, ChatResult


class LiteLLMLLMProvider(BaseLocalServiceProvider, LLMProvider):
    """LiteLLM multi-provider gateway on port 4000."""

    def __init__(self, base_url: str = "http://localhost:4000/v1", model: str = "gpt-4o", api_key: str = "sk-test-proxy"):
        super().__init__(base_url, api_key=api_key)
        self.model = model

    def chat(self, messages: list[ChatMessage], model: Optional[str] = None, **kwargs) -> ChatResult:
        payload = [{"role": m.role, "content": m.content} for m in messages]
        with self._handle_errors():
            response = self.client.chat.completions.create(
                model=model or self.model, messages=payload, **kwargs,
            )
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
