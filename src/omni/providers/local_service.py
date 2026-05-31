from typing import Optional
import httpx
from openai import APIError, APIConnectionError, OpenAI
from omni.errors import APIError as OmniAPIError, ServiceUnavailableError


class BaseLocalServiceProvider:
    """Shared base for local services speaking OpenAI-compatible protocol.

    Ollama, vLLM, SGLang, LiteLLM, Speaches all share:
    - OpenAI client pointed at localhost
    - trust_env=False (no proxy for local traffic)
    - Common error translation (ConnectError -> ServiceUnavailableError)
    """

    def __init__(self, base_url: str, api_key: str = "not-needed"):
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._client: Optional[OpenAI] = None

    @property
    def client(self) -> OpenAI:
        if self._client is None:
            self._client = OpenAI(
                base_url=self._base_url,
                api_key=self._api_key,
                max_retries=0,
                http_client=httpx.Client(trust_env=False),
            )
        return self._client

    def _handle_errors(self):
        """Translate connection/API errors to Omni error types.

        Usage:
            with self._handle_errors():
                response = self.client.chat.completions.create(...)
        """
        return _ErrorHandler(self._base_url)


class _ErrorHandler:
    def __init__(self, base_url: str):
        self._base_url = base_url

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is None:
            return False
        if issubclass(exc_type, (httpx.ConnectError, APIConnectionError)):
            raise ServiceUnavailableError(
                f"Cannot connect to service at {self._base_url}. Is it running?"
            ) from exc_val
        if issubclass(exc_type, APIError):
            raise OmniAPIError(str(exc_val)) from exc_val
        return False
