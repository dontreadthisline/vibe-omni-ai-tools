from omni.config import Config
from omni.errors import ConfigError
from omni.providers.llm.ollama import OllamaLLMProvider
from omni.providers.llm.remote import RemoteLLMProvider


def get_llm_provider(engine: str, config: Config):
    engines = config.engines.llm
    if engine == "ollama":
        cfg = engines.ollama
        return OllamaLLMProvider(base_url=cfg.get("base_url", "http://localhost:11434/v1"))
    elif engine == "remote":
        remote = config.remote.openai
        if not remote.api_key:
            raise ConfigError("Remote API key not configured. Set OPENAI_API_KEY or configure remote.openai.api_key")
        return RemoteLLMProvider(base_url=remote.base_url, api_key=remote.api_key)
    else:
        raise ConfigError(f"Unknown LLM engine: {engine}. Available: ollama, remote")
