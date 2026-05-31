from omni.config import Config
from omni.errors import ConfigError
from omni.providers.llm.ollama import OllamaLLMProvider
from omni.providers.llm.vllm import VLLMLLMProvider
from omni.providers.llm.sglang import SGLangLLMProvider
from omni.providers.llm.litellm import LiteLLMLLMProvider
from omni.providers.llm.remote import RemoteLLMProvider


ENGINE_MAP = {
    "ollama": OllamaLLMProvider,
    "vllm": VLLMLLMProvider,
    "sglang": SGLangLLMProvider,
    "litellm": LiteLLMLLMProvider,
}


def get_llm_provider(engine: str, config: Config):
    engines = config.engines.llm
    if engine in ENGINE_MAP:
        cfg = getattr(engines, engine)
        return ENGINE_MAP[engine](base_url=cfg.get("base_url", ""))
    elif engine == "remote":
        remote = config.remote.openai
        if not remote.api_key:
            raise ConfigError("Remote API key not configured. Set OPENAI_API_KEY or configure remote.openai.api_key")
        return RemoteLLMProvider(base_url=remote.base_url, api_key=remote.api_key)
    else:
        raise ConfigError(f"Unknown LLM engine: {engine}. Available: {', '.join(_available_engines())}")


def _available_engines():
    return list(ENGINE_MAP.keys()) + ["remote"]
