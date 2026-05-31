# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

`vibe-omni-ai-tools` is a unified AI CLI (`omni`) wrapping ASR, TTS, LLM, Vision, and Diffusion into a single tool. Built with Typer + Rich, Python >= 3.13, managed via uv.

## Commands

```bash
uv sync                    # install deps
uv run pytest              # run all tests
uv run pytest tests/test_config.py::test_load_config_from_file  # run a single test
uv run omni <subcommand>   # run the CLI
```

## Architecture

### Entry Point

`src/omni/main.py` — Typer app with sub-commands registered via `app.add_typer()`: `chat`, `asr`, `tts`, `vision`, `image`, `serve`, `config`. Global options `--output` (text/json) and `--config` are stored in `ctx.obj`.

### Provider Pattern

Every domain (ASR/TTS/LLM/Vision/Diffusion) follows the same structure under `src/omni/providers/<domain>/`:

1. **ABC** in `providers/base.py` — defines the interface (`transcribe`, `synthesize`, `chat`, `analyze`, `generate`)
2. **dispatch.py** — maps engine name strings to provider classes via `ENGINE_MAP` dict. `get_<domain>_provider(engine, config)` is the single factory function called by CLI commands.
3. **Concrete providers** — each engine is one file implementing the ABC.

Three provider implementation patterns exist:

- **Local OpenAI-compatible services** (Ollama, vLLM, SGLang, LiteLLM, Speaches): Extend `BaseLocalServiceProvider` from `providers/local_service.py`. Uses `openai.OpenAI` client pointed at localhost with `trust_env=False` and `max_retries=0`. Error handling via `self._handle_errors()`, a context manager that translates `ConnectError` → `ServiceUnavailableError`, `APIError` → `OmniAPIError`.

- **Transformers-based providers** (faster-whisper, kokoro, huggingface pipelines): Extend `BaseTransformersProvider` from `providers/transformers_base.py`. Declares a `task` class attribute. The HF pipeline is lazily loaded via a `pipeline` property. Mirror setup is handled automatically.

- **Remote providers** — standalone classes implementing the ABC directly with their own `openai.OpenAI` client pointed at remote endpoints.

### Config System

`src/omni/config.py` — dataclass hierarchy: `Config` → `EnginesConfig` → per-domain `*EngineConfig` (LLM, ASR, TTS, Vision, Diffusion). Each engine config has a `default` field and per-engine `DotDict` sub-configs. `load_config()` loads from `~/.config/omni/config.yaml` and supports `${ENV_VAR}` substitution for API keys.

### Serve Manager

`src/omni/serve/manager.py` — `ServiceManager` handles lifecycle (check/start/stop) of local services: ollama, vllm, sglang, comfyui. Uses health endpoint polling and `subprocess.Popen` for startup. Configured via `SERVICE_CONFIG` dict keyed by service name.

### Error Hierarchy

`src/omni/errors.py` — `OmniError` base with `exit_code`. Subclasses: `ServiceUnavailableError`(2), `ModelNotFoundError`(3), `ConfigError`(4), `APIError`(5). CLI catches `OmniError` and exits with the error's exit code.

### Data Types

`src/omni/types.py` — plain dataclasses: `TranscriptionResult`, `AudioResult`, `ChatMessage`, `ChatResult`, `VisionResult`, `ImageResult`. Used across all providers as return types.
