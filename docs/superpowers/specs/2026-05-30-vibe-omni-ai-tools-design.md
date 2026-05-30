# vibe-omni-ai-tools Design

## Overview

A Python CLI that integrates five AI capabilities (ASR, TTS, LLM, Vision, Diffusion) under a single interface, supporting both local inference engines and remote APIs. Designed for dual consumption: human users via terminal and AI agents via programmatic APIs.

## Goals

- Single CLI covers text/voice/image modalities
- Local engines: Ollama (always-on), vLLM (on-demand), SGLang (on-demand), ComfyUI (on-demand)
- Remote: any OpenAI-compatible API, Anthropic API, routed through LiteLLM
- Layered config: defaults > user config > env vars > CLI args
- Agent-friendly: clean stdout/stderr separation, structured output mode, Python library API
- Model downloads default to Chinese mirrors via `HF_ENDPOINT`

## Non-Goals

- No model training or fine-tuning
- No web UI
- No multi-user auth system
- No real-time voice pipeline (batch mode only for v1)

---

## Capability Matrix

| Capability | Python Library | Local Service | Remote Protocol |
|------------|---------------|---------------|-----------------|
| ASR | faster-whisper, SenseVoice | Speaches | `/v1/audio/transcriptions` |
| TTS | Kokoro, Piper, edge-tts | Speaches | `/v1/audio/speech` |
| LLM | LiteLLM + custom provider abstraction | Ollama(always-on), vLLM, SGLang | `/v1/chat/completions`, Anthropic |
| Vision | transformers | Ollama(always-on), vLLM | `/v1/chat/completions` (multimodal) |
| Diffusion | diffusers | ComfyUI (AUR) | `/v1/images/generations` |

### Engine Selection Rationale

**ASR**: faster-whisper is 4-10x faster than vanilla Whisper via CTranslate2 with INT8 quantization halving VRAM. SenseVoice supplements Chinese scenarios with emotion/audio-event detection.

**TTS**: Kokoro-82M ranks #1 in TTS Arena, Apache 2.0, runs on ~2GB VRAM. Piper covers CPU/edge with 0.015 RTF. edge-tts provides free high-quality voices when internet is available. Speaches exposes both ASR and TTS as OpenAI-compatible endpoints.

**LLM**: LiteLLM provides a unified gateway across 100+ providers. A custom provider abstraction handles local engine lifecycle awareness (e.g., knowing whether Ollama/vLLM/SGLang is running and routing accordingly).

**Vision**: Qwen3-VL (Apache 2.0) offers multiple sizes from 2B to 235B with native vLLM support. InternVL3 covers document OCR. Ollama already has llava and minicpm-v pulled for quick local use.

**Diffusion**: SD 3.5 Large has the largest LoRA/ControlNet ecosystem. Qwen-Image-2512 (Apache 2.0) for Chinese text rendering. ComfyUI serves as the production inference server with JSON workflow API.

---

## Architecture

```
CLI Layer (Typer)
    │
Capability Modules    asr / tts / llm / vision / diffusion
    │
Engine Abstraction    Unified provider interface for local + remote
    │
┌───────┴──────────┐
│ Local            │    │ Remote               │
│ Ollama           │    │ OpenAI-compatible     │
│ vLLM             │    │ Anthropic             │
│ SGLang           │    │ LiteLLM gateway       │
│ ComfyUI          │    │                       │
│ Speaches         │    │                       │
└──────────────────┘    └───────────────────────┘
```

### Layer Responsibilities

**CLI Layer**: Typer app with subcommands per capability. Handles human-facing output formatting (rich tables, progress spinners) and agent-facing output (JSON lines, semantic exit codes).

**Capability Modules**: Each module (asr.py, tts.py, llm.py, vision.py, diffusion.py) exposes a clean Python API. The CLI is a thin shell around these modules. AI agents can import them directly.

**Engine Abstraction**: A `BaseProvider` protocol per capability. Each provider implements the protocol for a specific engine or API.
- `ASRProvider.transcribe(audio_path, **kwargs) -> TranscriptionResult`
- `TTSProvider.synthesize(text, voice, **kwargs) -> AudioResult`
- `LLMProvider.chat(messages, **kwargs) -> ChatResult`
- `VisionProvider.analyze(image, prompt, **kwargs) -> VisionResult`
- `DiffusionProvider.generate(prompt, **kwargs) -> ImageResult`

The abstraction handles:
- Service availability detection (is Ollama running? is vLLM reachable?)
- Automatic routing (use local if available, fall back to remote)
- OpenAI-compatible API normalization (all providers conform to a common request/response shape)

---

## Service Management

```
ollama.service    systemd --user, always-on, idle costs zero GPU
omni serve vllm    --start / --stop / --status, on-demand
omni serve sglang  --start / --stop / --status, on-demand
omni serve comfyui --start / --stop / --status, on-demand
```

Ollama is the only always-on service because GGUF models load in 2-5 seconds and idle costs nothing. vLLM and SGLang reserve GPU VRAM on startup, so they are on-demand only. ComfyUI also loads models into VRAM.

`omni serve` wraps the underlying service binary, manages ports, and provides health-check polling. It does NOT duplicate systemd functionality — it is a convenience command that can optionally generate systemd user units for users who want persistence.

---

## Configuration

### Priority (highest to lowest)

```
CLI args > environment variables > user config file > built-in defaults
```

### Config File

Location: `~/.config/omni/config.yaml`

```yaml
models:
  mirror: https://hf-mirror.com
  cache_dir: ~/.cache/omni/models

engines:
  llm:
    default: ollama
    ollama:
      base_url: http://localhost:11434/v1
    vllm:
      base_url: http://localhost:8000/v1
    sglang:
      base_url: http://localhost:30000/v1
  asr:
    default: faster-whisper
    model: whisper-large-v3-turbo
  tts:
    default: kokoro
    voice: af_heart
  diffusion:
    default: comfyui
    base_url: http://localhost:8188

remote:
  openai:
    api_key: ${OPENAI_API_KEY}
    base_url: https://api.openai.com/v1
  anthropic:
    api_key: ${ANTHROPIC_API_KEY}
```

### Model Download Strategy

Default mirror is `https://hf-mirror.com`, applied by setting `HF_ENDPOINT` at runtime. No new environment variables introduced. Logic:

1. If `$HF_ENDPOINT` is already set by user, do nothing (respect user choice)
2. Otherwise, set it from `models.mirror` in config (default: `https://hf-mirror.com`)
3. `models.cache_dir` maps to `HF_HOME` if not already set

This affects all HuggingFace Hub downloads: faster-whisper models, Kokoro checkpoints, diffusers pipelines, transformers models.

---

## CLI Commands

```
omni chat "what is quantum computing?"
omni chat --engine vllm --model qwen3 "hello"

omni vision photo.jpg "describe this image"
omni vision --model llava photo.jpg "what's in this?"

omni asr audio.wav
omni asr audio.wav --engine sensevoice --lang zh

omni tts "hello world" --output hello.wav
omni tts "你好世界" --voice zh-CN --engine kokoro

omni image "a mountain lake at dawn"
omni image "一只猫" --engine comfyui --model sdxl

omni serve vllm start
omni serve vllm stop
omni serve sglang start
omni serve comfyui start
omni serve status

omni config show
omni config set llm.default sglang
omni config set models.mirror https://modelscope.cn
```

### Output Modes

`--output json` produces structured JSON for agent consumption. Default is human-readable with rich formatting.

### Exit Codes

| Code | Meaning |
|------|---------|
| 0 | Success |
| 1 | General error |
| 2 | Service unavailable (engine not running) |
| 3 | Model not found |
| 4 | Configuration error |
| 5 | API error (rate limit, auth, etc.) |

---

## Dependencies

### System (pacman / AUR)

| Package | Status | Purpose |
|---------|--------|---------|
| ollama, ollama-cuda | Installed (Arch [extra]) | Always-on LLM service |
| comfyui | AUR, not yet installed | Diffusion inference server |
| llama.cpp | Installed (AUR) | Underlying GGUF engine |
| whisper.cpp | Installed (AUR) | Underlying ASR engine |

### Python (uv, project-level)

| Package | Purpose |
|---------|---------|
| typer, rich | CLI framework |
| faster-whisper | ASR engine |
| kokoro | TTS engine |
| diffusers | Diffusion model loading |
| transformers | Vision model loading |
| litellm | Multi-provider LLM gateway |
| torch | Foundation (CUDA 13.2) |
| httpx | HTTP client for remote APIs |
| pyyaml | Config parsing |

### Existing Infrastructure

| Component | Version | Notes |
|-----------|---------|-------|
| vLLM | 0.22.0 | uv tool `img2text` env, CUDA enabled |
| Ollama | 0.24.0 | System package |
| CUDA | 13.2 | Driver 595.71.05 |
| llava:latest | 4.7 GB | Pulled 2026-05-27 |
| minicpm-v:latest | 5.5 GB | Pulled 2026-05-26 |

---

## Scope Boundaries

**In scope v1:**
- All five capabilities with at least one local and one remote provider each
- Ollama always-on, vLLM/SGLang/ComfyUI on-demand
- Layered config with model mirror support
- CLI + Python library API
- `omni serve` for service lifecycle
- Agent-friendly output modes

**Out of scope v1:**
- Real-time streaming voice pipeline (ASR -> LLM -> TTS)
- Plugin system for third-party providers
- Web UI
- Multi-modal chaining (e.g., `omni pipeline "describe this image then generate a variation"`)
