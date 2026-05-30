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

每个能力支持多引擎切换，引擎分为三类：Python 库（本地直接调用）、本地服务（HTTP API）、远程 API。

### ASR

| Engine | Type | Protocol | Notes |
|--------|------|----------|-------|
| faster-whisper | Python lib | direct call | 4-10x Whisper, INT8 quant, multi-lang |
| whisper.cpp | Python lib | direct call | CPU-first, GGML quantized |
| SenseVoice | Python lib | direct call | Chinese CER<5%, emotion detection |
| Speaches | local service | `/v1/audio/transcriptions` | OpenAI-compatible, wraps faster-whisper |
| remote API | remote | `/v1/audio/transcriptions` | any OpenAI-compatible STT endpoint |

### TTS

| Engine | Type | Protocol | Notes |
|--------|------|----------|-------|
| Kokoro | Python lib | direct call | TTS Arena #1, 82M params, Apache 2.0 |
| Piper | Python lib | direct call | Fastest CPU TTS, 0.015 RTF, 30+ langs |
| edge-tts | Python lib | direct call | Free Azure voices, network required |
| Speaches | local service | `/v1/audio/speech` | OpenAI-compatible, wraps Kokoro/Piper |
| remote API | remote | `/v1/audio/speech` | any OpenAI-compatible TTS endpoint |

### LLM

| Engine | Type | Protocol | Notes |
|--------|------|----------|-------|
| Ollama | local service | `/v1/chat/completions` | Always-on, GGUF models |
| vLLM | local service | `/v1/chat/completions` | On-demand, high throughput, safetensors |
| SGLang | local service | `/v1/chat/completions` + Anthropic | On-demand, structured output, diffusion serving |
| LiteLLM | local service | `/v1/chat/completions` | Multi-provider gateway, 100+ backends |
| remote API | remote | `/v1/chat/completions` | any OpenAI-compatible LLM endpoint |

### Vision

| Engine | Type | Protocol | Notes |
|--------|------|----------|-------|
| Ollama | local service | `/v1/chat/completions` (multimodal) | llava, minicpm-v already pulled |
| vLLM | local service | `/v1/chat/completions` (multimodal) | Qwen3-VL, InternVL3, multi-size |
| SGLang | local service | `/v1/chat/completions` (multimodal) | VLM support |
| transformers | Python lib | direct call | Qwen3-VL, InternVL3, direct model load |
| remote API | remote | `/v1/chat/completions` (multimodal) | any OpenAI-compatible vision model |

### Diffusion

| Engine | Type | Protocol | Notes |
|--------|------|----------|-------|
| ComfyUI | local service | `/v1/images/generations` via JSON API | AUR package, workflow-based |
| diffusers | Python lib | direct call | SD 3.5, FLUX, Qwen-Image pipelines |
| remote API | remote | `/v1/images/generations` | any OpenAI-compatible image endpoint |

### Engine Selection Rationale

**ASR**: faster-whisper is the default for general multi-language use. SenseVoice for Chinese. whisper.cpp for CPU-only deployment. Speaches when a unified ASR+TTS service is desired. Remote API as fallback or for cloud quality.

**TTS**: Kokoro is the default for quality and small footprint. Piper for CPU-only speed. edge-tts for free quick testing (network required). Speaches for unified voice service. Remote API for cloud quality voices.

**LLM**: Ollama is the default local engine (always-on, zero-idle cost). vLLM for high-throughput production inference. SGLang when structured output or Anthropic API compatibility is needed. LiteLLM as unified gateway for multiple backends. Remote API as fallback.

**Vision**: Ollama is the default (llava/minicpm-v already pulled). vLLM/SGLang for high-resolution multi-image serving. transformers for direct Python API without a server. Remote API for cloud vision models.

**Diffusion**: diffusers is the default for simple single-image generation. ComfyUI for complex workflows with LoRA/ControlNet. Remote API for cloud image generation.

---

## Architecture

```
CLI Layer (Typer)
    │
Capability Modules    asr / tts / llm / vision / diffusion
    │
Engine Abstraction    Unified provider interface, one protocol per capability
    │
┌───────────┴────────────────────────────────────────────┐
│ Local Engines                                          │  Remote APIs
│                                                        │
│  ASR: faster-whisper, whisper.cpp, SenseVoice, Speaches│  OpenAI-compatible
│  TTS: Kokoro, Piper, edge-tts, Speaches                │  Anthropic
│  LLM: Ollama, vLLM, SGLang, LiteLLM                    │  Any OpenAI-compatible
│  Vision: transformers, Ollama, vLLM, SGLang            │  endpoint
│  Diffusion: diffusers, ComfyUI                         │
└────────────────────────────────────────────────────────┘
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
  asr:
    default: faster-whisper
    faster_whisper:
      model: whisper-large-v3-turbo
      device: cuda
    whisper_cpp:
      model_path: ~/models/ggml-large-v3.bin
    sensevoice:
      model: iic/SenseVoiceSmall
    speaches:
      base_url: http://localhost:8080/v1
  tts:
    default: kokoro
    kokoro:
      voice: af_heart
      device: cuda
    piper:
      voice: en_US-lessac-medium
    edge_tts:
      voice: en-US-AriaNeural
    speaches:
      base_url: http://localhost:8080/v1
  llm:
    default: ollama
    ollama:
      base_url: http://localhost:11434/v1
    vllm:
      base_url: http://localhost:8000/v1
    sglang:
      base_url: http://localhost:30000/v1
    litellm:
      base_url: http://localhost:4000/v1
  vision:
    default: ollama
    ollama:
      base_url: http://localhost:11434/v1
      model: llava
    vllm:
      base_url: http://localhost:8000/v1
      model: Qwen/Qwen3-VL-8B-Instruct
    sglang:
      base_url: http://localhost:30000/v1
    transformers:
      model: Qwen/Qwen3-VL-8B-Instruct
      device: cuda
  diffusion:
    default: diffusers
    diffusers:
      model: stabilityai/stable-diffusion-3.5-large
      device: cuda
    comfyui:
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
# LLM
omni chat "what is quantum computing?"
omni chat --engine vllm --model qwen3 "hello"
omni chat --engine sglang "用中文解释相对论"

# Vision
omni vision photo.jpg "describe this image"
omni vision --engine vllm --model Qwen3-VL-8B photo.jpg
omni vision --engine transformers photo.jpg

# ASR
omni asr audio.wav
omni asr audio.wav --engine sensevoice --lang zh
omni asr audio.wav --engine whisper.cpp
omni asr --engine speaches audio.wav

# TTS
omni tts "hello world" --output hello.wav
omni tts "你好世界" --engine kokoro --voice zh-CN
omni tts "hello" --engine piper --voice en_US-lessac
omni tts "hello" --engine edge-tts --voice en-US-AriaNeural

# Diffusion
omni image "a mountain lake at dawn"
omni image "一只猫" --engine comfyui --model sdxl
omni image --engine diffusers --model flux "a portrait"

# Service management
omni serve vllm start
omni serve vllm stop
omni serve sglang start
omni serve comfyui start
omni serve status

# Config
omni config show
omni config set llm.default sglang
omni config set asr.default sensevoice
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
| faster-whisper | ASR: CTranslate2-based Whisper |
| pywhispercpp | ASR: whisper.cpp bindings |
| funasr | ASR: SenseVoice |
| kokoro | TTS: Kokoro-82M |
| piper-tts | TTS: Piper |
| edge-tts | TTS: edge-tts |
| transformers | Vision: direct model inference |
| diffusers | Diffusion: direct pipeline inference |
| litellm | LLM: multi-provider gateway |
| torch | Foundation (CUDA 13.2) |
| httpx | HTTP client for remote APIs and local services |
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
