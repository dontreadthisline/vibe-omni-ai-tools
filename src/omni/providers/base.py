from abc import ABC, abstractmethod
from typing import Optional

from omni.types import (
    TranscriptionResult,
    AudioResult,
    ChatMessage,
    ChatResult,
    VisionResult,
    ImageResult,
)


class ASRProvider(ABC):
    @abstractmethod
    def transcribe(self, audio_path: str, **kwargs) -> TranscriptionResult:
        ...


class TTSProvider(ABC):
    @abstractmethod
    def synthesize(self, text: str, voice: Optional[str] = None, **kwargs) -> AudioResult:
        ...


class LLMProvider(ABC):
    @abstractmethod
    def chat(self, messages: list[ChatMessage], **kwargs) -> ChatResult:
        ...


class VisionProvider(ABC):
    @abstractmethod
    def analyze(self, image_path: str, prompt: Optional[str] = None, **kwargs) -> VisionResult:
        ...


class DiffusionProvider(ABC):
    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> ImageResult:
        ...


__all__ = [
    "ASRProvider", "TTSProvider", "LLMProvider",
    "VisionProvider", "DiffusionProvider",
    "TranscriptionResult", "AudioResult", "ChatMessage",
    "ChatResult", "VisionResult", "ImageResult",
]
