from dataclasses import dataclass, field
from typing import Optional


@dataclass
class TranscriptionResult:
    text: str
    language: str = ""
    segments: list = field(default_factory=list)


@dataclass
class AudioResult:
    audio_path: str
    duration_ms: int = 0
    format: str = "wav"


@dataclass
class ChatMessage:
    role: str  # "user", "assistant", "system"
    content: str


@dataclass
class ChatResult:
    message: ChatMessage
    model: str = ""
    usage: dict = field(default_factory=dict)
    raw_response: dict = field(default_factory=dict)


@dataclass
class VisionResult:
    description: str
    model: str = ""
    raw_response: dict = field(default_factory=dict)


@dataclass
class ImageResult:
    image_path: str
    model: str = ""
    seed: int = 0
    raw_response: dict = field(default_factory=dict)
