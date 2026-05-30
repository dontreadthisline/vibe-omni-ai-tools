from omni.providers.base import (
    ASRProvider,
    TTSProvider,
    LLMProvider,
    VisionProvider,
    DiffusionProvider,
    TranscriptionResult,
    AudioResult,
    ChatMessage,
    ChatResult,
    VisionResult,
    ImageResult,
)


def test_asr_provider_protocol_requires_transcribe():
    class BadASR(ASRProvider):
        pass
    try:
        BadASR()
        assert False, "should have raised TypeError"
    except TypeError:
        pass


def test_asr_provider_with_transcribe_works():
    class GoodASR(ASRProvider):
        def transcribe(self, audio_path, **kwargs):
            return TranscriptionResult(text="hello")
    provider = GoodASR()
    result = provider.transcribe("test.wav")
    assert result.text == "hello"


def test_llm_provider_with_chat_works():
    class GoodLLM(LLMProvider):
        def chat(self, messages, **kwargs):
            return ChatResult(message=ChatMessage(role="assistant", content="hi"))
    provider = GoodLLM()
    result = provider.chat([ChatMessage(role="user", content="hello")])
    assert result.message.content == "hi"


def test_tts_provider_with_synthesize_works():
    class GoodTTS(TTSProvider):
        def synthesize(self, text, voice=None, **kwargs):
            return AudioResult(audio_path="/tmp/out.wav")
    provider = GoodTTS()
    result = provider.synthesize("hello")
    assert result.audio_path == "/tmp/out.wav"


def test_vision_provider_with_analyze_works():
    class GoodVision(VisionProvider):
        def analyze(self, image_path, prompt=None, **kwargs):
            return VisionResult(description="a cat")
    provider = GoodVision()
    result = provider.analyze("photo.jpg", "what is this?")
    assert result.description == "a cat"


def test_diffusion_provider_with_generate_works():
    class GoodDiffusion(DiffusionProvider):
        def generate(self, prompt, **kwargs):
            return ImageResult(image_path="/tmp/image.png")
    provider = GoodDiffusion()
    result = provider.generate("a mountain")
    assert result.image_path == "/tmp/image.png"
