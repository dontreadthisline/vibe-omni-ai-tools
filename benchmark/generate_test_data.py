"""Generate test data files for each modality regression test.

Produces:
- test-data/audio_sample.wav   — 3-second sine wave with frequency sweep (simulates speech)
- test-data/image_sample.png   — 256x256 PNG with colored regions and text
- test-data/test_manifest.json — metadata about generated files
"""

import json
import struct
import wave
from pathlib import Path

TEST_DATA_DIR = Path(__file__).parent / "test-data"


def generate_audio_wav(path: Path, duration_s: float = 3.0, sample_rate: int = 16000):
    """Generate a WAV file with a frequency sweep sine wave."""
    n_samples = int(sample_rate * duration_s)
    samples = []
    for i in range(n_samples):
        t = i / sample_rate
        freq = 200 + 800 * (t / duration_s)
        value = int(16000 * __import__("math").sin(2 * __import__("math").pi * freq * t))
        samples.append(value)

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))


def generate_image_png(path: Path, size: int = 256):
    """Generate a PNG with simple colored shapes using only stdlib."""
    import zlib

    width, height = size, size

    def make_png(w, h, pixels):
        """Encode RGBA pixel array to PNG bytes."""

        def chunk(chunk_type, data):
            c = chunk_type + data
            crc = zlib.crc32(c) & 0xFFFFFFFF
            return struct.pack(">I", len(data)) + c + struct.pack(">I", crc)

        raw = b""
        for y in range(h):
            raw += b"\x00" + bytes(pixels[y * w : (y + 1) * w])

        return (
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw))
            + chunk(b"IEND", b"")
        )

    pixels = []
    for y in range(height):
        for x in range(width):
            if (x - 64) ** 2 + (y - 64) ** 2 < 40**2:
                r, g, b, a = 220, 50, 50, 255
            elif (x - 192) ** 2 + (y - 64) ** 2 < 35**2:
                r, g, b, a = 50, 180, 50, 255
            elif (x - 128) ** 2 + (y - 170) ** 2 < 55**2:
                r, g, b, a = 50, 50, 220, 255
            elif y > 210:
                r, g, b, a = 180, 180, 60, 255
            else:
                r, g, b, a = 240, 240, 245, 255
            pixels.extend([r, g, b, a])

    png_data = make_png(width, height, pixels)
    path.write_bytes(png_data)


def main():
    TEST_DATA_DIR.mkdir(parents=True, exist_ok=True)

    audio_path = TEST_DATA_DIR / "audio_sample.wav"
    generate_audio_wav(audio_path)
    print(f"Generated: {audio_path} ({audio_path.stat().st_size} bytes)")

    image_path = TEST_DATA_DIR / "image_sample.png"
    generate_image_png(image_path)
    print(f"Generated: {image_path} ({image_path.stat().st_size} bytes)")

    manifest = {
        "audio_sample.wav": {
            "description": "3-second sine wave frequency sweep 200Hz-1000Hz, mono 16kHz 16-bit",
            "duration_s": 3.0,
            "sample_rate": 16000,
        },
        "image_sample.png": {
            "description": "256x256 RGBA PNG with three colored circles (red, green, blue) and a yellow bar at bottom",
            "width": 256,
            "height": 256,
        },
        "test_prompts": {
            "asr": "Expected: non-speech audio, model may return empty or hallucinated text",
            "tts": "Hello world, this is a test of the text to speech system.",
            "chat": ["Hello, what is 1+1?", "Reply with just the result."],
            "vision": "Describe what you see in this image.",
            "diffusion": "A simple geometric pattern of circles on a light background",
        },
    }

    manifest_path = TEST_DATA_DIR / "test_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"Generated: {manifest_path}")


if __name__ == "__main__":
    main()
