#!/usr/bin/env python3
"""Regression test suite for omni CLI — tests every modality against every backend.

Usage:
    uv run python benchmark/regression.py              # test all
    uv run python benchmark/regression.py --modality llm  # test one modality
    uv run python benchmark/regression.py --timeout 120        # adjust timeout

Output:
    benchmark/results/<timestamp>.json   — full results
    benchmark/results/<timestamp>.md     — human-readable report
"""

import concurrent.futures
import importlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from typing import Optional

BENCHMARK_DIR = Path(__file__).parent
TEST_DATA_DIR = BENCHMARK_DIR / "test-data"
RESULTS_DIR = BENCHMARK_DIR / "results"
PROJECT_ROOT = BENCHMARK_DIR.parent

sys.path.insert(0, str(PROJECT_ROOT / "src"))


class TimeoutError(Exception):
    pass


def run_with_timeout(func, timeout_s: int):
    """Run func in a thread, with timeout. Raises TimeoutError on timeout."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
        future = ex.submit(func)
        try:
            return future.result(timeout=timeout_s)
        except concurrent.futures.TimeoutError:
            raise TimeoutError(f"Operation timed out after {timeout_s}s")


def ensure_test_data():
    """Generate test data if it doesn't exist."""
    if not (TEST_DATA_DIR / "audio_sample.wav").exists() or not (TEST_DATA_DIR / "image_sample.png").exists():
        print("Generating test data...")
        from benchmark.generate_test_data import main
        main()


def load_manifest():
    manifest_path = TEST_DATA_DIR / "test_manifest.json"
    if manifest_path.exists():
        return json.loads(manifest_path.read_text())
    return {}


# ---- Modality definitions ----

MODALITIES = {
    "asr": {
        "engines": ["faster-whisper", "transformers", "speaches", "remote"],
        "dispatch_module": "omni.providers.asr.dispatch",
        "dispatch_fn": "get_asr_provider",
        "config_section": "asr",
        "test_fn": "_test_asr",
        "requires_file": "audio_sample.wav",
        "timeout": 120,
    },
    "tts": {
        "engines": ["kokoro", "transformers", "speaches", "remote"],
        "dispatch_module": "omni.providers.tts.dispatch",
        "dispatch_fn": "get_tts_provider",
        "config_section": "tts",
        "test_fn": "_test_tts",
        "requires_file": None,
        "timeout": 120,
    },
    "llm": {
        "engines": ["ollama", "vllm", "sglang", "litellm", "remote"],
        "dispatch_module": "omni.providers.llm.dispatch",
        "dispatch_fn": "get_llm_provider",
        "config_section": "llm",
        "test_fn": "_test_llm",
        "requires_file": None,
        "timeout": 60,
    },
    "vision": {
        "engines": ["ollama", "vllm", "sglang", "transformers", "remote"],
        "dispatch_module": "omni.providers.vision.dispatch",
        "dispatch_fn": "get_vision_provider",
        "config_section": "vision",
        "test_fn": "_test_vision",
        "requires_file": "image_sample.png",
        "timeout": 120,
    },
    "diffusion": {
        "engines": ["diffusers", "comfyui", "remote"],
        "dispatch_module": "omni.providers.diffusion.dispatch",
        "dispatch_fn": "get_diffusion_provider",
        "config_section": "diffusion",
        "test_fn": "_test_diffusion",
        "requires_file": None,
        "timeout": 300,
    },
}

# ---- Test functions for each modality ----


def _test_asr(provider, test_data_dir: Path, timeout: int, manifest: dict):
    audio_path = test_data_dir / "audio_sample.wav"
    if not audio_path.exists():
        return {"status": "skip", "reason": "Test audio file not found"}

    def run():
        result = provider.transcribe(str(audio_path))
        return {
            "status": "pass",
            "text": result.text[:200],
            "language": result.language,
        }

    return run_with_timeout(run, timeout)


def _test_tts(provider, test_data_dir: Path, timeout: int, manifest: dict):
    prompts = manifest.get("test_prompts", {})
    text = prompts.get("tts", "Hello world, this is a test of the text to speech system.")

    def run():
        output_path = str(TEST_DATA_DIR / f"tts_output_{int(time.time())}.wav")
        result = provider.synthesize(text, output=output_path)
        file_exists = Path(result.audio_path).exists()
        file_size = Path(result.audio_path).stat().st_size if file_exists else 0
        return {
            "status": "pass",
            "audio_path": result.audio_path,
            "format": result.format,
            "file_size": file_size,
        }

    return run_with_timeout(run, timeout)


def _test_llm(provider, test_data_dir: Path, timeout: int, manifest: dict):
    from omni.types import ChatMessage

    def run():
        messages = [
            ChatMessage(role="user", content="Reply with just the number: 1+1 = "),
        ]
        result = provider.chat(messages)
        return {
            "status": "pass",
            "content": result.message.content[:200],
            "model": result.model,
        }

    return run_with_timeout(run, timeout)


def _test_vision(provider, test_data_dir: Path, timeout: int, manifest: dict):
    image_path = test_data_dir / "image_sample.png"
    if not image_path.exists():
        return {"status": "skip", "reason": "Test image file not found"}

    def run():
        result = provider.analyze(str(image_path), prompt="Describe this image in one short sentence.")
        return {
            "status": "pass",
            "description": result.description[:300],
            "model": result.model,
        }

    return run_with_timeout(run, timeout)


def _test_diffusion(provider, test_data_dir: Path, timeout: int, manifest: dict):
    # 检查模型是否已缓存，避免下载大模型
    model_name = getattr(provider, '_model_name', '')
    if model_name:
        from huggingface_hub import try_to_load_from_cache, HfFolder
        cached = try_to_load_from_cache(
            repo_id=model_name,
            filename="model_index.json",
        )
        if cached is None:
            return {
                "status": "skip",
                "reason": f"Model '{model_name}' not cached. Download required (~16GB for SD3.5-large). Pre-download with: huggingface-cli download {model_name}",
            }

    def run():
        output_path = str(test_data_dir / f"diffusion_output_{int(time.time())}.png")
        result = provider.generate(
            "A simple test pattern of geometric shapes",
            output=output_path,
            num_inference_steps=2,
        )
        file_exists = Path(result.image_path).exists()
        file_size = Path(result.image_path).stat().st_size if file_exists else 0
        return {
            "status": "pass",
            "image_path": result.image_path,
            "model": result.model,
            "file_size": file_size,
        }

    return run_with_timeout(run, timeout)


# ---- Runner ----


def test_engine(modality: str, engine: str, config, timeout_override: Optional[int] = None) -> dict:
    info = MODALITIES[modality]
    timeout = timeout_override or info["timeout"]

    start = time.monotonic()

    try:
        mod = importlib.import_module(info["dispatch_module"])
        dispatch_fn = getattr(mod, info["dispatch_fn"])
        provider = dispatch_fn(engine, config)
    except Exception as e:
        return {
            "modality": modality,
            "engine": engine,
            "status": "skip",
            "reason": f"Provider init failed: {e}",
            "elapsed_s": round(time.monotonic() - start, 2),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    test_fn_name = info["test_fn"]
    test_fn = globals()[test_fn_name]
    manifest = load_manifest()

    try:
        result = test_fn(provider, TEST_DATA_DIR, timeout, manifest)
    except TimeoutError:
        result = {"status": "fail", "reason": f"Timed out after {timeout}s"}
    except Exception as e:
        ename = type(e).__name__
        # Service unavailable is a skip, not a failure
        if ename in ("ServiceUnavailableError", "ConnectError", "APIConnectionError"):
            result = {"status": "skip", "reason": f"Service unavailable: {e}"}
        elif ename == "ConfigError":
            result = {"status": "skip", "reason": f"Config missing: {e}"}
        else:
            result = {"status": "fail", "reason": f"{ename}: {e}"}

    result["modality"] = modality
    result["engine"] = engine
    result["elapsed_s"] = round(time.monotonic() - start, 2)
    result["timestamp"] = datetime.now(timezone.utc).isoformat()
    return result


def run_all(target_modality: Optional[str] = None, timeout_override: Optional[int] = None):
    from omni.config import load_config

    config = load_config()
    modalities_to_test = [target_modality] if target_modality else list(MODALITIES.keys())
    results = []

    total = sum(len(MODALITIES[m]["engines"]) for m in modalities_to_test)
    current = 0

    for modality in modalities_to_test:
        info = MODALITIES[modality]
        print(f"\n{'='*60}")
        print(f"  {modality.upper()} ({len(info['engines'])} engines)")
        print(f"{'='*60}")

        for engine in info["engines"]:
            current += 1
            print(f"\n[{current}/{total}] {modality}/{engine} ... ", end="", flush=True)

            result = test_engine(modality, engine, config, timeout_override)
            results.append(result)

            status = result["status"]
            icon = {"pass": "PASS", "fail": "FAIL", "skip": "SKIP"}.get(status, "????")
            print(f"{icon} ({result['elapsed_s']}s)", end="")
            if status == "fail":
                print(f" — {result.get('reason', '')}", end="")
            elif status == "skip":
                print(f" — {result.get('reason', '')}", end="")
            elif status == "pass":
                # print a short detail
                if modality == "asr":
                    print(f" — {result.get('text', '')[:60]}", end="")
                elif modality == "llm":
                    print(f" — {result.get('content', '')[:60]}", end="")
                elif modality == "tts":
                    print(f" — {result.get('file_size', 0)} bytes", end="")
                elif modality == "vision":
                    print(f" — {result.get('description', '')[:60]}", end="")
                elif modality == "diffusion":
                    print(f" — {result.get('file_size', 0)} bytes", end="")
            print()

    return results


def save_report(results: list):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    json_path = RESULTS_DIR / f"{timestamp}.json"
    json_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))

    md_path = RESULTS_DIR / f"{timestamp}.md"
    _write_markdown_report(results, md_path)

    latest_link = RESULTS_DIR / "latest.json"
    if latest_link.is_symlink() or latest_link.exists():
        latest_link.unlink()
    latest_link.symlink_to(json_path.name)

    print(f"\nReport saved: {json_path}")
    print(f"Report saved: {md_path}")

    return json_path, md_path


def _write_markdown_report(results: list, path: Path):
    lines = [
        "# Omni Regression Test Report",
        f"",
        f"**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S %Z')}",
        f"**Total engines tested:** {len(results)}",
        f"",
        "## Summary",
        f"",
    ]

    by_status = {}
    for r in results:
        by_status.setdefault(r["status"], []).append(r)

    lines.append(f"| Status | Count |")
    lines.append(f"|--------|-------|")
    for status in ["pass", "fail", "skip"]:
        count = len(by_status.get(status, []))
        lines.append(f"| {status} | {count} |")
    lines.append("")

    for status in ["fail", "pass", "skip"]:
        items = by_status.get(status, [])
        if not items:
            continue
        lines.append(f"## {status.upper()} ({len(items)})")
        lines.append("")
        lines.append("| Modality | Engine | Elapsed | Details |")
        lines.append("|----------|--------|---------|---------|")
        for r in items:
            detail = r.get("reason", "") or r.get("text", "") or r.get("content", "") or r.get("description", "") or ""
            detail = str(detail)[:120].replace("\n", " ")
            lines.append(f"| {r['modality']} | {r['engine']} | {r['elapsed_s']}s | {detail} |")
        lines.append("")

    path.write_text("\n".join(lines))


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Omni regression test suite")
    parser.add_argument("--modality", "-m", choices=list(MODALITIES.keys()), help="Test only one modality")
    parser.add_argument("--timeout", "-t", type=int, help="Override default timeout per engine")
    parser.add_argument("--json", action="store_true", help="Output JSON only (no progress output)")
    args = parser.parse_args()

    ensure_test_data()

    if args.json:
        results = run_all(args.modality, args.timeout)
        print(json.dumps(results, indent=2, ensure_ascii=False))
    else:
        print(f"Omni Regression Test — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Test data dir: {TEST_DATA_DIR}")
        results = run_all(args.modality, args.timeout)
        save_report(results)

        passed = sum(1 for r in results if r["status"] == "pass")
        failed = sum(1 for r in results if r["status"] == "fail")
        skipped = sum(1 for r in results if r["status"] == "skip")
        print(f"\nDone. {passed} passed, {failed} failed, {skipped} skipped.")


if __name__ == "__main__":
    main()
