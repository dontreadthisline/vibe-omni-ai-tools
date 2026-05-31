import json
from typing import Optional
import typer
from omni.config import load_config
from omni.providers.asr.dispatch import get_asr_provider

asr_app = typer.Typer()


@asr_app.callback(invoke_without_command=True)
def asr(
    ctx: typer.Context,
    audio_path: str = typer.Argument(..., help="Path to audio file"),
    engine: str = typer.Option("faster-whisper", "--engine", "-e", help="ASR engine: faster-whisper, transformers, speaches, remote"),
    lang: Optional[str] = typer.Option(None, "--lang", "-l", help="Language code"),
):
    config = load_config(ctx.obj.get("config_path"))
    provider = get_asr_provider(engine, config)
    kwargs = {}
    if lang:
        kwargs["language"] = lang

    result = provider.transcribe(audio_path, **kwargs)

    if ctx.obj.get("output") == "json":
        typer.echo(json.dumps({"text": result.text, "language": result.language, "segments": result.segments}, ensure_ascii=False))
    else:
        typer.echo(result.text)
