import json
from typing import Optional
import typer
from omni.config import load_config
from omni.providers.tts.dispatch import get_tts_provider

tts_app = typer.Typer()


@tts_app.callback(invoke_without_command=True)
def tts(
    ctx: typer.Context,
    text: str = typer.Argument(..., help="Text to synthesize"),
    engine: str = typer.Option("kokoro", "--engine", "-e", help="TTS engine: kokoro, transformers, speaches, remote"),
    voice: Optional[str] = typer.Option(None, "--voice", "-v", help="Voice name"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="Output file path"),
):
    config = load_config(ctx.obj.get("config_path"))
    provider = get_tts_provider(engine, config)
    kwargs = {}
    if voice:
        kwargs["voice"] = voice
    if output:
        kwargs["output"] = output

    result = provider.synthesize(text, **kwargs)

    if ctx.obj.get("output") == "json":
        typer.echo(json.dumps({"audio_path": result.audio_path, "format": result.format}))
    else:
        typer.echo(f"Saved: {result.audio_path}")
