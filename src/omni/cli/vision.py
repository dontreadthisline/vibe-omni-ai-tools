import json
from typing import Optional
import typer
from omni.config import load_config
from omni.providers.vision.dispatch import get_vision_provider

vision_app = typer.Typer()


@vision_app.callback(invoke_without_command=True)
def vision(
    ctx: typer.Context,
    image_path: str = typer.Argument(..., help="Path to image file"),
    prompt: Optional[str] = typer.Argument(None, help="Question about the image"),
    engine: str = typer.Option("ollama", "--engine", "-e", help="Vision engine: ollama, vllm, sglang, transformers, remote"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Model name override"),
):
    config = load_config(ctx.obj.get("config_path"))
    provider = get_vision_provider(engine, config)
    kwargs = {}
    if model:
        kwargs["model"] = model

    result = provider.analyze(image_path, prompt, **kwargs)

    if ctx.obj.get("output") == "json":
        typer.echo(json.dumps({"description": result.description, "model": result.model}, ensure_ascii=False))
    else:
        typer.echo(result.description)
