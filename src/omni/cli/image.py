import json
from typing import Optional
import typer
from omni.config import load_config
from omni.providers.diffusion.dispatch import get_diffusion_provider

image_app = typer.Typer()


@image_app.callback(invoke_without_command=True)
def image(
    ctx: typer.Context,
    prompt: str = typer.Argument(..., help="Image generation prompt"),
    engine: str = typer.Option("diffusers", "--engine", "-e", help="Diffusion engine: diffusers, comfyui, remote"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Model name override"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="Output file path"),
    seed: Optional[int] = typer.Option(None, "--seed", "-s", help="Random seed"),
):
    config = load_config(ctx.obj.get("config_path"))
    provider = get_diffusion_provider(engine, config)
    kwargs = {}
    if model:
        kwargs["model"] = model
    if output:
        kwargs["output"] = output
    if seed is not None:
        kwargs["seed"] = seed

    result = provider.generate(prompt, **kwargs)

    if ctx.obj.get("output") == "json":
        typer.echo(json.dumps({"image_path": result.image_path, "model": result.model, "seed": result.seed}))
    else:
        typer.echo(f"Saved: {result.image_path}")
