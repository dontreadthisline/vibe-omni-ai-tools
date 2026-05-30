import typer
from omni.config import load_config

config_app = typer.Typer()


@config_app.command()
def show(
    ctx: typer.Context,
):
    config = load_config(ctx.obj.get("config_path"))
    import json
    from dataclasses import asdict
    typer.echo(json.dumps(asdict(config), indent=2, default=str))


@config_app.command()
def set(
    key: str = typer.Argument(..., help="Config key path, e.g. llm.default"),
    value: str = typer.Argument(..., help="Value to set"),
):
    import os
    import yaml
    from pathlib import Path

    config_path = Path(os.path.expanduser("~/.config/omni/config.yaml"))
    config_path.parent.mkdir(parents=True, exist_ok=True)

    if config_path.exists():
        with open(config_path) as f:
            data = yaml.safe_load(f) or {}
    else:
        data = {}

    keys = key.split(".")
    current = data
    for k in keys[:-1]:
        if k not in current:
            current[k] = {}
        current = current[k]
    current[keys[-1]] = value

    with open(config_path, "w") as f:
        yaml.dump(data, f, default_flow_style=False)

    typer.echo(f"Set {key} = {value}")
