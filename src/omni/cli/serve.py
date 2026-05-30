from typing import Optional
import typer
from omni.serve.manager import ServiceManager

serve_app = typer.Typer()

VALID_SERVICES = ["vllm", "sglang", "comfyui"]


@serve_app.command()
def start(
    service: str = typer.Argument(..., help=f"Service to start: {', '.join(VALID_SERVICES)}"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Model to load on start"),
):
    if service not in VALID_SERVICES:
        typer.echo(f"Error: unknown service '{service}'. Available: {', '.join(VALID_SERVICES)}", err=True)
        raise typer.Exit(1)

    manager = ServiceManager()
    ok = manager.start(service, model=model)
    if ok:
        typer.echo(f"Started {service}")
    else:
        typer.echo(f"Failed to start {service}", err=True)
        raise typer.Exit(1)


@serve_app.command()
def stop(
    service: str = typer.Argument(..., help=f"Service to stop: {', '.join(VALID_SERVICES)}"),
):
    if service not in VALID_SERVICES:
        typer.echo(f"Error: unknown service '{service}'", err=True)
        raise typer.Exit(1)

    manager = ServiceManager()
    ok = manager.stop(service)
    if ok:
        typer.echo(f"Stopped {service}")
    else:
        typer.echo(f"{service} is not managed by this session", err=True)


@serve_app.command()
def status():
    manager = ServiceManager()
    for name, s in manager.status_all().items():
        typer.echo(f"{name}: {s.value}")
