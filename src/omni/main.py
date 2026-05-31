import sys
import typer

from omni.cli.chat import chat_app
from omni.cli.asr import asr_app
from omni.cli.tts import tts_app
from omni.cli.vision import vision_app
from omni.cli.image import image_app
from omni.cli.serve import serve_app
from omni.cli.config_cmd import config_app as cfg_app
from omni.errors import OmniError

app = typer.Typer(
    name="omni",
    help="Unified AI CLI: ASR, TTS, LLM, Vision, Diffusion",
)


@app.callback()
def callback(
    ctx: typer.Context,
    output: str = typer.Option(
        "text", "--output", "-o", help="Output mode: text (default) or json"
    ),
    config_path: str = typer.Option(
        None, "--config", "-c", help="Path to config file"
    ),
):
    ctx.ensure_object(dict)
    ctx.obj["output"] = output
    ctx.obj["config_path"] = config_path


app.add_typer(chat_app, name="chat")
app.add_typer(asr_app, name="asr")
app.add_typer(tts_app, name="tts")
app.add_typer(vision_app, name="vision")
app.add_typer(image_app, name="image")
app.add_typer(serve_app, name="serve")
app.add_typer(cfg_app, name="config")

def main():
    try:
        app()
    except OmniError as e:
        typer.echo(f"Error: {e.message}", err=True)
        sys.exit(e.exit_code)
    except (FileNotFoundError, OSError) as e:
        typer.echo(f"Error: {e}", err=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
