import typer

from omni.cli.chat import chat_app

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

if __name__ == "__main__":
    app()
