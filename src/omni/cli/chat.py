from typing import Optional
import json
import typer
from omni.config import load_config
from omni.providers.llm.dispatch import get_llm_provider
from omni.types import ChatMessage

chat_app = typer.Typer()


@chat_app.callback(invoke_without_command=True)
def chat(
    ctx: typer.Context,
    message: str = typer.Argument(..., help="Message to send"),
    engine: str = typer.Option("ollama", "--engine", "-e", help="LLM engine: ollama, vllm, sglang, litellm, remote"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Model name override"),
    system: Optional[str] = typer.Option(None, "--system", "-s", help="System prompt"),
):
    config = load_config(ctx.obj.get("config_path"))
    provider = get_llm_provider(engine, config)
    messages = []
    if system:
        messages.append(ChatMessage(role="system", content=system))
    messages.append(ChatMessage(role="user", content=message))
    kwargs = {}
    if model:
        kwargs["model"] = model

    result = provider.chat(messages, **kwargs)

    if ctx.obj.get("output") == "json":
        typer.echo(json.dumps({
            "role": result.message.role,
            "content": result.message.content,
            "model": result.model,
            "usage": result.usage,
        }, ensure_ascii=False))
    else:
        typer.echo(result.message.content)
