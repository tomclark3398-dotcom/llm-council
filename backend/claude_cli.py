"""Queries Claude models through the locally installed Claude Code CLI."""

import asyncio
import json
import os
import shutil
from typing import List, Dict, Any, Optional

# Plain chat only: no tools, no session files, and no user settings, so a
# gateway or model remap configured for Claude Code does not apply here.
CLI_ARGS = [
    "-p",
    "--output-format", "json",
    "--setting-sources", "",
    "--safe-mode",
    "--disable-slash-commands",
    "--tools", "",
    "--no-session-persistence",
    "--system-prompt", "You are a helpful assistant.",
]


async def query_model(
    model: str,
    messages: List[Dict[str, str]],
    timeout: float = 300.0
) -> Optional[Dict[str, Any]]:
    """
    Query a single model via the Claude Code CLI.

    Args:
        model: Claude model alias or full name (e.g., "opus")
        messages: List of message dicts with 'role' and 'content'
        timeout: Request timeout in seconds

    Returns:
        Response dict with 'content', or None if failed
    """
    try:
        cli = shutil.which("claude")
        if cli is None:
            raise RuntimeError("Claude Code CLI ('claude') not found on PATH")

        # An inherited API key would be billed instead of using the claude.ai login.
        env = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC_")}
        process = await asyncio.create_subprocess_exec(
            cli, *CLI_ARGS, "--model", model,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )
        prompt = "\n\n".join(m["content"] for m in messages)
        try:
            stdout, stderr = await asyncio.wait_for(
                process.communicate(prompt.encode("utf-8")), timeout
            )
        except asyncio.TimeoutError:
            # shortcut: on Windows this ends only the npm claude.cmd wrapper and the
            # request finishes unseen, use a process-tree kill if timeouts get common
            process.kill()
            raise RuntimeError(f"timed out after {timeout:.0f}s")

        try:
            data = json.loads(stdout)
        except ValueError:
            raise RuntimeError((stderr or stdout).decode("utf-8", "replace").strip())
        if data.get("is_error") or not data.get("result"):
            raise RuntimeError(data.get("result") or data.get("subtype"))

        return {'content': data["result"]}

    except Exception as e:
        print(f"Error querying model {model}: {e}")
        return None


async def query_models_parallel(
    models: List[str],
    messages: List[Dict[str, str]]
) -> Dict[str, Optional[Dict[str, Any]]]:
    """
    Query multiple models in parallel.

    Args:
        models: List of Claude model aliases or full names
        messages: List of message dicts to send to each model

    Returns:
        Dict mapping model identifier to response dict (or None if failed)
    """
    # Create tasks for all models
    tasks = [query_model(model, messages) for model in models]

    # Wait for all to complete
    responses = await asyncio.gather(*tasks)

    # Map models to their responses
    return {model: response for model, response in zip(models, responses)}
