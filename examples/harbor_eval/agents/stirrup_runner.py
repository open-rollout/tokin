import argparse
import asyncio
import contextlib
import os
import signal

from pydantic import BaseModel, Field
from stirrup import Agent, Tool
from stirrup.clients.chat_completions_client import ChatCompletionsClient
from stirrup.tools.code_backends.base import CommandResult, format_result
from stirrup.utils.logging import AgentLogger


class Command(BaseModel):
    cmd: str = Field(description="Shell command to execute with bash in the task workspace.")


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("instruction")
    parser.add_argument("--model", required=True)
    parser.add_argument("--context-window", type=int, required=True)
    parser.add_argument("--max-tokens", type=int, required=True)
    parser.add_argument("--max-turns", type=int, required=True)
    parser.add_argument("--command-timeout", type=int, required=True)
    args = parser.parse_args()
    task = asyncio.current_task()
    assert task is not None
    # SIGTERM must cancel the task so cleanup kills commands in their separate process groups.
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, task.cancel)
    # Commands inherit the task environment without the model endpoint and credentials.
    shell_env = {key: value for key, value in os.environ.items() if not key.startswith("OPENAI_")}

    async def execute(command: Command):
        process = await asyncio.create_subprocess_shell(
            command.cmd,
            executable="/bin/bash",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=shell_env,
            start_new_session=True,
        )
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), args.command_timeout)
            result = CommandResult(process.returncode, stdout.decode(errors="replace"), stderr.decode(errors="replace"))
        except BaseException as exc:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            await process.wait()
            if not isinstance(exc, TimeoutError):
                raise
            result = CommandResult(
                process.returncode, "", f"Command timed out after {args.command_timeout} seconds.", "timeout"
            )
        return format_result(result)

    client = ChatCompletionsClient(
        model=args.model,
        base_url=os.environ["OPENAI_BASE_URL"],
        api_key=os.environ["OPENAI_API_KEY"],
        max_tokens=args.max_tokens,
        context_window_tokens=args.context_window,
        max_retries=0,
    )
    # Stirrup 0.2.2 has no public close method; its OpenAI client owns the connections.
    async with client._client:
        agent = Agent(
            client=client,
            name="stirrup",
            max_turns=args.max_turns,
            tools=[
                Tool(
                    name="code_exec",
                    description="Run a bash command in the task workspace.",
                    parameters=Command,
                    executor=execute,
                )
            ],
            system_prompt=(
                "You are a coding agent in a task sandbox. Use code_exec to inspect and modify files, "
                "test your changes, and call finish when done. Commands run in the task's working directory."
            ),
            logger=AgentLogger(show_spinner=False),
        )
        finish, _, _ = await agent.run(args.instruction)
    if finish is None:
        raise RuntimeError("Stirrup reached its turn limit without finishing")


if __name__ == "__main__":
    asyncio.run(main())
