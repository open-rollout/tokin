import argparse
import asyncio
import contextlib
import json
import os
import signal
from pathlib import Path

from pydantic import BaseModel, Field
from stirrup import Agent, AssistantMessage, ChatMessage, Tool
from stirrup.clients.chat_completions_client import ChatCompletionsClient
from stirrup.tools.code_backends.base import CommandResult, format_result
from stirrup.utils.logging import AgentLogger


class Command(BaseModel):
    cmd: str = Field(description="Shell command to execute with bash in the task workspace.")


class RecordedClient(ChatCompletionsClient):
    n_input_tokens = 0
    n_output_tokens = 0

    async def generate(self, messages: list[ChatMessage], tools: dict[str, Tool]) -> AssistantMessage:
        reply = await super().generate(messages, tools)
        # History metadata omits summary requests and replies removed by compaction recovery.
        self.n_input_tokens += reply.token_usage.input
        self.n_output_tokens += reply.token_usage.output
        return reply


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("instruction")
    parser.add_argument("--model", required=True)
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument("--context-window", type=int, required=True)
    parser.add_argument("--max-tokens", type=int, required=True)
    parser.add_argument("--max-turns", type=int, required=True)
    parser.add_argument("--command-timeout", type=int, required=True)
    args = parser.parse_args()
    if min(args.context_window, args.max_tokens, args.max_turns, args.command_timeout) < 1:
        parser.error("token, turn, and command budgets must be positive")
    if args.max_tokens > args.context_window:
        parser.error("max-tokens must not exceed context-window")
    task = asyncio.current_task()
    assert task is not None
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, task.cancel)
    # Commands inherit the task environment without the model endpoint and credentials.
    shell_env = {key: value for key, value in os.environ.items() if not key.startswith("OPENAI_")}

    async def execute(command: Command):
        process = await asyncio.create_subprocess_exec(
            "bash",
            "-c",
            command.cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=shell_env,
            start_new_session=True,
        )
        output = [bytearray(), bytearray()]

        async def capture(stream, buffer):
            truncated = False
            # Drain both pipes while bounding the memory a noisy command can retain.
            while chunk := await stream.read(65536):
                room = max(0, 1048576 - len(buffer))
                buffer.extend(chunk[:room])
                truncated |= len(chunk) > room
            if truncated:
                buffer.extend(b"\n[output truncated at 1 MiB]\n")

        readers = [
            asyncio.create_task(capture(process.stdout, output[0])),
            asyncio.create_task(capture(process.stderr, output[1])),
        ]
        error = None
        completed = False
        try:
            async with asyncio.timeout(args.command_timeout):
                await asyncio.gather(process.wait(), *readers)
            completed = True
        except TimeoutError:
            error = "timeout"
        finally:
            # A timed-out shell may already have exited while descendants still hold its pipes.
            if not completed:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                await process.wait()
            for reader in readers:
                reader.cancel()
            await asyncio.gather(*readers, return_exceptions=True)
        stdout, stderr = (bytes(value).decode("utf-8", errors="replace") for value in output)
        if error:
            stderr = f"Command timed out after {args.command_timeout} seconds.\n{stderr}"
        return format_result(CommandResult(process.returncode, stdout, stderr, error_kind=error))

    client = RecordedClient(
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
        finish, history, _ = await agent.run(args.instruction)
    result = {
        "finished": finish is not None,
        "n_input_tokens": client.n_input_tokens,
        "n_output_tokens": client.n_output_tokens,
    }
    (args.log_dir / "result.json").write_text(json.dumps(result, indent=2))
    (args.log_dir / "messages.json").write_text(
        json.dumps([[message.model_dump(mode="json") for message in group] for group in history], indent=2)
    )
    if finish is None:
        raise RuntimeError("Stirrup reached its turn limit without finishing")


if __name__ == "__main__":
    asyncio.run(main())
