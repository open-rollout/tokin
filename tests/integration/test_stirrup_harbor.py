import asyncio
import contextlib
import importlib
import importlib.util
import json
import os
import signal
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.timeout(30)]
EXAMPLES = Path(__file__).parents[2] / "examples" / "harbor_eval"


@pytest.fixture
def adapter(monkeypatch):
    pytest.importorskip("harbor")
    monkeypatch.syspath_prepend(str(EXAMPLES))
    return importlib.import_module("agents.stirrup")


@pytest.fixture
async def runner(monkeypatch, tmp_path):
    pytest.importorskip("stirrup")
    from stirrup import AssistantMessage, TokenUsage

    spec = importlib.util.spec_from_file_location("stirrup_harbor_runner", EXAMPLES / "agents" / "stirrup_runner.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    monkeypatch.chdir(tmp_path)
    logs = tmp_path / "logs"
    logs.mkdir()
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:1/sessions/test/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "private-test-key")
    monkeypatch.setenv("OPENAI_OTHER", "private-test-option")
    monkeypatch.setenv("STIRRUP_TEST_TASK_ENV", "task-value")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(EXAMPLES / "agents" / "stirrup_runner.py"),
            "--model",
            "policy",
            "--log-dir",
            str(logs),
            "--context-window",
            "4096",
            "--max-tokens",
            "128",
            "--max-turns",
            "4",
            "--command-timeout",
            "1",
            "--",
            "task",
        ],
    )
    state = SimpleNamespace(module=module, logs=logs, action=None, finish=object(), children=[])

    class ControlledAgent:
        def __init__(self, *, client, tools, **kwargs):
            state.client = client
            state.execute = tools[0].executor

        async def run(self, instruction):
            state.instruction = instruction
            if state.action is not None:
                await state.action()
            reply = await state.client.generate([], {})
            return state.finish, [[reply]], {"token_usage": [reply.token_usage]}

    monkeypatch.setattr(module, "Agent", ControlledAgent)
    monkeypatch.setattr(
        module.ChatCompletionsClient,
        "generate",
        AsyncMock(return_value=AssistantMessage(token_usage=TokenUsage(input=7, answer=4, reasoning=2))),
    )
    previous = signal.getsignal(signal.SIGTERM)
    try:
        yield state
    finally:
        asyncio.get_running_loop().remove_signal_handler(signal.SIGTERM)
        signal.signal(signal.SIGTERM, previous)
        for pid in state.children:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"context_window": 0}, "context_window"),
        ({"max_tokens": 4097}, "must not exceed context_window"),
        ({"max_turns": True}, "max_turns"),
        ({"command_timeout": 0}, "command_timeout"),
    ],
)
def test_stirrup_harbor_refuses_invalid_options(adapter, updates, message):
    from pydantic import ValidationError

    options = {"archive": "agent.tar.gz", "context_window": 4096, "max_tokens": 128}
    with pytest.raises(ValidationError, match=message):
        adapter.PrebuiltStirrupOptions(**(options | updates))


@pytest.mark.parametrize("missing", ["model", "base_url", "api_key"])
async def test_stirrup_harbor_refuses_missing_connection(adapter, tmp_path, monkeypatch, missing):
    for key in ("OPENAI_BASE_URL", "OPENAI_API_BASE", "OPENAI_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    values = {"model": "openai/policy", "base_url": "http://localhost:8000/sessions/test/v1", "api_key": "test-key"}
    values[missing] = None
    env = {
        key: value
        for key, value in {"OPENAI_BASE_URL": values["base_url"], "OPENAI_API_KEY": values["api_key"]}.items()
        if value is not None
    }
    agent = adapter.PrebuiltStirrup(
        logs_dir=tmp_path,
        model_name=values["model"],
        archive="agent.tar.gz",
        context_window=4096,
        max_tokens=128,
        extra_env=env,
    )
    environment = SimpleNamespace(exec=AsyncMock())
    with pytest.raises(ValueError, match="Stirrup requires"):
        await agent.run("task", environment, SimpleNamespace())
    environment.exec.assert_not_awaited()


async def test_stirrup_harbor_quotes_instruction_in_executed_command(adapter, monkeypatch, tmp_path):
    sandbox = tmp_path / "sandbox"
    python = sandbox / "python" / "bin" / "python3"
    python.parent.mkdir(parents=True)
    python.symlink_to(sys.executable)
    (sandbox / "run.py").write_text(
        "import json,sys\nfrom pathlib import Path\n"
        "args=sys.argv[1:]\nlogs=Path(args[args.index('--log-dir')+1])\n"
        "(logs/'argv.json').write_text(json.dumps(args))\n"
    )
    monkeypatch.setattr(adapter, "SANDBOX", str(sandbox))
    logs = tmp_path / "logs with spaces"
    instruction = "-leading 'quoted'\n$(touch PWNED) `touch PWNED`; echo injected"

    async def execute(command, **kwargs):
        process = await asyncio.create_subprocess_exec(
            "bash",
            "-c",
            command,
            cwd=tmp_path,
            env=os.environ | kwargs["env"],
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        out, err = await process.communicate()
        return SimpleNamespace(return_code=process.returncode, stdout=out.decode(), stderr=err.decode())

    agent = adapter.PrebuiltStirrup(
        logs_dir=tmp_path,
        environment_logs_dir=logs,
        model_name="openai/policy",
        archive="agent.tar.gz",
        context_window=4096,
        max_tokens=128,
        extra_env={"OPENAI_BASE_URL": "http://localhost:8000/sessions/test/v1", "OPENAI_API_KEY": "test-key"},
    )
    await agent.run(instruction, SimpleNamespace(exec=execute), SimpleNamespace())
    args = json.loads((logs / "argv.json").read_text())
    assert args[-2:] == ["--", instruction]
    assert args[args.index("--context-window") + 1] == "4096"
    assert not (tmp_path / "PWNED").exists()


def test_stirrup_harbor_reads_native_usage(adapter, tmp_path):
    from harbor.models.agent.context import AgentContext

    agent = adapter.PrebuiltStirrup(logs_dir=tmp_path, archive="agent.tar.gz", context_window=4096, max_tokens=128)
    context = AgentContext(metadata={"retained": True})
    agent.populate_context_post_run(context)
    assert context.n_input_tokens is None and context.n_output_tokens is None
    (tmp_path / "result.json").write_text(json.dumps({"n_input_tokens": 7, "n_output_tokens": 6, "finished": False}))
    agent.populate_context_post_run(context)
    assert (context.n_input_tokens, context.n_output_tokens) == (7, 6)
    assert context.metadata == {"retained": True, "stirrup_finished": False}


async def test_stirrup_runner_counts_replies_outside_returned_history(runner):
    async def action():
        await runner.client.generate([], {})

    runner.action = action
    await runner.module.main()
    result = json.loads((runner.logs / "result.json").read_text())
    assert (result["n_input_tokens"], result["n_output_tokens"]) == (14, 12)


async def test_stirrup_shell_uses_task_workspace_and_environment(runner, tmp_path):
    async def action():
        script = 'printf \'%s\\n\' "$PWD" "${OPENAI_API_KEY-unset}" "${OPENAI_OTHER-unset}" "$STIRRUP_TEST_TASK_ENV"; printf saved > task-file; printf absolute > '
        result = await runner.execute(runner.module.Command(cmd=script + str(tmp_path / "absolute-file")))
        assert str(tmp_path) in result.content and "task-value" in result.content
        assert "unset\nunset" in result.content
        assert "private-test" not in result.content

    runner.action = action
    await runner.module.main()
    assert (tmp_path / "task-file").read_text() == "saved"
    assert (tmp_path / "absolute-file").read_text() == "absolute"
    assert runner.client._client.is_closed()
    assert json.loads((runner.logs / "result.json").read_text()) == {
        "finished": True,
        "n_input_tokens": 7,
        "n_output_tokens": 6,
    }


async def test_stirrup_shell_reports_nonzero_exit(runner):
    async def action():
        result = await runner.execute(runner.module.Command(cmd="printf problem >&2; exit 7"))
        assert "<exit_code>7</exit_code>" in result.content and "problem" in result.content

    runner.action = action
    await runner.module.main()


@pytest.mark.parametrize("interruption", ["timeout", "cancel", "pipe-holder"])
async def test_stirrup_shell_cleans_up_descendants(runner, tmp_path, interruption):
    async def action():
        command = "sleep 30 & echo $! > child.pid"
        if interruption != "pipe-holder":
            command += "; wait"
        task = asyncio.create_task(runner.execute(runner.module.Command(cmd=command)))
        try:
            async with asyncio.timeout(5):
                while not (tmp_path / "child.pid").exists():  # noqa: ASYNC110  # The shell writes this file.
                    await asyncio.sleep(0.01)
            pid = int((tmp_path / "child.pid").read_text())
            runner.children.append(pid)
            if interruption == "cancel":
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                result = await task
                assert "<error_kind>timeout</error_kind>" in result.content
            async with asyncio.timeout(3):
                while True:
                    try:
                        os.kill(pid, 0)
                    except ProcessLookupError:
                        break
                    await asyncio.sleep(0.02)
        finally:
            if not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task

    runner.action = action
    await runner.module.main()


async def test_stirrup_shell_bounds_noisy_output(runner, monkeypatch):
    format_result = runner.module.format_result

    def bounded(result):
        marker = "\n[output truncated at 1 MiB]\n"
        for value in (result.stdout, result.stderr):
            assert value.endswith(marker) and len(value.removesuffix(marker)) == 1048576
        return format_result(result)

    monkeypatch.setattr(runner.module, "format_result", bounded)

    async def action():
        command = "head -c 3145728 /dev/zero | tr '\\0' x; head -c 3145728 /dev/zero | tr '\\0' y >&2"
        result = await runner.execute(runner.module.Command(cmd=command))
        assert "<exit_code>0</exit_code>" in result.content
        assert "xxx" in result.content and "yyy" in result.content
        assert len(result.content) < 100000

    runner.action = action
    await runner.module.main()


async def test_stirrup_runner_saves_turn_exhaustion_and_closes_client(runner):
    runner.finish = None
    with pytest.raises(RuntimeError, match="turn limit"):
        await runner.module.main()
    assert runner.client._client.is_closed()
    assert json.loads((runner.logs / "result.json").read_text())["finished"] is False
    assert json.loads((runner.logs / "messages.json").read_text())[0][0]["role"] == "assistant"


async def test_stirrup_runner_closes_client_on_generation_failure(runner):
    async def action():
        raise RuntimeError("injected generation failure")

    runner.action = action
    with pytest.raises(RuntimeError, match="injected generation failure"):
        await runner.module.main()
    assert runner.client._client.is_closed()
    assert not (runner.logs / "result.json").exists()
