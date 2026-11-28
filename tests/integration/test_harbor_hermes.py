import asyncio
import io
import json
import os
import runpy
import shlex
import sys
import tarfile
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

pytest.importorskip("harbor")

from harbor.agents.installed.base import NonZeroAgentExitCodeError
from harbor.models.agent.context import AgentContext
from harbor.models.task.config import MCPServerConfig

from examples.harbor_eval.agents.hermes import COMMIT, SANDBOX, PrebuiltHermes, build

pytestmark = pytest.mark.integration


class ShellEnvironment:
    def __init__(self, root: Path, endpoint: str | None, fail: bool = False):
        self.root = root
        self.env = {
            "PATH": os.environ["PATH"],
            "OPENAI_API_KEY": "session-key",
            "FAIL": str(int(fail)),
            "EXPORT_FAIL": "0",
        }
        if endpoint:
            self.env["OPENAI_API_BASE"] = endpoint

    async def exec(self, command, env=None, **kwargs):
        command = command.replace(SANDBOX, str(self.root)).replace("/tmp/hermes", str(self.root / "home"))
        command = command.replace("/logs/agent", str(self.root / "logs"))
        env = {key: value.replace("/tmp/hermes", str(self.root / "home")) for key, value in (env or {}).items()}
        process = await asyncio.create_subprocess_exec(
            "bash",
            "-c",
            command,
            env=self.env | env,
            cwd=self.root,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await process.communicate()
        return SimpleNamespace(return_code=process.returncode, stdout=stdout.decode(), stderr=stderr.decode())


@pytest.fixture
def shell(tmp_path):
    (tmp_path / "bin").mkdir()
    (tmp_path / "logs").mkdir()
    script = tmp_path / "cli.py"
    script.write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "if 'chat' in sys.argv:\n"
        "    config = Path(os.environ['HERMES_HOME']) / 'config.yaml'\n"
        "    config.with_name('invocation.json').write_text(json.dumps({'argv': sys.argv[1:], "
        "'instruction': os.environ['HARBOR_INSTRUCTION'], 'base_url': os.environ['OPENAI_BASE_URL'], 'config': config.read_text()}))\n"
        "    print('upstream output')\n"
        "    sys.exit(17 if os.environ['FAIL'] == '1' else 0)\n"
        "sys.exit(23) if os.environ['EXPORT_FAIL'] == '1' else None\n"
        "print(json.dumps({'id': 'native-session', 'messages': []}))\n"
        "Path(sys.argv[1]).write_text(json.dumps({'id': 'native-session', 'messages': []}) + '\\n')\n"
    )
    for name in ("hermes", "hermes-export"):
        cli = tmp_path / "bin" / name
        cli.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(script))} "$@"\n')
        cli.chmod(0o755)
    return tmp_path


async def test_run_uses_trial_endpoint_and_preserves_instruction(shell):
    agent = PrebuiltHermes(logs_dir=shell / "logs", model_name="openai/policy", archive="unused", max_turns=7)
    instruction = "-q 'quotes'\n$(touch forbidden); a&b"
    environment = ShellEnvironment(shell, "http://localhost:8000/sessions/trial/v1")
    await agent.run(instruction, environment, AgentContext())
    sent = json.loads((shell / "home" / "invocation.json").read_text())
    assert sent["instruction"] == instruction
    assert sent["base_url"] == environment.env["OPENAI_API_BASE"]
    config = yaml.safe_load(sent["config"])
    assert config["model"]["context_length"] == 262144
    assert config["model_overrides"]["custom"]["policy"]["supports_reasoning"] is False
    assert "reasoning_effort" not in config.get("agent", {})
    args = sent["argv"]
    assert args[args.index("--provider") + 1] == "custom"
    assert args[args.index("--model") + 1] == "policy"
    assert args[args.index("--toolsets") + 1] == "terminal,file"
    assert args[args.index("--max-turns") + 1] == "7"
    assert f"--query={instruction}" in args
    assert not (shell / "forbidden").exists()
    assert (shell / "logs" / "hermes.txt").read_text() == "upstream output\n"
    assert agent._native_session_id == "native-session"


async def test_run_preserves_cli_failure_through_tee_and_exports(shell):
    agent = PrebuiltHermes(logs_dir=shell / "logs", model_name="openai/policy", archive="unused")
    with pytest.raises(NonZeroAgentExitCodeError, match="17"):
        await agent.run("hello", ShellEnvironment(shell, "http://localhost:8000/v1", fail=True), AgentContext())
    assert (shell / "logs" / "hermes-session.jsonl").is_file()


async def test_run_refuses_missing_session_endpoint(shell):
    agent = PrebuiltHermes(logs_dir=shell / "logs", model_name="openai/policy", archive="unused")
    with pytest.raises(NonZeroAgentExitCodeError, match="OPENAI_API_BASE"):
        await agent.run("hello", ShellEnvironment(shell, None), AgentContext())
    assert not (shell / "home" / "invocation.json").exists()


async def test_run_refuses_resume_without_native_session(shell):
    agent = PrebuiltHermes(logs_dir=shell / "logs", model_name="openai/policy", archive="unused")
    agent._resume = True
    with pytest.raises(RuntimeError, match="exported native session ID"):
        await agent.run("hello", ShellEnvironment(shell, "http://localhost:8000/v1"), AgentContext())


async def test_run_keeps_primary_failure_when_export_fails(shell):
    agent = PrebuiltHermes(logs_dir=shell / "logs", model_name="openai/policy", archive="unused")
    environment = ShellEnvironment(shell, "http://localhost:8000/v1", fail=True)
    environment.env["EXPORT_FAIL"] = "1"
    with pytest.raises(NonZeroAgentExitCodeError, match="exit 17") as caught:
        await agent.run("hello", environment, AgentContext())
    assert "exit 23" in caught.value.__notes__[0]


async def test_run_refuses_export_failure_after_success(shell):
    agent = PrebuiltHermes(logs_dir=shell / "logs", model_name="openai/policy", archive="unused")
    environment = ShellEnvironment(shell, "http://localhost:8000/v1")
    environment.env["EXPORT_FAIL"] = "1"
    with pytest.raises(NonZeroAgentExitCodeError, match="exit 23"):
        await agent.run("hello", environment, AgentContext())


def test_context_window_refuses_below_upstream_minimum(shell):
    with pytest.raises(ValueError, match="greater than or equal to 64000"):
        PrebuiltHermes(logs_dir=shell / "logs", model_name="openai/policy", archive="unused", context_window=4096)


def test_native_session_usage_populates_context_and_resume_delta(shell):
    agent = PrebuiltHermes(logs_dir=shell / "logs", model_name="openai/policy", archive="unused")
    session = {
        "id": "native-id",
        "input_tokens": 200,
        "output_tokens": 40,
        "tokin_usage": {"input_tokens": 350, "output_tokens": 70},
        "messages": [
            {"role": "user", "content": "write the file", "token_count": None},
            {"role": "assistant", "content": "done", "token_count": 20},
        ],
    }
    session["tokin_messages"] = session["messages"]
    path = shell / "logs" / "hermes-session.jsonl"
    ancestor = {**session, "id": "compression-ancestor", "input_tokens": 100, "output_tokens": 20}
    path.write_text("\n".join(json.dumps(row) for row in (session, ancestor)) + "\n")
    context = AgentContext()
    agent.populate_context_post_run(context)
    assert (context.n_input_tokens, context.n_output_tokens) == (350, 70)
    agent._last_run_was_resume = True
    session.update(
        id="compacted-native-id",
        input_tokens=300,
        output_tokens=60,
        tokin_usage={"input_tokens": 500, "output_tokens": 100},
    )
    path.write_text("\n".join(json.dumps(row) for row in (session, ancestor)) + "\n")
    agent.populate_context_post_run(context)
    assert (context.n_input_tokens, context.n_output_tokens) == (150, 30)


def test_trajectory_uses_the_native_display_projection(shell):
    agent = PrebuiltHermes(logs_dir=shell / "logs", model_name="openai/policy", archive="unused")
    first = {"role": "user", "content": "original"}
    retained = {"role": "assistant", "content": "retained answer"}
    latest = {"role": "assistant", "content": "new answer"}
    rows = [
        {
            "id": "child",
            "messages": [retained, latest],
            "tokin_messages": [first, retained, latest],
            "tokin_usage": {"input_tokens": 350, "output_tokens": 70},
        },
        {"id": "parent", "messages": [first, retained]},
    ]
    trajectory = agent._convert_hermes_session_to_atif("\n".join(json.dumps(row) for row in rows), "trial")
    assert trajectory is not None
    assert [step.message for step in trajectory.steps] == ["original", "retained answer", "new answer"]


@pytest.mark.parametrize("failure", [None, "flush", "empty"])
def test_export_includes_auxiliary_usage_once(tmp_path, monkeypatch, capsys, failure):
    from examples.harbor_eval.agents import hermes

    rows = [
        {"id": "tip", "input_tokens": 100, "output_tokens": 20, "cache_read_tokens": 20, "cache_write_tokens": 5},
        {"id": "root", "input_tokens": 80, "output_tokens": 10, "cache_read_tokens": 10, "cache_write_tokens": 0},
    ]

    def export_all(source, **projection):
        assert source == "oneshot"
        assert projection == {"include_compacted": True, "include_inactive": True}
        return [] if failure == "empty" else rows

    def auxiliary_usage_by_model_task(*, started_after):
        assert started_after == 0
        return [
            {"input_tokens": 40, "output_tokens": 8, "cache_read_tokens": 5},
            {"input_tokens": 7, "output_tokens": 2, "cache_read_tokens": 3},
        ]

    transcript = {"role": "assistant", "content": "current display"}

    def read_transcript(session_id, request):
        assert session_id == "tip"
        assert request.view == "display" and request.include_lineage
        return [SimpleNamespace(as_wire_row=lambda: transcript)]

    store = SimpleNamespace(
        usage=SimpleNamespace(flush_usage=lambda: failure != "flush"),
        maintenance=SimpleNamespace(export_all=export_all),
        usage_analytics=SimpleNamespace(auxiliary_usage_by_model_task=auxiliary_usage_by_model_task),
        messages=SimpleNamespace(read_transcript=read_transcript),
    )
    monkeypatch.setitem(
        sys.modules,
        "persistence.conversation.messages",
        SimpleNamespace(TranscriptRead=SimpleNamespace, TranscriptView=SimpleNamespace(DISPLAY="display")),
    )
    monkeypatch.setitem(
        sys.modules,
        "hermes_cli.session_export",
        SimpleNamespace(
            export_projection=lambda shown: {"include_compacted": not shown, "include_inactive": not shown},
            to_legacy_export_dict=lambda row: dict(row),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "persistence_assembly",
        SimpleNamespace(open_persistence=lambda scope: nullcontext(store), profile_scope=lambda: "trial"),
    )
    output = tmp_path / "sessions.jsonl"
    monkeypatch.setattr(sys, "argv", ["export.py", str(output)])
    if failure:
        message = "usage did not finish persisting" if failure == "flush" else "no oneshot session"
        with pytest.raises(RuntimeError, match=message):
            runpy.run_path(str(Path(hermes.__file__).with_name("hermes_export.py")))
        assert not output.exists()
    else:
        runpy.run_path(str(Path(hermes.__file__).with_name("hermes_export.py")))
        exported = [json.loads(line) for line in output.read_text().splitlines()]
        assert exported == [
            {**rows[0], "tokin_usage": {"input_tokens": 270, "output_tokens": 40}, "tokin_messages": [transcript]},
            rows[1],
        ]
        assert json.loads(capsys.readouterr().out) == {"id": "tip"}


def test_build_refuses_changed_summary_accounting_site(tmp_path, monkeypatch):
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w:gz") as archive:
        member = tarfile.TarInfo(f"hermes-agent-{COMMIT}/agent/chat_completion_helpers.py")
        member.size = len(b"changed upstream source")
        archive.addfile(member, io.BytesIO(b"changed upstream source"))
    data.seek(0)
    monkeypatch.setattr("urllib.request.urlopen", lambda url: data)
    with pytest.raises(RuntimeError, match="chat_completion_helpers is not the one the usage patch replaces"):
        build(tmp_path)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"mcp_servers": [MCPServerConfig(name="extra", transport="stdio", command="false")]}, "Harbor MCP servers"),
        ({"skills_dir": "/skills"}, "Harbor skills directory"),
    ],
)
async def test_run_refuses_unsupported_harbor_extensions(shell, kwargs, message):
    agent = PrebuiltHermes(logs_dir=shell / "logs", model_name="openai/policy", archive="unused", **kwargs)
    with pytest.raises(ValueError, match=message):
        await agent.run("hello", ShellEnvironment(shell, "http://localhost:8000/v1"), AgentContext())
    assert not (shell / "home").exists()
