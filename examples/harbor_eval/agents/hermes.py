from __future__ import annotations

import io
import json
import shlex
import shutil
import subprocess
import tarfile
import urllib.request
from pathlib import Path
from typing import ClassVar

import yaml
from harbor.agents.capabilities import AgentCapabilities
from harbor.agents.installed.base import with_prompt_template
from harbor.agents.installed.hermes import Hermes, HermesOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from harbor.models.trajectories import Trajectory
from pydantic import Field
from uv import find_uv_bin

from .prebuilt import Prebuilt

VERSION = "0.23.5"
COMMIT = "a428f5344f777ccafe389c79d5b09384abef1437"
PYTHON = "3.14.9"
SANDBOX = "/opt/tokin-hermes"
SUMMARY_CALL = """        response = _managed_summary_call(
            agent, api_request_id, summary_kwargs, agent._interruptible_api_call,
            retry_count=retry_count)
        return _summary_text(agent, response)"""
SUMMARY_USAGE = """        started = time.monotonic()
        response = _managed_summary_call(
            agent, api_request_id, summary_kwargs, agent._interruptible_api_call,
            retry_count=retry_count)
        from agent.turn_usage import record_response_usage
        record_response_usage(
            agent, response, messages=api_messages,
            api_call_count=agent.session_api_calls + 1,
            api_duration=time.monotonic() - started,
            compression_attempts=0, max_compression_attempts=agent.max_compression_attempts,
        )
        return _summary_text(agent, response)"""
TRUNCATED_RETURN = """        if _tv.action in ("return", "break", "continue"):
            return _verdict(_tv.action, _tv.result)"""
TRUNCATED_USAGE = """        if _tv.action in ("return", "break", "continue"):
            record_response_usage(
                agent, response, messages=api_messages, api_call_count=api_call_count,
                api_duration=api_duration, compression_attempts=compression_attempts,
                max_compression_attempts=max_compression_attempts,
            )
            return _verdict(_tv.action, _tv.result)"""


def build(root: Path) -> None:
    """Pinned upstream source and its frozen core dependencies on a relocatable CPython.

    Hermes distributes a source checkout, not a wheel. Its lock includes dependency overrides, so installing
    the complete exported closure without resolving it again preserves those overrides.
    """
    url = f"https://codeload.github.com/NousResearch/hermes-agent/tar.gz/{COMMIT}"
    with tarfile.open(fileobj=io.BytesIO(urllib.request.urlopen(url).read()), mode="r:gz") as source:
        source.extractall(root, filter="tar")
    (root / f"hermes-agent-{COMMIT}").rename(root / "source")
    # Summary calls and early truncation exits bypass the normal response-accounting stage.
    for module, before, after in (
        ("chat_completion_helpers", SUMMARY_CALL, SUMMARY_USAGE),
        ("turn_response_check", TRUNCATED_RETURN, TRUNCATED_USAGE),
    ):
        script = root / "source" / "agent" / f"{module}.py"
        text = script.read_text()
        if text.count(before) != 1:
            raise RuntimeError(f"Hermes {VERSION}'s {module} is not the one the usage patch replaces")
        script.write_text(text.replace(before, after))
    uv = find_uv_bin()
    subprocess.run([uv, "python", "install", PYTHON, "--install-dir", str(root / "pythons")], check=True)
    release = next(p for p in (root / "pythons").glob("cpython-3.14*") if p.is_dir() and not p.is_symlink())
    release.rename(root / "python")
    shutil.rmtree(root / "pythons")
    requirements = root / "requirements.txt"
    subprocess.run(
        [
            uv,
            "export",
            "--frozen",
            "--no-dev",
            "--no-emit-project",
            "--no-hashes",
            "--quiet",
            "--project",
            str(root / "source"),
            "--output-file",
            str(requirements),
        ],
        check=True,
    )
    subprocess.run(
        [
            uv,
            "pip",
            "install",
            "--python",
            str(root / "python" / "bin" / "python3"),
            "--break-system-packages",
            "--python-platform",
            "x86_64-manylinux_2_28",
            "--no-deps",
            "-r",
            str(requirements),
        ],
        check=True,
    )
    (root / "bin").mkdir()
    # sys.path is local to Hermes: terminal commands keep the task's cwd and Python environment.
    for name, entry in (
        ("hermes", "from hermes_cli.main import main; main()"),
        ("hermes-export", f"import runpy; runpy.run_path('{SANDBOX}/export.py', run_name='__main__')"),
    ):
        start = root / "bin" / name
        code = f"import sys; sys.path.insert(0, '{SANDBOX}/source'); {entry}"
        start.write_text(f'#!/bin/sh\nexec {SANDBOX}/python/bin/python3 -c {shlex.quote(code)} "$@"\n')
        start.chmod(0o755)
    shutil.copyfile(Path(__file__).with_name("hermes_export.py"), root / "export.py")


PREBUILT = Prebuilt("hermes", f"{VERSION}-{COMMIT[:12]}-usage5", SANDBOX, build)


class PrebuiltHermesOptions(HermesOptions):
    archive: str
    toolsets: str = "terminal,file"
    context_window: int = Field(default=262144, ge=64000)


class PrebuiltHermes(Hermes):
    """Hermes's CLI and Harbor trajectory conversion, served only by this trial's tokin session."""

    options_model: ClassVar[type[HermesOptions]] = PrebuiltHermesOptions
    options: PrebuiltHermesOptions
    capabilities = AgentCapabilities(atif=True, resume=True)

    async def install(self, environment: BaseEnvironment) -> None:
        await PREBUILT.carry(environment, self.options.archive)

    def get_version_command(self) -> str | None:
        return f"printf '%s\\n' {shlex.quote(VERSION + ' (' + COMMIT + ')')}"

    def _convert_hermes_session_to_atif(self, jsonl_text: str, session_id: str) -> Trajectory | None:
        sessions = [json.loads(line) for line in jsonl_text.splitlines() if line.strip()]
        trajectory = super()._convert_hermes_session_to_atif(
            json.dumps({"messages": sessions[0]["tokin_messages"]}), session_id
        )
        if trajectory and trajectory.final_metrics:
            # Session and auxiliary usage share one cumulative total for Harbor's resume delta.
            usage = sessions[0]["tokin_usage"]
            trajectory.final_metrics.total_prompt_tokens = usage["input_tokens"]
            trajectory.final_metrics.total_completion_tokens = usage["output_tokens"]
        return trajectory

    def populate_context_post_run(self, context: AgentContext) -> None:
        previous = self._reported_session_metrics
        if self._last_run_was_resume and previous is not None:
            # Compaction rotates native IDs, but usage remains cumulative within this trial's profile.
            self._reported_session_metrics = (None, previous[1], previous[2])
        super().populate_context_post_run(context)

    @with_prompt_template
    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        if self.mcp_servers:
            raise ValueError("Hermes through tokin does not support Harbor MCP servers")
        if self.skills_dir:
            raise ValueError("Hermes through tokin does not support a Harbor skills directory")
        if not self.model_name or not self.model_name.startswith("openai/"):
            raise ValueError("Hermes through tokin requires an openai/model name")
        self._last_run_was_resume = self._resume
        model = self.model_name.removeprefix("openai/")
        config = {
            "model": {
                "default": model,
                "provider": "custom",
                "api_mode": "chat_completions",
                "context_length": self.options.context_window,
            },
            "model_overrides": {"custom": {model: {"supports_reasoning": False}}},
            "memory": {"memory_enabled": False, "user_profile_enabled": False},
            "terminal": {"backend": "local", "timeout": 1200},
            "checkpoints": {"enabled": False},
        }
        env = {"HERMES_HOME": "/tmp/hermes", "TERMINAL_ENV": "local"}
        await self.exec_as_agent(
            environment,
            command=f"mkdir -p /tmp/hermes && printf '%s' {shlex.quote(yaml.safe_dump(config))} > /tmp/hermes/config.yaml",
            env=env,
            timeout_sec=10,
        )
        parts = [
            f"{SANDBOX}/bin/hermes",
            "--yolo",
            "chat",
            "-Q",
            "--provider",
            "custom",
            '--base-url "$OPENAI_API_BASE"',
            "--model",
            shlex.quote(model),
            "--toolsets",
            shlex.quote(self.options.toolsets),
            '--query="$HARBOR_INSTRUCTION"',
        ]
        if self.options.max_turns is not None:
            parts.extend(["--max-turns", str(self.options.max_turns)])
        if self._resume:
            native_session_id = getattr(self, "_native_session_id", None)
            if native_session_id is None:
                raise RuntimeError("Cannot resume Hermes without an exported native session ID")
            parts.extend(["--resume", shlex.quote(native_session_id)])
        failure: BaseException | None = None
        try:
            await self.exec_as_agent(
                environment,
                command=(
                    ': "${OPENAI_API_BASE:?required}" "${OPENAI_API_KEY:?required}" && '
                    'export OPENAI_BASE_URL="$OPENAI_API_BASE" && '
                    f"{' '.join(parts)} 2>&1 | tee /logs/agent/hermes.txt"
                ),
                env=env | {"HARBOR_INSTRUCTION": instruction},
            )
        except BaseException as error:
            failure = error
            raise
        finally:
            try:
                exported = await self.exec_as_agent(
                    environment,
                    command=f"{SANDBOX}/bin/hermes-export /logs/agent/hermes-session.jsonl",
                    env=env,
                    timeout_sec=30,
                )
                if native_session_id := self._extract_native_session_id(exported.stdout):
                    self._native_session_id = native_session_id
            except BaseException as error:
                if failure is None:
                    raise
                failure.add_note(f"Hermes session export also failed: {error}")
