from __future__ import annotations

import io
import shlex
import shutil
import subprocess
import tarfile
import urllib.request
from pathlib import Path
from typing import Annotated, ClassVar

import yaml
from harbor.agents.capabilities import AgentCapabilities
from harbor.agents.installed.base import with_prompt_template
from harbor.agents.installed.hermes import Hermes, HermesOptions
from harbor.agents.options import Cli
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from pydantic import Field
from uv import find_uv_bin

from .prebuilt import Prebuilt

VERSION = "0.23.5"
COMMIT = "a428f5344f777ccafe389c79d5b09384abef1437"
PYTHON = "3.14.9"
SANDBOX = "/opt/tokin-hermes"


def build(root: Path) -> None:
    """Pinned upstream source and its frozen dependency closure on a relocatable CPython."""
    url = f"https://codeload.github.com/NousResearch/hermes-agent/tar.gz/{COMMIT}"
    with tarfile.open(fileobj=io.BytesIO(urllib.request.urlopen(url).read()), mode="r:gz") as source:
        source.extractall(root, filter="tar")
    (root / f"hermes-agent-{COMMIT}").rename(root / "source")
    uv = find_uv_bin()
    subprocess.run([uv, "python", "install", PYTHON, "--install-dir", str(root / "pythons")], check=True)
    release = next(p for p in (root / "pythons").glob("cpython-3.14*") if p.is_dir() and not p.is_symlink())
    release.rename(root / "python")
    shutil.rmtree(root / "pythons")
    requirements = root / "requirements.txt"
    # Exporting the complete closure preserves Hermes's dependency overrides without resolving them again.
    with requirements.open("w") as output:
        subprocess.run(
            [uv, "export", "--frozen", "--no-dev", "--no-emit-project", "--no-hashes"],
            cwd=root / "source",
            stdout=output,
            check=True,
        )
    subprocess.run(
        [
            uv,
            "pip",
            "install",
            "--python",
            str(root / "python/bin/python3"),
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
    start = root / "bin/hermes"
    # sys.path is local to Hermes: terminal commands keep the task's cwd and Python environment.
    code = f"import sys; sys.path.insert(0, '{SANDBOX}/source'); from hermes_cli.main import main; main()"
    start.write_text(f'#!/bin/sh\nexec {SANDBOX}/python/bin/python3 -c {shlex.quote(code)} "$@"\n')
    start.chmod(0o755)


PREBUILT = Prebuilt("hermes", VERSION, SANDBOX, build)


class PrebuiltHermesOptions(HermesOptions):
    archive: str
    toolsets: Annotated[str, Cli("--toolsets")] = "terminal,file"
    context_window: int = Field(default=262144, ge=64000)


class PrebuiltHermes(Hermes):
    """Hermes's unpatched CLI, served only by this trial's tokin session."""

    options_model: ClassVar[type[HermesOptions]] = PrebuiltHermesOptions
    options: PrebuiltHermesOptions
    capabilities = AgentCapabilities(atif=True)

    async def install(self, environment: BaseEnvironment) -> None:
        await PREBUILT.carry(environment, self.options.archive)

    def get_version_command(self) -> str:
        return f"printf '%s\\n' {shlex.quote(VERSION + ' (' + COMMIT + ')')}"

    @with_prompt_template
    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        if not self.model_name:
            raise ValueError("Hermes through tokin requires a model name")
        model = self.model_name
        config = {
            "model": {
                "default": model,
                "provider": "custom",
                "api_mode": "chat_completions",
                "context_length": self.options.context_window,
            },
            "model_overrides": {"custom": {model: {"supports_reasoning": False}}},
            "memory": {"memory_enabled": False, "user_profile_enabled": False},
            "terminal": {"backend": "local"},
            "checkpoints": {"enabled": False},
        }
        env = {"HERMES_HOME": "/tmp/hermes", "TERMINAL_ENV": "local", "HARBOR_INSTRUCTION": instruction}
        await self.exec_as_agent(
            environment,
            command=f"mkdir -p /tmp/hermes && printf '%s' {shlex.quote(yaml.safe_dump(config))} > /tmp/hermes/config.yaml",
            env=env,
            timeout_sec=10,
        )
        try:
            await self.exec_as_agent(
                environment,
                command=(
                    ': "${OPENAI_API_BASE:?required}" "${OPENAI_API_KEY:?required}" && '
                    f'{SANDBOX}/bin/hermes --yolo chat -Q --provider custom --base-url "$OPENAI_API_BASE" '
                    f'--model {shlex.quote(model)} {self.build_cli_flags()} --query="$HARBOR_INSTRUCTION" '
                    "2>&1 | tee /logs/agent/hermes.txt"
                ),
                env=env,
            )
        finally:
            await self.exec_as_agent(
                environment,
                command=f"{SANDBOX}/bin/hermes sessions export /logs/agent/hermes-session.jsonl --source oneshot",
                env=env,
                timeout_sec=30,
            )
