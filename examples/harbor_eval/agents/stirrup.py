from __future__ import annotations

import json
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Annotated, ClassVar

from harbor.agents.installed.base import BaseInstalledAgent, with_prompt_template
from harbor.agents.model_connection import ModelConnectionSpec
from harbor.agents.options import Cli, InstalledAgentOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from pydantic import Field, model_validator
from uv import find_uv_bin

from .prebuilt import Prebuilt

VERSION = "0.2.2"
SANDBOX = "/opt/tokin-stirrup"


def build(root: Path) -> None:
    uv = find_uv_bin()
    subprocess.run([uv, "python", "install", "3.12", "--install-dir", str(root / "pythons")], check=True)
    release = next(p for p in (root / "pythons").glob("cpython-3.12*") if p.is_dir() and not p.is_symlink())
    release.rename(root / "python")
    shutil.rmtree(root / "pythons")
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
            f"stirrup=={VERSION}",
        ],
        check=True,
    )
    shutil.copyfile(Path(__file__).with_name("stirrup_runner.py"), root / "run.py")


PREBUILT = Prebuilt("stirrup", f"{VERSION}-usage1", SANDBOX, build)


class PrebuiltStirrupOptions(InstalledAgentOptions):
    archive: str
    context_window: Annotated[int, Field(gt=0, strict=True), Cli("--context-window")]
    max_tokens: Annotated[int, Field(gt=0, strict=True), Cli("--max-tokens")] = 8192
    max_turns: Annotated[int, Field(gt=0, strict=True), Cli("--max-turns")] = 200
    command_timeout: Annotated[int, Field(gt=0, strict=True), Cli("--command-timeout")] = 1200

    @model_validator(mode="after")
    def token_budget_fits(self) -> PrebuiltStirrupOptions:
        if self.max_tokens > self.context_window:
            raise ValueError("max_tokens must not exceed context_window")
        return self


class PrebuiltStirrup(BaseInstalledAgent):
    """Stirrup's text Chat Completions client and shell tool, running in Harbor's task workspace."""

    options_model: ClassVar[type[InstalledAgentOptions]] = PrebuiltStirrupOptions
    options: PrebuiltStirrupOptions
    MODEL_CONNECTION: ClassVar[ModelConnectionSpec] = ModelConnectionSpec(
        default_provider="openai",
        api_key_envs=("OPENAI_API_KEY",),
        base_url_envs=("OPENAI_BASE_URL", "OPENAI_API_BASE"),
        passthrough=True,
    )

    @staticmethod
    def name() -> str:
        return "stirrup"

    async def install(self, environment: BaseEnvironment) -> None:
        await PREBUILT.carry(environment, self.options.archive)

    def get_version_command(self) -> str:
        return f"{SANDBOX}/python/bin/python3 -c 'from importlib.metadata import version; print(version(\"stirrup\"))'"

    @with_prompt_template
    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        access = self.model_connection
        if not self.model_name or not access.configured_base_url or not access.api_key:
            raise ValueError("Stirrup requires a model, OPENAI_BASE_URL or OPENAI_API_BASE, and OPENAI_API_KEY")
        logs = shlex.quote(str(self.environment_logs_dir))
        await self.exec_as_agent(
            environment,
            command=(
                f"mkdir -p {logs} && {SANDBOX}/python/bin/python3 {SANDBOX}/run.py "
                f"--model {shlex.quote(self.model_name)} --log-dir {logs} {self.build_cli_flags()} "
                f"-- {shlex.quote(instruction)} 2>&1 | tee {logs}/stirrup.txt"
            ),
            env={"OPENAI_BASE_URL": access.configured_base_url, "OPENAI_API_KEY": access.api_key},
        )

    def populate_context_post_run(self, context: AgentContext) -> None:
        path = self.logs_dir / "result.json"
        # An interrupted request can exit before Stirrup returns its usage.
        if path.exists():
            result = json.loads(path.read_text())
            context.n_input_tokens = result["n_input_tokens"]
            context.n_output_tokens = result["n_output_tokens"]
            context.metadata = {**(context.metadata or {}), "stirrup_finished": result["finished"]}
