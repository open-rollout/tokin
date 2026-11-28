import importlib
import os
import sys
from pathlib import Path

import pytest

from tokin import Session
from tokin.rollout import FinishReason

pytestmark = [
    pytest.mark.integration,
    pytest.mark.timeout(600),
    # Harbor 0.24's Trial.run calls this deprecated property itself.
    pytest.mark.filterwarnings(r"ignore:Task\.checksum will be deprecated soon\..*:DeprecationWarning"),
    pytest.mark.skipif(
        sys.platform != "linux" or not os.environ.get("TOKIN_TEST_BIND"),
        reason="requires Linux Docker and TOKIN_TEST_BIND reachable from its containers",
    ),
]


@pytest.fixture(scope="session")
def stirrup_archive(tmp_path_factory):
    pytest.importorskip("harbor")
    examples = str(Path(__file__).parents[2] / "examples" / "harbor_eval")
    sys.path.insert(0, examples)
    try:
        module = importlib.import_module("agents.stirrup")
        cache = (
            Path(os.environ["TOKIN_HARBOR_CACHE"])
            if "TOKIN_HARBOR_CACHE" in os.environ
            else tmp_path_factory.mktemp("archives")
        )
        cache.mkdir(parents=True, exist_ok=True)
        yield module.PREBUILT.path(cache)
    finally:
        sys.path.remove(examples)


@pytest.mark.parametrize("case", ["success", "one-turn-budget", "length"])
async def test_stirrup_harbor_trial_records_native_tokens(stirrup_archive, live, tmp_path, case):
    from harbor.models.trial.config import AgentConfig, EnvironmentConfig, TaskConfig, TrialConfig
    from harbor.trial.trial import Trial

    task = tmp_path / "task"
    (task / "environment").mkdir(parents=True)
    (task / "tests").mkdir()
    (task / "instruction.md").write_text(
        "Call code_exec with cmd='echo 42 > /app/answer.txt'. Then call finish with reason \"done\" and paths=[]."
    )
    (task / "environment" / "Dockerfile").write_text("FROM ubuntu:24.04\nRUN mkdir -p /app\nWORKDIR /app\n")
    (task / "task.toml").write_text(
        'schema_version = "1.4"\n[agent]\ntimeout_sec = 120\n[verifier]\ntimeout_sec = 30\n'
        '[environment]\nbuild_timeout_sec = 120\ncpus = 1\nmemory_mb = 1536\nworkdir = "/app"\n'
    )
    (task / "tests" / "test.sh").write_text(
        "#!/bin/bash\nmkdir -p /logs/verifier\n"
        'if test -f /app/answer.txt && test "$(cat /app/answer.txt)" = 42; then '
        "echo 1 > /logs/verifier/reward.txt; else echo 0 > /logs/verifier/reward.txt; fi\n"
    )
    sid = await Session.open(live.http, {"temperature": 0.0, "return_logprobs": True})
    kwargs = {
        "archive": str(stirrup_archive),
        "context_window": 4096,
        "max_tokens": 256,
        "max_turns": 10,
        "command_timeout": 5,
    }
    if case == "one-turn-budget":
        kwargs["max_turns"] = 1
    elif case == "length":
        kwargs["max_tokens"] = 1
    config = TrialConfig(
        task=TaskConfig(path=task),
        trial_name=f"stirrup-{case}-{sid[:6]}",
        trials_dir=tmp_path / "trials",
        agent=AgentConfig(
            import_path="agents:PrebuiltStirrup",
            model_name="policy",
            kwargs=kwargs,
            env={"OPENAI_API_BASE": f"{live.url}/sessions/{sid}/v1", "OPENAI_API_KEY": "tokin"},
        ),
        environment=EnvironmentConfig(type="docker", delete=True),
    )
    result = await (await Trial.create(config)).run()
    session = await live.collect(sid)
    assert result.verifier_result is not None
    assert result.verifier_result.rewards is not None
    if case == "success":
        assert result.exception_info is None
        assert result.verifier_result.rewards["reward"] == 1
        assert session.turns
        assert [turn.parent for turn in session.turns] == [None, *range(len(session.turns) - 1)]
        assert len(session.rollouts) == 1
        assert result.agent_result.n_input_tokens == sum(
            len(session.rollout(turn.parent).token_ids) + len(turn.prompt) for turn in session.turns
        )
        assert result.agent_result.n_output_tokens == sum(len(turn.generation) for turn in session.turns)
    elif case == "one-turn-budget":
        assert len(session.turns) == 1
        finished = result.agent_result.metadata["stirrup_finished"]
        assert finished == (result.exception_info is None)
        if not finished:
            assert result.exception_info.exception_type == "NonZeroAgentExitCodeError"
    else:
        assert result.exception_info is not None
        assert result.exception_info.exception_type in {"NonZeroAgentExitCodeError", "OutputTokenExceededError"}
        assert result.verifier_result.rewards["reward"] == 0
        assert len(session.turns) == 1
        if case == "length":
            assert session.turns[0].generation.finish_reason is FinishReason.LENGTH
