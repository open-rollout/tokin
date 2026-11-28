import asyncio
import json
import os
from pathlib import Path

import pytest

from tokin import Session
from tokin.rollout import FinishReason

pytestmark = [
    pytest.mark.integration,
    pytest.mark.timeout(600),
    pytest.mark.skipif(
        not os.environ.get("TOKIN_HERMES_RUNTIME"),
        reason="requires TOKIN_HERMES_RUNTIME pointing to the unpacked prebuilt Hermes runtime",
    ),
]

CHILD = """
import copy, json, os, subprocess, sys
from pathlib import Path
runtime, endpoint, mode, exporter, output = sys.argv[1:]
config = {
    'model': {'default': 'policy', 'provider': 'custom', 'api_mode': 'chat_completions', 'context_length': 64000},
    'model_overrides': {'custom': {'policy': {'supports_reasoning': False}}},
    'memory': {'memory_enabled': False, 'user_profile_enabled': False}, 'checkpoints': {'enabled': False},
    'compression': {'enabled': False, 'in_place': False, 'protect_first_n': 0, 'protect_last_n': 2,
        'target_ratio': .1, 'tail_mode': 'legacy', 'context_timeout_seconds': 0, 'prepare_ahead': False},
    'auxiliary': {'compression': {'provider': 'main', 'model': 'policy'}, 'title_generation': {'enabled': False}},
}
Path(os.environ['HERMES_HOME'], 'config.yaml').write_text(json.dumps(config))
sys.path.insert(0, str(Path(runtime) / 'source'))
from run_agent import AIAgent
from agent.auxiliary_client import scoped_runtime_main
from agent.aux_accounting import set_accounting_context, reset_accounting_context
from persistence_assembly import open_persistence, profile_scope
store = open_persistence(profile_scope())
agent = AIAgent(model='policy', base_url=endpoint, api_key='tokin', provider='custom',
    api_mode='chat_completions', max_iterations=4, max_tokens=256, enabled_toolsets=[],
    quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
    ephemeral_system_prompt='Follow the user. Answer briefly. Never invoke tools unless explicitly requested.',
    capabilities={'supports_reasoning': False}, platform='cli', persistence=store)
agent.compression_enabled = False
def run(text, history=None):
    result = agent.run_conversation(text, conversation_history=copy.deepcopy(history))
    assert not result.get('failed') and result.get('final_response'), result
    return copy.deepcopy(result['messages'])
def snapshot(name):
    assert store.usage.flush_usage()
    code = f"import sys,runpy; sys.path.insert(0, {str(Path(runtime) / 'source')!r}); runpy.run_path({exporter!r}, run_name='__main__')"
    subprocess.run([sys.executable, '-c', code, str(Path(output) / name)], check=True,
        stdout=subprocess.DEVNULL)
if mode == 'edits':
    first = run('Remember BLUE and say ready.')
    original = run('Say second.', first)
    snapshot('initial.jsonl')
    run('Say alternate second.', first)
    edited = copy.deepcopy(original)
    edited[-1]['content'] = 'Edited assistant reply.'
    run('Continue edited answer.', edited)
    run('Return to original answer.', original)
    edited = copy.deepcopy(original)
    next(m for m in edited if m['role'] == 'user')['content'] = 'Edited root instruction.'
    run('Continue edited root.', edited)
else:
    history = None
    for i in range(6):
        history = run(f'Remember record {i}. ' + 'Historical datum BLUE red green orange. ' * 90 + ' Say ready briefly.', history)
    snapshot('initial.jsonl')
    before = agent.session_id
    original = copy.deepcopy(history)
    cc = agent.context_compressor
    cc.protect_first_n, cc.protect_last_n, cc.tail_mode, cc.tail_token_budget = 0, 2, 'legacy', 200
    if mode in ('forced', 'truncated'):
        token = set_accounting_context(agent._session_db, agent.session_id, persistence=store)
        try:
            with scoped_runtime_main(agent._current_main_runtime()):
                history, _ = agent._compress_context(history, '', force=True)
        finally:
            reset_accounting_context(token)
        if cc.compression_count == 0:
            assert agent.session_id == before
            assert history == original
        if mode == 'truncated':
            assert cc.compression_count == 0
        instruction = 'Continue from the compacted history. Say ready.' if cc.compression_count else 'Continue from the original history. Say ready.'
        history = run(instruction, history)
    else:
        agent.compression_enabled = True
        cc.threshold_tokens = 2500
        agent._compression_threshold_autoraised = None
        history = run('Trigger automatic compaction, then answer briefly.', history)
    if mode == 'automatic':
        assert cc.compression_count > 0
    if cc.compression_count > 0:
        assert agent.session_id != before
    Path(output, 'compaction.json').write_text(json.dumps({'completed': cc.compression_count > 0}))
    agent.compression_enabled = False
    run('Continue once more.', history)
snapshot('hermes-session.jsonl')
agent.close()
store.close()
"""


@pytest.mark.parametrize("mode", ["edits", "forced", "automatic", "truncated"])
async def test_hermes_history_preserves_rollouts_and_usage(live, tmp_path, mode):
    pytest.importorskip("harbor")
    from harbor.models.agent.context import AgentContext

    from examples.harbor_eval.agents.hermes import PrebuiltHermes

    runtime = os.environ["TOKIN_HERMES_RUNTIME"]
    home = tmp_path / "home"
    home.mkdir()
    assert await live.gateway.engine.context_length() >= 64000, (
        "Hermes requires an engine with at least 64,000 context tokens"
    )
    sid = await Session.open(
        live.http,
        {
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "seed": 42,
            "repetition_penalty": 1.1,
            "max_tokens": {"edits": 512, "forced": 1024, "truncated": 128}.get(mode, 4096),
            "return_logprobs": True,
        },
    )
    endpoint = f"{live.url}/sessions/{sid}/v1"
    exporter = Path(__file__).parents[2] / "examples/harbor_eval/agents/hermes_export.py"
    process = await asyncio.create_subprocess_exec(
        str(Path(runtime) / "python/bin/python3"),
        "-c",
        CHILD,
        runtime,
        endpoint,
        mode,
        str(exporter),
        str(tmp_path),
        env={
            "PATH": "/usr/bin:/bin",
            "HOME": str(home),
            "HERMES_HOME": str(home),
            "HERMES_SINGLE_QUERY_SESSION": "1",
            "OPENAI_API_KEY": "tokin",
            "OPENAI_BASE_URL": endpoint,
        },
        cwd=tmp_path,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(), 540)
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
    (tmp_path / "native.stdout").write_bytes(stdout)
    (tmp_path / "native.stderr").write_bytes(stderr)
    assert process.returncode == 0, stderr.decode()
    session = await live.collect(sid)
    parents = [turn.parent for turn in session.turns]
    if mode == "edits":
        assert parents == [None, 0, 0, 0, 1, None]
        paths = ([0, 2], [0, 3], [0, 1, 4], [5])
    elif not json.loads((tmp_path / "compaction.json").read_text())["completed"]:
        assert parents == [None, 0, 1, 2, 3, 4, None, 5, 7]
        assert session.turns[6].generation.finish_reason is FinishReason.LENGTH
        paths = ([6], [0, 1, 2, 3, 4, 5, 7, 8])
    else:
        assert parents == [None, 0, 1, 2, 3, 4, None, None, 7]
        paths = ([0, 1, 2, 3, 4, 5], [6], [7, 8])
    assert [[turn.id for turn in rollout.turns] for rollout in session.rollouts] == [
        [session.turns[i].id for i in path] for path in paths
    ]
    agent = PrebuiltHermes(logs_dir=tmp_path, model_name="openai/policy", archive="unused")
    final = (tmp_path / "hermes-session.jsonl").read_text()
    (tmp_path / "hermes-session.jsonl").write_text((tmp_path / "initial.jsonl").read_text())
    initial = AgentContext()
    agent.populate_context_post_run(initial)
    (tmp_path / "hermes-session.jsonl").write_text(final)
    agent._last_run_was_resume = True
    resumed = AgentContext()
    agent.populate_context_post_run(resumed)
    boundary = 2 if mode == "edits" else 6
    expected = [
        (len(session.rollout(turn.parent).token_ids) + len(turn.prompt), len(turn.generation)) for turn in session.turns
    ]
    assert (initial.n_input_tokens, initial.n_output_tokens) == tuple(map(sum, zip(*expected[:boundary], strict=True)))
    assert (resumed.n_input_tokens, resumed.n_output_tokens) == tuple(map(sum, zip(*expected[boundary:], strict=True)))
    steps = json.loads((tmp_path / "trajectory.json").read_text())["steps"]
    assert sum(step["source"] == "agent" for step in steps) == (6 if mode == "edits" else 8)
    if mode != "edits":
        assert steps[0]["message"].startswith("Remember record 0.")
