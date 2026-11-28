import asyncio
import runpy
from pathlib import Path

import pytest

from tokin import Session
from tokin.inference_engines import InferenceEngineError

pytestmark = [pytest.mark.integration, pytest.mark.timeout(240)]


async def test_stirrup_concurrent_branches_continue_their_own_paths(live, monkeypatch):
    from stirrup.core.models import UserMessage, joined_text

    sid = await Session.open(live.http, {"temperature": 0.0, "return_logprobs": True})
    client = live.client(sid)
    initial = UserMessage(content="Say ready briefly.")
    first = await client.generate([initial], {})
    assert joined_text(first.blocks)
    generate = live.gateway.engine.generate
    ready, arrivals = asyncio.Event(), []
    questions = [UserMessage(content=f"Reply with branch {i}.") for i in range(4)]

    async def overlap(*args, **kwargs):
        arrivals.append(True)
        if len(arrivals) == len(questions):
            ready.set()
        await asyncio.wait_for(ready.wait(), 30)
        return await generate(*args, **kwargs)

    monkeypatch.setattr(live.gateway.engine, "generate", overlap)
    replies = await asyncio.gather(*(client.generate([initial, first, question], {}) for question in questions))
    monkeypatch.setattr(live.gateway.engine, "generate", generate)
    turns = live.server.sessions[sid].turns
    assert [t.parent for t in turns] == [None, 0, 0, 0, 0]
    expected = {
        f"Continue branch {i} briefly.": next(
            index
            for index, turn in enumerate(turns)
            if turn.parent == 0 and turn.messages[0]["content"] == [{"type": "text", "text": question.content}]
        )
        for i, question in enumerate(questions)
    }
    await asyncio.gather(
        *(
            client.generate([initial, first, question, reply, UserMessage(content=text)], {})
            for question, reply, text in zip(questions, replies, expected, strict=True)
        )
    )
    session = await live.collect(sid)
    assert len(session.turns) == 9
    for turn in session.turns[5:]:
        text = turn.messages[0]["content"][0]["text"]
        assert turn.parent == expected[text]


@pytest.mark.parametrize("failures", [1, 2, 3], ids=["first-retry", "second-retry", "exhausted"])
async def test_stirrup_sdk_retry_preserves_the_parent(live, monkeypatch, failures):
    from openai import InternalServerError
    from stirrup.core.models import UserMessage, joined_text

    sid = await Session.open(live.http, {"temperature": 0.0, "return_logprobs": True})
    client = live.client(sid, max_retries=2)
    initial = UserMessage(content="What is 1 plus 1? Answer briefly.")
    first = await client.generate([initial], {})
    assert joined_text(first.blocks)
    generate, attempts = live.gateway.engine.generate, []

    async def transient(ids, *args, **kwargs):
        attempts.append(list(ids))
        if len(attempts) <= failures:
            raise InferenceEngineError("injected transient failure")
        return await generate(ids, *args, **kwargs)

    monkeypatch.setattr(live.gateway.engine, "generate", transient)
    history = [initial, first, UserMessage(content="What is 2 plus 2? Answer briefly.")]
    if failures > 2:
        with pytest.raises(InternalServerError, match="injected transient failure"):
            await client.generate(history, {})
    else:
        await client.generate(history, {})
    session = await live.collect(sid)
    assert len(attempts) == min(failures + 1, 3)
    assert all(ids == attempts[0] for ids in attempts)
    assert [t.parent for t in session.turns] == ([None] if failures > 2 else [None, 0])
    if failures <= 2:
        assert attempts[-1] == session.rollout(0).token_ids + session.turns[1].prompt.token_ids


@pytest.mark.parametrize("live", [False, True], ids=["thinking-off", "thinking-on"], indirect=True)
async def test_stirrup_continues_and_branches(live):
    from stirrup.core.models import UserMessage, joined_text, reasoning_blocks

    sid = await Session.open(
        live.http,
        {"temperature": 0.6 if live.thinking else 0.0, "top_p": 0.95, "top_k": 20, "seed": 42, "return_logprobs": True},
    )
    client = live.client(sid, max_tokens=1536 if live.thinking else 512)
    initial = UserMessage(content="What is 1 plus 1? Think briefly, then give the number.")
    first = await client.generate([initial], {})
    assert joined_text(first.blocks)
    if live.thinking:
        assert reasoning_blocks(first.blocks)
    again = UserMessage(content="What is 2 plus 2? Be brief.")
    second = await client.generate([initial, first, again], {})
    await client.generate([initial, first, UserMessage(content="What is 3 plus 3? Be brief.")], {})
    await client.generate([initial, first, again, second, UserMessage(content="What is 4 plus 4? Be brief.")], {})
    session = await live.collect(sid)
    assert [t.parent for t in session.turns] == [None, 0, 0, 1]
    assert [[turn.id for turn in rollout.turns] for rollout in session.rollouts] == [
        [session.turns[i].id for i in path] for path in ([0, 2], [0, 1, 3])
    ]


@pytest.mark.parametrize("live", [False, True], ids=["thinking-off", "thinking-on"], indirect=True)
async def test_stirrup_history_edits_preserve_the_original_paths(live):
    from stirrup.core.models import TextBlock, UserMessage

    sid = await Session.open(
        live.http,
        {"temperature": 0.6 if live.thinking else 0.0, "top_p": 0.95, "top_k": 20, "seed": 42, "return_logprobs": True},
    )
    client = live.client(sid, max_tokens=1536 if live.thinking else 512)
    initial = UserMessage(content="Say READY briefly.")
    first = await client.generate([initial], {})
    question = UserMessage(content="What is 2 plus 2? Answer briefly.")
    second = await client.generate([initial, first, question], {})
    await client.generate([initial, first, UserMessage(content="What is 3 plus 3? Answer briefly.")], {})
    edited = second.model_copy(
        update={
            "blocks": [block for block in second.blocks if not isinstance(block, TextBlock)]
            + [TextBlock(text="Edited answer.")]
        }
    )
    followup = UserMessage(content="Confirm briefly.")
    await client.generate([initial, first, question, edited, followup], {})
    await client.generate([initial, first, question, second, followup], {})
    changed = UserMessage(content="Say CHANGED briefly.")
    reply = await client.generate([changed], {})
    await client.generate([changed, reply, followup], {})
    session = await live.collect(sid)
    assert [turn.parent for turn in session.turns] == [None, 0, 0, 0, 1, None, 5]
    assert [[turn.id for turn in rollout.turns] for rollout in session.rollouts] == [
        [session.turns[i].id for i in path] for path in ([0, 2], [0, 3], [0, 1, 4], [5, 6])
    ]


async def test_stirrup_compaction_starts_a_new_root(live):
    from stirrup import Agent
    from stirrup.core.models import UserMessage

    sid = await Session.open(live.http, {"temperature": 0.0, "return_logprobs": True})
    client = live.client(sid)
    agent = Agent(client=client, name="compact-check", tools=[])
    initial = UserMessage(content="Remember the code BLUE. Say ready without calling tools.")
    first, results, _ = await agent.step([initial], {})
    original = [initial, first, *results]
    _, compacted = await agent.summarize_messages(original, {})
    root = len(live.server.sessions[sid].turns)
    reply, results, _ = await agent.step(compacted, {})
    await client.generate(
        [*compacted, reply, *results, UserMessage(content="Say the code briefly.")], agent.finish_tools
    )
    await client.generate(
        [*original, UserMessage(content="Continue the original history briefly.")], agent.finish_tools
    )
    session = await live.collect(sid)
    assert 1 <= root - 1 <= 3
    # The third summary attempt removes tools, so it starts a root of its own.
    assert [turn.parent for turn in session.turns] == [None, *[0, 0, None][: root - 1], None, root, 0]
    assert [[turn.id for turn in rollout.turns] for rollout in session.rollouts] == [
        [session.turns[i].id for i in path]
        for path in [
            *([0, index] if index < 3 else [index] for index in range(1, root)),
            [root, root + 1],
            [0, root + 2],
        ]
    ]


async def test_stirrup_tool_result_edits_branch_before_the_observation(live):
    from stirrup import Agent
    from stirrup.core.models import UserMessage

    sid = await Session.open(live.http, {"temperature": 0.0, "return_logprobs": True})
    client = live.client(sid)
    agent = Agent(client=client, name="tool-edit-check", tools=[])
    initial = UserMessage(content="Call finish with reason ready and paths=[].")
    first, results, _ = await agent.step([initial], {})
    assert results
    original = [initial, first, *results, UserMessage(content="Confirm briefly.")]
    reply, next_results, _ = await agent.step(original, {})
    edited = [result.model_copy(update={"content": "Edited tool result."}) for result in results]
    await agent.step([initial, first, *edited, original[-1]], {})
    await agent.step([*original, reply, *next_results, UserMessage(content="Continue the original path briefly.")], {})
    session = await live.collect(sid)
    assert [turn.parent for turn in session.turns] == [None, 0, 0, 1]
    assert [[turn.id for turn in rollout.turns] for rollout in session.rollouts] == [
        [session.turns[i].id for i in path] for path in ([0, 2], [0, 1, 3])
    ]


async def test_stirrup_parallel_subagents_keep_their_roots(live):
    from stirrup import Agent

    sid = await Session.open(live.http, {"temperature": 0.0, "return_logprobs": True})
    client = live.client(sid)
    tools = [Agent(client=client, name=f"child-{i}", tools=[], max_turns=3).to_tool() for i in range(2)]
    results = await asyncio.gather(
        *(
            tool.executor(tool.parameters(task=f"Call finish with reason 'completed child {i}' and paths=[]."))
            for i, tool in enumerate(tools)
        )
    )
    for result in results:
        assert result.success and result.metadata.message_history
        assert "<finished>True</finished>" in result.content
    session = await live.collect(sid)
    assert sum(t.parent is None for t in session.turns) == 2
    assert len(session.rollouts) == 2


async def test_stirrup_parent_continues_after_subagent(live):
    from stirrup import Agent, ToolResult
    from stirrup.tools.finish import SIMPLE_FINISH_TOOL

    sid = await Session.open(live.http, {"temperature": 0.0, "return_logprobs": True})
    client = live.client(sid)
    worker = Agent(client=client, name="worker", tools=[], max_turns=3).to_tool()
    execute, results = worker.executor, []

    async def tracked_worker(params):
        result = await execute(params)
        results.append(result)
        return result

    async def keep_running(params):
        return ToolResult(content="Report the worker result in another turn.", success=False)

    worker.executor = tracked_worker
    parent = Agent(
        client=client,
        name="parent",
        tools=[worker],
        max_turns=3,
        finish_tool=SIMPLE_FINISH_TOOL.model_copy(update={"executor": keep_running}),
    )
    await parent.run(
        "Call worker with task 'Call finish with reason ready and paths=[]' and input_files=[]. Report its result."
    )
    assert results
    assert all(r.success and r.metadata.message_history and "<finished>True</finished>" in r.content for r in results)
    session = await live.collect(sid)
    child_roots = [i for i, turn in enumerate(session.turns) if i and turn.parent is None]
    assert child_roots
    worker_calls = {
        (i, call["id"])
        for i, turn in enumerate(session.turns)
        if session.rollout(i).turns[0].id == session.turns[0].id
        for call in turn.messages[-1].get("tool_calls", [])
        if call["function"]["name"] == "worker"
    }
    assert any(
        i > child_roots[0] and (turn.parent, message["tool_call_id"]) in worker_calls
        for i, turn in enumerate(session.turns)
        for message in turn.messages
        if message["role"] == "tool"
    )


async def test_stirrup_images_are_refused_by_the_text_model(live):
    from base64 import b64encode
    from io import BytesIO

    from openai import BadRequestError
    from PIL import Image
    from stirrup.core.models import ImageContentBlock, UserMessage

    sid = await Session.open(live.http)
    buffer = BytesIO()
    Image.new("RGB", (1, 1)).save(buffer, "PNG")
    block = ImageContentBlock(data=b64encode(buffer.getvalue()).decode("ascii"))
    with pytest.raises(BadRequestError, match="renders no images"):
        await live.client(sid).generate([UserMessage(content=["What is this?", block])], {})
    session = await live.collect(sid)
    assert not session.turns


async def test_stateful_responses_are_refused_before_generation(live):
    sid = await Session.open(live.http)
    response = await live.http.post(
        f"/sessions/{sid}/v1/responses",
        json={
            "model": "policy",
            "input": [{"type": "message", "role": "user", "content": "hi"}],
            "previous_response_id": "resp_previous",
        },
    )
    assert response.status_code == 400 and response.json()["error"]["param"] == "previous_response_id"
    session = await live.collect(sid)
    assert not session.turns


async def test_stirrup_automatically_compacts(live):
    from stirrup import Agent, ToolResult
    from stirrup.core.models import SummaryMessage, UserMessage
    from stirrup.tools.finish import SIMPLE_FINISH_TOOL

    sid = await Session.open(live.http, {"temperature": 0.0, "return_logprobs": True})

    async def keep_running(params):
        return ToolResult(content="Verify the result in another turn before finishing.", success=False)

    runner = Path(__file__).parents[2] / "examples" / "harbor_eval" / "agents" / "stirrup_runner.py"
    client = live.client(sid, client_type=runpy.run_path(str(runner))["RecordedClient"])
    agent = Agent(
        client=client,
        name="auto-compact-check",
        max_turns=2,
        context_summarization_cutoff=0.0,
        finish_tool=SIMPLE_FINISH_TOOL.model_copy(update={"executor": keep_running}),
        tools=[],
    )
    _, history, _ = await agent.run("Say ready, then finish.")
    assert any(isinstance(message, SummaryMessage) for group in history for message in group)
    turns = live.server.sessions[sid].turns
    assert client.n_input_tokens == sum(
        len(live.server.sessions[sid].rollout(turn.parent).token_ids) + len(turn.prompt) for turn in turns
    )
    assert client.n_output_tokens == sum(len(turn.generation) for turn in turns)
    last = len(turns) - 1
    await client.generate([*history[-1], UserMessage(content="Confirm briefly.")], agent.finish_tools)
    session = await live.collect(sid)
    assert 2 <= last <= 4
    assert [turn.parent for turn in session.turns] == [None, *[0, 0, None][: last - 1], None, last]
    assert [[turn.id for turn in rollout.turns] for rollout in session.rollouts] == [
        [session.turns[i].id for i in path]
        for path in [*([0, index] if index < 3 else [index] for index in range(1, last)), [last, last + 1]]
    ]
