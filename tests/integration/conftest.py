import asyncio
import json
import os
import socket
from collections import Counter
from types import SimpleNamespace

import httpx2
import numpy as np
import pytest
import uvicorn
from transformers import AutoTokenizer

from tokin import Gateway, Session, SGLangEngine, get_chat_template
from tokin.server import Server


@pytest.fixture
async def live(request, tmp_path, monkeypatch):
    model = os.environ.get("TOKIN_TEST_MODEL", "Qwen/Qwen3-0.6B")
    monkeypatch.chdir(tmp_path)
    thinking = getattr(request, "param", False)
    template = get_chat_template(model)(AutoTokenizer.from_pretrained(model), enable_thinking=thinking)
    engine = SGLangEngine(os.environ.get("SGLANG_URL", "http://localhost:30000"), retries=0)
    native, trace, clients = engine.request, [], []

    async def checked(method, path, payload=None, headers=None):
        if path == "/generate":
            payload["return_prompt_token_ids"] = True
        answer = await native(method, path, payload, headers)
        if path == "/generate":
            assert answer["prompt_token_ids"] == payload["input_ids"]
            logprobs = answer["meta_info"]["output_token_logprobs"]
            assert [token for _, token, _ in logprobs] == answer["output_ids"]
            values = np.array([value for value, _, _ in logprobs], dtype=np.float32)
            assert np.isfinite(values).all()
            trace.append((headers["X-SMG-Routing-Key"], payload["input_ids"], answer["output_ids"], values.tolist()))
        return answer

    engine.request = checked
    gateway = Gateway(template, engine)
    server = Server(gateway, ready_timeout=120)
    sock = socket.socket()
    host = os.environ.get("TOKIN_TEST_BIND", "127.0.0.1")
    sock.bind((host, 0))
    url = f"http://{host}:{sock.getsockname()[1]}"
    runner = uvicorn.Server(uvicorn.Config(server.app, log_level="warning"))
    task = asyncio.create_task(runner.serve(sockets=[sock]))
    try:
        async with asyncio.timeout(130):
            while not runner.started:
                if task.done():
                    task.result()
                    pytest.fail("the test gateway stopped before startup")
                await asyncio.sleep(0.05)
        async with httpx2.AsyncClient(base_url=url) as http:

            def client(sid, *, max_retries=0, max_tokens=512, client_type=None):
                if client_type is None:
                    from stirrup.clients.chat_completions_client import ChatCompletionsClient

                    client_type = ChatCompletionsClient
                result = client_type(
                    model=model,
                    base_url=f"{url}/sessions/{sid}/v1",
                    api_key="tokin",
                    max_tokens=max_tokens,
                    context_window_tokens=4096,
                    max_retries=max_retries,
                    timeout=120,
                )
                clients.append(result)
                return result

            def verify(session):
                expected = Counter(
                    (
                        tuple(session.rollout(t.parent).token_ids + t.prompt.token_ids),
                        tuple(t.generation.token_ids),
                        tuple(np.array(t.generation.logprobs, dtype=np.float32)),
                    )
                    for t in session.turns
                )
                assert expected == Counter(
                    (tuple(ids), tuple(out), tuple(values)) for key, ids, out, values in trace if key == session.id
                )
                restored = Session.unpack(session.pack())
                for before, after in zip(session.rollouts, restored.rollouts, strict=True):
                    assert before.token_ids == after.token_ids and before.loss_mask == after.loss_mask
                    assert len(before.token_ids) == len(before.loss_mask) == len(before.logprobs)
                    assert sum(before.loss_mask) == sum(len(t.generation) for t in before.turns)
                    assert np.allclose(before.logprobs, after.logprobs)

            async def collect(sid):
                session = await Session.collect(http, sid)
                (tmp_path / f"{sid}.safetensors").write_bytes(session.pack())
                verify(session)
                return session

            yield SimpleNamespace(
                server=server,
                gateway=gateway,
                http=http,
                url=url,
                client=client,
                collect=collect,
                verify=verify,
                thinking=thinking,
            )
    finally:
        for client in clients:
            await client._client.close()
        runner.should_exit = True
        await asyncio.wait_for(task, 10)
        sock.close()
        await engine.client.aclose()
        (tmp_path / "trace.json").write_text(json.dumps(trace))
