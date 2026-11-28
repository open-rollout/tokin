import importlib
import shlex
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

pytestmark = pytest.mark.integration


@pytest.fixture
def prebuilt(monkeypatch):
    pytest.importorskip("harbor")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "examples" / "harbor_eval"))
    return importlib.import_module("agents.prebuilt")


class TestCarry:
    @pytest.mark.parametrize("backend", ["e2b", "docker"])
    async def test_uploads_and_unpacks(self, prebuilt, tmp_path, backend):
        archive = tmp_path / "agent's archive.tar.gz"
        archive.write_bytes(b"archive bytes")
        agent = prebuilt.Prebuilt("test", "1", "/opt/test agent", lambda root: None)
        environment_type = prebuilt.E2BEnvironment if backend == "e2b" else prebuilt.DockerEnvironment
        environment = object.__new__(environment_type)
        environment.exec = AsyncMock(return_value=SimpleNamespace(return_code=0))
        streamed = []

        async def upload(remote, data, *, user, request_timeout):
            assert remote == "/tmp/agent's archive.tar.gz"
            assert user == "root" and request_timeout == 900
            assert not data.closed and data.read() == archive.read_bytes()
            streamed.append(data)

        if backend == "e2b":
            write = AsyncMock(side_effect=upload)
            environment._sandbox = SimpleNamespace(files=SimpleNamespace(write=write))
        else:
            environment.upload_file = AsyncMock()
        await agent.carry(environment, str(archive))
        if backend == "e2b":
            write.assert_awaited_once()
            assert len(streamed) == 1 and streamed[0].closed
        else:
            environment.upload_file.assert_awaited_once_with(str(archive), "/tmp/agent's archive.tar.gz")
        environment.exec.assert_awaited_once()
        (command,) = environment.exec.call_args.args
        assert environment.exec.call_args.kwargs == {"user": "root"}
        assert shlex.split(command) == [
            "tar",
            "-C",
            "/",
            "-xzf",
            "/tmp/agent's archive.tar.gz",
            "&&",
            "rm",
            "/tmp/agent's archive.tar.gz",
            "&&",
            "chmod",
            "-R",
            "a+rX",
            "/opt/test agent",
        ]

    @pytest.mark.parametrize(
        ("failure", "message"),
        [
            ("unstarted-e2b", "started e2b sandbox"),
            ("unsupported", "needs an e2b or Docker environment"),
            ("bad-archive", "archive did not unpack: partial output.*corrupt archive"),
        ],
    )
    async def test_refuses_failed_transfer(self, prebuilt, tmp_path, failure, message):
        agent = prebuilt.Prebuilt("test", "1", "/opt/test", lambda root: None)
        if failure == "unstarted-e2b":
            environment = object.__new__(prebuilt.E2BEnvironment)
            environment._sandbox = None
        elif failure == "unsupported":
            environment = SimpleNamespace()
        else:
            environment = object.__new__(prebuilt.DockerEnvironment)
            environment.upload_file = AsyncMock()
        environment.exec = AsyncMock(
            return_value=SimpleNamespace(return_code=1, stdout="partial output ", stderr="corrupt archive")
        )
        with pytest.raises(RuntimeError, match=message):
            await agent.carry(environment, str(tmp_path / "agent.tar.gz"))
        if failure != "bad-archive":
            environment.exec.assert_not_awaited()
