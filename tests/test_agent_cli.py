from __future__ import annotations

import json
import logging
import os
import secrets
import socket
import subprocess
import sys
import time

import pytest

from nimbus.agent.__main__ import main, operator_console
from nimbus.agent.control import FrameParameters, Principal, SimulatorCoordinator


def test_no_hardware_flags_and_help_needs_no_mcp(capsys):
    with pytest.raises(SystemExit) as error:
        main(["--help"])
    assert error.value.code == 0
    help_text = capsys.readouterr().out
    assert "simulator-only" in help_text
    assert "--host" not in help_text
    assert "--microscope" not in help_text
    assert "--hardware" not in help_text


def test_noninteractive_start_is_refused(monkeypatch):
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    with pytest.raises(SystemExit) as error:
        main(["--credentials", "unused.json", "--directory", "unused"])
    assert error.value.code == 2


@pytest.mark.skipif(os.name != "posix", reason="simulator console requires POSIX")
def test_missing_optional_dependency_has_explicit_error(tmp_path, monkeypatch, capsys):
    import builtins

    original_import = builtins.__import__

    def without_mcp(name, *args, **kwargs):
        if name == "mcp" or name.startswith("mcp."):
            raise ImportError("MCP optional dependency is unavailable")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr(builtins, "__import__", without_mcp)
    assert main(["--credentials", str(tmp_path / "unused"),
                 "--directory", str(tmp_path / "session")]) == 2
    assert "Install nimbus[mcp]" in capsys.readouterr().err
    assert not (tmp_path / "session").exists()


def _credentials(tmp_path):
    credentials = tmp_path / "credentials.json"
    credentials.write_text(json.dumps({"agents": [
        {"name": "scientist", "token": secrets.token_urlsafe(32),
         "permissions": ["read", "acquire"]},
    ]}))
    credentials.chmod(0o600)
    return credentials


@pytest.mark.skipif(os.name != "posix", reason="simulator console requires POSIX")
def test_a_window_that_cannot_open_is_reported_before_the_session_exists(
        tmp_path, monkeypatch, capsys):
    pytest.importorskip("mcp")
    from nimbus.agent import __main__ as cli

    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr(cli, "_window_problem", lambda: "no display here")
    assert main(["--credentials", str(_credentials(tmp_path)),
                 "--directory", str(tmp_path / "session"), "--approval-window"]) == 1
    assert "no display here" in capsys.readouterr().err
    assert not (tmp_path / "session").exists()   # the name is not used up


@pytest.fixture
def restore_logging():
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    yield
    for handler in root.handlers[:]:
        if handler not in handlers:
            root.removeHandler(handler)
            handler.close()
    for handler in handlers:
        if handler not in root.handlers:
            root.addHandler(handler)
    root.setLevel(level)
    logging.captureWarnings(False)


@pytest.mark.skipif(os.name != "posix", reason="simulator console requires POSIX")
def test_in_window_mode_the_server_log_stays_out_of_the_terminal(
        tmp_path, monkeypatch, capsys, restore_logging):
    """So the simulator can run in the background of the chat's terminal."""
    pytest.importorskip("mcp")
    import httpx

    from nimbus.agent import __main__ as cli
    from nimbus.agent import approval_window

    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    answered = {}

    def window(coordinator, stop, **kwargs):  # the server is up on its thread
        deadline = time.monotonic() + 15
        with httpx.Client(timeout=0.3) as client:
            while time.monotonic() < deadline and "status" not in answered:
                try:
                    answered["status"] = client.get(f"http://127.0.0.1:{port}/mcp").status_code
                except httpx.TransportError:
                    time.sleep(0.05)
        stop.set()

    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr(cli, "_window_problem", lambda: None)
    monkeypatch.setattr(approval_window, "run_approval_window", window)
    assert main(["--credentials", str(_credentials(tmp_path)), "--port", str(port),
                 "--directory", str(tmp_path / "session"), "--approval-window"]) == 0
    assert answered["status"] == 401
    terminal = capsys.readouterr()
    log = (tmp_path / "session" / cli.SERVER_LOG).read_text()
    assert "GET /mcp" in log
    assert "GET /mcp" not in terminal.out + terminal.err
    assert "Uvicorn running" not in terminal.out + terminal.err
    assert cli.SERVER_LOG in terminal.out


@pytest.mark.skipif(os.name != "posix", reason="simulator console requires POSIX")
def test_in_window_mode_a_server_that_cannot_start_closes_the_window(
        tmp_path, monkeypatch, capsys, restore_logging):
    pytest.importorskip("mcp")
    from nimbus.agent import __main__ as cli
    from nimbus.agent import approval_window

    closed = {}

    def window(coordinator, stop, **kwargs):
        closed["by_server"] = stop.wait(15)

    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr(cli, "_window_problem", lambda: None)
    monkeypatch.setattr(approval_window, "run_approval_window", window)
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        port = taken.getsockname()[1]
        assert main(["--credentials", str(_credentials(tmp_path)), "--port", str(port),
                     "--directory", str(tmp_path / "session"), "--approval-window"]) == 1
    assert closed["by_server"]
    assert "did not start" in capsys.readouterr().err
    assert "address already in use" in (tmp_path / "session" / cli.SERVER_LOG).read_text().lower()


def test_operator_requires_exact_second_confirmation(tmp_path, monkeypatch):
    import threading

    principal = Principal("scientist", frozenset({"read", "acquire"}))
    with SimulatorCoordinator(tmp_path / "session", (principal,)) as coordinator:
        action = coordinator.request(principal, FrameParameters("fkf-au-20261008-01"))
        action_id = action["action_id"]
        commands = iter(["pending", f"approve {action_id}", "wrong", "quit"])
        monkeypatch.setattr("builtins.input", lambda prompt: next(commands))
        stop = threading.Event()
        operator_console(coordinator, stop)
        assert stop.is_set()
        assert coordinator.get_action(principal, action_id)["status"] == "pending"


@pytest.mark.skipif(os.name != "posix", reason="local operator console requires POSIX terminal")
def test_live_server_with_real_mcp_client_and_operator_approval(tmp_path):
    pytest.importorskip("mcp")
    import asyncio
    import pty

    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client
    import httpx
    import httpx2

    token = secrets.token_urlsafe(32)
    credentials = tmp_path / "credentials.json"
    credentials.write_text(json.dumps({"agents": [
        {"name": "scientist", "token": token, "permissions": ["read", "acquire", "workflow"]},
    ]}))
    credentials.chmod(0o600)
    directory = tmp_path / "session"
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    master, slave = pty.openpty()
    log_path = tmp_path / "server.log"
    log = log_path.open("w")
    process = subprocess.Popen(
        [sys.executable, "-m", "nimbus.agent", "--credentials", str(credentials),
         "--directory", str(directory), "--port", str(port)],
        stdin=slave, stdout=log, stderr=log,
    )
    os.close(slave)

    try:
        deadline = time.monotonic() + 15
        # An unauthorized HTTP response confirms a running, responsive server
        # without manufacturing an approval or touching any hardware.
        with httpx.Client(timeout=0.3) as client:
            while True:
                assert process.poll() is None, log_path.read_text()
                try:
                    response = client.get(f"http://127.0.0.1:{port}/mcp")
                except httpx.TransportError:
                    if time.monotonic() >= deadline:
                        pytest.fail(log_path.read_text())
                    continue
                assert response.status_code == 401
                break

        async def exercise():
            async with httpx2.AsyncClient(headers={"Authorization": f"Bearer {token}"}) as client:
                async with streamable_http_client(
                    f"http://127.0.0.1:{port}/mcp", http_client=client,
                ) as (read, write):
                    async with ClientSession(read, write) as session:
                        initialized = await session.initialize()
                        tools = await session.list_tools()
                        assert len(tools.tools) == 13
                        from nimbus.agent_app.bridge import OpenAICompatible, run

                        model_requests = []

                        def model_response(request):
                            payload = json.loads(request.content)
                            model_requests.append(payload)
                            if len(model_requests) == 1:
                                message = {"role": "assistant", "tool_calls": [{
                                    "id": "read-workflows", "type": "function",
                                    "function": {"name": "list_approved_workflows", "arguments": "{}"},
                                }]}
                                reason = "tool_calls"
                            else:
                                message = {"role": "assistant", "content": "Simulator workflows available."}
                                reason = "stop"
                            return httpx.Response(200, json={"choices": [{
                                "message": message, "finish_reason": reason,
                            }]})

                        async with httpx.AsyncClient(
                            transport=httpx.MockTransport(model_response),
                        ) as model_client:
                            provider = OpenAICompatible(
                                model_client, "http://127.0.0.1:8000/v1", "test-model", "",
                            )
                            answer = await run(session, provider, "List workflows.",
                                               instructions=initialized.instructions)
                        assert answer == "Simulator workflows available."
                        assert {t["function"]["name"] for t in model_requests[0]["tools"]} == {
                            "get_state", "list_approved_workflows", "describe_experiment",
                            "describe_survey",
                        }
                        assert "preview_pair" in model_requests[1]["messages"][-1]["content"]
                        # The real server's generated description reached the model.
                        assert "dwell_per_pixel_s is at most 0.09 s" in (
                            model_requests[0]["messages"][1]["content"])
                        assert token not in json.dumps(model_requests)
                        model_requests.clear()

                        def acquisition_response(request):
                            model_requests.append(json.loads(request.content))
                            message = {"role": "assistant", "content": "Pending operator approval."}
                            reason = "stop"
                            if len(model_requests) == 1:
                                message = {"role": "assistant", "tool_calls": [{
                                    "id": "preview-request", "type": "function",
                                    "function": {"name": "acquire_single_frame", "arguments": json.dumps({
                                        "parameters": {"sample_id": "fkf-au-20261008-01", "size": 64},
                                    })},
                                }]}
                                reason = "tool_calls"
                            return httpx.Response(200, json={"choices": [{
                                "message": message, "finish_reason": reason,
                            }]})

                        async with httpx.AsyncClient(
                            transport=httpx.MockTransport(acquisition_response),
                        ) as model_client:
                            answer = await run(session, OpenAICompatible(
                                model_client, "http://127.0.0.1:8000/v1", "test-model", "",
                            ), "Request a preview.", allow_acquisition=True)
                        assert answer == "Pending operator approval."
                        action = json.loads(model_requests[1]["messages"][-1]["content"])
                        assert action["status"] == "pending"
                        assert "artifacts" not in action and "parameters" not in action
                        action_id = action["action_id"]
                        os.write(master, f"approve {action_id}\n{action_id}\n".encode())
                        for _ in range(100):
                            status = await session.call_tool("get_action_status", {"action_id": action_id})
                            assert not status.is_error
                            if status.structured_content["status"] == "completed":
                                assert len(status.structured_content["artifacts"]) == 1
                                break
                            await asyncio.sleep(0.02)
                        else:
                            pytest.fail("operator approval did not complete")
                        state = await session.call_tool("get_state")
                        assert state.structured_content["hardware_enabled"] is False
                        assert state.structured_content["beam_blanked"] is True

        asyncio.run(exercise())
        os.write(master, b"quit\n")
        assert process.wait(timeout=10) == 0, log_path.read_text()
        audit = [json.loads(line) for line in (directory / "audit.jsonl").read_text().splitlines()]
        assert audit[-1]["event"] == "closed"
        assert token not in (directory / "audit.jsonl").read_text()
        assert len(list(directory.rglob("acquisition.nxs"))) == 1
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=10)
        os.close(master)
        log.close()
