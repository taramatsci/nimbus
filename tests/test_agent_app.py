from __future__ import annotations

import asyncio
import copy
import json

import pytest

pytest.importorskip("mcp")
pytest.importorskip("jsonschema")

import httpx
import httpx2
from mcp.types import CallToolResult, ListToolsResult, Tool

from nimbus.agent_app.__main__ import main
from nimbus.agent_app.bridge import (
    BridgeError, ModelReply, OpenAICompatible, filtered_result, run, validate_endpoint,
)


STATE = {
    "instrument": "mock", "simulation": True, "hardware_enabled": False,
    "imaging_mode": "STEM", "beam_blanked": True,
    "capabilities": {"haadf": True, "beam_blank": True},
    "frames_remaining": 20, "scan_seconds_remaining": 5,
}


def proposal(name: str, arguments: object = None, call_id: str = "call-1") -> dict:
    return {"id": call_id, "type": "function",
            "function": {"name": name, "arguments": json.dumps(
                {} if arguments is None else arguments,
            )}}


def reply(*calls: dict, content: str | None = None) -> ModelReply:
    return ModelReply.model_validate({
        "role": "assistant", "content": content, "tool_calls": list(calls),
    })


class FakeProvider:
    def __init__(self, *replies: ModelReply):
        self.replies = iter(replies)
        self.requests: list[tuple[list[dict], list[dict]]] = []

    async def complete(self, messages, tools):
        self.requests.append((copy.deepcopy(messages), copy.deepcopy(tools)))
        return next(self.replies)


class FakeSession:
    def __init__(self):
        self.calls: list[tuple[str, dict]] = []
        self.state = dict(STATE)
        self.failed = False
        self.raise_transport = False

    async def list_tools(self):
        properties = {
            "get_state": {},
            "list_approved_workflows": {},
            "acquire_single_frame": {"parameters": {"type": "object"}},
            "request_workflow": {"workflow": {"type": "string"},
                                 "parameters": {"type": "object"}},
            "get_action_status": {"action_id": {"type": "string"}},
            "approve": {},
        }
        return ListToolsResult(tools=[
            Tool(name=name, description=name, input_schema={
                "type": "object", "properties": fields, "required": list(fields),
                "additionalProperties": False,
            }) for name, fields in properties.items()
        ])

    async def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        if self.raise_transport:
            raise RuntimeError("connection lost")
        if name == "get_state":
            value = self.state
        elif name == "list_approved_workflows":
            value = {"result": [{"id": "single_frame", "frames": 1, "simulation": True,
                                 "effects": ["private text"]}]}
        else:
            value = {"action_id": "action-1", "status": "pending", "simulation": True,
                     "workflow": "single_frame", "frames": 1,
                     "artifacts": ["file:///private/run/acquisition.nxs"],
                     "parameters": {"sample_id": "private-sample"}, "principal": "private-user",
                     "error": "private diagnostic"}
        return CallToolResult(content=[], structured_content=value, is_error=self.failed)


def test_read_only_default_and_filtered_context():
    session = FakeSession()
    session.state["secret"] = "private-state"
    provider = FakeProvider(reply(proposal("get_state")), reply(content="Beam is blanked."))
    assert asyncio.run(run(session, provider, "Read state")) == "Beam is blanked."
    assert {t["function"]["name"] for t in provider.requests[0][1]} == {
        "get_state", "list_approved_workflows",
    }
    assert "private-state" not in json.dumps(provider.requests)
    assert len(session.calls) == 2


@pytest.mark.parametrize("name", ["acquire_single_frame", "approve", "vendor_call"])
def test_unadvertised_calls_never_execute(name):
    session = FakeSession()
    with pytest.raises(BridgeError, match="unadvertised"):
        asyncio.run(run(session, FakeProvider(reply(proposal(name))), "Do it"))
    assert session.calls == [("get_state", {})]


@pytest.mark.parametrize("arguments", [[], {"unexpected": True}])
def test_invalid_arguments_reject_entire_batch(arguments):
    session = FakeSession()
    provider = FakeProvider(reply(proposal("get_state"), proposal(
        "get_state", arguments, "call-2",
    )))
    with pytest.raises(BridgeError, match="arguments"):
        asyncio.run(run(session, provider, "Read"))
    assert len(session.calls) == 1


def test_duplicate_call_ids_reject_batch():
    session = FakeSession()
    provider = FakeProvider(reply(proposal("get_state"), proposal("get_state")))
    with pytest.raises(BridgeError, match="duplicate"):
        asyncio.run(run(session, provider, "Read"))
    assert len(session.calls) == 1


def test_simulator_acquisition_is_pending_and_filters_private_fields():
    session = FakeSession()
    provider = FakeProvider(
        reply(proposal("acquire_single_frame", {"parameters": {}})),
        reply(proposal("get_action_status", {"action_id": "action-1"}, "call-2")),
        reply(content="Pending independent approval."),
    )
    assert asyncio.run(run(session, provider, "Preview", allow_acquisition=True)).startswith("Pending")
    transcript = json.dumps(provider.requests)
    for private in ("private/image", "private-sample", "private-user", "private diagnostic"):
        assert private not in transcript
    assert [name for name, _ in session.calls] == [
        "get_state", "acquire_single_frame", "get_action_status",
    ]


def test_acquisition_cannot_be_repeated_even_with_new_call_id():
    session = FakeSession()
    provider = FakeProvider(
        reply(proposal("acquire_single_frame", {"parameters": {}})),
        reply(proposal("acquire_single_frame", {"parameters": {}}, "call-2")),
    )
    with pytest.raises(BridgeError, match="one acquisition"):
        asyncio.run(run(session, provider, "Preview", allow_acquisition=True))
    assert len(session.calls) == 2


def test_parallel_acquisition_requests_reject_before_any_execute():
    session = FakeSession()
    provider = FakeProvider(reply(
        proposal("acquire_single_frame", {"parameters": {}}),
        proposal("request_workflow", {"parameters": {}, "workflow": "single_frame"}, "call-2"),
    ))
    with pytest.raises(BridgeError, match="one acquisition"):
        asyncio.run(run(session, provider, "Preview", allow_acquisition=True))
    assert len(session.calls) == 1


def test_cannot_poll_other_actions():
    session = FakeSession()
    with pytest.raises(BridgeError, match="requested in this run"):
        asyncio.run(run(session, FakeProvider(reply(proposal(
            "get_action_status", {"action_id": "other"},
        ))), "Read", allow_acquisition=True))
    assert len(session.calls) == 1


def test_workflow_list_is_filtered():
    session = FakeSession()
    provider = FakeProvider(reply(proposal("list_approved_workflows")), reply(content="One workflow."))
    asyncio.run(run(session, provider, "List"))
    assert "private text" not in json.dumps(provider.requests)
    assert "single_frame" in json.dumps(provider.requests)


def test_hardware_refused_before_model_request():
    session = FakeSession()
    session.state["hardware_enabled"] = True
    provider = FakeProvider()
    with pytest.raises(BridgeError, match="hardware"):
        asyncio.run(run(session, provider, "Read"))
    assert not provider.requests


def test_error_is_not_forwarded_or_retried():
    session = FakeSession()
    session.failed = True
    provider = FakeProvider()
    with pytest.raises(BridgeError, match="state check"):
        asyncio.run(run(session, provider, "Read"))
    assert not provider.requests
    assert len(session.calls) == 1


def test_round_limit_stops_without_replaying():
    session = FakeSession()
    provider = FakeProvider(reply(proposal("get_state")))
    with pytest.raises(BridgeError, match="round limit"):
        asyncio.run(run(session, provider, "Read", max_rounds=1))
    assert len(session.calls) == 2


def test_call_budget_and_replayed_id():
    session = FakeSession()
    provider = FakeProvider(reply(proposal("get_state")), reply(proposal("get_state")))
    with pytest.raises(BridgeError, match="duplicate"):
        asyncio.run(run(session, provider, "Read"))
    assert len(session.calls) == 2
    session = FakeSession()
    provider = FakeProvider(*(reply(*(
        proposal("get_state", call_id=f"{batch}-{i}") for i in range(8)
    )) for batch in range(3)))
    with pytest.raises(BridgeError, match="budget"):
        asyncio.run(run(session, provider, "Read"))
    assert len(session.calls) == 17  # preflight plus 16 allowed calls


@pytest.mark.parametrize("url", [
    "http://remote.example/v1", "https://user:secret@remote.example/v1",
    "https://remote.example/v1?key=secret", "file:///tmp/model",
    "https://remote.example:invalid/v1", "https://remote.example/v1#fragment",
])
def test_invalid_model_endpoints(url):
    with pytest.raises(BridgeError):
        validate_endpoint(url)


@pytest.mark.parametrize("url", [
    "http://localhost:8765/mcp", "https://127.0.0.1:8765/mcp",
    "http://remote.example:8765/mcp", "http://127.0.0.1:8765/other",
])
def test_mcp_stays_exact_loopback(url):
    with pytest.raises(BridgeError):
        validate_endpoint(url, mcp=True)


def test_provider_uses_standard_tools_and_separate_credentials():
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={"choices": [{
            "finish_reason": "stop", "message": {"role": "assistant", "content": "Ready"},
        }]})

    async def exercise():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            provider = OpenAICompatible(client, "https://model.example/v1", "chosen-model", "model-key")
            return await provider.complete([{"role": "user", "content": "Read"}], [])

    assert asyncio.run(exercise()).content == "Ready"
    assert len(requests) == 1
    assert str(requests[0].url) == "https://model.example/v1/chat/completions"
    assert requests[0].headers["Authorization"] == "Bearer model-key"
    assert json.loads(requests[0].content)["model"] == "chosen-model"
    assert b"model-key" not in requests[0].content


@pytest.mark.parametrize("status", [302, 401, 429, 500])
def test_provider_http_errors_are_sanitized_and_never_retried(status):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(status, text="private credential", headers={"Location": "https://other"})

    async def exercise():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await OpenAICompatible(client, "https://model.example/v1", "m", "key").complete([], [])

    with pytest.raises(BridgeError, match=f"HTTP {status}") as error:
        asyncio.run(exercise())
    assert "private credential" not in str(error.value)
    assert len(calls) == 1


@pytest.mark.parametrize("response", [
    {"choices": []},
    {"choices": [{"finish_reason": "length", "message": {"role": "assistant", "content": "part"}}]},
    {"choices": [{"finish_reason": "stop", "message": {"role": "user", "content": "wrong"}}]},
])
def test_invalid_provider_output(response):
    async def exercise():
        async with httpx.AsyncClient(transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json=response),
        )) as client:
            return await OpenAICompatible(client, "http://127.0.0.1:8000/v1", "m", "").complete([], [])
    with pytest.raises(BridgeError):
        asyncio.run(exercise())


def test_response_size_limit():
    async def exercise():
        async with httpx.AsyncClient(transport=httpx.MockTransport(
            lambda request: httpx.Response(200, content=b"x" * 131073),
        )) as client:
            return await OpenAICompatible(client, "http://127.0.0.1:8000/v1", "m", "").complete([], [])
    with pytest.raises(BridgeError, match="128 KiB"):
        asyncio.run(exercise())


def test_cli_remote_consent_before_reading_prompt(monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("must not read prompt"))
    assert main(["--model-url", "https://model.example/v1", "--model", "m"]) == 1
    assert "--allow-remote-model" in capsys.readouterr().err


def test_cli_help_has_no_secret_arguments(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])
    output = capsys.readouterr().out
    assert "--api-key" not in output and "--token" not in output
    assert "Read-only" in output


def test_cli_rejects_prompt_credentials(monkeypatch, capsys):
    monkeypatch.setenv("NIMBUS_MCP_TOKEN", "secret-token")
    monkeypatch.delenv("NIMBUS_MODEL_API_KEY", raising=False)
    monkeypatch.setattr("builtins.input", lambda _: "please use secret-token")
    assert main(["--model-url", "http://127.0.0.1:8000/v1", "--model", "m"]) == 1
    assert "secret-token" not in capsys.readouterr().err


def test_provider_normalizes_null_tool_calls():
    assert ModelReply.model_validate({
        "role": "assistant", "content": "Ready", "tool_calls": None,
    }).tool_calls == []


@pytest.mark.parametrize("arguments", ['{"x": NaN}', '{"x": 1, "x": 2}'])
def test_nonstandard_or_ambiguous_json_is_refused(arguments):
    session = FakeSession()
    call = proposal("get_state")
    call["function"]["arguments"] = arguments
    with pytest.raises(BridgeError, match="arguments"):
        asyncio.run(run(session, FakeProvider(reply(call)), "Read"))
    assert len(session.calls) == 1


def test_provider_transport_failure_is_not_retried():
    calls = []

    def handler(request):
        calls.append(request)
        raise httpx.ReadTimeout("private transport detail", request=request)

    async def exercise():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await OpenAICompatible(client, "https://model.example/v1", "m", "key").complete([], [])
    with pytest.raises(BridgeError, match="not retried") as error:
        asyncio.run(exercise())
    assert "private" not in str(error.value)
    assert len(calls) == 1


def test_tool_failure_after_request_is_not_retried():
    class FailureSession(FakeSession):
        async def call_tool(self, name, arguments):
            result = await super().call_tool(name, arguments)
            if name == "acquire_single_frame":
                result.is_error = True
            return result

    session = FailureSession()
    provider = FakeProvider(reply(proposal("acquire_single_frame", {"parameters": {}})))
    with pytest.raises(BridgeError, match="not retried"):
        asyncio.run(run(session, provider, "Preview", allow_acquisition=True))
    assert [name for name, _ in session.calls] == ["get_state", "acquire_single_frame"]


def test_optional_dependency_failure_and_help(monkeypatch, capsys):
    import builtins

    original = builtins.__import__

    def without_mcp(name, *args, **kwargs):
        if name == "mcp" or name.startswith("mcp."):
            raise ImportError("missing")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_mcp)
    assert main(["--model-url", "http://127.0.0.1:8000/v1", "--model", "m"]) == 2
    assert "nimbus[agent-app]" in capsys.readouterr().err
    with pytest.raises(SystemExit) as error:
        main(["--help"])
    assert error.value.code == 0


@pytest.mark.parametrize("failure", [None, "model", "auth", "connect"])
@pytest.mark.parametrize("sandbox", [False, True])
def test_cli_connects_provider_and_mcp_without_sharing_credentials(monkeypatch, capsys, failure, sandbox):
    from contextlib import asynccontextmanager

    import mcp
    import mcp.client.streamable_http
    import nimbus.agent_app.bridge as bridge

    session = FakeSession()
    provider = FakeProvider(reply(content="Simulator is ready."))
    configured = {}

    def make_provider(client, url, model, key, *, host_model=False, max_tokens=None):
        configured["provider"] = (url, model, key)
        assert host_model is False and max_tokens == 1024
        assert "Authorization" not in client.headers
        return provider

    @asynccontextmanager
    async def connection(url, *, http_client):
        configured["mcp"] = (url, http_client.headers["Authorization"])
        # The MCP SDK v2 client raises httpx2 errors (H-3).
        if failure == "auth":
            request = httpx2.Request("POST", url)
            error = httpx2.HTTPStatusError(
                "private-token", request=request, response=httpx2.Response(401, request=request),
            )
            raise ExceptionGroup("private-group", [error])
        if failure == "connect":
            raise ExceptionGroup("private-group", [httpx2.ConnectError("private-token")])
        yield (None, None)
        if failure == "model":
            raise ExceptionGroup("private-group", [BridgeError("model HTTP 400; request not retried")])

    class SessionContext:
        def __init__(self, read, write):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def initialize(self):
            from types import SimpleNamespace

            configured["initialized"] = True
            return SimpleNamespace(instructions="Generated session description.")

        async def list_tools(self):
            return await session.list_tools()

        async def call_tool(self, name, arguments):
            return await session.call_tool(name, arguments)

    monkeypatch.setattr(bridge, "OpenAICompatible", make_provider)
    monkeypatch.setattr(mcp.client.streamable_http, "streamable_http_client", connection)
    monkeypatch.setattr(mcp, "ClientSession", SessionContext)
    token = "openshell:resolve:env:NIMBUS_MCP_TOKEN" if sandbox else "agent-token"
    key = "openshell:resolve:env:NIMBUS_MODEL_API_KEY" if sandbox else "provider-key"
    monkeypatch.setenv("NIMBUS_MCP_TOKEN", token)
    monkeypatch.setenv("NIMBUS_MODEL_API_KEY", key)
    messages = iter(["Read state"])

    def type_then_end(_):
        # One message, then end of input: the conversation ends cleanly.
        try:
            return next(messages)
        except StopIteration:
            raise EOFError from None

    monkeypatch.setattr("builtins.input", type_then_end)
    arguments = [
        "--model-url", "https://model.example/v1", "--model", "swappable-model",
        "--allow-remote-model",
    ]
    url = "https://host.openshell.internal:8766/mcp" if sandbox else "http://127.0.0.1:8765/mcp"
    if sandbox:
        arguments.extend(["--sandbox-mcp-url", url])
    result = main(arguments)
    if failure:
        assert result == 1
        error = capsys.readouterr().err
        assert "private" not in error and "agent-token" not in error
        if failure == "model":
            assert "model HTTP 400" in error and "model/tool conversation" in error
        elif failure == "auth":
            assert "HTTP 401" in error and "local agent token" in error
        else:
            assert "Connection failed" in error
        return
    assert result == 0
    assert configured == {
        "provider": ("https://model.example/v1", "swappable-model", key),
        "mcp": (url, f"Bearer {token}"),
        "initialized": True,
    }
    # The server's generated description reaches the model as a system message.
    assert provider.requests[0][0][1] == {
        "role": "system", "content": "Nimbus session description, generated by the "
        "local Nimbus server from what it enforces:\nGenerated session description."}
    output = capsys.readouterr().out
    assert "Simulator is ready." in output
    assert "agent-token" not in json.dumps(provider.requests)
    assert "provider-key" not in json.dumps(provider.requests)
    assert token not in json.dumps(provider.requests)
    assert key not in json.dumps(provider.requests)


def test_without_a_session_description_no_message_is_added():
    provider = FakeProvider(reply(content="Ready."))
    asyncio.run(run(FakeSession(), provider, "Read state"))
    assert [m["role"] for m in provider.requests[0][0]] == ["system", "user", "user"]


def test_an_overlong_session_description_is_refused_not_cut():
    provider = FakeProvider(reply(content="Ready."))
    with pytest.raises(BridgeError, match="session description"):
        asyncio.run(run(FakeSession(), provider, "Read state", instructions="x" * 8001))
    assert provider.requests == []


def test_an_experiment_description_keeps_only_the_registry_fields():
    value = {"simulation": True, "id": "eds_map", "available": True,
             "tools": ["request_eds_map"], "doc": "A map.",
             "parameters": [{"name": "rows", "minimum": 4, "maximum": 64}],
             "instrument_limits": [{"parameter": "dwell_per_pixel_s", "maximum": 0.09}],
             "principal": "private-user", "path": "/private/run"}
    filtered = filtered_result("describe_experiment", value)
    assert "principal" not in filtered and "path" not in filtered
    assert filtered["instrument_limits"][0]["maximum"] == 0.09
    with pytest.raises(BridgeError):
        filtered_result("describe_experiment", {**value, "simulation": False})
    with pytest.raises(BridgeError):
        filtered_result("describe_experiment", {**value, "doc": "x" * 601})


def test_the_workflow_list_carries_how_to_request_and_why_withheld():
    value = {"result": [
        {"id": "single_frame", "frames": 1, "simulation": True,
         "tools": ["acquire_single_frame"], "effects": ["private text"]},
        {"id": "point_ed", "available": False, "simulation": True, "reason": "diffraction"},
    ]}
    assert filtered_result("list_approved_workflows", value) == {"workflows": [
        {"id": "single_frame", "frames": 1, "simulation": True, "tools": ["acquire_single_frame"]},
        {"id": "point_ed", "available": False, "simulation": True, "reason": "diffraction"},
    ]}


# --- the conversation (agent-chat) ---------------------------------------------------


class StatusSession(FakeSession):
    """A request that goes pending, then through ``statuses`` on each status read."""

    def __init__(self, *statuses: str, results=None):
        super().__init__()
        self.statuses = list(statuses)
        self.results = results or []

    async def call_tool(self, name, arguments):
        if name == "get_action_status" and self.statuses:
            self.calls.append((name, arguments))
            status = self.statuses.pop(0)
            return CallToolResult(content=[], structured_content={
                "action_id": "action-1", "status": status, "simulation": True,
                "workflow": "single_frame", "frames": 1,
                "results": self.results if status == "completed" else [],
                "artifacts": ["file:///private/run/acquisition.nxs"]}, is_error=False)
        return await super().call_tool(name, arguments)


def chat(session, provider, **options):
    from nimbus.agent_app.bridge import ChatSession

    notes: list[str] = []
    conversation = ChatSession(session, provider, allow_acquisition=True, wait=True,
                               notify=notes.append, poll_s=0, **options)
    asyncio.run(conversation.start())
    return conversation, notes


def test_a_request_is_followed_to_its_outcome_by_the_app_not_the_model():
    session = StatusSession("running", "completed", results=[{"particle": 0, "patterns": 36}])
    provider = FakeProvider(reply(proposal("acquire_single_frame", {"parameters": {}})),
                            reply(content="Done: 36 patterns."))
    conversation, notes = chat(session, provider)
    assert asyncio.run(conversation.turn("Take a frame")) == "Done: 36 patterns."
    outcome = json.loads(provider.requests[1][0][-1]["content"])
    assert outcome["status"] == "completed" and outcome["results"] == [
        {"particle": 0, "patterns": 36}]
    assert "private" not in json.dumps(provider.requests)
    assert [n.split(": ", 1)[1] for n in notes] == [
        "waiting for the operator's approval", "approved, running"]
    # The model was never asked to poll: the reads were the app's.
    assert [name for name, _ in session.calls].count("get_action_status") == 2


def test_an_unapproved_request_is_reported_still_pending():
    session = StatusSession(*["pending"] * 5)
    provider = FakeProvider(reply(proposal("acquire_single_frame", {"parameters": {}})),
                            reply(content="Still waiting for the operator."))
    conversation, _ = chat(session, provider, approval_wait_s=0)
    asyncio.run(conversation.turn("Take a frame"))
    assert json.loads(provider.requests[1][0][-1]["content"])["status"] == "pending"


def test_turns_carry_text_history_and_fresh_state_never_tool_output():
    session = FakeSession()
    provider = FakeProvider(reply(proposal("list_approved_workflows")),
                            reply(content="Four experiments."),
                            reply(content="Yes, single_frame."))
    conversation, _ = chat(session, provider)
    asyncio.run(conversation.turn("What can you do?"))
    asyncio.run(conversation.turn("Can you take one frame?"))
    second = provider.requests[2][0]
    assert {"role": "user", "content": "What can you do?"} in second
    assert {"role": "assistant", "content": "Four experiments."} in second
    assert not any(m["role"] == "tool" for m in second)
    assert sum("Nimbus state now" in str(m["content"]) for m in second) == 1
    assert [name for name, _ in session.calls].count("get_state") == 2


def test_history_is_bounded():
    session = FakeSession()
    provider = FakeProvider(*[reply(content=f"answer {i}") for i in range(5)])
    conversation, _ = chat(session, provider, history_turns=2)
    for i in range(5):
        asyncio.run(conversation.turn(f"question {i}"))
    assert [m["content"] for m in conversation.history] == [
        "question 3", "answer 3", "question 4", "answer 4"]


def test_an_error_after_a_request_is_remembered_for_the_next_turn():
    session = StatusSession("completed")
    provider = FakeProvider(reply(proposal("acquire_single_frame", {"parameters": {}})),
                            reply(proposal("vendor_call", {}, "call-2")))
    conversation, _ = chat(session, provider)
    with pytest.raises(BridgeError, match="unadvertised"):
        asyncio.run(conversation.turn("Take a frame"))
    assert "get_action_status" in conversation.history[-1]["content"]
    assert "action-1" in conversation.owned_actions


@pytest.mark.parametrize("fatal", [False, True])
def test_the_terminal_conversation_goes_on_after_a_stopped_turn(monkeypatch, capsys, fatal):
    from contextlib import asynccontextmanager
    from types import SimpleNamespace

    import mcp
    import mcp.client.streamable_http
    import nimbus.agent_app.bridge as bridge

    session = FakeSession()
    if fatal:
        session.state["hardware_enabled"] = True
    provider = FakeProvider(reply(proposal("vendor_call")), reply(content="Second answer."))

    @asynccontextmanager
    async def connection(url, *, http_client):
        yield (None, None)

    class SessionContext:
        def __init__(self, read, write):
            pass

        async def __aenter__(self):
            return session

        async def __aexit__(self, *args):
            pass

    session.initialize = lambda: asyncio.sleep(0, SimpleNamespace(instructions=None))
    monkeypatch.setattr(bridge, "OpenAICompatible", lambda *a, **k: provider)
    monkeypatch.setattr(mcp.client.streamable_http, "streamable_http_client", connection)
    monkeypatch.setattr(mcp, "ClientSession", SessionContext)
    monkeypatch.setenv("NIMBUS_MCP_TOKEN", "agent-token")
    monkeypatch.delenv("NIMBUS_MODEL_API_KEY", raising=False)
    messages = iter(["first", "second", "/quit", "never read"])
    monkeypatch.setattr("builtins.input", lambda _: next(messages))
    result = main(["--model-url", "http://127.0.0.1:8000/v1", "--model", "m"])
    out, err = capsys.readouterr()
    if fatal:
        assert result == 1 and "hardware-enabled endpoint refused" in err
        assert next(messages) == "second"   # nothing after the fatal turn was read
        return
    assert result == 0
    assert "this turn stopped: duplicate call ID or unadvertised tool" in err
    assert "Second answer." in out
    assert next(messages) == "never read"
