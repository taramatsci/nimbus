from __future__ import annotations

import json
import secrets

import pytest

pytest.importorskip("mcp")

from starlette.testclient import TestClient

from nimbus.agent.control import SimulatorCoordinator
from nimbus.agent.mcp import Credential, create_server, load_credentials
from nimbus.agent.registry import EXPERIMENTS

SAMPLE = "fkf-au-20261008-01"


@pytest.fixture
def service(tmp_path):
    credentials = (
        Credential(name="scientist", token=secrets.token_urlsafe(32),
                   permissions=["read", "acquire", "workflow"]),
        Credential(name="observer", token=secrets.token_urlsafe(32), permissions=["read"]),
        Credential(name="second", token=secrets.token_urlsafe(32),
                   permissions=["read", "acquire", "workflow"]),
    )
    with SimulatorCoordinator(tmp_path / "session", tuple(c.principal() for c in credentials)) as control:
        server = create_server(control, credentials)
        with TestClient(server.streamable_http_app(), base_url="http://127.0.0.1:8765") as client:
            yield control, client, credentials


def rpc(client, token, method, params=None, **headers):
    request_headers = {
        "Accept": "application/json, text/event-stream",
        "MCP-Protocol-Version": "2025-11-25",
        **headers,
    }
    if token is not None:
        request_headers["Authorization"] = f"Bearer {token}"
    return client.post("/mcp", headers=request_headers, json={
        "jsonrpc": "2.0", "id": 1, "method": method, "params": params or {},
    })


def tool(client, credential, name, arguments=None):
    response = rpc(client, credential.token, "tools/call",
                   {"name": name, "arguments": arguments or {}})
    assert response.status_code == 200, response.text
    return response.json()["result"]


def parameters(**kwargs):
    return {"parameters": {"sample_id": SAMPLE, "size": 64, "dwell_s": 1e-6, **kwargs}}


@pytest.mark.parametrize("token", [None, "invalid"])
def test_http_requires_authentication(service, token):
    _, client, _ = service
    response = rpc(client, token, "tools/list")
    assert response.status_code == 401


def test_dns_rebinding_and_browser_origin_rejected(service):
    _, client, credentials = service
    assert rpc(client, credentials[0].token, "tools/list", Host="evil.example").status_code == 421
    assert rpc(client, credentials[0].token, "tools/list",
               Origin="https://evil.example").status_code == 403


def test_schema_is_small_strict_and_contains_no_approval_or_vendor_tools(service):
    _, client, credentials = service
    response = rpc(client, credentials[0].token, "tools/list")
    assert response.status_code == 200
    tools = response.json()["result"]["tools"]
    assert {t["name"] for t in tools} == {
        "get_state", "acquire_single_frame", "list_approved_workflows",
        "request_workflow", "get_action_status", "cancel_action",
        "request_point_eds", "request_eds_map", "describe_experiment",
        "describe_survey", "request_particle_survey", "request_particle_eds",
        "request_particle_4dstem",
    }
    for entry in tools:
        assert entry["inputSchema"]["additionalProperties"] is False
        # Hand-written tools stay terse. Generated experiment tools also carry
        # their physical effects and the instrument ceiling -- grounding the
        # model needs before it asks -- and are bounded separately.
        # Generated from the registry, with effects and ceilings: up to 400.
        generated = {e.tool for e in EXPERIMENTS.values() if e.id not in {"single_frame", "preview_pair"}}
        limit = 400 if entry["name"] in generated else 140
        assert len(entry["description"]) < limit
    frame_schema = next(t for t in tools if t["name"] == "acquire_single_frame")["inputSchema"]
    assert frame_schema["$defs"]["FrameInput"]["additionalProperties"] is False


def test_multiple_agents_share_coordinator_and_isolated_status(service):
    control, client, credentials = service
    a = tool(client, credentials[0], "acquire_single_frame", parameters())
    assert not a.get("isError")
    first = a["structuredContent"]
    assert first["status"] == "pending"
    second = tool(client, credentials[2], "acquire_single_frame", parameters())["structuredContent"]
    assert first["action_id"] != second["action_id"]
    stolen = tool(client, credentials[2], "get_action_status", {"action_id": first["action_id"]})
    assert stolen["isError"] is True
    assert "not_found" in stolen["content"][0]["text"]
    control.approve(first["action_id"])
    result = tool(client, credentials[0], "get_action_status", {"action_id": first["action_id"]})
    assert result["structuredContent"]["status"] == "completed"
    state = tool(client, credentials[2], "get_state")["structuredContent"]
    assert state["frames_remaining"] == control.MAX_FRAMES - 1
    assert state["hardware_enabled"] is False


def test_read_only_agent_cannot_request_acquisition(service):
    _, client, credentials = service
    response = tool(client, credentials[1], "acquire_single_frame", parameters())
    assert response["isError"] is True
    assert "forbidden" in response["content"][0]["text"]


@pytest.mark.parametrize("arguments", [
    {**parameters(), "principal": "operator"},
    {**parameters(), "approved": True},
    parameters(stage_x=1),
    parameters(size=True),
    parameters(size=1024),
    parameters(dwell_s="1e-6"),
    parameters(dwell_s=0),
    parameters(sample_id="../../escape"),
])
def test_invalid_or_extra_arguments_never_create_an_action(service, arguments):
    control, client, credentials = service
    response = rpc(client, credentials[0].token, "tools/call",
                   {"name": "acquire_single_frame", "arguments": arguments})
    body = response.json()
    assert "error" in body or body["result"].get("isError") is True
    assert control.pending() == []


def test_fixed_workflow_and_scoped_cancel(service):
    control, client, credentials = service
    workflows = tool(client, credentials[0], "list_approved_workflows")
    assert "preview_pair" in json.dumps(workflows)
    action = tool(client, credentials[0], "request_workflow",
                  {"workflow": "preview_pair", **parameters()})["structuredContent"]
    assert action["frames"] == 2
    cancelled = tool(client, credentials[0], "cancel_action", {"action_id": action["action_id"]})
    assert cancelled["structuredContent"]["status"] == "rejected"
    assert control.pending() == []


def test_agent_cannot_approve_or_call_arbitrary_vendor_methods(service):
    _, client, credentials = service
    for name in ("approve", "break_glass", "move_stage_by", "python", "vendor_rpc"):
        response = rpc(client, credentials[0].token, "tools/call",
                       {"name": name, "arguments": {}})
        body = response.json()
        assert "error" in body or body["result"].get("isError") is True


def test_tokens_never_appear_in_audit(service):
    control, client, credentials = service
    tool(client, credentials[0], "acquire_single_frame", parameters())
    journal = (control.directory / "audit.jsonl").read_text()
    assert "scientist" in journal
    assert all(c.token not in journal for c in credentials)


def test_private_credentials_are_loaded_and_not_printed(tmp_path):
    token = secrets.token_urlsafe(32)
    path = tmp_path / "credentials.json"
    path.write_text(json.dumps({"agents": [
        {"name": "reader", "token": token, "permissions": ["read"]},
    ]}))
    path.chmod(0o600)
    loaded = load_credentials(path)
    assert loaded[0].name == "reader"
    assert token not in repr(loaded)
    path.chmod(0o644)
    with pytest.raises(ValueError, match="private regular"):
        load_credentials(path)


def test_credential_symlink_is_rejected(tmp_path):
    path = tmp_path / "credentials.json"
    path.write_text("{}")
    link = tmp_path / "link"
    link.symlink_to(path)
    with pytest.raises(OSError):
        load_credentials(link)


def test_invalid_credential_errors_do_not_disclose_tokens(tmp_path):
    path = tmp_path / "credentials.json"
    path.write_text(json.dumps({"agents": [
        {"name": "reader", "token": "short-but-secret", "permissions": ["read"]},
    ]}))
    path.chmod(0o600)
    with pytest.raises(ValueError) as error:
        load_credentials(path)
    assert "short-but-secret" not in str(error.value)


@pytest.mark.parametrize("agents", [
    [{"name": "reader", "token": "short", "permissions": ["read"]}],
    [{"name": "reader", "token": "x" * 40, "permissions": ["approve"]}],
    [{"name": "reader", "token": "x" * 40, "permissions": ["acquire"]}],
    [{"name": "reader", "token": "x" * 40, "permissions": ["read"], "hardware": True}],
    [{"name": "operator", "token": "x" * 40, "permissions": ["read"]}],
    [{"name": "reader", "token": "x" * 40, "permissions": ["read"],
      "model": {"weights_sha256": "not-a-hash"}}],
    [{"name": "reader", "token": "x" * 40, "permissions": ["read"],
      "model": {"endpoint": "https://user:pw@example.org/v1"}}],
    [{"name": "reader", "token": "x" * 40, "permissions": ["read"],
      "model": {"model_id": "m", "verified": True}}],
    [{"name": "one", "token": "x" * 40, "permissions": ["read"]},
     {"name": "two", "token": "x" * 40, "permissions": ["read"]}],
])
def test_invalid_credentials_fail_before_server_start(tmp_path, agents):
    path = tmp_path / "credentials.json"
    path.write_text(json.dumps({"agents": agents}))
    path.chmod(0o600)
    with pytest.raises(ValueError):
        load_credentials(path)


def test_a_declared_model_reaches_the_principal(tmp_path):
    path = tmp_path / "credentials.json"
    path.write_text(json.dumps({"agents": [
        {"name": "local", "token": secrets.token_urlsafe(32), "permissions": ["read", "acquire"],
         "model": {"model_id": "local-model-7b", "endpoint": "http://127.0.0.1:8080/v1",
                   "weights_sha256": "ab" * 32}},
    ]}))
    path.chmod(0o600)
    (credential,) = load_credentials(path)
    model = credential.principal().model
    assert model.public() == {"model_id": "local-model-7b", "endpoint": "http://127.0.0.1:8080/v1",
                              "weights_sha256": "ab" * 32}


# --- tools generated from the experiment registry ----------------------------------


def test_generated_tools_match_the_registry(service):
    from nimbus.agent.registry import EXPERIMENTS

    _, client, credentials = service
    tools = {t["name"]: t for t in rpc(client, credentials[0].token, "tools/list")
             .json()["result"]["tools"]}
    for name in ("point_eds", "eds_map"):
        entry = EXPERIMENTS[name]
        schema = tools[entry.tool]["inputSchema"]
        model = next(iter(schema["$defs"].values()))
        assert set(model["properties"]) == {p.name for p in entry.params}
        assert model["additionalProperties"] is False
        for param in entry.params:
            prop = model["properties"][param.name]
            if param.maximum is not None:
                assert prop["maximum"] == param.maximum
            if param.minimum is not None:
                assert prop["minimum"] == param.minimum
    # The model is told the instrument ceiling before it asks.
    assert "at most 0.09 s" in tools["request_eds_map"]["description"]


def test_a_five_second_map_dwell_is_refused_at_the_transport(service):
    control, client, credentials = service
    result = tool(client, credentials[0], "request_eds_map",
                  {"parameters": {"sample_id": SAMPLE, "dwell_per_pixel_s": 5.0}})
    assert result["isError"] is True and "invalid_parameters" in result["content"][0]["text"]
    assert control.pending() == []


def test_an_over_ceiling_map_dwell_is_refused_with_its_source(service):
    control, client, credentials = service
    result = tool(client, credentials[0], "request_eds_map",
                  {"parameters": {"sample_id": SAMPLE, "dwell_per_pixel_s": 0.5}})
    assert result["isError"] is True
    text = result["content"][0]["text"]
    assert "instrument_limit" in text and "JEM-F200" in text
    assert control.pending() == []
    journal = (control.directory / "audit.jsonl").read_text()
    assert '"code": "instrument_limit"' in journal


def test_a_point_eds_request_through_mcp_is_pending_until_approved(service):
    control, client, credentials = service
    result = tool(client, credentials[0], "request_point_eds",
                  {"parameters": {"sample_id": SAMPLE, "eds_dwell_s": 0.5,
                                  "row_fraction": 0.25, "survey_size": 64}})
    action = result["structuredContent"]
    assert action["status"] == "pending" and action["workflow"] == "point_eds"
    assert action["parameters"]["col_fraction"] == 0.0  # the default, made explicit
    assert not any(name == "acquire_eds" for name, _ in control._scope.calls)


def test_an_observer_cannot_request_an_experiment(service):
    _, client, credentials = service
    result = tool(client, credentials[1], "request_point_eds",
                  {"parameters": {"sample_id": SAMPLE, "eds_dwell_s": 0.5}})
    assert result["isError"] is True and "forbidden" in result["content"][0]["text"]


def test_the_generated_description_is_served_at_connection(service):
    control, client, credentials = service
    response = rpc(client, credentials[0].token, "initialize", {
        "protocolVersion": "2025-11-25", "capabilities": {},
        "clientInfo": {"name": "test", "version": "0"},
    })
    assert response.status_code == 200, response.text
    assert response.json()["result"]["instructions"] == control.instructions()


def test_every_route_the_model_is_told_about_is_a_real_tool(service):
    control, client, credentials = service
    served = {t["name"] for t in rpc(client, credentials[0].token, "tools/list")
              .json()["result"]["tools"]}
    for entry in control.list_workflows(control._principals["scientist"]):
        for route in entry.get("tools", ()):
            assert route.split("(")[0] in served, route
            if "(" in route:
                assert route.split('"')[1] in control.WORKFLOWS


def test_describe_experiment_through_mcp(service):
    _, client, credentials = service
    result = tool(client, credentials[1], "describe_experiment", {"experiment": "eds_map"})
    assert not result.get("isError")
    assert result["structuredContent"]["available"] is False  # the observer
    assert result["structuredContent"]["instrument_limits"][0]["maximum"] == 0.09
    refused = tool(client, credentials[0], "describe_experiment", {"experiment": "x" * 65})
    assert refused.get("isError")
