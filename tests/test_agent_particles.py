"""The particle workflows through the agent interface: a survey, then particles.

The notebooks (``examples/particle_4dstem.ipynb``, ``particle_eds.ipynb``)
take a survey, find particles, let a person choose, and run one acquisition
per chosen particle. Through the agent those are two requests -- a survey,
then one naming the survey and the chosen numbers -- with the operator
approving each. These tests hold the coordinator to that, and the agent app
to what it may pass to a model.
"""

from __future__ import annotations

import dataclasses
import json
import threading
import time
from pathlib import Path

import h5py
import pytest

pytest.importorskip("skimage")  # particle detection

from nimbus.agent.control import AgentError, Principal, SimulatorCoordinator
from nimbus.agent.registry import EXPERIMENTS, PROFILES, MAX_PARTICLES, Refusal
from nimbus.agent.surveys import MAX_AGE_S
from nimbus.processing.particle_targets import ParticleTarget

SCIENTIST = Principal("scientist", frozenset({"read", "acquire"}))
SECOND = Principal("second", frozenset({"read", "acquire"}))
SAMPLE = "fkf-au-20261213-01"


@pytest.fixture(autouse=True)
def _no_catalog(monkeypatch):
    monkeypatch.delenv("NIMBUS_CATALOG_HOST", raising=False)


@pytest.fixture
def clock():
    return [0.0]


@pytest.fixture
def control(tmp_path, clock):
    with SimulatorCoordinator(tmp_path / "session", (SCIENTIST, SECOND),
                              clock=lambda: clock[0], max_scan_seconds=3600) as coordinator:
        yield coordinator


def survey(control, purpose="4dstem", principal=SCIENTIST, **more) -> dict:
    action = control.request_experiment(
        principal, "particle_survey", {"sample_id": SAMPLE, "purpose": purpose, **more})
    done = control.approve(action["action_id"])
    assert done["status"] == "completed"
    return done


def run_parameters(uri: str) -> dict:
    with h5py.File(uri.removeprefix("file://")) as f:
        raw = f["entry/nimbus/run_parameters"][()]
    return json.loads(raw.decode() if isinstance(raw, bytes) else raw)


# --- the survey ---------------------------------------------------------------------


def test_a_survey_is_archived_and_returns_a_numbered_table(control):
    done = survey(control)
    [result] = done["results"]
    assert result["purpose"] == "4dstem" and result["particles_found"] >= 3
    assert len(result["particles"]) == result["particles_found"]
    first = result["particles"][0]
    assert set(first) == {"number", "row_fraction", "col_fraction", "radius_px",
                          "radius_nm", "max_scan_points"}
    assert all(-1 <= p["row_fraction"] <= 1 for p in result["particles"])
    # The survey is its own archived run, made through the external scan
    # controller: its pixels are the positions a 4D-STEM scan addresses.
    [archive] = done["artifacts"]
    assert Path(archive.removeprefix("file://")).is_file()
    stored = control._surveys[result["survey_id"]]
    assert stored.run_id in archive
    assert any(name == "acquire_haadf_mdp" for name, _ in control._scope.calls)
    events = [json.loads(line) for line in (control.directory / "audit.jsonl").read_text().splitlines()]
    assert any(e["event"] == "survey_created" and e["survey_id"] == result["survey_id"]
               for e in events)


def test_an_eds_survey_uses_the_microscopes_own_raster(control):
    calls_before = len(control._scope.calls)
    done = survey(control, purpose="eds", survey_dwell_s=3e-6)
    assert done["results"][0]["purpose"] == "eds"
    assert "max_scan_points" not in done["results"][0]["particles"][0]
    new = [name for name, _ in control._scope.calls[calls_before:]]
    assert "acquire_haadf" in new and "acquire_haadf_mdp" not in new


def test_describe_survey_reads_the_latest_and_says_when_it_is_stale(control, clock):
    with pytest.raises(AgentError, match="unknown_survey"):
        control.describe_survey(SCIENTIST)
    survey_id = survey(control)["results"][0]["survey_id"]
    read = control.describe_survey(SCIENTIST)
    assert read["survey_id"] == survey_id and read["usable"] is True
    clock[0] += MAX_AGE_S + 1
    read = control.describe_survey(SCIENTIST, survey_id)
    assert read["usable"] is False and "older than" in read["reason"]
    with pytest.raises(AgentError, match="unknown_survey"):
        control.describe_survey(SECOND, survey_id)


# --- requests that name a survey ----------------------------------------------------


def test_4dstem_runs_one_archive_per_particle_recording_why(control):
    survey_done = survey(control)
    survey_id = survey_done["results"][0]["survey_id"]
    survey_run = control._surveys[survey_id].run_id
    action = control.request_experiment(SCIENTIST, "particle_4dstem", {
        "survey_id": survey_id, "particles": [1, 0], "scan_points": 6})
    assert action["frames"] == 2
    done = control.approve(action["action_id"])
    assert done["status"] == "completed" and len(done["artifacts"]) == 2
    assert [r["particle"] for r in done["results"]] == [1, 0]
    assert all(r["patterns"] == r["points"] == 36 for r in done["results"])
    for order, uri in enumerate(done["artifacts"]):
        caller = run_parameters(uri)["caller"]
        # What the notebook's decision dict records, plus the survey's own run.
        assert caller["survey_run_id"] == survey_run and caller["survey_id"] == survey_id
        assert caller["confirmed"] == [1, 0] and caller["order"] == order
        assert caller["particle"]["index"] == [1, 0][order] and caller["particle"]["box"]
        assert len(caller["found"]) == survey_done["results"][0]["particles_found"]
        with h5py.File(uri.removeprefix("file://")) as f:
            assert f"decision_{action['action_id']}" in f["entry/nimbus/decisions"]
    # The run is charged its own survey scan per particle as well as the points.
    entry = EXPERIMENTS["particle_4dstem"]
    per_particle = entry.beam_seconds(done["parameters"]) + 256 * 256 * 2e-5
    assert control.get_state(SCIENTIST)["scan_seconds_remaining"] == pytest.approx(
        3600 - 256 * 256 * 2e-5 - 2 * per_particle)


def test_eds_runs_one_spectrum_per_particle_with_its_drift(control):
    survey_id = survey(control, purpose="eds", survey_dwell_s=3e-6)["results"][0]["survey_id"]
    done = control.approve(control.request_experiment(SCIENTIST, "particle_eds", {
        "survey_id": survey_id, "particles": [0, 2], "eds_dwell_s": 0.5})["action_id"])
    assert len(done["artifacts"]) == 2
    for result in done["results"]:
        assert result["eds_counts"] > 0 and len(result["drift_px"]) == 2
    caller = run_parameters(done["artifacts"][1])["caller"]
    assert caller["confirmed"] == [0, 2] and caller["particle"]["index"] == 2


def test_a_request_must_name_a_usable_survey_of_the_right_kind(control, clock):
    survey_id = survey(control)["results"][0]["survey_id"]
    four_d = {"survey_id": survey_id, "particles": [0], "scan_points": 6}
    with pytest.raises(AgentError, match="unknown_survey"):
        control.request_experiment(SCIENTIST, "particle_4dstem", {**four_d, "survey_id": "s0"})
    with pytest.raises(AgentError, match="unknown_survey"):   # another agent's survey
        control.request_experiment(SECOND, "particle_4dstem", four_d)
    with pytest.raises(AgentError, match="wrong_survey"):
        control.request_experiment(SCIENTIST, "particle_eds", {
            "survey_id": survey_id, "particles": [0], "eds_dwell_s": 1.0})
    clock[0] += MAX_AGE_S + 1
    with pytest.raises(AgentError, match="stale_survey.*older than"):
        control.request_experiment(SCIENTIST, "particle_4dstem", four_d)
    clock[0] = 0.0
    control.invalidate()
    with pytest.raises(AgentError, match="stale_survey.*ownership"):
        control.request_experiment(SCIENTIST, "particle_4dstem", four_d)


def test_the_particles_must_be_on_the_survey_and_fit_the_scan(control):
    survey_id = survey(control)["results"][0]["survey_id"]
    with pytest.raises(AgentError, match="invalid_parameters.*no particle.*99"):
        control.request_experiment(SCIENTIST, "particle_4dstem", {
            "survey_id": survey_id, "particles": [0, 99]})
    # A particle too small for the scan: one survey pixel per point at least.
    stored = control._surveys[survey_id]
    control._surveys[survey_id] = dataclasses.replace(stored, targets=(
        ParticleTarget(0, 100.0, 100.0, 0.7, 1.0, None),))
    with pytest.raises(AgentError, match="not_scannable.*16x16"):
        control.request_experiment(SCIENTIST, "particle_4dstem", {
            "survey_id": survey_id, "particles": [0], "scan_points": 16})
    assert not control.pending()


@pytest.mark.parametrize("particles", [[], [1, 1], [True], [-1], ["0"],
                                       list(range(MAX_PARTICLES + 1))])
def test_particle_lists_are_strict(particles):
    with pytest.raises(Refusal, match="particles"):
        EXPERIMENTS["particle_eds"].validate(
            {"survey_id": "s1", "particles": particles, "eds_dwell_s": 1.0},
            PROFILES["jeol-f200"])


def test_a_request_the_budget_cannot_cover_is_refused_before_approval(tmp_path):
    with SimulatorCoordinator(tmp_path / "session", (SCIENTIST,)) as control:
        survey_id = survey(control)["results"][0]["survey_id"]
        # Two 10x10 particles at ~1 s a point: ~200 s against the default 120 s.
        with pytest.raises(AgentError, match="exposure_limit"):
            control.request_experiment(SCIENTIST, "particle_4dstem", {
                "survey_id": survey_id, "particles": [0, 1]})
        assert not control.pending()


def test_a_particle_that_cannot_be_registered_is_skipped_not_failed(control, monkeypatch):
    import nimbus.experiments.lut_4dstem as lut

    survey_id = survey(control)["results"][0]["survey_id"]

    def unregistrable(*args, **kwargs):
        raise lut.RegistrationError("confidence 0.12 below 0.5")

    monkeypatch.setattr(lut, "run_lut_4dstem", unregistrable)
    done = control.approve(control.request_experiment(SCIENTIST, "particle_4dstem", {
        "survey_id": survey_id, "particles": [0], "scan_points": 6})["action_id"])
    assert done["status"] == "completed" and done["artifacts"] == []
    assert done["results"] == [{"particle": 0, "skipped": "registration",
                                "skipped_detail": "confidence 0.12 below 0.5"}]


def test_the_hardware_gate_is_declared_and_shown(control):
    entry = EXPERIMENTS["particle_4dstem"]
    assert entry.hardware_gate and "camera" in entry.hardware_gate
    assert "Simulator only" in entry.describe(control.profile)
    assert "Simulator only" in control.instructions()
    assert control.describe_experiment(SCIENTIST, "particle_4dstem")["hardware_gate"]


# --- the operator, and reads during a run -------------------------------------------


def test_the_operator_sees_the_chosen_particles_before_approving(control, capsys):
    from nimbus.agent.__main__ import show_survey

    survey_id = survey(control)["results"][0]["survey_id"]
    action = control.request_experiment(SCIENTIST, "particle_4dstem", {
        "survey_id": survey_id, "particles": [2, 0], "scan_points": 6})
    shown = []
    show_survey(control, action["action_id"], shown.append)
    out = capsys.readouterr().out
    assert f"Survey {survey_id}" in out and "chosen: 2, 0" in out
    try:
        import matplotlib.figure  # noqa: F401
    except ImportError:
        assert "not drawn" in out and not shown
    else:
        assert shown and shown[0].is_file() and shown[0].parent.name == "overlays"


def test_status_reads_answer_while_a_run_executes(control, monkeypatch):
    survey_id = survey(control)["results"][0]["survey_id"]
    started, release = threading.Event(), threading.Event()
    original = control._scope.acquire_haadf_mdp

    def slow(*args, **kwargs):
        started.set()
        assert release.wait(10)
        return original(*args, **kwargs)

    monkeypatch.setattr(control._scope, "acquire_haadf_mdp", slow)
    action = control.request_experiment(SCIENTIST, "particle_4dstem", {
        "survey_id": survey_id, "particles": [0], "scan_points": 6})
    approval = threading.Thread(target=control.approve, args=(action["action_id"],))
    approval.start()
    try:
        assert started.wait(10)
        t0 = time.monotonic()
        assert control.get_action(SCIENTIST, action["action_id"])["status"] == "running"
        assert control.describe_survey(SCIENTIST)["survey_id"] == survey_id
        assert time.monotonic() - t0 < 2
    finally:
        release.set()
        approval.join(30)
    assert control.get_action(SCIENTIST, action["action_id"])["status"] == "completed"


# --- what the agent app passes on ---------------------------------------------------


def test_the_app_keeps_only_allowed_result_fields_and_codes():
    pytest.importorskip("mcp")
    from nimbus.agent_app.bridge import filtered_result

    raw = {
        "action_id": "a1", "status": "completed", "simulation": True,
        "workflow": "particle_4dstem", "frames": 2, "artifacts": ["file:///private/x.nxs"],
        "results": [
            {"survey_id": "s1", "particles": [{"number": 0, "row_fraction": 0.1,
                                               "secret": "private"}],
             "sample_id": "private-sample"},
            {"particle": 1, "skipped": "registration", "skipped_detail": "private detail",
             "drift": "free text, private"},
            {"particle": 2, "patterns": 36, "points": 36, "drift_px": [0.1, 0.0]},
        ],
    }
    filtered = filtered_result("get_action_status", raw)
    assert "private" not in json.dumps(filtered)
    assert filtered["results"] == [
        {"survey_id": "s1", "particles": [{"number": 0, "row_fraction": 0.1}]},
        {"particle": 1, "skipped": "registration"},
        {"particle": 2, "patterns": 36, "points": 36, "drift_px": [0.1, 0.0]},
    ]
    survey_read = filtered_result("describe_survey", {
        "simulation": True, "survey_id": "s1", "usable": True, "reason": None,
        "particles": [{"number": 3, "radius_nm": 8.5, "note": "private"}],
        "sample_id": "private-sample"})
    assert "private" not in json.dumps(survey_read)


# --- the whole conversation, over the real transport ---------------------------------


def test_a_particle_conversation_end_to_end(tmp_path):
    """Two turns -- survey, then 4D-STEM on chosen particles -- through a real
    MCP server and client, the agent app's conversation, a scripted model and
    an operator approving on another thread."""
    pytest.importorskip("mcp")
    import asyncio
    import secrets
    import socket

    import httpx
    import httpx2
    import uvicorn
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    from nimbus.agent.mcp import Credential, create_server
    from nimbus.agent_app.bridge import ChatSession, OpenAICompatible

    token = secrets.token_urlsafe(32)
    credential = Credential(name="scientist", token=token, permissions=["read", "acquire"])
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]

    seen: list[dict] = []          # every request the "model" received

    def model(request):
        payload = json.loads(request.content)
        seen.append(payload)
        last = payload["messages"][-1]
        tool = lambda name, arguments: {"role": "assistant", "tool_calls": [{  # noqa: E731
            "id": f"call-{len(seen)}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)}}]}
        user = next(m["content"] for m in reversed(payload["messages"])
                    if m["role"] == "user" and not m["content"].startswith("Nimbus state"))
        if last["role"] != "tool":
            if user.startswith("Survey"):
                message = tool("request_particle_survey", {"parameters": {
                    "sample_id": SAMPLE, "purpose": "4dstem"}})
            else:
                message = tool("describe_survey", {})
        else:
            result = json.loads(last["content"])
            if "usable" in result:                    # the survey, read back
                message = tool("request_particle_4dstem", {"parameters": {
                    "survey_id": result["survey_id"], "particles": [0, 2], "scan_points": 6}})
            elif result.get("workflow") == "particle_survey":
                found = result["results"][0]["particles_found"]
                message = {"role": "assistant", "content": f"Found {found} particles."}
            else:
                done = sum(r["patterns"] for r in result["results"])
                message = {"role": "assistant",
                           "content": f"{result['status']}: {done} patterns."}
        reason = "tool_calls" if "tool_calls" in message else "stop"
        return httpx.Response(200, json={"choices": [{"message": message, "finish_reason": reason}]})

    with SimulatorCoordinator(tmp_path / "session", (credential.principal(),),
                              max_scan_seconds=3600) as control:
        server = uvicorn.Server(uvicorn.Config(
            create_server(control, (credential,), port=port).streamable_http_app(),
            host="127.0.0.1", port=port, log_level="warning"))
        serving = threading.Thread(target=server.run, daemon=True)
        serving.start()
        stop = threading.Event()

        def operator():
            # Approves whatever is pending, as the person at the console would.
            while not stop.is_set():
                for action in control.pending():
                    control.approve(action["action_id"])
                time.sleep(0.05)

        approving = threading.Thread(target=operator, daemon=True)
        try:
            deadline = time.monotonic() + 15
            while not server.started:
                assert time.monotonic() < deadline and serving.is_alive()
                time.sleep(0.05)
            approving.start()

            async def converse():
                async with httpx2.AsyncClient(headers={"Authorization": f"Bearer {token}"},
                                              timeout=30) as client:
                    async with streamable_http_client(
                            f"http://127.0.0.1:{port}/mcp", http_client=client) as (read, write):
                        async with ClientSession(read, write) as session:
                            initialized = await session.initialize()
                            async with httpx.AsyncClient(
                                    transport=httpx.MockTransport(model)) as model_client:
                                conversation = ChatSession(
                                    session, OpenAICompatible(
                                        model_client, "http://127.0.0.1:8000/v1", "m", ""),
                                    instructions=initialized.instructions,
                                    allow_acquisition=True, wait=True, poll_s=0.05)
                                await conversation.start()
                                return [await conversation.turn("Survey for particles"),
                                        await conversation.turn("4D-STEM on 0 and 2")]

            answers = asyncio.run(converse())
        finally:
            stop.set()
            server.should_exit = True
            serving.join(10)
            approving.join(5)

        assert answers[0].startswith("Found ") and answers[1] == "completed: 72 patterns."
        archives = list((control.directory / "runs").rglob("acquisition.nxs"))
        assert len(archives) == 3                      # the survey and two particles
        # The model was told the flow, and saw tables -- never a sample, path or image.
        assert "Particles: request a particle_survey first" in seen[0]["messages"][1]["content"]
        after_first = json.dumps([m for p in seen for m in p["messages"] if m["role"] == "tool"])
        assert "file://" not in after_first and SAMPLE not in after_first
        assert "particles_found" in after_first
