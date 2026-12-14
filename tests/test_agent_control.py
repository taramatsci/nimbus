from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError

import pytest

from nimbus.agent.control import AgentError, FrameParameters, Principal, SimulatorCoordinator

SAMPLE = "fkf-au-20261008-01"
SCIENTIST = Principal("scientist", frozenset({"read", "acquire", "workflow"}))
OBSERVER = Principal("observer", frozenset({"read"}))
SECOND = Principal("second", frozenset({"read", "acquire", "workflow"}))


@pytest.fixture
def coordinator(tmp_path):
    with SimulatorCoordinator(tmp_path / "session", (SCIENTIST, OBSERVER, SECOND)) as control:
        yield control


def request(control, principal=SCIENTIST, **kwargs):
    return control.request(principal, FrameParameters(SAMPLE, **kwargs))["action_id"]


def archives(control):
    """Every packaged archive the session wrote (one run per frame)."""
    return sorted(control.directory.rglob("acquisition.nxs"))


def complete_archives(control):
    found = []
    for archive in archives(control):
        manifest = json.loads((archive.parent / "run.json").read_text())
        if manifest.get("complete"):
            found.append(archive)
    return found


@pytest.mark.parametrize("size", [True, 63, 512, 128.0, "128"])
def test_size_is_strict_and_bounded(size):
    with pytest.raises(ValueError):
        FrameParameters(SAMPLE, size=size)


@pytest.mark.parametrize("dwell", [True, "1e-6", float("nan"), float("inf"), 0, -1, 1e-4])
def test_dwell_is_finite_strict_and_bounded(dwell):
    with pytest.raises(ValueError):
        FrameParameters(SAMPLE, dwell_s=dwell)


def test_invalid_sample_is_rejected():
    with pytest.raises(ValueError):
        FrameParameters("../../sample")


def test_request_is_immutable():
    parameters = FrameParameters(SAMPLE)
    with pytest.raises(FrozenInstanceError):
        parameters.size = 256


def test_hardware_injection_is_not_an_option(tmp_path):
    with pytest.raises(TypeError):
        SimulatorCoordinator(tmp_path / "session", (SCIENTIST,), microscope=object())


def test_state_is_explicitly_simulated_and_read_only(coordinator):
    state = coordinator.get_state(OBSERVER)
    assert state["hardware_enabled"] is False
    assert state["simulation"] is True
    assert state["beam_blanked"] is True
    assert state["observed_at_ns"] > 0
    assert not any(name == "acquire_haadf" for name, _ in coordinator._scope.calls)


def test_permissions_are_server_side(coordinator):
    with pytest.raises(AgentError, match="forbidden"):
        request(coordinator, OBSERVER)
    forged = Principal(OBSERVER.name, SCIENTIST.permissions)
    with pytest.raises(AgentError, match="unauthorized"):
        request(coordinator, forged)
    with pytest.raises(AgentError, match="forbidden"):
        coordinator.request(OBSERVER, FrameParameters(SAMPLE), as_workflow=True)


def test_request_does_not_execute_without_operator(coordinator):
    action_id = request(coordinator)
    assert coordinator.get_action(SCIENTIST, action_id)["status"] == "pending"
    assert not any(name == "acquire_haadf" for name, _ in coordinator._scope.calls)
    assert not complete_archives(coordinator)


def test_approval_consumed_once_and_artifact_bounded(coordinator):
    action_id = request(coordinator, size=64)
    result = coordinator.approve(action_id)
    assert result["status"] == "completed"
    assert result["parameters"] == {"sample_id": SAMPLE, "size": 64, "dwell_s": 1e-6}
    assert len(result["artifacts"]) == 1
    # The artifact is an archived NXem run, not a bare array.
    (archive,) = archives(coordinator)
    assert result["artifacts"] == [archive.as_uri()]
    import h5py

    with h5py.File(archive) as f:
        assert f["/entry/definition"][()] == b"NXem"
        assert f["/entry/measurement/event_00000/image/image_2d/real"].shape == (64, 64)
    assert json.loads((archive.parent / "run.json").read_text())["complete"] is True
    assert coordinator.get_state(SCIENTIST)["beam_blanked"] is True
    with pytest.raises(AgentError, match="not_pending"):
        coordinator.approve(action_id)
    assert sum(name == "acquire_haadf" for name, _ in coordinator._scope.calls) == 1
    assert len(archives(coordinator)) == 1


def test_agent_cannot_read_or_cancel_another_agents_action(coordinator):
    action_id = request(coordinator)
    for operation in (coordinator.get_action, coordinator.cancel):
        with pytest.raises(AgentError, match="not_found"):
            operation(SECOND, action_id)


def test_cancellation_and_ownership_change_prevent_execution(coordinator):
    cancelled = request(coordinator)
    coordinator.cancel(SCIENTIST, cancelled)
    with pytest.raises(AgentError, match="not_pending"):
        coordinator.approve(cancelled)
    stale = request(coordinator)
    coordinator.invalidate()
    with pytest.raises(AgentError, match="not_pending"):
        coordinator.approve(stale)
    assert coordinator.get_action(SCIENTIST, stale)["error"] == "ownership_changed"


def test_expired_approval_never_executes(tmp_path):
    now = [0.0]
    with SimulatorCoordinator(tmp_path / "session", (SCIENTIST,), clock=lambda: now[0]) as control:
        action_id = request(control)
        now[0] = control.APPROVAL_TTL_S
        with pytest.raises(AgentError, match="not_pending"):
            control.approve(action_id)
        assert control.get_action(SCIENTIST, action_id)["status"] == "expired"


def test_approval_deadline_is_rechecked_on_execution_thread(tmp_path, monkeypatch):
    now = [0.0]
    with SimulatorCoordinator(tmp_path / "session", (SCIENTIST,), clock=lambda: now[0]) as control:
        action_id = request(control)
        original = control._executor.submit

        def delayed(function, *args, **kwargs):
            if function == control._execute:
                now[0] = control.APPROVAL_TTL_S
            return original(function, *args, **kwargs)

        monkeypatch.setattr(control._executor, "submit", delayed)
        with pytest.raises(AgentError, match="stale_approval"):
            control.approve(action_id)
        assert control.get_action(SCIENTIST, action_id)["status"] == "failed"
        assert not any(name == "acquire_haadf" for name, _ in control._scope.calls)


@pytest.mark.parametrize("capability", [False, None])
def test_unknown_or_missing_capability_fails_closed(coordinator, capability):
    action_id = request(coordinator)
    coordinator._capabilities["haadf"] = capability
    with pytest.raises(AgentError, match="capability_unavailable"):
        coordinator.approve(action_id)
    assert coordinator.get_action(SCIENTIST, action_id)["status"] == "failed"
    assert not complete_archives(coordinator)


def test_prepared_state_checked_at_execution_not_only_submission(coordinator):
    action_id = request(coordinator)
    coordinator._executor.submit(coordinator._scope.set_beam_blanked, False).result()
    with pytest.raises(AgentError, match="not_prepared"):
        coordinator.approve(action_id)


def test_workflow_is_fixed_and_whole_workflow_is_reserved(coordinator):
    with pytest.raises(AgentError, match="unknown_workflow"):
        coordinator.request(SCIENTIST, FrameParameters(SAMPLE), workflow="arbitrary", as_workflow=True)
    action = coordinator.request(
        SCIENTIST, FrameParameters(SAMPLE), workflow="preview_pair", as_workflow=True,
    )
    coordinator._frames_used = coordinator.MAX_FRAMES - 1
    with pytest.raises(AgentError, match="exposure_limit"):
        coordinator.approve(action["action_id"])
    assert not any(name == "acquire_haadf" for name, _ in coordinator._scope.calls)


def test_scan_time_limit_is_cumulative_across_agents(coordinator):
    coordinator._scan_seconds_used = coordinator.MAX_SCAN_SECONDS - 0.1
    # Each fits what is left when it is made; together they do not, so the
    # second is refused where the budget is charged, at execution.
    first = request(coordinator, size=256, dwell_s=1e-6)
    second = request(coordinator, SECOND, size=256, dwell_s=1e-6)
    coordinator.approve(first)
    with pytest.raises(AgentError, match="exposure_limit"):
        coordinator.approve(second)
    assert coordinator._frames_used == 1
    assert coordinator._scan_seconds_used == pytest.approx(
        coordinator.MAX_SCAN_SECONDS - 0.1 + 256**2 * 1e-6)
    # With the budget spent, a request is refused before anyone is asked to approve it.
    with pytest.raises(AgentError, match="exposure_limit"):
        request(coordinator, SECOND, size=256, dwell_s=1e-6)


def test_frame_count_limit_is_cumulative(coordinator):
    coordinator._frames_used = coordinator.MAX_FRAMES - 1
    coordinator.approve(request(coordinator))
    with pytest.raises(AgentError, match="exposure_limit"):
        coordinator.approve(request(coordinator, SECOND))
    assert coordinator._frames_used == coordinator.MAX_FRAMES


def test_actual_twentieth_frame_allowed_and_twenty_first_refused(coordinator):
    for index in range(20):
        principal = SCIENTIST if index % 2 == 0 else SECOND
        coordinator.approve(request(coordinator, principal, size=64))
    assert len(complete_archives(coordinator)) == 20
    with pytest.raises(AgentError, match="exposure_limit"):
        coordinator.approve(request(coordinator, SECOND, size=64))
    assert coordinator.get_state(SCIENTIST)["frames_remaining"] == 0
    assert len(complete_archives(coordinator)) == 20


def test_actual_scan_time_never_crosses_five_seconds(tmp_path):
    with SimulatorCoordinator(tmp_path / "s", (SCIENTIST, SECOND),
                              max_scan_seconds=5) as coordinator:
        _never_crosses_five_seconds(coordinator)


def _never_crosses_five_seconds(coordinator):
    # Seven 256-square scans at 10 us consume 4.58752 s; the eighth
    # would cross 5 s, even though the 20-frame limit has not been reached.
    for _ in range(7):
        coordinator.approve(request(coordinator, size=256, dwell_s=1e-5))
    assert coordinator._scan_seconds_used == pytest.approx(4.58752)
    with pytest.raises(AgentError, match="exposure_limit"):
        coordinator.approve(request(coordinator, SECOND, size=256, dwell_s=1e-5))
    assert coordinator._scan_seconds_used <= 5.0
    assert len(complete_archives(coordinator)) == 7


def test_a_failed_acquisition_leaves_an_archive_marked_incomplete(coordinator, monkeypatch):
    """The package's rule: an interrupted run is archived and says so."""
    def fail(**kwargs):
        raise RuntimeError("simulated acquisition failure")

    monkeypatch.setattr(coordinator._scope, "acquire_haadf", fail)
    with pytest.raises(RuntimeError):
        coordinator.approve(request(coordinator))
    assert archives(coordinator) and not complete_archives(coordinator)


def test_a_simulated_run_is_never_deposited_into_a_configured_catalog(coordinator, monkeypatch):
    monkeypatch.setenv("NIMBUS_CATALOG_HOST", "https://kadi.invalid")
    monkeypatch.setenv("NIMBUS_CATALOG_PAT", "not-a-real-token")
    coordinator.approve(request(coordinator, size=64))
    (archive,) = archives(coordinator)
    manifest = json.loads((archive.parent / "run.json").read_text())
    assert manifest["deposit"]["identifier"] is None
    assert "simulated run" in manifest["deposit"]["skipped"]


def test_the_archive_validates_against_nxem(coordinator):
    pytest.importorskip("pynxtools", reason="validation needs the nxem extra")
    from nimbus.nxem import validate, validation_findings

    coordinator.approve(request(coordinator, size=64))
    (archive,) = archives(coordinator)
    _valid, report = validate(archive)
    unexplained = [f for f in validation_findings(report)
                   if "AXISNAME_indices" not in f and "is NOT valid" not in f
                   and "atom_types" not in f and "preparation_date" not in f]
    assert not unexplained, unexplained


def test_failure_blanks_and_does_not_refund_budget(coordinator, monkeypatch):
    def fail(**kwargs):
        raise RuntimeError("simulated acquisition failure")

    monkeypatch.setattr(coordinator._scope, "acquire_haadf", fail)
    action_id = request(coordinator)
    with pytest.raises(RuntimeError, match="simulated acquisition failure"):
        coordinator.approve(action_id)
    assert coordinator.get_action(SCIENTIST, action_id)["status"] == "failed"
    assert coordinator.get_state(SCIENTIST)["beam_blanked"] is True
    assert coordinator._frames_used == 1


def test_a_run_without_an_archive_is_not_success(coordinator, monkeypatch):
    """Packaging that produced nothing must not read as a completed action."""
    import dataclasses

    from nimbus.agent import registry

    entry = registry.EXPERIMENTS["single_frame"]
    monkeypatch.setitem(registry.EXPERIMENTS, "single_frame",
                        dataclasses.replace(entry, runner=lambda *a, **k: None))
    action_id = request(coordinator)
    with pytest.raises(RuntimeError, match="without an archive"):
        coordinator.approve(action_id)
    result = coordinator.get_action(SCIENTIST, action_id)
    assert result["status"] == "failed"
    assert result["artifacts"] == []
    assert coordinator.get_state(SCIENTIST)["beam_blanked"] is True
    assert coordinator._frames_used == 1


def test_unconfirmed_cleanup_disables_further_actions(coordinator, monkeypatch):
    original = coordinator._scope.get_beam_blanked, coordinator._scope.set_beam_blanked
    # Blanked whenever asked, until the coordinator's own blank after the run:
    # that one cannot be confirmed. Not a fixed list of readings, because a run
    # reads the blank state itself as a pre/postcondition (main, H-5).
    blanked_by_cleanup = []                             # every set_beam_blanked value
    monkeypatch.setattr(coordinator._scope, "set_beam_blanked", blanked_by_cleanup.append)
    monkeypatch.setattr(coordinator._scope, "get_beam_blanked", lambda: True not in blanked_by_cleanup)
    with pytest.raises(AgentError, match="blanking_unconfirmed"):
        coordinator.approve(request(coordinator))
    assert blanked_by_cleanup == [False, True]          # unblanked to acquire, blanked after
    monkeypatch.setattr(coordinator._scope, "get_beam_blanked", original[0])
    monkeypatch.setattr(coordinator._scope, "set_beam_blanked", original[1])
    with pytest.raises(AgentError, match="faulted"):
        request(coordinator)


def test_queue_and_session_memory_are_bounded(coordinator):
    coordinator.MAX_PENDING = 1
    first = request(coordinator)
    with pytest.raises(AgentError, match="queue_full"):
        request(coordinator, SECOND)
    coordinator.cancel(SCIENTIST, first)
    coordinator.MAX_ACTIONS = 1
    with pytest.raises(AgentError, match="session_limit"):
        request(coordinator)


def test_multiple_agents_share_one_client_thread_and_no_workflow_interleaving(coordinator, monkeypatch):
    original = coordinator._scope.acquire_haadf
    calls = []

    def observe(**kwargs):
        calls.append((threading.get_ident(), kwargs["dwell"]))
        return original(**kwargs)

    monkeypatch.setattr(coordinator._scope, "acquire_haadf", observe)
    a = coordinator.request(SCIENTIST, FrameParameters(SAMPLE, dwell_s=1e-6),
                            workflow="preview_pair", as_workflow=True)
    b = coordinator.request(SECOND, FrameParameters(SAMPLE, dwell_s=2e-6),
                            workflow="preview_pair", as_workflow=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(coordinator.approve, [a["action_id"], b["action_id"]]))
    assert all(result["status"] == "completed" for result in results)
    assert len({thread_id for thread_id, _ in calls}) == 1
    dwells = [dwell for _, dwell in calls]
    assert dwells in ([1e-6, 1e-6, 2e-6, 2e-6], [2e-6, 2e-6, 1e-6, 1e-6])


def test_audit_is_durable_and_attributes_request_and_approval(coordinator):
    action_id = request(coordinator)
    coordinator.approve(action_id)
    events = [json.loads(line) for line in (coordinator.directory / "audit.jsonl").read_text().splitlines()]
    assert [e["event"] for e in events] == [
        "started", "requested", "approved", "execution_started", "completed",
    ]
    assert events[1]["actor"] == SCIENTIST.name
    assert events[2]["actor"] == "operator"
    assert events[1]["parameters"] == events[2]["parameters"]
    assert events[2]["action_id"] == action_id


def test_audit_failure_prevents_execution_and_latches_fault(coordinator, monkeypatch):
    def fail(fd):
        raise OSError("audit disk unavailable")

    action_id = request(coordinator)
    with monkeypatch.context() as patch:
        patch.setattr("nimbus.agent.control.os.fsync", fail)
        with pytest.raises(OSError, match="audit disk unavailable"):
            coordinator.approve(action_id)
    assert not any(name == "acquire_haadf" for name, _ in coordinator._scope.calls)
    with pytest.raises(AgentError, match="faulted"):
        request(coordinator)


def test_shutdown_blanks_even_when_audit_is_unavailable(coordinator, monkeypatch):
    coordinator._executor.submit(coordinator._scope.set_beam_blanked, False).result()

    def fail(fd):
        raise OSError("audit disk unavailable")

    monkeypatch.setattr("nimbus.agent.control.os.fsync", fail)
    with pytest.raises(OSError, match="audit disk unavailable"):
        coordinator.close()
    assert coordinator._scope.get_beam_blanked() is True
    assert coordinator._closed


def test_existing_session_cannot_be_overwritten(tmp_path):
    directory = tmp_path / "session"
    directory.mkdir()
    with pytest.raises(FileExistsError):
        SimulatorCoordinator(directory, (SCIENTIST,))


def test_close_invalidates_pending_and_is_idempotent(coordinator):
    request(coordinator)
    coordinator.close()
    coordinator.close()
    with pytest.raises(AgentError, match="closed"):
        coordinator.get_state(SCIENTIST)


# --- the LLM decision record (step 1b) -------------------------------------------


def test_every_archive_says_which_request_and_approval_produced_it(coordinator, monkeypatch):
    from nimbus.agent.decision import DECISION_SCHEMA, content_hash, read_decisions

    monkeypatch.setenv("NIMBUS_OPERATOR", "Test Operator")
    seen = coordinator.get_state(SCIENTIST)
    action_id = request(coordinator, size=64, dwell_s=2e-6)
    coordinator.approve(action_id)
    (archive,) = archives(coordinator)
    (record,) = read_decisions(archive)

    assert record["schema"] == DECISION_SCHEMA and record["decider_kind"] == "llm"
    assert record["decision_id"] == action_id
    assert record["decider"]["principal"] == "scientist"
    assert record["output"] == {"tool": "acquire_single_frame", "experiment": "single_frame",
                                "arguments": {"sample_id": SAMPLE, "size": 64, "dwell_s": 2e-6}}
    assert record["options"] == ["acquire_single_frame", "request_workflow:single_frame",
                                 "request_workflow:preview_pair", "request_point_eds",
                                 "request_eds_map", "request_particle_survey", "request_particle_eds", "request_particle_4dstem"]
    # What the agent had in front of it, by content -- not re-read at approval.
    assert record["inputs"]["state_read_by_principal"]["sha256"] == content_hash(seen)
    assert record["approval"]["by"] == "Test Operator"
    assert record["approval"]["at"] >= record["decided_at"]
    assert record["policy_version"]["registry"] == coordinator.registry_version
    assert record["produced"] == {"action_id": action_id, "frame_index": 0, "frames": 1}


def test_what_the_coordinator_cannot_see_is_recorded_as_unavailable(coordinator, monkeypatch):
    from nimbus.agent.decision import read_decisions

    monkeypatch.delenv("NIMBUS_OPERATOR", raising=False)
    monkeypatch.setattr("nimbus.agent.control.current_operator", lambda: None)
    coordinator.approve(request(coordinator, size=64))  # no get_state first
    (record,) = read_decisions(archives(coordinator)[0])
    assert record["inputs"]["operator_message"]["value"] == "unavailable"
    assert record["inputs"]["state_read_by_principal"]["value"] == "unavailable"
    assert record["approval"]["by"]["value"] == "unavailable"
    for key in ("model_id", "endpoint", "weights_sha256", "prompt_version"):
        assert record["decider"][key]["value"] == "unavailable"
        assert record["decider"][key]["reason"]
    assert "rationale" not in record


def test_the_declared_model_is_recorded_as_declared(tmp_path):
    from nimbus.agent.control import ModelDeclaration
    from nimbus.agent.decision import read_decisions

    model = ModelDeclaration(model_id="local-model-7b", endpoint="http://127.0.0.1:8080/v1",
                             prompt_version="nimbus-chat-1")
    agent = Principal("local", frozenset({"read", "acquire"}), model)
    with SimulatorCoordinator(tmp_path / "s", (agent,)) as control:
        control.approve(control.request(agent, FrameParameters(SAMPLE, size=64))["action_id"])
        (record,) = read_decisions(archives(control)[0])
    decider = record["decider"]
    assert decider["source"] == "operator-declared, not verified"
    assert decider["model_id"] == "local-model-7b" and decider["prompt_version"] == "nimbus-chat-1"
    assert decider["weights_sha256"]["value"] == "unavailable"
    # A principal without the workflow permission was offered no workflows.
    assert record["options"] == ["acquire_single_frame", "request_point_eds", "request_eds_map",
                                 "request_particle_survey", "request_particle_eds", "request_particle_4dstem"]


def test_a_workflow_writes_the_same_decision_into_each_of_its_runs(coordinator):
    from nimbus.agent.decision import read_decisions

    action_id = coordinator.request(SCIENTIST, FrameParameters(SAMPLE, size=64),
                                    workflow="preview_pair", as_workflow=True)["action_id"]
    coordinator.approve(action_id)
    records = [read_decisions(a)[0] for a in archives(coordinator)]
    assert len(records) == 2
    assert {r["decision_id"] for r in records} == {action_id}
    assert sorted(r["produced"]["frame_index"] for r in records) == [0, 1]
    assert all(r["output"]["tool"] == "request_workflow" for r in records)


def test_a_failed_run_still_carries_its_decision(coordinator, monkeypatch):
    from nimbus.agent.decision import read_decisions

    def fail(**kwargs):
        raise RuntimeError("simulated acquisition failure")

    monkeypatch.setattr(coordinator._scope, "acquire_haadf", fail)
    action_id = request(coordinator)
    with pytest.raises(RuntimeError):
        coordinator.approve(action_id)
    (archive,) = archives(coordinator)
    assert read_decisions(archive)[0]["decision_id"] == action_id


def test_a_changed_limit_changes_the_registry_version(tmp_path):
    class Wider(SimulatorCoordinator):
        MAX_FRAMES = 40

    with SimulatorCoordinator(tmp_path / "a", (SCIENTIST,)) as a, Wider(tmp_path / "b", (SCIENTIST,)) as b:
        assert a.registry_version != b.registry_version
        assert a.registry_version.startswith("sha256:")


def test_the_audit_names_the_decision_at_approval(coordinator):
    action_id = request(coordinator, size=64)
    coordinator.approve(action_id)
    rows = [json.loads(line) for line in (coordinator.directory / "audit.jsonl").read_text().splitlines()]
    (approved,) = [r for r in rows if r["event"] == "approved"]
    assert approved["decision_id"] == action_id
