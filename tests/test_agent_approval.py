"""Approving in a pop-up: what the window shows and does, without a display.

The window itself (``approval_window.run_approval_window``) is a thin tkinter
layer over :class:`ApprovalDesk`; these hold the desk and the coordinator's
operator calls to what the operator must see and be able to do.
"""

from __future__ import annotations

import json

import pytest

pytest.importorskip("skimage")  # particle detection

from nimbus.agent.approval_window import ApprovalDesk
from nimbus.agent.control import AgentError, Principal, SimulatorCoordinator

SCIENTIST = Principal("scientist", frozenset({"read", "acquire"}))
SAMPLE = "fkf-au-20261213-01"


@pytest.fixture(autouse=True)
def _no_catalog(monkeypatch):
    monkeypatch.delenv("NIMBUS_CATALOG_HOST", raising=False)


@pytest.fixture
def clock():
    return [0.0]


@pytest.fixture
def control(tmp_path, clock):
    with SimulatorCoordinator(tmp_path / "session", (SCIENTIST,), clock=lambda: clock[0],
                              max_scan_seconds=3600) as coordinator:
        yield coordinator


def survey_request(control):
    return control.request_experiment(SCIENTIST, "particle_survey",
                                      {"sample_id": SAMPLE, "purpose": "4dstem"})


def test_each_request_opens_one_window(control):
    desk = ApprovalDesk(control)
    first = survey_request(control)["action_id"]
    assert desk.new_requests() == [first]
    assert desk.new_requests() == []
    second = survey_request(control)["action_id"]
    assert desk.new_requests() == [second]


def test_the_request_card_shows_what_the_operator_decides_on(control):
    desk = ApprovalDesk(control)
    survey_id = control.approve(survey_request(control)["action_id"])["results"][0]["survey_id"]
    action = control.request_experiment(SCIENTIST, "particle_4dstem", {
        "survey_id": survey_id, "particles": [0, 2], "scan_points": 6})
    card = desk.request_card(action["action_id"])
    assert card.title == "Approve particle_4dstem?"
    for expected in ("requested by scientist", f"survey_id: {survey_id}", "particles: 0, 2",
                     "scan_points: 6", "Runs: 2.", "Beam time about", "not a dose",
                     "Simulator only:", "chosen: 0, 2", f"Survey {survey_id}"):
        assert expected in card.text, expected
    try:
        import matplotlib.figure  # noqa: F401
    except ImportError:
        assert card.image is None and "no survey image" in card.text
    else:
        assert card.image is not None and card.image.is_file()


def test_reject_declines_audits_and_cannot_be_approved_after(control):
    desk = ApprovalDesk(control)
    action_id = survey_request(control)["action_id"]
    assert desk.reject(action_id)["status"] == "rejected"
    assert control.get_action(SCIENTIST, action_id)["status"] == "rejected"
    assert desk.reject(action_id) is None              # already decided: left alone
    with pytest.raises(AgentError, match="not_pending"):
        control.approve(action_id)
    events = [json.loads(line)["event"]
              for line in (control.directory / "audit.jsonl").read_text().splitlines()]
    assert "rejected" in events and "approved" not in events
    assert not any(name.startswith("acquire") for name, _ in control._scope.calls)


def test_the_countdown_follows_the_coordinators_clock(control, clock):
    action_id = survey_request(control)["action_id"]
    assert control.approval_view(action_id)["expires_in_s"] == control.APPROVAL_TTL_S
    clock[0] += 45
    assert control.approval_view(action_id)["expires_in_s"] == pytest.approx(15)
    clock[0] += 20
    view = control.approval_view(action_id)
    assert view["status"] == "expired" and view["expires_in_s"] is None
    assert ApprovalDesk(control).reject(action_id) is None


def test_the_outcome_card_shows_the_runs_and_a_survey_its_particles(control):
    desk = ApprovalDesk(control)
    action_id = survey_request(control)["action_id"]
    desk.approve(action_id)
    card = desk.outcome_card(action_id)
    assert card.title == "particle_survey: completed"
    assert "1 archived run(s)" in card.text and "particles_found" in card.text
    assert " #    row    col" in card.text            # the particle table


def test_a_failed_approval_says_why(control):
    desk = ApprovalDesk(control)
    action_id = survey_request(control)["action_id"]
    card = desk.outcome_card(action_id, AgentError("stale_approval", "request is no longer current"))
    assert card.title.endswith("not completed") and "stale_approval" in card.text


def test_the_agent_app_treats_rejected_as_final():
    pytest.importorskip("mcp")
    from nimbus.agent_app.bridge import FINAL_STATUSES

    assert {"rejected", "expired", "failed", "completed"} <= FINAL_STATUSES
