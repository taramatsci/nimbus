"""The experiment registry and validator: what an agent may ask for, and within what."""

from __future__ import annotations

import pytest

from nimbus.agent.control import AgentError, Principal, SimulatorCoordinator
from nimbus.agent.registry import EXCLUDED, EXPERIMENTS, PROFILES, Refusal

SAMPLE = "fkf-au-20261112-01"
F200 = PROFILES["jeol-f200"]
NONE = PROFILES["unprofiled"]
SCIENTIST = Principal("scientist", frozenset({"read", "acquire", "workflow"}))
OBSERVER = Principal("observer", frozenset({"read"}))


@pytest.fixture(autouse=True)
def _no_catalog(monkeypatch):
    for name in ("NIMBUS_CATALOG_HOST", "NIMBUS_CATALOG_PAT"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def control(tmp_path):
    with SimulatorCoordinator(tmp_path / "s", (SCIENTIST, OBSERVER),
                              max_scan_seconds=600) as coordinator:
        yield coordinator


def eds_map(**kwargs):
    return {"sample_id": SAMPLE, "dwell_per_pixel_s": 0.05, **kwargs}


# --- the validator, without an instrument -------------------------------------------


def test_defaults_are_made_explicit_and_the_sample_is_canonical():
    args = EXPERIMENTS["eds_map"].validate(eds_map(sample_id="FKF-AU-20261112-01"), F200)
    assert args == {"sample_id": SAMPLE, "rows": 16, "cols": 16, "dwell_per_pixel_s": 0.05,
                    "sweeps": 1, "survey_size": 128, "survey_dwell_s": 1e-6}


@pytest.mark.parametrize("bad", [
    {"dwell_per_pixel_s": True},          # a bool is not a number
    {"dwell_per_pixel_s": "0.05"},        # nor is a string
    {"dwell_per_pixel_s": float("nan")},
    {"dwell_per_pixel_s": float("inf")},
    {"rows": 16.0},                       # an integer parameter takes an integer
    {"rows": 3}, {"rows": 65}, {"sweeps": 0}, {"sweeps": 51},
    {"survey_size": 100},                 # not one of the offered sizes
    {"dwell_per_pixel_s": 5.0},           # above the interface's own bound
    {"method": "rastered"},               # not a parameter of this tool
    {"sample_id": "../../escape"},
])
def test_malformed_arguments_are_refused_not_coerced(bad):
    with pytest.raises(Refusal) as refusal:
        EXPERIMENTS["eds_map"].validate(eds_map(**bad), NONE)
    assert refusal.value.code == "invalid_parameters"


def test_a_missing_required_parameter_is_named():
    with pytest.raises(Refusal, match="eds_dwell_s is required"):
        EXPERIMENTS["point_eds"].validate({"sample_id": SAMPLE}, F200)


def test_the_f200_ceiling_holds_at_and_above_90_ms():
    entry = EXPERIMENTS["eds_map"]
    assert entry.validate(eds_map(dwell_per_pixel_s=0.09), F200)["dwell_per_pixel_s"] == 0.09
    with pytest.raises(Refusal) as refusal:
        entry.validate(eds_map(dwell_per_pixel_s=0.0901), F200)
    assert refusal.value.code == "instrument_limit"
    assert "JEM-F200" in str(refusal.value) and "collects nothing" in str(refusal.value)


def test_a_profile_only_narrows_and_unprofiled_keeps_the_bounds():
    assert EXPERIMENTS["eds_map"].validate(eds_map(dwell_per_pixel_s=0.5), NONE)
    for profile in PROFILES.values():
        for limit in profile.limits:
            param = {p.name: p for p in EXPERIMENTS[limit.experiment].params}[limit.parameter]
            assert param.maximum is None or limit.maximum <= param.maximum, limit
            assert limit.source


def test_the_point_eds_ceiling_is_not_the_map_ceiling():
    """JEOL point EDS converts its time into sweeps at the ceiling; a total of
    seconds is fine there, and refusing it would be the map limit misapplied."""
    assert EXPERIMENTS["point_eds"].validate(
        {"sample_id": SAMPLE, "eds_dwell_s": 5.0}, F200)["eds_dwell_s"] == 5.0


def test_every_entry_is_complete():
    for entry in EXPERIMENTS.values():
        assert entry.effects and entry.requires and entry.reversibility == "beam"
        # The sample is named, or comes from the survey the request names.
        assert entry.params[0].name == ("survey_id" if entry.survey else "sample_id")
        assert callable(entry.runs) or entry.runs >= 1
    assert not set(EXCLUDED) & set(EXPERIMENTS)


# --- through the coordinator ------------------------------------------------------------


def test_a_five_second_jeol_dwell_is_refused_whatever_the_model_says(control):
    """The brief's exit criterion for step 1a."""
    for dwell, code in ((5.0, "invalid_parameters"), (0.5, "instrument_limit")):
        with pytest.raises(AgentError, match=code):
            control.request_experiment(SCIENTIST, "eds_map", eds_map(dwell_per_pixel_s=dwell))
    assert control.pending() == []
    assert not control._scope.calls[1:]  # nothing beyond the blank at start-up


def test_point_eds_runs_archives_and_records_its_decision(control):
    from nimbus.agent.decision import read_decisions

    action = control.request_experiment(SCIENTIST, "point_eds", {
        "sample_id": SAMPLE, "eds_dwell_s": 0.5, "row_fraction": 0.5, "survey_size": 64})
    done = control.approve(action["action_id"])
    assert done["status"] == "completed" and len(done["artifacts"]) == 1
    (archive,) = control.directory.rglob("acquisition.nxs")
    (record,) = read_decisions(archive)
    assert record["output"]["experiment"] == "point_eds"
    assert record["output"]["tool"] == "request_point_eds"
    assert record["output"]["arguments"]["eds_dwell_s"] == 0.5
    # The fraction became a beam position off-centre in one axis only.
    (eds,) = [kw for name, kw in control._scope.calls if name == "acquire_eds"]
    x, y = eds["beam_position"]
    assert abs(x) > 10 * control._scope.HAADF_PIXEL_SIZE_M and abs(y) < control._scope.HAADF_PIXEL_SIZE_M


def test_an_eds_map_runs_and_is_charged_its_beam_time(control):
    action = control.request_experiment(SCIENTIST, "eds_map", eds_map(
        rows=8, cols=8, sweeps=3, survey_size=64))
    control.approve(action["action_id"])
    expected = 64 * 64 * 1e-6 + 3 * 8 * 8 * 0.05
    assert control._scan_seconds_used == pytest.approx(expected)
    (call,) = [kw for name, kw in control._scope.calls if name == "acquire_eds_map"]
    assert call["dwell_per_pixel"] == 0.05 and call["sweep_count"] == 3
    assert len(list(control.directory.rglob("acquisition.nxs"))) == 1


def test_the_default_session_budget_refuses_a_map_that_would_exceed_it(tmp_path):
    with SimulatorCoordinator(tmp_path / "s", (SCIENTIST,)) as control:
        # Refused when it is asked for, before anyone is asked to approve it.
        with pytest.raises(AgentError, match="exposure_limit.*~256 s.*120 s left"):
            control.request_experiment(SCIENTIST, "eds_map", eds_map(sweeps=20))
        assert not control.pending()
        assert not any(name == "acquire_eds_map" for name, _ in control._scope.calls)


def test_an_excluded_experiment_is_refused_with_its_reason(control):
    with pytest.raises(AgentError, match="unknown_experiment.*scientist beside the column"):
        control.request_experiment(SCIENTIST, "point_ed", {"sample_id": SAMPLE})
    with pytest.raises(AgentError, match="unknown_experiment"):
        control.request_experiment(SCIENTIST, "anything", {})


def test_permissions_still_apply(control):
    with pytest.raises(AgentError, match="forbidden"):
        control.request_experiment(OBSERVER, "point_eds", {"sample_id": SAMPLE, "eds_dwell_s": 1.0})


def test_the_listing_offers_what_is_permitted_and_names_what_is_withheld(control):
    listed = {w["id"]: w for w in control.list_workflows(OBSERVER)}
    assert not any(w.get("available", True) for w in listed.values())
    assert set(listed) == set(EXCLUDED)
    listed = {w["id"]: w for w in control.list_workflows(SCIENTIST)}
    assert {"single_frame", "preview_pair", "point_eds", "eds_map"} <= set(listed)
    assert listed["eds_map"]["instrument_limits"][0]["maximum"] == 0.09


def test_the_registry_version_follows_the_profile_and_the_budget(tmp_path):
    def version(**kwargs):
        with SimulatorCoordinator(tmp_path / str(len(list(tmp_path.iterdir()))),
                                  (SCIENTIST,), **kwargs) as control:
            return control.registry_version

    base = version()
    assert version(profile="unprofiled") != base
    assert version(max_scan_seconds=60) != base
    assert version() == base


@pytest.mark.parametrize("kwargs", [{"profile": "jeol-arm200f"}, {"max_scan_seconds": 0},
                                    {"max_scan_seconds": float("inf")}, {"max_scan_seconds": True}])
def test_bad_session_settings_fail_at_start(tmp_path, kwargs):
    with pytest.raises(ValueError):
        SimulatorCoordinator(tmp_path / "s", (SCIENTIST,), **kwargs)


def test_the_agent_app_treats_every_registered_experiment_tool_as_an_acquisition():
    """The client is a separate trust domain with its own list. It must not
    fall behind the server's, or a new acquisition tool would be refused --
    or, worse, not counted against the one-acquisition-per-run rule."""
    pytest.importorskip("mcp")
    from nimbus.agent_app.bridge import ACQUISITION_TOOLS

    generated = {e.tool for e in EXPERIMENTS.values()
                 if e.id not in SimulatorCoordinator.WORKFLOWS}
    assert generated <= ACQUISITION_TOOLS
