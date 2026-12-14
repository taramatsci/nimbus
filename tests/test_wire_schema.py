"""H-4 phase 1: the wire schema, its validator, and the client's checks (2026-12-01)."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest

from nimbus.wire import SCHEMA_PATH, WireContract, WireError, load_schema, schema_hash, validate
from nimbus.wire.schema import WireWarning

HASHES = Path(__file__).with_name("wire_schema.sha256")

#: Routes served but not yet described. Shrinks as phases describe them; a NEW
#: route must be described or added here on purpose, never slip in unchecked.
UNDESCRIBED = {
    # Every JEOL route described as of wire 1.1 (H-4 phase 2, 2026-12-01).
    "jeol": set(),
    "tfs": {
        "BeamShift", "HAADF", "HAADF_beampos", "RotationCenter", "acquire_haadf_live_scan",
        "acquire_lock", "blank_beam", "change_defocus", "eds_map", "get_beam_blank",
        "get_defocus", "get_instrument_state", "get_screen_position", "get_stage_pos",
        "get_stem_magnification", "identify", "lock_status", "move_stage_delta",
        "point_ed_without_window", "point_edx", "probe_spec", "release_lock",
        "screen_down", "screen_up", "set_defocus", "set_stem_magnification",
        "stop_haadf_live_scan",
    },
}


def _served(vendor):
    pytest.importorskip("zmq")
    from nimbus.servers.runlock import dispatch_routes

    if vendor == "jeol":
        from nimbus.servers.jeol import server as module
    else:
        from nimbus.servers.tfs import themis_server as module
    return set(dispatch_routes(module._dispatch))


# --- the schema file -------------------------------------------------------------------------


def test_the_schema_is_unchanged_for_its_version():
    """Editing the schema means bumping its version, on purpose."""
    recorded = {}
    for line in HASHES.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            version, digest = line.split()
            recorded[version] = digest
    version = load_schema()["wire_version"]
    assert version in recorded, (
        f"wire_version {version} has no recorded hash: add '{version} {schema_hash()}' "
        f"to {HASHES.name}")
    assert schema_hash() == recorded[version], (
        f"the schema changed but wire_version is still {version}: bump it (minor if "
        f"additive, major if not) and record '<new version> {schema_hash()}'")


def test_the_server_reports_the_same_version_and_hash():
    from nimbus.servers.runlock import wire_info

    info = wire_info()
    assert info == {"version": load_schema()["wire_version"], "hash": schema_hash()}


@pytest.mark.parametrize("vendor", ["jeol", "tfs"])
def test_every_described_route_is_served_and_every_served_route_accounted_for(vendor):
    described = {r for r, spec in load_schema()["routes"].items()
                 if vendor in spec["vendors"]}
    served = _served(vendor)
    assert described <= served, f"described but not served: {described - served}"
    assert served - described == UNDESCRIBED[vendor], (
        "routes served and not described changed: describe the new route in the "
        "schema (and bump it), or add it to UNDESCRIBED on purpose. Now undescribed: "
        f"{sorted(served - described)}")


def test_every_type_in_the_schema_is_one_the_validator_knows():
    known = {"number", "integer", "string", "boolean", "null", "any", "ndarray", "array",
             "object"}

    def walk(spec, where):
        kinds = spec.get("type", "any")
        for kind in (kinds if isinstance(kinds, list) else [kinds]):
            assert kind in known, f"{where}: unknown type {kind!r}"
        items = spec.get("items")
        for i, item in enumerate(items if isinstance(items, list) else [items] if items
                                 else []):
            walk(item, f"{where}[{i}]")
        for name, sub in spec.get("properties", {}).items():
            walk(sub, f"{where}.{name}")

    for route, spec in load_schema()["routes"].items():
        for name, param in spec["request"].items():
            walk(param, f"{route} request.{name}")
        walk(spec["reply"], f"{route} reply")


def test_the_bundle_carries_the_schema(tmp_path):
    from nimbus.tools.stage_server import stage

    stage(tmp_path, vendor="jeol")
    staged = tmp_path / "nimbus" / "server" / "nimbus" / "servers" / "wire_schema.json"
    assert staged.read_bytes() == SCHEMA_PATH.read_bytes()


# --- the validator ------------------------------------------------------------------------------


def test_types_and_numpy_scalars():
    validate({"type": "number"}, np.float32(1.5))
    validate({"type": "integer"}, np.int64(3))
    validate({"type": "boolean"}, np.bool_(True))
    with pytest.raises(WireError, match="expected integer"):
        validate({"type": "integer"}, True)            # a bool is not an integer
    with pytest.raises(WireError, match="expected number"):
        validate({"type": "number"}, "1.0")


def test_a_mismatch_names_the_field():
    spec = {"type": "object", "required": ["beam"], "properties": {
        "beam": {"type": "object", "properties": {
            "calls_s": {"type": "array", "items": {"type": "array", "length": 2,
                                                   "items": [{"type": "string"},
                                                             {"type": "number"}]}}}}}}
    with pytest.raises(WireError, match=r"reply\.beam\.calls_s\[1\]\[1\]: expected number"):
        validate(spec, {"beam": {"calls_s": [["a", 0.1], ["b", "slow"]]}})
    with pytest.raises(WireError, match="missing required field 'beam'"):
        validate(spec, {})


def test_enums_arrays_and_closed_objects():
    with pytest.raises(WireError, match="not one of"):
        validate({"type": ["string", "null"], "enum": ["set", "reused", None]}, "sometimes")
    with pytest.raises(WireError, match="2-D array"):
        validate({"type": "ndarray", "ndim": 2}, np.zeros(3))
    with pytest.raises(WireError, match="undeclared field"):
        validate({"type": "object", "closed": True, "properties": {}}, {"x": 1})


# --- the contract with a server ----------------------------------------------------------------


def _current():
    return {"version": load_schema()["wire_version"], "hash": schema_hash()}


def test_a_major_version_apart_is_refused_at_connect():
    with pytest.raises(WireError, match="incompatible"):
        WireContract({"version": "9.0", "hash": "x"}, vendor="jeol",
                     mode="refuse").check_connect()


def test_a_server_without_the_schema_is_warned_once_and_not_checked():
    contract = WireContract(None, vendor="jeol", mode="refuse")
    with pytest.warns(WireWarning, match="predates the wire schema"):
        contract.check_connect()
    contract.check_reply("acquire_ed_at", {"nothing": "like it"})   # not checked


def test_requests_are_checked_for_undeclared_missing_and_wrong_parameters():
    contract = WireContract(_current(), vendor="jeol", mode="refuse")
    contract.check_request("set_beam_blanked", {"blanked": True})
    with pytest.raises(WireError, match="undeclared parameter"):
        contract.check_request("set_beam_blanked", {"blanked": True, "force": 1})
    with pytest.raises(WireError, match="missing 'blanked'"):
        contract.check_request("set_beam_blanked", {})
    with pytest.raises(WireError, match="expected boolean"):
        contract.check_request("set_beam_blanked", {"blanked": "yes"})


def test_warn_mode_reports_and_carries_on():
    contract = WireContract(_current(), vendor="jeol", mode="warn")
    with pytest.warns(WireWarning, match="expected boolean"):
        contract.check_reply("get_beam_blanked", "True")


def test_an_undescribed_route_is_not_checked():
    WireContract(_current(), vendor="tfs").check_reply("BeamShift", object())


def test_a_route_described_for_one_vendor_is_not_checked_for_the_other():
    WireContract(_current(), vendor="tfs").check_reply("get_optics_state", object())


@pytest.mark.parametrize("route, reply", [
    ("get_stage_pos", [1.0, 2.0, 3.0, 0.5, None]),
    ("move_stage_delta", [0.0, 0.0, 0.0, 0.0, 0.0]),
    ("acquire_haadf", [np.zeros((4, 4)), 1e-9]),
    ("acquire_eds", [np.zeros(2048), 10.0, -100.0, np.zeros((8, 8)), 1e-9, "completed"]),
    ("acquire_eds_map", [np.zeros((2, 2, 8)), 10.0, -100.0, None, None, "completed",
                         [0, 0, 2, 2]]),
    ("acquire_eds_map", [np.zeros((2, 2, 8)), 10.0, -100.0, None, None, "stopped"]),
    ("set_deflector", {"name": "CLA1", "before": [1, 2], "after": [3, 4]}),
    ("set_camera_length_index", {"index": 3, "requested_index": 3, "value": 120.0,
                                 "unit": "mm", "settle_s": 0.0}),
    ("select_function_mode", {"imaging_mode": "TEM", "index": 4, "name": "DIFF",
                              "requested": "DIFF", "requested_index": 4, "previous": {},
                              "changed": True, "settle_s": 0.5}),
    ("park_beam", {"row": 10, "col": 12, "survey_shape": [64, 64],
                   "reentered_through_scan": False, "position_only": True}),
    ("discover_vacuum", {"findings": [], "matched_on": ["vac"]}),
    ("lock_status", {"holder": None, "info": {}, "seconds_remaining": 0.0,
                     "previous_holder": None, "ttl_s": 600.0}),
])
def test_the_server_reply_shapes_fit_phase_2(route, reply):
    """Shapes taken from the server's own return statements (wire 1.1)."""
    validate(load_schema()["routes"][route]["reply"], reply, f"{route} reply")


@pytest.mark.parametrize("route, reply, match", [
    ("get_stage_pos", [1.0, 2.0, 3.0], "expected 5 items"),
    ("acquire_eds", [np.zeros((2, 2)), 10.0, 0.0, None, None, "completed"], "1-D array"),
    ("set_deflector", {"name": "CLA1", "after": [3.5, 4]}, r"after\[0\]: expected integer"),
    ("select_function_mode", {"name": "DIFF", "requested": "DIFF"}, "missing required field 'changed'"),
])
def test_phase_2_catches_a_wrong_reply(route, reply, match):
    with pytest.raises(WireError, match=match):
        validate(load_schema()["routes"][route]["reply"], reply, f"{route} reply")


# --- real shapes ---------------------------------------------------------------------------------


def test_the_mocks_held_pattern_beam_matches_the_schema(tmp_path):
    """The mock mirrors the server's acquire_ed_at reply; both must fit the schema."""
    from nimbus.microscopes.mock import DetectorMockMicroscope
    from nimbus.microscopes.specimen_sim import SpecimenPhantom

    scope = DetectorMockMicroscope(haadf_inserted=False)
    scope.specimen = SpecimenPhantom()
    scope.acquire_haadf_mdp(dwell=1e-6, shape=(64, 64))
    with scope.held_mdp(30.0, setup_once=True):
        held = scope.acquire_ed_at((0.1, -0.2), exposure=0.05)
    reply = {"image": np.asarray(held.frame.image), "beam": {
        k: v for k, v in held.beam.items() if not k.startswith("client_")}}
    spec = load_schema()["routes"]["acquire_ed_at"]["reply"]
    validate(spec, reply, "acquire_ed_at reply")


def test_the_jeol_client_checks_a_reply_from_a_server_that_declares_the_schema():
    from nimbus.microscopes.jeol.f200 import F200Microscope

    class Transport:
        def send(self, message):
            if message["type"] == "get_beam_blanked":
                return {"reply_message": "ok", "reply_data": "True"}   # a string: wrong
            return {"reply_message": "ok", "reply_data": None}

    client = F200Microscope.__new__(F200Microscope)
    client._transport = Transport()
    client.wire = WireContract(_current(), vendor="jeol", mode="refuse")
    with pytest.raises(WireError, match="get_beam_blanked reply: expected boolean"):
        client._call("get_beam_blanked")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        client.wire = WireContract(_current(), vendor="jeol", mode="off")
        assert client._call("get_beam_blanked") == "True"
