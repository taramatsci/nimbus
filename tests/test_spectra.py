from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from nimbus._optional import MissingOptionalDependency
from nimbus.microscopes.capabilities import (
    BeamBlanker,
    BeamShiftable,
    Diffractor,
    EDSMapper,
    EDSSpectrometer,
    FocusControl,
    InstrumentState,
    LiveScannable,
    MagnificationReadable,
    ScreenControl,
    ScreenReadable,
    STEMImager,
    Tiltable,
)
from nimbus.microscopes.tfs import autoscript as autoscript_module
from nimbus.microscopes.tfs.autoscript import ROUTES, AutoScriptTransport
from nimbus.microscopes.tfs.spectra import SpectraMicroscope
from nimbus.microscopes.transport import InProcessTransport
from nimbus.microscopes.types import HAADFFrame, StagePosition


def _autoscript_installed() -> bool:
    try:
        import autoscript_tem_microscope_client  # noqa: F401
    except Exception:
        return False
    return True


def _spectra(**handlers) -> SpectraMicroscope:
    return SpectraMicroscope(InProcessTransport(handlers))


def _bare_transport() -> AutoScriptTransport:
    return AutoScriptTransport.__new__(AutoScriptTransport)


# --- the microscope class -------------------------------------------------


def test_spectra_model_name_and_unvalidated_magnifications():
    assert SpectraMicroscope.MODEL_NAME == "spectra"
    assert SpectraMicroscope.VENDOR == "tfs"
    assert SpectraMicroscope.STEM_MAGNIFICATIONS == ()


def test_spectra_is_exported_from_the_package():
    from nimbus.microscopes import SpectraMicroscope as exported

    assert exported is SpectraMicroscope


def test_connect_defaults_to_port_7001():
    import inspect

    signature = inspect.signature(SpectraMicroscope.connect)
    assert signature.parameters["port"].default == 7001
    assert signature.parameters["host"].default is None


# --- protocol conformance -------------------------------------------------


def test_satisfies_the_same_protocols_as_themis():
    mic = _spectra()
    for protocol in (
        STEMImager,
        EDSSpectrometer,
        EDSMapper,
        Diffractor,
        Tiltable,
        LiveScannable,
        FocusControl,
        BeamShiftable,
        MagnificationReadable,
        InstrumentState,
        ScreenReadable,
        ScreenControl,
        BeamBlanker,
    ):
        assert isinstance(mic, protocol), protocol.__name__


# --- wire format ----------------------------------------------------------


def test_move_stage_sends_the_shared_tfs_kwargs():
    seen: dict = {}

    def handle(msg):
        seen.update(msg)
        return (1e-6, 2e-6, 3e-6, 0.1, -0.1)

    mic = _spectra(move_stage_delta=handle)
    pos = mic.move_stage_by(dx=1e-6, da=0.05, speed=1e-5)
    assert isinstance(pos, StagePosition)
    assert seen == {
        "type": "move_stage_delta",
        "dX": 1e-6,
        "dY": 0.0,
        "dZ": 0.0,
        "dA": 0.05,
        "dB": 0.0,
        "speed": 1e-5,
    }


def test_acquire_haadf_sends_the_shared_tfs_kwargs():
    seen: dict = {}

    def handle(msg):
        seen.update(msg)
        return (np.zeros((16, 16), dtype=np.float32), 5e-10, 5e-10, "m")

    mic = _spectra(HAADF=handle)
    frame = mic.acquire_haadf(dwell=1e-6, shape=(16, 16))
    assert isinstance(frame, HAADFFrame)
    assert seen == {
        "type": "HAADF",
        "dwell": 1e-6,
        "shape": (16, 16),
        "offset": (0.0, 0.0),
    }


# --- the AutoScript route table (no SDK, no connection) -------------------


def _base_routes() -> set[str]:
    import nimbus.microscopes.tfs.base as base

    text = Path(base.__file__).read_text()
    return set(re.findall(r'_call\(\s*"([A-Za-z_]+)"', text))


def test_route_table_covers_exactly_what_the_client_calls():
    transport_routes = {"ping"}
    assert set(ROUTES) == _base_routes() | transport_routes


def test_lock_routes_are_answered_as_unknown_instructions():
    transport = _bare_transport()
    for route in ("acquire_lock", "release_lock", "lock_status"):
        assert route not in ROUTES
        assert transport.send({"type": route}) == {
            "reply_message": f"Unknown instruction: {route}",
            "reply_data": None,
        }


def test_unknown_route_matches_the_zmq_server_wording():
    assert _bare_transport().send({"type": "nonsense"}) == {
        "reply_message": "Unknown instruction: nonsense",
        "reply_data": None,
    }


def test_ping_replies_like_the_zmq_servers():
    assert _bare_transport().send({"type": "ping"}) == {
        "reply_message": "pinged",
        "reply_data": None,
    }


def test_get_stage_pos_reply_parses_into_a_stage_position():
    transport = _bare_transport()
    transport._client = SimpleNamespace(
        specimen=SimpleNamespace(
            stage=SimpleNamespace(
                position=SimpleNamespace(x=1e-6, y=2e-6, z=3e-6, a=0.1, b=-0.1)
            )
        )
    )
    reply = transport.send({"type": "get_stage_pos"})
    assert reply["reply_message"] == "ok"

    mic = SpectraMicroscope(transport)
    assert mic.get_stage_position() == StagePosition(1e-6, 2e-6, 3e-6, 0.1, -0.1)


@pytest.mark.parametrize(
    "route", sorted(r for r, h in ROUTES.items() if h == "_not_implemented")
)
def test_every_stub_route_raises_and_names_itself(route):
    transport = _bare_transport()
    with pytest.raises(NotImplementedError) as excinfo:
        transport.send({"type": route})
    assert route in str(excinfo.value)
    assert "Spectra" in str(excinfo.value)


def test_only_ping_and_stage_position_are_implemented():
    implemented = {r for r, h in ROUTES.items() if h != "_not_implemented"}
    assert implemented == {"ping", "get_stage_pos"}


# --- the missing SDK ------------------------------------------------------


@pytest.mark.skipif(
    _autoscript_installed(), reason="AutoScript SDK present on this machine"
)
def test_require_autoscript_names_the_licensed_install():
    with pytest.raises(MissingOptionalDependency) as excinfo:
        autoscript_module._require_autoscript()
    text = str(excinfo.value)
    assert "pip install" not in text
    assert "ships with the instrument" in text
    assert "Thermo Fisher" in text


@pytest.mark.skipif(
    _autoscript_installed(), reason="AutoScript SDK present on this machine"
)
def test_constructing_the_transport_without_the_sdk_fails_loudly():
    with pytest.raises(MissingOptionalDependency):
        AutoScriptTransport("127.0.0.1")


@pytest.mark.skipif(
    _autoscript_installed(), reason="AutoScript SDK present on this machine"
)
def test_connect_autoscript_fails_loudly_without_the_sdk():
    with pytest.raises(MissingOptionalDependency):
        SpectraMicroscope.connect_autoscript("127.0.0.1")


def test_close_is_safe_without_a_client():
    _bare_transport().close()


# --- the forced duplications stay in step ---------------------------------


def _spectra_server_routes() -> set[str]:
    import nimbus.servers.tfs.spectra_server as server

    text = Path(server.__file__).read_text()
    return set(re.findall(r'instruction == "([A-Za-z_]+)"', text))


_TRANSPORT_ROUTES = {"ping", "acquire_lock", "release_lock", "lock_status"}

# Server routes with no _call caller by design: probe_spec is the on-scope
# discovery hook, invoked by hand before any client code trusts the
# instrument. Not a transport route, hence its own set.
_DISCOVERY_ROUTES = {"probe_spec"}


def test_every_route_the_client_calls_is_served_by_the_spectra_server():
    missing = _base_routes() - _spectra_server_routes()
    assert not missing, (
        f"the client calls routes the server does not implement: "
        f"{sorted(missing)}. Add a handler in "
        f"servers/tfs/spectra_server.py::_dispatch."
    )


def test_no_dead_routes_on_the_spectra_server():
    unused = (
        _spectra_server_routes()
        - _base_routes()
        - _TRANSPORT_ROUTES
        - _DISCOVERY_ROUTES
    )
    assert not unused, f"server implements routes nothing calls: {sorted(unused)}"


def test_spectra_server_state_fields_match_the_canonical_list():
    from nimbus.metadata.fields import INSTRUMENT_STATE_FIELDS
    from nimbus.servers.tfs.spectra_server import _INSTRUMENT_STATE_FIELDS

    assert _INSTRUMENT_STATE_FIELDS == INSTRUMENT_STATE_FIELDS


def test_spectra_server_read_only_set_matches_the_themis_server():
    from nimbus.servers.tfs.spectra_server import _READ_ONLY
    from nimbus.servers.tfs.themis_server import _READ_ONLY as THEMIS_READ_ONLY

    assert _READ_ONLY == THEMIS_READ_ONLY
