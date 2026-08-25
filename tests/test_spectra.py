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


# --- the AutoScript routes (no SDK: the client is a stand-in) -------------


def _transport_with(client) -> AutoScriptTransport:
    transport = _bare_transport()
    transport._client = client
    return transport


def _stage_client(x=0.0, y=0.0, z=0.0, a=0.0, b=None):
    """An AutoScript client whose stage records what it was asked to move.

    ``b`` defaults to None — what the Talos answered with its single-tilt
    holder.
    """
    moves: list = []
    stage = SimpleNamespace(
        position=SimpleNamespace(x=x, y=y, z=z, a=a, b=b),
        relative_move_safe=moves.append,
    )
    client = SimpleNamespace(specimen=SimpleNamespace(stage=stage))
    return client, moves


@pytest.fixture
def recorded_stage_position(monkeypatch):
    """Substitute the vendor ``StagePosition`` with the kwargs it was built
    from, so a test can assert which axes were named at all — the distinction
    that keeps B out of a move on a single-tilt holder."""
    monkeypatch.setattr(autoscript_module, "_stage_position", lambda **axes: axes)


def test_a_move_names_only_the_axes_it_is_moving(recorded_stage_position):
    client, moves = _stage_client()
    transport = _transport_with(client)
    transport.send(
        {
            "type": "move_stage_delta",
            "dX": 1e-6,
            "dY": 0.0,
            "dZ": 0.0,
            "dA": 0.05,
            "dB": 0.0,
            "speed": None,
        }
    )
    assert moves == [{"x": 1e-6, "a": 0.05}]


def test_a_move_never_names_the_beta_axis_it_was_not_asked_for(
    recorded_stage_position,
):
    """Every client call carries dB=0.0, and naming b at all is an error on
    this holder ('Selected specimen holder doesn't have beta axis')."""
    client, moves = _stage_client()
    _transport_with(client).send(
        {
            "type": "move_stage_delta",
            "dX": 1e-6,
            "dY": 0.0,
            "dZ": 0.0,
            "dA": 0.0,
            "dB": 0.0,
            "speed": None,
        }
    )
    assert "b" not in moves[0]


def test_a_move_with_no_deltas_does_not_drive_the_stage(recorded_stage_position):
    client, moves = _stage_client()
    _transport_with(client).send(
        {
            "type": "move_stage_delta",
            "dX": 0.0,
            "dY": 0.0,
            "dZ": 0.0,
            "dA": 0.0,
            "dB": 0.0,
            "speed": None,
        }
    )
    assert moves == []


def test_a_move_reply_parses_into_a_stage_position(recorded_stage_position):
    client, _moves = _stage_client(x=1e-6, y=2e-6, z=3e-6, a=0.1)
    mic = SpectraMicroscope(_transport_with(client))
    pos = mic.move_stage_by(dx=1e-6)
    assert isinstance(pos, StagePosition)
    assert pos.x == pytest.approx(1e-6)
    assert pos.beta != pos.beta, "an absent B axis must be NaN"


def test_a_speed_is_refused_rather_than_dropped():
    """A move asked for at a chosen speed is asked for that way to control
    backlash; honouring it without the speed answers a different question."""
    client, moves = _stage_client()
    with pytest.raises(NotImplementedError, match="speed"):
        _transport_with(client).send(
            {
                "type": "move_stage_delta",
                "dX": 1e-6,
                "dY": 0.0,
                "dZ": 0.0,
                "dA": 0.0,
                "dB": 0.0,
                "speed": 1e-6,
            }
        )
    assert moves == []


def _optics_client(**optics):
    return SimpleNamespace(optics=SimpleNamespace(**optics))


def test_defocus_uses_the_focusing_group_not_the_deprecated_property():
    """optics.defocus is the same quantity but is marked for removal at
    AutoScript 1.17; a client that only carries the deprecated name must
    fail here rather than work until the SDK is updated."""
    tem = SimpleNamespace(defocus=1e-7)
    client = _optics_client(focusing=SimpleNamespace(tem=tem))
    mic = SpectraMicroscope(_transport_with(client))
    assert mic.get_defocus() == pytest.approx(1e-7)
    assert mic.set_defocus(3e-7) == pytest.approx(3e-7)
    assert mic.change_defocus(1e-7) == pytest.approx(4e-7)
    assert tem.defocus == pytest.approx(4e-7)


class _Blanker:
    def __init__(self, blanked=True, stuck=False):
        self.is_beam_blanked = blanked
        self._stuck = stuck

    def blank(self):
        self.is_beam_blanked = True

    def unblank(self):
        if not self._stuck:
            self.is_beam_blanked = False


def test_the_blanker_reply_is_a_plain_bool_the_client_accepts():
    blanker = _Blanker(blanked=True)
    mic = SpectraMicroscope(_transport_with(_optics_client(blanker=blanker)))
    assert mic.get_beam_blanked() is True
    assert mic.set_beam_blanked(False) is False
    assert blanker.is_beam_blanked is False


def test_a_blanker_that_will_not_unblank_leaves_the_beam_blanked():
    blanker = _Blanker(blanked=True, stuck=True)
    transport = _transport_with(_optics_client(blanker=blanker))
    with pytest.raises(RuntimeError) as excinfo:
        transport.send({"type": "blank_beam", "on": False})
    assert "CONFIRMED BLANKED" in str(excinfo.value)
    assert blanker.is_beam_blanked is True


def test_an_unreadable_blank_state_is_an_error_not_a_false():
    transport = _transport_with(
        _optics_client(blanker=SimpleNamespace(is_beam_blanked=None))
    )
    with pytest.raises(RuntimeError, match="beam blank state unknown"):
        transport.send({"type": "get_beam_blank"})


def _haadf_client(image=None, pixel_size=SimpleNamespace(x=5e-10, y=5e-10)):
    calls: list = []

    def acquire_stem_image(detector, size, dwell):
        calls.append((detector, size, dwell))
        return SimpleNamespace(
            data=np.zeros((size, size), dtype=np.float32) if image is None else image,
            metadata=SimpleNamespace(
                binary_result=SimpleNamespace(pixel_size=pixel_size)
            ),
        )

    client = SimpleNamespace(
        acquisition=SimpleNamespace(acquire_stem_image=acquire_stem_image)
    )
    return client, calls


def test_haadf_replies_in_the_tuple_the_base_class_unpacks():
    client, calls = _haadf_client()
    mic = SpectraMicroscope(_transport_with(client))
    frame = mic.acquire_haadf(dwell=1e-6, shape=(512, 512))
    assert isinstance(frame, HAADFFrame)
    assert frame.image.shape == (512, 512)
    assert frame.pixel_size_m == pytest.approx(5e-10)
    assert frame.unit == "m"
    assert calls == [("HAADF", 512, 1e-6)]


def test_a_non_square_haadf_is_refused_rather_than_squared():
    client, calls = _haadf_client()
    with pytest.raises(NotImplementedError, match="square"):
        SpectraMicroscope(_transport_with(client)).acquire_haadf(
            dwell=1e-6, shape=(256, 512)
        )
    assert calls == []


def test_a_scan_offset_is_refused_rather_than_ignored():
    client, calls = _haadf_client()
    with pytest.raises(NotImplementedError, match="offset"):
        SpectraMicroscope(_transport_with(client)).acquire_haadf(
            dwell=1e-6, shape=(512, 512), offset=(1e-6, 0.0)
        )
    assert calls == []


def test_a_frame_with_no_pixel_size_is_an_error_not_a_frame():
    """Pixel size is what every pixel-to-beam conversion multiplies by, so a
    frame without one cannot be targeted from and must not travel."""
    client, _calls = _haadf_client(pixel_size=None)
    with pytest.raises(RuntimeError, match="pixel size"):
        SpectraMicroscope(_transport_with(client)).acquire_haadf(
            dwell=1e-6, shape=(512, 512)
        )


def _eds_client(dispersions=(5.0, 10.0, 20.0), shaping_times=(1.26e-6,)):
    captured: dict = {}
    detector = SimpleNamespace(
        name="DualX", dispersions=list(dispersions), shaping_times=list(shaping_times)
    )

    def acquire_spectrum(settings):
        captured["settings"] = settings
        return SimpleNamespace(data=np.arange(4096, dtype=np.uint32))

    client = SimpleNamespace(
        detectors=SimpleNamespace(
            eds_detectors=["DualX"], get_eds_detector=lambda name: detector
        ),
        analysis=SimpleNamespace(eds=SimpleNamespace(acquire_spectrum=acquire_spectrum)),
    )
    return client, captured


@pytest.fixture
def vendorless_eds_settings(monkeypatch):
    """A stand-in for the vendor ``EdsAcquisitionSettings``, which is a plain
    field bag — so the test can read back what the route put on it."""
    monkeypatch.setattr(
        autoscript_module, "_eds_acquisition_settings", SimpleNamespace
    )


def test_point_edx_replies_in_the_counts_and_dispersion_pair(
    vendorless_eds_settings,
):
    from nimbus.microscopes.types import EDSSpectrum

    client, captured = _eds_client()
    mic = SpectraMicroscope(_transport_with(client))
    with pytest.warns(UserWarning, match="spot-size"):
        spectrum = mic.acquire_eds(beam_position=(0.0, 0.0), dwell=3e-3)
    assert isinstance(spectrum, EDSSpectrum)
    assert spectrum.counts.shape == (4096,)
    assert spectrum.dispersion_ev == pytest.approx(5.0)
    settings = captured["settings"]
    assert settings.eds_detector == "DualX"
    assert settings.exposure_time == pytest.approx(3e-3)
    assert settings.exposure_time_type == autoscript_module.EDS_LIVE_TIME


def test_point_edx_refuses_a_beam_position_it_cannot_go_to():
    """A spectrum labelled with a position it was not taken at is corrupt data
    that looks like a success."""
    client, captured = _eds_client()
    mic = SpectraMicroscope(_transport_with(client))
    with pytest.raises(NotImplementedError, match="beam position"):
        mic.acquire_eds(beam_position=(1e-7, 2e-7), dwell=3e-3)
    assert captured == {}


def test_the_dispersion_index_is_checked_against_this_detectors_own_list():
    """TIA enumerates dispersion and shaping time together (9 on this scope),
    AutoScript enumerates dispersions alone (3). The index spaces agree at 0
    and nowhere else, so the ZMQ value cannot be handed straight over."""
    client, captured = _eds_client()
    mic = SpectraMicroscope(_transport_with(client))
    with pytest.raises(ValueError) as excinfo:
        mic.acquire_eds(beam_position=(0.0, 0.0), dwell=3e-3, dispersion_index=8)
    assert "5.0" in str(excinfo.value)
    assert captured == {}


def _screen_client(position="Retracted"):
    calls: list = []
    screen = SimpleNamespace(
        position=position,
        insert=lambda: calls.append("insert"),
        retract=lambda: calls.append("retract"),
    )
    return SimpleNamespace(detectors=SimpleNamespace(screen=screen)), calls


def test_screen_up_retracts_and_screen_down_inserts():
    """AutoScript calls a screen in the beam 'inserted'; the servers call that
    position down. themis_server writes MainScreen = SCREEN_UP for screen_up,
    and TFS COM means lifted clear of the beam by up."""
    client, calls = _screen_client()
    mic = SpectraMicroscope(_transport_with(client))
    mic.screen_up()
    mic.screen_down()
    assert calls == ["retract", "insert"]


@pytest.mark.parametrize(
    ("reported", "expected"),
    [("Retracted", "up"), ("Inserted", "down"), ("Something else", "unknown")],
)
def test_the_screen_position_maps_onto_the_strings_the_client_parses(
    reported, expected
):
    from nimbus.microscopes.types import ScreenPosition

    client, _calls = _screen_client(position=reported)
    mic = SpectraMicroscope(_transport_with(client))
    assert mic.get_screen_position() == ScreenPosition(expected)


@pytest.mark.parametrize(
    "route", sorted(r for r, h in ROUTES.items() if h == "_not_implemented")
)
def test_every_stub_route_raises_and_names_itself(route):
    transport = _bare_transport()
    with pytest.raises(NotImplementedError) as excinfo:
        transport.send({"type": route})
    assert route in str(excinfo.value)
    assert "Spectra" in str(excinfo.value)


def test_the_routes_left_stubbed_are_the_ones_autoscript_cannot_answer():
    """Named rather than counted: each entry is a decision with a reason, and
    a route silently joining or leaving this list is the thing to catch.

    ``get_instrument_state`` is a field-by-field port not yet made.
    ``HAADF_beampos``, ``eds_map`` and the live-scan pair all need a beam
    position or a running raster that AutoScript does not expose on these
    calls; ``point_ed_without_window`` needs camera work not yet ported; and
    the deflector routes need a coordinate system agreed with the ZMQ side
    before a number crosses between them.
    """
    stubbed = {r for r, h in ROUTES.items() if h == "_not_implemented"}
    assert stubbed == {
        "get_instrument_state",
        "HAADF_beampos",
        "acquire_haadf_live_scan",
        "stop_haadf_live_scan",
        "eds_map",
        "point_ed_without_window",
        "RotationCenter",
        "BeamShift",
    }


def test_stem_magnification_is_refused_with_its_reason_not_left_a_stub():
    """AutoScript has no such property, and the field-of-view convention is
    not a substitute for one. That is an answer, not a gap."""
    transport = _bare_transport()
    for route in ("get_stem_magnification", "set_stem_magnification"):
        with pytest.raises(NotImplementedError) as excinfo:
            transport.send({"type": route})
        text = str(excinfo.value)
        assert "scan_field_of_view" in text
        assert "spectra_server.py" in text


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


# --- the ported COM routes ------------------------------------------------
#
# ``TIAControl.__init__`` needs comtypes and a live TIA, so these build the
# object with ``__new__`` and hand it stand-ins for the COM servers. The
# methods under test are the real ones, so a change in the server is seen
# here.


_ABSENT = object()


class _Position:
    """A ``Stage.Position`` stand-in.

    An axis this holder does not have is simply not set, so reading it raises
    — which is the shape a single-tilt holder's B has on the COM surface.
    """

    def __init__(self, x=0.0, y=0.0, z=0.0, a=0.0, b=_ABSENT):
        self.X, self.Y, self.Z, self.A = x, y, z, a
        if b is not _ABSENT:
            self.B = b


class _Stage:
    def __init__(self, position, holder=1):
        self.Position = position
        self.Holder = holder
        self.moves: list = []

    def GoTo(self, position, axis):
        self.moves.append(("GoTo", axis))

    def GotoWithSpeed(self, position, axis, speed):
        self.moves.append(("GotoWithSpeed", axis, speed))


def _control(**attributes):
    from nimbus.servers.tfs.spectra_server import TIAControl

    control = TIAControl.__new__(TIAControl)
    for name, value in attributes.items():
        setattr(control, name, value)
    return control


def test_the_stage_reports_an_absent_axis_as_nan_not_zero():
    """Stage.Holder is 1 on this instrument: single tilt, so there is no B.

    NaN rather than 0.0 — zero would claim a measured beta tilt of zero
    degrees, and the whole point of the survey was that nothing measured it.
    """
    control = _control(_stage=_Stage(_Position(1e-6, 2e-6, 3e-6, 0.1)))
    x, y, z, a, b = control.get_stage_pos()
    assert (x, y, z, a) == (1e-6, 2e-6, 3e-6, 0.1)
    assert b != b, "an absent B axis must be NaN"


def test_a_none_axis_is_nan_too():
    """AutoScript answered ``b = None`` on this scope; COM may do the same."""
    control = _control(_stage=_Stage(_Position(0.0, 0.0, 0.0, 0.0, b=None)))
    assert control.get_stage_pos()[4] != control.get_stage_pos()[4]


def test_one_missing_axis_does_not_cost_the_whole_position():
    """The Themis read all five in one expression, so B would have taken the
    other four down with it."""
    control = _control(_stage=_Stage(_Position(1.0, 2.0, 3.0, 4.0)))
    assert control.get_stage_pos()[:4] == (1.0, 2.0, 3.0, 4.0)


def test_a_move_increments_only_the_axes_it_was_given():
    from nimbus.servers.tfs.spectra_server import AXIS_XY

    stage = _Stage(_Position(1e-6, 2e-6, 3e-6, 0.1))
    control = _control(_stage=stage)
    control.move_stage_delta(dX=1e-6, dY=-1e-6, axis=AXIS_XY)
    assert stage.Position.X == pytest.approx(2e-6)
    assert stage.Position.Y == pytest.approx(1e-6)
    assert stage.Position.Z == pytest.approx(3e-6)
    assert stage.moves == [("GoTo", AXIS_XY)]


def test_a_speed_routes_the_move_through_gotowithspeed():
    from nimbus.servers.tfs.spectra_server import AXIS_XY

    stage = _Stage(_Position(0.0, 0.0, 0.0, 0.0))
    control = _control(_stage=stage)
    control.move_stage_delta(dX=1e-7, axis=AXIS_XY, speed=1e-6)
    assert stage.moves == [("GotoWithSpeed", AXIS_XY, 1e-6)]


def test_a_move_on_an_absent_axis_is_refused_by_name():
    """Not silently dropped: a requested motion that cannot happen is an
    error naming the axis, so the caller learns the holder is single-tilt."""
    from nimbus.servers.tfs.spectra_server import AXIS_B

    stage = _Stage(_Position(0.0, 0.0, 0.0, 0.0))
    control = _control(_stage=stage)
    with pytest.raises(RuntimeError) as excinfo:
        control.move_stage_delta(dB=0.05, axis=AXIS_B)
    assert "B" in str(excinfo.value)
    assert "Holder=1" in str(excinfo.value)
    assert stage.moves == [], "the stage was driven anyway"


def test_a_zero_delta_on_an_absent_axis_is_not_an_error():
    """Every client call carries all five deltas, so dB=0.0 arrives on every
    ordinary XY move. It must not be read as a request to move B."""
    from nimbus.servers.tfs.spectra_server import AXIS_XY

    stage = _Stage(_Position(0.0, 0.0, 0.0, 0.0))
    control = _control(_stage=stage)
    control.move_stage_delta(dX=1e-6, dB=0.0, axis=AXIS_XY)
    assert stage.moves == [("GoTo", AXIS_XY)]


class _Raises:
    """A COM object whose every property read fails."""

    def __getattr__(self, name):
        raise OSError(f"-2147352570 property {name} not supported")


def test_instrument_state_survives_a_column_that_answers_nothing():
    """Per-field isolation is the whole contract: the snapshot still carries
    every key, and each miss says why."""
    from nimbus.metadata.fields import INSTRUMENT_STATE_FIELDS

    control = _control(
        _proj=_Raises(),
        _ill=_Raises(),
        _scope=_Raises(),
        _cam=_Raises(),
        _scan=_Raises(),
    )
    state = control.get_instrument_state()
    for field in INSTRUMENT_STATE_FIELDS:
        assert field in state
        assert state[field] is None
    assert set(state["_unavailable"]) >= set(INSTRUMENT_STATE_FIELDS) - {
        "emission_current"
    }


def test_instrument_state_keeps_the_fields_it_can_read():
    control = _control(
        _proj=SimpleNamespace(
            Defocus=1.5e-7, Magnification=160000.0, CameraLength=0.2,
            SubModeString="SA",
        ),
        _ill=_Raises(),
        _scope=_Raises(),
        _cam=_Raises(),
        _scan=_Raises(),
    )
    state = control.get_instrument_state()
    assert state["defocus"] == pytest.approx(1.5e-7)
    assert state["magnification"] == pytest.approx(160000.0)
    assert state["function_mode"] == "SA"
    assert "probe_current" in state["_unavailable"]


def test_defocus_round_trips_through_the_projection_lens():
    proj = SimpleNamespace(Defocus=1e-7)
    control = _control(_proj=proj)
    assert control.get_defocus() == pytest.approx(1e-7)
    assert control.set_defocus(3e-7) == pytest.approx(3e-7)
    assert control.change_defocus(1e-7) == pytest.approx(4e-7)
    assert proj.Defocus == pytest.approx(4e-7)


def test_stem_magnification_reads_illumination_not_projection():
    """``Projection.Magnification`` is the TEM-mode imaging mag and reads
    meaninglessly in STEM; the getter must not pick it up."""
    control = _control(
        _ill=SimpleNamespace(StemMagnification=225000.0),
        _proj=SimpleNamespace(Magnification=1.0),
    )
    assert control.get_stem_magnification() == pytest.approx(225000.0)
    assert type(control.get_stem_magnification()) is float


def test_diffraction_says_the_scope_has_no_temscripting_camera():
    """Not NotImplementedError: the route is finished, and the answer is that
    this Velox-era Talos presents no camera on the COM surface at all."""
    control = _control()
    with pytest.raises(RuntimeError) as excinfo:
        control.acquire_point_ed_without_window(camera_name="BM-Ceta")
    text = str(excinfo.value)
    assert "AutoScript" in text
    assert "BM-Ceta" in text
    assert "empty" in text


def test_the_screen_positions_map_to_the_strings_the_client_parses():
    from nimbus.microscopes.types import ScreenPosition
    from nimbus.servers.tfs.spectra_server import (
        SCREEN_DOWN,
        SCREEN_MOVING,
        SCREEN_UP,
    )

    for value, expected in (
        (SCREEN_UP, "up"),
        (SCREEN_DOWN, "down"),
        (SCREEN_MOVING, "moving"),
    ):
        control = _control(_cam=SimpleNamespace(MainScreen=value))
        text = control.get_screen_position()
        assert text == expected
        assert ScreenPosition(text)


def test_screen_up_and_down_write_the_matching_enum_values():
    from nimbus.servers.tfs.spectra_server import SCREEN_DOWN, SCREEN_UP

    cam = SimpleNamespace(MainScreen=SCREEN_DOWN)
    control = _control(_cam=cam)
    control.screen_up()
    assert cam.MainScreen == SCREEN_UP
    control.screen_down()
    assert cam.MainScreen == SCREEN_DOWN


def _blanker(blanked):
    return _control(_ill=SimpleNamespace(BeamBlanked=blanked))


def test_an_acquisition_restores_the_blank_state_it_found():
    started_unblanked = _blanker(False)
    with started_unblanked._beam_unblanked():
        assert started_unblanked._ill.BeamBlanked is False
    assert started_unblanked._ill.BeamBlanked is False, (
        "an unblanked beam was blanked by acquiring"
    )

    started_blanked = _blanker(True)
    with started_blanked._beam_unblanked():
        assert started_blanked._ill.BeamBlanked is False, "not unblanked to acquire"
    assert started_blanked._ill.BeamBlanked is True, "not re-blanked afterwards"


def test_a_failed_acquisition_still_restores_the_beam():
    control = _blanker(True)
    with pytest.raises(RuntimeError):
        with control._beam_unblanked():
            raise RuntimeError("acquisition failed")
    assert control._ill.BeamBlanked is True, "a failed run left the beam on"


def test_blank_beam_refuses_a_non_bool():
    with pytest.raises(TypeError):
        _blanker(True).blank_beam(None)


def test_blank_beam_returns_the_confirmed_read_back():
    control = _blanker(True)
    assert control.blank_beam(False) is False
    assert control.get_beam_blank() is False


def test_a_blanker_that_will_not_move_is_an_error_with_the_beam_left_blanked():
    """The read-back disagreeing with the request means the dose state is not
    what was asked for, and the safe end state is blanked."""

    class _Stuck:
        def __init__(self):
            self.BeamBlanked = True

        def __setattr__(self, name, value):
            if name == "BeamBlanked" and value is False:
                value = True  # the column refuses to unblank
            object.__setattr__(self, name, value)

    control = _control(_ill=_Stuck())
    with pytest.raises(RuntimeError) as excinfo:
        control.blank_beam(False)
    assert "CONFIRMED BLANKED" in str(excinfo.value)
    assert control._ill.BeamBlanked is True


def test_an_unreadable_blank_state_raises_rather_than_reading_as_unblanked():
    control = _control(_ill=SimpleNamespace(BeamBlanked=None))
    with pytest.raises(RuntimeError, match="beam blank state unknown"):
        control.get_beam_blank()


def test_the_spectra_server_does_not_assign_the_blanker_inline():
    """One helper, so the ported acquisitions cannot drift from the Themis.

    Asserted structurally because adding a sixth acquisition by copy-paste is
    exactly how the inconsistency would return.
    """
    import nimbus.servers.tfs.spectra_server as server

    source = Path(server.__file__).read_text()
    assignments = re.findall(r"self\._ill\.BeamBlanked = ", source)
    assert len(assignments) == 1, (
        f"{len(assignments)} direct blanker assignments; only set_beam_blanked "
        "should write it, everything else goes through _beam_unblanked"
    )


def test_no_route_is_left_stubbed_on_the_spectra_server():
    """The port is finished: every body either drives the instrument or says
    why it cannot. A NotImplementedError here would be a route that answers
    neither."""
    import nimbus.servers.tfs.spectra_server as server

    assert "NotImplementedError" not in Path(server.__file__).read_text()


def test_the_eds_defaults_address_a_dispersion_this_scope_has():
    """probe_spec read 9 dispersions here, so the Themis carry-over of 14 is
    out of range. The client sends the index explicitly, but a direct caller
    takes the default."""
    import inspect

    from nimbus.servers.tfs.spectra_server import TIAControl

    for method in (TIAControl.acquire_point_edx, TIAControl.acquire_eds_map):
        default = inspect.signature(method).parameters["dispersion_number"].default
        assert 0 <= default <= 8, method.__name__
    assert (
        SpectraMicroscope.DEFAULT_DISPERSION_INDEX
        == inspect.signature(TIAControl.acquire_point_edx)
        .parameters["dispersion_number"]
        .default
    )
