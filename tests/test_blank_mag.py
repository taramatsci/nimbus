"""Beam blank/unblank + STEM magnification read-back (NIMB-10).

Four layers are covered:
  * the mock microscope (blank state machine, mag read-back),
  * the client wrappers on ``TFSMicroscopeBase`` (wire message shape, strict
    reply typing, remote capability probes),
  * the real ``TIAControl`` blanker methods, driven with a fake standing in
    for the COM ``Illumination`` object — the conversions under test are the
    shipping ones, not re-implementations,
  * the server dispatch table.

The blanker is a dose guard, so the theme throughout is: never report a state
that was not read back. Unknown is an error, not ``False``.

The type assertions are not pedantry: the client refuses a reply that is not
exactly the plain type the route promises.
"""
from __future__ import annotations

import numpy as np
import pytest

from nimbus.microscopes.capabilities import BeamBlanker, MagnificationReadable
from nimbus.microscopes.mock import MockMicroscope
from nimbus.microscopes.tfs.base import TFSMicroscopeBase
from nimbus.servers.tfs.themis_server import TIAControl, _dispatch, _variant_bool
from nimbus.servers.wirecodec import decode, encode


# --- mock layer -----------------------------------------------------------


def test_mock_starts_unblanked_and_toggles():
    m = MockMicroscope()
    assert m.get_beam_blanked() is False
    assert m.set_beam_blanked(True) is True
    assert m.get_beam_blanked() is True
    assert m.set_beam_blanked(False) is False
    assert m.get_beam_blanked() is False


def test_mock_rejects_non_bool_blank_request():
    m = MockMicroscope()
    m.set_beam_blanked(True)
    with pytest.raises(TypeError):
        m.set_beam_blanked(None)  # must not coerce to False and unblank
    assert m.get_beam_blanked() is True


def test_mock_logs_blank_calls():
    m = MockMicroscope()
    m.set_beam_blanked(True)
    m.get_beam_blanked()
    m.get_stem_magnification()
    assert ("set_beam_blanked", {"blanked": True}) in m.calls
    assert ("get_beam_blanked", {}) in m.calls
    assert ("get_stem_magnification", {}) in m.calls


def test_mock_magnification_is_plain_float():
    m = MockMicroscope()
    mag = m.get_stem_magnification()
    assert mag == 10_000.0
    assert type(mag) is float and not isinstance(mag, np.generic)


def test_mock_magnification_follows_setter():
    m = MockMicroscope()
    m.set_stem_magnification(np.float64(56_000.0))
    assert m.get_stem_magnification() == 56_000.0
    assert type(m.get_stem_magnification()) is float


def test_mock_satisfies_the_new_protocols():
    m = MockMicroscope()
    assert isinstance(m, BeamBlanker)
    assert isinstance(m, MagnificationReadable)


def test_mock_probes_are_true():
    m = MockMicroscope()
    assert m.probe_beam_blank() is True
    assert m.probe_stem_magnification() is True


# --- client layer ---------------------------------------------------------


class _FakeTransport:
    """Records outgoing messages, replies from a canned route table."""

    def __init__(self, replies):
        self._replies = replies
        self.sent: list[dict] = []

    def send(self, message):
        self.sent.append(message)
        return self._replies[message["type"]]


def _client(replies):
    return TFSMicroscopeBase(_FakeTransport(replies))


def _old_server_client(*routes):
    """Client wired to a server that predates NIMB-10: every new route comes
    back as the dispatch table's fall-through reply."""
    return _client(
        {
            route: {
                "reply_message": f"Unknown instruction: {route}",
                "reply_data": None,
            }
            for route in routes
        }
    )


def test_client_set_beam_blank_sends_route_and_plain_bool():
    mic = _client({"blank_beam": {"reply_message": "ok", "reply_data": True}})
    assert mic.set_beam_blanked(True) is True
    (msg,) = mic._transport.sent
    assert msg["type"] == "blank_beam"
    assert msg["on"] is True
    assert type(msg["on"]) is bool  # never a numpy bool_ on the wire


def test_client_unblank_reply_is_not_treated_as_an_error():
    mic = _client({"blank_beam": {"reply_message": "ok", "reply_data": False}})
    assert mic.set_beam_blanked(False) is False


@pytest.mark.parametrize("bad", [None, 1, 0, "True", np.bool_(True)])
def test_client_set_beam_blank_requires_a_real_bool(bad):
    """None must never coerce to False (= unblank). numpy bools are rejected
    too."""
    mic = _client({"blank_beam": {"reply_message": "ok", "reply_data": True}})
    with pytest.raises(TypeError):
        mic.set_beam_blanked(bad)
    assert mic._transport.sent == []  # nothing reached the column


@pytest.mark.parametrize("bad", [None, 1, "True", np.bool_(True)])
def test_client_rejects_non_bool_blank_reply(bad):
    mic = _client({"blank_beam": {"reply_message": "ok", "reply_data": bad}})
    with pytest.raises(RuntimeError, match="UNKNOWN"):
        mic.set_beam_blanked(True)


@pytest.mark.parametrize("bad", [None, 1, "True", np.bool_(True)])
def test_client_rejects_non_bool_get_blank_reply(bad):
    mic = _client({"get_beam_blank": {"reply_message": "ok", "reply_data": bad}})
    with pytest.raises(RuntimeError, match="UNKNOWN"):
        mic.get_beam_blanked()


def test_client_get_beam_blank():
    mic = _client({"get_beam_blank": {"reply_message": "ok", "reply_data": True}})
    assert mic.get_beam_blanked() is True
    assert mic._transport.sent[0] == {"type": "get_beam_blank"}


def test_client_get_stem_magnification_returns_plain_float():
    mic = _client(
        {"get_stem_magnification": {"reply_message": "ok", "reply_data": 56_000.0}}
    )
    mag = mic.get_stem_magnification()
    assert mag == 56_000.0
    assert type(mag) is float and not isinstance(mag, np.generic)
    assert mic._transport.sent[0] == {"type": "get_stem_magnification"}


@pytest.mark.parametrize("bad", [None, 56_000, "56000", np.float64(56_000.0)])
def test_client_rejects_non_float_magnification_reply(bad):
    mic = _client({"get_stem_magnification": {"reply_message": "ok", "reply_data": bad}})
    with pytest.raises(RuntimeError, match="plain float"):
        mic.get_stem_magnification()


def test_client_surfaces_a_server_side_error_reply():
    mic = _client(
        {
            "blank_beam": {
                "reply_message": "error: RuntimeError('beam blank state unknown "
                "(COM returned None)')",
                "reply_data": None,
            }
        }
    )
    with pytest.raises(RuntimeError, match="state unknown"):
        mic.set_beam_blanked(False)


# --- old-server (pre-NIMB-10) release gate ---------------------------------
# All three routes must raise through the real ``_call`` path. A route that
# quietly returned False/None here would tell the operator the beam is
# unblanked, or the mag is 0.0, on a server that never answered at all.


def test_old_server_get_beam_blank_raises():
    mic = _old_server_client("get_beam_blank")
    with pytest.raises(RuntimeError, match="Unknown instruction"):
        mic.get_beam_blanked()


def test_old_server_blank_beam_raises():
    mic = _old_server_client("blank_beam")
    with pytest.raises(RuntimeError, match="Unknown instruction"):
        mic.set_beam_blanked(True)


def test_old_server_get_stem_magnification_raises():
    mic = _old_server_client("get_stem_magnification")
    with pytest.raises(RuntimeError, match="Unknown instruction"):
        mic.get_stem_magnification()


def test_old_server_probes_report_unavailable():
    """The Protocols pass structurally against any client; the probes are what
    tell the truth about the remote."""
    mic = _old_server_client("get_beam_blank", "get_stem_magnification")
    assert isinstance(mic, BeamBlanker)
    assert isinstance(mic, MagnificationReadable)
    assert mic.probe_beam_blank() is False
    assert mic.probe_stem_magnification() is False


def test_probes_report_available_against_a_patched_server():
    mic = _client(
        {
            "get_beam_blank": {"reply_message": "ok", "reply_data": False},
            "get_stem_magnification": {"reply_message": "ok", "reply_data": 56_000.0},
        }
    )
    assert mic.probe_beam_blank() is True
    assert mic.probe_stem_magnification() is True


def test_client_satisfies_the_new_protocols():
    mic = _client({})
    assert isinstance(mic, BeamBlanker)
    assert isinstance(mic, MagnificationReadable)


# --- real TIAControl methods over a fake COM Illumination -----------------


class _FakeIllumination:
    """Stand-in for TEM scripting ``Instrument.Illumination``.

    ``state`` is what a read returns and a write stores. ``reads`` is a queue
    of scripted overrides consumed one per read (an ``Exception`` entry is
    raised instead of returned) — that is how a read-back is made to disagree
    with the write, or to fail, without touching the code under test.
    """

    def __init__(self, initial=False, mag=56_000.0):
        self.state = initial
        self.reads: list = []
        self.writes: list = []
        self.StemMagnification = mag

    @property
    def BeamBlanked(self):
        value = self.reads.pop(0) if self.reads else self.state
        if isinstance(value, BaseException):
            raise value
        return value

    @BeamBlanked.setter
    def BeamBlanked(self, value):
        self.writes.append(value)
        self.state = value


def _tia(illumination=None):
    """A real ``TIAControl`` with only ``_ill`` injected — ``__init__`` is
    skipped because it builds COM objects that only exist on the scope PC."""
    scope = object.__new__(TIAControl)
    scope._ill = illumination if illumination is not None else _FakeIllumination()
    return scope


@pytest.mark.parametrize(
    "raw, expected",
    [(True, True), (False, False), (0, False), (-1, True), (1, True)],
)
def test_tia_get_beam_blank_accepts_variant_bool_values(raw, expected):
    """comtypes hands back a bool, or the raw VARIANT_BOOL 0 / -1 (some paths
    give 1). All five are real states."""
    ill = _FakeIllumination(initial=raw)
    assert _tia(ill).get_beam_blank() is expected


@pytest.mark.parametrize("raw", [None, 2, "True", 0.0])
def test_tia_get_beam_blank_raises_on_unrecognised_readback(raw):
    ill = _FakeIllumination(initial=raw)
    with pytest.raises(RuntimeError, match="beam blank state unknown"):
        _tia(ill).get_beam_blank()


def test_none_readback_never_reads_as_unblanked():
    """The specific regression: ``bool(None)`` is ``False``, which would have
    reported a definite 'beam is on the sample' we never measured."""
    with pytest.raises(RuntimeError) as exc:
        _variant_bool(None, "beam blank state")
    assert "beam blank state unknown (COM returned None)" in str(exc.value)


def test_tia_blank_beam_round_trip():
    ill = _FakeIllumination(initial=False)
    scope = _tia(ill)
    assert scope.blank_beam(True) is True
    assert ill.writes == [True]
    assert scope.blank_beam(False) is False
    assert ill.writes == [True, False]


def test_tia_blank_beam_normalises_variant_true_readback():
    ill = _FakeIllumination(initial=False)
    ill.reads = [-1]  # write lands, read-back comes back as VARIANT_TRUE
    assert _tia(ill).blank_beam(True) is True


def test_tia_blank_beam_rejects_non_bool_request():
    ill = _FakeIllumination(initial=True)
    with pytest.raises(TypeError):
        _tia(ill).blank_beam(None)
    assert ill.writes == []  # nothing was written to the column


def test_tia_unblank_with_unknown_readback_force_blanks_and_raises():
    """Unknown state during an unblank is the dangerous case: re-blank, then
    report that the final state is confirmed blanked."""
    ill = _FakeIllumination(initial=True)
    ill.reads = [None]  # read-back after the unblank write
    with pytest.raises(RuntimeError) as exc:
        _tia(ill).blank_beam(False)
    assert ill.writes == [False, True]  # the re-blank happened
    assert ill.state is True
    assert "CONFIRMED BLANKED" in str(exc.value)
    assert "COM returned None" in str(exc.value)


def test_tia_unexpected_int_readback_force_blanks_and_raises():
    ill = _FakeIllumination(initial=True)
    ill.reads = [2]
    with pytest.raises(RuntimeError, match="beam blank state unknown"):
        _tia(ill).blank_beam(False)
    assert ill.writes == [False, True]


def test_tia_getter_raising_during_unblank_force_blanks_and_raises():
    ill = _FakeIllumination(initial=True)
    ill.reads = [OSError("COM: RPC server unavailable")]
    with pytest.raises(RuntimeError) as exc:
        _tia(ill).blank_beam(False)
    assert ill.writes == [False, True]  # best-effort re-blank was attempted
    assert "CONFIRMED BLANKED" in str(exc.value)


def test_tia_reports_unknown_when_the_re_blank_cannot_be_confirmed():
    ill = _FakeIllumination(initial=True)
    ill.reads = [None, OSError("COM: RPC server unavailable")]
    with pytest.raises(RuntimeError) as exc:
        _tia(ill).blank_beam(False)
    assert ill.writes == [False, True]
    assert "UNKNOWN" in str(exc.value)


def test_tia_mismatch_between_request_and_readback_is_an_error():
    """The column disagreed with the request — that is never a return value."""
    ill = _FakeIllumination(initial=True)
    ill.reads = [True]  # unblank write silently did not take
    with pytest.raises(RuntimeError) as exc:
        _tia(ill).blank_beam(False)
    assert "requested False but instrument reads True" in str(exc.value)
    assert ill.writes == [False, True]


def test_tia_get_stem_magnification_is_a_plain_float():
    ill = _FakeIllumination(mag=np.float64(160_000.0))
    mag = _tia(ill).get_stem_magnification()
    assert mag == 160_000.0
    assert type(mag) is float and not isinstance(mag, np.generic)


# --- server dispatch layer (no COM) ---------------------------------------


def test_dispatch_blank_beam_replies_ok_with_the_bool():
    ill = _FakeIllumination(initial=False)
    reply = _dispatch(_tia(ill), {"type": "blank_beam", "on": True})
    assert reply == {"reply_message": "ok", "reply_data": True}
    assert reply["reply_data"] is True
    assert ill.state is True


def test_dispatch_unblank_replies_ok_with_false():
    ill = _FakeIllumination(initial=True)
    reply = _dispatch(_tia(ill), {"type": "blank_beam", "on": False})
    assert reply == {"reply_message": "ok", "reply_data": False}
    assert ill.state is False


def test_dispatch_blank_beam_propagates_the_unknown_state_error():
    """``main`` wraps this into ``{'reply_message': 'error: ...'}``, which the
    client turns back into a RuntimeError — the mismatch never rides home as a
    normal reply."""
    ill = _FakeIllumination(initial=True)
    ill.reads = [None]
    with pytest.raises(RuntimeError, match="beam blank state unknown"):
        _dispatch(_tia(ill), {"type": "blank_beam", "on": False})


def test_dispatch_get_beam_blank_returns_plain_bool():
    ill = _FakeIllumination(initial=1)  # raw VARIANT_BOOL-ish value
    reply = _dispatch(_tia(ill), {"type": "get_beam_blank"})
    assert reply["reply_message"] == "ok"
    assert reply["reply_data"] is True


def test_dispatch_get_stem_magnification_returns_plain_float():
    ill = _FakeIllumination(mag=np.float64(160_000.0))
    reply = _dispatch(_tia(ill), {"type": "get_stem_magnification"})
    assert reply["reply_message"] == "ok"
    assert reply["reply_data"] == 160_000.0
    assert type(reply["reply_data"]) is float
    assert not isinstance(reply["reply_data"], np.generic)


def test_dispatch_round_trips_through_the_client_call_path():
    """Server reply shape → client parser, end to end, without ZMQ."""
    scope = _tia()

    class _LoopbackTransport:
        def send(self, message):
            return _dispatch(scope, dict(message))

    mic = TFSMicroscopeBase(_LoopbackTransport())
    assert mic.get_beam_blanked() is False
    assert mic.set_beam_blanked(True) is True
    assert mic.get_beam_blanked() is True
    assert mic.get_stem_magnification() == 56_000.0
    assert mic.probe_beam_blank() is True
    assert mic.probe_stem_magnification() is True


# --- the wire contract -------------------------------------------------

_BUILTIN_WIRE_TYPES = (dict, str, bool, float, type(None))


def _assert_builtin_only(obj):
    assert type(obj) in _BUILTIN_WIRE_TYPES, f"{obj!r} is a {type(obj).__name__}"
    if isinstance(obj, dict):
        for key, value in obj.items():
            _assert_builtin_only(key)
            _assert_builtin_only(value)


def test_the_wire_round_trip_keeps_the_three_routes_on_builtin_types():
    """Request and reply are builtins before the codec and after it."""
    scope = _tia()

    class _WireTransport:
        def send(self, message):
            _assert_builtin_only(message)
            request = decode(encode(message))
            reply = _dispatch(scope, request)
            _assert_builtin_only(reply)
            return decode(encode(reply))

    mic = TFSMicroscopeBase(_WireTransport())
    assert mic.set_beam_blanked(True) is True
    assert mic.get_beam_blanked() is True
    assert type(mic.get_stem_magnification()) is float
