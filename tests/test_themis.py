"""Tests for the Themis client subclass and ZMQ transport.

These exercise everything that can be tested without a real microscope:
- ThemisMicroscope inherits the full TFSMicroscopeBase surface
- Themis-specific class constants are populated
- ZMQTransport round-trips against a local REP socket that mocks the server

A live-hardware smoke test (connect + acquire_haadf + acquire_eds + acquire_ed
+ move_stage) is documented in the sprintboard but isn't checked in here —
it runs on the Themis PC against the real server.
"""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from .portutils import reserved_port
import zmq

from nimbus.microscopes.tfs.themis import ThemisMicroscope
from nimbus.microscopes.tfs.transport import ZMQTransport
from nimbus.microscopes.transport import InProcessTransport
from nimbus.microscopes.types import HAADFFrame, StagePosition
from nimbus.servers.wirecodec import decode, encode


# --- ThemisMicroscope basics ----------------------------------------------


def test_themis_has_constants():
    # STEM mags are not enumerated (real range runs to 160 kx+); empty = no
    # client-side validation, values pass through to the scope.
    assert ThemisMicroscope.STEM_MAGNIFICATIONS == ()
    assert ThemisMicroscope.HAADF_DETECTOR_NAME == "HAADF"
    # BM-Ceta on the NCEM Themis; corrected from "Ceta" after first live test.
    assert ThemisMicroscope.DIFFRACTION_CAMERA_NAME == "BM-Ceta"
    assert ThemisMicroscope.HAADF_SIGNAL_NAME == "Analog3"


def test_themis_acquire_ed_sends_camera_name():
    """Server now uses the camera name from the message, not a hardcoded
    'Ceta'. Verify the client passes the class constant through."""
    seen = {}

    def handle_ed(msg):
        seen.update(msg)
        return (np.zeros((128, 128), dtype=np.float32), 0.05, "1/nm")

    mic = ThemisMicroscope(
        InProcessTransport({"point_ed_without_window": handle_ed})
    )
    mic.acquire_ed(exposure=0.1)
    assert seen.get("camera_name") == "BM-Ceta"


def test_themis_move_stage_with_speed_routes_to_message():
    seen = {}

    def handle_move(msg):
        seen.update(msg)
        return (0.0, 0.0, 0.0, 0.0, 0.0)

    mic = ThemisMicroscope(InProcessTransport({"move_stage_delta": handle_move}))
    mic.move_stage_by(dx=1e-7, speed=1e-6)
    assert seen.get("speed") == 1e-6
    seen.clear()
    mic.move_stage_by(dx=1e-7)
    assert seen.get("speed") is None


def test_themis_magnification_passes_arbitrary_value_through():
    """Themis doesn't enumerate its STEM mags, so any positive value (e.g. a real
    160 kx working mag) is sent straight through; only non-positive raises."""
    seen = {}

    def handle(msg):
        seen.update(msg)
        return float(msg["magIndex"])

    mic = ThemisMicroscope(InProcessTransport({"set_stem_magnification": handle}))
    mic.set_stem_magnification(160000.0)
    assert seen.get("magIndex") == 160000.0
    with pytest.raises(ValueError):
        mic.set_stem_magnification(0.0)


def test_themis_acquire_haadf_round_trip_through_in_process_transport():
    image = np.ones((16, 16), dtype=np.float32)
    handlers = {"HAADF": lambda msg: (image, 1e-9, 1e-9, "m")}
    mic = ThemisMicroscope(InProcessTransport(handlers))
    frame = mic.acquire_haadf(dwell=1e-6, shape=(16, 16))
    assert isinstance(frame, HAADFFrame)
    assert frame.image.shape == (16, 16)
    assert frame.pixel_size_m == 1e-9


def test_themis_acquire_haadf_applies_rot90():
    """Themis sets HAADF_ROT90_K=1; the raw 'server' image is rotated 90°
    CCW before being returned to the user.

    Use a non-uniform sentinel image so the rotation is observable."""
    # Server returns this raw image:
    raw = np.array(
        [
            [1, 2, 3],
            [4, 5, 6],
            [7, 8, 9],
        ],
        dtype=np.float32,
    )
    handlers = {"HAADF": lambda msg: (raw, 1e-9, 1e-9, "m")}
    mic = ThemisMicroscope(InProcessTransport(handlers))
    frame = mic.acquire_haadf(dwell=1e-6, shape=(3, 3))
    # np.rot90(raw, k=1) is:
    #   [3, 6, 9]
    #   [2, 5, 8]
    #   [1, 4, 7]
    np.testing.assert_array_equal(
        frame.image,
        np.array([[3, 6, 9], [2, 5, 8], [1, 4, 7]], dtype=np.float32),
    )


def test_themis_pixel_to_beam_round_trips_to_server_coords():
    """Round-trip: pick a pixel in the displayed (post-rotation) image,
    convert to beam coordinates, and verify the resulting (beam_x_m, beam_y_m)
    matches the equivalent point in the un-rotated server frame.

    Sentinel: image content is a marker placed at one un-rotated row/col;
    after k=1 rotation, the marker ends up at a known post-rotation row/col;
    the beam coords derived from the post-rotation position should equal
    the un-rotated position (in metres, relative to centre)."""
    mic = ThemisMicroscope(InProcessTransport({}))
    # Un-rotated convention: beam_x = row direction, beam_y = col direction.
    # Pick un-rotated pixel (row=1, col=2) in a 4x4 frame, pixel size 1 nm.
    # un-rotated beam_x = (1 - 2) * 1e-9 = -1e-9 m
    # un-rotated beam_y = (2 - 2) * 1e-9 =  0.0 m
    # After np.rot90(k=1): the same physical point appears at post-rotation
    # row = N-1-col_orig = 4-1-2 = 1, post-rotation col = row_orig = 1.
    beam_x, beam_y = mic.pixel_to_beam_position_m(
        pixel=(1, 1), shape=(4, 4), pixel_size_m=1e-9
    )
    assert beam_x == pytest.approx(-1e-9)
    assert beam_y == pytest.approx(0.0)

    # Centre of a 4x4 image rounds to (2, 2) → beam (0, 0).
    beam_x, beam_y = mic.pixel_to_beam_position_m(
        pixel=(2, 2), shape=(4, 4), pixel_size_m=1e-9
    )
    # post-rotation (2,2) corresponds to un-rotated (2, 4-1-2) = (2, 1)
    # un-rotated beam_x = (2 - 2)*1e-9 = 0, beam_y = (1 - 2)*1e-9 = -1e-9
    assert beam_x == pytest.approx(0.0)
    assert beam_y == pytest.approx(-1e-9)


def test_no_rotation_when_k_zero():
    """A microscope with HAADF_ROT90_K=0 (the TFSMicroscopeBase default)
    must NOT rotate the image."""
    from nimbus.microscopes.tfs.base import TFSMicroscopeBase

    raw = np.array([[1, 2], [3, 4]], dtype=np.float32)
    handlers = {"HAADF": lambda msg: (raw, 1e-9, 1e-9, "m")}
    mic = TFSMicroscopeBase(InProcessTransport(handlers))
    assert mic.HAADF_ROT90_K == 0
    frame = mic.acquire_haadf(dwell=1e-6, shape=(2, 2))
    np.testing.assert_array_equal(frame.image, raw)


def test_themis_move_stage_returns_typed_position():
    handlers = {
        "move_stage_delta": lambda msg: (
            float(msg["dX"]),
            float(msg["dY"]),
            float(msg["dZ"]),
            float(msg["dA"]),
            float(msg["dB"]),
        ),
    }
    mic = ThemisMicroscope(InProcessTransport(handlers))
    pos = mic.move_stage_by(dx=1e-6, dy=-2e-6, da=0.05)
    assert isinstance(pos, StagePosition)
    assert pos.x == pytest.approx(1e-6)
    assert pos.y == pytest.approx(-2e-6)
    assert pos.alpha == pytest.approx(0.05)


# --- ZMQTransport: round-trip via a real but local REP socket -------------


def _fake_server_loop(port: int, handlers: dict, stop_event: threading.Event) -> None:
    """Minimal REP server matching the wire format the real Themis server uses.
    Handlers map message-type → reply_data."""
    ctx = zmq.Context.instance()
    sock = ctx.socket(zmq.REP)
    sock.setsockopt(zmq.LINGER, 0)
    sock.bind(f"tcp://127.0.0.1:{port}")
    poller = zmq.Poller()
    poller.register(sock, zmq.POLLIN)
    try:
        while not stop_event.is_set():
            events = dict(poller.poll(timeout=100))
            if sock in events:
                msg = decode(sock.recv_multipart())
                kind = msg.get("type")
                if kind == "ping":
                    reply = {"reply_message": "pinged", "reply_data": None}
                elif kind in handlers:
                    reply = {"reply_message": "ok", "reply_data": handlers[kind](msg)}
                else:
                    reply = {"reply_message": "unknown", "reply_data": None}
                sock.send_multipart(encode(reply))
    finally:
        sock.close(0)


def _free_port() -> int:
    """A port outside the range ``bind("*")`` allocates from.

    This used to bind to port 0, read the OS-assigned number, close, and let
    the server thread rebind it — a window in which another test's ``*`` bind
    could be handed the same port. That is what made this file fail roughly
    one full-suite run in three.
    """
    return reserved_port()


@pytest.fixture
def fake_server():
    handlers = {
        "get_stage_pos": lambda msg: (1e-6, 2e-6, 3e-6, 0.1, -0.1),
        "set_defocus": lambda msg: float(msg["df"]),
        "HAADF": lambda msg: (
            np.zeros(tuple(msg["shape"]), dtype=np.float32),
            5e-10,
            5e-10,
            "m",
        ),
    }
    port = _free_port()
    stop = threading.Event()
    thread = threading.Thread(
        target=_fake_server_loop, args=(port, handlers, stop), daemon=True
    )
    thread.start()
    time.sleep(0.05)  # let the bind settle before the client tries to ping
    yield port
    stop.set()
    thread.join(timeout=2.0)


def test_zmq_transport_ping_succeeds(fake_server):
    transport = ZMQTransport("127.0.0.1", fake_server)
    try:
        reply = transport.send({"type": "get_stage_pos"})
        assert reply["reply_data"] == [1e-6, 2e-6, 3e-6, 0.1, -0.1]
    finally:
        transport.close()


def test_themis_over_zmq_acquires_haadf(fake_server):
    transport = ZMQTransport("127.0.0.1", fake_server)
    try:
        mic = ThemisMicroscope(transport)
        frame = mic.acquire_haadf(dwell=1e-6, shape=(32, 32))
        assert isinstance(frame, HAADFFrame)
        assert frame.image.shape == (32, 32)
        assert frame.pixel_size_m == 5e-10
    finally:
        transport.close()


def test_themis_set_defocus_routes_to_server(fake_server):
    """Verifies the new ``set_defocus`` route added in the server port."""
    transport = ZMQTransport("127.0.0.1", fake_server)
    try:
        mic = ThemisMicroscope(transport)
        result = mic.set_defocus(1.5e-7)
        assert result == pytest.approx(1.5e-7)
    finally:
        transport.close()


def test_zmq_transport_recovers_from_interrupt_during_recv(fake_server):
    """A KeyboardInterrupt inside the blocking recv (live_view's stop path)
    must not wedge the REQ socket: the next send() drains the orphaned reply
    and proceeds."""
    transport = ZMQTransport("127.0.0.1", fake_server)
    try:
        # Simulate the interrupt: request sent, reply never collected.
        transport._awaiting_reply = True
        transport._socket.send_multipart(encode({"type": "get_stage_pos"}))
        time.sleep(0.1)  # let the orphaned reply arrive
        reply = transport.send({"type": "get_stage_pos"})
        assert reply["reply_data"] == [1e-6, 2e-6, 3e-6, 0.1, -0.1]
    finally:
        transport.close()


def test_zmq_transport_recovers_from_interrupt_before_send(fake_server):
    """If the abort landed before the request went out, recovery rebuilds the
    socket instead of dying on EFSM."""
    transport = ZMQTransport("127.0.0.1", fake_server)
    try:
        transport._awaiting_reply = True  # flag set, nothing actually sent
        reply = transport.send({"type": "get_stage_pos"})
        assert reply["reply_data"] == [1e-6, 2e-6, 3e-6, 0.1, -0.1]
    finally:
        transport.close()


def test_zmq_transport_recovers_when_server_still_busy():
    """If the server is still processing the aborted request when the next
    send() happens, the drain times out, the socket is rebuilt, and the new
    request is served after the server finishes."""
    handlers = {
        "slow": lambda msg: time.sleep(0.6) or "done",
        "get_stage_pos": lambda msg: (1e-6, 2e-6, 3e-6, 0.1, -0.1),
    }
    port = _free_port()
    stop = threading.Event()
    thread = threading.Thread(
        target=_fake_server_loop, args=(port, handlers, stop), daemon=True
    )
    thread.start()
    time.sleep(0.05)
    transport = ZMQTransport("127.0.0.1", port, recover_timeout_ms=100)
    try:
        transport._awaiting_reply = True
        transport._socket.send_multipart(encode({"type": "slow"}))
        # Server sleeps 0.6 s; drain (100 ms) must give up and rebuild.
        reply = transport.send({"type": "get_stage_pos"})
        assert reply["reply_data"] == [1e-6, 2e-6, 3e-6, 0.1, -0.1]
    finally:
        transport.close()
        stop.set()
        thread.join(timeout=2.0)


def test_zmq_transport_times_out_with_no_server():
    """Connecting to a port nobody is listening on must raise ConnectionError
    instead of hanging."""
    port = _free_port()  # bound + freed; nobody is listening now
    with pytest.raises(ConnectionError):
        ZMQTransport("127.0.0.1", port, connect_timeout_ms=200)


# --- no host is baked into the package -----------------------------------


def test_connect_refuses_rather_than_guessing_a_host(monkeypatch):
    """ThemisMicroscope.connect() used to default to a specific machine.

    That address was correct at exactly one installation and wrong everywhere
    else, and it published that lab's network layout to anyone reading the
    source. Connecting to the wrong machine on a shared subnet fails in the
    worst way: it looks like success until the data is inspected.
    """
    from nimbus.microscopes.transport import HOST_ENV_VAR
    from nimbus.microscopes.tfs.themis import ThemisMicroscope

    monkeypatch.delenv(HOST_ENV_VAR, raising=False)
    with pytest.raises(RuntimeError, match=HOST_ENV_VAR):
        ThemisMicroscope.connect()


def test_the_environment_supplies_the_host(monkeypatch):
    from nimbus.microscopes.transport import HOST_ENV_VAR, resolve_host

    monkeypatch.setenv(HOST_ENV_VAR, "tem-pc.example")
    assert resolve_host() == "tem-pc.example"
    assert resolve_host("explicit.example") == "explicit.example"


def test_no_ip_literal_anywhere_in_the_shipped_package():
    """A guard, not a one-off cleanup.

    Checks the installed source tree rather than a curated list of files, so a
    future default slipped into any module is caught. Loopback is allowed:
    binding a local socket is not a site fact.
    """
    import pathlib
    import re

    import nimbus

    pattern = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
    offenders = []
    for path in pathlib.Path(nimbus.__file__).parent.rglob("*.py"):
        for lineno, line in enumerate(path.read_text().splitlines(), 1):
            for found in pattern.findall(line):
                if found.startswith("127.") or found == "0.0.0.0":
                    continue
                offenders.append(f"{path.name}:{lineno}: {found}")
    assert not offenders, "IP literals in the package: " + "; ".join(offenders)


# --- beam blanker: restore rather than blank unconditionally ---------------


class _ThemisBlankerForTest:
    """The TFS server's blanker helper, borrowed onto a bare object.

    ``TIAControl`` needs comtypes and a live TIA, so the methods are taken
    from the real class rather than reimplemented — a change there is seen here.
    """

    from nimbus.servers.tfs.themis_server import TIAControl as _real

    get_beam_blanked = _real.get_beam_blanked
    set_beam_blanked = _real.set_beam_blanked
    _beam_unblanked = _real._beam_unblanked

    class _Illumination:
        def __init__(self, blanked):
            self.BeamBlanked = blanked

    def __init__(self, blanked):
        self._ill = self._Illumination(blanked)


def test_tfs_restores_the_blank_state_it_found():
    """Behaviour change, 2026-08-19, and the reason for it.

    Every TFS acquisition unblanked before and blanked **unconditionally**
    after, so a session with the beam unblanked had it silently blanked by
    taking a picture. An acquisition should not change instrument state it was
    not asked to change, and the JEOL side restores — so both now behave alike.
    """
    started_unblanked = _ThemisBlankerForTest(blanked=False)
    with started_unblanked._beam_unblanked():
        assert started_unblanked._ill.BeamBlanked is False
    assert started_unblanked._ill.BeamBlanked is False, (
        "an unblanked beam was blanked by acquiring — the old behaviour"
    )

    started_blanked = _ThemisBlankerForTest(blanked=True)
    with started_blanked._beam_unblanked():
        assert started_blanked._ill.BeamBlanked is False, "not unblanked to acquire"
    assert started_blanked._ill.BeamBlanked is True, "not re-blanked afterwards"


def test_tfs_restores_the_beam_when_an_acquisition_raises():
    control = _ThemisBlankerForTest(blanked=True)

    with pytest.raises(RuntimeError):
        with control._beam_unblanked():
            raise RuntimeError("acquisition failed")

    assert control._ill.BeamBlanked is True, "a failed run left the beam on"


def test_the_tfs_server_no_longer_assigns_the_blanker_inline():
    """One helper, so the two vendors cannot drift apart again.

    Five acquisition methods each had their own unblank/blank pair. Asserted
    structurally because adding a sixth by copy-paste is exactly how the
    inconsistency would return.
    """
    import pathlib
    import re

    source = pathlib.Path("src/nimbus/servers/tfs/themis_server.py").read_text()
    assignments = re.findall(r"self\._ill\.BeamBlanked = ", source)
    assert len(assignments) == 1, (
        f"{len(assignments)} direct blanker assignments; only set_beam_blanked "
        "should write it, everything else goes through _beam_unblanked"
    )
