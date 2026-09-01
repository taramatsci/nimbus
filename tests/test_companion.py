from __future__ import annotations

import asyncio
import json
import struct
import threading
import time
import warnings

import numpy as np
import pytest
import zmq

from nimbus.companion import CompanionView
from nimbus.microscopes.types import HAADFFrame, StagePosition

from .portutils import closed_port, reserved_port

# Deliberately unlistened: drawn from closed_port() rather than written as a
# literal so no other test file can pick the same number and start listening.
VOID_ADDRESS = f"tcp://127.0.0.1:{closed_port()}"


@pytest.fixture()
def sub():
    """A SUB socket bound on an ephemeral port, plus its address."""
    ctx = zmq.Context.instance()
    s = ctx.socket(zmq.SUB)
    s.setsockopt(zmq.SUBSCRIBE, b"")
    port = s.bind_to_random_port("tcp://127.0.0.1")
    s.setsockopt(zmq.RCVTIMEO, 3000)
    try:
        yield s, f"tcp://127.0.0.1:{port}"
    finally:
        s.close(linger=0)


def _recv_topic(sock, topic: bytes, tries: int = 50):
    """Skip messages until one with ``topic`` arrives."""
    for _ in range(tries):
        parts = sock.recv_multipart()
        if parts[0] == topic:
            return parts
    raise AssertionError(f"no {topic!r} message received")


def _sync(view, sock) -> None:
    """Wait out the PUB/SUB slow-joiner problem.

    A SUB socket only processes its pending pipe-attach commands (and so only
    forwards its subscription upstream) when the application calls into it, and
    a PUB drops everything published before that subscription arrives. So a
    test must poll the SUB while publishing: repeat a harmless ``state``
    message (it does not touch the frame counter) until one comes back, then
    drain. After that the link is up and frames are reliable.
    """
    sock.setsockopt(zmq.RCVTIMEO, 50)
    try:
        for _ in range(200):
            view.publish_stage(StagePosition(0.0, 0.0, 0.0, 0.0, 0.0))
            try:
                sock.recv_multipart()
                break
            except zmq.Again:
                continue
        else:
            raise AssertionError("subscriber never connected")
        while True:  # drain the backlog of sync messages
            try:
                sock.recv_multipart()
            except zmq.Again:
                break
    finally:
        sock.setsockopt(zmq.RCVTIMEO, 3000)


def test_update_sends_frame_meta_and_bytes(sub):
    sock, addr = sub
    view = CompanionView(addr, source="unit-test", dwell_us=4.0, mag_kx=160.0)
    _sync(view, sock)
    view.pixel_size_m = 1.9e-9
    img = np.arange(6, dtype=np.uint16).reshape(2, 3)
    view.update(img, title="t", info="i")

    parts = _recv_topic(sock, b"frame")
    meta = json.loads(parts[1])
    assert meta["frame_id"] == 1
    assert meta["dtype"] == "uint16"
    assert meta["shape"] == [2, 3]
    assert meta["pixel_size_m"] == pytest.approx(1.9e-9)
    assert meta["unit"] == "m"
    assert meta["dwell_us"] == 4.0
    assert meta["mag_kx"] == 160.0
    assert meta["title"] == "t"
    assert meta["info"] == "i"
    assert meta["source"] == "unit-test"
    assert isinstance(meta["ts"], float)
    assert np.array_equal(
        np.frombuffer(parts[2], dtype=np.uint16).reshape(2, 3), img
    )
    view.close()


def test_defaults_are_null_and_ids_increment(sub):
    sock, addr = sub
    view = CompanionView(addr)
    _sync(view, sock)
    view.update(np.zeros((2, 2), dtype=np.float32))
    view.update(np.zeros((2, 2), dtype=np.float32))

    first = json.loads(_recv_topic(sock, b"frame")[1])
    second = json.loads(_recv_topic(sock, b"frame")[1])
    assert (first["frame_id"], second["frame_id"]) == (1, 2)
    assert first["pixel_size_m"] is None
    assert first["dwell_us"] is None
    assert first["mag_kx"] is None
    assert first["title"] is None
    assert first["source"] == "live_view"
    view.close()


def test_unsupported_dtype_falls_back_to_float32(sub):
    sock, addr = sub
    view = CompanionView(addr)
    _sync(view, sock)
    view.update(np.arange(4, dtype=np.int8).reshape(2, 2))

    parts = _recv_topic(sock, b"frame")
    meta = json.loads(parts[1])
    assert meta["dtype"] == "float32"
    assert np.array_equal(
        np.frombuffer(parts[2], dtype=np.float32), np.arange(4, dtype=np.float32)
    )
    view.close()


def test_non_contiguous_array_is_sent_c_contiguous(sub):
    sock, addr = sub
    view = CompanionView(addr)
    _sync(view, sock)
    img = np.arange(12, dtype=np.float32).reshape(3, 4).T  # F-order view
    view.update(img)

    parts = _recv_topic(sock, b"frame")
    meta = json.loads(parts[1])
    assert meta["shape"] == [4, 3]
    assert np.array_equal(
        np.frombuffer(parts[2], dtype=np.float32).reshape(4, 3), img
    )
    view.close()


def test_publish_frame_adopts_calibration(sub):
    sock, addr = sub
    view = CompanionView(addr)
    _sync(view, sock)
    frame = HAADFFrame(
        image=np.ones((4, 4), dtype=np.float32), pixel_size_m=2.5e-10, unit="m"
    )
    view.publish_frame(frame)

    meta = json.loads(_recv_topic(sock, b"frame")[1])
    assert meta["pixel_size_m"] == pytest.approx(2.5e-10)
    assert view.pixel_size_m == pytest.approx(2.5e-10)
    view.close()


def test_frame_provenance_travels_as_its_own_fields(sub):
    """``origin``/``client_ref`` are machine fields, not prose.

    The browser adopts the frame *its own* acquire produced; keying that off
    the display title makes a copy edit a functional change, so the provenance
    rides its own keys and the title is left alone.
    """
    sock, addr = sub
    view = CompanionView(addr, source="prov")
    _sync(view, sock)
    frame = HAADFFrame(
        image=np.ones((2, 2), dtype=np.float32), pixel_size_m=1e-9, unit="m"
    )
    view.publish_frame(
        frame, title="attend · acquired on request", origin="acquire",
        client_ref="ref-7",
    )

    meta = json.loads(_recv_topic(sock, b"frame")[1])
    assert meta["origin"] == "acquire"
    assert meta["client_ref"] == "ref-7"
    assert meta["title"] == "attend · acquired on request"
    view.close()


def test_a_frame_with_no_provenance_carries_no_provenance_keys(sub):
    """Absent, not null: a header from a kernel too old to know the fields
    looks exactly like this one, so the browser needs one code path."""
    sock, addr = sub
    view = CompanionView(addr, source="bare")
    _sync(view, sock)
    view.update(np.zeros((2, 2), dtype=np.float32), title="attend · frame 1")

    meta = json.loads(_recv_topic(sock, b"frame")[1])
    assert "origin" not in meta
    assert "client_ref" not in meta
    view.close()


def test_publishing_as_stamps_the_frames_a_workflow_publishes(sub):
    """A routine handed ``live=view`` labels nothing — it does not know what a
    command is. The caller that lends it the view stamps the provenance, and
    gets its own back afterwards."""
    sock, addr = sub
    view = CompanionView(addr, source="wf")
    _sync(view, sock)
    with view.publishing_as("workflow"):
        view.update(np.zeros((2, 2), dtype=np.float32), title="tilt 1")
        meta = json.loads(_recv_topic(sock, b"frame")[1])
        assert meta["origin"] == "workflow"
        assert "client_ref" not in meta
        # An explicit stamp still wins inside the block.
        view.update(np.zeros((2, 2), dtype=np.float32), origin="acquire",
                    client_ref="r1")
        meta = json.loads(_recv_topic(sock, b"frame")[1])
        assert (meta["origin"], meta["client_ref"]) == ("acquire", "r1")
    assert view.origin is None and view.client_ref is None
    view.close()


def test_provenance_is_sanitised_like_every_other_header_field():
    """Anything stringifiable, and never a raised exception into the kernel."""
    view = _voidview()
    meta = view._meta(
        np.zeros((2, 2), dtype=np.float32), frame_id=1, title=None, info=None,
        ts=1.0, origin=np.str_("acquire"), client_ref=7,
    )
    assert meta["origin"] == "acquire"
    assert meta["client_ref"] == "7"
    json.dumps(meta, allow_nan=False)
    view.close()


@pytest.mark.parametrize("as_dict", [False, True])
def test_publish_stage_passes_radians_through(sub, as_dict):
    sock, addr = sub
    view = CompanionView(addr)
    _sync(view, sock)
    pos = StagePosition(1.2e-6, -3.1e-6, 0.8e-6, 0.21, 0.0)
    view.publish_stage(
        {"x": pos.x, "y": pos.y, "z": pos.z, "alpha": pos.alpha, "beta": pos.beta}
        if as_dict
        else pos
    )

    msg = json.loads(_recv_topic(sock, b"state")[1])
    assert msg["kind"] == "stage"
    assert msg["stage"] == {
        "x": pytest.approx(1.2e-6),
        "y": pytest.approx(-3.1e-6),
        "z": pytest.approx(0.8e-6),
        "alpha": pytest.approx(0.21),
        "beta": 0.0,
    }
    view.close()


def test_publish_state_sends_a_whole_spectrum(sub):
    sock, addr = sub
    view = CompanionView(addr)
    _sync(view, sock)
    counts = list(range(4096))
    view.publish_state(
        "eds_spectrum",
        run_id="run-1",
        x_px=10.0,
        y_px=4.0,
        counts=counts,
        energy_start_ev=None,
        energy_per_channel_ev=10.0,
    )

    msg = json.loads(_recv_topic(sock, b"state")[1])
    assert msg["kind"] == "eds_spectrum"
    assert msg["counts"] == counts
    assert msg["energy_start_ev"] is None
    assert msg["energy_per_channel_ev"] == 10.0
    view.close()


def test_publish_state_makes_a_numpy_list_json_safe(sub):
    sock, addr = sub
    view = CompanionView(addr)
    _sync(view, sock)
    view.publish_state(
        "eds_map",
        status="done",
        total_counts=np.arange(4, dtype=np.float32).tolist(),
        beam_positions=np.array([1.0, np.nan], dtype=np.float32),
    )

    msg = json.loads(_recv_topic(sock, b"state")[1])
    assert msg["total_counts"] == [0.0, 1.0, 2.0, 3.0]
    assert msg["status"] == "done"
    assert isinstance(msg["beam_positions"], str)
    view.close()


def test_hello_is_sent_on_construction(monkeypatch):
    # hello leaves the socket before any subscriber can have handshaked, so
    # assert on what was sent rather than on what a SUB happens to receive.
    sent: list[list[bytes]] = []
    monkeypatch.setattr(CompanionView, "_send", lambda self, parts: sent.append(parts))
    CompanionView(VOID_ADDRESS, source="hello-test")
    assert sent[0][0] == b"hello"
    assert json.loads(sent[0][1])["source"] == "hello-test"


def test_bye_on_close(sub):
    sock, addr = sub
    view = CompanionView(addr, source="bye-test")
    _sync(view, sock)
    view.close()
    bye = json.loads(_recv_topic(sock, b"bye")[1])
    assert bye["source"] == "bye-test"


def test_nobody_listening_never_raises():
    # Nothing is bound on this port; every send must be a silent no-op.
    view = CompanionView(VOID_ADDRESS, source="void")
    for _ in range(50):
        view.update(np.zeros((64, 64), dtype=np.float32), title="x")
    view.publish_stage(StagePosition(0.0, 0.0, 0.0, 0.0, 0.0))
    view.close()
    view.close()  # idempotent
    view.update(np.zeros((4, 4), dtype=np.float32))  # post-close is a no-op


def test_context_manager_closes():
    with CompanionView(VOID_ADDRESS) as view:
        view.update(np.zeros((4, 4), dtype=np.float32))
    assert view._closed


def test_mirror_loop_publishes_and_stops(sub):
    sock, addr = sub
    from nimbus.companion import mirror
    from nimbus.microscopes.mock import MockMicroscope

    # mirror() owns its publisher, so the SUB has to be drained concurrently
    # (see _sync) — hence a reader thread. It touches only the SUB socket; the
    # microscope stays exclusively on the main thread, as mirror requires.
    received: list[list[bytes]] = []

    def reader() -> None:
        sock.setsockopt(zmq.RCVTIMEO, 50)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            try:
                received.append(sock.recv_multipart())
            except zmq.Again:
                continue

    t = threading.Thread(target=reader, daemon=True)
    t.start()
    frame = mirror(
        MockMicroscope(),
        address=addr,
        shape=(32, 32),
        max_seconds=1.5,
        frame_sleep=0.02,
    )
    t.join()
    assert frame is not None

    frames = [m for m in received if m[0] == b"frame"]
    states = [m for m in received if m[0] == b"state"]
    assert frames and states
    meta = json.loads(frames[-1][1])
    assert meta["source"] == "mirror"
    assert meta["shape"] == [32, 32]
    assert meta["dwell_us"] == pytest.approx(1.0)
    assert meta["pixel_size_m"] == pytest.approx(1e-9)


def test_mirror_sleep_never_outlives_the_time_budget(sub):
    _sock, addr = sub
    from nimbus.companion import mirror
    from nimbus.microscopes.mock import MockMicroscope

    # A frame_sleep far longer than max_seconds must not park the loop (and
    # the microscope) for an hour.
    t0 = time.monotonic()
    mirror(
        MockMicroscope(),
        address=addr,
        shape=(16, 16),
        max_seconds=0.2,
        frame_sleep=3600.0,
        publish_stage=False,
    )
    assert time.monotonic() - t0 < 5.0


# -- the publisher never raises into the kernel ----------------------------


def _voidview(**kw) -> CompanionView:
    """A publisher pointed at a port nobody is bound to."""
    return CompanionView(VOID_ADDRESS, source="void", **kw)


def test_object_dtype_array_is_dropped_not_raised(recwarn):
    view = _voidview()
    view.update(np.array([[object(), object()], [object(), object()]]))
    assert view.dropped >= 1
    view.close()


def test_numpy_scalar_title_and_nonfinite_metadata_are_sanitised(sub):
    sock, addr = sub
    view = CompanionView(addr, source="dirty")
    _sync(view, sock)
    view.mag_kx = float("nan")
    view.dwell_us = float("inf")
    view.pixel_size_m = np.float64("nan")
    view.update(np.zeros((2, 2), dtype=np.float32), title=np.float32(1.25), info=7)

    meta = json.loads(_recv_topic(sock, b"frame")[1])
    assert meta["mag_kx"] is None
    assert meta["dwell_us"] is None
    assert meta["pixel_size_m"] is None
    assert meta["title"] == str(np.float32(1.25))
    assert meta["info"] == "7"
    assert "NaN" not in json.dumps(meta)
    view.close()


def test_publish_stage_with_garbage_never_raises(sub):
    sock, addr = sub
    view = CompanionView(addr, source="dirty-stage")
    _sync(view, sock)
    view.publish_stage({"x": object(), "y": float("nan"), "z": "3.5"})

    stage = json.loads(_recv_topic(sock, b"state")[1])["stage"]
    assert stage["x"] is None
    assert stage["y"] is None
    assert stage["z"] == pytest.approx(3.5)
    assert stage["alpha"] is None

    view.publish_stage(object())  # no attributes at all
    view.publish_stage(None)
    view.close()


def test_bad_shapes_are_dropped_not_raised():
    view = _voidview()
    view.update(np.zeros(4, dtype=np.float32))  # 1-D
    view.update(np.zeros((2, 2, 3), dtype=np.uint8))  # 3-D
    view.update("not an array at all")
    view.close()


def test_everything_after_close_is_a_no_op():
    view = _voidview()
    view.close()
    before = view.dropped
    view.update(np.array([[object()]]))  # would raise if conversion ran
    view.publish_stage({"x": object()})
    view.publish_frame(
        HAADFFrame(
            image=np.zeros((2, 2), dtype=np.float32), pixel_size_m=1e-9, unit="m"
        )
    )
    view.close()
    assert view.dropped == before


def test_unopenable_socket_degrades_to_a_no_op(recwarn):
    view = CompanionView("not-a-valid-endpoint", source="broken")
    assert view._sock is None
    view.update(np.zeros((2, 2), dtype=np.float32))
    view.publish_stage(StagePosition(0.0, 0.0, 0.0, 0.0, 0.0))
    view.close()


def test_warnings_as_errors_cannot_break_the_kernel(monkeypatch):
    """A notebook run under ``-W error`` must still survive a bad frame.

    The publisher promises never to raise into a microscope routine, and that
    promise has to cover the code that *reports* its failures: with warnings
    turned into errors — routine in CI images, and one ``simplefilter`` call
    away in any notebook — an unguarded ``warnings.warn`` would raise a
    RuntimeWarning out of the middle of a tilt series.
    """
    import nimbus.companion.publisher as publisher_module

    monkeypatch.setattr(publisher_module, "_warned", False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        view = CompanionView("not-a-valid-endpoint", source="strict")
        assert view._sock is None

        monkeypatch.setattr(publisher_module, "_warned", False)
        alive = _voidview()
        alive.update(np.array([[object(), object()], [object(), object()]]))
        monkeypatch.setattr(publisher_module, "_warned", False)
        alive.publish_stage(_Exploding())
        monkeypatch.setattr(publisher_module, "_warned", False)
        alive.publish_state("dose", auto_stop_in_sec=_Exploding())
        monkeypatch.setattr(publisher_module, "_warned", False)
        alive.publish_capabilities(_Exploding())
        monkeypatch.setattr(publisher_module, "_warned", False)
        alive.publish_frame(_Exploding())
        alive.close()
        assert alive.dropped >= 4


class _Exploding:
    """Every attribute access and conversion fails — the shape of a workflow
    object the publisher was never designed for."""

    def __getattr__(self, name):
        raise RuntimeError(f"no {name} here")

    def __str__(self):
        raise RuntimeError("not stringifiable either")

    def keys(self):
        raise RuntimeError("not a mapping either")


@pytest.mark.parametrize("fps", ["0", "-1", "nan", "inf", "1e6"])
def test_demo_rejects_unusable_fps(fps):
    from nimbus.companion.demo import main

    with pytest.raises(SystemExit):
        main(["--fps", fps])


# -- server ----------------------------------------------------------------


class TestServer:
    """Everything that needs the ``companion`` extra installed."""

    @pytest.fixture(autouse=True)
    def _needs_fastapi(self):
        pytest.importorskip("fastapi", reason="companion extra not installed")

    def test_pack_frame_message_layout(self):
        from nimbus.companion.server import pack_frame_message

        header = {"type": "frame", "frame_id": 3, "received_at": 1.5}
        payload = np.arange(5, dtype=np.float32).tobytes()
        msg = pack_frame_message(header, payload)

        (n,) = struct.unpack("<I", msg[:4])
        assert json.loads(msg[4 : 4 + n].decode("utf-8")) == header
        assert msg[4 + n :] == payload

    def test_provenance_round_trips_through_pack_and_validate(self):
        """What the kernel stamps is what the browser unpacks — the companion
        forwards the header whole, including fields it has no opinion on."""
        from nimbus.companion.server import (
            _Hub, _handle, pack_frame_message, validate_frame,
        )

        meta = {
            "frame_id": 4, "ts": 2.0, "dtype": "float32", "shape": [2, 2],
            "pixel_size_m": 1e-9, "unit": "m", "dwell_us": None,
            "mag_kx": None, "title": "attend · acquired on request",
            "info": None, "source": "s", "origin": "acquire",
            "client_ref": "ref-9",
        }
        payload = np.zeros(4, dtype=np.float32).tobytes()
        assert validate_frame(meta, payload) is None

        hub = _Hub()
        _handle(hub, [b"frame", json.dumps(meta).encode(), payload])
        header, blob = hub.last_frame
        assert (header["origin"], header["client_ref"]) == ("acquire", "ref-9")

        msg = pack_frame_message(header, blob)
        (n,) = struct.unpack("<I", msg[:4])
        unpacked = json.loads(msg[4 : 4 + n].decode("utf-8"))
        assert unpacked["origin"] == "acquire"
        assert unpacked["client_ref"] == "ref-9"
        assert unpacked["title"] == "attend · acquired on request"

    def test_a_frame_from_a_kernel_with_no_provenance_still_arrives(self):
        """The fields are optional end to end: a companion newer than the
        kernel must not drop, or invent, what the kernel never sent."""
        from nimbus.companion.server import _Hub, _handle

        meta = {
            "frame_id": 1, "ts": 1.0, "dtype": "uint16", "shape": [2, 2],
            "pixel_size_m": None, "unit": "m", "dwell_us": None,
            "mag_kx": None, "title": "mirror · frame 1", "info": None,
            "source": "old-kernel",
        }
        payload = np.zeros(4, dtype=np.uint16).tobytes()
        hub = _Hub()
        _handle(hub, [b"frame", json.dumps(meta).encode(), payload])
        header, _blob = hub.last_frame
        assert "origin" not in header
        assert "client_ref" not in header

    def test_ws_initial_burst_and_streaming(self):
        from fastapi.testclient import TestClient

        from nimbus.companion.server import create_app

        address = _free_address()
        app = create_app(frames_address=address, static_dir="/nonexistent-dir")
        with TestClient(app) as client:
            assert "not been built" in client.get("/").text

            view = CompanionView(address, source="ws-test")
            view.pixel_size_m = 1e-9
            # Publish for a while first: the companion caches the latest frame,
            # so the WS initial burst is a deterministic place to assert on
            # framing.
            for _ in range(20):
                view.update(np.arange(4, dtype=np.float32).reshape(2, 2), title="live")
                time.sleep(0.05)

            with client.websocket_connect("/ws") as ws:
                assert ws.receive_json() == {"type": "hello", "mode": "mirror"}
                pub = ws.receive_json()
                assert pub["type"] == "publisher"
                assert pub["status"] == "connected"
                # Then the rest of the stateful burst (pen, capabilities,
                # kernel, dose — see test_companion_relay.py), and last the
                # cached frame.
                msg = _first_binary(ws)
                header, data = _unpack(msg["bytes"])
                assert header["type"] == "frame"
                assert header["source"] == "ws-test"
                assert isinstance(header["received_at"], float)
                assert np.array_equal(
                    np.frombuffer(data, dtype=np.float32),
                    np.arange(4, dtype=np.float32),
                )
            view.close()

    def test_frame_whose_payload_contradicts_its_header_is_dropped(self):
        from nimbus.companion.server import _Hub, _handle, validate_frame

        good = {
            "frame_id": 1, "ts": 1.0, "dtype": "uint16", "shape": [2, 3],
            "pixel_size_m": 1e-9, "unit": "m", "dwell_us": None,
            "mag_kx": None, "title": None, "info": None, "source": "s",
        }
        payload = np.arange(6, dtype=np.uint16).tobytes()
        assert validate_frame(good, payload) is None
        assert validate_frame(good, b"\x00\x01") is not None
        assert validate_frame({**good, "dtype": "int8"}, payload) is not None
        assert validate_frame({**good, "shape": [2, 3, 1]}, payload) is not None
        assert validate_frame({**good, "shape": [0, 3]}, payload) is not None
        assert validate_frame({**good, "frame_id": "1"}, payload) is not None
        assert validate_frame({**good, "mag_kx": float("nan")}, payload) is not None
        assert validate_frame("not a dict", payload) is not None
        # Provenance is optional in both directions: absent (an older kernel)
        # is valid, a string is valid, and an ``origin`` this build has never
        # heard of is forwarded rather than costing the pixels.
        assert validate_frame(
            {**good, "origin": "acquire", "client_ref": "ref-3"}, payload
        ) is None
        assert validate_frame(
            {**good, "origin": "something-new"}, payload
        ) is None
        assert validate_frame({**good, "origin": 3}, payload) is not None
        assert validate_frame(
            {**good, "client_ref": ["r"]}, payload
        ) is not None

        # A rejected frame must not be cached, and must not mark the publisher
        # alive on the strength of a header we do not trust.
        hub = _Hub()
        bad = {**good, "shape": [512, 512]}
        _handle(hub, [b"frame", json.dumps(bad).encode(), b"\x00\x01"])
        assert hub.last_frame is None
        assert hub.publisher_status == "disconnected"

        _handle(hub, [b"frame", json.dumps(good).encode(), payload])
        assert hub.last_frame is not None
        assert hub.publisher_status == "connected"

    def test_an_eds_message_reaches_the_browser_without_evicting_the_stage(
        self,
    ):
        from nimbus.companion.server import _Client, _Hub, _handle

        sent: list[str] = []

        class _WS:
            async def send_text(self, text):
                sent.append(text)

            async def send_bytes(self, payload):
                pass

        hub = _Hub()
        client = _Client(_WS())
        hub.clients.add(client)
        stage = {"kind": "stage", "stage": {"x": 1e-6, "y": 0.0, "z": 0.0,
                                            "alpha": 0.0, "beta": 0.0}}
        _handle(hub, [b"state", json.dumps(stage).encode()])
        _handle(hub, [b"state", json.dumps(
            {"kind": "eds_spectrum", "counts": [1, 2, 3]}).encode()])

        assert hub.last_state["kind"] == "stage"
        assert hub.stage_pose() is not None
        messages = [json.loads(payload) for _, payload in client._out]
        kinds = [m["kind"] for m in messages if "kind" in m]
        assert kinds == ["stage", "eds_spectrum"]

    def test_one_stalled_client_does_not_stall_the_others(self):
        from nimbus.companion.server import _Client, _Hub

        async def scenario():
            hub = _Hub()
            stalled = _Client(_StalledWS())
            healthy = _Client(_RecordingWS())
            for c in (stalled, healthy):
                hub.clients.add(c)
            tasks = [asyncio.ensure_future(c.run()) for c in (stalled, healthy)]
            await asyncio.sleep(0)

            for i in range(50):
                # The pump's call site: broadcasting is synchronous, so a
                # wedged socket cannot even slow it down, let alone block it.
                hub.broadcast_bytes(f"frame-{i}".encode())
                hub.broadcast_text({"type": "state", "n": i})
                await asyncio.sleep(0)  # lets the healthy sender drain
            await asyncio.sleep(0.1)

            for t in tasks:
                t.cancel()
            return stalled, healthy

        stalled, healthy = asyncio.new_event_loop().run_until_complete(scenario())
        # Healthy client saw everything; stalled one shed frames to stay bounded.
        assert len(healthy.ws.sent) == 100
        assert healthy.ws.sent[-1] == ("text", json.dumps({"type": "state", "n": 49}))
        assert stalled.dropped > 0
        assert len(stalled._out) <= _Client.MAX_QUEUED

    def test_outbox_sheds_frames_before_status_messages(self):
        from nimbus.companion.server import _Client

        client = _Client(_StalledWS())
        client.send("text", "status")
        for i in range(10):
            client.send("bytes", f"f{i}".encode())
        kinds = [k for k, _ in client._out]
        assert kinds[0] == "text"  # the status message survived the flood
        assert client._out[-1] == ("bytes", b"f9")  # newest frame survived too
        assert len(client._out) == _Client.MAX_QUEUED

    def test_slow_websocket_client_does_not_starve_a_second_one(self):
        from fastapi.testclient import TestClient

        from nimbus.companion.server import create_app

        address = _free_address()
        app = create_app(frames_address=address, static_dir="/nonexistent-dir")
        with TestClient(app) as client:
            with client.websocket_connect("/ws") as slow, \
                 client.websocket_connect("/ws") as fast:
                # `slow` is never read from at all; its outbox fills, sheds
                # frames, and — crucially — is never awaited by the pump.
                assert fast.receive_json() == {"type": "hello", "mode": "mirror"}
                assert fast.receive_json()["type"] == "publisher"

                view = CompanionView(address, source="fanout")
                view.pixel_size_m = 1e-9
                for _ in range(30):
                    view.update(np.arange(4, dtype=np.float32).reshape(2, 2))
                    time.sleep(0.05)
                view.close()

                header, _ = _unpack(_first_binary(fast)["bytes"])
                assert header["source"] == "fanout"
                assert slow is not None

    def test_publisher_timeout_flips_the_badge(self):
        from fastapi.testclient import TestClient

        from nimbus.companion.server import create_app

        address = _free_address()
        app = create_app(
            frames_address=address,
            static_dir="/nonexistent-dir",
            publisher_timeout=0.4,
        )
        with TestClient(app) as client:
            view = CompanionView(address, source="dies")
            view.pixel_size_m = 1e-9
            for _ in range(20):
                view.update(np.zeros((2, 2), dtype=np.float32))
                time.sleep(0.05)

            with client.websocket_connect("/ws") as ws:
                assert ws.receive_json()["type"] == "hello"
                assert ws.receive_json()["status"] == "connected"
                # Hard kill: close the socket without a 'bye'.
                view._sock.close(linger=0)
                view._sock = None
                view._closed = True

                for _ in range(20):
                    msg = ws.receive()
                    if msg.get("text"):
                        payload = json.loads(msg["text"])
                        if payload.get("type") == "publisher":
                            assert payload["status"] == "disconnected"
                            break
                else:
                    raise AssertionError("publisher never went stale")

    def test_bound_frame_port_fails_startup_loudly(self):
        from fastapi.testclient import TestClient

        from nimbus.companion.server import create_app

        ctx = zmq.Context.instance()
        squatter = ctx.socket(zmq.SUB)
        port = squatter.bind_to_random_port("tcp://127.0.0.1")
        address = f"tcp://127.0.0.1:{port}"
        try:
            app = create_app(frames_address=address, static_dir="/nonexistent-dir")
            with pytest.raises(RuntimeError, match="cannot bind the frame port"):
                with TestClient(app):
                    pass
        finally:
            squatter.close(linger=0)


def _free_address() -> str:
    """An address nothing is bound to."""
    return f"tcp://127.0.0.1:{reserved_port()}"


def _first_binary(ws, tries: int = 20):
    """Skip the burst's text messages and return the first binary one."""
    for _ in range(tries):
        msg = ws.receive()
        if msg.get("bytes"):
            return msg
    raise AssertionError("no binary frame message arrived")


def _unpack(data: bytes):
    (n,) = struct.unpack("<I", data[:4])
    return json.loads(data[4 : 4 + n].decode("utf-8")), data[4 + n :]


class _StalledWS:
    """A socket whose sends never complete — the wedged tab."""

    async def send_text(self, _payload: str) -> None:
        await asyncio.Event().wait()

    async def send_bytes(self, _payload: bytes) -> None:
        await asyncio.Event().wait()


class _RecordingWS:
    async def send_text(self, payload: str) -> None:
        self.sent.append(("text", payload))

    async def send_bytes(self, payload: bytes) -> None:
        self.sent.append(("bytes", payload))

    def __init__(self) -> None:
        self.sent: list[tuple[str, object]] = []
