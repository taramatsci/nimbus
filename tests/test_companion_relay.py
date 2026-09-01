"""Pen arbitration, the command relay and the attend() loop.

The server half needs the ``companion`` extra; the ``attend()`` tests do not —
they run the loop against a stub microscope and a stub relay, which is the
point of the relay being injectable.
"""

from __future__ import annotations

import asyncio
import errno
import json
import shutil
import threading
import time
from contextlib import contextmanager

import numpy as np
import pytest
import zmq

from nimbus.companion import CompanionView
from nimbus.companion.attend import (
    KernelRelay,
    analysis_available,
    attend,
    probe_capabilities,
)
from nimbus.companion.control import (
    ABORT_FAILED_REASON,
    ABORT_PENDING_REASON,
    AUDIT_RING,
    BUSY_EXPECTED_SLACK,
    BUSY_GRACE_MARGIN,
    CANCELLED_BY_END_REASON,
    CANCELLED_BY_PAUSE_REASON,
    DISK_REFRESH_SECONDS,
    ENDING_REASON,
    KERNEL_LOST_REASON,
    MAX_ANCHORS,
    MAX_BUSY_GRACE,
    MAX_BUSY_GRACE_ESTIMATED,
    MAX_TILTS,
    NO_KERNEL_REASON,
    NO_PEN_REASON,
    OTHER_SESSION_REASON,
    PEN_CHANGED_REASON,
    STALE_AFTER,
    TEACH_VERDICTS,
    ControlPlane,
    disk_status,
    normalize_roi,
    scan_shape_for,
    teach_alphas_deg,
    tilt_alphas_deg,
    validate_params,
)
from nimbus.microscopes.mock import MockMicroscope
from nimbus.microscopes.tfs.transport import InstrumentBusyError
from nimbus.microscopes.types import EDSSpectrum, HAADFFrame, StagePosition

from .portutils import closed_port, reserved_port

# Both deliberately unlistened: drawn from closed_port() rather than written
# as literals so no other test file can pick the same numbers and listen.
VOID_ADDRESS = f"tcp://127.0.0.1:{closed_port()}"
DEAD_KERNEL_URL = f"http://127.0.0.1:{closed_port()}"

PEN = {"holder": "Cedric", "kind": "web", "reason": "aligning"}


def _free_address() -> str:
    return f"tcp://127.0.0.1:{reserved_port()}"


# -- control plane, no server -----------------------------------------------


def _plane(**kw) -> ControlPlane:
    sent: list[dict] = []
    plane = ControlPlane(sent.append)
    plane.sent = sent  # type: ignore[attr-defined]
    plane.kernel_attached = kw.get("kernel", True)
    return plane


def _submit(plane, **kw):
    args = {
        "kind": "move_stage_by",
        "params": {"dx_m": 1e-7, "dy_m": 0.0},
        "frame_id": 7,
        "latest_frame_id": 7,
        "latest_frame_age": 1.0,
    }
    args.update(kw)
    return plane.submit(
        args.pop("kind"), args.pop("params"), args.pop("frame_id"), **args
    )


def _end_session(plane, confirm: bool = True, **kw):
    """Run end_session to completion, standing in for the kernel that reports
    the abort it queued."""
    args = {"latest_frame_id": None, "latest_frame_age": None}
    args.update(kw)

    async def scenario():
        ending = asyncio.ensure_future(plane.end_session(**args))
        await asyncio.sleep(0)
        if confirm:
            aborts = [r for r in plane.commands if r["kind"] == "abort_workflow"]
            if aborts:
                plane.complete(aborts[-1]["id"], "done")
        return await ending

    return asyncio.new_event_loop().run_until_complete(scenario())


class TestPen:
    def test_claim_is_exclusive_and_idempotent(self):
        plane = _plane()
        status, body = plane.claim(**PEN)
        assert status == 200 and body["pen"]["holder"] == "Cedric"
        since = body["pen"]["since"]

        # Same session re-claiming (a browser reload) keeps its own pen.
        status, body = plane.claim(**PEN)
        assert status == 200 and body["pen"]["since"] == since

        status, body = plane.claim(holder="Ada", kind="web", reason="mine now")
        assert status == 409
        assert body["heldBy"]["holder"] == "Cedric"

    def test_release_only_by_the_holder(self):
        plane = _plane()
        plane.claim(**PEN)
        plane.release("Ada", "web")
        assert plane.pen is not None
        plane.release("Cedric", "web")
        assert plane.pen is None
        plane.release("Cedric", "web")  # releasing nothing is not an error

    def test_break_glass_seizes_and_logs(self):
        plane = _plane()
        plane.claim(**PEN)
        status, body = plane.break_glass("Ada", "web", "sample is drifting")
        assert status == 200
        assert plane.pen["holder"] == "Ada"
        row = plane.commands[-1]
        assert row["kind"] == "break_glass"
        assert row["status"] == "done"
        assert row["params"]["previous"]["holder"] == "Cedric"
        assert row["reason"] == "sample is drifting"
        assert body["row"] == row
        assert {m["type"] for m in plane.sent} >= {"pen", "command"}


class TestVeto:
    def test_no_pen_no_command(self):
        plane = _plane()
        status, body = _submit(plane)
        assert status == 409 and body["reason"] == "pen not held"
        assert plane.commands[-1]["status"] == "rejected"
        assert not plane.queue

    def test_no_kernel_is_a_409_not_a_queued_command(self):
        plane = _plane(kernel=False)
        plane.claim(**PEN)
        status, body = _submit(plane)
        assert status == 409
        assert body["reason"].startswith("no kernel attached")
        assert not plane.queue

    def test_stale_frame_id_and_stale_clock_are_both_rejected(self):
        plane = _plane()
        plane.claim(**PEN)
        status, body = _submit(plane, frame_id=6, latest_frame_id=7)
        assert status == 409 and "stale frame" in body["reason"]

        status, body = _submit(plane, latest_frame_age=STALE_AFTER + 1)
        assert status == 409 and "stale frame" in body["reason"]

        status, body = _submit(plane, latest_frame_id=None)
        assert status == 409 and "stale frame" in body["reason"]

        # Same command against the current, fresh frame goes through.
        assert _submit(plane)[0] == 200

    def test_stale_view_still_allows_the_commands_that_fix_it(self):
        # Acquiring is how an operator escapes a stale view, and blanking is a
        # safety action — neither may be gated on freshness (contract v2
        # amendment). Both keep the frame id they were aimed at, as provenance.
        plane = _plane()
        plane.claim(**PEN)
        plane.set_capabilities({"beam_blank": True})
        for kind, params in (("acquire_frame", {}), ("set_blank", {"on": True})):
            status, _ = _submit(
                plane, kind=kind, params=params, frame_id=3,
                latest_frame_id=99, latest_frame_age=STALE_AFTER + 600,
            )
            assert status == 200, kind
            assert plane.commands[-1]["frameId"] == 3

        # With no frame at all either — a session that has never published one.
        assert _submit(plane, kind="acquire_frame", params={}, frame_id=None,
                       latest_frame_id=None, latest_frame_age=None)[0] == 200

        # The exemption is staleness only: pen and kernel still gate them.
        plane.release("Cedric", "web")
        assert _submit(plane, kind="acquire_frame", params={})[0] == 409

    def test_capability_gate_and_unknown_kind(self):
        plane = _plane()
        plane.claim(**PEN)
        status, body = _submit(plane, kind="set_blank", params={"on": True})
        assert status == 409 and "beam_blank" in body["reason"]

        plane.set_capabilities({"beam_blank": True, "mag_read": False})
        assert _submit(plane, kind="set_blank", params={"on": True})[0] == 200

        status, body = _submit(plane, kind="wiggle_it")
        assert status == 409 and "unknown command kind" in body["reason"]

    def test_actor_is_the_pen_holder(self):
        plane = _plane()
        plane.claim(**PEN)
        _submit(plane)
        assert plane.commands[-1]["actor"] == {"holder": "Cedric", "kind": "web"}


class TestLifecycle:
    def test_queue_take_and_complete(self):
        plane = _plane()
        plane.claim(**PEN)
        _, body = _submit(plane)
        cmd_id = body["id"]
        assert plane.commands[-1]["status"] == "queued"

        rows = plane.take_queued()
        assert [r["id"] for r in rows] == [cmd_id]
        assert plane.commands[-1]["status"] == "executing"
        assert plane.take_queued() == []

        plane.complete(cmd_id, "done", ms=12.5)
        row = plane.commands[-1]
        assert (row["status"], row["ms"]) == ("done", 12.5)

        assert plane.complete(cmd_id, "sideways")[0] == 400
        assert plane.complete("cmd_999", "done") == (200, {
            "ok": False, "reason": "unknown command 'cmd_999'"})

    def test_ring_is_bounded(self):
        plane = _plane()
        plane.claim(**PEN)
        for _ in range(250):
            _submit(plane)
        assert len(plane.commands) == 200

    def test_kernel_attach_flips_on_silence(self):
        plane = _plane(kernel=False)
        plane.kernel_attached = False
        plane.note_kernel(now=100.0)
        assert plane.kernel_attached
        plane.expire_kernel(15.0, now=110.0)
        assert plane.kernel_attached
        plane.expire_kernel(15.0, now=130.0)
        assert not plane.kernel_attached
        assert plane.sent[-1] == {
            "type": "kernel", "attached": False, "kernel_id": None}


class TestBusyDeclaration:
    @staticmethod
    def _busy(plane, now=100.0, expected=60.0, command="eds_map"):
        plane.note_kernel(now=now)
        plane.set_busy(
            {"kind": "busy", "busy": True, "command": command,
             "cmd_id": "cmd_1", "expected_s": expected},
            now=now,
        )

    def test_a_busy_publisher_outlives_the_timeout_up_to_its_cap(self):
        plane = _plane()
        self._busy(plane, now=100.0, expected=60.0)

        plane.expire_kernel(15.0, now=140.0)
        assert plane.kernel_attached
        assert plane.busy_holds(now=140.0)

        leash = 60.0 * BUSY_EXPECTED_SLACK + BUSY_GRACE_MARGIN
        plane.expire_kernel(15.0, now=100.0 + leash - 1.0)
        assert plane.kernel_attached

        plane.expire_kernel(15.0, now=100.0 + leash + 1.0)
        assert not plane.kernel_attached

    def test_a_busy_declaration_from_a_dead_kernel_still_expires_at_the_cap(self):
        plane = _plane()
        self._busy(plane, now=100.0, expected=100_000.0)

        plane.expire_kernel(15.0, now=100.0 + MAX_BUSY_GRACE_ESTIMATED - 1.0)
        assert plane.kernel_attached

        plane.expire_kernel(15.0, now=100.0 + MAX_BUSY_GRACE_ESTIMATED + 1.0)
        assert not plane.kernel_attached
        assert plane.busy is None
        assert plane.sent[-1] == {
            "type": "kernel", "attached": False, "kernel_id": None}

    def test_a_declaration_with_no_estimate_gets_the_bare_margin(self):
        plane = _plane()
        self._busy(plane, now=100.0, expected=None, command="restore_bookmark")

        plane.expire_kernel(15.0, now=100.0 + BUSY_GRACE_MARGIN - 1.0)
        assert plane.kernel_attached
        plane.expire_kernel(15.0, now=100.0 + BUSY_GRACE_MARGIN + 1.0)
        assert not plane.kernel_attached

    def test_clearing_the_declaration_restores_the_plain_timeout(self):
        plane = _plane()
        self._busy(plane, now=100.0, expected=600.0)
        plane.set_busy({"kind": "busy", "busy": False}, now=101.0)

        assert plane.busy is None and not plane.busy_holds(now=101.0)
        plane.expire_kernel(15.0, now=130.0)
        assert not plane.kernel_attached

    def test_the_declaration_reaches_the_browser_and_is_taken_back(self):
        plane = _plane()
        self._busy(plane, now=100.0, expected=41.0)

        message = plane.sent[-1]
        assert message["type"] == "busy"
        assert message["busy"]["command"] == "eds_map"
        assert message["busy"]["cmd_id"] == "cmd_1"
        assert message["busy"]["expected_s"] == 41.0
        assert plane.snapshot()["busy"]["command"] == "eds_map"

        plane.set_busy({"kind": "busy", "busy": False}, now=101.0)
        assert plane.sent[-1] == {"type": "busy", "busy": None}

    def test_an_in_flight_command_is_not_lost_while_the_kernel_is_busy(self):
        plane = _plane()
        plane.claim(**PEN)
        _, body = _submit(plane)
        plane.take_queued()
        self._busy(plane, now=100.0, expected=120.0)

        for now in (110.0, 130.0, 180.0, 215.0):
            plane.expire_kernel(15.0, now=now)
        row = [r for r in plane.commands if r["id"] == body["id"]][0]
        assert row["status"] == "executing"
        assert row.get("reason") != KERNEL_LOST_REASON

        plane.expire_kernel(
            15.0,
            now=100.0 + 120.0 * BUSY_EXPECTED_SLACK + BUSY_GRACE_MARGIN + 1.0,
        )
        assert row["status"] == "error"
        assert row["reason"] == KERNEL_LOST_REASON

    def test_the_kernels_declaration_arrives_on_the_state_topic(self):
        pytest.importorskip("fastapi", reason="companion extra not installed")
        from nimbus.companion.server import _Hub, _handle

        hub = _Hub()
        _handle(hub, [b"state", json.dumps(
            {"kind": "busy", "busy": True, "command": "eds_map",
             "cmd_id": "cmd_1", "expected_s": 90.0}).encode()])

        assert hub.control.busy["command"] == "eds_map"
        assert hub.control.busy_holds()
        assert hub.last_state is None

        _handle(hub, [b"state", json.dumps(
            {"kind": "busy", "busy": False}).encode()])
        assert hub.control.busy is None and not hub.control.busy_holds()


# -- the HTTP surface -------------------------------------------------------


class TestRelayServer:
    @pytest.fixture(autouse=True)
    def _needs_fastapi(self):
        pytest.importorskip("fastapi", reason="companion extra not installed")

    @pytest.fixture()
    def client(self):
        from fastapi.testclient import TestClient

        from nimbus.companion.server import create_app

        app = create_app(
            frames_address=_free_address(),
            static_dir="/nonexistent-dir",
            publisher_timeout=15.0,
        )
        with TestClient(app) as client:
            client.app_ref = app  # type: ignore[attr-defined]
            yield client

    @staticmethod
    def _fake_frame(app, frame_id: int = 1, age: float = 0.0) -> None:
        """Park a frame in the hub without a publisher: command validation
        only ever looks at the id and the arrival time."""
        header = {
            "type": "frame", "frame_id": frame_id, "ts": time.time(),
            "dtype": "float32", "shape": [2, 2], "pixel_size_m": 1e-9,
            "unit": "m", "dwell_us": None, "mag_kx": None, "title": None,
            "info": None, "source": "test", "received_at": time.time() - age,
        }
        app.state.hub.last_frame = (header, np.zeros((2, 2), np.float32).tobytes())

    @staticmethod
    def _confirm_aborts(control) -> None:
        """Stand in for the relay: answer every abort_workflow the moment it
        is queued, so an /api/session/end request is not left waiting."""
        inner = control.broadcast

        def relay(message):
            inner(message)
            row = message.get("row") or {}
            if row.get("kind") == "abort_workflow" and row.get("status") == "queued":
                control.complete(row["id"], "done")

        control.broadcast = relay

    def test_pen_endpoints(self, client):
        assert client.post("/api/pen/claim", json=PEN).status_code == 200
        clash = client.post(
            "/api/pen/claim", json={"holder": "Ada", "kind": "web", "reason": "x"}
        )
        assert clash.status_code == 409
        assert clash.json()["heldBy"]["holder"] == "Cedric"

        seize = client.post(
            "/api/pen/break_glass",
            json={"holder": "Ada", "kind": "web", "reason": "drifting"},
        )
        assert seize.status_code == 200
        assert seize.json()["pen"]["holder"] == "Ada"

        assert client.post(
            "/api/pen/release", json={"holder": "Ada", "kind": "web"}
        ).status_code == 200
        assert client.get("/api/state").json()["pen"] is None

    def test_command_needs_pen_kernel_and_a_fresh_frame(self, client):
        app = client.app_ref
        body = {"kind": "move_stage_by", "params": {"dx_m": 1e-7}, "frame_id": 1}

        assert client.post("/api/command", json=body).json()["reason"] == "pen not held"
        client.post("/api/pen/claim", json=PEN)

        reason = client.post("/api/command", json=body).json()["reason"]
        assert reason.startswith("no kernel attached")

        # Any /api/kernel/* call attaches the relay.
        assert client.get("/api/kernel/commands").json() == {"commands": []}
        assert client.get("/api/state").json()["kernel"]["attached"] is True

        self._fake_frame(app, frame_id=4, age=STALE_AFTER + 5)
        assert "stale frame" in client.post(
            "/api/command", json={**body, "frame_id": 4}
        ).json()["reason"]

        self._fake_frame(app, frame_id=4, age=0.5)
        assert "stale frame" in client.post("/api/command", json=body).json()["reason"]

        ok = client.post("/api/command", json={**body, "frame_id": 4})
        assert ok.status_code == 200
        assert ok.json() == {"id": ok.json()["id"], "status": "queued"}

    def test_acquire_and_blank_are_exempt_from_the_stale_rule(self, client):
        app = client.app_ref
        client.post("/api/pen/claim", json=PEN)
        client.get("/api/kernel/commands")
        self._fake_frame(app, frame_id=4, age=STALE_AFTER + 60)

        acquired = client.post(
            "/api/command",
            json={"kind": "acquire_frame", "params": {}, "frame_id": 1},
        )
        assert acquired.status_code == 200

        # set_blank is exempt from staleness but not from the capability gate.
        blank = {"kind": "set_blank", "params": {"on": True}, "frame_id": 1}
        assert "beam_blank" in client.post("/api/command", json=blank).json()["reason"]
        app.state.hub.control.set_capabilities({"beam_blank": True})
        assert client.post("/api/command", json=blank).status_code == 200

        # A move against the same stale frame is still refused.
        assert client.post(
            "/api/command",
            json={"kind": "move_stage_by", "params": {"dx_m": 1e-7}, "frame_id": 4},
        ).status_code == 409

    def test_full_round_trip_is_visible_to_the_browser(self, client):
        app = client.app_ref
        client.post("/api/pen/claim", json=PEN)
        client.get("/api/kernel/commands")
        self._fake_frame(app, frame_id=9)

        with client.websocket_connect("/ws") as ws:
            _burst(ws)
            posted = client.post(
                "/api/command",
                json={"kind": "change_defocus", "params": {"delta_m": 5e-8},
                      "frame_id": 9},
            ).json()
            cmd_id = posted["id"]

            queued = _next(ws, "command")
            assert queued["row"]["status"] == "queued"
            assert queued["row"]["actor"] == {"holder": "Cedric", "kind": "web"}

            handed = client.get("/api/kernel/commands?wait=0.2").json()["commands"]
            assert [r["id"] for r in handed] == [cmd_id]
            assert handed[0]["params"] == {"delta_m": 5e-8}
            assert _next(ws, "command")["row"]["status"] == "executing"

            done = client.post(
                "/api/kernel/result", json={"id": cmd_id, "status": "done", "ms": 42.0}
            )
            assert done.status_code == 200
            final = _next(ws, "command")["row"]
            assert (final["status"], final["ms"]) == ("done", 42.0)

        # And a browser that connects afterwards is told the whole story.
        with client.websocket_connect("/ws") as ws2:
            burst = _burst(ws2, commands=1)
            rows = [m["row"] for m in burst if m["type"] == "command"]
            assert [r["id"] for r in rows] == [cmd_id]
            assert rows[0]["status"] == "done"
            assert {m["type"] for m in burst} >= {
                "hello", "publisher", "pen", "capabilities", "kernel", "dose"
            }
            pen = [m for m in burst if m["type"] == "pen"][0]["pen"]
            assert pen["holder"] == "Cedric"

    def test_long_poll_returns_early_when_a_command_arrives(self, client):
        # The poll has to be *in flight* for this to mean anything: a command
        # queued first would be handed over immediately by the first
        # take_queued() and the wakeup path would never run. So the GET goes on
        # its own thread, and the command is posted once it is parked.
        app = client.app_ref
        client.post("/api/pen/claim", json=PEN)
        client.get("/api/kernel/commands")
        self._fake_frame(app, frame_id=2)

        got: list[dict] = []
        started = threading.Event()

        def poller() -> None:
            started.set()
            got.append(client.get("/api/kernel/commands?wait=10").json())

        thread = threading.Thread(target=poller, daemon=True)
        t0 = time.monotonic()
        thread.start()
        started.wait(2.0)
        time.sleep(0.3)  # let the request reach the wait, not just the thread
        assert not got, "the poll returned before anything was queued"

        posted = client.post(
            "/api/command",
            json={"kind": "acquire_frame", "params": {}, "frame_id": 2},
        ).json()
        thread.join(5.0)
        elapsed = time.monotonic() - t0

        assert got, "the long poll never returned"
        assert [r["id"] for r in got[0]["commands"]] == [posted["id"]]
        assert elapsed < 8.0, "the poll waited out its budget instead of waking"

    def test_capabilities_and_dose_reach_the_browser(self, client):
        from nimbus.companion.server import _handle

        hub = client.app_ref.state.hub
        _handle(hub, [b"hello", json.dumps(
            {"source": "attend", "capabilities": {"beam_blank": True,
                                                  "mag_read": False}}).encode()])
        _handle(hub, [b"state", json.dumps(
            {"kind": "dose", "auto_stop_in_sec": 120.0, "beam_on": True}).encode()])

        state = client.get("/api/state").json()
        assert state["capabilities"] == {"beam_blank": True, "mag_read": False}
        assert state["dose"] == {"auto_stop_in_sec": 120.0, "beam_on": True}
        assert state["mode"] == "mirror"

        with client.websocket_connect("/ws") as ws:
            burst = _burst(ws)
            caps = [m for m in burst if m["type"] == "capabilities"][0]
            dose = [m for m in burst if m["type"] == "dose"][0]
            assert caps["capabilities"]["beam_blank"] is True
            assert dose["auto_stop_in_sec"] == 120.0 and dose["beam_on"] is True

        # A dose message must not evict the cached stage position.
        _handle(hub, [b"state", json.dumps(
            {"kind": "stage", "ts": 1.0,
             "stage": {"x": 1.0, "y": 0.0, "z": 0.0, "alpha": 0.0,
                       "beta": 0.0}}).encode()])
        _handle(hub, [b"state", json.dumps(
            {"kind": "dose", "auto_stop_in_sec": 1.0, "beam_on": True}).encode()])
        assert hub.last_state["kind"] == "stage"

    def test_session_endpoints(self, client):
        app = client.app_ref
        client.post("/api/pen/claim", json=PEN)
        client.get("/api/kernel/commands")
        app.state.hub.control.set_capabilities({"beam_blank": True})

        bad = client.post("/api/session/sample_id", json={"sample_id": "nope"})
        assert bad.status_code == 409
        assert bad.json()["error"] == "sample id rejected"

        ok = client.post("/api/session/sample_id", json={"sample_id": ARCHIVE_SAMPLE})
        assert ok.status_code == 200
        state = client.get("/api/state").json()
        assert state["sample_id"] == ARCHIVE_SAMPLE
        assert "disk" in state

        paused = client.post("/api/session/pause", json={})
        assert paused.status_code == 200
        assert [s["kind"] for s in paused.json()["steps"]] == ["set_live", "set_blank"]
        handed = [
            client.get("/api/kernel/commands").json()["commands"] for _ in (0, 1)
        ]
        assert [r["kind"] for rows in handed for r in rows] == [
            "set_live", "set_blank",
        ]

        self._confirm_aborts(app.state.hub.control)
        ended = client.post("/api/session/end", json={})
        assert ended.status_code == 200
        assert [s["kind"] for s in ended.json()["steps"]] == ["abort_workflow"]
        after = client.get("/api/state").json()
        assert after["sample_id"] is None and after["pen"] is None

    def test_a_run_command_inherits_the_session_sample_id(self, client):
        app = client.app_ref
        client.post("/api/pen/claim", json=PEN)
        client.get("/api/kernel/commands")
        self._fake_frame(app, frame_id=3)
        client.post("/api/session/sample_id", json={"sample_id": ARCHIVE_SAMPLE})
        client.post(
            "/api/command",
            json={"kind": "acquire_frame", "params": {}, "frame_id": 3},
        )

        handed = client.get("/api/kernel/commands").json()["commands"]
        assert handed[0]["params"] == {"sample_id": ARCHIVE_SAMPLE}

    def test_api_routes_survive_a_mounted_web_app(self, tmp_path):
        from fastapi.testclient import TestClient

        from nimbus.companion.server import create_app

        (tmp_path / "index.html").write_text("<html>app</html>")
        app = create_app(frames_address=_free_address(), static_dir=str(tmp_path))
        with TestClient(app) as client:
            assert "app" in client.get("/").text
            assert client.get("/api/state").json()["pen"] is None


# hello, publisher, pen, capabilities, kernel, dose, live, busy, sample, disk,
# bookmarks — always, in that order.
BURST_TEXT_MESSAGES = 11


def _burst(ws, commands: int = 0) -> list[dict]:
    """Read the initial burst's text messages (the cached frame, if any,
    arrives as bytes and is skipped)."""
    out: list[dict] = []
    while len(out) < BURST_TEXT_MESSAGES + commands:
        message = ws.receive()
        if message.get("bytes"):
            continue
        out.append(json.loads(message["text"]))
    return out


def _next_any(ws, tries: int = 20) -> dict:
    """The next text message, skipping the cached binary frame."""
    for _ in range(tries):
        message = ws.receive()
        if message.get("bytes"):
            continue
        return json.loads(message["text"])
    raise AssertionError("no text message arrived")


def _next(ws, kind: str, tries: int = 20) -> dict:
    for _ in range(tries):
        message = ws.receive()
        if message.get("bytes"):
            continue
        payload = json.loads(message["text"])
        if payload["type"] == kind:
            return payload
    raise AssertionError(f"no {kind!r} message arrived")


# -- attend() ---------------------------------------------------------------


class StubRelay:
    """The HTTP layer, without HTTP: hands out scripted batches and records
    every result reported back."""

    def __init__(self, batches: list[list[dict]] | None = None) -> None:
        self.batches = list(batches or [])
        self.results: list[tuple[str, str, str | None]] = []
        self.polls = 0

    def poll(self, wait: float = 0.0) -> list[dict]:
        self.polls += 1
        return self.batches.pop(0) if self.batches else []

    def report(self, cmd_id, status, ms=None, reason=None) -> None:
        assert ms is None or ms >= 0.0
        self.results.append((cmd_id, status, reason))


BUSY_MESSAGE = (
    "LockError: instrument is in use by 'tara@analysis-pc:1234:ab12ef' (tara). "
    "This request was refused so it cannot interleave with their run."
)
BUSY_REASON = "instrument held by tara@analysis-pc:1234:ab12ef"


class StubScope:
    """Minimal microscope: records calls, can be told to raise on one.

    ``blank=False`` / ``mag=False`` shadow the method with ``None`` — that is
    what a client talking to a server without the NIMB-10 routes looks like to
    the capability probe, which asks whether the attribute is *callable*.
    """

    def __init__(self, *, blank: bool = True, mag: bool = True,
                 raises_on: str | None = None, busy_on: str | None = None,
                 delay: float = 0.05) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.raises_on = raises_on
        self.busy_on = busy_on
        self.delay = delay
        self.frames = 0
        if not blank:
            self.set_beam_blanked = None
        if not mag:
            self.get_stem_magnification = None

    def _record(self, name: str, **kw) -> None:
        self.calls.append((name, kw))
        if self.raises_on == name:
            raise RuntimeError("themis_server rejected the move")
        if self.busy_on == name:
            raise InstrumentBusyError(BUSY_MESSAGE)

    def acquire_haadf(self, dwell, shape, offset=(0.0, 0.0), park_beam_at=None):
        self._record("acquire_haadf", dwell=dwell, shape=shape, offset=offset)
        self.frames += 1
        time.sleep(self.delay)  # a frame takes time; the loop is not a spin
        return HAADFFrame(
            image=np.zeros(shape, dtype=np.float32), pixel_size_m=1e-9, unit="m"
        )

    def acquire_eds(self, beam_position, dwell, dispersion_index=None,
                    spot_size=None):
        self._record("acquire_eds", beam_position=beam_position, dwell=dwell,
                     dispersion_index=dispersion_index, spot_size=spot_size)
        return EDSSpectrum(
            counts=np.arange(8, dtype=np.float32),
            dispersion_ev=10.0,
            offset_ev=-5.0,
        )

    def get_stage_position(self) -> StagePosition:
        return StagePosition(0.0, 0.0, 0.0, 0.0, 0.0)

    def move_stage_by(self, dx=0.0, dy=0.0, dz=0.0, da=0.0, db=0.0, speed=None):
        self._record("move_stage_by", dx=dx, dy=dy, dz=dz)

    def change_defocus(self, df_m):
        self._record("change_defocus", df_m=df_m)

    def add_beam_shift(self, dx, dy):
        self._record("add_beam_shift", dx=dx, dy=dy)

    def set_beam_blanked(self, blanked):
        self._record("set_beam_blanked", on=blanked)

    def get_stem_magnification(self):
        self._record("get_stem_magnification")
        return 160000.0

    def set_stem_magnification(self, mag):
        self._record("set_stem_magnification", mag=mag)
        return float(mag)


# isinstance against a runtime-checkable Protocol consults the CLASS, so
# StubScope's instance-shadowing idiom (self.acquire_eds = None) cannot
# disprove EDSSpectrometer — a subclass with the attribute nulled can.
class NoEDSScope(StubScope):
    acquire_eds = None


def _cmd(n: int, kind: str, **params) -> dict:
    return {"id": f"cmd_{n}", "kind": kind, "params": params, "status": "executing"}


def _row(n: int, kind: str, client_ref: str | None = None, **params) -> dict:
    """A command row as the browser's would arrive: with its correlation id."""
    row = _cmd(n, kind, **params)
    if client_ref is not None:
        row["clientRef"] = client_ref
    return row


class TestAttend:
    def test_hello_announces_the_probed_capabilities(self, monkeypatch):
        # hello leaves the socket before any subscriber can have handshaked,
        # so assert on what was sent rather than on what a SUB receives.
        sent: list[list[bytes]] = []
        monkeypatch.setattr(
            CompanionView, "_send", lambda self, parts: sent.append(parts)
        )
        CompanionView(
            VOID_ADDRESS, source="caps",
            capabilities={"beam_blank": True, "mag_read": 0},
        )
        info = json.loads(sent[0][1])
        assert info["capabilities"] == {"beam_blank": True, "mag_read": False}
        # Unchanged for a publisher that does not advertise any.
        sent.clear()
        CompanionView(VOID_ADDRESS, source="plain")
        assert "capabilities" not in json.loads(sent[0][1])

    def test_probe_capabilities_reflects_the_client(self):
        assert probe_capabilities(StubScope()) == {
            "beam_blank": True, "mag_read": True,
            "eds_point": True, "eds_map": True, "eds_map_bands": False,
            "tilt_series": True,
            "detect_blobs": analysis_available(), "point_study": True,
            "roi_study": True}
        assert probe_capabilities(
            NoEDSScope(blank=False, mag=False)
        ) == {
            "beam_blank": False, "mag_read": False,
            "eds_point": False, "eds_map": False, "eds_map_bands": False,
            "tilt_series": True,
            "detect_blobs": analysis_available(), "point_study": False,
            "roi_study": False}

    def test_commands_execute_in_order_and_are_reported(self):
        scope = StubScope()
        relay = StubRelay([[
            _cmd(1, "move_stage_by", dx_m=1e-7, dy_m=-2e-7),
            _cmd(2, "change_defocus", delta_m=5e-8),
            _cmd(3, "add_beam_shift", dx_m=1e-9, dy_m=0.0),
            _cmd(4, "acquire_frame"),
            _cmd(5, "set_blank", on=True),
        ]])
        attend(scope, address=_free_address(), relay=relay, shape=(8, 8),
               max_seconds=0.25, poll_wait=0.0, publish_stage=False)

        names = [name for name, _ in scope.calls
                 if name != "get_stem_magnification"]
        assert names[:1] == ["acquire_haadf"]  # the loop's own frame first
        assert [n for n in names if n != "acquire_haadf"] == [
            # acquire_frame blanks the beam behind itself, then cmd 5 blanks
            # again on the operator's own say-so.
            "move_stage_by", "change_defocus", "add_beam_shift",
            "set_beam_blanked", "set_beam_blanked",
        ]
        assert [r[1] for r in relay.results] == ["done"] * 5
        # The loop's own frames plus the one the command asked for.
        assert scope.frames >= 2

    def test_a_raising_microscope_call_is_an_error_row_not_a_crash(self):
        scope = StubScope(raises_on="move_stage_by")
        relay = StubRelay([[
            _cmd(1, "move_stage_by", dx_m=1e-7),
            _cmd(2, "change_defocus", delta_m=1e-8),
        ]])
        attend(scope, address=_free_address(), relay=relay, shape=(8, 8),
               max_seconds=0.25, poll_wait=0.0, publish_stage=False)

        assert relay.results[0][0] == "cmd_1"
        assert relay.results[0][1] == "error"
        assert "themis_server rejected" in relay.results[0][2]
        # The loop carried on to the next command in the same batch.
        assert relay.results[1] == ("cmd_2", "done", None)

    def test_uncapable_and_unknown_commands_are_rejected_locally(self):
        scope = StubScope(blank=False)
        relay = StubRelay([[
            _cmd(1, "set_blank", on=True),
            _cmd(2, "restore_bookmark", bookmark_id="b1"),
            _cmd(3, "teleport"),
        ]])
        attend(scope, address=_free_address(), relay=relay, shape=(8, 8),
               max_seconds=0.25, poll_wait=0.0, publish_stage=False)
        assert [r[1] for r in relay.results] == ["rejected"] * 3
        assert "beam blanker" in relay.results[0][2]

    def test_max_seconds_stops_the_loop(self):
        scope = StubScope()
        relay = StubRelay()
        t0 = time.monotonic()
        attend(scope, address=_free_address(), relay=relay, shape=(8, 8),
               max_seconds=0.3, poll_wait=0.0, publish_stage=False)
        elapsed = time.monotonic() - t0
        assert 0.2 < elapsed < 5.0
        assert scope.frames > 1
        assert relay.polls == scope.frames

    def test_dose_and_capabilities_go_out_on_the_wire(self):
        # A SUB socket only forwards its subscription while the application is
        # calling into it, so the reader has to run *during* the loop (same
        # slow-joiner dance as test_companion.py's mirror test). The thread
        # touches only the SUB socket; the microscope stays on the main thread.
        ctx = zmq.Context.instance()
        sub = ctx.socket(zmq.SUB)
        sub.setsockopt(zmq.SUBSCRIBE, b"")
        port = sub.bind_to_random_port("tcp://127.0.0.1")
        sub.setsockopt(zmq.RCVTIMEO, 50)
        received: list[list[bytes]] = []

        def reader() -> None:
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                try:
                    received.append(sub.recv_multipart())
                except zmq.Again:
                    continue

        t = threading.Thread(target=reader, daemon=True)
        t.start()
        try:
            attend(StubScope(), address=f"tcp://127.0.0.1:{port}", relay=StubRelay(),
                   shape=(8, 8), max_seconds=1.0, poll_wait=0.0, publish_stage=False)
            t.join()
        finally:
            sub.close(linger=0)

        hello = [json.loads(m[1]) for m in received if m[0] == b"hello"]
        doses = [
            json.loads(m[1]) for m in received
            if m[0] == b"state" and json.loads(m[1]).get("kind") == "dose"
        ]
        mags = [json.loads(m[1])["mag_kx"] for m in received if m[0] == b"frame"]

        assert doses, "no dose state was published"
        assert doses[0]["beam_on"] is True
        assert 0.0 < doses[0]["auto_stop_in_sec"] <= 1.0
        assert doses[-1]["beam_on"] is False
        assert doses[-1]["auto_stop_in_sec"] is None
        # 160000x readback lands on the wire as kilo-x.
        assert mags and mags[-1] == pytest.approx(160.0)
        # hello is sent before any subscriber can have handshaked, so it may or
        # may not be seen; when it is, it carries the probed capabilities.
        for info in hello:
            assert info["capabilities"] == {"beam_blank": True, "mag_read": True}

    def test_a_dead_companion_is_survivable(self):
        # Nothing is listening on either port: the loop must still run.
        relay = KernelRelay(DEAD_KERNEL_URL, timeout=0.2)
        scope = StubScope()
        attend(scope, address=VOID_ADDRESS, relay=relay, shape=(8, 8),
               max_seconds=0.3, poll_wait=0.0, publish_stage=False)
        assert scope.frames > 0
        assert relay.failures > 0
        assert relay.poll() == []
        relay.report("cmd_1", "done", ms=1.0)  # silent

    def test_keyboard_interrupt_propagates(self):
        class Impatient(StubRelay):
            def poll(self, wait: float = 0.0):
                raise KeyboardInterrupt

        with pytest.raises(KeyboardInterrupt):
            attend(StubScope(), address=_free_address(), relay=Impatient(),
                   shape=(8, 8), poll_wait=0.0, publish_stage=False)


# -- hardening: sessions, identity, limits ----------------------------------
#
# Everything below was written against a review of the first cut. The threat
# model is unchanged and deliberate — one operator, one workstation, reached
# over a port forward — so none of this is authentication. It is the smaller
# set of properties that still have to hold under that model: two tabs cannot
# inherit each other's pen, two kernels cannot both drive the scope, a command
# is never executed on coerced numbers, and nothing unbounded is stored.


def _park_frame(app, frame_id: int = 1, age: float = 0.0) -> None:
    """A frame in the hub without a publisher, at a chosen age."""
    header = {
        "type": "frame", "frame_id": frame_id, "ts": time.time(),
        "dtype": "float32", "shape": [2, 2], "pixel_size_m": 1e-9,
        "unit": "m", "dwell_us": None, "mag_kx": None, "title": None,
        "info": None, "source": "test", "received_at": time.time() - age,
    }
    app.state.hub.last_frame = (header, np.zeros((2, 2), np.float32).tobytes())
    app.state.hub.last_frame_mono = time.monotonic() - age


class TestSessionBoundPen:
    def test_session_binds_the_pen_and_rev_only_ever_climbs(self):
        plane = _plane()
        status, body = plane.claim("Cedric", "web", "aligning", session="tab-a")
        assert status == 200
        assert body["pen"]["session"] == "tab-a"
        first_rev = body["pen"]["rev"]
        assert first_rev == body["rev"] == 1

        # Same name, same kind, different tab: not the holder.
        status, body = plane.claim("Cedric", "web", "me too", session="tab-b")
        assert status == 409 and body["heldBy"]["session"] == "tab-a"
        # And it cannot release someone else's pen either.
        plane.release("Cedric", "web", session="tab-b")
        assert plane.pen is not None

        # The owning tab re-claims idempotently, without burning a revision.
        status, body = plane.claim("Cedric", "web", "aligning", session="tab-a")
        assert status == 200 and body["pen"]["rev"] == first_rev

        plane.release("Cedric", "web", session="tab-a")
        assert plane.pen is None
        # Release is a transition too — the browser has no pen object to read a
        # revision from, so it rides in the envelope.
        assert plane.sent[-1] == {"type": "pen", "pen": None, "rev": first_rev + 1}
        assert plane.pen_rev == first_rev + 1

        plane.claim("Ada", "web", "mine now", session="tab-b")
        assert plane.pen_rev == first_rev + 2
        plane.break_glass("Cedric", "web", "taking it back", session="tab-a")
        assert plane.pen_rev == first_rev + 3
        revs = [m["rev"] for m in plane.sent if m["type"] == "pen"]
        assert revs == sorted(revs) and len(set(revs)) == len(revs)

    def test_a_command_from_another_session_is_refused(self):
        plane = _plane()
        plane.claim("Cedric", "web", "aligning", session="tab-a")
        status, body = _submit(plane, session="tab-b")
        assert status == 409
        assert body["reason"] == "pen held from another session"
        assert not plane.queue

        # No session at all is no better: binding means the name stops being
        # enough on its own.
        assert _submit(plane)[0] == 409
        assert _submit(plane, session="tab-a")[0] == 200

    def test_an_unbound_pen_still_accepts_any_session(self):
        # The notebook and agent clients do not carry one; a pen claimed
        # without a session must not lock them out.
        plane = _plane()
        plane.claim(**PEN)
        assert _submit(plane)[0] == 200
        assert _submit(plane, session="anything")[0] == 200

    def test_break_glass_refuses_when_the_holder_moved_under_you(self):
        plane = _plane()
        plane.claim("Cedric", "web", "aligning")
        status, body = plane.break_glass(
            "Ada", "web", "drifting", expected_holder="Someone Else"
        )
        assert status == 409
        assert body["error"] == "holder changed"
        assert plane.pen["holder"] == "Cedric"  # untouched

        status, body = plane.break_glass(
            "Ada", "web", "drifting", expected_holder="Cedric"
        )
        assert status == 200 and plane.pen["holder"] == "Ada"

        # Naming a holder when the pen is free is also a mismatch.
        plane.release("Ada", "web")
        assert plane.break_glass("Ada", "web", "x", expected_holder="Cedric")[0] == 409
        # And with no expectation stated it always succeeds, as before.
        assert plane.break_glass("Ada", "web", "x")[0] == 200


class TestClientRef:
    def test_client_ref_is_stored_and_echoed_on_every_transition(self):
        plane = _plane()
        plane.claim(**PEN)
        _, body = _submit(plane, client_ref="click-17")
        cmd_id = body["id"]
        assert plane.commands[-1]["clientRef"] == "click-17"

        # The ring stores rows by reference, so snapshot each broadcast as it
        # happens rather than reading the same mutated row three times.
        seen: list[dict] = []
        plane.broadcast = lambda m: seen.append(json.loads(json.dumps(m)))
        plane.take_queued()
        plane.complete(cmd_id, "done", ms=3.0)
        rows = [m["row"] for m in seen if m["type"] == "command"]
        assert [r["status"] for r in rows] == ["executing", "done"]
        assert all(r["clientRef"] == "click-17" for r in rows)

    def test_a_rejected_command_carries_it_too(self):
        # The rejection is exactly the case an optimistic UI has to reconcile.
        plane = _plane()
        status, _ = _submit(plane, client_ref="click-18")
        assert status == 409
        assert plane.commands[-1]["clientRef"] == "click-18"

    def test_it_is_bounded(self):
        plane = _plane()
        plane.claim(**PEN)
        _submit(plane, client_ref="x" * 500)
        assert len(plane.commands[-1]["clientRef"]) == 64


class TestStrictParameters:
    @pytest.mark.parametrize(
        "kind,params,expect",
        [
            ("move_stage_by", {"dx_m": "1e-7"}, "dx_m"),
            ("move_stage_by", {"dx_m": True}, "dx_m"),
            ("move_stage_by", {"dx_m": float("nan")}, "dx_m"),
            ("move_stage_by", {"dy_m": float("inf")}, "dy_m"),
            ("move_stage_by", {}, "one of"),
            ("move_stage_z", {}, "dz_m is required"),
            ("change_defocus", {"delta_m": None}, "delta_m"),
            ("add_beam_shift", {"dx_m": 1e-9}, "dy_m is required"),
            ("set_blank", {}, "on is required"),
            ("set_blank", {"on": 1}, "on must be true or false"),
            ("set_blank", {"on": "true"}, "on must be true or false"),
        ],
    )
    def test_bad_parameters_name_the_field(self, kind, params, expect):
        bad = validate_params(kind, params)
        assert bad is not None and expect in bad

    @pytest.mark.parametrize(
        "kind,params",
        [
            ("move_stage_by", {"dx_m": 1e-7, "dy_m": 0, "dz_m": -1}),
            ("move_stage_z", {"dz_m": 1e-6}),
            ("change_defocus", {"delta_m": 5e-8}),
            ("add_beam_shift", {"dx_m": 0.0, "dy_m": 1e-9}),
            ("acquire_frame", {}),
            ("set_blank", {"on": False}),
        ],
    )
    def test_good_parameters_pass(self, kind, params):
        assert validate_params(kind, params) is None

    def test_the_companion_rejects_them_at_intake(self):
        plane = _plane()
        plane.claim(**PEN)
        status, body = _submit(plane, params={"dx_m": "a lot"})
        assert status == 409
        assert "invalid parameters" in body["reason"] and "dx_m" in body["reason"]
        assert not plane.queue

    def test_the_kernel_rejects_them_again_before_touching_the_scope(self):
        # Both layers, on purpose: the companion is a separate process on a
        # separate release schedule, and this is the last checkpoint before a
        # number reaches the stage.
        scope = StubScope()
        relay = StubRelay([[
            _cmd(1, "move_stage_by", dx_m="1e-7"),
            _cmd(2, "set_blank", on="yes"),
            _cmd(3, "change_defocus"),
        ]])
        attend(scope, address=_free_address(), relay=relay, shape=(8, 8),
               max_seconds=0.25, poll_wait=0.0, publish_stage=False)

        assert [r[1] for r in relay.results] == ["rejected"] * 3
        assert "dx_m" in relay.results[0][2]
        assert "on" in relay.results[1][2]
        assert "delta_m" in relay.results[2][2]
        # Nothing was executed on a coerced default.
        assert [name for name, _ in scope.calls if name.startswith("move")] == []
        assert [name for name, _ in scope.calls if name == "set_beam_blanked"] == []


class TestKernelIdentity:
    def test_a_newer_loop_displaces_the_old_one(self):
        plane = _plane(kernel=False)
        plane.kernel_attached = False
        assert plane.note_kernel("k1") is False
        assert plane.kernel_id == "k1"
        assert plane.note_kernel("k1") is False

        assert plane.note_kernel("k2") is False  # the newcomer takes the relay
        assert plane.kernel_id == "k2"
        # …and the loop it replaced is told, every time it asks.
        assert plane.note_kernel("k1") is True
        assert plane.note_kernel("k1") is True
        assert plane.kernel_id == "k2"

    def test_an_in_flight_result_survives_displacement(self):
        plane = _plane()
        plane.claim(**PEN)
        _, body = _submit(plane)
        cmd_id = body["id"]
        plane.note_kernel("k1")
        rows = plane.take_queued("k1")
        assert [r["id"] for r in rows] == [cmd_id]

        # k2 arrives mid-move. The row it did not take is not its business…
        plane.note_kernel("k2")
        assert plane.complete(cmd_id, "done", ms=5.0, kernel_id="k2")[0] == 200

        # …but k1, which actually did the move, still gets to say how it ended.
        _, body = _submit(plane)
        second = body["id"]
        plane.take_queued("k1")
        assert plane.complete(second, "done", ms=7.0, kernel_id="k1")[0] == 200
        assert plane.commands[-1]["status"] == "done"

        # A result from a kernel that never took the command and does not hold
        # the relay is refused outright.
        _, body = _submit(plane)
        third = body["id"]
        plane.take_queued("k2")
        status, payload = plane.complete(third, "done", kernel_id="k1")
        assert status == 409 and payload["displaced"] is True

    def test_displacement_terminates_the_old_loop_s_executing_commands(self):
        plane = _plane()
        plane.claim(**PEN)
        _, body = _submit(plane)
        cmd_id = body["id"]
        plane.note_kernel("k1")
        plane.take_queued("k1")
        assert plane.commands[-1]["status"] == "executing"

        plane.note_kernel("k2")
        row = plane.commands[-1]
        assert row["status"] == "error"
        assert row["reason"] == KERNEL_LOST_REASON
        # The browser is told about the row, and about the new relay.
        assert any(
            m["type"] == "command" and m["row"]["id"] == cmd_id for m in plane.sent
        )
        assert plane.sent[-1] == {
            "type": "kernel", "attached": True, "kernel_id": "k2"}

    def test_a_silent_kernel_terminates_them_too(self):
        plane = _plane()
        plane.claim(**PEN)
        _submit(plane)
        plane.note_kernel("k1", now=100.0)
        plane.take_queued("k1")

        plane.expire_kernel(15.0, now=200.0)
        assert not plane.kernel_attached
        row = plane.commands[-1]
        assert (row["status"], row["reason"]) == ("error", KERNEL_LOST_REASON)

    def test_anonymous_callers_are_never_displaced(self):
        # An older kernel build, or a curl at the endpoint while debugging.
        plane = _plane(kernel=False)
        plane.kernel_attached = False
        assert plane.note_kernel() is False
        assert plane.note_kernel(None) is False
        assert plane.kernel_id is None
        assert plane.kernel_attached


class TestPublisherIdentity:
    def test_a_dead_publisher_cannot_blank_the_live_one(self):
        pytest.importorskip("fastapi", reason="companion extra not installed")
        from nimbus.companion.server import _Hub, _handle

        hub = _Hub()
        _handle(hub, [b"hello", json.dumps(
            {"source": "old", "publisher_id": "p1",
             "capabilities": {"beam_blank": True}}).encode()])
        _handle(hub, [b"hello", json.dumps(
            {"source": "new", "publisher_id": "p2"}).encode()])
        assert hub.publisher_source == "new"

        # p1's goodbye, arriving late, must not take p2's badge down.
        _handle(hub, [b"bye", json.dumps({"publisher_id": "p1"}).encode()])
        assert hub.publisher_status == "connected"
        # Nor may its stale dose state overwrite the running guardrail…
        _handle(hub, [b"state", json.dumps(
            {"kind": "dose", "publisher_id": "p2", "auto_stop_in_sec": 90.0,
             "beam_on": True}).encode()])
        _handle(hub, [b"state", json.dumps(
            {"kind": "dose", "publisher_id": "p1", "auto_stop_in_sec": None,
             "beam_on": False}).encode()])
        assert hub.control.dose == {"auto_stop_in_sec": 90.0, "beam_on": True}
        # …or its capabilities.
        _handle(hub, [b"state", json.dumps(
            {"kind": "capabilities", "publisher_id": "p1",
             "capabilities": {"beam_blank": False}}).encode()])
        assert hub.control.capabilities == {"beam_blank": True}

        # The current publisher, of course, is believed.
        _handle(hub, [b"state", json.dumps(
            {"kind": "capabilities", "publisher_id": "p2",
             "capabilities": {"beam_blank": False, "mag_read": False}}).encode()])
        assert hub.control.capabilities == {"beam_blank": False, "mag_read": False}
        _handle(hub, [b"bye", json.dumps({"publisher_id": "p2"}).encode()])
        assert hub.publisher_status == "disconnected"

    def test_a_publisher_without_an_id_is_still_believed(self):
        pytest.importorskip("fastapi", reason="companion extra not installed")
        # An older kernel build is not an attacker.
        from nimbus.companion.server import _Hub, _handle

        hub = _Hub()
        _handle(hub, [b"hello", json.dumps({"source": "legacy"}).encode()])
        assert hub.publisher_status == "connected"
        _handle(hub, [b"bye", json.dumps({"source": "legacy"}).encode()])
        assert hub.publisher_status == "disconnected"

    def test_the_publisher_stamps_its_id_on_hello_bye_and_state(self, monkeypatch):
        sent: list[list[bytes]] = []
        monkeypatch.setattr(
            CompanionView, "_send", lambda self, parts: sent.append(parts)
        )
        view = CompanionView(VOID_ADDRESS, source="ids")
        view.publish_state("dose", auto_stop_in_sec=1.0, beam_on=True)
        view.publish_capabilities({"beam_blank": True})
        view.publish_stage({"x": 0.0, "y": 0.0, "z": 0.0, "alpha": 0.0, "beta": 0.0})
        # close() sends bye through the socket directly, not through _send.
        ids = {json.loads(parts[1])["publisher_id"] for parts in sent}
        assert ids == {view.publisher_id}
        assert len(view.publisher_id) > 16


class TestKernelToken:
    """Who may act as the kernel.

    Not authentication — there are no accounts here, by design — but the relay
    endpoints are the one surface where an unauthenticated caller does real
    damage: it can be handed the operator's queued commands and report them
    done while the microscope never hears about them. Loopback callers pass
    freely so the notebook stays zero-config; anything off-box has to present
    the token the companion printed.
    """

    @pytest.fixture(autouse=True)
    def _needs_fastapi(self):
        pytest.importorskip("fastapi", reason="companion extra not installed")

    @staticmethod
    def _app(token="s3cret"):
        from nimbus.companion.server import create_app

        return create_app(
            frames_address=_free_address(),
            static_dir="/nonexistent-dir",
            kernel_token=token,
        )

    def test_loopback_needs_no_token_and_the_lan_does(self):
        from fastapi.testclient import TestClient

        app = self._app()
        with TestClient(app, client=("127.0.0.1", 5555)) as local:
            assert local.get("/api/kernel/commands").status_code == 200
        with TestClient(app, client=("192.168.1.44", 5555)) as lan:
            denied = lan.get("/api/kernel/commands")
            assert denied.status_code == 403
            assert "token" in denied.json()["reason"]
            assert lan.post(
                "/api/kernel/result", json={"id": "cmd_1", "status": "done"}
            ).status_code == 403
            # With the token, the same caller is the kernel.
            ok = lan.get(
                "/api/kernel/commands", headers={"X-Kernel-Token": "s3cret"}
            )
            assert ok.status_code == 200
            # A wrong one is refused wherever it comes from.
            assert lan.get(
                "/api/kernel/commands", headers={"X-Kernel-Token": "guess"}
            ).status_code == 403
        with TestClient(app, client=("127.0.0.1", 5555)) as local:
            assert local.get(
                "/api/kernel/commands", headers={"X-Kernel-Token": "guess"}
            ).status_code == 403

    def test_no_token_configured_means_no_check(self):
        from fastapi.testclient import TestClient

        with TestClient(self._app(token=None), client=("10.0.0.9", 1)) as client:
            assert client.get("/api/kernel/commands").status_code == 200

    def test_the_loopback_predicate(self):
        from nimbus.companion.tokens import is_loopback

        assert is_loopback("127.0.0.1")
        assert is_loopback("::1")
        assert is_loopback("::ffff:127.0.0.1")
        assert is_loopback("LOCALHOST")
        assert not is_loopback("192.168.1.44")
        assert not is_loopback("testclient")
        assert not is_loopback(None)
        assert not is_loopback("")

    def test_the_token_file_round_trips_at_0600(self, tmp_path, monkeypatch):
        import os

        from nimbus.companion.tokens import (
            TOKEN_FILE_ENV,
            generate_kernel_token,
            kernel_token_path,
            read_kernel_token,
            write_kernel_token,
        )

        target = tmp_path / "companion-kernel-token"
        monkeypatch.setenv(TOKEN_FILE_ENV, str(target))
        assert kernel_token_path() == target
        assert read_kernel_token() is None  # nothing written yet

        token = generate_kernel_token()
        assert write_kernel_token(token) == target
        assert read_kernel_token() == token
        assert os.stat(target).st_mode & 0o777 == 0o600

    def test_attend_reads_the_token_file_by_itself(self, tmp_path, monkeypatch):
        """Zero-config on the workstation: the companion writes the token, the
        loop picks it up without the operator typing anything."""
        import sys

        from nimbus.companion.attend import KernelRelay
        from nimbus.companion.tokens import TOKEN_FILE_ENV, write_kernel_token

        monkeypatch.setenv(TOKEN_FILE_ENV, str(tmp_path / "token"))
        write_kernel_token("from-the-file")

        # The relay does not go looking on its own — attend() hands it over.
        assert KernelRelay(DEAD_KERNEL_URL).token is None

        # ``nimbus.companion.attend`` the attribute is the *function*: the
        # package re-exports it. Reach the module through sys.modules.
        module = sys.modules["nimbus.companion.attend"]
        seen: list = []
        real = module.KernelRelay

        def spy(*args, **kwargs):
            made = real(*args, **kwargs)
            seen.append(made)
            return made

        monkeypatch.setattr(module, "KernelRelay", spy)
        # Nothing is listening on that URL, which is the point: the loop survives
        # that, and the token and identity are what we are asserting.
        attend(StubScope(), address=_free_address(), http=DEAD_KERNEL_URL,
               shape=(8, 8), max_seconds=0.05, poll_wait=0.0, publish_stage=False)
        assert seen and seen[0].token == "from-the-file"
        assert len(seen[0].kernel_id) > 16

        # An explicit token wins over the file, for a notebook on another host.
        seen.clear()
        attend(StubScope(), address=_free_address(), http=DEAD_KERNEL_URL,
               shape=(8, 8), max_seconds=0.05, poll_wait=0.0, publish_stage=False,
               token="typed-by-hand")
        assert seen[0].token == "typed-by-hand"


class TestResourceCaps:
    @pytest.fixture(autouse=True)
    def _needs_fastapi(self):
        pytest.importorskip("fastapi", reason="companion extra not installed")

    def test_over_the_client_limit_is_refused_with_a_reason(self):
        from fastapi.testclient import TestClient

        from nimbus.companion.server import create_app

        app = create_app(
            frames_address=_free_address(),
            static_dir="/nonexistent-dir",
            max_clients=2,
        )
        with TestClient(app) as client:
            with client.websocket_connect("/ws") as a, \
                 client.websocket_connect("/ws") as b:
                assert a.receive_json()["type"] == "hello"
                assert b.receive_json()["type"] == "hello"
                with client.websocket_connect("/ws") as third:
                    refused = third.receive_json()
                    assert refused["type"] == "error"
                    assert refused["error"] == "too many clients"
                    assert "--max-clients" in refused["reason"]

    def test_stored_strings_are_bounded(self):
        plane = _plane()
        plane.claim(**PEN)
        _submit(plane, params={"dx_m": 1e-7, "note": "n" * 10_000})
        row = plane.commands[-1]
        assert len(row["params"]["note"]) == 2048

        # A params object with a silly number of keys is refused outright.
        status, body = _submit(plane, params={f"k{i}": 1.0 for i in range(50)})
        assert status == 409 and "at most" in body["reason"]

        plane.take_queued()
        plane.complete("cmd_1", "error", reason="e" * 10_000)
        assert len(plane.commands[0]["reason"]) <= 2048


class TestBurstCatchUp:
    @pytest.fixture(autouse=True)
    def _needs_fastapi(self):
        pytest.importorskip("fastapi", reason="companion extra not installed")

    def test_a_resync_follows_the_initial_burst(self):
        from fastapi.testclient import TestClient

        from nimbus.companion.server import create_app

        app = create_app(frames_address=_free_address(), static_dir="/nonexistent-dir")
        with TestClient(app) as client:
            client.post("/api/pen/claim", json={**PEN, "session": "tab-a"})
            client.get("/api/kernel/commands?kernel_id=k1")
            _park_frame(app, frame_id=5)
            client.post(
                "/api/command",
                json={"kind": "acquire_frame", "params": {}, "frame_id": 5,
                      "session": "tab-a", "client_ref": "click-1"},
            )

            with client.websocket_connect("/ws") as ws:
                burst = _burst(ws, commands=1)
                assert [m["type"] for m in burst][:8] == [
                    "hello", "publisher", "pen", "capabilities", "kernel",
                    "dose", "live", "busy",
                ]
                # …and then, unprompted, the same world again: the window this
                # closes is a transition shed from the bounded outbox while the
                # burst was still being written.
                resync = [_next_any(ws) for _ in range(10)]
                kinds = [m["type"] for m in resync]
                assert kinds == [
                    "pen", "kernel", "dose", "capabilities", "live", "busy",
                    "sample", "disk", "command", "bookmarks",
                ]
                assert resync[0]["pen"]["session"] == "tab-a"
                assert resync[0]["rev"] == 1
                assert resync[1]["attached"] is True
                assert resync[5]["busy"] is None
                assert resync[8]["row"]["clientRef"] == "click-1"

    def test_the_resync_is_bounded_to_the_last_rows(self):
        plane = _plane()
        plane.claim(**PEN)
        for _ in range(30):
            _submit(plane, kind="acquire_frame", params={})
        messages = plane.resync_messages()
        rows = [m for m in messages if m["type"] == "command"]
        assert len(rows) == 10
        assert rows[-1]["row"]["id"] == plane.commands[-1]["id"]


class SleepyRelay(StubRelay):
    """A relay whose poll actually blocks for the wait it was given — the only
    way to see whether the loop is capping its long poll."""

    def __init__(self, batches=None) -> None:
        super().__init__(batches)
        self.waits: list[float] = []

    def poll(self, wait: float = 0.0) -> list[dict]:
        self.waits.append(wait)
        time.sleep(wait)
        return super().poll(wait)


class TestDoseDeadline:
    def test_the_long_poll_never_outlives_the_dose_budget(self):
        # The guardrail is about how long the beam is on the sample, so it has
        # to bound the *waiting* too: a 30 s long poll with one second of
        # budget left would keep scanning for thirty times as long as asked.
        scope = StubScope()
        relay = SleepyRelay()
        t0 = time.monotonic()
        attend(scope, address=_free_address(), relay=relay, shape=(8, 8),
               max_seconds=1.0, poll_wait=30.0, publish_stage=False)
        elapsed = time.monotonic() - t0

        assert elapsed < 2.0, f"loop ran {elapsed:.1f}s on a 1s budget"
        assert relay.waits, "the loop never polled"
        assert max(relay.waits) <= 1.0
        assert relay.waits[-1] < 1.0  # each wait shrinks with the budget

    def test_commands_past_the_deadline_are_answered_not_executed(self):
        scope = StubScope(delay=0.2)
        relay = StubRelay([
            [_cmd(1, "move_stage_by", dx_m=1e-7)],
            [_cmd(2, "move_stage_by", dx_m=1e-7),
             _cmd(3, "move_stage_by", dx_m=1e-7)],
        ])
        attend(scope, address=_free_address(), relay=relay, shape=(8, 8),
               max_seconds=0.35, poll_wait=0.0, publish_stage=False)

        statuses = [r[1] for r in relay.results]
        assert statuses[0] == "done"
        assert "rejected" in statuses
        rejected = [r for r in relay.results if r[1] == "rejected"]
        assert all(r[2] == "dose budget exhausted" for r in rejected)
        assert len([c for c, _ in scope.calls if c == "move_stage_by"]) < 3

    def test_a_commanded_wait_is_refunded_to_the_budget(self):
        class SlowScope(StubScope):
            def move_stage_by(self, dx=0.0, dy=0.0, dz=0.0, da=0.0, db=0.0,
                              speed=None):
                super().move_stage_by(dx=dx, dy=dy, dz=dz)
                time.sleep(0.4)

        scope = SlowScope(delay=0.01)
        relay = StubRelay([
            [_cmd(1, "move_stage_by", dx_m=1e-7)],
            [_cmd(2, "move_stage_by", dx_m=1e-7)],
        ])
        started = time.monotonic()
        attend(scope, address=_free_address(), relay=relay, shape=(8, 8),
               max_seconds=0.35, poll_wait=0.0, publish_stage=False)
        elapsed = time.monotonic() - started

        assert [r[1] for r in relay.results] == ["done", "done"]
        assert elapsed > 0.8

    def test_the_beam_is_always_reported_off_at_the_end(self, monkeypatch):
        states: list[dict] = []
        monkeypatch.setattr(
            CompanionView, "publish_state",
            lambda self, kind, **fields: states.append({"kind": kind, **fields}),
        )
        attend(StubScope(), address=_free_address(), relay=StubRelay(),
               shape=(8, 8), max_seconds=0.2, poll_wait=0.0, publish_stage=False)
        doses = [s for s in states if s["kind"] == "dose"]
        assert doses[-1] == {
            "kind": "dose", "auto_stop_in_sec": None, "beam_on": False}
        # …and the live flag goes down last of all: no loop, no live view.
        assert states[-1] == {"kind": "live", "on": False}


class TestLiveCadence:
    def test_a_live_loop_does_not_spend_the_frame_interval_long_polling(
        self, fast_pause
    ):
        scope = StubScope(delay=0.0)
        relay = SleepyRelay()
        attend(scope, address=_free_address(), relay=relay, shape=(8, 8),
               max_seconds=1.0, poll_wait=30.0, publish_stage=False)

        assert relay.waits, "the loop never polled"
        assert max(relay.waits) <= fast_pause.LIVE_PERIOD
        assert scope.frames >= 3
        assert scope.frames <= int(1.0 / fast_pause.LIVE_PERIOD) + 2

    def test_an_acquisition_longer_than_the_period_polls_without_waiting(
        self, fast_pause
    ):
        scope = StubScope(delay=fast_pause.LIVE_PERIOD * 2)
        relay = SleepyRelay()
        attend(scope, address=_free_address(), relay=relay, shape=(8, 8),
               max_seconds=1.0, poll_wait=30.0, publish_stage=False)

        assert relay.waits and max(relay.waits) == 0.0

    def test_a_paused_loop_keeps_its_long_poll(self, fast_pause):
        relay = SleepyRelay()
        state = fast_pause._LoopState(live=False, dwell=1e-6, shape=(8, 8))
        fast_pause._relay_once(
            StubScope(delay=0.0), _View(), relay, offset=(0.0, 0.0),
            caps={}, state=state, budget=None, t0=time.monotonic(),
            tick=time.monotonic(), poll_wait=0.05, caps_unheard=False,
        )

        assert relay.waits == [0.05]


class TestRelayRobustness:
    def test_a_displaced_loop_stops_relaying_and_keeps_publishing(self):
        class Displacing(StubRelay):
            """Displaced from the second poll on, as the companion would."""

            def poll(self, wait: float = 0.0):
                rows = super().poll(wait)
                if self.polls >= 2:
                    self.displaced = True
                    return []
                return rows

        scope = StubScope(delay=0.01)
        relay = Displacing([[_cmd(1, "change_defocus", delta_m=1e-8)]])
        attend(scope, address=_free_address(), relay=relay, shape=(8, 8),
               max_seconds=0.4, poll_wait=0.0, publish_stage=False)

        assert relay.results == [("cmd_1", "done", None)]
        # It stopped asking for work…
        assert relay.polls == 2
        # …and kept the live view running, which is harmless and useful.
        assert scope.frames > 2

    def test_a_relay_that_raises_costs_a_cycle_not_the_loop(self):
        class Flaky(StubRelay):
            def poll(self, wait: float = 0.0):
                self.polls += 1
                if self.polls % 2:
                    raise RuntimeError("connection reset by peer")
                return []

            def report(self, cmd_id, status, ms=None, reason=None):
                raise RuntimeError("nobody home")

        scope = StubScope(delay=0.01)
        relay = Flaky()
        attend(scope, address=_free_address(), relay=relay, shape=(8, 8),
               max_seconds=0.25, poll_wait=0.0, publish_stage=False)
        assert scope.frames > 2 and relay.polls > 2

    def test_report_is_retried_once_then_dropped(self):
        attempts: list[dict] = []
        link = KernelRelay(DEAD_KERNEL_URL, timeout=0.1, kernel_id="k1")
        real = link._request

        def counting(path, body=None, query=None, timeout=None):
            attempts.append({"path": path, "body": body})
            return real(path, body=body, query=query, timeout=timeout)

        link._request = counting  # type: ignore[method-assign]
        link.report("cmd_1", "done", ms=1.0)
        assert len(attempts) == 2  # nothing is listening: one try, one retry
        assert attempts[0]["body"]["kernel_id"] == "k1"

        # A companion that answers is not retried.
        attempts.clear()
        link._request = lambda *a, **kw: attempts.append(kw) or {"ok": True}
        link.report("cmd_2", "done")
        assert len(attempts) == 1

    def test_an_oversized_response_is_treated_as_a_failure(self, monkeypatch):
        import io

        from nimbus.companion.attend import MAX_RESPONSE_BYTES

        class FakeResponse(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return False

        huge = b'{"commands": [' + b" " * (MAX_RESPONSE_BYTES + 10) + b"]}"
        module = __import__("sys").modules["nimbus.companion.attend"]
        monkeypatch.setattr(
            module.urllib.request, "urlopen",
            lambda *a, **kw: FakeResponse(huge),
        )
        link = KernelRelay(DEAD_KERNEL_URL, kernel_id="k1")
        assert link.poll(0.0) == []
        assert link.failures == 1

    def test_request_construction_failures_never_escape(self):
        # A base URL nobody validated, a wait that is not a number, a body that
        # will not encode: all of them raise before a socket exists, and none
        # of them may reach the acquire loop.
        link = KernelRelay("not a url at all", timeout=0.1, kernel_id="k1")
        assert link.poll(float("nan")) == []
        link.report("cmd_1", "done", ms=float("nan"))
        assert link._request("/api/kernel/result", body={"o": object()}) is None
        assert link.failures > 0


class TestMagHonesty:
    def test_a_failed_readback_takes_the_capability_down_with_it(self):
        class NoMagServer(StubScope):
            def get_stem_magnification(self):
                raise RuntimeError("themis_server has no get_stem_magnification")

        published: list[dict] = []
        views: list[CompanionView] = []
        scope = NoMagServer(delay=0.01)

        class Recorder(CompanionView):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                views.append(self)

            def publish_capabilities(self, caps):
                published.append(dict(caps))
                super().publish_capabilities(caps)

        module = __import__("sys").modules["nimbus.companion.attend"]
        real = module.CompanionView
        module.CompanionView = Recorder
        try:
            attend(scope, address=_free_address(), relay=StubRelay(), shape=(8, 8),
                   max_seconds=0.2, poll_wait=0.0, publish_stage=False)
        finally:
            module.CompanionView = real

        assert published and published[0]["mag_read"] is False
        # And the label is dropped rather than frozen at its last good value:
        # a magnification that has stopped being read must not keep being shown.
        assert views[0].mag_kx is None


class TestKernelHandover:
    """The whole displacement story over real HTTP."""

    @pytest.fixture(autouse=True)
    def _needs_fastapi(self):
        pytest.importorskip("fastapi", reason="companion extra not installed")

    @pytest.fixture()
    def client(self):
        from fastapi.testclient import TestClient

        from nimbus.companion.server import create_app

        app = create_app(
            frames_address=_free_address(), static_dir="/nonexistent-dir")
        with TestClient(app) as client:
            client.app_ref = app  # type: ignore[attr-defined]
            yield client

    def test_a_second_attend_takes_the_relay_and_the_first_is_told(self, client):
        app = client.app_ref
        client.post("/api/pen/claim", json={**PEN, "session": "tab-a"})
        assert client.get("/api/kernel/commands?kernel_id=k1").json() == {
            "commands": []}
        _park_frame(app, frame_id=3)

        posted = client.post(
            "/api/command",
            json={"kind": "move_stage_by", "params": {"dx_m": 1e-7, "dy_m": 0.0},
                  "frame_id": 3, "session": "tab-a", "client_ref": "click-9"},
        ).json()
        cmd_id = posted["id"]
        taken = client.get("/api/kernel/commands?kernel_id=k1").json()["commands"]
        assert [r["id"] for r in taken] == [cmd_id]
        assert taken[0]["clientRef"] == "click-9"

        # A restarted notebook, with the old cell still running.
        assert client.get("/api/kernel/commands?kernel_id=k2").json() == {
            "commands": []}
        displaced = client.get("/api/kernel/commands?kernel_id=k1").json()
        assert displaced == {"displaced": True, "commands": []}
        assert client.get("/api/state").json()["kernel"]["kernel_id"] == "k2"

        # The move k1 had in flight was closed as unknown when it lost the
        # relay — the operator is told to go and look…
        row = [r for r in client.get("/api/state").json()["commands"]
               if r["id"] == cmd_id][0]
        assert row["status"] == "error"
        assert "verify the stage/beam state" in row["reason"]

        # …and yet k1's own verdict, when it arrives, is still accepted: it is
        # the only process that knows what actually happened.
        late = client.post(
            "/api/kernel/result",
            json={"id": cmd_id, "status": "done", "ms": 12.0, "kernel_id": "k1"},
        )
        assert late.status_code == 200 and late.json()["ok"] is True
        row = [r for r in client.get("/api/state").json()["commands"]
               if r["id"] == cmd_id][0]
        assert row["status"] == "done"

    def test_a_stranger_cannot_close_a_command_it_never_took(self, client):
        app = client.app_ref
        client.post("/api/pen/claim", json=PEN)
        client.get("/api/kernel/commands?kernel_id=k1")
        _park_frame(app, frame_id=1)
        posted = client.post(
            "/api/command",
            json={"kind": "acquire_frame", "params": {}, "frame_id": 1},
        ).json()
        client.get("/api/kernel/commands?kernel_id=k1")

        client.get("/api/kernel/commands?kernel_id=k2")  # k2 takes over
        refused = client.post(
            "/api/kernel/result",
            json={"id": posted["id"], "status": "done", "kernel_id": "k3"},
        )
        assert refused.status_code == 409 and refused.json()["displaced"] is True

    def test_frame_freshness_uses_the_monotonic_clock(self, client):
        # Wall time is display-only: an NTP step (or a laptop waking up) must
        # not be able to make a five-minute-old frame look commandable.
        app = client.app_ref
        _park_frame(app, frame_id=1, age=0.0)
        hub = app.state.hub
        hub.last_frame_mono = time.monotonic() - (STALE_AFTER + 10)
        # The header still says "just now" — and the guard is not fooled.
        assert time.time() - hub.last_frame[0]["received_at"] < 1.0
        assert hub.latest_frame_age() > STALE_AFTER

        client.post("/api/pen/claim", json=PEN)
        client.get("/api/kernel/commands?kernel_id=k1")
        rejected = client.post(
            "/api/command",
            json={"kind": "move_stage_by", "params": {"dx_m": 1e-7}, "frame_id": 1},
        )
        assert rejected.status_code == 409
        assert "stale frame" in rejected.json()["reason"]

    def test_the_session_gate_holds_over_http(self, client):
        app = client.app_ref
        client.post("/api/pen/claim", json={**PEN, "session": "tab-a"})
        client.get("/api/kernel/commands?kernel_id=k1")
        _park_frame(app, frame_id=2)
        body = {"kind": "move_stage_by", "params": {"dx_m": 1e-7, "dy_m": 0.0},
                "frame_id": 2}

        wrong = client.post("/api/command", json={**body, "session": "tab-b"})
        assert wrong.status_code == 409
        assert wrong.json()["reason"] == "pen held from another session"
        assert client.post("/api/command", json={**body, "session": "tab-a"}
                           ).status_code == 200

        # The pen REST surface echoes the session and the revision.
        state = client.get("/api/state").json()
        assert state["pen"]["session"] == "tab-a"
        assert state["pen"]["rev"] == state["penRev"] == 1

        seized = client.post(
            "/api/pen/break_glass",
            json={"holder": "Ada", "kind": "web", "reason": "drifting",
                  "expected_holder": "Nobody"},
        )
        assert seized.status_code == 409
        assert seized.json()["error"] == "holder changed"
        seized = client.post(
            "/api/pen/break_glass",
            json={"holder": "Ada", "kind": "web", "reason": "drifting",
                  "session": "tab-b", "expected_holder": "Cedric"},
        )
        assert seized.status_code == 200
        assert seized.json()["pen"]["session"] == "tab-b"
        assert seized.json()["rev"] == 2

        released = client.post(
            "/api/pen/release",
            json={"holder": "Ada", "kind": "web", "session": "tab-b"},
        ).json()
        assert released == {"pen": None, "rev": 3}

    def test_the_server_rejects_bad_parameters_at_intake(self, client):
        app = client.app_ref
        client.post("/api/pen/claim", json=PEN)
        client.get("/api/kernel/commands?kernel_id=k1")
        _park_frame(app, frame_id=1)

        bad = client.post(
            "/api/command",
            json={"kind": "move_stage_by", "params": {"dx_m": "1e-7"},
                  "frame_id": 1, "client_ref": "click-3"},
        )
        assert bad.status_code == 409
        assert "dx_m" in bad.json()["reason"]
        # Rejections are audited, and carry the correlation id back.
        row = client.get("/api/state").json()["commands"][-1]
        assert row["status"] == "rejected" and row["clientRef"] == "click-3"
        # Nothing was queued for the kernel to pick up.
        assert client.get("/api/kernel/commands?kernel_id=k1").json()[
            "commands"] == []


# -- the live flag ----------------------------------------------------------
#
# ``set_live`` is how a paused view is resumed, and ``acquire_frame`` is how it
# gets paused: one deliberate frame, then the beam goes away. The tests below
# are about that pairing — that the blank actually happens, that the resume
# actually undoes it, and that a paused loop is still a *relay* rather than a
# dead one.


@pytest.fixture()
def fast_pause(monkeypatch):
    """Shorten the paused loop's 1 Hz cadence so a test can watch several
    iterations inside a fraction of a second."""
    import importlib

    # The *module*, not the function of the same name that the package
    # re-exports (``import a.b as c`` would hand us the function).
    attend_module = importlib.import_module("nimbus.companion.attend")
    monkeypatch.setattr(attend_module, "PAUSED_PERIOD", 0.01)
    return attend_module


def _states(monkeypatch) -> list[dict]:
    """Capture everything the loop puts on the state channel."""
    seen: list[dict] = []
    monkeypatch.setattr(
        CompanionView, "publish_state",
        lambda self, kind, **fields: seen.append({"kind": kind, **fields}),
    )
    return seen


class TestSetLiveValidation:
    @pytest.mark.parametrize("on", [True, False])
    def test_a_bool_is_the_only_thing_it_takes(self, on):
        assert validate_params("set_live", {"on": on}) is None

    def test_the_flag_is_required(self):
        assert validate_params("set_live", {}) == "on is required"

    @pytest.mark.parametrize("value", [1, 0, "true", "on", None, 1.0, []])
    def test_a_truthy_thing_is_not_a_bool(self, value):
        reason = validate_params("set_live", {"on": value})
        assert reason is not None and "must be true or false" in reason

    def test_it_needs_the_pen(self):
        plane = _plane()
        status, body = _submit(plane, kind="set_live", params={"on": True})
        assert status == 409 and body["reason"] == "pen not held"

    def test_it_needs_a_kernel(self):
        plane = _plane(kernel=False)
        plane.claim(**PEN)
        status, body = _submit(plane, kind="set_live", params={"on": True})
        assert status == 409 and "no kernel attached" in body["reason"]

    def test_it_is_exempt_from_staleness(self):
        """The whole point: a paused view *is* stale, and this is the button
        that fixes it."""
        plane = _plane()
        plane.claim(**PEN)
        status, _ = _submit(
            plane, kind="set_live", params={"on": True},
            frame_id=None, latest_frame_id=None, latest_frame_age=None,
        )
        assert status == 200
        status, _ = _submit(
            plane, kind="set_live", params={"on": False},
            frame_id=1, latest_frame_id=99, latest_frame_age=STALE_AFTER + 600,
        )
        assert status == 200

    def test_it_is_not_capability_gated(self):
        """Resuming a live view is not a blanker operation — a scope without
        one still gets to start and stop scanning."""
        plane = _plane()
        plane.claim(**PEN)
        assert plane.capabilities == {}
        status, _ = _submit(plane, kind="set_live", params={"on": True})
        assert status == 200


class TestLiveCache:
    def test_the_plane_caches_and_broadcasts_it(self):
        plane = _plane()
        assert plane.live is False  # no kernel has said otherwise yet
        assert plane.live_message() == {"type": "live", "on": False}
        plane.set_live({"kind": "live", "on": True})
        assert plane.live is True
        assert plane.sent[-1] == {"type": "live", "on": True}
        plane.set_live({"on": False})
        assert plane.sent[-1] == {"type": "live", "on": False}

    def test_a_non_dict_is_ignored(self):
        plane = _plane()
        plane.set_live("live please")
        assert plane.live is False and plane.sent == []

    def test_it_rides_the_resync_and_the_snapshot(self):
        plane = _plane()
        plane.set_live({"on": True})
        kinds = [m["type"] for m in plane.resync_messages()]
        assert "live" in kinds
        assert plane.snapshot()["live"] is True


class TestLiveLoop:
    def test_an_acquire_pauses_the_loop_and_blanks_the_beam(
        self, monkeypatch, fast_pause
    ):
        states = _states(monkeypatch)
        scope = StubScope()
        relay = StubRelay([[_cmd(1, "acquire_frame")]])
        attend(scope, address=_free_address(), relay=relay, shape=(8, 8),
               max_seconds=0.4, poll_wait=0.0, publish_stage=False)

        names = [n for n, _ in scope.calls if n != "get_stem_magnification"]
        # One loop frame, then the commanded one, then the blanker — and
        # nothing after it.
        assert names == ["acquire_haadf", "acquire_haadf", "set_beam_blanked"]
        assert scope.calls[-1][1] == {"on": True}
        assert scope.frames == 2
        assert relay.results[0] == (
            "cmd_1", "done", fast_pause.NOT_ARCHIVED_REASON)
        # The browser is told the view has stopped, not left to guess from a
        # frame that simply stops arriving.
        live = [s for s in states if s["kind"] == "live"]
        assert live[0] == {"kind": "live", "on": True}
        assert live[-1] == {"kind": "live", "on": False}

    def test_a_failed_acquire_still_tries_to_stop_the_dose(self, fast_pause):
        scope = StubScope(raises_on="acquire_haadf")
        relay = StubRelay([[_cmd(1, "acquire_frame")]])
        # The loop's *own* first acquisition raises too, which is not caught —
        # so drive the dispatcher directly, where the command path is.
        state = fast_pause._LoopState()
        link = StubRelay()
        fast_pause._run_one(
            scope, _View(), link, _cmd(1, "acquire_frame"),
            dwell=1e-6, shape=(8, 8), offset=(0.0, 0.0),
            caps={"beam_blank": True}, state=state,
        )
        cmd_id, status, reason = link.results[0]
        assert (cmd_id, status) == ("cmd_1", "error")
        assert "themis_server rejected" in reason
        assert ("set_beam_blanked", {"on": True}) in scope.calls
        assert state.live is False and state.blanked is True

    def test_a_blanker_failure_after_a_good_acquire_is_reported(self, fast_pause):
        scope = StubScope(raises_on="set_beam_blanked")
        state = fast_pause._LoopState()
        link = StubRelay()
        view = _View()
        fast_pause._run_one(
            scope, view, link, _cmd(1, "acquire_frame"),
            dwell=1e-6, shape=(8, 8), offset=(0.0, 0.0),
            caps={"beam_blank": True}, state=state,
        )
        # The frame arrived, the beam did not go away, and the operator hears
        # about it rather than the row going green.
        assert len(view.frames) == 1
        assert link.results[0][1] == "error"
        assert "themis_server rejected" in link.results[0][2]
        assert state.live is False

    def test_a_scope_without_a_blanker_just_pauses(self, monkeypatch, fast_pause):
        states = _states(monkeypatch)
        scope = StubScope(blank=False)
        relay = StubRelay([[_cmd(1, "acquire_frame")]])
        attend(scope, address=_free_address(), relay=relay, shape=(8, 8),
               max_seconds=0.3, poll_wait=0.0, publish_stage=False)

        assert scope.frames == 2
        assert relay.results[0][1] == "done"
        # No blanker means the beam is honestly still on the sample, and the
        # dose state says so even though the loop has stopped scanning.
        assert [s for s in states if s["kind"] == "dose"][-2]["beam_on"] is True

    def test_set_live_true_unblanks_and_resumes(self, fast_pause):
        scope = StubScope()
        relay = StubRelay([
            [_cmd(1, "acquire_frame")],
            [_cmd(2, "set_live", on=True)],
        ])
        attend(scope, address=_free_address(), relay=relay, shape=(8, 8),
               max_seconds=0.5, poll_wait=0.0, publish_stage=False)

        blanks = [kw["on"] for name, kw in scope.calls if name == "set_beam_blanked"]
        assert blanks == [True, False]  # blanked by the acquire, undone by the resume
        assert [r[1] for r in relay.results] == ["done", "done"]
        # Scanning again: more frames than the two the acquire accounted for.
        assert scope.frames > 2

    def test_set_live_false_stops_and_blanks(self, fast_pause):
        scope = StubScope()
        relay = StubRelay([[_cmd(1, "set_live", on=False)]])
        attend(scope, address=_free_address(), relay=relay, shape=(8, 8),
               max_seconds=0.4, poll_wait=0.0, publish_stage=False)

        assert scope.frames == 1  # the one taken before the command arrived
        assert ("set_beam_blanked", {"on": True}) in scope.calls
        assert relay.results[0] == ("cmd_1", "done", None)

    def test_resuming_an_unblanked_beam_does_not_touch_the_blanker(self, fast_pause):
        """The loop drives the blanker only to undo something it did: an
        operator who unblanked by hand is left alone."""
        scope = StubScope()
        relay = StubRelay([
            [_cmd(1, "set_live", on=False)],
            [_cmd(2, "set_blank", on=False)],
            [_cmd(3, "set_live", on=True)],
        ])
        attend(scope, address=_free_address(), relay=relay, shape=(8, 8),
               max_seconds=0.6, poll_wait=0.0, publish_stage=False)

        blanks = [kw["on"] for name, kw in scope.calls if name == "set_beam_blanked"]
        assert blanks == [True, False]  # the pause, then the manual unblank
        assert [r[1] for r in relay.results] == ["done"] * 3

    def test_a_paused_loop_still_executes_commands_and_publishes_stage(
        self, monkeypatch, fast_pause
    ):
        stages: list = []
        monkeypatch.setattr(
            CompanionView, "publish_stage", lambda self, pos: stages.append(pos)
        )
        scope = StubScope()
        relay = StubRelay([
            [_cmd(1, "set_live", on=False)],
            [],
            [_cmd(2, "move_stage_by", dx_m=1e-7)],
        ])
        attend(scope, address=_free_address(), relay=relay, shape=(8, 8),
               max_seconds=0.5, poll_wait=0.0, publish_stage=True)

        # The relay stayed attached: a command queued while paused still ran.
        assert relay.results[-1] == ("cmd_2", "done", None)
        assert ("move_stage_by", {"dx": 1e-7, "dy": 0.0, "dz": 0.0}) in scope.calls
        # …and the stage readout kept ticking over even with no frames.
        assert len(stages) > 2
        assert scope.frames == 1

    def test_the_dose_reports_the_beam_off_while_paused_and_blanked(
        self, monkeypatch, fast_pause
    ):
        states = _states(monkeypatch)
        scope = StubScope()
        relay = StubRelay([[_cmd(1, "set_live", on=False)]])
        attend(scope, address=_free_address(), relay=relay, shape=(8, 8),
               max_seconds=0.4, poll_wait=0.0, publish_stage=False)

        doses = [s for s in states if s["kind"] == "dose"]
        assert doses[0]["beam_on"] is True  # the first frame, beam on
        # Everything after the pause: no beam, and no countdown to run down.
        assert all(d["beam_on"] is False for d in doses[1:])
        assert all(d["auto_stop_in_sec"] is None for d in doses[1:])
        # The deadline still ends the loop — it is a session guardrail, not an
        # exposure meter.
        assert states[-1] == {"kind": "live", "on": False}

    def test_the_live_flag_is_re_announced_with_the_capabilities(
        self, monkeypatch, fast_pause
    ):
        states = _states(monkeypatch)
        caps: list = []
        monkeypatch.setattr(
            CompanionView, "publish_capabilities", lambda self, c: caps.append(dict(c))
        )
        scope = StubScope(delay=0.0)
        attend(scope, address=_free_address(), relay=StubRelay(), shape=(8, 8),
               max_seconds=0.5, poll_wait=0.0, publish_stage=False)

        # One re-announce per thirty iterations, and the live flag rides with
        # every one of them — a browser that missed the transition is corrected
        # without waiting for the next one.
        assert len(caps) >= 2
        assert len([s for s in states if s["kind"] == "live"]) >= len(caps)


class TestInstrumentBusy:
    def test_a_locked_out_command_is_rejected_not_errored(self, fast_pause):
        scope = StubScope(busy_on="move_stage_by")
        relay = StubRelay([[
            _cmd(1, "move_stage_by", dx_m=1e-7),
            _cmd(2, "change_defocus", delta_m=1e-8),
        ]])
        attend(scope, address=_free_address(), relay=relay, shape=(8, 8),
               max_seconds=0.25, poll_wait=0.0, publish_stage=False)

        assert relay.results[0] == ("cmd_1", "rejected", BUSY_REASON)
        assert relay.results[1] == ("cmd_2", "done", None)
        assert scope.frames > 1

    def test_a_refusal_without_a_holder_still_names_the_situation(self, fast_pause):
        reason = fast_pause._busy_reason(
            InstrumentBusyError("LockError: this request would drive the instrument")
        )
        assert reason == "instrument held by another client"

    def test_a_busy_acquire_pauses_the_view_and_resumes_when_freed(
        self, monkeypatch, fast_pause
    ):
        class Contended(StubScope):
            def __init__(self) -> None:
                super().__init__(busy_on="acquire_haadf", delay=0.0)
                self.refusals = 0

            def acquire_haadf(self, dwell, shape, offset=(0.0, 0.0),
                              park_beam_at=None):
                if self.refusals >= 2:
                    self.busy_on = None
                else:
                    self.refusals += 1
                return super().acquire_haadf(dwell, shape, offset, park_beam_at)

        states = _states(monkeypatch)
        scope = Contended()
        relay = StubRelay([[], [], [], [_cmd(1, "change_defocus", delta_m=1e-8)]])
        attend(scope, address=_free_address(), relay=relay, shape=(8, 8),
               max_seconds=0.4, poll_wait=0.0, publish_stage=False)

        assert scope.refusals == 2
        assert scope.frames > 0
        live = [s for s in states if s["kind"] == "live"]
        assert live[0] == {"kind": "live", "on": False, "reason": BUSY_REASON}
        assert [s for s in live if "reason" in s] == [live[0]]
        assert any(s["on"] is True for s in live)
        assert len([s for s in states if s["kind"] == "dose"]) > 2
        assert relay.results[-1] == ("cmd_1", "done", None)


class _View:
    """Just enough CompanionView for the dispatcher."""

    def __init__(self) -> None:
        self.dwell_us = None
        self.frames: list = []
        self.states: list[dict] = []
        # (origin, client_ref) per published frame, in step with self.frames —
        # the machine provenance the browser adopts a survey by.
        self.provenance: list[tuple] = []
        self.origin = None
        self.client_ref = None

    def publish_frame(self, frame, *, title=None, info=None, origin=None,
                      client_ref=None) -> None:
        self.frames.append((frame, title))
        self.provenance.append((origin or self.origin,
                                client_ref or self.client_ref))

    def update(self, image, *, title=None, info=None, origin=None,
               client_ref=None) -> None:
        self.frames.append((image, title))
        self.provenance.append((origin or self.origin,
                                client_ref or self.client_ref))

    @contextmanager
    def publishing_as(self, origin, *, client_ref=None):
        previous = (self.origin, self.client_ref)
        self.origin, self.client_ref = origin, client_ref
        try:
            yield self
        finally:
            self.origin, self.client_ref = previous

    def publish_state(self, kind, **fields) -> None:
        self.states.append({"kind": kind, **fields})


ARCHIVE_SAMPLE = "fkf-au-20260823-01"


def _one_run(root, sample_id=ARCHIVE_SAMPLE):
    runs = list((root / sample_id).iterdir())
    assert len(runs) == 1, f"expected one run, found {[r.name for r in runs]}"
    return runs[0]


def _acquire(module, scope, view, link, tmp_path, **kw):
    module._run_one(
        scope, view, link,
        _row(1, "acquire_frame", kw.pop("client_ref", None),
             **kw.pop("params", {})),
        dwell=1e-6, shape=(32, 32), offset=(0.0, 0.0),
        caps={"beam_blank": True}, state=module._LoopState(),
        data_root=tmp_path, **kw,
    )


def _published_frames(monkeypatch) -> list[dict]:
    """Capture the provenance of every frame the loop publishes."""
    seen: list[dict] = []
    monkeypatch.setattr(
        CompanionView, "publish_frame",
        lambda self, frame, *, title=None, info=None, origin=None,
        client_ref=None: seen.append(
            {"title": title, "origin": origin, "client_ref": client_ref}
        ),
    )
    return seen


class TestFrameProvenance:
    """Every frame says what produced it, in a field a machine may read.

    The browser has to know whether the frame on screen is the one *it* asked
    for — while the live loop runs, one of its own frames wins that race every
    time — and matching on the display title makes a copy edit a functional
    change. ``origin`` and ``client_ref`` carry that; the titles here are
    asserted unchanged alongside, because they are still what the operator
    reads.
    """

    def test_the_live_loop_marks_its_own_frames_live(self, monkeypatch):
        published = _published_frames(monkeypatch)
        attend(StubScope(), address=_free_address(), relay=StubRelay(),
               shape=(8, 8), max_seconds=0.2, poll_wait=0.0,
               publish_stage=False)

        assert published
        assert {f["origin"] for f in published} == {"live"}
        assert {f["client_ref"] for f in published} == {None}
        assert published[0]["title"] == "attend · frame 1"

    def test_a_commanded_acquire_carries_the_ref_that_asked_for_it(
        self, fast_pause, tmp_path
    ):
        view, link = _View(), StubRelay()
        _acquire(fast_pause, StubScope(delay=0.0), view, link, tmp_path,
                 client_ref="ref-1")

        assert view.provenance == [("acquire", "ref-1")]
        # The display string is untouched: it is prose for the operator, not
        # the thing the browser keys off.
        assert [title for _frame, title in view.frames] == [
            "attend · acquired on request"]

    def test_an_acquire_nobody_correlated_is_still_marked_acquired(
        self, fast_pause, tmp_path
    ):
        """A keyboard shortcut, or a client too old to send a ref: the origin
        stands on its own and the ref is simply absent."""
        view, link = _View(), StubRelay()
        _acquire(fast_pause, StubScope(delay=0.0), view, link, tmp_path)

        assert view.provenance == [("acquire", None)]

    def test_a_failed_acquire_publishes_nothing_to_correlate(
        self, fast_pause, tmp_path
    ):
        view, link = _View(), StubRelay()
        _acquire(fast_pause, StubScope(raises_on="acquire_haadf"), view, link,
                 tmp_path, client_ref="ref-2")

        assert view.provenance == []
        assert link.results[0][1] == "error"


class TestExperimentFrameProvenance:
    """The same field on the frames an experiment produces."""

    @pytest.fixture(autouse=True)
    def _archive_stack(self):
        pytest.importorskip("zarr", reason="the working store needs zarr>=3")
        pytest.importorskip("h5py")

    def test_a_point_eds_survey_belongs_to_the_click(self, fast_pause, tmp_path):
        view, link = _View(), StubRelay()
        _eds_command(fast_pause, StubScope(delay=0.0), view, link, tmp_path,
                     "point_eds",
                     {"x_px": 20.0, "y_px": 4.0, "eds_dwell_s": 0.01},
                     sample_id=ARCHIVE_SAMPLE, client_ref="ref-eds")

        assert view.provenance == [("acquire", "ref-eds")]
        assert [title for _frame, title in view.frames] == ["attend · point EDS"]

    def test_an_eds_map_survey_belongs_to_the_click(self, fast_pause, tmp_path):
        view, link = _View(), StubRelay()
        _eds_command(fast_pause, StubScope(delay=0.0), view, link, tmp_path,
                     "eds_map",
                     dict(ROI, scan_w=4, scan_h=5, eds_dwell_s=0.001),
                     sample_id=ARCHIVE_SAMPLE, client_ref="ref-map")

        assert view.provenance == [("acquire", "ref-map")]

    def test_a_point_study_survey_belongs_to_the_click(
        self, fast_pause, tmp_path
    ):
        view, link = _View(), StubRelay()
        _study_command(fast_pause, StubScope(delay=0.0), view, link, tmp_path,
                       dict(STUDY_POINTS, eds_dwell_s=0.001),
                       sample_id=ARCHIVE_SAMPLE, client_ref="ref-study")

        assert view.provenance == [("acquire", "ref-study")]

    def test_the_frames_a_tilt_series_streams_are_workflow_frames(
        self, fast_pause, instant_settle, tmp_path
    ):
        """A routine handed ``live=view`` publishes through the plain
        ``LiveView`` duck type and cannot label anything; the command handler
        stamps them, and no single click owns them, so there is no ref."""
        view, link = _View(), StubRelay()
        _tilt_command(fast_pause, TiltScope(delay=0.0), view, link, tmp_path,
                      dict(SERIES), sample_id=ARCHIVE_SAMPLE,
                      client_ref="ref-tilt")

        assert view.frames  # the tilts themselves
        assert set(view.provenance) == {("workflow", None)}
        # And the stamp is put back afterwards, so the next live frame is live.
        assert view.origin is None and view.client_ref is None


class TestAcquireArchives:
    """A browser-commanded frame is a run, not just pixels.

    With ``attend(sample_id=...)`` an ``acquire_frame`` goes through
    ``run_single_frame`` and leaves a run directory, manifest and ``.nxs``;
    without one it is publish-only and the reported reason says so. The
    run id landing in the report reason matters more than it looks: that
    reason becomes the audit row, which is the only click→record link the
    operator ever gets.
    """

    @pytest.fixture(autouse=True)
    def _archive_stack(self):
        pytest.importorskip("zarr", reason="the working store needs zarr>=3")
        pytest.importorskip("h5py")

    def test_a_sample_id_turns_the_command_into_a_run(
        self, fast_pause, tmp_path
    ):
        from nimbus.runs.storage import ARCHIVE_NAME, MANIFEST_NAME, STORE_NAME

        scope, view, link = StubScope(), _View(), StubRelay()
        _acquire(fast_pause, scope, view, link, tmp_path,
                 sample_id=ARCHIVE_SAMPLE)

        cmd_id, status, reason = link.results[0]
        assert (cmd_id, status) == ("cmd_1", "done")
        run = _one_run(tmp_path)
        assert run.name in reason
        assert (run / STORE_NAME).is_dir()
        assert (run / MANIFEST_NAME).is_file()
        assert (run / ARCHIVE_NAME).is_file()
        assert [title for _, title in view.frames] == [
            "attend · acquired on request"]
        assert ("set_beam_blanked", {"on": True}) in scope.calls

    def test_a_sample_id_on_the_command_is_what_the_run_is_filed_under(
        self, fast_pause, tmp_path
    ):
        scope, view, link = StubScope(), _View(), StubRelay()
        _acquire(fast_pause, scope, view, link, tmp_path,
                 params={"sample_id": ARCHIVE_SAMPLE})

        assert link.results[0][1] == "done"
        assert [p.name for p in tmp_path.iterdir()] == [ARCHIVE_SAMPLE]

    def test_the_archive_holds_the_image(self, fast_pause, tmp_path):
        import h5py

        from nimbus.runs.storage import ARCHIVE_NAME

        _acquire(fast_pause, StubScope(), _View(), StubRelay(), tmp_path,
                 sample_id=ARCHIVE_SAMPLE)

        frames = []

        def collect(_name, obj):
            shape = getattr(obj, "shape", ())
            if isinstance(obj, h5py.Dataset) and len(shape) >= 2:
                frames.append(obj[...])

        with h5py.File(_one_run(tmp_path) / ARCHIVE_NAME, "r") as handle:
            handle.visititems(collect)
        assert any(f.shape == (32, 32) for f in frames)

    def test_without_a_sample_id_nothing_is_written_and_the_row_says_so(
        self, fast_pause, tmp_path
    ):
        scope, view, link = StubScope(), _View(), StubRelay()
        _acquire(fast_pause, scope, view, link, tmp_path)

        assert list(tmp_path.iterdir()) == []
        assert link.results[0] == (
            "cmd_1", "done", fast_pause.NOT_ARCHIVED_REASON)
        assert len(view.frames) == 1
        assert ("acquire_haadf", {"dwell": 1e-6, "shape": (32, 32),
                                  "offset": (0.0, 0.0)}) in scope.calls

    def test_a_note_reaches_the_manifest(self, fast_pause, tmp_path):
        from nimbus.runs.storage import MANIFEST_NAME

        _acquire(fast_pause, StubScope(), _View(), StubRelay(), tmp_path,
                 sample_id=ARCHIVE_SAMPLE, params={"note": "  the good one  "})

        manifest = json.loads(
            (_one_run(tmp_path) / MANIFEST_NAME).read_text())
        assert manifest["note"] == "the good one"

    def test_a_whitespace_only_note_is_absence_not_an_empty_note(
        self, fast_pause, tmp_path
    ):
        from nimbus.runs.storage import MANIFEST_NAME

        _acquire(fast_pause, StubScope(), _View(), StubRelay(), tmp_path,
                 sample_id=ARCHIVE_SAMPLE, params={"note": "   "})

        manifest = json.loads(
            (_one_run(tmp_path) / MANIFEST_NAME).read_text())
        assert "note" in manifest and manifest["note"] is None

    def test_a_busy_instrument_is_a_rejection_with_no_finished_archive(
        self, fast_pause, tmp_path
    ):
        """The run is described, and nothing in it claims success.

        The runs machinery creates the directory before the instrument is
        touched and, on failure, still writes the manifest — marked
        ``complete: false``. A half-run with no ``run.json`` is invisible to
        every sweep and gallery there is, which is worse than a record that
        says plainly it did not finish.
        """
        import json

        from nimbus.runs.storage import MANIFEST_NAME

        scope = StubScope(busy_on="acquire_haadf")
        link = StubRelay()
        _acquire(fast_pause, scope, _View(), link, tmp_path,
                 sample_id=ARCHIVE_SAMPLE)

        assert link.results[0] == ("cmd_1", "rejected", BUSY_REASON)
        run = _one_run(tmp_path)
        manifest = json.loads((run / MANIFEST_NAME).read_text())
        assert manifest["complete"] is False


# -- EDS studies ------------------------------------------------------------


ROI = {"x0_px": 4.0, "y0_px": 8.0, "x1_px": 20.0, "y1_px": 24.0}


def _eds_frame(pixel_size_m: float = 1e-9, rot90_k: int = 0) -> HAADFFrame:
    return HAADFFrame(
        image=np.zeros((32, 32), dtype=np.float32),
        pixel_size_m=pixel_size_m,
        unit="m",
        rot90_k=rot90_k,
    )


def _eds_command(module, scope, view, link, tmp_path, kind, params, **kw):
    frame = kw.pop("frame", _eds_frame())
    module._run_one(
        scope, view, link, _row(1, kind, kw.pop("client_ref", None), **params),
        dwell=1e-6, shape=(32, 32), offset=(0.0, 0.0),
        caps=probe_capabilities(scope), state=module._LoopState(),
        data_root=tmp_path, frame=frame, **kw,
    )


class TestEDSParameters:
    def test_a_point_needs_both_pixel_coordinates(self):
        assert validate_params("point_eds", {"x_px": 10, "y_px": 4}) is None
        assert validate_params("point_eds", {"y_px": 4}) == "x_px is required"
        assert validate_params("point_eds", {"x_px": 10}) == "y_px is required"

    @pytest.mark.parametrize("dwell", [0.0005, 301.0])
    def test_a_point_dwell_is_bounded(self, dwell):
        reason = validate_params(
            "point_eds", {"x_px": 1, "y_px": 1, "eds_dwell_s": dwell})
        assert reason is not None and "eds_dwell_s must be between" in reason

    def test_a_map_needs_four_corners(self):
        assert validate_params("eds_map", dict(ROI)) is None
        for field in ("x0_px", "y0_px", "x1_px", "y1_px"):
            params = dict(ROI)
            params.pop(field)
            assert validate_params("eds_map", params) == f"{field} is required"

    def test_a_scan_side_is_an_integer_in_range(self):
        reason = validate_params("eds_map", dict(ROI, scan_w=8.5))
        assert reason is not None and "scan_w must be an integer" in reason
        reason = validate_params("eds_map", dict(ROI, scan_h=True))
        assert reason is not None and reason.startswith("scan_h must be")
        reason = validate_params("eds_map", dict(ROI, scan_w=2))
        assert reason is not None and "scan_w must be between 4 and 256" in reason
        assert validate_params("eds_map", dict(ROI, scan_w=4, scan_h=256)) is None

    def test_a_map_dwell_is_bounded_tighter_than_a_point(self):
        assert validate_params("eds_map", dict(ROI, eds_dwell_s=60.0)) is None
        reason = validate_params("eds_map", dict(ROI, eds_dwell_s=61.0))
        assert reason is not None and "eds_dwell_s must be between" in reason

    def test_a_region_of_no_area_is_not_a_region(self):
        reason = validate_params("eds_map", dict(ROI, x1_px=ROI["x0_px"]))
        assert reason is not None and "at least one pixel apart" in reason

    def test_corners_arrive_in_any_order_and_come_out_sorted(self):
        rect = (4.0, 8.0, 20.0, 24.0)
        assert normalize_roi(dict(ROI)) == rect
        assert normalize_roi(
            {"x0_px": 20, "y0_px": 24, "x1_px": 4, "y1_px": 8}) == rect
        assert normalize_roi(
            {"x0_px": 20, "y0_px": 8, "x1_px": 4, "y1_px": 24}) == rect

    def test_a_grid_defaults_to_thirty_two_squared(self):
        assert scan_shape_for({}) == (32, 32)
        assert scan_shape_for({"scan_w": 8, "scan_h": 5}) == (5, 8)


class TestEDSCapabilityGate:
    def test_a_scope_without_a_spectrometer_advertises_neither_kind(self):
        caps = probe_capabilities(NoEDSScope())
        assert caps["eds_point"] is False and caps["eds_map"] is False

    def test_the_control_plane_refuses_what_the_kernel_cannot_do(self):
        plane = _plane()
        plane.claim(**PEN)
        plane.set_capabilities({"eds_point": False, "eds_map": False})
        status, body = _submit(
            plane, kind="point_eds", params={"x_px": 1.0, "y_px": 2.0})
        assert status == 409 and "eds_point" in body["reason"]
        status, body = _submit(plane, kind="eds_map", params=dict(ROI))
        assert status == 409 and "eds_map" in body["reason"]

        plane.set_capabilities({"eds_point": True, "eds_map": True})
        assert _submit(
            plane, kind="point_eds", params={"x_px": 1.0, "y_px": 2.0})[0] == 200
        assert _submit(plane, kind="eds_map", params=dict(ROI))[0] == 200

    def test_neither_kind_is_exempt_from_the_stale_guard(self):
        plane = _plane()
        plane.claim(**PEN)
        plane.set_capabilities({"eds_point": True, "eds_map": True})
        status, body = _submit(
            plane, kind="point_eds", params={"x_px": 1.0, "y_px": 2.0},
            frame_id=6, latest_frame_id=7,
        )
        assert status == 409 and "stale frame" in body["reason"]
        status, body = _submit(
            plane, kind="eds_map", params=dict(ROI),
            latest_frame_age=STALE_AFTER + 1,
        )
        assert status == 409 and "stale frame" in body["reason"]

    def test_the_kernel_refuses_it_too(self, fast_pause):
        scope, view, link = NoEDSScope(), _View(), StubRelay()
        _eds_command(fast_pause, scope, view, link, None, "point_eds",
                     {"x_px": 1.0, "y_px": 2.0}, sample_id=ARCHIVE_SAMPLE)
        cmd_id, status, reason = link.results[0]
        assert (cmd_id, status) == ("cmd_1", "rejected")
        assert "no EDS spectrometer" in reason


class TestPointEDSCommand:
    @pytest.fixture(autouse=True)
    def _archive_stack(self):
        pytest.importorskip("zarr", reason="the working store needs zarr>=3")
        pytest.importorskip("h5py")

    def test_a_click_becomes_a_run_and_a_spectrum(self, fast_pause, tmp_path):
        from nimbus.runs.storage import ARCHIVE_NAME, MANIFEST_NAME

        scope, view, link = StubScope(delay=0.0), _View(), StubRelay()
        _eds_command(fast_pause, scope, view, link, tmp_path, "point_eds",
                     {"x_px": 20.0, "y_px": 4.0, "eds_dwell_s": 0.01},
                     sample_id=ARCHIVE_SAMPLE)

        cmd_id, status, reason = link.results[0]
        assert (cmd_id, status) == ("cmd_1", "done")
        run = _one_run(tmp_path)
        assert run.name in reason and reason.startswith("archived as run")
        assert (run / ARCHIVE_NAME).is_file()
        assert (run / MANIFEST_NAME).is_file()

        spectrum = view.states[-1]
        assert spectrum["kind"] == "eds_spectrum"
        assert spectrum["run_id"] == run.name
        assert (spectrum["x_px"], spectrum["y_px"]) == (20.0, 4.0)
        assert spectrum["eds_dwell_s"] == 0.01
        assert spectrum["counts"] == list(range(8))
        assert spectrum["energy_start_ev"] == -5.0
        assert spectrum["energy_per_channel_ev"] == 10.0
        assert [title for _, title in view.frames] == ["attend · point EDS"]
        assert ("set_beam_blanked", {"on": True}) in scope.calls

    def test_the_clicked_pixel_is_where_the_beam_goes(self, fast_pause, tmp_path):
        from nimbus.microscopes.geometry import pixel_to_beam_position_m

        scope, view, link = StubScope(delay=0.0), _View(), StubRelay()
        _eds_command(fast_pause, scope, view, link, tmp_path, "point_eds",
                     {"x_px": 20.0, "y_px": 4.0, "eds_dwell_s": 0.01},
                     sample_id=ARCHIVE_SAMPLE)

        expected = pixel_to_beam_position_m((4, 20), (32, 32), 1e-9, rot90_k=0)
        beam = [kw for name, kw in scope.calls if name == "acquire_eds"]
        assert beam and beam[0]["beam_position"] == expected

    def test_a_rotated_frame_rotates_the_beam_position(
        self, fast_pause, tmp_path
    ):
        from nimbus.microscopes.geometry import pixel_to_beam_position_m

        scope, view, link = StubScope(delay=0.0), _View(), StubRelay()
        _eds_command(fast_pause, scope, view, link, tmp_path, "point_eds",
                     {"x_px": 20.0, "y_px": 4.0, "eds_dwell_s": 0.01},
                     sample_id=ARCHIVE_SAMPLE, frame=_eds_frame(rot90_k=1))

        expected = pixel_to_beam_position_m((4, 20), (32, 32), 1e-9, rot90_k=1)
        beam = [kw for name, kw in scope.calls if name == "acquire_eds"]
        assert beam and beam[0]["beam_position"] == expected

    def test_without_a_sample_id_nothing_is_acquired(self, fast_pause, tmp_path):
        scope, view, link = StubScope(delay=0.0), _View(), StubRelay()
        _eds_command(fast_pause, scope, view, link, tmp_path, "point_eds",
                     {"x_px": 1.0, "y_px": 2.0})

        assert link.results[0] == (
            "cmd_1", "rejected", fast_pause.EDS_NEEDS_SAMPLE_ID_REASON)
        assert list(tmp_path.iterdir()) == []
        assert scope.calls == [] and view.states == []

    def test_without_a_frame_there_is_no_pixel_to_aim_at(
        self, fast_pause, tmp_path
    ):
        scope, view, link = StubScope(delay=0.0), _View(), StubRelay()
        _eds_command(fast_pause, scope, view, link, tmp_path, "point_eds",
                     {"x_px": 1.0, "y_px": 2.0}, sample_id=ARCHIVE_SAMPLE,
                     frame=None)

        assert link.results[0] == (
            "cmd_1", "rejected", fast_pause.NO_FRAME_REASON)
        assert scope.calls == []

    def test_a_busy_instrument_is_a_rejection_not_an_error(
        self, fast_pause, tmp_path
    ):
        scope = StubScope(delay=0.0, busy_on="acquire_eds")
        link = StubRelay()
        _eds_command(fast_pause, scope, _View(), link, tmp_path, "point_eds",
                     {"x_px": 1.0, "y_px": 2.0, "eds_dwell_s": 0.01},
                     sample_id=ARCHIVE_SAMPLE)

        assert link.results[0] == ("cmd_1", "rejected", BUSY_REASON)


class TestEDSMapCommand:
    @pytest.fixture(autouse=True)
    def _archive_stack(self):
        pytest.importorskip("zarr", reason="the working store needs zarr>=3")
        pytest.importorskip("h5py")

    def _run(self, module, tmp_path, **params):
        scope, view, link = StubScope(delay=0.0), _View(), StubRelay()
        _eds_command(module, scope, view, link, tmp_path, "eds_map",
                     dict(ROI, scan_w=4, scan_h=5, eds_dwell_s=0.001, **params),
                     sample_id=ARCHIVE_SAMPLE)
        return scope, view, link

    def test_it_says_it_started_then_says_what_it_found(
        self, fast_pause, tmp_path
    ):
        from nimbus.runs.storage import ARCHIVE_NAME

        _scope, view, link = self._run(fast_pause, tmp_path)

        cmd_id, status, reason = link.results[0]
        assert (cmd_id, status) == ("cmd_1", "done")
        run = _one_run(tmp_path)
        assert run.name in reason
        assert (run / ARCHIVE_NAME).is_file()

        states = [s for s in view.states if s["kind"] == "eds_map"]
        running, done = states[0], states[-1]
        assert running == {
            "kind": "eds_map", "status": "running",
            "scan_w": 4, "scan_h": 5, "eta_s": pytest.approx(0.02),
            "drift_correct": False,
        }
        assert done["status"] == "done" and done["run_id"] == run.name
        assert (done["scan_w"], done["scan_h"]) == (4, 5)
        assert (done["x0_px"], done["y0_px"]) == (4.0, 8.0)
        assert (done["x1_px"], done["y1_px"]) == (20.0, 24.0)
        assert len(done["total_counts"]) == 20
        assert done["total_counts"] == [28] * 20
        assert [title for _, title in view.frames] == [
            "attend · EDS map survey"]

    def test_the_running_message_precedes_the_acquisition(
        self, fast_pause, tmp_path
    ):
        _scope, view, link = self._run(fast_pause, tmp_path)
        assert view.states[0]["status"] == "running"
        assert view.states[-1]["status"] == "done"

    def test_the_region_centre_is_where_the_map_is_aimed(
        self, fast_pause, tmp_path
    ):
        from nimbus.microscopes.geometry import pixel_to_beam_position_m

        scope, _view, _link = self._run(fast_pause, tmp_path)
        expected = pixel_to_beam_position_m((16, 12), (32, 32), 1e-9)
        surveys = [kw for name, kw in scope.calls if name == "acquire_haadf"]
        assert surveys and surveys[0]["offset"] == expected

    def test_swapped_corners_map_to_the_same_region(self, fast_pause, tmp_path):
        swapped, _view, _link = self._run(
            fast_pause, tmp_path / "swapped",
            x0_px=20.0, y0_px=24.0, x1_px=4.0, y1_px=8.0)
        sorted_, _view2, _link2 = self._run(fast_pause, tmp_path / "sorted")

        def offsets(scope):
            return [kw["offset"] for name, kw in scope.calls
                    if name == "acquire_haadf"]

        assert offsets(swapped) == offsets(sorted_)

    def test_without_a_sample_id_the_grid_is_never_started(
        self, fast_pause, tmp_path
    ):
        scope, view, link = StubScope(delay=0.0), _View(), StubRelay()
        _eds_command(fast_pause, scope, view, link, tmp_path, "eds_map",
                     dict(ROI, scan_w=4, scan_h=4))

        assert link.results[0] == (
            "cmd_1", "rejected", fast_pause.EDS_NEEDS_SAMPLE_ID_REASON)
        assert view.states == [] and scope.calls == []
        assert list(tmp_path.iterdir()) == []

    def test_a_busy_instrument_is_a_rejection_not_an_error(
        self, fast_pause, tmp_path
    ):
        scope = StubScope(delay=0.0, busy_on="acquire_eds")
        link = StubRelay()
        _eds_command(fast_pause, scope, _View(), link, tmp_path, "eds_map",
                     dict(ROI, scan_w=4, scan_h=4, eds_dwell_s=0.001),
                     sample_id=ARCHIVE_SAMPLE)

        assert link.results[0] == ("cmd_1", "rejected", BUSY_REASON)


class TestStayingAudible:
    @pytest.fixture(autouse=True)
    def _archive_stack(self):
        pytest.importorskip("zarr", reason="the working store needs zarr>=3")
        pytest.importorskip("h5py")

    @staticmethod
    def _relay(module, view, link, **kw):
        module._relay_once(
            StubScope(delay=0.0), view, link,
            offset=(0.0, 0.0), caps={"beam_blank": True},
            state=module._LoopState(dwell=1e-6, shape=(32, 32)), budget=None,
            t0=time.monotonic(), tick=time.monotonic(), poll_wait=0.0,
            caps_unheard=False, **kw,
        )

    def test_every_relayed_command_declares_and_clears_busy(self, fast_pause):
        view = _View()
        link = StubRelay([[_cmd(1, "move_stage_by", dx_m=1e-7)]])
        self._relay(fast_pause, view, link)

        busy = [s for s in view.states if s["kind"] == "busy"]
        assert [s["busy"] for s in busy] == [True, False]
        assert busy[0]["command"] == "move_stage_by"
        assert busy[0]["cmd_id"] == "cmd_1"
        assert busy[0]["expected_s"] is None

    def test_a_failing_command_still_takes_its_declaration_back(self, fast_pause):
        view = _View()
        link = StubRelay([[_cmd(1, "move_stage_by", dx_m=1e-7)]])
        fast_pause._relay_once(
            StubScope(delay=0.0, raises_on="move_stage_by"), view, link,
            offset=(0.0, 0.0), caps={"beam_blank": True},
            state=fast_pause._LoopState(dwell=1e-6, shape=(32, 32)),
            budget=None, t0=time.monotonic(), tick=time.monotonic(),
            poll_wait=0.0, caps_unheard=False,
        )

        assert link.results[0][1] == "error"
        assert [s["busy"] for s in view.states if s["kind"] == "busy"] == [
            True, False]

    def test_a_point_spectrum_declares_the_dwell_it_will_take(self, fast_pause):
        view = _View()
        link = StubRelay([[_cmd(1, "point_eds", x_px=1.0, y_px=2.0,
                                eds_dwell_s=120.0)]])
        self._relay(fast_pause, view, link)

        busy = [s for s in view.states if s["kind"] == "busy"][0]
        assert (busy["command"], busy["expected_s"]) == ("point_eds", 120.0)

    def test_a_map_declares_the_whole_grid(self, fast_pause):
        view = _View()
        link = StubRelay([[_cmd(1, "eds_map", **dict(ROI, scan_w=4, scan_h=5,
                                                     eds_dwell_s=3.0))]])
        self._relay(fast_pause, view, link)

        busy = [s for s in view.states if s["kind"] == "busy"][0]
        assert (busy["command"], busy["expected_s"]) == ("eds_map", 121.0)

    def test_a_map_publishes_progress_at_least_once_per_row(
        self, fast_pause, tmp_path
    ):
        scope, view, link = StubScope(delay=0.0), _View(), StubRelay()
        _eds_command(fast_pause, scope, view, link, tmp_path, "eds_map",
                     dict(ROI, scan_w=4, scan_h=5, eds_dwell_s=0.001),
                     sample_id=ARCHIVE_SAMPLE)

        progress = [s for s in view.states
                    if s["kind"] == "eds_map" and s["status"] == "running"
                    and "i" in s]
        assert [s["i"] for s in progress] == [4, 8, 12, 16, 20]
        assert all(s["n"] == 20 for s in progress)
        assert all((s["scan_w"], s["scan_h"]) == (4, 5) for s in progress)
        assert [s["eta_s"] for s in progress] == pytest.approx(
            [0.016, 0.012, 0.008, 0.004, 0.0])
        assert all(s["run_id"] == _one_run(tmp_path).name for s in progress)

    def test_the_dose_countdown_stays_fresh_during_a_map(
        self, fast_pause, tmp_path
    ):
        scope, view, link = StubScope(delay=0.0), _View(), StubRelay()
        started = time.monotonic()
        _eds_command(fast_pause, scope, view, link, tmp_path, "eds_map",
                     dict(ROI, scan_w=4, scan_h=5, eds_dwell_s=0.001),
                     sample_id=ARCHIVE_SAMPLE, budget=600.0, t0=started)

        dose = [s for s in view.states if s["kind"] == "dose"]
        assert len(dose) == 5
        assert all(s["beam_on"] for s in dose)
        elapsed = time.monotonic() - started
        assert all(600.0 - elapsed <= s["auto_stop_in_sec"] <= 600.0
                   for s in dose)
        remaining = [s["auto_stop_in_sec"] for s in dose]
        assert max(remaining) - min(remaining) < 0.05


SERIES = {
    "alpha_start_deg": -2.0,
    "alpha_end_deg": 2.0,
    "alpha_step_deg": 2.0,
    "autofocus": False,
}


class TiltScope(StubScope):
    def __init__(self, **kw) -> None:
        super().__init__(**kw)
        self.alpha = 0.0

    def get_stage_position(self) -> StagePosition:
        return StagePosition(0.0, 0.0, 0.0, self.alpha, 0.0)

    def move_stage_by(self, dx=0.0, dy=0.0, dz=0.0, da=0.0, db=0.0, speed=None):
        self._record("move_stage_by", dx=dx, dy=dy, dz=dz, da=da)
        self.alpha += float(da)
        return self.get_stage_position()


class NoFocusScope(TiltScope):
    change_defocus = None


@pytest.fixture()
def instant_settle(monkeypatch):
    import nimbus.experiments.tomography.tracked_tilt_series as tracked

    monkeypatch.setattr(tracked.time, "sleep", lambda _s: None)
    return tracked


def _tilt_command(module, scope, view, link, tmp_path, params, **kw):
    module._run_one(
        scope, view, link,
        _row(1, "tilt_series", kw.pop("client_ref", None), **params),
        dwell=1e-6, shape=(32, 32), offset=(0.0, 0.0),
        caps=probe_capabilities(scope), state=module._LoopState(),
        data_root=tmp_path, frame=_eds_frame(), **kw,
    )


class TestTiltSeriesParameters:
    def test_a_series_needs_a_range_and_a_step(self):
        assert validate_params("tilt_series", dict(SERIES)) is None
        for field in ("alpha_start_deg", "alpha_end_deg", "alpha_step_deg"):
            params = dict(SERIES)
            params.pop(field)
            assert validate_params("tilt_series", params) == f"{field} is required"

    @pytest.mark.parametrize("step", [0.05, 15.5])
    def test_a_step_is_bounded(self, step):
        reason = validate_params("tilt_series", dict(SERIES, alpha_step_deg=step))
        assert reason is not None and "alpha_step_deg must be between" in reason

    @pytest.mark.parametrize("alpha", [-80.5, 80.5])
    def test_a_tilt_past_the_holder_is_refused(self, alpha):
        reason = validate_params(
            "tilt_series", dict(SERIES, alpha_end_deg=alpha))
        assert reason is not None and "alpha_end_deg must be between" in reason

    def test_a_series_that_goes_nowhere_is_not_a_series(self):
        reason = validate_params(
            "tilt_series", dict(SERIES, alpha_end_deg=SERIES["alpha_start_deg"]))
        assert reason is not None and "must differ" in reason

    def test_the_tilt_count_is_capped(self):
        params = dict(
            SERIES, alpha_start_deg=-80.0, alpha_end_deg=80.0,
            alpha_step_deg=0.4,
        )
        assert len(tilt_alphas_deg(params)) == MAX_TILTS
        assert validate_params("tilt_series", params) is None

        reason = validate_params("tilt_series", dict(params, alpha_step_deg=0.3))
        assert reason is not None and f"at most {MAX_TILTS} allowed" in reason

    def test_autofocus_is_a_bool_or_nothing(self):
        assert validate_params("tilt_series", dict(SERIES, autofocus=True)) is None
        reason = validate_params("tilt_series", dict(SERIES, autofocus=1))
        assert reason is not None and reason.startswith("autofocus must be")

    def test_the_dwell_is_the_same_bound_a_frame_gets(self):
        assert validate_params("tilt_series", dict(SERIES, dwell_us=64.0)) is None
        reason = validate_params("tilt_series", dict(SERIES, dwell_us=65.0))
        assert reason is not None and "dwell_us must be between" in reason

    def test_the_angles_step_toward_the_end_in_either_direction(self):
        assert tilt_alphas_deg(dict(SERIES)) == [-2.0, 0.0, 2.0]
        assert tilt_alphas_deg(
            dict(SERIES, alpha_start_deg=2.0, alpha_end_deg=-2.0)
        ) == [2.0, 0.0, -2.0]

    def test_an_abort_takes_no_parameters(self):
        assert validate_params("abort_workflow", {}) is None
        assert validate_params("abort_workflow", {"anything": 1}) is None


class TestTiltSeriesGate:
    def test_a_scope_that_cannot_tilt_does_not_advertise_it(self):
        class _Blind(StubScope):
            acquire_haadf = None

        assert probe_capabilities(_Blind())["tilt_series"] is False

    def test_the_control_plane_refuses_what_the_kernel_cannot_do(self):
        plane = _plane()
        plane.claim(**PEN)
        plane.set_capabilities({"tilt_series": False})
        status, body = _submit(plane, kind="tilt_series", params=dict(SERIES))
        assert status == 409 and "tilt_series" in body["reason"]

        plane.set_capabilities({"tilt_series": True})
        assert _submit(plane, kind="tilt_series", params=dict(SERIES))[0] == 200

    def test_a_series_is_aimed_at_a_fresh_frame_but_an_abort_is_not(self):
        plane = _plane()
        plane.claim(**PEN)
        plane.set_capabilities({"tilt_series": True})
        status, body = _submit(
            plane, kind="tilt_series", params=dict(SERIES),
            frame_id=6, latest_frame_id=7,
        )
        assert status == 409 and "stale frame" in body["reason"]

        status, _body = _submit(
            plane, kind="abort_workflow", params={}, frame_id=3,
            latest_frame_id=99, latest_frame_age=STALE_AFTER + 600,
        )
        assert status == 200
        assert plane.commands[-1]["frameId"] == 3

    def test_the_kernel_refuses_it_too(self, fast_pause, tmp_path):
        class _Blind(StubScope):
            acquire_haadf = None

        scope, view, link = _Blind(), _View(), StubRelay()
        _tilt_command(fast_pause, scope, view, link, tmp_path, dict(SERIES),
                      sample_id=ARCHIVE_SAMPLE)
        cmd_id, status, reason = link.results[0]
        assert (cmd_id, status) == ("cmd_1", "rejected")
        assert "cannot tilt and image" in reason

    def test_an_abort_with_nothing_running_is_refused(self, fast_pause, tmp_path):
        scope, view, link = TiltScope(delay=0.0), _View(), StubRelay()
        fast_pause._run_one(
            scope, view, link, _cmd(1, "abort_workflow"),
            dwell=1e-6, shape=(32, 32), offset=(0.0, 0.0),
            caps=probe_capabilities(scope), state=fast_pause._LoopState(),
            data_root=tmp_path,
        )
        assert link.results[0] == (
            "cmd_1", "rejected", fast_pause.NO_WORKFLOW_REASON)
        assert scope.calls == []


class TestTiltSeriesCommand:
    @pytest.fixture(autouse=True)
    def _archive_stack(self):
        pytest.importorskip("zarr", reason="the working store needs zarr>=3")
        pytest.importorskip("h5py")

    def test_a_series_is_a_run_with_a_step_per_tilt(
        self, fast_pause, instant_settle, tmp_path
    ):
        from nimbus.runs.storage import ARCHIVE_NAME, MANIFEST_NAME

        scope, view, link = TiltScope(delay=0.0), _View(), StubRelay()
        _tilt_command(fast_pause, scope, view, link, tmp_path, dict(SERIES),
                      sample_id=ARCHIVE_SAMPLE)

        cmd_id, status, reason = link.results[0]
        assert (cmd_id, status) == ("cmd_1", "done")
        run = _one_run(tmp_path)
        assert run.name in reason and reason.startswith("archived as run")
        assert (run / ARCHIVE_NAME).is_file()
        assert (run / MANIFEST_NAME).is_file()

        states = [s for s in view.states if s["kind"] == "tilt_series"]
        assert [s["i"] for s in states] == [0, 1, 2, 3, 3]
        assert [s["status"] for s in states] == [
            "running", "running", "running", "running", "done"]
        assert all(s["n"] == 3 for s in states)
        assert all(s["run_id"] == run.name for s in states)
        assert [round(s["alpha_deg"], 6) for s in states[:4]] == [
            -2.0, -2.0, 0.0, 2.0]
        assert [title for _, title in view.frames] == [
            "track 1/3", "track 2/3", "track 3/3"]
        assert ("set_beam_blanked", {"on": True}) in scope.calls

    def test_the_first_step_drives_the_stage_to_the_start_angle(
        self, fast_pause, instant_settle, tmp_path
    ):
        scope, view, link = TiltScope(delay=0.0), _View(), StubRelay()
        scope.alpha = np.deg2rad(10.0)
        _tilt_command(fast_pause, scope, view, link, tmp_path, dict(SERIES),
                      sample_id=ARCHIVE_SAMPLE)

        tilts = [kw["da"] for name, kw in scope.calls if name == "move_stage_by"]
        assert np.allclose(np.rad2deg(tilts), [-12.0, 2.0, 2.0])

    def test_the_archive_holds_one_step_per_tilt(
        self, fast_pause, instant_settle, tmp_path
    ):
        import json

        from nimbus.runs.storage import MANIFEST_NAME

        scope, view, link = TiltScope(delay=0.0), _View(), StubRelay()
        _tilt_command(fast_pause, scope, view, link, tmp_path, dict(SERIES),
                      sample_id=ARCHIVE_SAMPLE)

        run = _one_run(tmp_path)
        manifest = json.loads((run / MANIFEST_NAME).read_text())
        assert manifest["experiment"] == "tracked_tilt_series"
        assert manifest["complete"] is True
        assert len([kw for name, kw in scope.calls
                    if name == "acquire_haadf"]) == 3

    def test_without_a_sample_id_no_tilt_happens(
        self, fast_pause, instant_settle, tmp_path
    ):
        scope, view, link = TiltScope(delay=0.0), _View(), StubRelay()
        _tilt_command(fast_pause, scope, view, link, tmp_path, dict(SERIES))

        assert link.results[0] == (
            "cmd_1", "rejected", fast_pause.TILT_SERIES_NEEDS_SAMPLE_ID_REASON)
        assert view.states == [] and scope.calls == []
        assert list(tmp_path.iterdir()) == []

    def test_autofocus_without_a_focus_control_is_a_rejection(
        self, fast_pause, instant_settle, tmp_path
    ):
        scope, view, link = NoFocusScope(delay=0.0), _View(), StubRelay()
        _tilt_command(fast_pause, scope, view, link, tmp_path,
                      dict(SERIES, autofocus=True), sample_id=ARCHIVE_SAMPLE)

        cmd_id, status, reason = link.results[0]
        assert (cmd_id, status) == ("cmd_1", "rejected")
        assert reason == "autofocus=True requires a FocusControl microscope."
        assert view.states[-1]["status"] == "error"

    def test_a_busy_instrument_is_a_rejection_not_an_error(
        self, fast_pause, instant_settle, tmp_path
    ):
        scope = TiltScope(delay=0.0, busy_on="acquire_haadf")
        link = StubRelay()
        _tilt_command(fast_pause, scope, _View(), link, tmp_path, dict(SERIES),
                      sample_id=ARCHIVE_SAMPLE)

        assert link.results[0] == ("cmd_1", "rejected", BUSY_REASON)


class TestTiltSeriesAbort:
    @pytest.fixture(autouse=True)
    def _archive_stack(self):
        pytest.importorskip("zarr", reason="the working store needs zarr>=3")
        pytest.importorskip("h5py")

    def test_an_abort_between_tilts_leaves_a_partial_archive(
        self, fast_pause, instant_settle, tmp_path
    ):
        import json

        from nimbus.runs.storage import ARCHIVE_NAME, MANIFEST_NAME

        scope, view = TiltScope(delay=0.0), _View()
        link = StubRelay([
            [],
            [_cmd(2, "move_stage_by", dx_m=1e-7),
             _cmd(3, "abort_workflow")],
        ])
        _tilt_command(fast_pause, scope, view, link, tmp_path, dict(SERIES),
                      sample_id=ARCHIVE_SAMPLE)

        run = _one_run(tmp_path)
        assert (run / ARCHIVE_NAME).is_file()
        assert len([kw for name, kw in scope.calls
                    if name == "acquire_haadf"]) == 1
        manifest = json.loads((run / MANIFEST_NAME).read_text())
        # Partial on purpose: the frames it took are packaged and kept, but a
        # series stopped at tilt 1 of 3 must not read as a finished tomogram.
        assert manifest["complete"] is False

        assert link.results == [
            ("cmd_2", "rejected", fast_pause.WORKFLOW_RUNNING_REASON),
            ("cmd_3", "done", "tilt series aborted at tilt 1/3"),
            ("cmd_1", "done", f"aborted at tilt 1/3 — archived as run {run.name}"),
        ]
        states = [s for s in view.states if s["kind"] == "tilt_series"]
        assert states[-1] == {
            "kind": "tilt_series", "status": "aborted",
            "run_id": run.name, "i": 1, "n": 3,
        }

    def test_a_displaced_relay_is_not_an_abort(
        self, fast_pause, instant_settle, tmp_path
    ):
        class _Displaced(StubRelay):
            displaced = True

        scope, view, link = TiltScope(delay=0.0), _View(), _Displaced()
        _tilt_command(fast_pause, scope, view, link, tmp_path, dict(SERIES),
                      sample_id=ARCHIVE_SAMPLE)

        assert link.polls == 0
        assert view.states[-1]["status"] == "done"
        assert len([kw for name, kw in scope.calls
                    if name == "acquire_haadf"]) == 3


# -- live scan settings -----------------------------------------------------


class TestSetScanValidation:
    def test_either_setting_alone_is_enough(self):
        assert validate_params("set_scan", {"dwell_us": 4.0}) is None
        assert validate_params("set_scan", {"size": 1024}) is None
        assert validate_params("set_scan", {"dwell_us": 4.0, "size": 256}) is None

    def test_an_empty_change_is_not_a_change(self):
        reason = validate_params("set_scan", {})
        assert reason == "one of dwell_us, size is required"

    @pytest.mark.parametrize("dwell", [0.0, 65.0])
    def test_the_dwell_is_bounded_like_an_acquire(self, dwell):
        reason = validate_params("set_scan", {"dwell_us": dwell})
        assert reason is not None and "dwell_us must be between" in reason
        assert reason == validate_params("acquire_frame", {"dwell_us": dwell})

    @pytest.mark.parametrize("size", [640, 512.0, True])
    def test_the_size_is_one_the_scanner_has(self, size):
        reason = validate_params("set_scan", {"size": size})
        assert reason is not None and "size must be" in reason
        assert reason == validate_params("acquire_frame", {"size": size})

    def test_a_stale_view_is_no_reason_to_refuse_it(self):
        plane = _plane()
        plane.claim(**PEN)
        status, _body = _submit(
            plane, kind="set_scan", params={"dwell_us": 4.0}, frame_id=1,
            latest_frame_id=99, latest_frame_age=STALE_AFTER + 600,
        )
        assert status == 200


class TestSetScan:
    def test_it_moves_what_the_next_frame_is_taken_at(self, fast_pause):
        scope = StubScope(delay=0.0)
        relay = StubRelay([[_cmd(1, "set_scan", dwell_us=4.0, size=256)]])
        attend(scope, address=_free_address(), relay=relay, dwell=1e-6,
               shape=(8, 8), max_seconds=0.3, poll_wait=0.0,
               publish_stage=False)

        acquires = [kw for name, kw in scope.calls if name == "acquire_haadf"]
        assert acquires[0]["shape"] == (8, 8)
        assert acquires[0]["dwell"] == 1e-6
        assert acquires[-1]["shape"] == (256, 256)
        assert acquires[-1]["dwell"] == pytest.approx(4e-6)
        assert relay.results[0][:2] == ("cmd_1", "done")
        assert "4 µs" in relay.results[0][2] and "256" in relay.results[0][2]

    def test_the_new_settings_are_published_for_every_tab(self, fast_pause):
        view, link, state = _View(), StubRelay(), fast_pause._LoopState(
            dwell=1e-6, shape=(512, 512))
        fast_pause._run_one(
            StubScope(delay=0.0), view, link,
            _cmd(1, "set_scan", dwell_us=8.0, size=1024),
            dwell=1e-6, shape=(512, 512), offset=(0.0, 0.0), caps={},
            state=state,
        )
        assert [s for s in view.states if s["kind"] == "scan"] == [
            {"kind": "scan", "dwell_us": 8.0, "size": 1024}]
        assert state.scan_shape == (1024, 1024)
        assert state.scan_dwell == pytest.approx(8e-6)
        assert view.dwell_us == 8.0

    def test_one_field_alone_leaves_the_other_where_it_was(self, fast_pause):
        view, link = _View(), StubRelay()
        state = fast_pause._LoopState(dwell=1e-6, shape=(512, 512))
        fast_pause._run_one(
            StubScope(delay=0.0), view, link, _cmd(1, "set_scan", size=256),
            dwell=1e-6, shape=(512, 512), offset=(0.0, 0.0), caps={},
            state=state,
        )
        assert state.scan_shape == (256, 256)
        assert state.scan_dwell == pytest.approx(1e-6)

    def test_a_reload_hears_the_settings_again(self, monkeypatch, fast_pause):
        states = _states(monkeypatch)
        attend(StubScope(delay=0.0), address=_free_address(),
               relay=StubRelay(), dwell=2e-6, shape=(8, 8), max_seconds=0.2,
               poll_wait=0.0, publish_stage=False)
        scan = [s for s in states if s["kind"] == "scan"]
        assert scan and scan[0] == {"kind": "scan", "dwell_us": 2.0, "size": 8}


# -- teach pass and teach-then-track ----------------------------------------


TEACH = {
    "alpha_start_deg": -2.0,
    "alpha_end_deg": 2.0,
    "anchor_step_deg": 2.0,
    "autofocus": False,
}


class TeachScope(TiltScope):
    def __init__(self, drift_m_per_deg: float = 0.0, **kw) -> None:
        super().__init__(**kw)
        self.x = 0.0
        self.y = 0.0
        self.df = 0.0
        self.drift_m_per_deg = float(drift_m_per_deg)

    def get_stage_position(self) -> StagePosition:
        return StagePosition(self.x, self.y, 0.0, self.alpha, 0.0)

    def get_defocus(self) -> float:
        return self.df

    def set_defocus(self, df_m) -> float:
        self._record("set_defocus", df_m=df_m)
        self.df = float(df_m)
        return self.df

    def change_defocus(self, df_m) -> float:
        self._record("change_defocus", df_m=df_m)
        self.df += float(df_m)
        return self.df

    def move_stage_by(self, dx=0.0, dy=0.0, dz=0.0, da=0.0, db=0.0, speed=None):
        self._record("move_stage_by", dx=dx, dy=dy, dz=dz, da=da)
        self.x += float(dx)
        self.y += float(dy)
        self.alpha += float(da)
        if da:
            self.x += self.drift_m_per_deg * float(np.rad2deg(da))
        return self.get_stage_position()


def _teach_command(module, scope, view, link, tmp_path, params, **kw):
    state = kw.pop("state", None) or module._LoopState()
    module._run_one(
        scope, view, link, _cmd(1, "teach_pass", **params),
        dwell=1e-6, shape=(32, 32), offset=(0.0, 0.0),
        caps=probe_capabilities(scope), state=state,
        data_root=tmp_path, frame=_eds_frame(), **kw,
    )
    return state


def _track_command(module, scope, view, link, tmp_path, params, **kw):
    state = kw.pop("state", None) or module._LoopState()
    module._run_one(
        scope, view, link, _cmd(2, "tilt_series", **params),
        dwell=1e-6, shape=(32, 32), offset=(0.0, 0.0),
        caps=probe_capabilities(scope), state=state,
        data_root=tmp_path, frame=_eds_frame(), **kw,
    )
    return state


class TestTeachPassParameters:
    def test_a_pass_needs_a_range_and_an_anchor_step(self):
        assert validate_params("teach_pass", dict(TEACH)) is None
        for field in ("alpha_start_deg", "alpha_end_deg", "anchor_step_deg"):
            params = dict(TEACH)
            params.pop(field)
            assert validate_params("teach_pass", params) == f"{field} is required"

    @pytest.mark.parametrize("step", [0.5, 20.5])
    def test_an_anchor_step_is_bounded(self, step):
        reason = validate_params("teach_pass", dict(TEACH, anchor_step_deg=step))
        assert reason is not None and "anchor_step_deg must be between" in reason

    @pytest.mark.parametrize("alpha", [-80.5, 80.5])
    def test_an_anchor_past_the_holder_is_refused(self, alpha):
        reason = validate_params("teach_pass", dict(TEACH, alpha_end_deg=alpha))
        assert reason is not None and "alpha_end_deg must be between" in reason

    def test_too_many_anchors_are_refused(self):
        params = dict(TEACH, alpha_start_deg=-80.0, alpha_end_deg=80.0,
                      anchor_step_deg=1.0)
        assert len(teach_alphas_deg(params)) == 161
        reason = validate_params("teach_pass", params)
        assert reason is not None
        assert f"at most {MAX_ANCHORS} allowed" in reason
        assert validate_params(
            "teach_pass", dict(params, anchor_step_deg=2.0)) is None

    def test_both_dwells_are_bounded(self):
        assert validate_params(
            "teach_pass", dict(TEACH, dwell_us=8.0, af_dwell_us=0.5)) is None
        reason = validate_params("teach_pass", dict(TEACH, af_dwell_us=65.0))
        assert reason is not None and "af_dwell_us must be between" in reason

    def test_autofocus_is_a_bool_or_nothing(self):
        assert validate_params("teach_pass", dict(TEACH, autofocus=True)) is None
        reason = validate_params("teach_pass", dict(TEACH, autofocus=1))
        assert reason is not None and "autofocus must be true or false" in reason

    def test_the_series_takes_a_teach_flag_and_a_focusing_dwell(self):
        assert validate_params(
            "tilt_series", dict(SERIES, use_teach=True, af_dwell_us=0.5)) is None
        reason = validate_params("tilt_series", dict(SERIES, use_teach="yes"))
        assert reason is not None and "use_teach must be true or false" in reason
        reason = validate_params("tilt_series", dict(SERIES, af_dwell_us=0.0))
        assert reason is not None and "af_dwell_us must be between" in reason

    def test_a_pass_needs_the_tilt_capability(self):
        plane = _plane()
        plane.claim(**PEN)
        plane.set_capabilities({"tilt_series": False})
        status, body = _submit(plane, kind="teach_pass", params=dict(TEACH))
        assert status == 409 and "tilt_series" in body["reason"]
        plane.set_capabilities({"tilt_series": True})
        assert _submit(plane, kind="teach_pass", params=dict(TEACH))[0] == 200

    def test_the_busy_declaration_covers_every_anchor(self, fast_pause):
        view = _View()
        link = StubRelay([[_cmd(1, "teach_pass", **dict(TEACH, autofocus=True))]])
        fast_pause._relay_once(
            NoFocusScope(delay=0.0), view, link, offset=(0.0, 0.0),
            caps={}, state=fast_pause._LoopState(dwell=1e-6, shape=(32, 32)),
            budget=None, t0=time.monotonic(), tick=time.monotonic(),
            poll_wait=0.0, caps_unheard=False,
        )
        busy = [s for s in view.states if s["kind"] == "busy"][0]
        assert busy["command"] == "teach_pass"
        assert busy["expected_s"] == 3 * (
            fast_pause.TEACH_SETTLE_S + fast_pause.TEACH_FRAME_S
            + fast_pause.TEACH_AUTOFOCUS_S
        )


class TestTeachPassCommand:
    @pytest.fixture(autouse=True)
    def _archive_stack(self):
        pytest.importorskip("zarr", reason="the working store needs zarr>=3")
        pytest.importorskip("h5py")

    def test_without_a_sample_id_no_anchor_is_taught(
        self, fast_pause, instant_settle, tmp_path
    ):
        scope, view, link = TeachScope(delay=0.0), _View(), StubRelay()
        state = _teach_command(fast_pause, scope, view, link, tmp_path,
                               dict(TEACH))

        assert link.results[0] == (
            "cmd_1", "rejected", fast_pause.TEACH_PASS_NEEDS_SAMPLE_ID_REASON)
        assert view.states == [] and scope.calls == []
        assert state.teach is None
        assert list(tmp_path.iterdir()) == []

    def test_a_completed_pass_retains_the_model_and_says_so(
        self, fast_pause, instant_settle, tmp_path
    ):
        scope, view, link = TeachScope(delay=0.0), _View(), StubRelay()
        view.mag_kx = 160.0
        state = _teach_command(fast_pause, scope, view, link, tmp_path,
                               dict(TEACH), sample_id=ARCHIVE_SAMPLE)

        run = _one_run(tmp_path)
        cmd_id, status, reason = link.results[0]
        assert (cmd_id, status) == ("cmd_1", "done")
        assert reason == f"taught 3 anchors — archived as run {run.name}"

        assert state.teach is not None
        assert state.teach["run_id"] == run.name
        assert state.teach["direction"] == "up"
        assert state.teach["n_anchors"] == 3
        assert (state.teach["alpha_min_deg"], state.teach["alpha_max_deg"]) == (
            -2.0, 2.0)
        assert state.teach["mag_kx"] == 160.0
        assert len(state.teach["model"].samples) == 3

        model_states = [s for s in view.states if s["kind"] == "teach_model"]
        assert model_states[-1] == {
            "kind": "teach_model", "run_id": run.name, "n_anchors": 3,
            "alpha_min_deg": -2.0, "alpha_max_deg": 2.0, "direction": "up",
            "taught_at": state.teach["taught_at"], "mag_kx": 160.0,
        }

    def test_every_anchor_is_heard_from_more_than_once(
        self, fast_pause, instant_settle, tmp_path
    ):
        scope, view, link = TeachScope(delay=0.0), _View(), StubRelay()
        _teach_command(fast_pause, scope, view, link, tmp_path, dict(TEACH),
                       sample_id=ARCHIVE_SAMPLE)

        teach = [s for s in view.states if s["kind"] == "teach"]
        assert len(teach) >= 3 * 3
        assert teach[-1]["status"] == "done"
        assert all(s["n"] == 3 for s in teach)
        assert [s["i"] for s in teach][-1] == 3
        assert sorted({round(s["alpha_deg"], 6) for s in teach
                       if s["alpha_deg"] is not None}) == [-2.0, 0.0, 2.0]

    def test_an_abort_at_an_anchor_discards_the_model(
        self, fast_pause, instant_settle, tmp_path
    ):
        import json

        from nimbus.runs.storage import MANIFEST_NAME

        scope, view = TeachScope(delay=0.0), _View()
        link = StubRelay([
            [],
            [_cmd(2, "move_stage_by", dx_m=1e-7), _cmd(3, "abort_workflow")],
        ])
        state = _teach_command(fast_pause, scope, view, link, tmp_path,
                               dict(TEACH), sample_id=ARCHIVE_SAMPLE)

        run = _one_run(tmp_path)
        assert link.results == [
            ("cmd_2", "rejected", fast_pause.WORKFLOW_RUNNING_REASON),
            ("cmd_3", "done", "teach pass aborted at anchor 1/3"),
            ("cmd_1", "done",
             f"aborted at anchor 1/3 — archived as run {run.name}, and the "
             "partial model was discarded"),
        ]
        manifest = json.loads((run / MANIFEST_NAME).read_text())
        assert manifest["experiment"] == "teach_pass"
        assert manifest["complete"] is False

        assert state.teach is None
        assert [s for s in view.states if s["kind"] == "teach_model"] == []
        assert [s for s in view.states if s["kind"] == "teach"][-1]["status"] == (
            "aborted")

    def test_a_discarded_model_leaves_use_teach_with_nothing(
        self, fast_pause, instant_settle, tmp_path
    ):
        scope, view = TeachScope(delay=0.0), _View()
        link = StubRelay([[], [_cmd(3, "abort_workflow")]])
        state = _teach_command(fast_pause, scope, view, link, tmp_path,
                               dict(TEACH), sample_id=ARCHIVE_SAMPLE)

        link2 = StubRelay()
        _track_command(fast_pause, scope, view, link2, tmp_path,
                       dict(SERIES, use_teach=True), state=state,
                       sample_id=ARCHIVE_SAMPLE)
        assert link2.results[0] == (
            "cmd_2", "rejected", fast_pause.NO_TEACH_MODEL_REASON)

    def test_the_alignment_frames_run_at_the_probe_dwell(
        self, fast_pause, instant_settle, tmp_path
    ):
        scope, view, link = TeachScope(delay=0.0), _View(), StubRelay()
        _teach_command(
            fast_pause, scope, view, link, tmp_path,
            dict(TEACH, autofocus=False, dwell_us=8.0, af_dwell_us=0.5),
            sample_id=ARCHIVE_SAMPLE,
        )
        assert link.results[0][1] == "done"
        dwells = {round(kw["dwell"] * 1e6, 3)
                  for name, kw in scope.calls if name == "acquire_haadf"}
        assert 0.5 in dwells and 8.0 in dwells

    def test_without_a_probe_dwell_they_keep_the_acquisition_dwell(
        self, fast_pause, instant_settle, tmp_path
    ):
        scope, view, link = TeachScope(delay=0.0), _View(), StubRelay()
        _teach_command(
            fast_pause, scope, view, link, tmp_path,
            dict(TEACH, autofocus=False, dwell_us=8.0),
            sample_id=ARCHIVE_SAMPLE,
        )
        assert link.results[0][1] == "done"
        dwells = {round(kw["dwell"] * 1e6, 3)
                  for name, kw in scope.calls if name == "acquire_haadf"}
        assert dwells == {8.0}

    def test_the_focusing_dwell_is_not_the_acquisition_dwell(
        self, fast_pause, instant_settle, tmp_path
    ):
        scope, view, link = TeachScope(delay=0.0), _View(), StubRelay()
        _teach_command(
            fast_pause, scope, view, link, tmp_path,
            dict(TEACH, autofocus=True, dwell_us=8.0, af_dwell_us=0.5),
            sample_id=ARCHIVE_SAMPLE,
        )
        assert link.results[0][1] == "done"
        dwells = {round(kw["dwell"] * 1e6, 3)
                  for name, kw in scope.calls if name == "acquire_haadf"}
        assert 0.5 in dwells and 8.0 in dwells


class ReviewRelay(StubRelay):
    """StubRelay whose exhausted script ends the wait instead of hanging it —
    a handoff never times out, so a mistimed test must fail rather than spin."""

    def poll(self, wait: float = 0.0) -> list[dict]:
        if not self.batches:
            raise SystemExit("the review wait ran out of scripted commands")
        return super().poll(wait)


class NoFocusTeachScope(TeachScope):
    change_defocus = None


class BlankingTeachScope(TeachScope):
    def __init__(self, **kw) -> None:
        super().__init__(**kw)
        self.blanked = False

    def get_beam_blanked(self) -> bool:
        return self.blanked

    def set_beam_blanked(self, blanked):
        self._record("set_beam_blanked", on=blanked)
        self.blanked = bool(blanked)
        return self.blanked


def _verdict(n: int, verdict: str, i: int = 1, **params) -> dict:
    return _cmd(n, "teach_review", verdict=verdict, i=i, **params)


REVIEW = dict(TEACH, review=True)


class TestTeachReviewParameters:
    def test_a_verdict_is_one_of_the_five(self):
        assert validate_params(
            "teach_review", {"verdict": "accept", "i": 1}) is None
        assert validate_params("teach_review", {}) == "verdict is required"
        reason = validate_params("teach_review", {"verdict": "confirm"})
        assert reason is not None and "verdict must be one of" in reason
        assert all(v in reason for v in TEACH_VERDICTS)

    def test_a_nudge_carries_a_defocus_delta(self):
        assert validate_params(
            "teach_review",
            {"verdict": "nudge", "delta_m": 1e-7, "i": 1}) is None
        assert validate_params("teach_review", {"verdict": "nudge"}) == (
            "delta_m is required for a nudge verdict")
        reason = validate_params(
            "teach_review", {"verdict": "nudge", "delta_m": "a bit"})
        assert reason is not None and "delta_m must be a finite number" in reason

    def test_a_verdict_must_name_the_anchor_it_judges(self):
        assert validate_params("teach_review", {"verdict": "accept"}) == (
            "i is required — a verdict must name the anchor it judges")

    def test_a_verdict_may_name_the_run_it_answers(self):
        assert validate_params(
            "teach_review",
            {"verdict": "accept", "i": 1, "run_id": "run_0007"}) is None
        reason = validate_params(
            "teach_review", {"verdict": "accept", "i": 1, "run_id": " "})
        assert reason == "run_id must be a non-empty string, got ' '"

    def test_a_verdict_may_name_the_anchor_it_judges(self):
        assert validate_params(
            "teach_review", {"verdict": "accept", "i": 2}) is None

        reason = validate_params("teach_review", {"verdict": "accept", "i": 0})
        assert reason == "i must be 1 or greater, got 0"
        reason = validate_params("teach_review", {"verdict": "accept", "i": "2"})
        assert reason == "i must be an integer, got '2'"

    def test_the_pass_takes_a_review_flag(self):
        assert validate_params("teach_pass", dict(TEACH, review=True)) is None
        reason = validate_params("teach_pass", dict(TEACH, review="yes"))
        assert reason is not None and "review must be true or false" in reason

    def test_a_verdict_needs_the_pen_and_the_tilt_capability(self):
        plane = _plane()
        assert _submit(
            plane, kind="teach_review",
            params={"verdict": "accept", "i": 1},
        )[1]["reason"] == NO_PEN_REASON
        plane.claim(**PEN)
        plane.set_capabilities({"tilt_series": False})
        status, body = _submit(plane, kind="teach_review",
                               params={"verdict": "accept", "i": 1})
        assert status == 409 and "tilt_series" in body["reason"]
        plane.set_capabilities({"tilt_series": True})
        assert _submit(plane, kind="teach_review",
                       params={"verdict": "accept", "i": 1})[0] == 200

    def test_a_verdict_is_not_held_back_by_a_stale_view(self):
        plane = _plane()
        plane.claim(**PEN)
        plane.set_capabilities({"tilt_series": True})
        status, _body = _submit(
            plane, kind="teach_review", params={"verdict": "accept", "i": 1},
            frame_id=None, latest_frame_id=None, latest_frame_age=None,
        )
        assert status == 200


AWAITING_TEACH = {
    "kind": "teach", "status": "awaiting", "i": 1, "n": 3, "alpha_deg": -2.0,
    "run_id": "run_0007", "attempt": 1, "focus_score": 0.5, "defocus_m": None,
    "verdicts": list(TEACH_VERDICTS),
}


class TestTeachReviewStaleFrames:
    def _drive(self, plane, **kw):
        args = {"kind": "move_stage_by", "params": {"dx_m": 1e-7},
                "frame_id": 7, "latest_frame_id": 7,
                "latest_frame_age": STALE_AFTER + 30.0}
        args.update(kw)
        return _submit(plane, **args)

    def _awaiting_plane(self):
        plane = _plane()
        plane.claim(**PEN)
        plane.set_teach(dict(AWAITING_TEACH))
        return plane

    def test_the_stage_may_be_driven_against_an_anchor_older_than_the_guard(
        self,
    ):
        plane = self._awaiting_plane()
        assert plane.teach_awaiting is True
        for kind, params in (
            ("move_stage_by", {"dx_m": 1e-7}),
            ("move_stage_z", {"dz_m": 1e-7}),
            ("add_beam_shift", {"dx_m": 1e-7, "dy_m": 0.0}),
        ):
            assert self._drive(plane, kind=kind, params=params)[0] == 200

    def test_the_guard_comes_back_when_the_anchor_resolves(self):
        plane = self._awaiting_plane()
        assert self._drive(plane)[0] == 200
        plane.set_teach(dict(AWAITING_TEACH, status="running"))
        assert plane.teach_awaiting is False
        status, body = self._drive(plane)
        assert status == 409 and "stale frame" in body["reason"]

    def test_kernel_loss_clears_the_exemption(self):
        plane = self._awaiting_plane()
        assert self._drive(plane)[0] == 200
        plane.mark_kernel_lost()
        assert plane.teach_awaiting is False
        status, body = self._drive(plane)
        assert status == 409 and "stale frame" in body["reason"]

    def test_nothing_but_the_drive_kinds_is_exempted(self):
        plane = self._awaiting_plane()
        plane.set_capabilities({"eds_point": True, "tilt_series": True})
        status, body = self._drive(
            plane, kind="point_eds", params={"x_px": 4.0, "y_px": 4.0})
        assert status == 409 and "stale frame" in body["reason"]
        status, body = self._drive(
            plane, kind="teach_pass", params=dict(TEACH))
        assert status == 409 and "stale frame" in body["reason"]

    def test_an_awaiting_publication_sets_the_flag_on_its_way_to_the_browser(
        self,
    ):
        pytest.importorskip("fastapi", reason="companion extra not installed")
        from nimbus.companion.server import _Hub, _handle

        hub = _Hub()
        _handle(hub, [b"state", json.dumps(dict(AWAITING_TEACH)).encode()])
        assert hub.control.teach_awaiting is True
        assert hub.last_state is None

        _handle(hub, [b"state", json.dumps(
            dict(AWAITING_TEACH, status="running")).encode()])
        assert hub.control.teach_awaiting is False

    def test_the_exemption_covers_the_whole_staleness_guard(self):
        plane = self._awaiting_plane()
        assert self._drive(plane, latest_frame_age=1.0)[0] == 200
        assert self._drive(plane, latest_frame_id=9)[0] == 200
        assert self._drive(plane, latest_frame_id=None)[0] == 200


class TestTeachReviewCommand:
    @pytest.fixture(autouse=True)
    def _archive_stack(self):
        pytest.importorskip("zarr", reason="the working store needs zarr>=3")
        pytest.importorskip("h5py")

    def test_a_verdict_with_no_anchor_awaiting_is_refused(
        self, fast_pause, tmp_path
    ):
        scope, view, link = TeachScope(delay=0.0), _View(), StubRelay()
        fast_pause._run_one(
            scope, view, link, _verdict(1, "accept"),
            dwell=1e-6, shape=(32, 32), offset=(0.0, 0.0),
            caps=probe_capabilities(scope), state=fast_pause._LoopState(),
            data_root=tmp_path, sample_id=ARCHIVE_SAMPLE,
        )
        assert link.results == [
            ("cmd_1", "rejected", fast_pause.NO_TEACH_REVIEW_REASON)]
        assert scope.calls == []

    def test_a_pass_without_the_flag_never_awaits(
        self, fast_pause, instant_settle, tmp_path
    ):
        scope, view, link = TeachScope(delay=0.0), _View(), StubRelay()
        state = _teach_command(fast_pause, scope, view, link, tmp_path,
                               dict(TEACH), sample_id=ARCHIVE_SAMPLE)

        assert link.results[0][1] == "done"
        assert [s for s in view.states
                if s["kind"] == "teach" and s["status"] == "awaiting"] == []
        assert state.teach is not None

    def test_every_anchor_publishes_what_is_on_offer(
        self, fast_pause, instant_settle, tmp_path
    ):
        scope, view = TeachScope(delay=0.0), _View()
        link = ReviewRelay([
            [], [_verdict(2, "accept", i=1)],
            [], [_verdict(3, "accept", i=2)],
            [], [_verdict(4, "accept", i=3)],
        ])
        state = _teach_command(fast_pause, scope, view, link, tmp_path,
                               dict(REVIEW), sample_id=ARCHIVE_SAMPLE)

        awaiting = [s for s in view.states
                    if s["kind"] == "teach" and s["status"] == "awaiting"]
        assert [s["i"] for s in awaiting] == [1, 2, 3]
        assert all(s["n"] == 3 and s["attempt"] == 1 for s in awaiting)
        assert [round(s["alpha_deg"], 6) for s in awaiting] == [-2.0, 0.0, 2.0]
        assert all(s["verdicts"] == list(TEACH_VERDICTS) for s in awaiting)
        assert all(s["defocus_m"] == 0.0 for s in awaiting)
        assert all(isinstance(s["focus_score"], float) for s in awaiting)
        assert all(s["run_id"] == state.teach["run_id"] for s in awaiting)
        assert link.results[:3] == [
            ("cmd_2", "done", "verdict accepted — recording anchor 1/3"),
            ("cmd_3", "done", "verdict accepted — recording anchor 2/3"),
            ("cmd_4", "done", "verdict accepted — recording anchor 3/3"),
        ]

    def test_a_verdict_for_another_anchor_is_refused(
        self, fast_pause, instant_settle, tmp_path
    ):
        scope, view = TeachScope(delay=0.0), _View()
        link = ReviewRelay([
            [], [_verdict(2, "accept", i=3)], [_verdict(3, "accept", i=1)],
            [], [_verdict(4, "accept", i=2)],
            [], [_verdict(5, "abort", i=3)],
        ])
        _teach_command(fast_pause, scope, view, link, tmp_path, dict(REVIEW),
                       sample_id=ARCHIVE_SAMPLE)

        assert link.results[0] == (
            "cmd_2", "rejected",
            "the pass is on anchor 1/3, not anchor 3 — look, then act",
        )
        assert link.results[1] == (
            "cmd_3", "done", "verdict accepted — recording anchor 1/3")

    def test_a_malformed_verdict_leaves_the_anchor_awaiting(
        self, fast_pause, instant_settle, tmp_path
    ):
        scope, view = TeachScope(delay=0.0), _View()
        link = ReviewRelay([
            [], [_verdict(2, "nudge")], [_verdict(3, "accept", i=1)],
            [], [_verdict(4, "abort", i=2)],
        ])
        _teach_command(fast_pause, scope, view, link, tmp_path, dict(REVIEW),
                       sample_id=ARCHIVE_SAMPLE)

        assert link.results[0] == (
            "cmd_2", "rejected",
            "invalid parameters — delta_m is required for a nudge verdict",
        )
        assert link.results[1] == (
            "cmd_3", "done", "verdict accepted — recording anchor 1/3")

    def test_a_nudge_moves_the_focus_and_asks_again(
        self, fast_pause, instant_settle, tmp_path
    ):
        scope, view = TeachScope(delay=0.0), _View()
        link = ReviewRelay([
            [], [_verdict(2, "nudge", delta_m=1.2e-7)],
            [_verdict(3, "accept", i=1)],
            [], [_verdict(4, "accept", i=2)],
            [], [_verdict(5, "accept", i=3)],
        ])
        state = _teach_command(fast_pause, scope, view, link, tmp_path,
                               dict(REVIEW), sample_id=ARCHIVE_SAMPLE)

        assert link.results[0] == (
            "cmd_2", "done", "verdict accepted — nudging anchor 1/3 by +120 nm")
        assert [kw["df_m"] for name, kw in scope.calls
                if name == "change_defocus"] == [1.2e-7]
        assert link.results[-1][1] == "done"

        awaiting = [s for s in view.states
                    if s["kind"] == "teach" and s["status"] == "awaiting"]
        assert [(s["i"], s["attempt"]) for s in awaiting] == [
            (1, 1), (1, 2), (2, 1), (3, 1)]
        assert state.teach is not None and state.teach["n_anchors"] == 3
        assert state.teach["model"].samples[0].defocus_m == pytest.approx(1.2e-7)

    def test_a_retake_reacquires_the_anchor_frame(
        self, fast_pause, instant_settle, tmp_path
    ):
        plain, view = TeachScope(delay=0.0), _View()
        _teach_command(
            fast_pause, plain, view, ReviewRelay([
                [], [_verdict(2, "accept", i=1)],
                [], [_verdict(3, "accept", i=2)],
                [], [_verdict(4, "accept", i=3)],
            ]), tmp_path / "plain", dict(REVIEW), sample_id=ARCHIVE_SAMPLE)

        scope, view = TeachScope(delay=0.0), _View()
        link = ReviewRelay([
            [], [_verdict(2, "retake")], [_verdict(3, "accept", i=1)],
            [], [_verdict(4, "accept", i=2)],
            [], [_verdict(5, "accept", i=3)],
        ])
        _teach_command(fast_pause, scope, view, link, tmp_path, dict(REVIEW),
                       sample_id=ARCHIVE_SAMPLE)

        assert link.results[0] == (
            "cmd_2", "done", "verdict accepted — retaking anchor 1/3")
        assert scope.frames == plain.frames + 1

    def test_the_beam_is_blanked_for_the_wait_and_put_back_after(
        self, fast_pause, instant_settle, tmp_path
    ):
        scope, view = BlankingTeachScope(delay=0.0), _View()
        link = ReviewRelay([
            [], [_verdict(2, "retake")], [_verdict(3, "accept", i=1)],
            [], [_verdict(4, "accept", i=2)],
            [], [_verdict(5, "accept", i=3)],
        ])
        _teach_command(fast_pause, scope, view, link, tmp_path, dict(REVIEW),
                       sample_id=ARCHIVE_SAMPLE)

        blanks = [kw["on"] for name, kw in scope.calls
                  if name == "set_beam_blanked"]
        assert blanks[:4] == [True, False, True, False]
        assert scope.blanked is True

    def test_focus_verdicts_are_not_offered_to_a_client_that_cannot_focus(
        self, fast_pause, instant_settle, tmp_path
    ):
        scope, view = NoFocusTeachScope(delay=0.0), _View()
        link = ReviewRelay([
            [], [_verdict(2, "nudge", delta_m=1e-7)],
            [_verdict(3, "accept", i=1)],
            [], [_verdict(4, "accept", i=2)],
            [], [_verdict(5, "accept", i=3)],
        ])
        _teach_command(fast_pause, scope, view, link, tmp_path, dict(REVIEW),
                       sample_id=ARCHIVE_SAMPLE)

        assert link.results[0] == (
            "cmd_2", "rejected", fast_pause.TEACH_REVIEW_NO_FOCUS_REASON)
        awaiting = [s for s in view.states
                    if s["kind"] == "teach" and s["status"] == "awaiting"]
        assert all(s["verdicts"] == ["accept", "retake", "abort"]
                   for s in awaiting)

    def test_the_stage_may_be_driven_while_an_anchor_awaits(
        self, fast_pause, instant_settle, tmp_path
    ):
        scope, view = TeachScope(delay=0.0), _View()
        link = ReviewRelay([
            [],
            [_cmd(2, "move_stage_by", dx_m=3e-7),
             _cmd(3, "change_defocus", delta_m=1e-7),
             _cmd(4, "eds_map", x0_px=0, y0_px=0, x1_px=8, y1_px=8)],
            [_verdict(5, "accept"), _cmd(6, "move_stage_by", dx_m=1e-7)],
            [], [_verdict(7, "abort", i=2)],
        ])
        _teach_command(fast_pause, scope, view, link, tmp_path, dict(REVIEW),
                       sample_id=ARCHIVE_SAMPLE)

        assert link.results[4] == (
            "cmd_6", "rejected", fast_pause.WORKFLOW_RUNNING_REASON)
        assert link.results[0] == ("cmd_2", "done", None)
        assert link.results[1] == (
            "cmd_3", "rejected", fast_pause.TEACH_REVIEW_DEFOCUS_REASON)
        assert link.results[2] == (
            "cmd_4", "rejected", fast_pause.TEACH_REVIEW_BUSY_REASON)
        assert ("move_stage_by", {"dx": 3e-7, "dy": 0.0, "dz": 0.0, "da": 0.0}
                ) in scope.calls
        assert not any(name == "change_defocus" for name, _kw in scope.calls)
        anchor_one = [s for s in view.states
                      if s["kind"] == "teach" and s["status"] == "awaiting"
                      and s["i"] == 1]
        assert len(anchor_one) == 2

    def test_a_verdict_for_another_run_is_refused(
        self, fast_pause, instant_settle, tmp_path
    ):
        scope, view = TeachScope(delay=0.0), _View()
        link = ReviewRelay([
            [], [_verdict(2, "accept", run_id="run_of_yesterday")],
            [_verdict(3, "accept")],
            [], [_verdict(4, "abort", i=2)],
        ])
        state = _teach_command(fast_pause, scope, view, link, tmp_path,
                               dict(REVIEW), sample_id=ARCHIVE_SAMPLE)

        run = _one_run(tmp_path)
        assert link.results[0] == (
            "cmd_2", "rejected",
            f"that verdict answers run run_of_yesterday — this pass is run "
            f"{run.name}",
        )
        assert link.results[1][1] == "done"
        assert state.teach is None

    def test_a_verdict_naming_this_run_is_honoured(
        self, fast_pause, instant_settle, tmp_path
    ):
        scope, view = TeachScope(delay=0.0), _View()
        awaiting: list[dict] = []

        class _EchoView(_View):
            def publish_state(self, kind, **fields) -> None:
                super().publish_state(kind, **fields)
                if kind == "teach" and fields.get("status") == "awaiting":
                    awaiting.append(fields)
                    link.batches.append(
                        [_verdict(10 + len(awaiting), "accept",
                                  i=fields["i"], run_id=fields["run_id"])]
                    )
                    link.batches.append([])

        view = _EchoView()
        link = ReviewRelay([[]])
        state = _teach_command(fast_pause, scope, view, link, tmp_path,
                               dict(REVIEW), sample_id=ARCHIVE_SAMPLE)

        assert [row[1] for row in link.results] == ["done"] * 4
        assert state.teach is not None and state.teach["n_anchors"] == 3

    def test_an_abort_in_the_batch_beats_a_verdict_beside_it(
        self, fast_pause, instant_settle, tmp_path
    ):
        scope, view = TeachScope(delay=0.0), _View()
        link = ReviewRelay([
            [], [_verdict(2, "accept"), _cmd(3, "abort_workflow")],
        ])
        state = _teach_command(fast_pause, scope, view, link, tmp_path,
                               dict(REVIEW), sample_id=ARCHIVE_SAMPLE)

        assert link.results[0] == (
            "cmd_2", "rejected", fast_pause.WORKFLOW_RUNNING_REASON)
        assert link.results[1] == (
            "cmd_3", "done", "teach pass aborted at anchor 1/3")
        assert state.teach is None

    def test_a_relay_displaced_mid_batch_executes_none_of_it(
        self, fast_pause, instant_settle, tmp_path
    ):
        class DisplacedBatch(ReviewRelay):
            def poll(self, wait: float = 0.0) -> list[dict]:
                rows = super().poll(wait)
                if rows:
                    self.displaced = True
                return rows

        scope, view = TeachScope(delay=0.0), _View()
        link = DisplacedBatch([[], [_cmd(2, "move_stage_by", dx_m=3e-7)]])
        link.displaced = False
        state = _teach_command(fast_pause, scope, view, link, tmp_path,
                               dict(REVIEW), sample_id=ARCHIVE_SAMPLE)

        assert not any(kw.get("dx") == 3e-7 for name, kw in scope.calls
                       if name == "move_stage_by")
        assert link.results == [("cmd_1", "done", link.results[0][2])]
        assert state.teach is None

    def test_a_verdict_that_the_scope_refuses_errors_the_pass(
        self, fast_pause, instant_settle, tmp_path
    ):
        scope, view = TeachScope(delay=0.0, raises_on="change_defocus"), _View()
        link = ReviewRelay([[], [_verdict(2, "nudge", delta_m=1.2e-7)]])
        state = _teach_command(fast_pause, scope, view, link, tmp_path,
                               dict(REVIEW), sample_id=ARCHIVE_SAMPLE)

        assert link.results[0] == (
            "cmd_2", "done", "verdict accepted — nudging anchor 1/3 by +120 nm")
        cmd_id, status, reason = link.results[1]
        assert (cmd_id, status) == ("cmd_1", "error")
        assert "themis_server rejected the move" in reason
        assert [s for s in view.states if s["kind"] == "teach"][-1]["status"] == (
            "error")
        assert state.teach is None

    def test_a_publisher_that_fails_does_not_end_the_wait(
        self, fast_pause, instant_settle, tmp_path
    ):
        class _MuteView(_View):
            def publish_state(self, kind, **fields) -> None:
                if fields.get("status") == "awaiting":
                    raise RuntimeError("the publisher timed out")
                super().publish_state(kind, **fields)

        scope, view = TeachScope(delay=0.0), _MuteView()
        link = ReviewRelay([
            [], [_verdict(2, "accept", i=1)],
            [], [_verdict(3, "accept", i=2)],
            [], [_verdict(4, "accept", i=3)],
        ])
        state = _teach_command(fast_pause, scope, view, link, tmp_path,
                               dict(REVIEW), sample_id=ARCHIVE_SAMPLE)

        assert link.results[-1][1] == "done"
        assert state.teach is not None and state.teach["n_anchors"] == 3

    def test_an_abort_verdict_publishes_no_running_state_after_itself(
        self, fast_pause, instant_settle, tmp_path
    ):
        scope, view = TeachScope(delay=0.0), _View()
        link = ReviewRelay([[], [_verdict(2, "abort")]])
        _teach_command(fast_pause, scope, view, link, tmp_path, dict(REVIEW),
                       sample_id=ARCHIVE_SAMPLE)

        teach = [s["status"] for s in view.states if s["kind"] == "teach"]
        assert teach[teach.index("awaiting"):] == ["awaiting", "aborted"]

    def test_an_abort_verdict_tears_the_pass_down(
        self, fast_pause, instant_settle, tmp_path
    ):
        import json

        from nimbus.runs.storage import MANIFEST_NAME

        scope, view = TeachScope(delay=0.0), _View()
        link = ReviewRelay([[], [_verdict(2, "abort")]])
        state = _teach_command(fast_pause, scope, view, link, tmp_path,
                               dict(REVIEW), sample_id=ARCHIVE_SAMPLE)

        run = _one_run(tmp_path)
        assert link.results == [
            ("cmd_2", "done",
             "verdict accepted — aborting the teach pass at anchor 1/3"),
            ("cmd_1", "done",
             f"aborted at anchor 0/3 — archived as run {run.name}, and the "
             "partial model was discarded"),
        ]
        manifest = json.loads((run / MANIFEST_NAME).read_text())
        assert manifest["complete"] is False
        assert state.teach is None
        assert [s for s in view.states if s["kind"] == "teach"][-1]["status"] == (
            "aborted")

    def test_abort_workflow_while_awaiting_also_stops_the_pass(
        self, fast_pause, instant_settle, tmp_path
    ):
        scope, view = TeachScope(delay=0.0), _View()
        link = ReviewRelay([[], [_cmd(2, "abort_workflow")]])
        state = _teach_command(fast_pause, scope, view, link, tmp_path,
                               dict(REVIEW), sample_id=ARCHIVE_SAMPLE)

        assert link.results[0] == (
            "cmd_2", "done", "teach pass aborted at anchor 1/3")
        assert link.results[1][1] == "done"
        assert state.teach is None

    def test_a_displaced_relay_ends_the_wait_rather_than_holding_the_scope(
        self, fast_pause, instant_settle, tmp_path
    ):
        class Displacing(ReviewRelay):
            def poll(self, wait: float = 0.0) -> list[dict]:
                self.displaced = True
                return []

        scope, view, link = TeachScope(delay=0.0), _View(), Displacing()
        link.displaced = False
        state = _teach_command(fast_pause, scope, view, link, tmp_path,
                               dict(REVIEW), sample_id=ARCHIVE_SAMPLE)

        assert state.teach is None
        assert link.results[-1][1] == "done"
        assert "partial model was discarded" in link.results[-1][2]


class TestTeachThenTrack:
    @pytest.fixture(autouse=True)
    def _archive_stack(self):
        pytest.importorskip("zarr", reason="the working store needs zarr>=3")
        pytest.importorskip("h5py")

    def test_use_teach_without_a_model_is_refused_before_the_stage_moves(
        self, fast_pause, instant_settle, tmp_path
    ):
        scope, view, link = TeachScope(delay=0.0), _View(), StubRelay()
        _track_command(fast_pause, scope, view, link, tmp_path,
                       dict(SERIES, use_teach=True), sample_id=ARCHIVE_SAMPLE)

        assert link.results[0] == (
            "cmd_2", "rejected", fast_pause.NO_TEACH_MODEL_REASON)
        assert scope.calls == [] and view.states == []
        assert list(tmp_path.iterdir()) == []

    def test_a_taught_model_drives_the_stage_at_every_tilt(
        self, fast_pause, instant_settle, tmp_path
    ):
        scope, view, link = TeachScope(drift_m_per_deg=1e-7, delay=0.0), _View(), StubRelay()
        state = _teach_command(fast_pause, scope, view, link, tmp_path,
                               dict(TEACH), sample_id=ARCHIVE_SAMPLE)
        taught = [round(s.x_m * 1e9) for s in state.teach["model"].samples]
        assert taught == pytest.approx([-200, 0, 200], abs=5)

        scope.drift_m_per_deg = 0.0
        scope.alpha = 0.0
        scope.x = scope.y = 0.0
        scope.calls.clear()
        _track_command(fast_pause, scope, view, link, tmp_path,
                       dict(SERIES, use_teach=True), state=state,
                       sample_id=ARCHIVE_SAMPLE)

        assert link.results[-1][:2] == ("cmd_2", "done")
        feed_forward = [round(kw["dx"] * 1e9)
                        for name, kw in scope.calls
                        if name == "move_stage_by" and kw["da"] == 0.0]
        assert feed_forward == pytest.approx([-200, 200, 200], abs=5)

    def test_a_taught_series_starts_on_the_taught_position(
        self, fast_pause, instant_settle, tmp_path
    ):
        scope, view, link = TeachScope(drift_m_per_deg=1e-7, delay=0.0), _View(), StubRelay()
        state = _teach_command(fast_pause, scope, view, link, tmp_path,
                               dict(TEACH), sample_id=ARCHIVE_SAMPLE)
        scope.drift_m_per_deg = 0.0
        scope.alpha = 0.0
        scope.x = scope.y = 0.0
        scope.calls.clear()
        _track_command(fast_pause, scope, view, link, tmp_path,
                       dict(SERIES, use_teach=True), state=state,
                       sample_id=ARCHIVE_SAMPLE)

        names = [name for name, _kw in scope.calls]
        first_xy = next(k for k, (name, kw) in enumerate(scope.calls)
                        if name == "move_stage_by" and kw["da"] == 0.0)
        assert first_xy < names.index("acquire_haadf")
        assert round(scope.calls[first_xy][1]["dx"] * 1e9) == pytest.approx(
            -200, abs=5)

    def test_a_taught_model_sets_the_interpolated_defocus_at_every_tilt(
        self, fast_pause, instant_settle, tmp_path
    ):
        scope, view, link = TeachScope(delay=0.0), _View(), StubRelay()
        state = _teach_command(fast_pause, scope, view, link, tmp_path,
                               dict(TEACH), sample_id=ARCHIVE_SAMPLE)
        for sample, df in zip(state.teach["model"].samples,
                              (-100e-9, -50e-9, 0.0)):
            sample.defocus_m = df

        scope.alpha = 0.0
        scope.calls.clear()
        _track_command(fast_pause, scope, view, link, tmp_path,
                       dict(SERIES, alpha_step_deg=1.0, use_teach=True),
                       state=state, sample_id=ARCHIVE_SAMPLE)

        assert link.results[-1][:2] == ("cmd_2", "done")
        assert [kw["df_m"] for name, kw in scope.calls
                if name == "set_defocus"] == pytest.approx(
            [-100e-9, -100e-9, -75e-9, -50e-9, -25e-9, 0.0])

    def test_a_plain_series_never_feeds_forward(
        self, fast_pause, instant_settle, tmp_path
    ):
        scope, view, link = TeachScope(drift_m_per_deg=1e-7, delay=0.0), _View(), StubRelay()
        state = _teach_command(fast_pause, scope, view, link, tmp_path,
                               dict(TEACH), sample_id=ARCHIVE_SAMPLE)
        scope.drift_m_per_deg = 0.0
        scope.alpha = 0.0
        scope.x = scope.y = 0.0
        scope.calls.clear()
        _track_command(fast_pause, scope, view, link, tmp_path, dict(SERIES),
                       state=state, sample_id=ARCHIVE_SAMPLE)

        assert [name for name, kw in scope.calls
                if name == "move_stage_by" and kw["da"] == 0.0] == []

    def test_a_series_run_the_other_way_is_refused(
        self, fast_pause, instant_settle, tmp_path
    ):
        scope, view, link = TeachScope(delay=0.0), _View(), StubRelay()
        state = _teach_command(fast_pause, scope, view, link, tmp_path,
                               dict(TEACH), sample_id=ARCHIVE_SAMPLE)
        scope.calls.clear()

        reversed_series = dict(SERIES, alpha_start_deg=2.0, alpha_end_deg=-2.0,
                               use_teach=True)
        link2 = StubRelay()
        _track_command(fast_pause, scope, view, link2, tmp_path,
                       reversed_series, state=state, sample_id=ARCHIVE_SAMPLE)

        cmd_id, status, reason = link2.results[0]
        assert (cmd_id, status) == ("cmd_2", "rejected")
        assert "upwards" in reason and "downwards" in reason
        assert "hysteresis" in reason
        assert scope.calls == []

    def test_a_magnification_change_since_the_teach_is_refused(
        self, fast_pause, instant_settle, tmp_path
    ):
        scope, view, link = TeachScope(delay=0.0), _View(), StubRelay()
        view.mag_kx = 160.0
        state = _teach_command(fast_pause, scope, view, link, tmp_path,
                               dict(TEACH), sample_id=ARCHIVE_SAMPLE)
        scope.calls.clear()

        view.mag_kx = 320.0
        link2 = StubRelay()
        _track_command(fast_pause, scope, view, link2, tmp_path,
                       dict(SERIES, use_teach=True), state=state,
                       sample_id=ARCHIVE_SAMPLE)
        cmd_id, status, reason = link2.results[0]
        assert (cmd_id, status) == ("cmd_2", "rejected")
        assert "160 kx" in reason and "320 kx" in reason
        assert scope.calls == []

        view.mag_kx = 168.0
        link3 = StubRelay()
        _track_command(fast_pause, scope, view, link3, tmp_path,
                       dict(SERIES, use_teach=True), state=state,
                       sample_id=ARCHIVE_SAMPLE)
        assert link3.results[-1][1] == "done"


class TestBrowserSeriesWiring:
    @staticmethod
    def _capture(monkeypatch):
        import nimbus.experiments.tomography as tomography

        seen: dict = {}

        def fake(microscope, **kw):
            seen.update(kw)
            return type("R", (), {"acquisitions": (), "aborted": False})()

        monkeypatch.setattr(tomography, "run_tracked_tilt_series", fake)
        return seen

    def test_it_never_drives_the_scope_pcs_live_scan(
        self, monkeypatch, fast_pause, tmp_path
    ):
        seen = self._capture(monkeypatch)
        _track_command(fast_pause, TiltScope(delay=0.0), _View(), StubRelay(),
                       tmp_path, dict(SERIES), sample_id=ARCHIVE_SAMPLE)
        assert seen["use_live_scan"] is False

    def test_a_notebook_calibration_reaches_the_series(
        self, monkeypatch, fast_pause, tmp_path
    ):
        seen = self._capture(monkeypatch)
        calibration = object()
        _track_command(fast_pause, TiltScope(delay=0.0), _View(), StubRelay(),
                       tmp_path, dict(SERIES, af_dwell_us=0.5),
                       sample_id=ARCHIVE_SAMPLE, calibration=calibration)
        assert seen["calibration"] is calibration
        assert seen["af_dwell"] == pytest.approx(5e-7)
        assert seen["model"] is None and seen["stage_feedforward"] is False

    def test_the_probe_dwell_prices_the_alignment_frames_too(
        self, monkeypatch, fast_pause, tmp_path
    ):
        seen = self._capture(monkeypatch)
        _track_command(fast_pause, TiltScope(delay=0.0), _View(), StubRelay(),
                       tmp_path, dict(SERIES, dwell_us=3.0, af_dwell_us=1.25),
                       sample_id=ARCHIVE_SAMPLE)
        assert seen["align_dwell"] == pytest.approx(1.25e-6)
        assert seen["align_dwell"] == seen["af_dwell"]
        assert seen["dwell"] == pytest.approx(3e-6)

    def test_without_one_the_series_still_runs_uncorrected(
        self, monkeypatch, fast_pause, tmp_path
    ):
        seen = self._capture(monkeypatch)
        _track_command(fast_pause, TiltScope(delay=0.0), _View(), StubRelay(),
                       tmp_path, dict(SERIES), sample_id=ARCHIVE_SAMPLE)
        assert seen["calibration"] is None and seen["af_dwell"] is None
        assert seen["align_dwell"] is None

    def test_a_calibration_is_advertised_as_a_capability(self, monkeypatch):
        seen: list[dict] = []
        monkeypatch.setattr(
            CompanionView, "publish_capabilities",
            lambda self, caps: seen.append(dict(caps)),
        )
        attend(StubScope(delay=0.0), address=_free_address(),
               relay=StubRelay(), shape=(8, 8), max_seconds=0.1,
               poll_wait=0.0, publish_stage=False)
        assert seen and seen[0]["beam_calibrated"] is False

        seen.clear()
        attend(StubScope(delay=0.0), address=_free_address(),
               relay=StubRelay(), shape=(8, 8), max_seconds=0.1,
               poll_wait=0.0, publish_stage=False, calibration=object())
        assert seen and seen[0]["beam_calibrated"] is True


# -- blob detection and point studies ---------------------------------------


BLOB_SPOTS = [(30, 40), (90, 64), (64, 100)]  # (y, x)
BLOB_SHAPE = (128, 128)


def _blob_image(shape=BLOB_SHAPE, sigma: float = 3.0) -> np.ndarray:
    """A deterministic HAADF: three gaussian particles on a flat background."""
    rows, cols = shape
    yy, xx = np.mgrid[0:rows, 0:cols].astype(np.float32)
    image = np.full(shape, 0.05, dtype=np.float32)
    for y, x in BLOB_SPOTS:
        image += np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * sigma**2)).astype(
            np.float32
        )
    return image


class BlobScope(MockMicroscope):
    """A mock whose survey has particles in it at known pixels."""

    def acquire_haadf(self, dwell, shape, offset=(0.0, 0.0), park_beam_at=None):
        self._record(
            "acquire_haadf", dwell=dwell, shape=shape, offset=offset,
            park_beam_at=park_beam_at,
        )
        return HAADFFrame(
            image=_blob_image(tuple(int(n) for n in shape)),
            pixel_size_m=1e-9,
            unit="m",
        )


def _blob_command(module, scope, view, link, tmp_path, params, **kw):
    module._run_one(
        scope, view, link, _cmd(1, "detect_blobs", **params),
        dwell=1e-6, shape=BLOB_SHAPE, offset=(0.0, 0.0),
        caps=probe_capabilities(scope), state=module._LoopState(),
        data_root=tmp_path, **kw,
    )


class TestDetectBlobs:
    @pytest.fixture(autouse=True)
    def _analysis(self):
        pytest.importorskip("cv2", reason="blob detection needs nimbus[analysis]")
        pytest.importorskip("skimage", reason="blob detection needs nimbus[analysis]")

    def test_the_extra_is_named_when_it_is_missing(self, fast_pause, monkeypatch):
        monkeypatch.setattr(fast_pause, "analysis_available", lambda: False)
        scope, view, link = BlobScope(), _View(), StubRelay()
        _blob_command(fast_pause, scope, view, link, None, {})

        cmd_id, status, reason = link.results[0]
        assert (cmd_id, status) == ("cmd_1", "rejected")
        assert "analysis" in reason and "pip install 'nimbus[analysis]'" in reason
        assert [name for name, _kw in scope.calls] == []
        assert view.states == [] and view.frames == []

    def test_a_synthetic_frame_yields_the_particles_that_are_in_it(
        self, fast_pause
    ):
        scope, view, link = BlobScope(), _View(), StubRelay()
        _blob_command(fast_pause, scope, view, link, None, {})

        cmd_id, status, reason = link.results[0]
        assert (cmd_id, status) == ("cmd_1", "done")
        assert reason.startswith("3 candidates")

        blobs = [s for s in view.states if s["kind"] == "blobs"][-1]
        assert blobs["status"] == "done"
        assert blobs["n"] == 3 and blobs["found"] == 3
        found = sorted(zip(blobs["y_px"], blobs["x_px"]))
        assert found == sorted((float(y), float(x)) for y, x in BLOB_SPOTS)
        assert all(r > 0.0 for r in blobs["r_px"])
        assert (blobs["min_sigma"], blobs["max_sigma"], blobs["threshold"]) == (
            fast_pause.DEFAULT_BLOB_MIN_SIGMA,
            fast_pause.DEFAULT_BLOB_MAX_SIGMA,
            fast_pause.DEFAULT_BLOB_THRESHOLD,
        )

    def test_the_browser_sees_the_frame_detection_saw(self, fast_pause):
        scope, view, link = BlobScope(), _View(), StubRelay()
        _blob_command(fast_pause, scope, view, link, None, {})

        assert [title for _f, title in view.frames] == [
            "attend · acquired on request"]
        published = view.frames[0][0]
        assert published.image.shape == BLOB_SHAPE
        assert ("set_beam_blanked", {"blanked": True}) in scope.calls

    def test_the_threshold_is_the_operators(self, fast_pause):
        scope, view, link = BlobScope(), _View(), StubRelay()
        _blob_command(fast_pause, scope, view, link, None, {"threshold": 0.95})

        blobs = [s for s in view.states if s["kind"] == "blobs"][-1]
        assert blobs["n"] == 0 and blobs["threshold"] == 0.95
        assert link.results[0][1] == "done"

    def test_the_detected_frame_becomes_what_a_study_aims_at(self, fast_pause):
        scope, view, link = BlobScope(), _View(), StubRelay()
        state = fast_pause._LoopState()
        fast_pause._run_one(
            scope, view, link, _cmd(1, "detect_blobs"),
            dwell=1e-6, shape=BLOB_SHAPE, offset=(0.0, 0.0),
            caps=probe_capabilities(scope), state=state, data_root=None,
        )
        assert state.frame is not None
        assert state.frame.image.shape == BLOB_SHAPE
        assert state.live is False

    def test_reuse_detects_on_the_held_frame_without_acquiring(self, fast_pause):
        scope, view, link = BlobScope(), _View(), StubRelay()
        held = HAADFFrame(
            image=_blob_image(), pixel_size_m=1e-9, unit="m",
        )
        _blob_command(
            fast_pause, scope, view, link, None, {"reuse_frame": True},
            frame=held,
        )

        cmd_id, status, reason = link.results[0]
        assert (cmd_id, status) == ("cmd_1", "done")
        assert reason.startswith("3 candidates")
        assert fast_pause.REUSED_FRAME_REASON in reason
        assert [name for name, _kw in scope.calls] == []
        assert view.frames == []

        blobs = [s for s in view.states if s["kind"] == "blobs"][-1]
        assert blobs["status"] == "done"
        assert blobs["n"] == 3 and blobs["found"] == 3
        found = sorted(zip(blobs["y_px"], blobs["x_px"]))
        assert found == sorted((float(y), float(x)) for y, x in BLOB_SPOTS)

    def test_reuse_refuses_when_no_frame_is_held(self, fast_pause):
        scope, view, link = BlobScope(), _View(), StubRelay()
        _blob_command(
            fast_pause, scope, view, link, None, {"reuse_frame": True},
        )

        cmd_id, status, reason = link.results[0]
        assert (cmd_id, status) == ("cmd_1", "rejected")
        assert reason == fast_pause.NO_FRAME_TO_DETECT_REASON
        assert [name for name, _kw in scope.calls] == []
        assert view.states == [] and view.frames == []

    def test_the_default_still_acquires_a_fresh_frame(self, fast_pause):
        scope, view, link = BlobScope(), _View(), StubRelay()
        held = HAADFFrame(
            image=_blob_image(), pixel_size_m=1e-9, unit="m",
        )
        _blob_command(
            fast_pause, scope, view, link, None, {"reuse_frame": False},
            frame=held,
        )

        assert link.results[0][1] == "done"
        assert "acquire_haadf" in [name for name, _kw in scope.calls]
        assert [title for _f, title in view.frames] == [
            "attend · acquired on request"]

    def test_reuse_frame_must_be_a_bool(self):
        assert validate_params("detect_blobs", {"reuse_frame": True}) is None
        assert validate_params("detect_blobs", {"reuse_frame": False}) is None
        reason = validate_params("detect_blobs", {"reuse_frame": "yes"})
        assert reason == "reuse_frame must be true or false, got 'yes'"


STUDY_POINTS = {"x_px": [20.0, 4.0, 12.0], "y_px": [4.0, 20.0, 8.0]}


def _study_command(module, scope, view, link, tmp_path, params, **kw):
    frame = kw.pop("frame", _eds_frame())
    module._run_one(
        scope, view, link,
        _row(1, "point_study", kw.pop("client_ref", None), **params),
        dwell=1e-6, shape=(32, 32), offset=(0.0, 0.0),
        caps=probe_capabilities(scope), state=module._LoopState(),
        data_root=tmp_path, frame=frame, **kw,
    )


class TestPointStudyParameters:
    def test_a_study_needs_matching_coordinate_lists(self):
        assert validate_params("point_study", dict(STUDY_POINTS)) is None
        assert validate_params(
            "point_study", {"y_px": [1.0]}) == "x_px is required"
        reason = validate_params(
            "point_study", {"x_px": [1.0, 2.0], "y_px": [1.0]})
        assert reason is not None and "same length" in reason
        reason = validate_params("point_study", {"x_px": 1.0, "y_px": 2.0})
        assert reason is not None and "must be a list" in reason

    def test_an_empty_confirmed_list_is_refused(self):
        reason = validate_params("point_study", {"x_px": [], "y_px": []})
        assert reason is not None and "at least one point" in reason

    def test_a_study_is_bounded_in_points_and_in_dwell(self):
        from nimbus.companion.control import MAX_STUDY_POINTS

        many = [1.0] * (MAX_STUDY_POINTS + 1)
        reason = validate_params("point_study", {"x_px": many, "y_px": many})
        assert reason is not None and f"at most {MAX_STUDY_POINTS}" in reason
        reason = validate_params(
            "point_study", dict(STUDY_POINTS, eds_dwell_s=301.0))
        assert reason is not None and "eds_dwell_s must be between" in reason

    def test_the_coordinate_lists_survive_the_audit_clip(self):
        from nimbus.companion.control import clip_params

        clipped = clip_params(dict(STUDY_POINTS, eds_dwell_s=0.5))
        assert clipped["x_px"] == STUDY_POINTS["x_px"]
        assert clipped["y_px"] == STUDY_POINTS["y_px"]

    def test_the_control_plane_refuses_what_the_kernel_cannot_do(self):
        plane = _plane()
        plane.claim(**PEN)
        plane.set_capabilities({"point_study": False, "detect_blobs": False})
        status, body = _submit(
            plane, kind="point_study", params=dict(STUDY_POINTS))
        assert status == 409 and "point_study" in body["reason"]
        status, body = _submit(plane, kind="detect_blobs", params={})
        assert status == 409 and "detect_blobs" in body["reason"]

        plane.set_capabilities({"point_study": True, "detect_blobs": True})
        assert _submit(
            plane, kind="point_study", params=dict(STUDY_POINTS))[0] == 200
        assert _submit(plane, kind="detect_blobs", params={})[0] == 200

    def test_detection_is_stale_exempt_and_a_study_is_not(self):
        plane = _plane()
        plane.claim(**PEN)
        plane.set_capabilities({"point_study": True, "detect_blobs": True})
        assert _submit(
            plane, kind="detect_blobs", params={},
            latest_frame_age=STALE_AFTER + 1)[0] == 200
        status, body = _submit(
            plane, kind="point_study", params=dict(STUDY_POINTS),
            latest_frame_age=STALE_AFTER + 1)
        assert status == 409 and "stale frame" in body["reason"]

    def test_a_study_declares_the_dose_it_will_take(self, fast_pause):
        view = _View()
        link = StubRelay([[_cmd(1, "point_study",
                                **dict(STUDY_POINTS, eds_dwell_s=20.0))]])
        fast_pause._relay_once(
            StubScope(delay=0.0), view, link,
            offset=(0.0, 0.0), caps={"beam_blank": True},
            state=fast_pause._LoopState(dwell=1e-6, shape=(32, 32)),
            budget=None, t0=time.monotonic(), tick=time.monotonic(),
            poll_wait=0.0, caps_unheard=False,
        )
        busy = [s for s in view.states if s["kind"] == "busy"][0]
        assert (busy["command"], busy["expected_s"]) == ("point_study", 60.0)


class TestPointStudyCommand:
    @pytest.fixture(autouse=True)
    def _archive_stack(self):
        pytest.importorskip("zarr", reason="the working store needs zarr>=3")
        pytest.importorskip("h5py")

    def _run(self, module, tmp_path, **params):
        scope, view, link = StubScope(delay=0.0), _View(), StubRelay()
        _study_command(module, scope, view, link, tmp_path,
                       dict(STUDY_POINTS, eds_dwell_s=0.001, **params),
                       sample_id=ARCHIVE_SAMPLE)
        return scope, view, link

    def test_every_point_gets_a_spectrum_in_one_run(self, fast_pause, tmp_path):
        from nimbus.microscopes.geometry import pixel_to_beam_position_m
        from nimbus.runs.storage import ARCHIVE_NAME, MANIFEST_NAME

        scope, view, link = self._run(fast_pause, tmp_path)

        cmd_id, status, reason = link.results[0]
        assert (cmd_id, status) == ("cmd_1", "done")
        run = _one_run(tmp_path)
        assert reason == f"archived as run {run.name}"
        assert (run / ARCHIVE_NAME).is_file()
        assert (run / MANIFEST_NAME).is_file()

        aimed = [kw["beam_position"] for name, kw in scope.calls
                 if name == "acquire_eds"]
        assert aimed == [
            pixel_to_beam_position_m((int(y), int(x)), (32, 32), 1e-9)
            for x, y in zip(STUDY_POINTS["x_px"], STUDY_POINTS["y_px"])
        ]
        assert ("set_beam_blanked", {"on": True}) in scope.calls

    def test_the_archive_holds_a_spectrum_per_point_with_its_position(
        self, fast_pause, tmp_path
    ):
        import h5py

        from nimbus.runs.storage import ARCHIVE_NAME

        self._run(fast_pause, tmp_path)

        spectra: list = []
        positions: list = []

        def collect(name, obj):
            if not isinstance(obj, h5py.Dataset):
                return
            if name.endswith("spectrum_0d/intensity"):
                spectra.append(obj[...])
            if name.endswith("nimbus_point/x_px"):
                positions.append((name.rsplit("/", 3)[0], float(obj[()])))
            if name.endswith("nimbus_point/y_px"):
                positions.append((name.rsplit("/", 3)[0], float(obj[()])))

        with h5py.File(_one_run(tmp_path) / ARCHIVE_NAME, "r") as handle:
            handle.visititems(collect)

        assert len(spectra) == 3
        assert all(s.shape == (8,) for s in spectra)
        found = sorted(value for _event, value in positions)
        assert found == sorted(
            STUDY_POINTS["x_px"] + STUDY_POINTS["y_px"])

    def test_it_says_it_started_then_marks_each_point_as_it_goes(
        self, fast_pause, tmp_path
    ):
        _scope, view, link = self._run(fast_pause, tmp_path)
        run = _one_run(tmp_path)

        states = [s for s in view.states if s["kind"] == "point_study"]
        assert states[0] == {
            "kind": "point_study", "status": "running", "run_id": run.name,
            "i": 0, "n": 3, "eta_s": pytest.approx(0.003),
        }
        marks = [s for s in states if s["status"] == "running" and s["i"] > 0]
        assert [s["i"] for s in marks] == [1, 2, 3]
        assert all(s["n"] == 3 for s in marks)
        assert [(s["x_px"], s["y_px"]) for s in marks] == list(
            zip(STUDY_POINTS["x_px"], STUDY_POINTS["y_px"]))
        assert [s["eta_s"] for s in marks] == pytest.approx(
            [0.002, 0.001, 0.0])

        done = states[-1]
        assert done["status"] == "done" and done["run_id"] == run.name
        assert (done["i"], done["n"]) == (3, 3)
        assert done["total_counts"] == [28, 28, 28]
        assert done["x_px"] == STUDY_POINTS["x_px"]
        assert [title for _f, title in view.frames] == [
            "attend · point study survey"]

    def test_the_dose_countdown_stays_fresh_during_a_study(
        self, fast_pause, tmp_path
    ):
        scope, view, link = StubScope(delay=0.0), _View(), StubRelay()
        started = time.monotonic()
        _study_command(fast_pause, scope, view, link, tmp_path,
                       dict(STUDY_POINTS, eds_dwell_s=0.001),
                       sample_id=ARCHIVE_SAMPLE, budget=600.0, t0=started)

        dose = [s for s in view.states if s["kind"] == "dose"]
        assert len(dose) == 1
        assert dose[0]["beam_on"] is True
        assert 600.0 - (time.monotonic() - started) <= dose[0][
            "auto_stop_in_sec"] <= 600.0

    def test_an_empty_confirmed_list_never_reaches_the_instrument(
        self, fast_pause, tmp_path
    ):
        scope, view, link = StubScope(delay=0.0), _View(), StubRelay()
        _study_command(fast_pause, scope, view, link, tmp_path,
                       {"x_px": [], "y_px": []}, sample_id=ARCHIVE_SAMPLE)

        cmd_id, status, reason = link.results[0]
        assert (cmd_id, status) == ("cmd_1", "rejected")
        assert "at least one point" in reason
        assert scope.calls == [] and view.states == []
        assert list(tmp_path.iterdir()) == []

    def test_an_exhausted_dose_budget_rejects_the_study(
        self, fast_pause, tmp_path
    ):
        scope, view = StubScope(delay=0.0), _View()
        link = StubRelay([[_cmd(1, "point_study",
                                **dict(STUDY_POINTS, eds_dwell_s=0.001))]])
        fast_pause._relay_once(
            scope, view, link, offset=(0.0, 0.0),
            caps=probe_capabilities(scope),
            state=fast_pause._LoopState(dwell=1e-6, shape=(32, 32)),
            budget=1.0, t0=time.monotonic() - 60.0, tick=time.monotonic(),
            poll_wait=0.0, caps_unheard=False, sample_id=ARCHIVE_SAMPLE, data_root=tmp_path,
            frame=_eds_frame(),
        )

        assert link.results[0] == ("cmd_1", "rejected", "dose budget exhausted")
        assert scope.calls == []
        assert list(tmp_path.iterdir()) == []

    def test_without_a_sample_id_nothing_is_acquired(self, fast_pause, tmp_path):
        scope, view, link = StubScope(delay=0.0), _View(), StubRelay()
        _study_command(fast_pause, scope, view, link, tmp_path,
                       dict(STUDY_POINTS, eds_dwell_s=0.001))

        assert link.results[0] == (
            "cmd_1", "rejected", fast_pause.EDS_NEEDS_SAMPLE_ID_REASON)
        assert scope.calls == [] and view.states == []

    def test_a_busy_instrument_is_a_rejection_not_an_error(
        self, fast_pause, tmp_path
    ):
        scope = StubScope(delay=0.0, busy_on="acquire_eds")
        link = StubRelay()
        _study_command(fast_pause, scope, _View(), link, tmp_path,
                       dict(STUDY_POINTS, eds_dwell_s=0.001),
                       sample_id=ARCHIVE_SAMPLE)

        assert link.results[0] == ("cmd_1", "rejected", BUSY_REASON)


class TestPointStudyAbort:
    @pytest.fixture(autouse=True)
    def _archive_stack(self):
        pytest.importorskip("zarr", reason="the working store needs zarr>=3")
        pytest.importorskip("h5py")

    def test_an_abort_between_points_leaves_a_partial_archive(
        self, fast_pause, tmp_path
    ):
        import json

        from nimbus.runs.storage import ARCHIVE_NAME, MANIFEST_NAME

        scope, view = StubScope(delay=0.0), _View()
        link = StubRelay([
            [],
            [_cmd(2, "move_stage_by", dx_m=1e-7),
             _cmd(3, "abort_workflow")],
        ])
        _study_command(fast_pause, scope, view, link, tmp_path,
                       dict(STUDY_POINTS, eds_dwell_s=0.001),
                       sample_id=ARCHIVE_SAMPLE)

        run = _one_run(tmp_path)
        assert (run / ARCHIVE_NAME).is_file()
        assert len([kw for name, kw in scope.calls
                    if name == "acquire_eds"]) == 1
        manifest = json.loads((run / MANIFEST_NAME).read_text())
        # Partial on purpose: the spectrum it took is packaged and kept, but a
        # queue stopped at point 1 of 3 must not read as a finished study.
        assert manifest["complete"] is False

        assert link.results == [
            ("cmd_2", "rejected", fast_pause.POINT_STUDY_RUNNING_REASON),
            ("cmd_3", "done", "point study aborted at point 1/3"),
            ("cmd_1", "done",
             f"aborted at point 1/3 — archived as run {run.name}"),
        ]
        states = [s for s in view.states if s["kind"] == "point_study"]
        assert states[-1] == {
            "kind": "point_study", "status": "aborted", "run_id": run.name,
            "i": 1, "n": 3,
            "x_px": STUDY_POINTS["x_px"][:1], "y_px": STUDY_POINTS["y_px"][:1],
            "total_counts": [28],
        }
        assert ("set_beam_blanked", {"on": True}) in scope.calls

    def test_a_displaced_relay_is_not_an_abort(self, fast_pause, tmp_path):
        class _Displaced(StubRelay):
            displaced = True

        scope, view, link = StubScope(delay=0.0), _View(), _Displaced()
        _study_command(fast_pause, scope, view, link, tmp_path,
                       dict(STUDY_POINTS, eds_dwell_s=0.001),
                       sample_id=ARCHIVE_SAMPLE)

        assert link.polls == 0
        assert view.states[-1]["status"] == "done"
        assert len([kw for name, kw in scope.calls
                    if name == "acquire_eds"]) == 3


OTHER_SAMPLE = "fkf-tio2-20260101-01"


class TestDiskMetric:
    def test_it_is_absent_when_no_data_root_is_configured(self, monkeypatch):
        monkeypatch.delenv("NIMBUS_DATA_ROOT", raising=False)
        plane = _plane()
        assert disk_status() is None
        assert plane.refresh_disk() is None
        assert plane.snapshot()["disk"] is None
        assert plane.disk_message() == {"type": "disk", "disk": None}
        assert [m for m in plane.sent if m["type"] == "disk"] == []

    def test_it_reports_the_filesystem_behind_the_data_root(
        self, monkeypatch, tmp_path
    ):
        monkeypatch.setenv("NIMBUS_DATA_ROOT", str(tmp_path))
        disk = disk_status()
        assert disk["path"] == str(tmp_path)
        assert 0 < disk["free_bytes"] <= disk["total_bytes"]

        plane = _plane()
        plane.refresh_disk()
        assert plane.sent[-1]["type"] == "disk"
        assert plane.sent[-1]["disk"]["path"] == str(tmp_path)
        assert plane.snapshot()["disk"]["total_bytes"] == disk["total_bytes"]
        assert plane.disk_message() in plane.resync_messages()

    def test_a_data_root_that_does_not_exist_yet_still_has_a_filesystem(
        self, monkeypatch, tmp_path
    ):
        root = tmp_path / "not" / "made" / "yet"
        monkeypatch.setenv("NIMBUS_DATA_ROOT", str(root))
        disk = disk_status()
        assert disk["path"] == str(root)
        assert disk["total_bytes"] > 0

    def test_a_mount_that_answers_with_an_error_reports_nothing(
        self, monkeypatch, tmp_path
    ):
        monkeypatch.setenv("NIMBUS_DATA_ROOT", str(tmp_path))

        def angry(_path):
            raise OSError(errno.EIO, "input/output error")

        monkeypatch.setattr(shutil, "disk_usage", angry)
        # Walking to the parent is only right for a root nobody has made yet;
        # a mount answering EIO must not be reported as the parent's healthy
        # numbers.
        assert disk_status() is None

    def test_the_probe_is_throttled_and_broadcasts_only_on_change(
        self, monkeypatch
    ):
        from nimbus.companion import control as control_module

        reading = {"path": "/data", "free_bytes": 1, "total_bytes": 2}
        probes: list[int] = []
        monkeypatch.setattr(
            control_module, "disk_status",
            lambda: (probes.append(1), reading)[1],
        )
        plane = _plane()
        plane.refresh_disk(now=100.0)
        plane.refresh_disk(now=100.0 + DISK_REFRESH_SECONDS - 1.0)
        assert len(probes) == 1
        plane.refresh_disk(now=100.0 + DISK_REFRESH_SECONDS)
        assert len(probes) == 2
        plane.refresh_disk(now=100.0 + DISK_REFRESH_SECONDS, force=True)
        assert len(probes) == 3
        assert [m for m in plane.sent if m["type"] == "disk"] == [
            {"type": "disk", "disk": reading}
        ]

    def test_a_slow_probe_neither_blocks_the_loop_nor_stacks(self, monkeypatch):
        from nimbus.companion import control as control_module

        reading = {"path": "/data", "free_bytes": 1, "total_bytes": 2}
        started: list[int] = []
        release = threading.Event()

        def slow():
            started.append(1)
            release.wait(5.0)
            return reading

        monkeypatch.setattr(control_module, "disk_status", slow)
        plane = _plane()

        async def scenario():
            assert plane.refresh_disk(now=100.0) is None
            await asyncio.sleep(0.05)
            # A probe still out on the wire is never joined by a second one,
            # and callers are handed the cached value meanwhile.
            assert plane.refresh_disk(now=1000.0, force=True) is None
            in_flight = len(started)
            release.set()
            await plane._disk_probe
            return in_flight

        assert asyncio.new_event_loop().run_until_complete(scenario()) == 1
        assert plane.disk == reading
        assert plane.sent[-1] == {"type": "disk", "disk": reading}

    def test_a_probe_that_raises_leaves_the_last_reading_standing(
        self, monkeypatch
    ):
        from nimbus.companion import control as control_module

        reading = {"path": "/data", "free_bytes": 1, "total_bytes": 2}
        plane = _plane()
        plane.disk = dict(reading)

        def angry():
            raise OSError("mount went away")

        monkeypatch.setattr(control_module, "disk_status", angry)

        async def scenario():
            plane.refresh_disk()
            await plane._disk_probe

        asyncio.new_event_loop().run_until_complete(scenario())
        assert plane.disk == reading
        assert [m for m in plane.sent if m["type"] == "disk"] == []


class TestSessionSampleId:
    def test_only_the_pen_holder_sets_it(self):
        plane = _plane()
        status, body = plane.set_sample_id(ARCHIVE_SAMPLE)
        assert (status, body["reason"]) == (409, NO_PEN_REASON)
        assert plane.sample_id is None

        plane.claim("Cedric", "web", "aligning", session="tab-a")
        status, body = plane.set_sample_id(ARCHIVE_SAMPLE, session="tab-b")
        assert (status, body["reason"]) == (409, OTHER_SESSION_REASON)
        assert plane.sample_id is None

        status, body = plane.set_sample_id(ARCHIVE_SAMPLE, session="tab-a")
        assert (status, body) == (200, {"sample_id": ARCHIVE_SAMPLE})
        assert plane.sent[-1] == {"type": "sample", "sample_id": ARCHIVE_SAMPLE}
        assert plane.snapshot()["sample_id"] == ARCHIVE_SAMPLE
        assert plane.sample_message() in plane.resync_messages()

    def test_an_invalid_id_is_refused_and_the_old_one_stands(self):
        plane = _plane()
        plane.claim(**PEN)
        plane.set_sample_id(ARCHIVE_SAMPLE)
        status, body = plane.set_sample_id("Not A Sample")
        assert status == 409
        assert body["error"] == "sample id rejected"
        assert body["reason"].startswith("invalid sample id —")
        assert body["sample_id"] == ARCHIVE_SAMPLE
        assert plane.sample_id == ARCHIVE_SAMPLE

    def test_setting_it_to_nothing_clears_it(self):
        plane = _plane()
        plane.claim(**PEN)
        plane.set_sample_id(ARCHIVE_SAMPLE)
        status, body = plane.set_sample_id(None)
        assert (status, body) == (200, {"sample_id": None})
        assert plane.sent[-1] == {"type": "sample", "sample_id": None}

    def test_a_run_command_inherits_it_and_an_explicit_one_wins(self):
        plane = _plane()
        plane.claim(**PEN)
        plane.set_sample_id(ARCHIVE_SAMPLE)

        assert _submit(plane, kind="acquire_frame", params={})[0] == 200
        assert plane.commands[-1]["params"] == {"sample_id": ARCHIVE_SAMPLE}

        assert _submit(
            plane, kind="acquire_frame", params={"sample_id": OTHER_SAMPLE}
        )[0] == 200
        assert plane.commands[-1]["params"] == {"sample_id": OTHER_SAMPLE}

        assert _submit(plane)[0] == 200
        assert plane.commands[-1]["params"] == {"dx_m": 1e-7, "dy_m": 0.0}

    def test_roi_study_continue_and_skip_keep_the_initial_sample_id_after_session_sample_changes(  # noqa: E501
        self,
    ):
        from nimbus.companion.attend import _session_sample_id

        plane = _plane()
        plane.set_capabilities({"roi_study": True})
        plane.claim(**PEN)
        plane.set_sample_id(ARCHIVE_SAMPLE)
        assert _submit(
            plane, kind="roi_study", params={"x_px": [10.0], "y_px": [12.0]}
        )[0] == 200
        assert plane.commands[-1]["params"]["sample_id"] == ARCHIVE_SAMPLE

        plane.set_sample_id(OTHER_SAMPLE)
        for kind in ("roi_study_continue", "roi_study_skip"):
            assert _submit(plane, kind=kind, params={})[0] == 200
            assert "sample_id" not in plane.commands[-1]["params"]

        class _Running:
            study = {"sample_id": ARCHIVE_SAMPLE}

        assert _session_sample_id({}, _Running(), OTHER_SAMPLE) == ARCHIVE_SAMPLE

    def test_a_command_carrying_a_malformed_sample_id_is_rejected(self):
        plane = _plane()
        plane.claim(**PEN)
        status, body = _submit(
            plane, kind="acquire_frame", params={"sample_id": "Not A Sample"}
        )
        assert status == 409
        assert body["reason"].startswith("invalid parameters — ")
        assert not plane.queue


class TestPauseAndEndSession:
    def test_pause_stops_the_scan_and_blanks_the_beam(self):
        plane = _plane()
        plane.set_capabilities({"beam_blank": True})
        plane.claim(**PEN)
        status, body = plane.pause(latest_frame_id=None, latest_frame_age=None)
        assert status == 200
        assert [(s["kind"], s["code"]) for s in body["steps"]] == [
            ("set_live", 200), ("set_blank", 200),
        ]
        assert [(r["kind"], r["params"]) for r in plane.queue] == [
            ("set_live", {"on": False}), ("set_blank", {"on": True}),
        ]

    def test_pause_without_a_blanker_still_stops_the_scan(self):
        plane = _plane()
        plane.claim(**PEN)
        status, body = plane.pause(latest_frame_id=None, latest_frame_age=None)
        assert status == 200
        assert [s["code"] for s in body["steps"]] == [200, 409]
        assert [r["kind"] for r in plane.queue] == ["set_live"]

    def test_pause_without_the_pen_is_refused(self):
        plane = _plane()
        status, body = plane.pause(latest_frame_id=None, latest_frame_age=None)
        assert status == 409
        assert body["error"] == "pause refused"
        assert body["reason"] == NO_PEN_REASON
        assert not plane.queue

    def test_pause_preempts_queued_run_commands(self):
        plane = _plane()
        plane.set_capabilities({"beam_blank": True})
        plane.claim(**PEN)
        assert _submit(plane, kind="acquire_frame", params={})[0] == 200
        assert _submit(plane)[0] == 200
        waiting = [r["id"] for r in plane.queue]

        status, body = plane.pause(latest_frame_id=None, latest_frame_age=None)
        assert status == 200
        assert body["cancelled"] == waiting

        handed = [plane.take_queued("k-1") for _ in range(3)]
        assert [r["kind"] for rows in handed for r in rows] == [
            "set_live", "set_blank",
        ]
        assert [
            (r["kind"], r["status"], r["reason"]) for r in plane.commands
            if r["id"] in waiting
        ] == [
            ("acquire_frame", "rejected", CANCELLED_BY_PAUSE_REASON),
            ("move_stage_by", "rejected", CANCELLED_BY_PAUSE_REASON),
        ]
        assert not plane.queue and plane._priority_queued == 0

    def test_each_composed_step_carries_its_own_client_ref(self):
        plane = _plane()
        plane.set_capabilities({"beam_blank": True})
        plane.claim(**PEN)
        plane.pause(
            latest_frame_id=None, latest_frame_age=None, client_ref="click-9"
        )
        refs = [r["clientRef"] for r in plane.queue]
        assert refs == ["click-9:1", "click-9:2"]
        assert len(set(refs)) == len(refs)

    def test_end_session_aborts_releases_and_forgets_the_sample(self):
        plane = _plane()
        plane.claim("Cedric", "web", "aligning", session="tab-a")
        plane.set_sample_id(ARCHIVE_SAMPLE, session="tab-a")
        status, body = _end_session(plane, session="tab-a")
        assert status == 200
        assert [(s["kind"], s["code"]) for s in body["steps"]] == [
            ("abort_workflow", 200)
        ]
        assert [r["kind"] for r in plane.queue] == ["abort_workflow"]
        assert body["released"]["holder"] == "Cedric"
        assert plane.pen is None and plane.sample_id is None
        assert {"type": "sample", "sample_id": None} in plane.sent
        assert plane.sent[-1] == {"type": "pen", "pen": None, "rev": plane.pen_rev}

    def test_end_session_from_another_tab_is_refused(self):
        plane = _plane()
        plane.claim("Cedric", "web", "aligning", session="tab-a")
        plane.set_sample_id(ARCHIVE_SAMPLE, session="tab-a")
        status, body = _end_session(plane, session="tab-b")
        assert status == 409
        assert body["error"] == "session not ended"
        assert body["reason"] == OTHER_SESSION_REASON
        assert plane.pen is not None and plane.sample_id == ARCHIVE_SAMPLE

    def test_end_session_with_no_kernel_still_releases_the_pen(self):
        plane = _plane(kernel=False)
        plane.claim(**PEN)
        plane.set_sample_id(ARCHIVE_SAMPLE)
        status, body = _end_session(plane, confirm=False)
        assert status == 200
        assert body["steps"] == [
            {"kind": "abort_workflow", "code": 409, "reason": NO_KERNEL_REASON}
        ]
        assert plane.pen is None and plane.sample_id is None

    def test_end_session_keeps_pen_until_abort_is_confirmed(self):
        plane = _plane()
        plane.claim(**PEN)
        plane.set_sample_id(ARCHIVE_SAMPLE)

        async def scenario():
            ending = asyncio.ensure_future(
                plane.end_session(latest_frame_id=None, latest_frame_age=None)
            )
            await asyncio.sleep(0.05)
            still_held = (plane.pen, plane.sample_id)
            abort = [r for r in plane.commands if r["kind"] == "abort_workflow"][-1]
            plane.complete(abort["id"], "done")
            return still_held, await ending

        (held, sample), (status, body) = (
            asyncio.new_event_loop().run_until_complete(scenario())
        )
        assert held is not None and sample == ARCHIVE_SAMPLE
        assert status == 200 and body["released"]["holder"] == "Cedric"
        assert plane.pen is None and plane.sample_id is None

    def test_an_abort_the_kernel_never_confirms_leaves_the_pen_alone(self):
        plane = _plane()
        plane.claim(**PEN)
        plane.set_sample_id(ARCHIVE_SAMPLE)
        status, body = _end_session(plane, confirm=False, timeout=0.05)
        assert status == 409
        assert body["reason"] == ABORT_PENDING_REASON
        assert [s["kind"] for s in body["steps"]] == ["abort_workflow"]
        assert plane.pen is not None and plane.sample_id == ARCHIVE_SAMPLE
        assert plane.ending is False
        assert _submit(plane, kind="acquire_frame", params={})[0] == 200

    def test_an_abort_the_kernel_refuses_still_ends_the_session(self):
        plane = _plane()
        plane.claim(**PEN)

        async def scenario():
            ending = asyncio.ensure_future(
                plane.end_session(latest_frame_id=None, latest_frame_age=None)
            )
            await asyncio.sleep(0)
            abort = [r for r in plane.commands if r["kind"] == "abort_workflow"][-1]
            plane.complete(abort["id"], "rejected", reason="nothing running")
            return await ending

        status, _body = asyncio.new_event_loop().run_until_complete(scenario())
        assert status == 200
        assert plane.pen is None

    def test_end_session_cancels_queued_run_commands(self):
        plane = _plane()
        plane.claim(**PEN)
        assert _submit(plane, kind="acquire_frame", params={})[0] == 200
        queued = plane.commands[-1]["id"]

        _status, body = _end_session(plane)
        assert body["cancelled"] == [queued]

        handed = [plane.take_queued("k-1") for _ in (0, 1)]
        assert [r["kind"] for rows in handed for r in rows] == ["abort_workflow"]
        cancelled = plane._row_of(queued)
        assert (cancelled["status"], cancelled["reason"]) == (
            "rejected", CANCELLED_BY_END_REASON,
        )

    def test_a_command_sent_while_the_abort_confirms_is_refused_at_intake(self):
        plane = _plane()
        plane.claim(**PEN)

        async def scenario():
            ending = asyncio.ensure_future(
                plane.end_session(latest_frame_id=None, latest_frame_age=None)
            )
            await asyncio.sleep(0)
            refused = _submit(plane, kind="acquire_frame", params={})
            # The kernel takes the abort and reports it, exactly as it would
            # while the request is parked on _settled().
            taken = plane.take_queued("k-1")
            plane.complete(taken[0]["id"], "done")
            return refused, taken, await ending

        refused, taken, (status, body) = (
            asyncio.new_event_loop().run_until_complete(scenario())
        )
        assert refused[0] == 409 and refused[1]["reason"] == ENDING_REASON
        assert [r["kind"] for r in taken] == ["abort_workflow"]
        assert status == 200 and body["cancelled"] == []
        assert plane.take_queued("k-1") == []
        assert plane.ending is False

    def test_cancelling_reaches_rows_older_than_the_audit_ring(self):
        plane = _plane()
        plane.claim(**PEN)
        for _ in range(AUDIT_RING + 5):
            assert _submit(plane, kind="acquire_frame", params={})[0] == 200
        oldest = plane.queue[0]
        assert plane._row_of(oldest["id"]) is None

        _status, body = _end_session(plane)
        assert len(body["cancelled"]) == AUDIT_RING + 5
        assert (oldest["status"], oldest["reason"]) == (
            "rejected", CANCELLED_BY_END_REASON,
        )
        assert {"type": "command", "row": oldest} in plane.sent
        assert not [r for r in plane.queue if r["kind"] == "acquire_frame"]

    def test_a_pause_after_a_drain_runs_before_the_rest_of_the_batch(self):
        plane = _plane()
        plane.set_capabilities({"beam_blank": True})
        plane.claim(**PEN)
        assert _submit(plane, kind="acquire_frame", params={})[0] == 200
        assert _submit(plane)[0] == 200

        # The kernel takes one row per poll, so what it has not asked for yet
        # is still the companion's to reorder — and to cancel.
        assert [r["kind"] for r in plane.take_queued("k-1")] == ["acquire_frame"]
        assert plane.pause(latest_frame_id=None, latest_frame_age=None)[0] == 200

        handed = [plane.take_queued("k-1") for _ in range(3)]
        assert [r["kind"] for rows in handed for r in rows] == [
            "set_live", "set_blank",
        ]

    def test_a_pen_stolen_while_the_abort_confirms_is_left_alone(self):
        plane = _plane()
        plane.claim("Cedric", "web", "aligning", session="tab-a")
        plane.set_sample_id(ARCHIVE_SAMPLE, session="tab-a")

        async def scenario():
            ending = asyncio.ensure_future(
                plane.end_session(
                    latest_frame_id=None, latest_frame_age=None, session="tab-a"
                )
            )
            await asyncio.sleep(0)
            plane.break_glass("Ada", "web", "drifting", session="tab-b")
            abort = [r for r in plane.commands if r["kind"] == "abort_workflow"][-1]
            plane.complete(abort["id"], "done")
            return await ending

        status, body = asyncio.new_event_loop().run_until_complete(scenario())
        assert status == 409
        assert body["reason"] == PEN_CHANGED_REASON
        assert plane.pen["holder"] == "Ada"
        assert plane.sample_id == ARCHIVE_SAMPLE

    def test_a_second_end_request_cannot_clear_the_next_holders_pen(self):
        plane = _plane()
        plane.claim("Cedric", "web", "aligning", session="tab-a")

        async def scenario():
            first = asyncio.ensure_future(
                plane.end_session(
                    latest_frame_id=None, latest_frame_age=None, session="tab-a"
                )
            )
            second = asyncio.ensure_future(
                plane.end_session(
                    latest_frame_id=None, latest_frame_age=None, session="tab-a"
                )
            )
            await asyncio.sleep(0)
            for row in [r for r in plane.commands if r["kind"] == "abort_workflow"]:
                plane.complete(row["id"], "done")
            return await first, await second

        (first, _b1), (second, _b2) = (
            asyncio.new_event_loop().run_until_complete(scenario())
        )
        assert {first, second} == {200, 409}

        plane.claim("Ada", "web", "mine now", session="tab-b")
        assert plane.pen["holder"] == "Ada"

    def test_an_abort_that_errors_keeps_the_pen(self):
        plane = _plane()
        plane.claim(**PEN)
        plane.set_sample_id(ARCHIVE_SAMPLE)

        async def scenario():
            ending = asyncio.ensure_future(
                plane.end_session(latest_frame_id=None, latest_frame_age=None)
            )
            await asyncio.sleep(0)
            abort = [r for r in plane.commands if r["kind"] == "abort_workflow"][-1]
            plane.complete(abort["id"], "error", reason="stage did not answer")
            return await ending

        status, body = asyncio.new_event_loop().run_until_complete(scenario())
        assert status == 409
        assert body["reason"].startswith(ABORT_FAILED_REASON)
        assert "stage did not answer" in body["reason"]
        assert body["steps"][-1]["status"] == "error"
        assert plane.pen is not None and plane.sample_id == ARCHIVE_SAMPLE


class TestSessionBoundary:
    def test_sample_id_survives_pen_churn(self):
        plane = _plane()
        plane.claim("Cedric", "web", "aligning", session="tab-a")
        plane.set_sample_id(ARCHIVE_SAMPLE, session="tab-a")

        plane.release("Cedric", "web", session="tab-a")
        assert plane.pen is None and plane.sample_id == ARCHIVE_SAMPLE

        plane.claim("Cedric", "notebook", "scripting", session="kernel-1")
        assert plane.sample_id == ARCHIVE_SAMPLE

        plane.break_glass("Ada", "web", "drifting", session="tab-b")
        assert plane.sample_id == ARCHIVE_SAMPLE
        assert plane.snapshot()["sample_id"] == ARCHIVE_SAMPLE

        _end_session(plane, session="tab-b")
        assert plane.sample_id is None

    def test_second_client_cannot_mutate_or_end_an_unbound_pen_session(self):
        plane = _plane()
        plane.claim("Cedric", "notebook", "scripting")
        assert plane.pen["session"] is None

        # An unbound pen names no session, so the session gate cannot judge
        # one: every caller passes it, exactly as _veto has always let any
        # caller submit commands against a notebook's pen.
        assert _submit(plane, session="tab-b")[0] == 200
        assert plane.set_sample_id(ARCHIVE_SAMPLE, session="tab-b")[0] == 200
        assert _end_session(plane, session="tab-b")[0] == 200
        assert plane.pen is None and plane.sample_id is None
