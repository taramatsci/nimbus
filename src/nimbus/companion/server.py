"""The companion process: ZMQ SUB in, WebSocket out, command relay in between.

This is the long-lived half of the pair. It **binds** the frame port and stays
up across kernel restarts, so a notebook can die and reconnect without the
browser tab noticing anything worse than a ``publisher: disconnected`` badge.

Two things it deliberately does not do:

* **It never touches the microscope.** The kernel owns the one REQ socket and
  all instrument state. Commands from the browser are *queued* here and pulled
  by the kernel's ``attend()`` loop, which executes them on its own thread and
  reports back. The companion is a mailbox, never a second operator.
* **No history.** Exactly one frame and one stage state are cached — the latest.
  This is a live view, not a data store; frames are on disk (or in the kernel)
  already, and buffering megabytes of pixels for a browser that may never
  reconnect is how a viewer turns into an OOM. The one exception is the command
  audit ring (200 rows, text), which is replayed to new browsers so a page
  reload does not erase who did what.

Fan-out to browsers goes through a bounded outbox per client, drained by one
task per client. The ZMQ pump only ever *enqueues*, so a tab that has stopped
reading — a backgrounded laptop, a paused debugger — cannot hold the pump and
starve every other tab. Its outbox overflows and sheds frames instead.

Arbitration (who may command, and when) lives in :mod:`.control`.

What little hardening there is here is sized to the deployment: one operator,
one workstation, reached over an SSH port forward. There are no user accounts
and there will not be. What *is* enforced is that nothing unbounded can be
stored or connected (a client cap, a size cap on anything replayed) and that
the relay endpoints cannot be impersonated from off-box — see :mod:`.tokens`
for why that one is worth a secret and the rest is not.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import secrets
import struct
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Optional

import zmq
import zmq.asyncio

from .._optional import missing

try:
    from fastapi import Body, FastAPI, Request, WebSocket, WebSocketDisconnect
    from fastapi.responses import HTMLResponse, JSONResponse, Response
    from fastapi.staticfiles import StaticFiles
except ImportError as exc:  # pragma: no cover - covered by a sys.modules test
    raise missing("The companion server", exc, extra="companion") from exc

from ..runs import catalog
from ..runs.storage import resolve_data_root
from .bookmarks import (
    MAX_BOOKMARKS,
    POSE_KEYS,
    STAGE_STALE_AFTER,
    BookmarkStore,
    thumbnail_data_uri,
)
from .control import ControlPlane
from .tokens import (
    KERNEL_TOKEN_HEADER,
    generate_kernel_token,
    is_loopback,
    kernel_token_path,
    read_kernel_token,
    write_kernel_token,
)

DEFAULT_FRAMES_ADDRESS = "tcp://127.0.0.1:8642"

# How many browsers may be connected at once. Each one costs a task, a socket
# and a bounded outbox; the cap exists so a reconnect loop in a tab nobody is
# watching cannot walk the companion out of file descriptors.
DEFAULT_MAX_CLIENTS = 8

__all__ = [
    "create_app",
    "generate_kernel_token",
    "kernel_token_path",
    "pack_frame_message",
    "read_kernel_token",
    "sniff_image_type",
    "validate_frame",
    "write_kernel_token",
]

# No message at all from the kernel for this long ⇒ report the publisher gone.
# A hard-killed kernel never gets to send ``bye``, so silence is the only
# evidence the browser will ever get.
DEFAULT_PUBLISHER_TIMEOUT = 15.0

# Payload sizes the browser can unpack, and the only dtypes we forward.
ITEMSIZE = {"uint8": 1, "uint16": 2, "int32": 4, "float32": 4, "float64": 8}

#: Content types for the quick-look images ``runs/storage.py`` writes, keyed by
#: the file's own leading bytes rather than by the name in the manifest.
PREVIEW_SIGNATURES = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
)

#: Elements one net-counts request will compute. Each is a full pass over the
#: cube, and no screen browses more than a handful at once.
MAX_NET_ELEMENTS = 8

# Broadcast but never cached: writing these into last_state would evict
# the stage pose that stage_pose() and bookmark saves read back.
UNCACHED_STATE_KINDS = (
    "eds_spectrum", "eds_map", "blobs", "point_study", "roi_study", "teach",
    "teach_model", "scan",
)

log = logging.getLogger("nimbus.companion")


def pack_frame_message(header: dict[str, Any], array_bytes: bytes) -> bytes:
    """Pack one binary WebSocket frame message.

    Layout: little-endian ``uint32`` header length, then the UTF-8 JSON header,
    then the array bytes verbatim. Pure function so the framing is testable
    without standing up a server.
    """
    blob = json.dumps(header, allow_nan=False).encode("utf-8")
    return struct.pack("<I", len(blob)) + blob + array_bytes


def sniff_image_type(blob: bytes) -> Optional[str]:
    """The content type the bytes themselves declare, or ``None``."""
    for signature, media_type in PREVIEW_SIGNATURES:
        if blob.startswith(signature):
            return media_type
    return None


def default_static_dir() -> Path:
    """Where the built web app lives, checkout first, wheel second.

    Two deployments have to work from the same code: a developer running out of
    a git checkout (``web-app/dist`` at the repo root, three parents up from
    this file, rebuilt by ``npm run build``) and the scope PC, where ``pip
    install nimbus[companion]`` is the whole install and there is no Node
    toolchain — there the UI is vendored into the wheel at
    ``nimbus/companion/static`` (see ``pyproject.toml``).

    The checkout wins when both exist, so an edit-and-rebuild loop is never
    shadowed by a stale copy inside an installed package. Returns the packaged
    path even when it is missing; the caller shows the "not built" page.
    """
    repo = Path(__file__).resolve().parents[3] / "web-app" / "dist"
    if repo.is_dir():
        return repo
    try:
        from importlib.resources import files

        packaged = Path(str(files("nimbus.companion") / "static"))
    except Exception:  # noqa: BLE001 — zipped or exotic loader; fall back
        packaged = Path(__file__).resolve().parent / "static"
    return packaged


_NOT_BUILT_HTML = """<!doctype html>
<title>NIMBUS Companion</title>
<style>
 body{font:16px/1.6 system-ui,sans-serif;margin:6rem auto;max-width:40rem;padding:0 1.5rem}
 code{background:#eee;padding:.15em .4em;border-radius:3px}
 pre{background:#eee;padding:1rem;border-radius:6px;overflow-x:auto}
</style>
<h1>NIMBUS Companion</h1>
<p>The server is running, but the web app has not been built.</p>
<pre>cd web-app
npm install
npm run build</pre>
<p>Then reload this page. The WebSocket endpoint is live regardless, at
<code>/ws</code>.</p>
"""


class _Client:
    """One browser: a bounded outbox and the task that drains it.

    Producers call :meth:`send`, which never blocks and never awaits. When the
    outbox is full the *oldest queued frame* is shed first: a stale frame is
    worthless to a live view, while dropping a status or stage message would
    leave the browser displaying a lie.

    The initial burst goes in a second, unbounded queue drained ahead of the
    outbox. It is a one-shot backlog (status, pen, capabilities and up to 200
    audit rows) queued before the client is registered, and it must arrive
    whole: shedding half a replayed audit trail is worse than not replaying it.
    Live traffic stays bounded regardless, because it never lands here.
    """

    MAX_QUEUED = 4

    def __init__(
        self, ws: WebSocket, on_burst_drained: Optional[Callable[[], None]] = None
    ) -> None:
        self.ws = ws
        self._burst: deque[tuple[str, Any]] = deque()
        self._out: deque[tuple[str, Any]] = deque()
        self._wake = asyncio.Event()
        self._stopped = False
        self.dropped = 0
        # Called once, when the last burst message has been written. Live
        # transitions that landed during the burst compete for a bounded outbox
        # and can be shed, so the hub follows the burst with a cheap resync.
        self._on_burst_drained = on_burst_drained
        self._resynced = False

    def send_first(self, kind: str, payload: Any) -> None:
        """Queue one message of the initial burst: never shed, always ahead of
        live traffic."""
        if self._stopped:
            return
        self._burst.append((kind, payload))
        self._wake.set()

    def send(self, kind: str, payload: Any, shed: bool = True) -> None:
        """Queue one live message.

        ``shed=False`` skips the overflow trim for this *append only*: the
        resync burst is written as one synchronous batch of a dozen messages,
        and trimming as it goes would shed the first half of it before the
        sender task ever ran. Later live traffic can still evict them, which is
        the same best-effort deal every status message gets.
        """
        if self._stopped:
            return
        self._out.append((kind, payload))
        if not shed:
            self._wake.set()
            return
        while len(self._out) > self.MAX_QUEUED:
            self.dropped += 1
            # Never shed the message just appended — it is the freshest thing
            # in the queue and the whole point of dropping the others.
            for i in range(len(self._out) - 1):
                if self._out[i][0] == "bytes":
                    del self._out[i]
                    break
            else:
                self._out.popleft()
        self._wake.set()

    def stop(self) -> None:
        self._stopped = True
        self._burst.clear()
        self._out.clear()
        self._wake.set()

    async def run(self) -> None:
        """Drain burst then outbox until the socket dies. Any send error ends
        the task, which is what tears the client down."""
        while not self._stopped:
            if not self._burst and not self._out:
                self._wake.clear()
                if not self._burst and not self._out:
                    await self._wake.wait()
                continue
            queue = self._burst if self._burst else self._out
            kind, payload = queue.popleft()
            if kind == "text":
                await self.ws.send_text(payload)
            else:
                await self.ws.send_bytes(payload)
            if not self._burst and not self._resynced:
                self._resynced = True
                if self._on_burst_drained is not None:
                    with contextlib.suppress(Exception):
                        self._on_burst_drained()


async def _park(ws: WebSocket) -> None:
    """Nothing is expected from the browser; this read exists only to notice
    that the client went away."""
    with contextlib.suppress(WebSocketDisconnect):
        while True:
            await ws.receive_text()


class _Hub:
    """Latest-frame cache plus the set of connected browsers."""

    def __init__(self, bookmarks_file: Optional[str | Path] = None) -> None:
        self.clients: set[_Client] = set()
        self.last_frame: Optional[tuple[dict[str, Any], bytes]] = None
        # Arrival of :attr:`last_frame` on the *monotonic* clock. The header's
        # ``received_at`` is wall time and stays that way because the browser
        # displays it; freshness is decided here, where an NTP step or a
        # daylight-saving jump cannot make a five-minute-old frame look
        # commandable.
        self.last_frame_mono: Optional[float] = None
        self.last_state: Optional[dict[str, Any]] = None
        # Arrival of :attr:`last_state`, on the same monotonic clock and for
        # the same reason as :attr:`last_frame_mono`: a bookmark is saved from
        # this cache, and a pose the kernel published five minutes ago is not
        # where the microscope is.
        self.last_state_mono: Optional[float] = None
        self.last_study: Optional[dict[str, Any]] = None
        # Which relay loop published it. A study belongs to the kernel that is
        # running it, and a different kernel attaching does not inherit it:
        # replaying its handoff card there would offer the operator a button
        # for a workflow that does not exist.
        self.last_study_kernel: Optional[str] = None
        self.bookmarks = BookmarkStore(bookmarks_file)
        self.publisher_status = "disconnected"
        self.publisher_source: Optional[str] = None
        self.last_message_at = time.monotonic()
        self.bad_frames = 0  # consecutive rejects, so we log per burst
        self.control = ControlPlane(self.broadcast_text, self.note_kernel_change)

    # -- what a command may aim at ----------------------------------------

    def latest_frame_id(self) -> Optional[int]:
        if self.last_frame is None:
            return None
        try:
            return int(self.last_frame[0]["frame_id"])
        except (KeyError, TypeError, ValueError):
            return None

    def latest_frame_age(self) -> Optional[float]:
        """Seconds since the newest frame *arrived here*.

        Deliberately the companion's own clock rather than the kernel's ``ts``:
        the scope PC and the laptop are not synchronised, and a clock skew must
        not be able to make an old frame look fresh enough to command against.
        Monotonic, so the same is true of the companion's *own* clock being
        stepped mid-session.
        """
        if self.last_frame is None:
            return None
        if self.last_frame_mono is None:
            # A frame parked by hand (a test, a debug REPL) has no monotonic
            # stamp; fall back to the wall-clock header rather than calling it
            # infinitely fresh.
            try:
                return time.time() - float(self.last_frame[0]["received_at"])
            except (KeyError, TypeError, ValueError):
                return None
        return time.monotonic() - self.last_frame_mono

    def latest_stage_age(self) -> Optional[float]:
        """Seconds since the cached stage state arrived, or ``None``.

        Monotonic like :meth:`latest_frame_age`. A state parked by hand (a
        test, a debug REPL) has no monotonic stamp and falls back to the
        publisher's wall-clock ``ts`` rather than being called infinitely
        fresh.
        """
        if self.last_state is None:
            return None
        if self.last_state_mono is None:
            try:
                return time.time() - float(self.last_state["ts"])
            except (KeyError, TypeError, ValueError):
                return None
        return time.monotonic() - self.last_state_mono

    def stage_pose(self) -> Optional[dict[str, float]]:
        """The cached stage position as five finite floats, or ``None``.

        ``None`` covers every way this can be unusable at once — nothing
        cached, a state message that is not a stage one, an axis the kernel
        published as ``null`` because the readback failed. The caller turns
        that into one refusal; there is no partial pose worth bookmarking.
        """
        state = self.last_state
        if not isinstance(state, dict):
            return None
        stage = state.get("stage")
        if not isinstance(stage, dict):
            return None
        pose: dict[str, float] = {}
        for key in POSE_KEYS:
            value = stage.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return None
            value = float(value)
            if not math.isfinite(value):
                return None
            pose[key] = value
        return pose

    def note_kernel_change(self, reattached: bool) -> None:
        """Re-state or discard the cached ROI study, as the kernel decides.

        ``expire_kernel`` detaches on relay *silence*, which a live loop can
        produce, and the browser drops an awaiting that arrives while the badge
        says detached. Nothing else re-sends it — the cache is replayed on
        connect and resync only — so the operator would sit without a handoff
        card until the tab was reloaded. That is only true for the loop that
        published it: a *different* kernel is not running that study, so its
        card is dropped rather than offered to a loop that cannot answer it.
        """
        if self.last_study is None:
            return
        if self.control.kernel_id != self.last_study_kernel:
            self.last_study = None
            self.last_study_kernel = None
            return
        if reattached:
            self.broadcast_text(self.last_study)

    def bookmarks_message(self) -> dict[str, Any]:
        return {"type": "bookmarks", "bookmarks": self.bookmarks.list()}

    def broadcast_bookmarks(self) -> None:
        self.broadcast_text(self.bookmarks_message())

    def publisher_message(self) -> dict[str, Any]:
        return {
            "type": "publisher",
            "status": self.publisher_status,
            "source": self.publisher_source,
        }

    def broadcast_text(self, payload: dict[str, Any]) -> None:
        try:
            blob = json.dumps(payload, allow_nan=False)
        except (TypeError, ValueError):
            log.warning("companion dropped an unencodable message: %r", payload)
            return
        for client in list(self.clients):
            client.send("text", blob)

    def broadcast_bytes(self, data: bytes) -> None:
        for client in list(self.clients):
            client.send("bytes", data)

    def initial_burst(self, client: _Client) -> None:
        """Queue identity, publisher status and the cached state/frame.

        Queued *before* the client joins :attr:`clients`, so ordering against
        live traffic is guaranteed by the single sender task rather than by
        luck.
        """
        control = self.control
        control.refresh_disk()
        messages: list[dict[str, Any]] = [
            {"type": "hello", "mode": "mirror"},
            self.publisher_message(),
            control.pen_message(),
            control.capabilities_message(),
            control.kernel_message(),
            control.dose_message(),
            control.live_message(),
            control.busy_message(),
            control.sample_message(),
            control.disk_message(),
            self.bookmarks_message(),
        ]
        # The audit ring, oldest first, one message per row exactly as live
        # transitions arrive — so the browser has a single code path.
        messages.extend({"type": "command", "row": row} for row in control.commands)
        if self.last_study is not None:
            messages.append(self.last_study)
        if self.last_state is not None:
            messages.append(self.last_state)
        for message in messages:
            try:
                client.send_first("text", json.dumps(message, allow_nan=False))
            except (TypeError, ValueError):
                log.warning("companion dropped an unencodable burst message")
        if self.last_frame is not None:
            header, blob = self.last_frame
            client.send_first("bytes", pack_frame_message(header, blob))

    def resync(self, client: _Client) -> None:
        """Re-state the world to one client, on the ordinary outbox.

        Runs when that client's initial burst has finished writing. Between the
        burst being queued and it being sent, live transitions go through the
        bounded outbox and may be shed — a pen change or a command result lost
        there would leave this browser wrong until the next one. Re-sending the
        current pen, kernel, dose, capabilities and the last few rows costs a
        few hundred bytes and closes that window; every one of these messages
        is idempotent on the client.
        """
        # The bookmark list rides along for the same reason the pen does: a
        # mutation broadcast while the burst was still being written can be
        # shed from the bounded outbox, and a browser holding a deleted region
        # would offer to drive the stage to it.
        for message in [*self.control.resync_messages(), self.bookmarks_message()]:
            try:
                blob = json.dumps(message, allow_nan=False)
            except (TypeError, ValueError):
                continue
            # Ordered behind whatever live traffic is already queued — a resync
            # that jumped the queue could land *before* an older transition and
            # let that older row overwrite it.
            client.send("text", blob, shed=False)


def validate_frame(meta: Any, payload: bytes) -> Optional[str]:
    """Return why this frame is unusable, or ``None`` if it checks out.

    A publisher is another process and may be an old build, a half-written
    experiment, or garbage; anything cached here is served to every browser
    that connects afterwards, so a frame whose header disagrees with its
    payload must never reach the cache.
    """
    if not isinstance(meta, dict):
        return "meta is not an object"
    dtype = meta.get("dtype")
    if dtype not in ITEMSIZE:
        return f"dtype {dtype!r} not supported"
    shape = meta.get("shape")
    if not isinstance(shape, list) or len(shape) != 2:
        return f"shape {shape!r} is not [height, width]"
    if not all(isinstance(n, int) and not isinstance(n, bool) and n > 0
               for n in shape):
        return f"shape {shape!r} is not two positive ints"
    expected = shape[0] * shape[1] * ITEMSIZE[dtype]
    if len(payload) != expected:
        return f"payload is {len(payload)} bytes, header implies {expected}"
    for key in ("frame_id", "ts"):
        value = meta.get(key)
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return f"{key} {value!r} is not numeric"
    # Provenance is optional in both directions: a kernel older than the field
    # omits it, and a kernel newer than this companion may send an ``origin``
    # this build has never heard of. Only the *type* is checked — rejecting an
    # unknown value would throw away the pixels over a label, and the browser
    # already has to tolerate a frame with no provenance at all.
    for key in ("origin", "client_ref"):
        value = meta.get(key)
        if value is not None and not isinstance(value, str):
            return f"{key} {value!r} is not a string"
    try:
        # The header is re-encoded for the browser, whose JSON.parse rejects
        # NaN/Infinity — catch that here rather than at fan-out time.
        json.dumps(meta, allow_nan=False)
    except (TypeError, ValueError) as exc:
        return f"meta is not strict JSON ({exc})"
    return None


async def _zmq_pump(
    app: FastAPI, sock: zmq.asyncio.Socket, publisher_timeout: float
) -> None:
    """Receive kernel messages forever, cache them, fan them out.

    The socket arrives already bound (see :func:`create_app`) so a port clash
    fails startup instead of leaving a healthy HTTP server with dead ingestion.
    Polls rather than blocking on ``recv`` so silence is observable.
    """
    hub: _Hub = app.state.hub
    poll_ms = max(50, min(500, int(publisher_timeout * 1000 / 3)))
    try:
        while True:
            # Kernel-relay liveness is checked on every turn of this loop, not
            # on a task of its own: the pump is already the process heartbeat.
            hub.control.expire_kernel(publisher_timeout)
            hub.control.refresh_disk()
            if await sock.poll(timeout=poll_ms):
                parts = await sock.recv_multipart()
                hub.last_message_at = time.monotonic()
                try:
                    _handle(hub, parts)
                except Exception:  # noqa: BLE001 — malformed message, not fatal
                    log.debug("companion dropped a malformed message", exc_info=True)
                continue
            if (
                hub.publisher_status == "connected"
                and time.monotonic() - hub.last_message_at > publisher_timeout
                and not hub.control.busy_holds()
            ):
                # A kernel killed with -9 never sends ``bye``; silence is the
                # only signal that the badge is stale.
                hub.publisher_status = "disconnected"
                hub.broadcast_text(hub.publisher_message())
    except asyncio.CancelledError:
        raise  # ordinary shutdown; nothing to report
    except Exception:  # noqa: BLE001
        log.exception("companion frame pump stopped; frame ingestion is dead")


def _note_publisher_alive(hub: _Hub, source: Optional[str]) -> None:
    """Data implies a live publisher. ZMQ PUB drops anything sent before a
    subscriber's handshake completes, so the ``hello`` that follows a kernel
    restart is routinely lost — inferring liveness from the first frame keeps
    the browser badge honest."""
    if hub.publisher_status != "connected":
        hub.publisher_status = "connected"
        hub.publisher_source = source
        hub.broadcast_text(hub.publisher_message())


def _handle(hub: _Hub, parts: list[bytes]) -> None:
    topic = parts[0]
    if topic == b"frame" and len(parts) >= 3:
        meta = json.loads(parts[1].decode("utf-8"))
        reason = validate_frame(meta, parts[2])
        if reason is not None:
            hub.bad_frames += 1
            if hub.bad_frames == 1:  # once per burst, not once per frame
                log.warning("companion rejected a frame: %s", reason)
            return
        hub.bad_frames = 0
        header = dict(meta)
        header["type"] = "frame"
        header["received_at"] = time.time()
        hub.last_frame = (header, parts[2])
        hub.last_frame_mono = time.monotonic()
        _note_publisher_alive(hub, meta.get("source"))
        hub.broadcast_bytes(pack_frame_message(header, parts[2]))
    elif topic == b"state" and len(parts) >= 2:
        state = json.loads(parts[1].decode("utf-8"))
        if not isinstance(state, dict):
            return
        _note_publisher_alive(hub, hub.publisher_source)
        kind = state.get("kind")
        if kind in ("dose", "capabilities", "live", "busy"):
            # Both ride the state topic but are their own WS messages and their
            # own caches: neither may evict the stage position from last_state,
            # and both are believed only from the publisher we are listening to
            # — a dying kernel must not rewrite the live one's guardrail. The
            # publisher may be *adopted* here when none is known: a PUB socket
            # drops what it sends before the subscriber's handshake lands, so
            # the ``hello`` carrying the capability set is routinely lost, and
            # discarding the state that re-states it would leave the browser
            # with a greyed-out blanker for the rest of the session.
            if not hub.control.note_publisher(
                state.get("publisher_id"), adopt_if_unset=True
            ):
                return
            if kind == "dose":
                hub.control.set_dose(state)
            elif kind == "live":
                hub.control.set_live(state)
            elif kind == "busy":
                hub.control.set_busy(state)
            else:
                hub.control.set_capabilities(state.get("capabilities"))
            return
        state["type"] = "state"
        if kind == "roi_study":
            hub.last_study = state
            hub.last_study_kernel = hub.control.kernel_id
        if kind == "teach":
            hub.control.set_teach(state)
        if kind not in UNCACHED_STATE_KINDS:
            hub.last_state = state
            hub.last_state_mono = time.monotonic()
        hub.broadcast_text(state)
    elif topic == b"hello" and len(parts) >= 2:
        info = json.loads(parts[1].decode("utf-8"))
        if isinstance(info, dict):
            # The newest publisher wins outright: whatever was publishing
            # before is either dead or about to be, and its ``bye`` must not
            # take this one's badge down with it.
            hub.control.adopt_publisher(info.get("publisher_id"))
        hub.publisher_status = "connected"
        hub.publisher_source = info.get("source") if isinstance(info, dict) else None
        if isinstance(info, dict) and info.get("capabilities") is not None:
            hub.control.set_capabilities(info.get("capabilities"))
        hub.broadcast_text(hub.publisher_message())
    elif topic == b"bye":
        info: Any = None
        if len(parts) >= 2:
            with contextlib.suppress(ValueError, UnicodeDecodeError):
                info = json.loads(parts[1].decode("utf-8"))
        if isinstance(info, dict) and not hub.control.note_publisher(
            info.get("publisher_id")
        ):
            return  # goodbye from a publisher that has already been replaced
        hub.publisher_status = "disconnected"
        hub.broadcast_text(hub.publisher_message())


def _unknown_bookmark(bookmark_id: str) -> JSONResponse:
    return JSONResponse(
        status_code=404,
        content={
            "error": "unknown bookmark",
            "reason": (
                f"no bookmark {bookmark_id!r} — it may have been deleted from "
                "another tab"
            ),
        },
    )


def _resolve_bookmark(
    hub: _Hub, kind: Any, params: Any
) -> tuple[Any, Optional[str]]:
    """Turn ``restore_bookmark {bookmark_id}`` into a command carrying a pose.

    The kernel keeps no bookmark store: it is a different process on a
    different release schedule, and an id it had to resolve itself would be an
    id it could resolve *differently*. So the companion embeds the five axes
    here, before the command is queued — the audit row then shows the numbers
    the stage was asked for, which is the only form of this command anybody can
    check after the fact.

    Returns the params to submit and a veto reason, if any. Every other kind
    passes straight through.
    """
    # ``kind`` is raw from the browser; the control plane strips it before
    # matching and so must this, or a stray space would queue a restore with
    # no pose in it.
    kind = kind.strip() if isinstance(kind, str) else kind
    if kind != "restore_bookmark" or not isinstance(params, dict):
        return params, None
    bookmark_id = params.get("bookmark_id")
    if not isinstance(bookmark_id, str) or not bookmark_id.strip():
        return params, None  # validate_params names the field
    record = hub.bookmarks.get(bookmark_id.strip())
    if record is None:
        return params, (
            f"unknown bookmark {bookmark_id.strip()!r} — it may have been "
            "deleted from another tab"
        )
    resolved = dict(params)
    resolved["bookmark_id"] = record["id"]
    resolved["name"] = record["name"]
    # Bare axis names, metres and radians, exactly as the record stores them.
    resolved.update({key: record[key] for key in POSE_KEYS})
    return resolved, None


def create_app(
    frames_address: str = DEFAULT_FRAMES_ADDRESS,
    static_dir: Optional[str | Path] = None,
    publisher_timeout: float = DEFAULT_PUBLISHER_TIMEOUT,
    kernel_token: Optional[str] = None,
    max_clients: int = DEFAULT_MAX_CLIENTS,
    bookmarks_file: Optional[str | Path] = None,
    data_root: Optional[str | Path] = None,
) -> FastAPI:
    """Build the companion ASGI app.

    ``frames_address`` is **bound** (not connected) — see the module docstring
    — during startup, so a port clash kills the process instead of serving a
    healthy-looking page that will never show a frame. ``static_dir`` defaults
    to the repo's ``web-app/dist``; if it is missing the root route explains
    how to build it rather than 404-ing. ``publisher_timeout`` is how long the
    kernel may stay silent before the browser is told it is gone.

    ``kernel_token`` guards ``/api/kernel/*``: with one set, an off-box caller
    must present it in the ``X-Kernel-Token`` header, while a loopback caller
    (the kernel, one process over) needs nothing. That is the whole threat
    model — this is a single-operator tool reached over a port forward, and the
    thing worth preventing is a machine on the LAN impersonating the relay and
    swallowing the operator's commands. With no token the check is off, which
    is what an in-process test or a purely local run gets.

    ``bookmarks_file`` overrides where the ROI library is persisted (default
    ``~/.nimbus/companion/bookmarks.json``) — a second companion on one
    machine, or a test, keeps its own.

    ``data_root`` is where ``/api/runs`` looks for archived runs; ``None``
    means ``NIMBUS_DATA_ROOT``, resolved per request rather than at startup so
    a companion started before the variable was exported reports the same
    refusal the experiments do instead of serving an empty gallery.
    """
    static_path = Path(static_dir) if static_dir is not None else default_static_dir()

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.hub = _Hub(bookmarks_file)
        ctx = zmq.asyncio.Context.instance()
        sock = ctx.socket(zmq.SUB)
        sock.setsockopt(zmq.RCVHWM, 8)
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.SUBSCRIBE, b"")
        try:
            sock.bind(frames_address)
        except zmq.ZMQError as exc:
            sock.close(linger=0)
            raise RuntimeError(
                f"companion cannot bind the frame port {frames_address}: {exc}. "
                "Another companion is probably already running — stop it, or "
                "start this one with a different --frames-port."
            ) from exc
        app.state.zmq_socket = sock
        task = asyncio.create_task(_zmq_pump(app, sock, publisher_timeout))
        app.state.pump = task
        try:
            yield
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
            sock.close(linger=0)

    app = FastAPI(title="NIMBUS Companion", lifespan=lifespan)
    app.state.hub = _Hub(bookmarks_file)  # usable before/without lifespan
    app.state.frames_address = frames_address
    app.state.static_dir = static_path
    app.state.kernel_token = kernel_token
    app.state.max_clients = max(1, int(max_clients))
    app.state.data_root = data_root

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:  # noqa: ANN202
        hub: _Hub = app.state.hub
        await ws.accept()
        if len(hub.clients) >= app.state.max_clients:
            # Refuse loudly rather than by silently dropping frames: a tab that
            # is told why can say so, and a reconnect storm cannot grow the
            # process without bound.
            with contextlib.suppress(Exception):
                await ws.send_text(json.dumps({
                    "type": "error",
                    "error": "too many clients",
                    "reason": (
                        f"companion is serving its limit of "
                        f"{app.state.max_clients} clients — close a tab, or "
                        "start it with --max-clients"
                    ),
                }))
            with contextlib.suppress(Exception):
                await ws.close(code=1013, reason="too many clients")
            return
        client = _Client(ws)
        client._on_burst_drained = lambda: hub.resync(client)
        # Burst first, register second: the sender task sees hello, status,
        # cached state and cached frame ahead of any live traffic, so the
        # browser can never be handed a frame before it has been told who is
        # publishing it.
        hub.initial_burst(client)
        hub.clients.add(client)

        sender = asyncio.create_task(client.run())
        reader = asyncio.create_task(_park(ws))
        try:
            # Either side finishing means this client is done: a send error is
            # as terminal as a disconnect.
            await asyncio.wait({sender, reader}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            hub.clients.discard(client)
            client.stop()
            for task in (sender, reader):
                task.cancel()
            for task in (sender, reader):
                with contextlib.suppress(BaseException):
                    await task

    # -- control plane: pen, commands, kernel relay -------------------------
    #
    # Registered before the static mount at "/" — Starlette matches routes in
    # registration order, so an /api path added afterwards would be swallowed
    # by the SPA handler and return index.html instead of JSON.

    def _control() -> ControlPlane:
        return app.state.hub.control

    def _reply(result: tuple[int, dict[str, Any]]):
        status, payload = result
        return JSONResponse(status_code=status, content=payload)

    def _kernel_denied(request: Request):
        """``None`` if this caller may act as the kernel, else the 403.

        Loopback peers pass without a token so ``attend()`` stays zero-config
        on the workstation; everyone else must present the one the companion
        printed at startup. A *wrong* token is refused wherever it came from.
        """
        token = app.state.kernel_token
        if not token:
            return None
        presented = request.headers.get(KERNEL_TOKEN_HEADER)
        if presented is not None:
            if secrets.compare_digest(presented, token):
                return None
        elif is_loopback(request.client.host if request.client else None):
            return None
        return JSONResponse(
            status_code=403,
            content={
                "error": "kernel token required",
                "reason": (
                    "/api/kernel/* needs the companion's kernel token in the "
                    f"{KERNEL_TOKEN_HEADER} header when called from another "
                    "machine"
                ),
            },
        )

    @app.post("/api/pen/claim")
    async def pen_claim(body: dict[str, Any] = Body(default=None)):  # noqa: ANN202,B008
        body = body or {}
        return _reply(
            _control().claim(
                body.get("holder"),
                body.get("kind"),
                body.get("reason"),
                body.get("session"),
            )
        )

    @app.post("/api/pen/release")
    async def pen_release(body: dict[str, Any] = Body(default=None)):  # noqa: ANN202,B008
        body = body or {}
        return _reply(
            _control().release(
                body.get("holder"), body.get("kind"), body.get("session")
            )
        )

    @app.post("/api/pen/break_glass")
    async def pen_break_glass(body: dict[str, Any] = Body(default=None)):  # noqa: ANN202,B008
        body = body or {}
        return _reply(
            _control().break_glass(
                body.get("holder"),
                body.get("kind"),
                body.get("reason"),
                body.get("session"),
                body.get("expected_holder"),
            )
        )

    @app.post("/api/command")
    async def post_command(body: dict[str, Any] = Body(default=None)):  # noqa: ANN202,B008
        body = body or {}
        hub: _Hub = app.state.hub
        params, veto = _resolve_bookmark(hub, body.get("kind"), body.get("params"))
        return _reply(
            hub.control.submit(
                body.get("kind"),
                params,
                body.get("frame_id"),
                latest_frame_id=hub.latest_frame_id(),
                latest_frame_age=hub.latest_frame_age(),
                holder=body.get("holder"),
                holder_kind=body.get("holder_kind"),
                session=body.get("session"),
                client_ref=body.get("client_ref"),
                veto=veto,
            )
        )

    # -- the session: sample id, pause, end --------------------------------

    @app.post("/api/session/sample_id")
    async def set_sample_id(body: dict[str, Any] = Body(default=None)):  # noqa: ANN202,B008
        body = body or {}
        return _reply(
            _control().set_sample_id(body.get("sample_id"), body.get("session"))
        )

    @app.post("/api/session/pause")
    async def pause_session(body: dict[str, Any] = Body(default=None)):  # noqa: ANN202,B008
        body = body or {}
        hub: _Hub = app.state.hub
        return _reply(
            hub.control.pause(
                latest_frame_id=hub.latest_frame_id(),
                latest_frame_age=hub.latest_frame_age(),
                frame_id=body.get("frame_id"),
                holder=body.get("holder"),
                holder_kind=body.get("holder_kind"),
                session=body.get("session"),
                client_ref=body.get("client_ref"),
            )
        )

    @app.post("/api/session/end")
    async def end_session(body: dict[str, Any] = Body(default=None)):  # noqa: ANN202,B008
        body = body or {}
        hub: _Hub = app.state.hub
        return _reply(
            await hub.control.end_session(
                latest_frame_id=hub.latest_frame_id(),
                latest_frame_age=hub.latest_frame_age(),
                frame_id=body.get("frame_id"),
                holder=body.get("holder"),
                holder_kind=body.get("holder_kind"),
                session=body.get("session"),
                client_ref=body.get("client_ref"),
            )
        )

    # -- bookmarks (the ROI library) ---------------------------------------

    @app.get("/api/bookmarks")
    async def list_bookmarks():  # noqa: ANN202
        return {"bookmarks": app.state.hub.bookmarks.list()}

    @app.post("/api/bookmarks")
    async def create_bookmark(body: dict[str, Any] = Body(default=None)):  # noqa: ANN202,B008
        """Save where the microscope is right now, with a picture of it.

        Built from the companion's *caches* rather than from anything the
        browser sends: the pose is what the kernel last published and the
        thumbnail is the frame the operator was looking at, so a bookmark
        cannot record a position nobody was ever at. A cache older than
        :data:`~nimbus.companion.bookmarks.STAGE_STALE_AFTER` is refused for
        the same reason a stale frame refuses a move.

        No frame cached is *not* a refusal: a pose with no picture is still a
        place worth going back to.
        """
        body = body or {}
        hub: _Hub = app.state.hub
        pose = hub.stage_pose()
        if pose is None:
            return JSONResponse(
                status_code=409,
                content={
                    "error": "no stage state",
                    "reason": (
                        "no stage position has been published yet — run "
                        "attend() in the notebook, then save again"
                    ),
                },
            )
        age = hub.latest_stage_age()
        if age is None or age > STAGE_STALE_AFTER:
            return JSONResponse(
                status_code=409,
                content={
                    "error": "stale stage state",
                    "reason": (
                        "stage state is stale — acquire/attend first "
                        f"(last position is {'unknown' if age is None else f'{age:.0f}s'} old)"
                    ),
                },
            )
        thumbnail = (
            None if hub.last_frame is None
            else thumbnail_data_uri(hub.last_frame[0], hub.last_frame[1])
        )
        record = hub.bookmarks.add(
            pose,
            name=body.get("name"),
            provenance=body.get("provenance"),
            thumbnail=thumbnail,
        )
        if record is None:
            return JSONResponse(
                status_code=409,
                content={
                    "error": "bookmark library is full",
                    "reason": (
                        f"the library holds its limit of {MAX_BOOKMARKS} "
                        "bookmarks — delete one before saving another"
                    ),
                },
            )
        hub.broadcast_bookmarks()
        return record

    @app.patch("/api/bookmarks/{bookmark_id}")
    async def rename_bookmark(  # noqa: ANN202,B008
        bookmark_id: str, body: dict[str, Any] = Body(default=None)
    ):
        hub: _Hub = app.state.hub
        record = hub.bookmarks.rename(bookmark_id, (body or {}).get("name"))
        if record is None:
            return _unknown_bookmark(bookmark_id)
        hub.broadcast_bookmarks()
        return record

    @app.delete("/api/bookmarks/{bookmark_id}")
    async def delete_bookmark(bookmark_id: str):  # noqa: ANN202
        hub: _Hub = app.state.hub
        record = hub.bookmarks.delete(bookmark_id)
        if record is None:
            return _unknown_bookmark(bookmark_id)
        hub.broadcast_bookmarks()
        return {"ok": True, "id": record["id"]}

    @app.get("/api/kernel/commands")
    async def kernel_commands(  # noqa: ANN202
        request: Request, wait: float = 0.0, kernel_id: str = ""
    ):
        """Long-poll for queued commands; hand them over marked ``executing``.

        The kernel calls this from its acquire loop, so ``wait`` is capped:
        holding the request open longer than the relay's own timeout would just
        make the loop look hung.

        ``kernel_id`` identifies the relay loop. A poll from an id that has
        been displaced by a newer loop returns ``displaced`` and no commands,
        which is how the old loop learns to stop relaying instead of quietly
        taking half the operator's clicks.
        """
        denied = _kernel_denied(request)
        if denied is not None:
            return denied
        control = _control()
        if control.note_kernel(kernel_id):
            return {"displaced": True, "commands": []}
        try:
            budget = max(0.0, min(float(wait), 30.0))
        except (TypeError, ValueError):
            budget = 0.0
        deadline = time.monotonic() + budget
        rows = control.take_queued(kernel_id)
        while not rows:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(control.queued.wait(), timeout=remaining)
            if control.note_kernel(kernel_id):
                # Displaced while we were parked here: hand back nothing.
                return {"displaced": True, "commands": []}
            rows = control.take_queued(kernel_id)
        control.note_kernel(kernel_id)  # the poll itself is liveness evidence
        return {"commands": rows}

    @app.post("/api/kernel/result")
    async def kernel_result(  # noqa: ANN202,B008
        request: Request, body: dict[str, Any] = Body(default=None)
    ):
        denied = _kernel_denied(request)
        if denied is not None:
            return denied
        body = body or {}
        control = _control()
        kernel_id = body.get("kernel_id") or request.query_params.get("kernel_id")
        # A displaced loop still reports what it did: note_kernel() is told the
        # id so the badge stays honest, but its verdict is judged by
        # complete(), which knows who took the command. ``adopt=False`` because
        # posting a result must never be a way to *become* the relay.
        control.note_kernel(kernel_id, adopt=False)
        return _reply(
            control.complete(
                body.get("id"),
                body.get("status"),
                body.get("ms"),
                body.get("reason"),
                kernel_id,
            )
        )

    # -- REVIEW: the runs already on disk ----------------------------------

    # The error split the browser can act on: 503 = no data root configured
    # (an installation fact, retrying won't help), 404 = this run/asset does
    # not exist, 409 = it exists but cannot be read (store gone, corrupt
    # zarr, uncalibrated axis), 400 = the query itself is wrong. The root
    # resolves per request, not at startup, so setting NIMBUS_DATA_ROOT
    # mid-session just starts working — and it resolves exactly once, inside
    # the worker, so the value the listing walks is the value the refusal
    # named.
    def _catalog_bytes(
        fn: Callable[..., Any], args: tuple, kwargs: dict[str, Any]
    ) -> tuple[int, bytes]:
        """Whole request in the worker thread: resolve, read, encode.

        Encoding is here rather than in a ``JSONResponse`` because a net-count
        map is a megabyte of floats, and FastAPI's recursive encode-then-render
        of that runs on the event loop — which is the loop feeding every live
        frame to every browser.
        """
        try:
            root = resolve_data_root(app.state.data_root)
        except RuntimeError as exc:
            return 503, _error_bytes("no data root", str(exc))
        try:
            payload = fn(*args, root=root, **kwargs)
        except catalog.RunNotFound as exc:
            return 404, _error_bytes("unknown run", str(exc))
        except catalog.TooMany as exc:
            return 400, _error_bytes("too many", str(exc))
        except catalog.RunUnreadable as exc:
            return 409, _error_bytes("run unreadable", str(exc))
        try:
            return 200, json.dumps(payload, allow_nan=False).encode("utf-8")
        except (TypeError, ValueError) as exc:
            # allow_nan=False, because the browser's JSON.parse refuses
            # NaN/Infinity — the same rule frame headers are held to.
            return 409, _error_bytes(
                "run unreadable",
                f"this run does not encode as strict JSON ({exc})",
            )

    def _error_bytes(error: str, reason: str) -> bytes:
        return json.dumps({"error": error, "reason": reason}).encode("utf-8")

    def _bad_request(reason: str) -> Response:
        return Response(
            content=_error_bytes("bad request", reason),
            media_type="application/json",
            status_code=400,
        )

    async def _catalog_json(fn: Callable[..., Any], *args: Any, **kwargs: Any):
        status, blob = await asyncio.to_thread(_catalog_bytes, fn, args, kwargs)
        return Response(
            content=blob, media_type="application/json", status_code=status
        )

    def _optional_index(value: int) -> int | None:
        return None if value < 0 else value

    @app.get("/api/runs")
    async def list_runs(  # noqa: ANN202
        sample_id: str = "", limit: int = 0, refresh: bool = False
    ):
        if limit < 0:
            return _bad_request(
                f"limit={limit} is not a number of runs — omit it, or pass 0, "
                "for the whole listing"
            )
        return await _catalog_json(
            catalog.list_runs,
            sample_id=sample_id or None,
            limit=limit or None,
            refresh=refresh,
        )

    @app.get("/api/runs/{run_id}")
    async def get_run(run_id: str):  # noqa: ANN202
        return await _catalog_json(catalog.run_detail, run_id)

    @app.get("/api/runs/{run_id}/preview")
    async def get_run_preview(run_id: str):  # noqa: ANN202
        status, payload = await asyncio.to_thread(_read_preview, run_id)
        if status != 200:
            return Response(
                content=payload, media_type="application/json", status_code=status
            )
        media_type, image = payload
        return Response(content=image, media_type=media_type)

    def _read_preview(run_id: str):
        """Open the file once, in the worker, and decide its type from the
        bytes that came back.

        Validating a path and then handing it to a file response opens it
        twice, and a rename between the two is a different file; trusting the
        manifest's filename suffix for the content type is trusting a string
        written by whatever produced the run directory.
        """
        try:
            root = resolve_data_root(app.state.data_root)
        except RuntimeError as exc:
            return 503, _error_bytes("no data root", str(exc))
        try:
            _name, image = catalog.read_preview(run_id, root=root)
        except catalog.RunNotFound as exc:
            return 404, _error_bytes("unknown run", str(exc))
        except catalog.RunUnreadable as exc:
            return 409, _error_bytes("run unreadable", str(exc))
        media_type = sniff_image_type(image)
        if media_type is None:
            return 409, _error_bytes(
                "run unreadable",
                "the preview file is not a PNG or a JPEG — its first bytes "
                "match no image signature, so it is not served under a guessed "
                "content type",
            )
        return 200, (media_type, image)

    @app.get("/api/runs/{run_id}/spectra")
    async def get_run_spectra(  # noqa: ANN202
        run_id: str, event: int = -1, point: int = -1
    ):
        if event < -1 or point < -1:
            return _bad_request(
                "event= and point= are indices; omit them for every spectrum "
                "the run holds"
            )
        return await _catalog_json(
            catalog.read_spectra,
            run_id,
            event=_optional_index(event),
            point=_optional_index(point),
        )

    @app.get("/api/runs/{run_id}/map")
    async def get_run_map(run_id: str, event: int = -1):  # noqa: ANN202
        if event < -1:
            return _bad_request(
                f"event={event} is not an event index — omit it for the first "
                "event holding a map"
            )
        return await _catalog_json(
            catalog.read_map, run_id, event=_optional_index(event)
        )

    @app.get("/api/runs/{run_id}/map/net")
    async def get_run_net_map(  # noqa: ANN202
        run_id: str, elements: str = "", event: int = -1
    ):
        if event < -1:
            return _bad_request(
                f"event={event} is not an event index — omit it for the first "
                "event holding a map"
            )
        wanted: list[str] = []
        for name in elements.split(","):
            name = name.strip()
            if name and name not in wanted:
                wanted.append(name)
        if not wanted:
            return _bad_request(
                "net counts are computed per element and there is no default "
                "set — pass ?elements=Fe,O"
            )
        if len(wanted) > MAX_NET_ELEMENTS:
            return _bad_request(
                f"{len(wanted)} elements is more than one request serves "
                f"({MAX_NET_ELEMENTS}); each one is a full pass over the cube"
            )
        return await _catalog_json(
            catalog.read_net_map,
            run_id,
            wanted,
            event=_optional_index(event),
        )

    @app.get("/api/state")
    async def get_state():  # noqa: ANN202
        """Whole-world snapshot, for a browser re-syncing after a WS drop and
        for debugging with curl."""
        hub: _Hub = app.state.hub
        hub.control.refresh_disk()
        snapshot = hub.control.snapshot()
        snapshot["mode"] = "mirror"
        snapshot["publisher"] = hub.publisher_message()
        snapshot["frame"] = (
            None if hub.last_frame is None
            else {"frameId": hub.latest_frame_id(), "ageSec": hub.latest_frame_age()}
        )
        return snapshot

    if static_path.is_dir():
        app.mount("/", StaticFiles(directory=str(static_path), html=True), name="app")
    else:

        @app.get("/", response_class=HTMLResponse)
        async def index() -> str:  # noqa: ANN202
            return _NOT_BUILT_HTML

    return app
