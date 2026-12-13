"""Control-plane state for the companion: the pen, the command queue, the
audit ring, capabilities, dose and kernel liveness.

Split out of :mod:`nimbus.companion.server` because none of it needs a
WebSocket, an event loop or a running kernel: it is a small state machine over
JSON-able dicts, and it is where every "may this command run?" decision is
made. That makes the arbitration rules testable without standing up a server,
and keeps the transport file about transport.

The rules it enforces, in one place so they cannot drift apart:

* **One pen, one operator, one session.** A command executes only if the pen is
  held by the session that sent it. The browser, the notebook and an agent are
  all clients of the same microscope and none of them can see the others'
  intentions; the pen is the interlock that stops two of them driving the stage
  at once. A claim may carry an opaque ``session`` string; when it does, later
  commands must present the same string, so a second tab that finds the pen
  already held under "Cedric/web" cannot inherit it by guessing the name. Every
  pen transition bumps a monotonic ``rev`` — the browser applies pen updates by
  revision and so cannot be walked backwards by an out-of-order message.
* **Parameters are parsed, never coerced.** A command whose numbers are not
  finite numbers is rejected here, with the offending field named, rather than
  silently defaulted to zero and executed against the sample.
* **Commands are aimed at a picture.** Every command carries the frame id the
  operator was looking at. If the scope has moved on — a newer frame exists, or
  the newest one is older than :data:`STALE_AFTER` — the command is rejected
  rather than applied to a scene nobody has seen.
* **Nothing is queued into the void.** With no kernel polling, a queued command
  would sit until someone happened to run ``attend()``, then fire at whatever
  the sample looked like by then. Better a 409 the operator can read.
* **Every decision is logged.** Executed, rejected or errored, each command
  lands in a bounded ring that is replayed to every browser that connects, so
  the audit trail survives a page reload.

Nothing here raises for bad input: every entry point takes whatever JSON the
browser sent and returns a status code plus a body.
"""

from __future__ import annotations

import asyncio
import math
import time
from collections import deque
from typing import Any, Callable, Optional

# Same threshold the UI paints as 'stale'. A command aimed at a frame older
# than this is aimed at the past.
STALE_AFTER = 30.0

# How many command rows are kept and replayed. Two hundred rows is a session's
# worth of clicking and a few hundred kilobytes at worst.
AUDIT_RING = 200

# Command kinds the companion will queue, and the capability each one needs.
COMMAND_KINDS = (
    "move_stage_by",
    "move_stage_z",
    "change_defocus",
    "add_beam_shift",
    "acquire_frame",
    "set_blank",
    "set_live",
    "restore_bookmark",
)
CAPABILITY_FOR: dict[str, str] = {"set_blank": "beam_blank"}

# Numeric parameters per kind: (required, optional). Anything else a caller
# sends is ignored, but a listed field that is present and not a finite number
# is a rejection — see :func:`validate_params`.
NUMERIC_PARAMS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "move_stage_by": ((), ("dx_m", "dy_m", "dz_m")),
    "move_stage_z": (("dz_m",), ()),
    "change_defocus": (("delta_m",), ()),
    "add_beam_shift": (("dx_m", "dy_m"), ()),
    "acquire_frame": ((), ("dwell_us", "size")),
    "set_blank": ((), ()),
    "set_live": ((), ()),
    # The pose is *not* required here: at intake the browser has only sent a
    # ``bookmark_id`` and the companion has not resolved it yet. Once it has,
    # every axis it embedded is checked field by field — see
    # :data:`RESTORE_POSE_PARAMS` below and the kind-specific block in
    # :func:`validate_params`.
    "restore_bookmark": ((), ()),
}

# The pose ``restore_bookmark`` carries once the companion has resolved the id.
# Bare axis names, in the microscope's own units (metres and radians) — the
# same shape :class:`nimbus.procedures.stage_bookmark.StageBookmark` takes, and
# the shape the browser's audit formatting already knows.
RESTORE_POSE_PARAMS = ("x", "y", "z", "alpha", "beta")

# What ``acquire_frame`` may ask for. Bounds rather than a free number: dwell
# is time the beam spends on every pixel, and a fat-fingered 6400 µs is a
# hundred-fold dose increase on someone's sample. The sizes are the ones the
# scanner is configured for; anything else comes back from the server as an
# error one frame later, which is a worse way to learn it.
DWELL_US_RANGE = (0.1, 64.0)
FRAME_SIZES = (256, 512, 1024, 2048)

# ``move_stage_by`` with no axis at all is not a move; rejecting it here is
# cheaper than a round trip that does nothing.
ANY_OF_PARAMS: dict[str, tuple[str, ...]] = {
    "move_stage_by": ("dx_m", "dy_m", "dz_m"),
}

# Longest string the companion will store and replay: reasons and string
# parameters both land in the audit ring and in every future WS burst, so an
# unbounded one is a memory leak with a network amplifier attached.
MAX_TEXT = 2048

# Longest ``client_ref`` echoed back to the browser (an opaque correlation id).
MAX_CLIENT_REF = 64

# Most keys a params object may carry. The known kinds use at most three.
MAX_PARAM_KEYS = 16

# What an operator is told when a relay disappears with commands in flight. The
# wording is deliberate: the companion knows the command was handed over and
# does *not* know whether the scope moved, so the only honest instruction is to
# go and look.
KERNEL_LOST_REASON = (
    "kernel lost — outcome unknown; verify the stage/beam state before continuing"
)

# Commands the staleness guard does not apply to.
#
# ``acquire_frame`` is the designed way *out* of a stale view: refusing it
# because the view is stale would leave the operator with a blocked screen and
# no button that fixes it. ``set_blank`` is a safety action — taking the beam
# off the sample must never wait for a fresh picture, and neither must
# unblanking, which is how a session is recovered. Both still need the pen and
# an attached kernel, and both still record the frame id the operator was
# looking at: for these kinds it is provenance, not a guard.
#
# ``set_live`` joins them for the same reason as unblanking: a paused view ages
# out by design, and the button that restarts it is the one thing that must
# still work against a view nobody has refreshed in an hour.
STALE_EXEMPT = ("acquire_frame", "set_blank", "set_live")

NO_KERNEL_REASON = "no kernel attached — run attend() in the notebook"


def _text(value: Any, default: str = "", limit: int = 200) -> str:
    """Whatever the browser sent, as a short string. Bounded because these end
    up in the audit ring and in every future WS burst."""
    if value is None:
        return default
    if not isinstance(value, str):
        try:
            value = str(value)
        except Exception:  # noqa: BLE001
            return default
    value = value.strip()
    return value[:limit] if value else default


def _optional_text(value: Any, limit: int = MAX_TEXT) -> Optional[str]:
    """Same, but absence stays absence: ``None`` for anything empty, so an
    unset ``session`` is never confused with the empty string."""
    text = _text(value, "", limit)
    return text or None


def is_number(value: Any) -> bool:
    """A finite JSON number. ``bool`` is excluded on purpose: ``True`` is an
    ``int`` in Python and a stage move of one metre is not what the browser
    meant when it sent a checkbox."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def validate_params(kind: str, params: Any) -> Optional[str]:
    """Why these parameters must not be executed, or ``None``.

    Shared by the companion (at intake, so a bad command 409s before it is
    queued) and by the kernel relay (before it touches the microscope, because
    the companion it is talking to may be an older build). Both layers apply
    the identical rule, and neither substitutes a default for a field the
    caller got wrong: a coerced ``0.0`` is a move nobody asked for, and a
    coerced ``False`` is a beam nobody unblanked.
    """
    if params is None:
        params = {}
    if not isinstance(params, dict):
        return f"params must be an object, got {type(params).__name__}"
    if len(params) > MAX_PARAM_KEYS:
        return f"params has {len(params)} keys, at most {MAX_PARAM_KEYS} allowed"

    required, optional = NUMERIC_PARAMS.get(kind, ((), ()))
    for field in required:
        if field not in params:
            return f"{field} is required"
    for field in required + optional:
        if field in params and not is_number(params[field]):
            return f"{field} must be a finite number, got {params[field]!r}"
    any_of = ANY_OF_PARAMS.get(kind)
    if any_of and not any(field in params for field in any_of):
        return f"one of {', '.join(any_of)} is required"

    if kind in ("set_blank", "set_live"):
        # Strict bool for both: a coerced ``False`` is a beam nobody unblanked,
        # and a coerced live flag is a view nobody resumed.
        if "on" not in params:
            return "on is required"
        if not isinstance(params["on"], bool):
            return f"on must be true or false, got {params['on']!r}"
    if kind == "acquire_frame":
        # Both are optional overrides of the attend() loop's own settings;
        # absent means "whatever the loop is already using".
        if "dwell_us" in params:
            low, high = DWELL_US_RANGE
            if not (low <= float(params["dwell_us"]) <= high):
                return (
                    f"dwell_us must be between {low:g} and {high:g} µs, got "
                    f"{params['dwell_us']!r}"
                )
        if "size" in params:
            size = params["size"]
            if not isinstance(size, int) or isinstance(size, bool):
                return f"size must be an integer, got {size!r}"
            if size not in FRAME_SIZES:
                return (
                    f"size must be one of {', '.join(str(n) for n in FRAME_SIZES)}, "
                    f"got {size!r}"
                )
    if kind == "restore_bookmark":
        bookmark_id = params.get("bookmark_id")
        if not isinstance(bookmark_id, str) or not bookmark_id.strip():
            return f"bookmark_id must be a non-empty string, got {bookmark_id!r}"
        # Present-but-wrong is a rejection; absent means the companion has not
        # resolved the id yet and the pose check belongs to the layer that
        # does. The kernel never sees an unresolved row — see
        # :func:`nimbus.companion.attend._dispatch`, which requires all five.
        for field in RESTORE_POSE_PARAMS:
            if field in params and not is_number(params[field]):
                return f"{field} must be a finite number, got {params[field]!r}"
    return None


def clip_params(params: Any, _depth: int = 0) -> dict[str, Any]:
    """The params as they will be stored and replayed: strings bounded, keys
    stringified, anything unencodable dropped. Called after
    :func:`validate_params`, so the fields that matter are already known good;
    this only stops an unbounded blob riding along beside them."""
    if not isinstance(params, dict):
        return {}
    clean: dict[str, Any] = {}
    for key, value in list(params.items())[:MAX_PARAM_KEYS]:
        name = _text(key, limit=64)
        if not name:
            continue
        if isinstance(value, str):
            clean[name] = value[:MAX_TEXT]
        elif value is None or isinstance(value, bool) or is_number(value):
            clean[name] = value
        elif isinstance(value, dict) and _depth < 1:
            # One level of nesting, for the break-glass row's record of the pen
            # it seized. Bounded rather than open so a caller cannot post a
            # deeply nested object into the replayed audit ring.
            clean[name] = clip_params(value, _depth + 1)
        else:
            clean[name] = _text(value, limit=MAX_TEXT)
    return clean


class ControlPlane:
    """Pen, command queue and audit ring for one companion process.

    ``broadcast`` is called with a JSON-able dict for every state change; the
    server passes its fan-out function. It is called synchronously and must not
    block (the server's does not — it only enqueues).
    """

    def __init__(self, broadcast: Optional[Callable[[dict[str, Any]], None]] = None):
        self.broadcast: Callable[[dict[str, Any]], None] = broadcast or (lambda _m: None)
        self.pen: Optional[dict[str, Any]] = None
        self.capabilities: dict[str, bool] = {}
        self.dose: dict[str, Any] = {"auto_stop_in_sec": None, "beam_on": False}
        # Whether the relay loop is currently acquiring. False until a kernel
        # says otherwise: with nothing attached there is no live view, and a
        # browser that opened before the notebook did must not be told there
        # is one.
        self.live = False
        self.commands: deque[dict[str, Any]] = deque(maxlen=AUDIT_RING)
        self.queue: deque[dict[str, Any]] = deque()
        self.kernel_attached = False
        self.kernel_last_seen: Optional[float] = None
        # Which relay loop is *the* relay loop, and which ones have been
        # displaced by a newer one. A notebook restarted without interrupting
        # the old cell leaves two loops polling the same companion; without
        # identity they would each take half the commands and neither operator
        # would know. Retired ids are remembered (bounded) so a displaced loop
        # is told it is displaced rather than silently taking the pen back.
        self.kernel_id: Optional[str] = None
        self.retired_kernels: deque[str] = deque(maxlen=16)
        # Which kernel took each command, so a result can still be accepted
        # from a loop that has since been displaced: the command was in flight
        # when it lost the relay, and its outcome is the one thing nobody else
        # can supply.
        self.command_taker: dict[str, str] = {}
        # Which publisher's ``hello`` we are believing. Same problem as the
        # relay: a dead kernel's ``bye`` must not blank the badge for the live
        # one that replaced it.
        self.publisher_id: Optional[str] = None
        self.pen_rev = 0
        self._next_id = 1
        # Woken when a command is queued, so a long-poll returns immediately
        # instead of at the end of its wait. Created outside a running loop on
        # purpose — since 3.10 an Event does not bind to one until awaited.
        self.queued = asyncio.Event()

    # -- messages ----------------------------------------------------------

    def pen_message(self) -> dict[str, Any]:
        # ``rev`` rides in the envelope as well as on the pen object: a release
        # leaves ``pen: null``, and the browser still has to be able to tell an
        # out-of-order release from the newest one. It applies a pen update
        # only when the revision is higher than the last it applied.
        return {"type": "pen", "pen": self.pen, "rev": self.pen_rev}

    def capabilities_message(self) -> dict[str, Any]:
        return {"type": "capabilities", "capabilities": dict(self.capabilities)}

    def dose_message(self) -> dict[str, Any]:
        return {"type": "dose", **self.dose}

    def live_message(self) -> dict[str, Any]:
        return {"type": "live", "on": self.live}

    def kernel_message(self) -> dict[str, Any]:
        return {
            "type": "kernel",
            "attached": self.kernel_attached,
            "kernel_id": self.kernel_id,
        }

    # -- pen ---------------------------------------------------------------

    def _set_pen(
        self, holder: str, kind: str, reason: Any, session: Optional[str]
    ) -> None:
        """Install a new pen holder and bump the revision.

        Every transition — claim, release, seizure — goes through here, so
        ``rev`` cannot drift from the state it labels.
        """
        self.pen_rev += 1
        self.pen = {
            "holder": holder,
            "kind": kind,
            "reason": _text(reason),
            "since": time.time(),
            "session": session,
            "rev": self.pen_rev,
        }

    def _clear_pen(self) -> None:
        self.pen_rev += 1
        self.pen = None

    def claim(
        self, holder: Any, kind: Any, reason: Any, session: Any = None
    ) -> tuple[int, dict[str, Any]]:
        """Take the pen. Idempotent for the current holder (a browser that
        reloads must be able to pick its own pen back up), a 409 for anyone
        else.

        ``session`` is an opaque client string. When the current pen carries
        one, only the same session re-claims it: same holder name from another
        tab is a different operator as far as this interlock is concerned.
        """
        holder = _text(holder, "unknown")
        kind = _text(kind, "web")
        session = _optional_text(session, MAX_CLIENT_REF)
        if self.pen is not None and not self._is_holder(holder, kind, session):
            return 409, {
                "error": "pen held",
                "heldBy": dict(self.pen),
                "rev": self.pen_rev,
            }
        if self.pen is None:
            self._set_pen(holder, kind, reason, session)
            self.broadcast(self.pen_message())
        return 200, {"pen": dict(self.pen), "rev": self.pen_rev}

    def release(
        self, holder: Any, kind: Any, session: Any = None
    ) -> tuple[int, dict[str, Any]]:
        """Give the pen back. Releasing a pen you do not hold is a no-op, not
        an error: the common caller is a browser tab closing, which cannot be
        sure of anything."""
        holder = _text(holder, "unknown")
        kind = _text(kind, "web")
        session = _optional_text(session, MAX_CLIENT_REF)
        if self.pen is not None and self._is_holder(holder, kind, session):
            self._clear_pen()
            self.broadcast(self.pen_message())
        return 200, {"pen": self.pen, "rev": self.pen_rev}

    def break_glass(
        self,
        holder: Any,
        kind: Any,
        reason: Any,
        session: Any = None,
        expected_holder: Any = None,
    ) -> tuple[int, dict[str, Any]]:
        """Force-release and immediately claim, in one step.

        Always succeeds — that is the point of a break-glass — but it is never
        silent: the seizure is written into the audit ring as a command row so
        the operator whose pen was taken can see who took it and why.

        The one refusal is ``expected_holder``: a browser that showed "held by
        Ada, take it?" passes the name it showed, and if the pen has since
        moved the seizure 409s instead of taking it from someone the operator
        never agreed to interrupt.
        """
        holder = _text(holder, "unknown")
        kind = _text(kind, "web")
        session = _optional_text(session, MAX_CLIENT_REF)
        expected = _optional_text(expected_holder)
        if expected is not None:
            current = None if self.pen is None else self.pen.get("holder")
            if current != expected:
                return 409, {
                    "error": "holder changed",
                    "reason": (
                        f"pen is held by {current!r}, not {expected!r} — "
                        "re-read the pen before seizing it"
                    ),
                    "heldBy": None if self.pen is None else dict(self.pen),
                    "rev": self.pen_rev,
                }
        previous = dict(self.pen) if self.pen is not None else None
        self._set_pen(holder, kind, reason, session)
        row = self._row(
            kind="break_glass",
            params={"previous": previous},
            frame_id=None,
            actor={"holder": holder, "kind": kind},
            status="done",
            reason=_text(reason) or None,
        )
        self.commands.append(row)
        self.broadcast(self.pen_message())
        self.broadcast({"type": "command", "row": row})
        return 200, {"pen": dict(self.pen), "rev": self.pen_rev, "row": row}

    def _is_holder(
        self, holder: str, kind: str, session: Optional[str] = None
    ) -> bool:
        """Is this caller the current holder?

        Name and kind must match, and — when the pen was claimed with a session
        — so must the session. A caller that presents no session against a
        session-bound pen is not the holder: the whole point of binding is that
        the name alone stops being enough.
        """
        pen = self.pen
        if pen is None or pen["holder"] != holder or pen["kind"] != kind:
            return False
        bound = pen.get("session")
        if bound is None:
            return True
        return session == bound

    # -- capabilities / dose ----------------------------------------------

    def note_publisher(self, publisher_id: Any, adopt_if_unset: bool = False) -> bool:
        """Is this publisher the one we are listening to?

        A ``hello`` from an unknown id adopts it (the newest publisher wins —
        the old kernel is either dead or about to be). Everything else from a
        stale id is ignored, so a dying publisher's ``bye`` cannot blank the
        badge of the one that replaced it. Messages with no id at all are
        accepted: an older kernel build is not an attacker.

        ``adopt_if_unset`` covers the case that ZMQ makes routine: a PUB socket
        drops everything published before a subscriber's handshake completes,
        so the ``hello`` that carries the capability set is *usually* lost when
        a kernel starts against an already-running companion. With no id
        adopted, the ``capabilities`` and ``dose`` state that follows would be
        discarded as coming from a stranger and the browser would spend the
        session with a greyed-out beam blanker on a scope that has one. So the
        forward-state channel may adopt an id when there is none; ``bye``,
        which only ever *removes* something, may not.
        """
        publisher_id = _optional_text(publisher_id, MAX_CLIENT_REF)
        if publisher_id is None:
            return True
        if self.publisher_id is None and adopt_if_unset:
            self.publisher_id = publisher_id
            return True
        return publisher_id == self.publisher_id

    def adopt_publisher(self, publisher_id: Any) -> None:
        """Called on ``hello``: the newest publisher becomes the current one."""
        self.publisher_id = _optional_text(publisher_id, MAX_CLIENT_REF)

    def set_capabilities(self, caps: Any) -> None:
        """Adopt the capability set the kernel advertised in its ``hello``.

        Values are coerced to bool and non-dicts ignored: this comes off the
        wire from a publisher that may be any build.
        """
        if not isinstance(caps, dict):
            return
        clean = {str(k): bool(v) for k, v in caps.items()}
        if clean != self.capabilities:
            self.capabilities = clean
            self.broadcast(self.capabilities_message())

    def set_dose(self, state: Any) -> None:
        if not isinstance(state, dict):
            return
        secs = state.get("auto_stop_in_sec")
        try:
            secs = None if secs is None else float(secs)
        except (TypeError, ValueError):
            secs = None
        self.dose = {"auto_stop_in_sec": secs, "beam_on": bool(state.get("beam_on"))}
        self.broadcast(self.dose_message())

    def set_live(self, state: Any) -> None:
        """Adopt the ``live`` flag the relay loop published.

        Broadcast unconditionally rather than on change: the kernel re-states
        it every thirtieth frame precisely so a browser that missed a
        transition is corrected, and the message is idempotent on the client.
        """
        if not isinstance(state, dict):
            return
        self.live = bool(state.get("on"))
        self.broadcast(self.live_message())

    # -- kernel liveness ---------------------------------------------------

    def note_kernel(
        self, kernel_id: Any = None, now: Optional[float] = None, adopt: bool = True
    ) -> bool:
        """Any call on ``/api/kernel/*`` proves a relay loop is running.

        Returns ``True`` when the *caller* is not the relay — either displaced
        by a newer ``attend()``, or a stranger that has never polled. An
        anonymous caller (no id: an older kernel build, or a curl) is never
        displaced and never displaces, because there is nothing to tell it
        apart from the loop that came before it.

        ``adopt=False`` is for the result endpoint: *polling* is how a loop
        claims the relay, and reporting a result is not. Otherwise anything
        that could POST a result would take the relay from the loop that is
        actually driving the microscope.
        """
        kernel_id = _optional_text(kernel_id, MAX_CLIENT_REF)
        if kernel_id is not None and kernel_id in self.retired_kernels:
            return True
        if (
            not adopt
            and kernel_id is not None
            and self.kernel_id is not None
            and kernel_id != self.kernel_id
        ):
            return True

        self.kernel_last_seen = time.monotonic() if now is None else now
        changed = False
        if kernel_id is not None and kernel_id != self.kernel_id:
            if self.kernel_id is not None:
                # A second relay loop: retire the first, and stop pretending
                # its in-flight commands are still going to be answered.
                self.retired_kernels.append(self.kernel_id)
                self.mark_kernel_lost(exclude=kernel_id)
            self.kernel_id = kernel_id
            changed = True
        if not self.kernel_attached:
            self.kernel_attached = True
            changed = True
        if changed:
            self.broadcast(self.kernel_message())
        return False

    def mark_kernel_lost(self, exclude: Optional[str] = None) -> list[dict[str, Any]]:
        """Terminate every command still marked ``executing``.

        Called when the relay that took them is displaced or goes silent. The
        companion cannot know whether the stage moved before the loop vanished,
        so the row is closed as an error that says exactly that rather than
        being left spinning forever in the browser — an audit trail with a
        permanently in-flight move is worse than one that admits the gap.
        """
        lost: list[dict[str, Any]] = []
        for row in self.commands:
            if row.get("status") != "executing":
                continue
            taker = self.command_taker.get(row["id"])
            if exclude is not None and taker == exclude:
                continue
            row["status"] = "error"
            row["reason"] = KERNEL_LOST_REASON
            # The taker is deliberately remembered: if that loop is still alive
            # and finishes the move, its verdict is the true one and it is
            # allowed to overwrite this row.
            lost.append(row)
            self.broadcast({"type": "command", "row": row})
        return lost

    def expire_kernel(self, timeout: float, now: Optional[float] = None) -> None:
        """Flip to detached after ``timeout`` seconds of relay silence.

        An interrupted ``attend()`` stops polling without saying goodbye, so
        silence is the only evidence — same reasoning as the publisher badge.
        """
        if not self.kernel_attached:
            return
        now = time.monotonic() if now is None else now
        if self.kernel_last_seen is None or now - self.kernel_last_seen > timeout:
            self.kernel_attached = False
            self.broadcast(self.kernel_message())
            # Whatever it had taken is now of unknown outcome — the same
            # honesty the displacement path owes the operator.
            self.mark_kernel_lost()

    # -- commands ----------------------------------------------------------

    def _row(
        self,
        *,
        kind: str,
        params: Any,
        frame_id: Any,
        actor: dict[str, Any],
        status: str,
        reason: Optional[str] = None,
        client_ref: Optional[str] = None,
    ) -> dict[str, Any]:
        row = {
            "id": f"cmd_{self._next_id}",
            "t": time.time(),
            "actor": actor,
            "kind": kind,
            "params": clip_params(params),
            "frameId": frame_id,
            "status": status,
        }
        if reason:
            row["reason"] = _text(reason, limit=MAX_TEXT)
        if client_ref:
            row["clientRef"] = client_ref
        self._next_id += 1
        return row

    def submit(
        self,
        kind: Any,
        params: Any,
        frame_id: Any,
        *,
        latest_frame_id: Optional[int],
        latest_frame_age: Optional[float],
        holder: Any = None,
        holder_kind: Any = None,
        session: Any = None,
        client_ref: Any = None,
        veto: Any = None,
    ) -> tuple[int, dict[str, Any]]:
        """Validate and queue one command.

        Returns ``(200, {id, status})`` or ``(409, {error, reason, id})``.
        Rejections are recorded in the ring and broadcast too — an operator
        whose command bounced needs to see *why* in the same place they see
        the ones that ran.

        ``client_ref`` is an opaque correlation string the browser may attach;
        it is stored on the row and echoed on every broadcast of it, so an
        optimistic UI can match a row to the click that made it without
        guessing at ids.

        ``veto`` is a refusal the *caller* already knows about — today, a
        ``restore_bookmark`` whose id is not in the library. It is applied
        after the pen/kernel/staleness checks so the operator still hears the
        most actionable problem first, and it goes through this method rather
        than being returned from the endpoint so the refusal lands in the audit
        ring like every other one.
        """
        kind = _text(kind)
        actor = self._actor_for(holder, holder_kind)
        client_ref = _optional_text(client_ref, MAX_CLIENT_REF)
        reason = self._veto(
            kind, params, frame_id, latest_frame_id, latest_frame_age, session,
            _optional_text(veto),
        )
        if reason is not None:
            row = self._row(
                kind=kind or "unknown",
                params=params,
                frame_id=frame_id,
                actor=actor,
                status="rejected",
                reason=reason,
                client_ref=client_ref,
            )
            self.commands.append(row)
            self.broadcast({"type": "command", "row": row})
            return 409, {"error": "command rejected", "reason": reason, "id": row["id"]}

        row = self._row(
            kind=kind,
            params=params,
            frame_id=frame_id,
            actor=actor,
            status="queued",
            client_ref=client_ref,
        )
        self.commands.append(row)
        self.queue.append(row)
        self.queued.set()
        self.broadcast({"type": "command", "row": row})
        return 200, {"id": row["id"], "status": "queued"}

    def _actor_for(self, holder: Any, holder_kind: Any) -> dict[str, Any]:
        """Who to attribute this command to. With single-operator auth the pen
        holder *is* the actor; an explicit identity in the body is only used
        when there is no pen to name."""
        if self.pen is not None:
            return {"holder": self.pen["holder"], "kind": self.pen["kind"]}
        return {
            "holder": _text(holder, "unknown"),
            "kind": _text(holder_kind, "unknown"),
        }

    def _veto(
        self,
        kind: str,
        params: Any,
        frame_id: Any,
        latest_frame_id: Optional[int],
        latest_frame_age: Optional[float],
        session: Any = None,
        extra: Optional[str] = None,
    ) -> Optional[str]:
        """Why this command must not run, or ``None``.

        Ordered so the operator hears the most actionable problem first: an
        unknown kind is a bug, no pen is one click away, the wrong session is
        another tab, no kernel needs the notebook, and staleness needs a fresh
        frame (except for the kinds in :data:`STALE_EXEMPT`, which are how you
        get one). Parameter parsing comes last of the cheap checks so the
        operator is not told about a malformed field on a command they were
        never allowed to send.
        """
        if kind not in COMMAND_KINDS:
            return f"unknown command kind {kind!r}"
        if self.pen is None:
            return "pen not held"
        bound = self.pen.get("session")
        if bound is not None:
            if _optional_text(session, MAX_CLIENT_REF) != bound:
                return "pen held from another session"
        if not self.kernel_attached:
            return NO_KERNEL_REASON
        if kind not in STALE_EXEMPT:
            if latest_frame_id is None:
                return "stale frame — no frame has arrived yet"
            try:
                sent_id = int(frame_id)
            except (TypeError, ValueError):
                return "stale frame — no frame id on the command"
            if sent_id != int(latest_frame_id):
                return (
                    f"stale frame — command aimed at frame {sent_id}, "
                    f"latest is {int(latest_frame_id)}"
                )
            if latest_frame_age is None or latest_frame_age > STALE_AFTER:
                age = (
                    "unknown" if latest_frame_age is None
                    else f"{latest_frame_age:.0f}s"
                )
                return f"stale frame — latest frame is {age} old"
        need = CAPABILITY_FOR.get(kind)
        if need is not None and not self.capabilities.get(need, False):
            return f"capability {need!r} missing — requires server patch NIMB-10"
        if extra is not None:
            return extra
        bad = validate_params(kind, params)
        if bad is not None:
            return f"invalid parameters — {bad}"
        return None

    def take_queued(self, kernel_id: Any = None) -> list[dict[str, Any]]:
        """Hand the queued commands to the kernel and mark them executing.

        ``kernel_id`` is remembered per command so its result is still accepted
        after that relay has been displaced: whoever took the command is the
        only one who can say what happened to it.
        """
        kernel_id = _optional_text(kernel_id, MAX_CLIENT_REF)
        rows: list[dict[str, Any]] = []
        while self.queue:
            row = self.queue.popleft()
            row["status"] = "executing"
            if kernel_id is not None:
                if len(self.command_taker) > 2 * AUDIT_RING:
                    # Bounded like the ring it shadows: rows older than the
                    # audit trail cannot be reported against anyway.
                    self.command_taker.clear()
                self.command_taker[row["id"]] = kernel_id
            rows.append(row)
            self.broadcast({"type": "command", "row": row})
        self.queued.clear()
        return rows

    def complete(
        self,
        cmd_id: Any,
        status: Any,
        ms: Any = None,
        reason: Any = None,
        kernel_id: Any = None,
    ) -> tuple[int, dict[str, Any]]:
        """Record the kernel's verdict on one command.

        A result for an id the companion has never heard of (a kernel that
        outlived a companion restart) is accepted and dropped rather than
        erroring: the relay loop must never be handed a failure it cannot act
        on.

        Results are taken from the current relay, or from whichever relay
        actually took that command — a loop displaced with a move in flight
        still gets to report how the move ended. Anything else is refused, so a
        stale loop cannot rewrite rows it never touched.
        """
        cmd_id = _text(cmd_id)
        status = _text(status)
        kernel_id = _optional_text(kernel_id, MAX_CLIENT_REF)
        if status not in ("done", "rejected", "error"):
            return 400, {"error": "bad status", "reason": f"unknown status {status!r}"}
        if (
            kernel_id is not None
            and self.kernel_id is not None
            and kernel_id != self.kernel_id
            and self.command_taker.get(cmd_id) != kernel_id
        ):
            return 409, {
                "error": "displaced",
                "reason": "another kernel holds the relay",
                "displaced": True,
            }
        for row in reversed(self.commands):
            if row["id"] == cmd_id:
                row["status"] = status
                if ms is not None:
                    try:
                        row["ms"] = float(ms)
                    except (TypeError, ValueError):
                        pass
                if reason:
                    row["reason"] = _text(reason, limit=MAX_TEXT)
                self.command_taker.pop(cmd_id, None)
                self.broadcast({"type": "command", "row": row})
                return 200, {"ok": True}
        return 200, {"ok": False, "reason": f"unknown command {cmd_id!r}"}

    # -- snapshots ---------------------------------------------------------

    def snapshot(self, limit: int = 50) -> dict[str, Any]:
        return {
            "pen": self.pen,
            "penRev": self.pen_rev,
            "capabilities": dict(self.capabilities),
            "dose": dict(self.dose),
            "live": self.live,
            "kernel": {"attached": self.kernel_attached, "kernel_id": self.kernel_id},
            "commands": list(self.commands)[-limit:],
        }

    def resync_messages(self, commands: int = 10) -> list[dict[str, Any]]:
        """The cheap re-send a client gets once its initial burst has drained.

        Transitions that happened *while* the burst was being written can be
        shed from the bounded live outbox, which would leave a browser holding
        a pen or a command row that has since moved on. Rather than track what
        each client missed, the companion re-states the world: every message
        here is idempotent and the frontend applies pen updates by ``rev`` and
        command rows by id, so a re-send can only ever correct.
        """
        messages: list[dict[str, Any]] = [
            self.pen_message(),
            self.kernel_message(),
            self.dose_message(),
            self.capabilities_message(),
            self.live_message(),
        ]
        rows = list(self.commands)[-max(0, int(commands)):] if commands else []
        messages.extend({"type": "command", "row": row} for row in rows)
        return messages
