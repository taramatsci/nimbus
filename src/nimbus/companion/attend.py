"""Kernel-side relay loop: publish frames, pull commands, drive the scope.

``attend()`` is ``mirror()`` with a return path. Same single thread, same one
frame at a time, but between frames it asks the companion whether the browser
has queued anything and, if so, executes it here — in the kernel, on the thread
that already owns the microscope's REQ socket.

That last point is the whole design. The ZMQ transport to the microscope server
enforces strict send/recv alternation, and COM on the scope PC is not
re-entrant; a command executed from the companion's event loop, or from a
background thread, would interleave with an acquisition and corrupt the REQ/REP
state machine on hardware nobody can power-cycle remotely. So the companion
never touches the scope: it holds a queue, and this loop drains it between
frames. The cost is latency (up to one frame time plus ``poll_wait``), which is
the right trade for a live view of a microscope.

Failure rules, all of them deliberate:

* **The companion is optional.** Every HTTP call is best-effort with a short
  timeout and swallows *all* errors: connection refused, timeout, garbage JSON,
  wrong status. A companion that was never started, or that died mid-session,
  must degrade this loop into plain ``mirror()`` behaviour, not stop a
  tilt series.
* **A failing command is not a failing loop.** Microscope exceptions during
  command execution are caught per command and reported back as
  ``status: 'error'`` with the message, so the operator sees it in the browser
  and the loop keeps acquiring. Acquisition failures are *not* caught — those
  mean the scope or the server is broken and the notebook should say so. The
  one exception is ``InstrumentBusyError``: another process holding the run
  lock is a state to wait out, not a breakage, so the loop pauses, says who
  holds the instrument, and retries at the paused cadence. A busy *command*
  is reported as ``status: 'rejected'`` rather than ``'error'`` — nothing
  went wrong; someone else has the instrument.
* **KeyboardInterrupt always wins.** It is never converted into a command
  error; it propagates out of ``attend()`` after the loop has published
  ``beam_on: false`` and said goodbye.

See ``CONTRACT2.md`` for the wire shapes; they are frozen.
"""

from __future__ import annotations

import json
import logging
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Optional

from ..microscopes.tfs.transport import InstrumentBusyError
from .control import is_number, validate_params
from .publisher import DEFAULT_ADDRESS, CompanionView
from .tokens import KERNEL_TOKEN_HEADER, read_kernel_token

DEFAULT_HTTP = "http://127.0.0.1:8641"

# Short by design: this budget is spent inside a microscope loop, and a slow
# companion must cost a frame, not a series.
HTTP_TIMEOUT = 2.0

# Most bytes read from one companion response. The only large thing on this
# wire is a batch of command rows, which are text and bounded at both ends;
# anything at this size is a wrong server, a proxy error page or something
# hostile, and reading it into a kernel's memory is not a service to anyone.
MAX_RESPONSE_BYTES = 4 * 1024 * 1024

log = logging.getLogger("nimbus.companion.attend")

# Magnification is a COM round-trip through the server, so it is refreshed
# every Nth frame rather than every frame. Unlike the ``mag_kx`` a caller
# passes in — which is only ever "what I last set" — this is a real readback.
MAG_REFRESH_EVERY = 10

# How often the capability set is re-announced on the state channel.
#
# ``hello`` carries it, but ZMQ PUB drops everything published before a
# subscriber's handshake completes, so the ``hello`` of a kernel starting
# against a running companion is *routinely* lost — and the browser then spends
# the whole session with a greyed-out beam blanker on a scope that has one.
# Re-announcing costs a few hundred bytes every thirtieth frame and closes that
# hole, along with the other one it shares: a companion restarted underneath a
# live loop starts with no capabilities at all.
CAPABILITY_REFRESH_EVERY = 30

# How long one iteration of the *paused* loop takes. With acquisition switched
# off there is nothing to pace the loop, so stage and dose go out at roughly
# this cadence and the relay keeps draining commands at the same rate. One
# second is fast enough that a resume feels immediate and slow enough that a
# paused view costs the scope PC nothing.
PAUSED_PERIOD = 1.0

# ``Illumination.Shift`` units are metres to within a few percent (measured at
# 105 nm per 1e-7 units on the Themis), so beam-shift deltas cross the wire in
# metres and are passed through unscaled. Revisit if a calibration lands.
BEAM_SHIFT_UNITS_PER_M = 1.0

_BUSY_HOLDER = re.compile(r"(?:in use|held) by '([^']+)'")

NOT_ARCHIVED_REASON = (
    "not archived — attend() was started without a sample_id"
)


class KernelRelay:
    """The HTTP half of the relay: poll for commands, report results.

    Stdlib ``urllib`` only — this runs in whatever kernel the scope PC has, and
    the companion is not worth a dependency. Injectable so the loop can be
    tested without a server (see ``tests/test_companion_relay.py``).

    Every method is silent on failure: no exception escapes, and nothing is
    logged per call. The browser already shows ``kernel: detached`` when this
    loop stops reaching the companion, which is the signal that matters.
    """

    def __init__(
        self,
        base_url: str = DEFAULT_HTTP,
        timeout: float = HTTP_TIMEOUT,
        kernel_id: Optional[str] = None,
        token: Optional[str] = None,
    ):
        self.base_url = str(base_url).rstrip("/")
        self.timeout = float(timeout)
        self.kernel_id = kernel_id
        self.token = token
        self.failures = 0
        # Set once the companion has told us a newer relay loop has taken over.
        # Sticky: nothing this loop does afterwards can win the relay back, and
        # a flapping flag would mean commands executed by two kernels at once.
        self.displaced = False

    def poll(self, wait: float = 0.0) -> list[dict[str, Any]]:
        """Return the commands the companion has queued, marked executing.

        ``wait`` is the companion's long-poll budget; the socket timeout is
        that plus :attr:`timeout`, so a held-open request is not mistaken for
        a dead companion.
        """
        try:
            wait = max(0.0, float(wait))
        except (TypeError, ValueError):
            wait = 0.0
        query: dict[str, str] = {"wait": f"{wait:g}"}
        if self.kernel_id:
            query["kernel_id"] = self.kernel_id
        payload = self._request(
            "/api/kernel/commands", query=query, timeout=self.timeout + wait
        )
        if not isinstance(payload, dict):
            return []
        if payload.get("displaced"):
            self.displaced = True
            return []
        commands = payload.get("commands")
        if not isinstance(commands, list):
            return []
        return [row for row in commands if isinstance(row, dict)]

    def report(
        self,
        cmd_id: str,
        status: str,
        ms: Optional[float] = None,
        reason: Optional[str] = None,
    ) -> None:
        """Tell the companion how a command ended.

        Retried once, on a fresh connection, and then given up on. A result is
        the only thing on this wire the operator cannot reconstruct — a lost
        one leaves a row spinning in the browser over a move that has already
        happened — and one retry covers the common loss (a companion restarted
        between the poll and the report, a connection reaped mid-idle) without
        turning a dead companion into a stall inside the acquire loop.
        """
        body: dict[str, Any] = {"id": cmd_id, "status": status}
        if ms is not None:
            try:
                body["ms"] = float(ms)
            except (TypeError, ValueError):
                pass
        if reason:
            body["reason"] = str(reason)[:500]
        if self.kernel_id:
            body["kernel_id"] = self.kernel_id
        for attempt in (0, 1):
            payload = self._request(
                "/api/kernel/result", body=body, timeout=self.timeout
            )
            if payload is not None:
                return
            if attempt == 0:
                # No sleep: the loop owes the sample its next frame, and a
                # companion that refused a connection once will refuse it again
                # in a microsecond or accept it now.
                continue

    # -- transport ---------------------------------------------------------

    def _request(
        self,
        path: str,
        body: Optional[dict[str, Any]] = None,
        query: Optional[dict[str, str]] = None,
        timeout: Optional[float] = None,
    ) -> Optional[dict[str, Any]]:
        """One JSON round trip, or ``None``. Never raises anything but
        ``KeyboardInterrupt``.

        *Everything* is inside the guard, request construction included: a
        non-finite ``wait``, a base URL the operator typed wrong, a body with a
        numpy scalar in it — each of those raises before a socket is ever
        opened, and none of them may reach the acquire loop.

        The wall-clock bound is the socket timeout, which applies per read
        rather than to the whole response. A companion that trickled bytes
        forever could therefore hold this call open; the size cap below is what
        actually bounds that case, and both together are as far as stdlib
        ``urllib`` goes without a thread.
        """
        try:
            url = self.base_url + path
            if query:
                url = f"{url}?{urllib.parse.urlencode(query)}"
            data = None
            headers = {"Accept": "application/json"}
            if self.token:
                headers[KERNEL_TOKEN_HEADER] = self.token
            if body is not None:
                data = json.dumps(body).encode("utf-8")
                headers["Content-Type"] = "application/json"
            req = urllib.request.Request(
                url, data=data, headers=headers,
                method="POST" if data is not None else "GET",
            )
            with urllib.request.urlopen(
                req, timeout=self.timeout if timeout is None else timeout
            ) as resp:
                raw = resp.read(MAX_RESPONSE_BYTES + 1)
            if len(raw) > MAX_RESPONSE_BYTES:
                self.failures += 1
                return None
            return json.loads(raw.decode("utf-8"))
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception:  # noqa: BLE001 — a dead companion is not an error here
            self.failures += 1
            return None


def probe_capabilities(microscope: Any) -> dict[str, bool]:
    """What this microscope client can do, as the browser needs to know it.

    ``hasattr`` only: the alternative is a probe call per capability at loop
    start, and calling the beam blanker to find out whether it exists is not a
    reasonable thing to do to someone's sample. A method that exists but whose
    server route does not will surface as a command error instead — visible,
    and one command late rather than never.
    """
    return {
        "beam_blank": callable(getattr(microscope, "set_beam_blanked", None)),
        "mag_read": callable(getattr(microscope, "get_stem_magnification", None)),
    }


class _LoopState:
    """The loop's mutable state; ``live`` and ``blanked`` are command-driven.

    ``live`` is whether the loop is acquiring. ``busy`` is set by the loop
    itself, not by commands: the reason string while another RunLock client
    holds the instrument, ``None`` otherwise — it keeps acquisition retrying
    at the paused cadence without overriding an operator-commanded pause
    (``_set_live`` and ``_acquire_on_request`` clear it). ``blanked`` is what this loop
    believes the beam blanker is set to — a belief, not a readback: the client
    has no ``get_beam_blanked``, and asking the scope every second for something
    only this loop changes would cost a COM round trip per iteration. It starts
    ``False`` (a loop is started with the beam on the sample by definition) and
    is updated by every path that drives the blanker, including a manual
    ``set_blank`` from the browser, so an operator who unblanks by hand is not
    unblanked twice on the next resume.
    """

    __slots__ = ("live", "blanked", "busy")

    def __init__(self, live: bool = True, blanked: bool = False) -> None:
        self.live = bool(live)
        self.blanked = bool(blanked)
        self.busy: Optional[str] = None


def attend(
    microscope: Any,
    *,
    address: str = DEFAULT_ADDRESS,
    http: str = DEFAULT_HTTP,
    dwell: float = 1e-6,
    shape: tuple[int, int] = (512, 512),
    offset: tuple[float, float] = (0.0, 0.0),
    mag_kx: Optional[float] = None,
    max_seconds: Optional[float] = None,
    poll_wait: float = 0.5,
    publish_stage: bool = True,
    capabilities: Optional[dict[str, bool]] = None,
    relay: Optional[KernelRelay] = None,
    token: Optional[str] = None,
    source: str = "attend",
    sample_id: Optional[str] = None,
    data_root: Optional[str | Path] = None,
):
    """Stream frames to the companion and execute the commands it queues.

    The M2 successor to :func:`~nimbus.companion.mirror.mirror`: one loop of
    acquire → publish → publish stage → poll → execute → report, forever, or
    until ``max_seconds`` elapses or the cell is interrupted. Returns the last
    :class:`~nimbus.microscopes.types.HAADFFrame`.

    ``max_seconds`` is the dose guardrail, not a convenience: while this loop
    runs the beam is on the sample, and the browser shows a countdown taken
    from the ``dose`` state published with every frame. When it expires the
    loop stops acquiring, publishes ``beam_on: false`` and says goodbye.

    **Live and paused.** The loop starts live. ``set_live {on: false}`` — and
    ``acquire_frame``, which pauses on purpose so a single commanded frame does
    not restart a continuous scan — stops acquisition without stopping the
    relay: commands are still polled and executed, and stage and dose still go
    out at roughly 1 Hz, so the browser keeps a working stage readout and a
    working set of buttons over a picture that is visibly ageing. That ageing
    is the design; the frame is old and the operator should see that it is.

    The dose rule while paused is deliberately the simple, honest one. The
    deadline keeps running — it still ends the loop, publishes ``beam_on:
    false`` and says goodbye at ``max_seconds`` regardless of how the time was
    spent — but the ``dose`` state published while paused carries ``beam_on:
    false`` and no countdown, because with the blanker closed there is no beam
    on the sample to count down against. So the guardrail bounds the session,
    and the number in the browser only ever counts time the beam was actually
    on. It does not "bank" paused time for later.

    ``sample_id`` is what decides whether a commanded ``acquire_frame`` is a
    *run* or just pixels: with it set, every browser-commanded frame is
    archived through ``run_single_frame`` (under ``data_root``, with any
    ``note`` the browser sent); without it, commanded frames are published
    and lost, and the audit row says so. Set it whenever the session is about
    a sample — which is to say, almost always.

    ``capabilities`` overrides the probe (see :func:`probe_capabilities`) if
    you know better than ``hasattr`` — for example when a client method exists
    but the deployed server predates its route. ``relay`` replaces the HTTP
    layer wholesale, which is how this is tested. ``token`` is the companion's
    kernel token; leave it unset on the workstation, where the companion writes
    it to a file this loop reads by itself.

    Two loops on one companion is a mistake with a defined outcome: each
    ``attend()`` mints a ``kernel_id``, the newest one takes the relay, and the
    displaced loop stops relaying (one warning, no more commands) while
    continuing to publish frames. A live view from an orphaned cell is
    harmless; two kernels executing the same operator's clicks is not.
    """
    caps = probe_capabilities(microscope)
    if capabilities:
        caps.update({str(k): bool(v) for k, v in dict(capabilities).items()})
    kernel_id = uuid.uuid4().hex
    if relay is None:
        # Zero-config on the machine the companion runs on: the token file is
        # written by the companion under the same account. When it is not there
        # (no companion, or --no-kernel-auth) we send nothing, and a loopback
        # companion accepts us anyway.
        link = KernelRelay(
            http,
            kernel_id=kernel_id,
            token=token if token is not None else read_kernel_token(),
        )
    else:
        link = relay

    view = CompanionView(address, source=source, mag_kx=mag_kx, capabilities=caps)
    view.dwell_us = float(dwell) * 1e6
    budget = None if max_seconds is None else float(max_seconds)
    read_mag = bool(caps.get("mag_read"))
    relaying = True
    try:
        poll_wait = max(0.0, float(poll_wait))
    except (TypeError, ValueError):
        poll_wait = 0.0

    frame = None
    n = 0
    ticks = 0
    state = _LoopState(live=True)
    # What the browser was last told the live flag is, so a change made by a
    # command is announced the moment it happens rather than at the next
    # periodic re-announce.
    announced_live: Optional[bool] = None
    # Set when a relay call failed: the companion may have restarted, and the
    # next successful poll re-announces the capability set to whatever is
    # listening now.
    caps_unheard = False
    t0 = time.monotonic()
    try:
        while True:
            tick = time.monotonic()
            if budget is not None and tick - t0 >= budget:
                break
            ticks += 1

            if state.live or state.busy is not None:
                if read_mag and n % MAG_REFRESH_EVERY == 0:
                    # Before the acquisition it labels, so the frame meta
                    # carries the magnification the pixels were taken at.
                    read_mag = _refresh_mag(microscope, view)
                    if not read_mag:
                        # The readback is gone for this session; say so instead
                        # of leaving the browser labelling frames with a
                        # magnification that has quietly stopped being read.
                        caps["mag_read"] = False
                        view.mag_kx = None
                        view.publish_capabilities(caps)

                try:
                    frame = microscope.acquire_haadf(dwell, shape, offset)
                except InstrumentBusyError as exc:
                    reason = _busy_reason(exc)
                    if reason != state.busy:
                        log.warning(
                            "companion paused live acquisition: %s", reason
                        )
                        _publish_live(view, False, reason)
                        announced_live = False
                    state.busy = reason
                    state.live = False
                else:
                    if state.busy is not None:
                        state.busy = None
                        state.live = True
                    n += 1
                    elapsed = time.monotonic() - t0
                    fps = n / elapsed if elapsed > 0 else 0.0
                    view.publish_frame(
                        frame,
                        title=f"attend · frame {n}",
                        info=f"{elapsed:5.1f}s · {fps:4.1f} fps",
                    )

            if publish_stage:
                try:
                    view.publish_stage(microscope.get_stage_position())
                except (KeyboardInterrupt, SystemExit):
                    raise
                except Exception:  # noqa: BLE001 — no stage is not a failure
                    publish_stage = False
            # Paused *and* blanked is the state acquire_frame and set_live
            # leave behind, and there is no beam on the sample to count down
            # against — see the dose rule in the docstring.
            _publish_dose(
                view, budget, t0, beam_on=state.live or not state.blanked
            )
            if ticks == 1 or ticks % CAPABILITY_REFRESH_EVERY == 0:
                # The first one is the important one: it lands on the state
                # channel *after* the subscription has certainly been
                # established, which the ``hello`` cannot be relied on to do.
                view.publish_capabilities(caps)
                _publish_live(view, state.live)
                announced_live = state.live
            elif state.live != announced_live:
                _publish_live(view, state.live)
                announced_live = state.live

            if relaying:
                relaying, caps_unheard = _relay_once(
                    microscope, view, link, dwell=dwell, shape=shape,
                    offset=offset, caps=caps, state=state, budget=budget,
                    t0=t0, poll_wait=poll_wait, caps_unheard=caps_unheard,
                    sample_id=sample_id, data_root=data_root,
                )
            if state.live != announced_live:
                # A command flipped it; the browser hears about it before the
                # next frame would have arrived — which, if it was paused, is
                # never.
                _publish_live(view, state.live)
                announced_live = state.live
            if not state.live:
                _pause_sleep(t0, budget, tick)
    finally:
        # The countdown must end at zero even when the loop ends early: a
        # browser left showing "beam on" after an interrupt is a lie about a
        # sample. The live flag goes down with it: no loop, no live view.
        _publish_dose(view, budget, t0, beam_on=False)
        _publish_live(view, False)
        view.close()
    return frame


# -- internals -------------------------------------------------------------


def _relay_once(
    microscope: Any,
    view: CompanionView,
    link: Any,
    *,
    dwell: float,
    shape: tuple[int, int],
    offset: tuple[float, float],
    caps: dict[str, bool],
    state: "_LoopState",
    budget: Optional[float],
    t0: float,
    poll_wait: float,
    caps_unheard: bool,
    sample_id: Optional[str] = None,
    data_root: Optional[str | Path] = None,
) -> tuple[bool, bool]:
    """One poll-and-execute pass. Returns ``(still relaying, caps unheard)``.

    Lifted out of the loop body because it runs identically whether the loop is
    acquiring or paused — a paused view keeps its buttons — and because the
    paused branch needs to pace itself *after* this has run rather than around
    a ``continue``.
    """
    # Never wait past the dose deadline. Long-polling for 30 s with one second
    # of budget left would leave the beam on the sample for thirty times as
    # long as the operator asked for — the guardrail has to bound the *wait*,
    # not just the acquisitions.
    wait = poll_wait
    if budget is not None:
        wait = min(wait, max(0.0, budget - (time.monotonic() - t0)))
    failures_before = _failures(link)
    try:
        rows = link.poll(wait)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:  # noqa: BLE001 — an injected relay may be anything
        rows = []
    if _failures(link) > failures_before:
        # A call that did not get through. The cheapest explanation that
        # matters is a companion that has been restarted, and a fresh companion
        # knows nothing about this kernel — so the next poll that *does* get
        # through re-announces what we can do.
        caps_unheard = True
    elif caps_unheard and not getattr(link, "displaced", False):
        view.publish_capabilities(caps)
        _publish_live(view, state.live)
        caps_unheard = False
    if getattr(link, "displaced", False):
        log.warning(
            "companion relay taken over by a newer attend() loop; this "
            "one keeps publishing frames but will not execute commands"
        )
        return False, caps_unheard

    for row in rows:
        if budget is not None and time.monotonic() - t0 >= budget:
            # Past the deadline the beam is supposed to be off the sample.
            # Everything still queued is answered rather than dropped, so the
            # browser sees why nothing moved.
            _report(link, row, "rejected", "dose budget exhausted")
            continue
        _run_one(microscope, view, link, row, dwell=dwell, shape=shape,
                 offset=offset, caps=caps, state=state, sample_id=sample_id,
                 data_root=data_root)
    return True, caps_unheard


def _pause_sleep(t0: float, budget: Optional[float], tick: float) -> None:
    """Pace a paused iteration to :data:`PAUSED_PERIOD`, never past the dose
    deadline — the loop still has to end on time even with the beam off."""
    slack = PAUSED_PERIOD - (time.monotonic() - tick)
    if budget is not None:
        slack = min(slack, budget - (time.monotonic() - t0))
    if slack > 0:
        time.sleep(slack)


def _publish_live(
    view: CompanionView, on: bool, reason: Optional[str] = None
) -> None:
    if reason is None:
        view.publish_state("live", on=bool(on))
    else:
        view.publish_state("live", on=bool(on), reason=reason)


def _busy_reason(exc: BaseException) -> str:
    found = _BUSY_HOLDER.search(str(exc))
    if found:
        return f"instrument held by {found.group(1)}"
    return "instrument held by another client"


def _failures(link: Any) -> int:
    """The relay's failure counter, for anything that has one.

    An injected test relay need not, and a missing counter simply means "no
    evidence of a restart" — the periodic re-announce covers it anyway.
    """
    try:
        return int(getattr(link, "failures", 0))
    except (TypeError, ValueError):
        return 0


def _refresh_mag(microscope: Any, view: CompanionView) -> bool:
    """Read the STEM magnification into the publisher. Returns whether to keep
    trying: one failure (an old server without the route) disables the
    readback for the rest of the session rather than paying for it every tenth
    frame."""
    try:
        mag = float(microscope.get_stem_magnification())
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:  # noqa: BLE001
        return False
    # ``Illumination.StemMagnification`` is absolute (160000 ×); the wire
    # carries kilo-x, which is what the browser labels the view with.
    view.mag_kx = mag / 1000.0
    return True


def _publish_dose(
    view: CompanionView, budget: Optional[float], t0: float, *, beam_on: bool
) -> None:
    remaining: Optional[float] = None
    if budget is not None:
        remaining = max(0.0, budget - (time.monotonic() - t0))
    view.publish_state(
        "dose",
        auto_stop_in_sec=None if not beam_on else remaining,
        beam_on=bool(beam_on),
    )


def _run_one(
    microscope: Any,
    view: CompanionView,
    link: KernelRelay,
    row: dict[str, Any],
    *,
    dwell: float,
    shape: tuple[int, int],
    offset: tuple[float, float],
    caps: dict[str, bool],
    state: "_LoopState",
    sample_id: Optional[str] = None,
    data_root: Optional[str | Path] = None,
) -> None:
    """Execute one command row and report the outcome.

    The whole body is guarded: a command is a message from a browser, and no
    combination of kind and params may end the loop. ``KeyboardInterrupt`` is
    the exception — the operator asking to stop outranks the queue.
    """
    try:
        cmd_id = str(row.get("id") or "")
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:  # noqa: BLE001 — not even a readable row
        return
    if not cmd_id:
        return
    started = time.monotonic()
    try:
        status, reason = _dispatch(
            microscope, view, row, dwell=dwell, shape=shape, offset=offset,
            caps=caps, state=state, sample_id=sample_id, data_root=data_root,
        )
    except (KeyboardInterrupt, SystemExit):
        raise
    except InstrumentBusyError as exc:
        status, reason = "rejected", _busy_reason(exc)
    except Exception as exc:  # noqa: BLE001 — surfaced to the operator, not raised
        status, reason = "error", f"{type(exc).__name__}: {exc}"
    _report(link, row, status, reason, ms=(time.monotonic() - started) * 1000.0)


def _report(
    link: KernelRelay,
    row: dict[str, Any],
    status: str,
    reason: Optional[str],
    ms: Optional[float] = None,
) -> None:
    """Report one outcome, tolerating a relay that misbehaves.

    ``report`` is best-effort by contract, but ``link`` may be an injected
    object of any shape; a raise here would end the acquire loop over a
    bookkeeping call.
    """
    try:
        link.report(str(row.get("id") or ""), status, ms=ms, reason=reason)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:  # noqa: BLE001
        pass


def _dispatch(
    microscope: Any,
    view: CompanionView,
    row: dict[str, Any],
    *,
    dwell: float,
    shape: tuple[int, int],
    offset: tuple[float, float],
    caps: dict[str, bool],
    state: "_LoopState",
    sample_id: Optional[str] = None,
    data_root: Optional[str | Path] = None,
) -> tuple[str, Optional[str]]:
    """Map one command row onto microscope calls. Raises on instrument errors;
    the caller turns those into ``status: 'error'`` — except
    ``InstrumentBusyError``, which it reports as ``'rejected'`` naming the
    lock holder.

    Parameters are *parsed*, never coerced. The companion validates the same
    rules at intake, but it is a separate process on a separate release
    schedule, and this is the last checkpoint before a number reaches the
    stage: a field that is not a finite number is a rejection with the field
    named, not a silently substituted zero. A defaulted ``0.0`` looks like a
    successful command that did nothing, which is the worst possible reading
    for someone watching a sample drift.
    """
    kind = row.get("kind")
    params = row.get("params")
    if not isinstance(params, dict):
        params = {}
    if kind not in ("move_stage_by", "move_stage_z", "change_defocus",
                    "add_beam_shift", "acquire_frame", "set_blank",
                    "set_live", "restore_bookmark"):
        return "rejected", f"unknown command kind {kind!r}"
    bad = validate_params(str(kind), params)
    if bad is not None:
        return "rejected", f"invalid parameters — {bad}"

    if kind == "move_stage_by":
        microscope.move_stage_by(
            dx=_axis(params, "dx_m"),
            dy=_axis(params, "dy_m"),
            dz=_axis(params, "dz_m"),
        )
    elif kind == "move_stage_z":
        microscope.move_stage_by(dz=_axis(params, "dz_m"))
    elif kind == "change_defocus":
        microscope.change_defocus(float(params["delta_m"]))
    elif kind == "add_beam_shift":
        microscope.add_beam_shift(
            float(params["dx_m"]) * BEAM_SHIFT_UNITS_PER_M,
            float(params["dy_m"]) * BEAM_SHIFT_UNITS_PER_M,
        )
    elif kind == "acquire_frame":
        return "done", _acquire_on_request(
            microscope, view, params, dwell=dwell, shape=shape, offset=offset,
            caps=caps, state=state, sample_id=sample_id, data_root=data_root,
        )
    elif kind == "set_blank":
        if not caps.get("beam_blank"):
            return "rejected", "this microscope client has no beam blanker"
        microscope.set_beam_blanked(params["on"])
        state.blanked = bool(params["on"])
    elif kind == "set_live":
        _set_live(microscope, params, caps=caps, state=state)
    elif kind == "restore_bookmark":
        return _restore_bookmark(microscope, params)
    return "done", None


def _acquire_on_request(
    microscope: Any,
    view: CompanionView,
    params: dict[str, Any],
    *,
    dwell: float,
    shape: tuple[int, int],
    offset: tuple[float, float],
    caps: dict[str, bool],
    state: "_LoopState",
    sample_id: Optional[str] = None,
    data_root: Optional[str | Path] = None,
) -> Optional[str]:
    """One frame at the settings the operator asked for, then stop.

    ``dwell_us`` and ``size`` are optional overrides of whatever the loop was
    started with; absent means "the same as the live view", which is what the
    keyboard shortcut sends. The published meta carries the settings the pixels
    were *actually* taken at rather than the loop's — a browser told 1 µs while
    looking at a 16 µs frame has no way to notice.

    Single-shot by design: the loop is paused *before* the acquisition and the
    beam is blanked after it. One deliberate frame is what a beam-sensitive
    sample can afford, and leaving a continuous scan running afterwards would
    quietly undo that. The blank is attempted even when the acquisition failed
    — an acquire that errored is exactly the case where nobody knows what the
    beam is doing — but a blank that fails on top of a failed acquire does not
    replace the error the operator needs to read.

    A commanded frame is also a *record*. When ``attend()`` was started with a
    ``sample_id``, the acquisition goes through ``run_single_frame`` — run
    directory, ``run.json``, NXem archive, quick-look preview — with the
    optional ``note`` from the command params attached (whitespace-only means
    absent, the repo-wide rule). Without one, it is today's publish-only
    behaviour. Either way the returned reason string says which happened —
    ``"archived as run <id> …"`` or :data:`NOT_ARCHIVED_REASON` — and rides
    the command report into the audit row: the only click→record link the
    operator gets.
    """
    state.live = False
    state.busy = None
    dwell_us = params.get("dwell_us")
    seconds = dwell if dwell_us is None else float(dwell_us) * 1e-6
    size = params.get("size")
    frame_shape = shape if size is None else (int(size), int(size))
    note = params.get("note")
    note = note if isinstance(note, str) and note.strip() else None
    previous = view.dwell_us
    view.dwell_us = seconds * 1e6
    try:
        try:
            if sample_id is None:
                frame = microscope.acquire_haadf(seconds, frame_shape, offset)
                archived = NOT_ARCHIVED_REASON
            else:
                from ..experiments.single_frame import run_single_frame

                result = run_single_frame(
                    microscope,
                    sample_id=sample_id,
                    note=note,
                    dwell=seconds,
                    shape=frame_shape,
                    offset=offset,
                    # A live loop's detector is already in; if someone
                    # retracted it, re-inserting on a browser click would be
                    # unrequested physical motion. The loop's optical state
                    # stays the operator's; the archive records the readback.
                    insert_detector=False,
                    data_root=data_root,
                )
                frame = result.haadf
                archived = f"archived as run {result.run_id}"
                if result.directory is not None:
                    archived = f"{archived} in {result.directory}"
            view.publish_frame(frame, title="attend · acquired on request")
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException:
            _blank_quietly(microscope, caps, state)
            raise
        # Only now, on the success path, may a blanker failure be the thing
        # reported: an unblanked beam over a sample nobody is watching is worth
        # an error row of its own.
        _blank(microscope, caps, state)
    finally:
        # The live view goes back to its own dwell for the frames that follow;
        # only the commanded one is labelled with the override.
        view.dwell_us = previous
    return archived


def _blank(microscope: Any, caps: dict[str, bool], state: "_LoopState") -> None:
    """Close the blanker, if this client has one. Raises what the scope raises."""
    if not caps.get("beam_blank"):
        return
    microscope.set_beam_blanked(True)
    state.blanked = True


def _blank_quietly(
    microscope: Any, caps: dict[str, bool], state: "_LoopState"
) -> None:
    """Same, best-effort, for the path that is already reporting a failure."""
    try:
        _blank(microscope, caps, state)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:  # noqa: BLE001 — the acquire error is the one to report
        log.warning("companion could not blank the beam after a failed acquire")


def _set_live(
    microscope: Any,
    params: dict[str, Any],
    *,
    caps: dict[str, bool],
    state: "_LoopState",
) -> None:
    """Resume or stop the live view, taking the beam with it.

    Ordering is the safety argument in both directions. Resuming unblanks
    *before* setting ``live``, so a blanker that refuses leaves the loop paused
    rather than scanning into a closed blanker and publishing black frames as
    if they were data. Stopping clears ``live`` *before* blanking, so a blanker
    that refuses still leaves acquisition stopped — the failure can only ever
    make the beam less exposed than the operator asked for, never more.

    Unblanking is conditional on this loop believing the beam is blanked: an
    operator who unblanked by hand should not have the blanker driven again
    underneath them, and a scope with no blanker at all simply resumes.
    """
    on = bool(params["on"])
    state.busy = None
    if on:
        if caps.get("beam_blank") and state.blanked:
            microscope.set_beam_blanked(False)
            state.blanked = False
        state.live = True
    else:
        state.live = False
        _blank(microscope, caps, state)


def _restore_bookmark(
    microscope: Any, params: dict[str, Any]
) -> tuple[str, Optional[str]]:
    """Drive the stage back to a bookmarked pose.

    The pose arrives embedded in the command (the companion resolved the id
    before queuing it), so this is the same call a notebook would make —
    :func:`nimbus.procedures.stage_bookmark.restore_state`, which already knows
    the ordering and backlash discipline the tilt series uses. Imported lazily:
    the procedures package pulls in the analysis stack, and a relay loop that
    never restores a bookmark should not pay for it at import time.

    v1 restores the stage only. Beta stays where it is (a single-tilt holder
    has none, and knocking it is worse than not restoring it) and so do beam
    shift and defocus, neither of which the companion records — silently
    undoing an autofocus is not something a click on a thumbnail should do.
    """
    from nimbus.procedures.stage_bookmark import StageBookmark, restore_state

    pose: dict[str, float] = {}
    for field in ("x", "y", "z", "alpha", "beta"):
        value = params.get(field)
        if not is_number(value):
            return "rejected", (
                f"restore_bookmark needs a finite {field} — the companion did "
                "not resolve the bookmark"
            )
        # float() is load-bearing on the wire to the scope PC: its server runs
        # numpy<2 and cannot unpickle a numpy 2.x scalar.
        pose[field] = float(value)

    bookmark = StageBookmark(
        **pose,
        beam_shift=None,
        defocus=None,
        label=str(params.get("name") or params.get("bookmark_id") or "bookmark"),
        timestamp=time.time(),
    )
    restore_state(
        microscope,
        bookmark,
        restore_xy=True,
        restore_z=True,
        restore_alpha=True,
        restore_beta=False,
        restore_beam_shift=False,
        restore_defocus=False,
        verbose=False,
    )
    return "done", None


def _axis(params: dict[str, Any], key: str) -> float:
    """One validated axis of a move, as a plain Python float.

    Absent means "do not move this axis" — the only default in the dispatcher,
    and a safe one, because :func:`validate_params` has already refused a
    *present* value that is not a finite number. The ``float()`` cast is
    load-bearing on the wire to the scope PC: its server runs numpy<2 and
    cannot unpickle a numpy 2.x scalar (see the numpy wire-version note).
    """
    value = params.get(key)
    return 0.0 if value is None else float(value)
