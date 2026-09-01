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
frames. The cost is latency — up to one frame time plus ``poll_wait``, though
while live the poll is capped by ``LIVE_PERIOD`` so it is really one frame
time — which is the right trade for a live view of a microscope.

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
import math
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Optional

import numpy as np

from ..microscopes.capabilities import (
    BandedEDSMapper,
    EDSMapper,
    EDSSpectrometer,
    FocusControl,
    STEMImager,
    Tiltable,
)
from ..microscopes.geometry import (
    normalised_to_pixel,
    pixel_to_beam_position_m,
    pixel_to_normalised,
)
from ..microscopes.tfs.transport import InstrumentBusyError
from .control import (
    DEFAULT_BLOB_MAX_SIGMA,
    DEFAULT_BLOB_MIN_SIGMA,
    DEFAULT_BLOB_THRESHOLD,
    DRIFT_NEEDS_BANDS_REASON,
    DRIFT_NEEDS_CALIBRATION_REASON,
    DRIFT_UNVALIDATED_NOTE,
    EDS_MAP_DWELL_RANGE,
    MAX_STUDY_POINTS,
    ROI_MAG_MODES_IMPLEMENTED,
    ROI_MAG_RANGE,
    SURVEY_NEEDS_DWELL_REASON,
    SURVEY_NEEDS_PASSES_REASON,
    SURVEY_VERDICTS,
    TEACH_REVIEW_DRIVE_KINDS,
    TEACH_VERDICTS,
    is_number,
    normalize_roi,
    roi_mag_mode_error,
    roi_point_mag_error,
    scan_shape_for,
    survey_max_passes,
    teach_alphas_deg,
    tilt_alphas_deg,
    validate_params,
)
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

# While live, the command poll is bounded by what remains of this period, so
# the wait fills the gap after a fast frame instead of adding half a second to
# every one — the old flat poll capped the view at ~1 Hz regardless of dwell.
# The 0.2 s floor (5 Hz ceiling) costs nothing real: every pickable dwell/size
# scans slower than that, and it bounds both the wire bandwidth and the
# get_stage_position COM round-trip the loop makes each iteration — a
# scope-PC cost, not a local one. Paused iterations keep the full long poll.
LIVE_PERIOD = 0.2

# ``Illumination.Shift`` units are metres to within a few percent (measured at
# 105 nm per 1e-7 units on the Themis), so beam-shift deltas cross the wire in
# metres and are passed through unscaled. Revisit if a calibration lands.
BEAM_SHIFT_UNITS_PER_M = 1.0

_BUSY_HOLDER = re.compile(r"(?:in use|held) by '([^']+)'")

NOT_ARCHIVED_REASON = (
    "not archived — attend() was started without a sample_id"
)

# EDS refuses outright where acquire_frame merely degrades: a spectrum or
# map with no sample identity is exactly the unarchived orphan the runs
# machinery exists to prevent, and minutes of dose deserve a record.
EDS_NEEDS_SAMPLE_ID_REASON = (
    "refused — attend() was started without a sample_id, and an EDS study is "
    "archived by definition"
)

# Pixel coordinates mean nothing without the frame they were clicked on —
# its shape, pixel size and rotation are the conversion to metres.
NO_FRAME_REASON = (
    "no frame to aim at — the live view has not published one yet"
)

# Taken verbatim from the experiments' own defaults. 50 s of beam on one
# spot is a real dose commitment for one click — the browser shows the
# dwell before arming, and the operator owns the number.
DEFAULT_POINT_EDS_DWELL_S = 50.0
DEFAULT_MAP_EDS_DWELL_S = 1.0

EDS_MAP_SETUP_S = 60.0
EDS_MAP_OVERHEAD_S_PER_PX = 0.05

BLOB_DETECTION_FEATURE = "Blob detection"

BLOB_ANALYSIS_ABSENT_REASON = (
    "refused — blob detection needs the optional 'analysis' dependencies "
    "(opencv, scikit-image, scipy), which are not installed on this kernel. "
    "Install them with: pip install 'nimbus[analysis]'"
)

# Reuse mode has nothing to aim detection at before the first acquisition —
# refusing beats silently acquiring the frame the caller asked us not to.
NO_FRAME_TO_DETECT_REASON = (
    "no frame to detect on — acquire one first"
)

# Fills the report slot the acquire path uses for its archive note, so the
# operator can read from the audit row alone that no dose was spent.
REUSED_FRAME_REASON = "on the frame already held — nothing acquired"

BLOB_NUM_SIGMA = 10
BLOB_OVERLAP = 0.5

MAX_BLOBS = MAX_STUDY_POINTS

STUDY_NEEDS_POINTS_REASON = (
    "refused — a point study needs at least one confirmed point"
)

POINT_STUDY_RUNNING_REASON = "a point study is running — abort it first"

ROI_STUDY_UNSUPPORTED_REASON = (
    "refused — this microscope client cannot both move the stage and acquire "
    "an EDS map at a magnification it can read back and set"
)

ROI_STUDY_NEEDS_POINTS_REASON = (
    "refused — an ROI study needs at least one region"
)

ROI_STUDY_RUNNING_REASON = "an ROI study is running — abort it first"

NO_ROI_STUDY_REASON = (
    "no ROI study is awaiting — start one with roi_study"
)

ROI_STUDY_STALLED_REASON = (
    "this region was never centred — the last centring failed, so abort the "
    "study rather than mapping an unknown place"
)

ROI_STUDY_STEP_BUSY_REASON = (
    "that region has already been acted on — wait for the next one to be "
    "awaiting"
)

ROI_STUDY_AUTO_REASON = (
    "this region's magnification was already answered — the study is "
    "recording it without stopping, so there is nothing to confirm or skip"
)

ROI_ASK_MAGNIFY_IN = "magnify_in"

ROI_ASK_SURVEY_VERDICT = "survey_verdict"

ROI_SURVEY_NEEDS_VERDICT_REASON = (
    "the dwell survey is awaiting a verdict — pass takes another pass at the "
    "survey dwell, accept locks the accumulated dwell on the whole batch, "
    "roi_study_skip leaves the dwell as the wizard set it"
)

ROI_SURVEY_RUNNING_REASON = (
    "the dwell survey is taking its pass — the verdict is asked for when the "
    "map lands, and abort_workflow stops the study before the next one"
)

ROI_SURVEY_NOT_AWAITING_REASON = (
    "no dwell survey is awaiting — a survey_verdict has nothing to answer"
)

ROI_SURVEY_NEEDS_A_PASS_REASON = (
    "no survey pass has finished — accepting now would lock a dwell of zero; "
    "take a pass first, or skip the survey"
)

ROI_SURVEY_DWELL_CAP_REASON = (
    "accepting {passes} passes would lock a map dwell of {locked:g} s/px, past "
    "the {high:g} s/px a map may be asked for — at {survey:g} s/px the survey "
    "can lock at most {max_passes} passes"
)

ROI_SURVEY_LOCKED_REASON = (
    "the dwell survey locked eds_dwell_s for this batch — a per-region dwell "
    "would map a region at a dwell the survey never measured"
)

ROI_MAG_MODE_DEFAULT = "ask_every"

ROI_STUDY_UNREADABLE_MAG_REASON = (
    "roi {i} confirmed at a magnification of {mag!r}, which is not a "
    "magnification this study will replay — the regions after it fall back to "
    "asking rather than reusing a reading the scope cannot mean"
)

ROI_STUDY_ACQUIRING_REASON = (
    "every region is confirmed and the study is acquiring its maps — "
    "roi_study_skip drops this region's map, abort_workflow stops the study"
)

# Completions for a refusal sentence — each must read as "the study is ...".
ROI_PASS_DOING = {
    "setup": "still centring regions for the operator",
    "acquire": "past the last confirm and taking its maps unattended",
}

ROI_CENTRE_MAX_FIELDS = 2.0

ROI_ALIGN_ITERS = 2

ROI_ALIGN_TOL_PX = 2.0

ROI_ALIGN_MIN_NCC = 0.35

ROI_BEAM_SHIFT_WARN_M = 500e-9

ROI_BEAM_SHIFT_REPLAY_RTOL = 1e-3

ROI_BEAM_SHIFT_REPLAY_ATOL = 1e-12

TILT_SERIES_NEEDS_SAMPLE_ID_REASON = (
    "refused — attend() was started without a sample_id, and a tilt series is "
    "archived by definition"
)

TEACH_PASS_NEEDS_SAMPLE_ID_REASON = (
    "refused — attend() was started without a sample_id, and a teach pass is "
    "archived by definition"
)

NO_TEACH_MODEL_REASON = "no teach model — run a teach pass first"

TEACH_MAG_TOLERANCE = 0.1

TEACH_SETTLE_S = 2.0
TEACH_FRAME_S = 4.0
TEACH_AUTOFOCUS_S = 20.0

NO_TEACH_REVIEW_REASON = (
    "no anchor is awaiting review — a teach pass reviews its anchors only "
    "when it was started with review on"
)

TEACH_REVIEW_BUSY_REASON = (
    "an anchor is awaiting review — answer it with teach_review, or "
    "abort_workflow to stop the pass"
)

TEACH_REVIEW_NO_FOCUS_REASON = (
    "that verdict changes focus and this microscope client cannot — accept, "
    "retake or abort"
)

TEACH_REVIEW_DEFOCUS_REASON = (
    "change the focus with a teach_review nudge — a raw change_defocus during "
    "a review is not carried into the taught model"
)

TEACH_VERDICT_DONE = {
    "accept": "verdict accepted — recording anchor {i}/{n}",
    "refocus": "verdict accepted — refocusing anchor {i}/{n}",
    "retake": "verdict accepted — retaking anchor {i}/{n}",
    "abort": "verdict accepted — aborting the teach pass at anchor {i}/{n}",
}

TEACH_REVIEW_POLL_S = 1.0

TEACH_REVIEW_HEARTBEAT_S = 5.0

WORKFLOW_RUNNING_REASON = "a tilt series is running — abort it first"

NO_WORKFLOW_REASON = "no workflow is running"

#: Floor between mid-row progress publications during an EDS map. Row
#: boundaries always publish; inside a long row this keeps the publisher
#: audible (well under the 15 s companion timeout) without flooding the state
#: topic at short dwells.
PROGRESS_MIN_INTERVAL = 2.0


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

    Shape checks only — ``hasattr``, plus ``isinstance`` against the
    runtime-checkable EDS Protocols, which for single-method protocols is
    the same check with a name. The alternative is a probe call per capability at loop
    start, and calling the beam blanker to find out whether it exists is not a
    reasonable thing to do to someone's sample. A method that exists but whose
    server route does not will surface as a command error instead — visible,
    and one command late rather than never.
    """
    images = isinstance(microscope, STEMImager)
    spectra = isinstance(microscope, EDSSpectrometer)
    return {
        "beam_blank": callable(getattr(microscope, "set_beam_blanked", None)),
        "mag_read": callable(getattr(microscope, "get_stem_magnification", None)),
        "eds_point": images and spectra,
        "eds_map": isinstance(microscope, EDSMapper) or (images and spectra),
        # Whether a map can be *stopped part-way*, which is what inline drift
        # correction is made of. Shape check only, as everywhere here: a
        # deployed server too old to honour row bands surfaces one command
        # later, as a refusal from the client that counted the rows it got.
        "eds_map_bands": isinstance(microscope, BandedEDSMapper),
        "detect_blobs": images and analysis_available(),
        "point_study": images and spectra,
        "roi_study": (
            images
            and (isinstance(microscope, EDSMapper) or spectra)
            and isinstance(microscope, Tiltable)
            and callable(getattr(microscope, "get_stem_magnification", None))
            and callable(getattr(microscope, "set_stem_magnification", None))
        ),
        "tilt_series": images and isinstance(microscope, Tiltable),
    }


_analysis_ok: Optional[bool] = None


def analysis_available() -> bool:
    global _analysis_ok
    if _analysis_ok is None:
        try:
            from ..processing.particle_finding import ParticleFinding  # noqa: F401
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception:  # noqa: BLE001 — an absent extra is not an error here
            _analysis_ok = False
        else:
            _analysis_ok = True
    return _analysis_ok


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

    __slots__ = (
        "live", "blanked", "busy", "frame", "scan_dwell", "scan_shape", "teach",
        "study", "commanded",
    )

    def __init__(
        self,
        live: bool = True,
        blanked: bool = False,
        dwell: float = 1e-6,
        shape: tuple[int, int] = (512, 512),
    ) -> None:
        self.live = bool(live)
        self.blanked = bool(blanked)
        self.busy: Optional[str] = None
        self.frame: Any = None
        self.scan_dwell = float(dwell)
        self.scan_shape = (int(shape[0]), int(shape[1]))
        self.teach: Optional[dict[str, Any]] = None
        self.study: Optional[dict[str, Any]] = None
        self.commanded = 0.0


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
    calibration: Any = None,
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
    caps["beam_calibrated"] = calibration is not None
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
    state = _LoopState(live=True, dwell=dwell, shape=shape)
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
                if state.study is not None:
                    _abort_study_quietly(
                        microscope, view, state=state, sample_id=sample_id,
                        data_root=data_root,
                    )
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
                    frame = microscope.acquire_haadf(
                        state.scan_dwell, state.scan_shape, offset
                    )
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
                    state.frame = frame
                    elapsed = time.monotonic() - t0
                    fps = n / elapsed if elapsed > 0 else 0.0
                    view.publish_frame(
                        frame,
                        title=f"attend · frame {n}",
                        info=f"{elapsed:5.1f}s · {fps:4.1f} fps",
                        origin="live",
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
                _publish_scan(view, state)
                _publish_teach_model(view, state)
                announced_live = state.live
            elif state.live != announced_live:
                _publish_live(view, state.live)
                announced_live = state.live

            if relaying:
                billed = state.commanded
                relaying, caps_unheard = _relay_once(
                    microscope, view, link,
                    offset=offset, caps=caps, state=state, budget=budget,
                    t0=t0, tick=tick, poll_wait=poll_wait,
                    caps_unheard=caps_unheard,
                    sample_id=sample_id, data_root=data_root, frame=frame,
                    calibration=calibration,
                )
                t0 += state.commanded - billed
                if state.frame is not None:
                    frame = state.frame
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
    offset: tuple[float, float],
    caps: dict[str, bool],
    state: "_LoopState",
    budget: Optional[float],
    t0: float,
    tick: float,
    poll_wait: float,
    caps_unheard: bool,
    sample_id: Optional[str] = None,
    data_root: Optional[str | Path] = None,
    frame: Any = None,
    calibration: Any = None,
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
    if state.live:
        wait = min(wait, max(0.0, LIVE_PERIOD - (time.monotonic() - tick)))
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

    origin = t0
    for row in rows:
        if budget is not None and time.monotonic() - origin >= budget:
            # Past the deadline the beam is supposed to be off the sample.
            # Everything still queued is answered rather than dropped, so the
            # browser sees why nothing moved.
            _report(link, row, "rejected", "dose budget exhausted")
            continue
        _publish_busy(view, row)
        started = time.monotonic()
        try:
            _run_one(microscope, view, link, row, dwell=state.scan_dwell,
                     shape=state.scan_shape,
                     offset=offset, caps=caps, state=state, sample_id=sample_id,
                     data_root=data_root, frame=frame, budget=budget, t0=origin,
                     calibration=calibration)
        finally:
            _clear_busy(view)
            spent = time.monotonic() - started
            state.commanded += spent
            origin += spent
    _roi_study_pump(
        microscope, view, offset=offset, caps=caps, state=state,
        sample_id=sample_id, data_root=data_root, budget=budget, t0=origin,
    )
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


def _publish_scan(view: CompanionView, state: "_LoopState") -> None:
    view.publish_state(
        "scan",
        dwell_us=float(state.scan_dwell) * 1e6,
        size=int(state.scan_shape[0]),
    )


def _publish_teach_model(view: CompanionView, state: "_LoopState") -> None:
    teach = state.teach
    if teach is None:
        return
    view.publish_state(
        "teach_model",
        run_id=teach["run_id"],
        n_anchors=int(teach["n_anchors"]),
        alpha_min_deg=float(teach["alpha_min_deg"]),
        alpha_max_deg=float(teach["alpha_max_deg"]),
        direction=teach["direction"],
        taught_at=float(teach["taught_at"]),
        mag_kx=teach["mag_kx"],
    )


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


def _publish_busy(view: CompanionView, row: dict[str, Any]) -> None:
    kind = str(row.get("kind") or "command")
    params = row.get("params")
    view.publish_state(
        "busy",
        busy=True,
        command=kind,
        cmd_id=str(row.get("id") or ""),
        expected_s=_expected_seconds(kind, params if isinstance(params, dict) else {}),
    )


def _declare_busy(
    view: CompanionView, command: str, expected_s: Optional[float]
) -> None:
    # Loop-internal work (the acquire pass's unattended maps) buys its
    # kernel-lost leash the same way a commanded map does: the companion
    # adopts busy declarations from the state topic, not from the command
    # queue, so an empty cmd_id is enough.
    view.publish_state(
        "busy", busy=True, command=command, cmd_id="", expected_s=expected_s
    )


def _clear_busy(view: CompanionView) -> None:
    view.publish_state("busy", busy=False)


def _expected_seconds(kind: str, params: dict[str, Any]) -> Optional[float]:
    """Rough duration of the acquisition itself, for the busy declaration.

    Deliberately just dwell x points: the survey, archive and report are
    covered by the companion's grace margin, and an estimate that is merely
    low costs nothing for hooked commands (the map re-arms per row). None
    means "no idea" — the companion then grants the bare margin.
    """
    try:
        if kind == "point_eds":
            dwell = params.get("eds_dwell_s")
            return float(DEFAULT_POINT_EDS_DWELL_S if dwell is None else dwell)
        if kind == "eds_map":
            dwell = params.get("eds_dwell_s")
            dwell = float(DEFAULT_MAP_EDS_DWELL_S if dwell is None else dwell)
            rows, cols = scan_shape_for(params)
            return EDS_MAP_SETUP_S + rows * cols * (
                dwell + EDS_MAP_OVERHEAD_S_PER_PX
            )
        if kind == "point_study":
            dwell = params.get("eds_dwell_s")
            dwell = float(DEFAULT_POINT_EDS_DWELL_S if dwell is None else dwell)
            points = params.get("x_px")
            return dwell * len(points if isinstance(points, list) else ())
        if kind == "teach_pass":
            anchors = len(teach_alphas_deg(params))
            autofocus = params.get("autofocus")
            per_anchor = TEACH_SETTLE_S + TEACH_FRAME_S
            if autofocus is None or bool(autofocus):
                per_anchor += TEACH_AUTOFOCUS_S
            return anchors * per_anchor
    except (TypeError, ValueError, KeyError):
        return None
    return None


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
    frame: Any = None,
    budget: Optional[float] = None,
    t0: Optional[float] = None,
    calibration: Any = None,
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
            microscope, view, link, row, dwell=dwell, shape=shape,
            offset=offset, caps=caps, state=state, sample_id=sample_id,
            data_root=data_root, frame=frame, budget=budget, t0=t0,
            calibration=calibration,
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


def _client_ref(row: dict[str, Any]) -> Optional[str]:
    """The browser's correlation string for this command, or ``None``.

    Stamped onto the frames the command produces so a browser can adopt *its
    own* acquire rather than whichever frame happened to arrive next — while
    the live loop is running, one of its frames wins that race every time.
    Opaque here: the companion clips and stores it, we only carry it back.
    """
    try:
        ref = row.get("clientRef")
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:  # noqa: BLE001 — a row of an unexpected shape
        return None
    return ref if isinstance(ref, str) and ref else None


def _session_sample_id(
    params: dict[str, Any], state: "_LoopState", sample_id: Optional[str]
) -> Optional[str]:
    # Precedence: an id carried by the command (the console's session id is
    # injected there before relay) beats the id pinned by a running study,
    # which beats attend()'s own default. The pin exists so a multi-command
    # study cannot change sample mid-run.
    carried = params.get("sample_id")
    if isinstance(carried, str) and carried.strip():
        return carried.strip()
    study = state.study
    if isinstance(study, dict):
        carried = study.get("sample_id")
        if isinstance(carried, str) and carried.strip():
            return carried.strip()
    return sample_id


def _dispatch(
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
    frame: Any = None,
    budget: Optional[float] = None,
    t0: Optional[float] = None,
    calibration: Any = None,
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
                    "add_beam_shift", "acquire_frame", "point_eds", "eds_map",
                    "detect_blobs", "point_study", "roi_study",
                    "roi_study_continue", "roi_study_skip",
                    "set_blank", "set_live", "set_scan", "restore_bookmark",
                    "tilt_series", "teach_pass", "teach_review",
                    "abort_workflow"):
        return "rejected", f"unknown command kind {kind!r}"
    bad = validate_params(str(kind), params)
    if bad is not None:
        return "rejected", f"invalid parameters — {bad}"
    sample_id = _session_sample_id(params, state, sample_id)
    client_ref = _client_ref(row)
    if state.frame is not None:
        frame = state.frame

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
        _acquired, archived = _acquire_on_request(
            microscope, view, params, dwell=dwell, shape=shape, offset=offset,
            caps=caps, state=state, sample_id=sample_id, data_root=data_root,
            client_ref=client_ref,
        )
        return "done", archived
    elif kind == "point_eds":
        if not caps.get("eds_point"):
            return "rejected", "this microscope client has no EDS spectrometer"
        return _point_eds_on_request(
            microscope, view, params, dwell=dwell, shape=shape, offset=offset,
            caps=caps, state=state, frame=frame, sample_id=sample_id,
            data_root=data_root, client_ref=client_ref,
        )
    elif kind == "eds_map":
        if not caps.get("eds_map"):
            return "rejected", "this microscope client cannot acquire an EDS map"
        return _eds_map_on_request(
            microscope, view, params, dwell=dwell, shape=shape, offset=offset,
            caps=caps, state=state, frame=frame, sample_id=sample_id,
            data_root=data_root, budget=budget, t0=t0,
            calibration=calibration, client_ref=client_ref,
        )
    elif kind == "detect_blobs":
        if not caps.get("detect_blobs"):
            if not analysis_available():
                return "rejected", BLOB_ANALYSIS_ABSENT_REASON
            return "rejected", "this microscope client cannot acquire a frame"
        return _detect_blobs_on_request(
            microscope, view, params, dwell=dwell, shape=shape, offset=offset,
            caps=caps, state=state, frame=frame, sample_id=sample_id,
            data_root=data_root, client_ref=client_ref,
        )
    elif kind == "point_study":
        if not caps.get("point_study"):
            return "rejected", "this microscope client has no EDS spectrometer"
        return _point_study_on_request(
            microscope, view, link, params, dwell=dwell, shape=shape,
            offset=offset, caps=caps, state=state, frame=frame,
            sample_id=sample_id, data_root=data_root, budget=budget, t0=t0,
            client_ref=client_ref,
        )
    elif kind == "roi_study":
        if not caps.get("roi_study"):
            return "rejected", ROI_STUDY_UNSUPPORTED_REASON
        return _roi_study_on_request(
            microscope, view, params, offset=offset, caps=caps, state=state,
            frame=frame, sample_id=sample_id, data_root=data_root,
            calibration=calibration,
        )
    elif kind == "roi_study_continue":
        return _roi_study_continue_on_request(
            microscope, view, params, dwell=dwell, shape=shape, offset=offset,
            caps=caps, state=state, sample_id=sample_id, data_root=data_root,
            budget=budget, t0=t0,
        )
    elif kind == "roi_study_skip":
        return _roi_study_skip_on_request(
            microscope, view, params, offset=offset, caps=caps, state=state,
            sample_id=sample_id, data_root=data_root,
        )
    elif kind == "tilt_series":
        if not caps.get("tilt_series"):
            return "rejected", "this microscope client cannot tilt and image"
        return _tilt_series_on_request(
            microscope, view, link, params, dwell=dwell, shape=shape,
            offset=offset, caps=caps, state=state, sample_id=sample_id,
            data_root=data_root, calibration=calibration,
        )
    elif kind == "teach_pass":
        if not caps.get("tilt_series"):
            return "rejected", "this microscope client cannot tilt and image"
        return _teach_pass_on_request(
            microscope, view, link, params, dwell=dwell, shape=shape,
            offset=offset, caps=caps, state=state, sample_id=sample_id,
            data_root=data_root,
        )
    elif kind == "teach_review":
        return "rejected", NO_TEACH_REVIEW_REASON
    elif kind == "abort_workflow":
        if state.study is not None:
            return _roi_study_abort(
                microscope, view, state=state, sample_id=sample_id,
                data_root=data_root,
            )
        return "rejected", NO_WORKFLOW_REASON
    elif kind == "set_blank":
        if not caps.get("beam_blank"):
            return "rejected", "this microscope client has no beam blanker"
        microscope.set_beam_blanked(params["on"])
        state.blanked = bool(params["on"])
    elif kind == "set_live":
        _set_live(microscope, params, caps=caps, state=state)
    elif kind == "set_scan":
        return _set_scan(view, params, state=state)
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
    client_ref: Optional[str] = None,
) -> tuple[Any, Optional[str]]:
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
            state.frame = frame
            view.publish_frame(
                frame,
                title="attend · acquired on request",
                origin="acquire",
                client_ref=client_ref,
            )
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
    return frame, archived


def _point_eds_on_request(
    microscope: Any,
    view: CompanionView,
    params: dict[str, Any],
    *,
    dwell: float,
    shape: tuple[int, int],
    offset: tuple[float, float],
    caps: dict[str, bool],
    state: "_LoopState",
    frame: Any = None,
    sample_id: Optional[str] = None,
    data_root: Optional[str | Path] = None,
    client_ref: Optional[str] = None,
) -> tuple[str, Optional[str]]:
    """One spectrum at the clicked pixel, archived as a run.

    The click converts to metres from the PUBLISHED frame's geometry —
    shape, pixel size, ``rot90_k`` — because rotation is a property of the
    array the operator saw, not of the client. Pause-then-blank discipline
    and busy handling follow :func:`_acquire_on_request`; the survey HAADF
    the experiment takes is published so the view is not left stale.
    """
    if sample_id is None:
        return "rejected", EDS_NEEDS_SAMPLE_ID_REASON
    if frame is None:
        return "rejected", NO_FRAME_REASON
    state.live = False
    state.busy = None
    x_px = float(params["x_px"])
    y_px = float(params["y_px"])
    eds_dwell = params.get("eds_dwell_s")
    eds_dwell = (
        DEFAULT_POINT_EDS_DWELL_S if eds_dwell is None else float(eds_dwell)
    )
    note = params.get("note")
    note = note if isinstance(note, str) and note.strip() else None
    beam_position_m = _beam_position_m(frame, x_px, y_px)
    # Both representations of the same click, every time. The experiment picks
    # the one its instrument can act on and records which; computing the
    # fraction only for the columns thought to need it would put the capability
    # test in two places, and the one here would be the stale copy.
    beam_fraction = _beam_fraction(frame, x_px, y_px)

    from ..runs.sink import new_run_id

    run_id = new_run_id()
    try:
        from ..experiments.point_eds import run_point_eds

        result = run_point_eds(
            microscope,
            sample_id=sample_id,
            note=note,
            beam_position_m=beam_position_m,
            beam_fraction=beam_fraction,
            haadf_dwell=dwell,
            shape=shape,
            offset=offset,
            eds_dwell=eds_dwell,
            data_root=data_root,
            run_id=run_id,
        )
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException:
        _blank_quietly(microscope, caps, state)
        raise
    _blank(microscope, caps, state)
    view.publish_frame(
        result.haadf, title="attend · point EDS", origin="acquire",
        client_ref=client_ref,
    )
    view.publish_state(
        "eds_spectrum",
        run_id=run_id,
        x_px=x_px,
        y_px=y_px,
        eds_dwell_s=eds_dwell,
        counts=_counts(getattr(result.eds, "counts", ())),
        energy_start_ev=_energy(getattr(result.eds, "offset_ev", None)),
        energy_per_channel_ev=_energy(
            getattr(result.eds, "dispersion_ev", None)
        ),
    )
    return "done", f"archived as run {run_id}"


def _eds_map_on_request(
    microscope: Any,
    view: CompanionView,
    params: dict[str, Any],
    *,
    dwell: float,
    shape: tuple[int, int],
    offset: tuple[float, float],
    caps: dict[str, bool],
    state: "_LoopState",
    frame: Any = None,
    sample_id: Optional[str] = None,
    data_root: Optional[str | Path] = None,
    budget: Optional[float] = None,
    t0: Optional[float] = None,
    calibration: Any = None,
    client_ref: Optional[str] = None,
) -> tuple[str, Optional[str]]:
    """One EDS map, archived as a run; blocks the loop while it runs.

    Single-threaded on purpose — the "running" state message published
    before the acquisition and the audit row's executing status are the
    whole progress story, and the staleness ladder says why frames paused.
    """
    if sample_id is None:
        return "rejected", EDS_NEEDS_SAMPLE_ID_REASON
    if frame is None:
        return "rejected", NO_FRAME_REASON
    drift_correct = bool(params.get("drift_correct"))
    if drift_correct:
        if not caps.get("eds_map_bands"):
            return "rejected", DRIFT_NEEDS_BANDS_REASON
        if calibration is None:
            return "rejected", DRIFT_NEEDS_CALIBRATION_REASON
    band_rows = params.get("band_rows")
    band_rows = None if band_rows is None else int(band_rows)
    state.live = False
    state.busy = None
    x0_px, y0_px, x1_px, y1_px = normalize_roi(params)
    rows, cols = scan_shape_for(params)
    eds_dwell = params.get("eds_dwell_s")
    eds_dwell = (
        DEFAULT_MAP_EDS_DWELL_S if eds_dwell is None else float(eds_dwell)
    )
    note = params.get("note")
    note = note if isinstance(note, str) and note.strip() else None
    # WHERE THE MAP GOES, PER MECHANISM.
    #
    # JEOL honours the box: the external scan controller takes a region in its
    # own survey pixels, and ``_map_region_px`` puts a ``cols x rows`` grid at
    # the box's centre. The extent is still the grid's, not the box's — that
    # controller collects one spectrum per survey pixel — so a large box does
    # not make a large map, it moves one.
    #
    # Themis does not: the rastered grid spans the whole HAADF and TIA's
    # ``AcquireSet`` has no region, so the acquisition covers the full field
    # however the box was drawn. ``roi_offset_m`` is passed anyway and the
    # corners ride the done message, recording the operator's intent.
    roi_offset_m = _beam_position_m(
        frame, (x0_px + x1_px) / 2.0, (y0_px + y1_px) / 2.0
    )
    region = None
    if getattr(microscope, "EDS_MAP_HONOURS_REGION", False):
        # REFUSED, NOT NULLED. Dropping the region here because a band-by-band
        # map cannot carry one would run a centred map while the operator
        # watched the box they drew — the aim silently discarded and the
        # acquisition proceeding anyway, which is the exact failure this whole
        # path exists to remove. The experiment's own refusal is used so the
        # kernel and the experiment cannot disagree about why.
        if drift_correct:
            from ..experiments.eds_map import REGION_WITH_DRIFT_REASON

            return "rejected", REGION_WITH_DRIFT_REASON
        try:
            region = _map_region_px(
                frame, (x0_px, y0_px, x1_px, y1_px), shape, (rows, cols)
            )
        except ValueError as exc:
            return "rejected", str(exc)

    from ..runs.sink import new_run_id

    run_id = new_run_id()
    _acquire_eds_map(
        microscope, view, dwell=dwell, shape=shape, caps=caps, state=state,
        rows=rows, cols=cols, eds_dwell=eds_dwell, note=note, region=region,
        map_offset_m=roi_offset_m, corners=(x0_px, y0_px, x1_px, y1_px),
        run_id=run_id, sample_id=sample_id, data_root=data_root,
        budget=budget, t0=t0, drift_correct=drift_correct,
        band_rows=band_rows, calibration=calibration, offset=offset,
        client_ref=client_ref,
    )
    return "done", f"archived as run {run_id}"


def _acquire_eds_map(
    microscope: Any,
    view: CompanionView,
    *,
    dwell: float,
    shape: tuple[int, int],
    caps: dict[str, bool],
    state: "_LoopState",
    rows: int,
    cols: int,
    eds_dwell: float,
    note: Optional[str],
    map_offset_m: tuple[float, float],
    corners: tuple[float, float, float, float],
    run_id: str,
    sample_id: str,
    data_root: Optional[str | Path] = None,
    budget: Optional[float] = None,
    t0: Optional[float] = None,
    drift_correct: bool = False,
    band_rows: Optional[int] = None,
    calibration: Any = None,
    offset: tuple[float, float] = (0.0, 0.0),
    reference: Any = None,
    align_dwell: Optional[float] = None,
    align_shape: Optional[tuple[int, int]] = None,
    origin: str = "acquire",
    client_ref: Optional[str] = None,
    region: Optional[tuple[int, int, int, int]] = None,
) -> None:
    method = "native" if isinstance(microscope, EDSMapper) else "rastered"
    x0_px, y0_px, x1_px, y1_px = corners
    view.publish_state(
        "eds_map",
        status="running",
        scan_w=cols,
        scan_h=rows,
        eta_s=cols * rows * eds_dwell,
        drift_correct=bool(drift_correct),
    )
    last_published = [time.monotonic()]
    map_started = time.monotonic()

    def on_progress(completed: int, total: int) -> None:
        if (
            completed % cols
            and completed != total
            and time.monotonic() - last_published[0] < PROGRESS_MIN_INTERVAL
        ):
            return
        last_published[0] = time.monotonic()
        view.publish_state(
            "eds_map",
            status="running",
            run_id=run_id,
            i=int(completed),
            n=int(total),
            scan_w=cols,
            scan_h=rows,
            eta_s=max(0, int(total) - int(completed)) * eds_dwell,
        )
        _publish_dose(
            view, budget,
            time.monotonic() if t0 is None
            else t0 + (time.monotonic() - map_started),
            beam_on=not state.blanked,
        )

    bands: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}
    planned = 1
    on_band = None
    if drift_correct:
        from ..workflows.drift import band_bounds

        planned = len(band_bounds(rows, cols, eds_dwell, band_rows=band_rows))
        summary = {
            "beam_shift_start": _roi_read_beam_shift(microscope),
            "applied_dx_m": 0.0,
            "applied_dy_m": 0.0,
            "applied_total_m": 0.0,
            "corrections": 0,
            "limit_m": ROI_BEAM_SHIFT_WARN_M,
            "restored": False,
            "validation": DRIFT_UNVALIDATED_NOTE,
        }
        # The correction frames are taken the way the reference was, not the
        # way the map's companion survey is: a correlation between two
        # differently-shaped frames is refused, and a reference handed in by
        # the ROI pass was framed at that pose's dwell and size.
        align_dwell = dwell if align_dwell is None else float(align_dwell)
        align_shape = (
            shape if align_shape is None
            else tuple(int(n) for n in align_shape)
        )
        if reference is None:
            reference = _roi_acquire_bracketed(
                microscope, caps, state, align_dwell, align_shape, offset
            )
        on_band = _map_band_corrector(
            microscope, view, caps=caps, state=state,
            calibration=calibration, reference=reference, dwell=align_dwell,
            shape=align_shape, offset=offset, run_id=run_id, rows=rows,
            cols=cols, bands=bands, summary=summary,
        )

    try:
        from ..experiments.eds_map import run_eds_map

        eds_map = run_eds_map(
            microscope,
            sample_id=sample_id,
            note=note,
            method=method,
            scan_shape=(rows, cols),
            eds_dwell=eds_dwell,
            haadf_dwell=dwell,
            haadf_shape=shape,
            offset=map_offset_m,
            eds_map_region=region,
            data_root=data_root,
            run_id=run_id,
            on_progress=on_progress,
            drift_correct=drift_correct,
            band_rows=band_rows,
            on_band=on_band,
            drift_summary=summary,
        )
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException:
        _blank_quietly(microscope, caps, state)
        raise
    _blank(microscope, caps, state)
    if eds_map.haadf is not None:
        view.publish_frame(
            eds_map.haadf, title="attend · EDS map survey", origin=origin,
            client_ref=client_ref,
        )
    view.publish_state(
        "eds_map",
        status="done",
        run_id=run_id,
        scan_w=cols,
        scan_h=rows,
        total_counts=_total_counts(eds_map),
        x0_px=x0_px,
        y0_px=y0_px,
        x1_px=x1_px,
        y1_px=y1_px,
        # WHERE THE MAP ACTUALLY LANDED, in the published survey's pixels, or
        # absent when the mechanism centres its own grid. The corners above are
        # what was drawn; only this says what was mapped, and the two differ
        # whenever the grid is not the size of the box.
        **(
            {}
            if getattr(eds_map, "region_px", None) is None
            else {"region_px": [int(v) for v in eds_map.region_px]}
        ),
        drift_correct=bool(drift_correct),
        **(
            {}
            if not drift_correct
            else {
                "bands": planned,
                "corrections": sum(
                    1 for band in bands if band.get("status") == "corrected"
                ),
                "drift_note": DRIFT_UNVALIDATED_NOTE,
            }
        ),
    )


def _map_band_corrector(
    microscope: Any,
    view: CompanionView,
    *,
    caps: dict[str, bool],
    state: "_LoopState",
    calibration: Any,
    reference: Any,
    dwell: float,
    shape: tuple[int, int],
    offset: tuple[float, float],
    run_id: str,
    rows: int,
    cols: int,
    bands: list[dict[str, Any]],
    summary: dict[str, Any],
):
    """Between two bands of one map: measure the field, put it back.

    The same measure-and-null the ROI acquire pass runs before a map, run
    *inside* one — one bracketed frame, the gated correlation against the
    reference the map started from, one beam-shift correction. The reference is
    the map's own, held for the whole map: correcting each band against the
    previous one would let the error accumulate band by band, which is the
    thing being corrected.

    Two ways to stop: a single residual past what the beam shift can carry, or
    a *running total* of corrections past it. The second is the one a slow map
    reaches — every band's correction is small and they all point the same way,
    and a beam walked half a micron off axis is being asked to image through
    optics nobody calibrated. Either way the remaining bands would be somewhere
    else, and half a map that says where it stopped beats a whole one that does
    not.

    What is applied is **not** taken back at the end. The corrections cancelled
    real specimen motion, so the shift the map finishes at is the one pointing
    at the field the map was taken of; putting it back would move the field off
    on the last frame, and the tilt series already accumulates and warns rather
    than restoring. What the map owes instead is a record — ``summary`` carries
    the shift it started from and the total it applied, and every band carries
    its own delta.
    """
    from ..workflows.beam_shift import null_residual

    def _would_exceed(dx: float, dy: float) -> float:
        return float(math.hypot(
            float(summary["applied_dx_m"]) + dx,
            float(summary["applied_dy_m"]) + dy,
        ))

    def on_band(index: int, row_start: int, row_end: int) -> dict[str, Any]:
        record: dict[str, Any] = {
            "index": int(index),
            "row_start": int(row_start),
            "row_end": int(row_end),
        }
        bands.append(record)
        frame = _roi_acquire_bracketed(
            microscope, caps, state, dwell, shape, offset
        )
        dx, dy = _roi_measure_shift_m(reference, frame)
        record["dx_m"], record["dy_m"] = float(dx), float(dy)
        residual = float(math.hypot(dx, dy))
        record["residual_m"] = residual
        record["applied_total_before_m"] = float(summary["applied_total_m"])
        if residual > ROI_BEAM_SHIFT_WARN_M:
            record["status"] = "refused"
            raise _RoiAlignRefused(
                f"the map's field has moved {residual * 1e9:.0f} nm "
                f"({dx * 1e9:+.0f}, {dy * 1e9:+.0f}) by row {row_end}, past "
                f"the {ROI_BEAM_SHIFT_WARN_M * 1e9:.0f} nm the beam shift can "
                "carry — the stage, not the beam, is what is wrong, and the "
                f"{row_end} rows acquired so far are archived"
            )
        if residual <= ROI_ALIGN_TOL_PX * float(frame.pixel_size_m):
            record["status"] = "settled"
        elif _would_exceed(dx, dy) > ROI_BEAM_SHIFT_WARN_M:
            record["status"] = "refused"
            record["applied_total_would_be_m"] = _would_exceed(dx, dy)
            raise _RoiAlignRefused(
                f"correcting this band would put the beam shift "
                f"{_would_exceed(dx, dy) * 1e9:.0f} nm off where the map "
                f"started, past the {ROI_BEAM_SHIFT_WARN_M * 1e9:.0f} nm it is "
                "trusted over — the accumulated drift is a stage recentring, "
                f"not a beam correction, and the {row_end} rows acquired so "
                "far are archived. The shift already applied is left where it "
                "is; the run metadata says how much it is"
            )
        else:
            null_residual(microscope, calibration, dx, dy)
            record["status"] = "corrected"
            summary["applied_dx_m"] = float(summary["applied_dx_m"]) + dx
            summary["applied_dy_m"] = float(summary["applied_dy_m"]) + dy
            summary["applied_total_m"] = float(math.hypot(
                summary["applied_dx_m"], summary["applied_dy_m"]
            ))
            summary["corrections"] = int(summary["corrections"]) + 1
            summary["beam_shift_end"] = _roi_read_beam_shift(microscope)
        record["applied_total_m"] = float(summary["applied_total_m"])
        _publish_map_band(
            view, run_id, record, rows=rows, cols=cols, row_end=row_end
        )
        return record

    return on_band


def _publish_map_band(
    view: CompanionView,
    run_id: str,
    record: dict[str, Any],
    *,
    rows: int,
    cols: int,
    row_end: int,
) -> None:
    """Say where the map is. Never let saying it change what happened.

    This runs *after* the beam shift has moved the column, so a publisher that
    raises here would lose a correction the instrument has already made — the
    band record is the archive's account of it and it is written either way.
    """
    try:
        view.publish_state(
            "eds_map",
            status="running",
            run_id=run_id,
            i=int(row_end) * int(cols),
            n=int(rows) * int(cols),
            scan_w=int(cols),
            scan_h=int(rows),
            drift_correct=True,
            band=int(record["index"]) + 1,
            band_status=str(record.get("status", "")),
            drift_dx_nm=float(record.get("dx_m", 0.0)) * 1e9,
            drift_dy_nm=float(record.get("dy_m", 0.0)) * 1e9,
            applied_total_nm=float(record.get("applied_total_m", 0.0)) * 1e9,
            drift_note=DRIFT_UNVALIDATED_NOTE,
        )
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:  # noqa: BLE001 — a lost message is not a lost correction
        log.warning(
            "companion could not publish band %s of a drift-corrected map",
            int(record["index"]) + 1,
            exc_info=True,
        )


def _detect_blobs_on_request(
    microscope: Any,
    view: CompanionView,
    params: dict[str, Any],
    *,
    dwell: float,
    shape: tuple[int, int],
    offset: tuple[float, float],
    caps: dict[str, bool],
    state: "_LoopState",
    frame: Any = None,
    sample_id: Optional[str] = None,
    data_root: Optional[str | Path] = None,
    client_ref: Optional[str] = None,
) -> tuple[str, Optional[str]]:
    """Publish the particles found on a frame — fresh or already held.

    Detection only — the beam does nothing beyond the frame itself, and the
    candidates go to the browser as a ``blobs`` state for the operator to
    confirm or prune before any ``point_study`` fires. By default the frame
    is acquired through the same path as ``acquire_frame`` and published;
    with ``reuse_frame`` the held frame is analysed with zero acquisitions,
    so a parameter tweak costs no dose. Either way, what the operator
    confirms on is literally what detection saw — the held frame is the one
    already on their screen.
    """
    min_sigma = params.get("min_sigma")
    min_sigma = (
        DEFAULT_BLOB_MIN_SIGMA if min_sigma is None else float(min_sigma)
    )
    max_sigma = params.get("max_sigma")
    max_sigma = (
        DEFAULT_BLOB_MAX_SIGMA if max_sigma is None else float(max_sigma)
    )
    threshold = params.get("threshold")
    threshold = (
        DEFAULT_BLOB_THRESHOLD if threshold is None else float(threshold)
    )

    if params.get("reuse_frame", False):
        if frame is None:
            return "rejected", NO_FRAME_TO_DETECT_REASON
        archived = REUSED_FRAME_REASON
    else:
        frame, archived = _acquire_on_request(
            microscope, view, params, dwell=dwell, shape=shape, offset=offset,
            caps=caps, state=state, sample_id=sample_id, data_root=data_root,
            client_ref=client_ref,
        )

    blobs = _log_blobs(
        frame, min_sigma=min_sigma, max_sigma=max_sigma, threshold=threshold
    )
    found = len(blobs)
    blobs = blobs[:MAX_BLOBS]

    view.publish_state(
        "blobs",
        status="done",
        n=len(blobs),
        found=found,
        x_px=[float(x) for _y, x, _r in blobs],
        y_px=[float(y) for y, _x, _r in blobs],
        r_px=[float(r) * 1.4142135623730951 for _y, _x, r in blobs],
        min_sigma=min_sigma,
        max_sigma=max_sigma,
        threshold=threshold,
    )
    detected = f"{len(blobs)} candidates"
    if found > len(blobs):
        detected = f"{detected} (of {found}, capped at {MAX_BLOBS})"
    return "done", f"{detected} — {archived}"


def _log_blobs(
    frame: Any, *, min_sigma: float, max_sigma: float, threshold: float
) -> list[tuple[int, int, int]]:
    from ..processing.particle_finding import ParticleFinding

    finder = ParticleFinding(np.asarray(frame.image))
    return finder.log_blob_detection(
        min_sigma=min_sigma,
        max_sigma=max_sigma,
        num_sigma=BLOB_NUM_SIGMA,
        threshold=threshold,
        overlap=BLOB_OVERLAP,
    )


def _point_study_on_request(
    microscope: Any,
    view: CompanionView,
    link: KernelRelay,
    params: dict[str, Any],
    *,
    dwell: float,
    shape: tuple[int, int],
    offset: tuple[float, float],
    caps: dict[str, bool],
    state: "_LoopState",
    frame: Any = None,
    sample_id: Optional[str] = None,
    data_root: Optional[str | Path] = None,
    budget: Optional[float] = None,
    t0: Optional[float] = None,
    client_ref: Optional[str] = None,
) -> tuple[str, Optional[str]]:
    """Point EDS at every confirmed point, archived as one run.

    The published frame the points were picked on becomes the study's survey
    (no extra dose), each spectrum records its pixel and beam position, and a
    per-point ``point_study`` state marks blobs visited as the beam reaches
    them. Blocks the loop like ``eds_map``; audibility comes from the same
    busy declaration plus per-point progress and fresh dose state.
    """
    if sample_id is None:
        return "rejected", EDS_NEEDS_SAMPLE_ID_REASON
    if frame is None:
        return "rejected", NO_FRAME_REASON
    xs = [float(v) for v in params["x_px"]]
    ys = [float(v) for v in params["y_px"]]
    if not xs:
        return "rejected", STUDY_NEEDS_POINTS_REASON
    state.live = False
    state.busy = None
    eds_dwell = params.get("eds_dwell_s")
    eds_dwell = (
        DEFAULT_POINT_EDS_DWELL_S if eds_dwell is None else float(eds_dwell)
    )
    note = params.get("note")
    note = note if isinstance(note, str) and note.strip() else None
    points = [(int(round(y)), int(round(x))) for x, y in zip(xs, ys)]
    # The same click in both representations, in the same order — see
    # ``_point_eds_on_request``.
    points_fraction = [_beam_fraction(frame, x, y) for x, y in zip(xs, ys)]
    total = len(points)

    from ..runs.sink import new_run_id

    run_id = new_run_id()
    progress = {"done": 0}
    view.publish_state(
        "point_study",
        status="running",
        run_id=run_id,
        i=0,
        n=total,
        eta_s=total * eds_dwell,
    )
    last_published = [time.monotonic()]

    def on_point(completed: int, _total: int, _pixel: tuple[int, int]) -> None:
        progress["done"] = int(completed)
        view.publish_state(
            "point_study",
            status="running",
            run_id=run_id,
            i=int(completed),
            n=total,
            x_px=xs[completed - 1],
            y_px=ys[completed - 1],
            eta_s=max(0, total - int(completed)) * eds_dwell,
        )
        if (
            completed == total
            or time.monotonic() - last_published[0] >= PROGRESS_MIN_INTERVAL
        ):
            last_published[0] = time.monotonic()
            _publish_dose(
                view, budget, time.monotonic() if t0 is None else t0,
                beam_on=not state.blanked,
            )

    def should_stop() -> bool:
        # A displaced relay can neither receive a real abort nor honestly
        # refuse other rows — letting the study finish and archive beats
        # killing an hour of dose on a relay handover.
        if getattr(link, "displaced", False):
            return False
        try:
            rows = link.poll(0.0)
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception:  # noqa: BLE001 — an injected relay may be anything
            return False
        stop = False
        for row in rows:
            if not isinstance(row, dict) or not row.get("id"):
                continue
            if row.get("kind") == "abort_workflow":
                _report(
                    link, row, "done",
                    f"point study aborted at point {progress['done']}/{total}",
                )
                stop = True
            else:
                _report(link, row, "rejected", POINT_STUDY_RUNNING_REASON)
        return stop

    try:
        from ..experiments.point_study import run_point_study

        result = run_point_study(
            microscope,
            sample_id=sample_id,
            note=note,
            points_pixel=points,
            points_fraction=points_fraction,
            survey=frame,
            # Sizes the per-point survey the external-scan path is obliged to
            # raster; unused on the metres path, where the study's survey is
            # the frame handed in above.
            haadf_dwell=dwell,
            shape=shape,
            offset=offset,
            eds_dwell=eds_dwell,
            data_root=data_root,
            run_id=run_id,
            should_stop=should_stop,
            on_point=on_point,
        )
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException:
        view.publish_state(
            "point_study", status="error", run_id=run_id,
            i=progress["done"], n=total,
        )
        _blank_quietly(microscope, caps, state)
        raise
    _blank(microscope, caps, state)
    view.publish_frame(
        result.survey, title="attend · point study survey", origin="acquire",
        client_ref=client_ref,
    )
    collected = len(result.points)
    view.publish_state(
        "point_study",
        status="aborted" if result.aborted else "done",
        run_id=run_id,
        i=collected,
        n=total,
        x_px=xs[:collected],
        y_px=ys[:collected],
        total_counts=[_sum_counts(p.eds) for p in result.points],
    )
    if result.aborted:
        return "done", (
            f"aborted at point {collected}/{total} — archived as run {run_id}"
        )
    return "done", f"archived as run {run_id}"


def _sum_counts(spectrum: Any) -> int:
    return int(round(float(np.asarray(getattr(spectrum, "counts", ())).sum())))


class _RoiMoveRefused(ValueError):
    pass


class _RoiAlignRefused(ValueError):
    pass


def _roi_study_on_request(
    microscope: Any,
    view: CompanionView,
    params: dict[str, Any],
    *,
    offset: tuple[float, float],
    caps: dict[str, bool],
    state: "_LoopState",
    frame: Any = None,
    sample_id: Optional[str] = None,
    data_root: Optional[str | Path] = None,
    calibration: Any = None,
) -> tuple[str, Optional[str]]:
    """Start the setup pass: centre on each picked region for the operator.

    The study runs in two passes. Setup (this pass, interactive): per region
    the loop returns to the reference magnification, centres the stage, and
    waits while the operator magnifies in and frames the particle; ``continue``
    records the pose. Acquire (after the last confirm, automatic): the loop
    restores each recorded pose — mag out, move, mag in, beam shift back, and
    with a calibration a cross-correlation onto the confirmed view — and
    takes the map unattended, because the maps are the slow half and the
    operator should not have to sit through them.

    Non-blocking: the study lives on ``state`` and advances only on its own
    commands and the pump, so during setup the loop keeps acquiring, the drive
    controls keep working and the dose guardrail keeps ticking. Each region's
    map is a run of its own — the cube is dropped once it is archived and only
    the run id is kept, so a study of forty regions costs one map's memory.
    """
    if sample_id is None:
        return "rejected", EDS_NEEDS_SAMPLE_ID_REASON
    if frame is None:
        return "rejected", NO_FRAME_REASON
    if state.study is not None:
        return "rejected", ROI_STUDY_RUNNING_REASON
    xs = [float(v) for v in params["x_px"]]
    ys = [float(v) for v in params["y_px"]]
    if not xs:
        return "rejected", ROI_STUDY_NEEDS_POINTS_REASON
    outside = _roi_points_outside(frame, xs, ys)
    if outside is not None:
        return "rejected", outside
    rows, cols = scan_shape_for(params)
    eds_dwell = params.get("eds_dwell_s")
    eds_dwell = (
        DEFAULT_MAP_EDS_DWELL_S if eds_dwell is None else float(eds_dwell)
    )
    note = params.get("note")
    note = note if isinstance(note, str) and note.strip() else None
    drift_correct = bool(params.get("drift_correct"))
    if drift_correct:
        if not caps.get("eds_map_bands"):
            return "rejected", DRIFT_NEEDS_BANDS_REASON
        if calibration is None:
            return "rejected", DRIFT_NEEDS_CALIBRATION_REASON
    band_rows = params.get("band_rows")
    band_rows = None if band_rows is None else int(band_rows)
    dwell_survey = bool(params.get("dwell_survey"))
    survey_dwell = params.get("survey_dwell_s")
    if dwell_survey and survey_dwell is None:
        return "rejected", SURVEY_NEEDS_DWELL_REASON
    survey_dwell = None if survey_dwell is None else float(survey_dwell)
    total = len(xs)
    refusal = roi_mag_mode_error(params.get("mag_mode"))
    if refusal is None:
        refusal = roi_point_mag_error(params.get("point_mag"), total)
    if refusal is not None:
        return "rejected", refusal
    mag_mode = params.get("mag_mode")
    mag_mode = ROI_MAG_MODE_DEFAULT if mag_mode is None else str(mag_mode)
    remembered = params.get("point_mag")
    point_mag: list[Optional[float]] = (
        [None] * total if remembered is None
        else [None if value is None else float(value) for value in remembered]
    )

    origin = microscope.get_stage_position()
    reference_mag = float(microscope.get_stem_magnification())
    state.study = {
        "id": uuid.uuid4().hex[:12],
        "survey": frame,
        "x_px": xs,
        "y_px": ys,
        "targets": [
            _roi_stage_target(frame, x, y, origin) for x, y in zip(xs, ys)
        ],
        "i": 0,
        "n": total,
        "scan_w": cols,
        "scan_h": rows,
        "eds_dwell_s": eds_dwell,
        "note": note,
        "drift_correct": drift_correct,
        "band_rows": band_rows,
        "dwell_survey": dwell_survey,
        "survey_dwell_s": survey_dwell,
        "survey_runs": [],
        "survey_over": False,
        "locked_dwell_s": None,
        "reference_mag": reference_mag,
        "run_ids": [None] * total,
        "skipped": [False] * total,
        "effective": [None] * total,
        "poses": [None] * total,
        "calibration": calibration,
        "fine_nulled": [False] * total,
        "beam_shift_baseline": _roi_read_beam_shift(microscope),
        "sample_id": sample_id,
        "mag_mode": mag_mode,
        "point_mag": point_mag,
        "answered_mag": None,
        "mag_asked": [False] * total,
        "requested_mag": [None] * total,
        "phase": "centering",
        "pass": "setup",
        "acq_step": "restoring",
        "centred": False,
        "aborted": False,
    }
    status, reason = _roi_centre(
        microscope, view, offset=offset, caps=caps, state=state
    )
    if status != "done":
        return status, reason
    if state.study is not None and state.study["phase"] == "confirming":
        return "done", (
            f"roi 1/{total} is recording at "
            f"{float(state.study['requested_mag'][0]) / 1000.0:g} kx — "
            f"mag_mode {mag_mode} does not stop here"
        )
    return "done", f"roi 1/{total} is awaiting — magnify in, then continue"


def _roi_stage_target(
    frame: Any, x_px: float, y_px: float, origin: Any
) -> tuple[float, float]:
    # The axis swap is the image->stage convention proven closed-loop on the
    # Themis by align_to_reference (stage_alignment.py), whose corrective
    # moves physically re-centred features during tracked tilt series:
    # pixel_to_beam_position_m calls the row axis beam_x and the column axis
    # beam_y, while a +column displacement is corrected by +stage-x — hence
    # stage x takes beam_y and stage y takes beam_x. The measured JEOL record
    # in metadata/conventions.py implies the OPPOSITE x sign; that conflict is
    # unresolved for JEOL, so on any other instrument the first centring move
    # must be watched. TestCentringSign only locks the two formulas together;
    # it is not hardware evidence.
    beam_x_m, beam_y_m = _beam_position_m(frame, x_px, y_px)
    return float(origin.x) + beam_y_m, float(origin.y) + beam_x_m


def _roi_points_outside(
    frame: Any, xs: list[float], ys: list[float]
) -> Optional[str]:
    rows, cols = (int(n) for n in frame.image.shape[:2])
    for index, (x_px, y_px) in enumerate(zip(xs, ys), start=1):
        if not (np.isfinite(x_px) and np.isfinite(y_px)):
            return f"roi {index} is not a finite pixel position"
        if not (0.0 <= x_px <= cols - 1) or not (0.0 <= y_px <= rows - 1):
            return (
                f"roi {index} at ({x_px:g}, {y_px:g}) is outside the "
                f"{cols}x{rows} frame it was picked on"
            )
    return None


def _roi_move_limit_m(frame: Any) -> float:
    rows, cols = (int(n) for n in frame.image.shape[:2])
    return (
        ROI_CENTRE_MAX_FIELDS
        * float(frame.pixel_size_m)
        * float(max(rows, cols))
    )


def _roi_delta_refusal(dx: float, dy: float, limit: float) -> Optional[str]:
    for axis, delta in (("x", dx), ("y", dy)):
        if not np.isfinite(delta):
            return f"the centring move is not a finite distance in {axis}"
        if abs(delta) > limit:
            return (
                f"the centring move is {abs(delta) * 1e6:.1f} um in {axis}, "
                f"past the {limit * 1e6:.1f} um the survey can justify — the "
                "stage is not where this study started"
            )
    return None


def _roi_centre(
    microscope: Any,
    view: CompanionView,
    *,
    offset: tuple[float, float],
    caps: dict[str, bool],
    state: "_LoopState",
) -> tuple[str, Optional[str]]:
    study = state.study
    if study is None:
        return "done", None
    i, total = int(study["i"]), int(study["n"])
    study["centred"] = False
    study["phase"] = "centering"
    _publish_roi(view, state, status="centering", i=i + 1, n=total)
    try:
        _roi_apply_beam_shift(microscope, study.get("beam_shift_baseline"))
        _roi_mag_out(microscope, study)
        target_x, target_y = study["targets"][i]
        current = microscope.get_stage_position()
        dx = float(target_x - float(current.x))
        dy = float(target_y - float(current.y))
        refusal = _roi_delta_refusal(dx, dy, _roi_move_limit_m(study["survey"]))
        if refusal is not None:
            raise _RoiMoveRefused(refusal)
        microscope.move_stage_by(dx=dx, dy=dy)
        _set_live(microscope, {"on": True}, caps=caps, state=state)
        frame = microscope.acquire_haadf(
            state.scan_dwell, state.scan_shape, offset
        )
    except (KeyboardInterrupt, SystemExit):
        raise
    except _RoiMoveRefused as exc:
        study["phase"] = "stalled"
        _publish_roi_error(view, state, str(exc))
        return "rejected", str(exc)
    except InstrumentBusyError as exc:
        study["phase"] = "stalled"
        _publish_roi_error(view, state, _busy_reason(exc))
        return "rejected", _busy_reason(exc)
    except BaseException as exc:  # noqa: BLE001 — the study outlives one move
        study["phase"] = "stalled"
        _publish_roi_error(view, state, _exc_reason(exc))
        return "error", _exc_reason(exc)
    frame = _roi_fine_centre(
        microscope, study, i, frame, offset=offset, state=state
    )
    # The remembered magnification is applied only after fine-centring: the
    # correlator registers against the survey, so it must run at survey mag.
    wanted = _roi_wanted_mag(study, i)
    if wanted is not None:
        try:
            frame = _roi_mag_in(
                microscope, wanted, frame, offset=offset, state=state
            )
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:  # noqa: BLE001 — the study is retryable
            study["phase"] = "stalled"
            _publish_roi_error(view, state, _exc_reason(exc))
            return "error", _exc_reason(exc)
    study["requested_mag"][i] = wanted
    state.frame = frame
    view.publish_frame(
        frame, title=f"attend · roi {i + 1}/{total}", origin="workflow"
    )
    study["centred"] = True
    if _roi_asks(study, i):
        study["mag_asked"][i] = True
        study["phase"] = "awaiting"
        _publish_roi_awaiting(view, state)
        return "done", None
    study["mag_asked"][i] = False
    study["phase"] = "confirming"
    _publish_roi(
        view, state, status="confirming", i=i + 1, n=total,
        mag=float(wanted), mag_mode=study["mag_mode"],
    )
    return "done", None


def _roi_replayable_mag(value: Any) -> bool:
    """Whether a magnification is one the loop will ever command.

    The bound the browser is held to at intake, applied again to every
    read-back: a zero, a NaN or a wild number reaching
    ``set_stem_magnification`` would drive the column somewhere nobody asked
    for, and in ask_once it would do it once per remaining region.
    """
    low, high = ROI_MAG_RANGE
    return is_number(value) and low <= float(value) <= high


def _roi_wanted_mag(study: dict[str, Any], i: int) -> Optional[float]:
    remembered = study["point_mag"][i]
    if _roi_replayable_mag(remembered):
        return float(remembered)
    if study["mag_mode"] == "ask_once":
        answered = study["answered_mag"]
        return None if answered is None else float(answered)
    return None


def _roi_asks(study: dict[str, Any], i: int) -> bool:
    # The mode governs stopping; a remembered mag only pre-dials the value.
    # ask_every therefore really asks at every point — the conservative
    # reading of the spec's "only stops where a point has none", which is
    # taken literally only by ask_once. Flagged as an open design decision in
    # the issue tracker; flipping it is a one-line change here.
    if study["mag_mode"] == "ask_once":
        return _roi_wanted_mag(study, i) is None
    return True


def _roi_mag_in(
    microscope: Any,
    mag: float,
    frame: Any,
    *,
    offset: tuple[float, float],
    state: "_LoopState",
) -> Any:
    here = float(microscope.get_stem_magnification())
    if not _mag_differs(here, float(mag)):
        return frame
    microscope.set_stem_magnification(float(mag))
    return microscope.acquire_haadf(state.scan_dwell, state.scan_shape, offset)


def _roi_measure_shift_m(reference: Any, target: Any) -> tuple[float, float]:
    """Measure the field displacement — and verify it, never trust it.

    A phase correlation is periodic: a field 0.9 frames away reads as -0.1,
    small and plausible. So the measured shift is checked by re-registering
    the frames and scoring the overlap — a wrapped estimate misregisters and
    fails the NCC gate, and so does a blank or textureless frame (zero
    variance scores zero). The one scene this cannot catch is content that
    repeats with the frame's own period, where the ambiguity is real.
    """
    ref_image = np.asarray(reference.image)
    target_image = np.asarray(target.image)
    if ref_image.shape != target_image.shape:
        raise _RoiAlignRefused(
            f"the reference frame is {ref_image.shape[1]}x{ref_image.shape[0]} "
            f"and the fresh one {target_image.shape[1]}x{target_image.shape[0]}"
            " — they cannot be correlated"
        )
    pixel = float(getattr(target, "pixel_size_m", 0.0) or 0.0)
    if not math.isfinite(pixel) or pixel <= 0.0:
        raise _RoiAlignRefused(
            f"the fresh frame reports a pixel size of {pixel:g} m — its "
            "displacement cannot be turned into metres"
        )
    from ..workflows.stage_alignment import displacement_between

    dx, dy = displacement_between(reference, target)
    if not (math.isfinite(dx) and math.isfinite(dy)):
        raise _RoiAlignRefused(
            "the correlation against the reference returned a shift that is "
            "not a finite distance"
        )
    ncc = _roi_overlap_ncc(ref_image, target_image, dx / pixel, dy / pixel)
    if not ncc >= ROI_ALIGN_MIN_NCC:
        raise _RoiAlignRefused(
            f"the fresh frame matches the reference at only {ncc:.2f} once "
            f"the measured shift is taken out, under the "
            f"{ROI_ALIGN_MIN_NCC:.2f} a real overlap scores — the "
            "correlation peak is not this field's displacement"
        )
    return dx, dy


def _roi_overlap_ncc(
    reference: Any, target: Any, dx_px: float, dy_px: float
) -> float:
    # Slice convention: the correlation registers target onto reference, so
    # reference[r, c] answers to target[r - row, c - col]. A sign error here
    # is silent — it scores the wrong overlap, not an obviously broken one.
    row, col = int(round(dy_px)), int(round(dx_px))
    rows, cols = (int(n) for n in reference.shape[:2])
    r0, r1 = max(row, 0), rows + min(row, 0)
    c0, c1 = max(col, 0), cols + min(col, 0)
    if r1 - r0 < 4 or c1 - c0 < 4:
        return 0.0
    a = np.asarray(reference[r0:r1, c0:c1], dtype=np.float64)
    b = np.asarray(target[r0 - row:r1 - row, c0 - col:c1 - col], dtype=np.float64)
    a = a - a.mean()
    b = b - b.mean()
    denominator = float(np.sqrt(float(a.var()) * float(b.var())))
    if not math.isfinite(denominator) or denominator <= 0.0:
        return 0.0
    value = float(np.mean(a * b) / denominator)
    return value if math.isfinite(value) else 0.0


def _roi_requested_offset_m(study: dict[str, Any], i: int) -> tuple[float, float]:
    survey = study["survey"]
    rows, cols = (int(n) for n in survey.image.shape[:2])
    pixel = float(survey.pixel_size_m)
    return (
        (float(study["x_px"][i]) - cols / 2.0) * pixel,
        (float(study["y_px"][i]) - rows / 2.0) * pixel,
    )


def _roi_fine_centre(
    microscope: Any,
    study: dict[str, Any],
    i: int,
    frame: Any,
    *,
    offset: tuple[float, float],
    state: "_LoopState",
) -> Any:
    calibration = study.get("calibration")
    study["fine_nulled"][i] = False
    if calibration is None:
        return frame
    from ..workflows.beam_shift import null_residual

    survey = study["survey"]
    tolerance = ROI_ALIGN_TOL_PX * float(survey.pixel_size_m)
    want_dx, want_dy = _roi_requested_offset_m(study, i)
    previous: Optional[float] = None
    for correction in range(ROI_ALIGN_ITERS + 1):
        try:
            dx, dy = _roi_measure_shift_m(survey, frame)
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:  # noqa: BLE001 — the operator is watching
            log.warning(
                "companion could not correlate the centring frame against the "
                "survey (%s); the operator sees the uncorrected field",
                _exc_reason(exc),
            )
            return frame
        residual_x, residual_y = dx - want_dx, dy - want_dy
        residual = float(math.hypot(residual_x, residual_y))
        if residual <= tolerance:
            return frame
        if residual > ROI_BEAM_SHIFT_WARN_M:
            log.warning(
                "companion measured a %.0f nm centring residual on roi %d, "
                "past the %.0f nm the beam shift is trusted for — nudge the "
                "stage by hand",
                residual * 1e9, i + 1, ROI_BEAM_SHIFT_WARN_M * 1e9,
            )
            return frame
        if previous is not None and residual > previous:
            log.warning(
                "companion's beam shift grew roi %d's centring residual from "
                "%.0f nm to %.0f nm — the calibration does not describe the "
                "optics in use; the operator sees the uncorrected field",
                i + 1, previous * 1e9, residual * 1e9,
            )
            return frame
        if correction >= ROI_ALIGN_ITERS:
            return frame
        previous = residual
        try:
            null_residual(microscope, calibration, residual_x, residual_y)
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:  # noqa: BLE001 — the operator is watching
            log.warning(
                "companion could not beam-shift roi %d onto its point (%s); "
                "the operator sees the uncorrected field",
                i + 1, _exc_reason(exc),
            )
            return frame
        study["fine_nulled"][i] = True
        try:
            frame = microscope.acquire_haadf(
                state.scan_dwell, state.scan_shape, offset
            )
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:  # noqa: BLE001 — the operator is watching
            log.warning(
                "companion could not re-image roi %d after beam-shifting it "
                "(%s); the operator sees the uncorrected field",
                i + 1, _exc_reason(exc),
            )
            return frame
    return frame


def _mag_differs(one: float, other: float) -> bool:
    # TFS snaps a commanded magnification to its discrete series, so a
    # readback is compared with tolerance rather than for equality — else
    # every pass would issue a redundant mag change and its settling cost.
    return not math.isclose(float(one), float(other), rel_tol=1e-6)


def _roi_mag_out(microscope: Any, study: dict[str, Any]) -> None:
    reference_mag = float(study["reference_mag"])
    if _mag_differs(float(microscope.get_stem_magnification()), reference_mag):
        microscope.set_stem_magnification(reference_mag)


def _publish_roi(view: CompanionView, state: "_LoopState", **fields: Any) -> None:
    study = state.study
    if study is None:
        return
    # ``pass`` is a keyword, hence the dict splat.
    view.publish_state(
        "roi_study", study=study["id"], **{"pass": study["pass"]}, **fields
    )


def _publish_roi_awaiting(view: CompanionView, state: "_LoopState") -> None:
    study = state.study
    if study is None:
        return
    i = int(study["i"])
    _publish_roi(
        view,
        state,
        status="awaiting",
        i=i + 1,
        n=int(study["n"]),
        scan_w=int(study["scan_w"]),
        scan_h=int(study["scan_h"]),
        eds_dwell_s=float(study["eds_dwell_s"]),
        x_px=float(study["x_px"][i]),
        y_px=float(study["y_px"][i]),
        # A constant, not a fact to check: set_stem_magnification is a hard
        # capability gate at roi_study intake, so the loop always zooms back
        # out itself and the wizard must never draw a zoom-out confirmation.
        ask=ROI_ASK_MAGNIFY_IN,
        mag_mode=study["mag_mode"],
        mag_modes=list(ROI_MAG_MODES_IMPLEMENTED),
        reference_mag=float(study["reference_mag"]),
        mag=_optional_float(study["requested_mag"][i]),
        mag_restores=True,
    )


def _optional_float(value: Any) -> Optional[float]:
    return None if value is None else float(value)


def _roi_hand_back(
    view: CompanionView, state: "_LoopState", reason: Optional[str]
) -> None:
    """Give a region the loop could not record back to the operator.

    Every exit from the automatic confirm that is not a recorded pose ends
    here, refusal and exception alike: the region parks awaiting with the
    reason beside it, which is the one state where continue and skip both
    work. Leaving it in ``confirming`` would spin the pump forever against a
    condition — a missing sample id, a displaced pen — that only a person can
    clear.
    """
    study = state.study
    if study is None:
        return
    i = min(int(study["i"]), int(study["n"]) - 1)
    study["mag_asked"][i] = True
    study["phase"] = "awaiting"
    if reason:
        _publish_roi_error(view, state, reason)
    _publish_roi_awaiting(view, state)


def _roi_step_refusal(
    study: dict[str, Any],
    params: dict[str, Any],
    *,
    allow_stalled: bool = False,
) -> Optional[str]:
    phase = study["phase"]
    if phase == "stalled_acquire":
        if not allow_stalled:
            return ROI_STUDY_ACQUIRING_REASON
    elif phase == "stalled":
        if not allow_stalled:
            return ROI_STUDY_STALLED_REASON
    elif phase == "confirming":
        return ROI_STUDY_AUTO_REASON
    elif phase != "awaiting":
        return ROI_STUDY_STEP_BUSY_REASON
    elif not study["centred"]:
        return ROI_STUDY_STALLED_REASON
    return _roi_echo_refusal(study, params)


def _roi_echo_refusal(
    study: dict[str, Any], params: dict[str, Any]
) -> Optional[str]:
    asked_pass = params.get("pass")
    if asked_pass is not None and asked_pass != study["pass"]:
        return (
            f"that is a {asked_pass}-pass command and the study is "
            f"{ROI_PASS_DOING[study['pass']]} — look, then act"
        )
    asked = params.get("i")
    if asked is None:
        return None
    try:
        asked = int(asked)
    except (TypeError, ValueError):
        return None
    here = int(study["i"]) + 1
    if asked != here:
        return f"study is on roi_{here:02d}, not roi_{asked:02d} — look, then act"
    return None


def _roi_study_continue_on_request(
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
    budget: Optional[float] = None,
    t0: Optional[float] = None,
    auto: bool = False,
) -> tuple[str, Optional[str]]:
    """The operator has framed this region: record the pose, nothing more.

    A confirm is a quick read — stage position, magnification readback,
    defocus and beam shift when readable — plus this region's effective map
    settings and one HAADF of the framed view, which is the reference the
    acquire pass cross-correlates back onto. The
    map itself runs later, in the automated acquire pass, against exactly
    this recorded pose. A pose that cannot be read is an error that leaves
    the study awaiting on the same region, so confirm can simply be pressed
    again.
    """
    study = state.study
    if study is None:
        return "rejected", NO_ROI_STUDY_REASON
    if sample_id is None:
        return "rejected", EDS_NEEDS_SAMPLE_ID_REASON
    if not auto:
        if study["phase"] == "dwell_survey":
            return _roi_survey_verdict(view, state, params)
        if study["phase"] == "surveying":
            return "rejected", ROI_SURVEY_RUNNING_REASON
        if params.get("survey_verdict") is not None:
            return "rejected", ROI_SURVEY_NOT_AWAITING_REASON
        if (
            study["locked_dwell_s"] is not None
            and params.get("eds_dwell_s") is not None
        ):
            return "rejected", ROI_SURVEY_LOCKED_REASON
        refusal = _roi_step_refusal(study, params)
        if refusal is not None:
            return "rejected", refusal
    i, total = int(study["i"]), int(study["n"])
    rows, cols = int(study["scan_h"]), int(study["scan_w"])
    if params.get("scan_w") is not None:
        cols = int(params["scan_w"])
    if params.get("scan_h") is not None:
        rows = int(params["scan_h"])
    eds_dwell = params.get("eds_dwell_s")
    eds_dwell = (
        float(study["eds_dwell_s"]) if eds_dwell is None else float(eds_dwell)
    )
    try:
        position = microscope.get_stage_position()
        pose = {
            "x": float(position.x),
            "y": float(position.y),
            "mag": float(microscope.get_stem_magnification()),
            "defocus": _roi_read_defocus(microscope),
            "beam_shift": _roi_read_beam_shift(microscope),
            "dwell": float(state.scan_dwell),
            "shape": tuple(int(n) for n in state.scan_shape),
            "offset": tuple(float(v) for v in offset),
        }
        if study["fine_nulled"][i] and pose["beam_shift"] is None:
            raise _RoiAlignRefused(
                f"roi {i + 1} was fine-centred with the beam shift and the "
                "shift will not read back — the acquire pass would replay a "
                "pose that is not the view you framed"
            )
        here = microscope.acquire_haadf(
            state.scan_dwell, state.scan_shape, offset
        )
    except (KeyboardInterrupt, SystemExit):
        raise
    # A failed automatic confirm degrades to awaiting, not stalled: the
    # region is handed back to the operator, who can fix the framing and
    # answer — stalling would kill the study for a fault a human can clear.
    except _RoiAlignRefused as exc:
        _roi_hand_back(view, state, str(exc))
        return "error", str(exc)
    except BaseException as exc:  # noqa: BLE001 — the study outlives one read
        _roi_hand_back(view, state, _exc_reason(exc))
        return "error", _exc_reason(exc)
    pose["reference"] = here
    frame_rows, frame_cols = (int(n) for n in here.image.shape[:2])
    state.frame = here
    view.publish_frame(
        here, title=f"attend · roi {i + 1}/{total} confirmed",
        origin="workflow",
    )
    study["poses"][i] = pose
    study["effective"][i] = {
        "scan_h": int(rows),
        "scan_w": int(cols),
        "eds_dwell_s": float(eds_dwell),
        "frame_rows": frame_rows,
        "frame_cols": frame_cols,
        "frame_pixel_size_m": float(getattr(here, "pixel_size_m", 0.0) or 0.0),
    }
    if _roi_replayable_mag(pose["mag"]):
        study["point_mag"][i] = float(pose["mag"])
        if study["answered_mag"] is None:
            study["answered_mag"] = float(pose["mag"])
    else:
        _publish_roi_error(view, state, ROI_STUDY_UNREADABLE_MAG_REASON.format(
            i=i + 1, mag=pose["mag"]
        ))
    _publish_roi(
        view, state, status="confirmed", i=i + 1, n=total,
        mag=float(pose["mag"]), mag_mode=study["mag_mode"],
        asked=bool(study["mag_asked"][i]),
    )
    confirmed = (
        f"roi {i + 1}/{total} confirmed at {float(pose['mag']) / 1000.0:g} kx"
    )
    if _roi_survey_begins(study, i):
        study["phase"] = "surveying"
        return "done", (
            f"{confirmed} — surveying the dwell at "
            f"{float(study['survey_dwell_s']):g} s/px"
        )
    study["phase"] = "advancing"
    return "done", confirmed


def _roi_survey_begins(study: dict[str, Any], i: int) -> bool:
    # Only after the first region, and only once: the survey measures the
    # signal on a real particle so the batch can be given one dwell, and a
    # second one would be re-deciding a number the operator has already locked.
    return bool(study["dwell_survey"]) and i == 0 and not study["survey_over"]


def _roi_survey_effective_dwell(study: dict[str, Any], passes: int) -> float:
    return float(passes) * float(study["survey_dwell_s"])


def _publish_roi_survey(view: CompanionView, state: "_LoopState") -> None:
    study = state.study
    if study is None:
        return
    passes = len(study["survey_runs"])
    _publish_roi(
        view,
        state,
        status="dwell_survey",
        i=int(study["i"]) + 1,
        n=int(study["n"]),
        survey_dwell_s=float(study["survey_dwell_s"]),
        passes=passes,
        # What the accumulated maps are worth now, and what one more pass
        # would make them worth: the operator is choosing between the two.
        effective_dwell_s=_roi_survey_effective_dwell(study, passes),
        next_dwell_s=_roi_survey_effective_dwell(study, passes + 1),
        # The last count that can still be locked: the accumulated dwell
        # becomes every map's dwell and is held to the map ceiling, so the
        # operator is told where accepting stops being possible.
        max_passes=survey_max_passes(float(study["survey_dwell_s"])),
        run_ids=list(study["survey_runs"]),
        ask=ROI_ASK_SURVEY_VERDICT,
        verdicts=list(SURVEY_VERDICTS),
    )


def _roi_survey_step_refusal(
    study: dict[str, Any], params: dict[str, Any]
) -> Optional[str]:
    """Why this survey command must not act, or ``None``.

    The same look-then-act rule the region steps are held to, counted in
    passes: a verdict queued behind a pass that was still mapping was formed
    on a count that no longer exists, and accepting it would lock a dwell the
    operator never saw. The centring check is the region gate itself — a park
    whose region was displaced has to be recentred before another pass maps
    wherever the stage now stands.
    """
    if not study["centred"]:
        return ROI_STUDY_STALLED_REASON
    refusal = _roi_echo_refusal(study, params)
    if refusal is not None:
        return refusal
    asked = params.get("passes")
    if asked is None:
        return SURVEY_NEEDS_PASSES_REASON
    here = len(study["survey_runs"])
    if int(asked) != here:
        return (
            f"the survey is at pass {here}, not pass {int(asked)} — "
            "look, then act"
        )
    return None


def _roi_survey_park(
    view: CompanionView,
    state: "_LoopState",
    *,
    reason: Optional[str] = None,
) -> None:
    study = state.study
    if study is None:
        return
    study["phase"] = "dwell_survey"
    if reason:
        _publish_roi_error(view, state, reason)
    _publish_roi_survey(view, state)


def _roi_survey_verdict(
    view: CompanionView, state: "_LoopState", params: dict[str, Any]
) -> tuple[str, Optional[str]]:
    """Answer a parked dwell survey: another pass, or lock the batch's dwell.

    ``accept`` locks ``passes x survey_dwell_s`` as every region's map dwell,
    region 1 included — its map is taken fresh in the acquire pass like every
    other, so each region's map is one clean pass and the survey's own passes
    stay what they are: separately archived runs at the survey dwell.
    """
    study = state.study
    if study is None:
        return "rejected", NO_ROI_STUDY_REASON
    verdict = params.get("survey_verdict")
    if verdict not in SURVEY_VERDICTS:
        return "rejected", ROI_SURVEY_NEEDS_VERDICT_REASON
    refusal = _roi_survey_step_refusal(study, params)
    if refusal is not None:
        return "rejected", refusal
    passes = len(study["survey_runs"])
    if verdict == "pass":
        study["phase"] = "surveying"
        return "done", (
            f"survey pass {passes + 1} at "
            f"{float(study['survey_dwell_s']):g} s/px"
        )
    if not passes:
        return "rejected", ROI_SURVEY_NEEDS_A_PASS_REASON
    locked = _roi_survey_effective_dwell(study, passes)
    _low, high = EDS_MAP_DWELL_RANGE
    if locked > float(high):
        return "rejected", ROI_SURVEY_DWELL_CAP_REASON.format(
            passes=passes, locked=locked, high=float(high),
            survey=float(study["survey_dwell_s"]),
            max_passes=survey_max_passes(float(study["survey_dwell_s"])),
        )
    study["locked_dwell_s"] = locked
    study["eds_dwell_s"] = locked
    for effective in study["effective"]:
        if effective is not None:
            effective["eds_dwell_s"] = locked
    _roi_survey_end(view, state, locked=locked)
    return "done", (
        f"the batch maps at {locked:g} s/px — {passes} survey "
        f"{'pass' if passes == 1 else 'passes'} of "
        f"{float(study['survey_dwell_s']):g} s/px"
    )


def _roi_survey_end(
    view: CompanionView, state: "_LoopState", *, locked: Optional[float]
) -> None:
    study = state.study
    if study is None:
        return
    study["survey_over"] = True
    _publish_roi(
        view,
        state,
        status="surveyed",
        i=int(study["i"]) + 1,
        n=int(study["n"]),
        survey_dwell_s=float(study["survey_dwell_s"]),
        passes=len(study["survey_runs"]),
        run_ids=list(study["survey_runs"]),
        eds_dwell_s=float(study["eds_dwell_s"]),
        locked=locked is not None,
    )
    study["phase"] = "advancing"


def _roi_survey_skip(
    view: CompanionView, state: "_LoopState", params: dict[str, Any]
) -> tuple[str, Optional[str]]:
    """Leave the survey without locking anything and get on with the batch.

    What is skipped here is the survey, not the region: region 1 is confirmed
    and keeps its pose, and every map — its own included — is taken at the
    dwell the wizard was fired with. Whatever passes were taken stay archived.
    """
    study = state.study
    if study is None:
        return "rejected", NO_ROI_STUDY_REASON
    refusal = _roi_echo_refusal(study, params)
    if refusal is not None:
        return "rejected", refusal
    passes = len(study["survey_runs"])
    # Region 1 was confirmed before the survey and may carry a dwell of its
    # own from that confirm. Nothing locked it, so it goes back to the wizard's
    # dwell like every other region — otherwise the batch would map region 1
    # differently from the value the surveyed message publishes.
    effective = study["effective"][int(study["i"])]
    if effective is not None:
        effective["eds_dwell_s"] = float(study["eds_dwell_s"])
    _roi_survey_end(view, state, locked=None)
    return "done", (
        f"the dwell survey ended after {passes} "
        f"{'pass' if passes == 1 else 'passes'} — the batch maps at "
        f"{float(study['eds_dwell_s']):g} s/px"
    )


def _roi_survey_pass(
    microscope: Any,
    view: CompanionView,
    *,
    caps: dict[str, bool],
    state: "_LoopState",
    sample_id: Optional[str] = None,
    data_root: Optional[str | Path] = None,
    budget: Optional[float] = None,
    t0: Optional[float] = None,
) -> None:
    """One cheap map of the first region, archived as a run of its own.

    Taken where the operator left the stage — this is the pose they just
    confirmed — so nothing is restored and nothing is aligned. A pass that
    fails parks the survey rather than the study: the operator can take
    another, accept what has already accumulated, or skip the survey.
    """
    study = state.study
    if study is None:
        return
    if sample_id is None:
        _roi_survey_park(view, state, reason=EDS_NEEDS_SAMPLE_ID_REASON)
        return
    i, total = int(study["i"]), int(study["n"])
    number = len(study["survey_runs"]) + 1
    label = f"roi_{i + 1:02d}/{total:02d} survey pass {number:02d}"
    note = label if study["note"] is None else f"{study['note']} {label}"

    from ..runs.sink import new_run_id

    run_id = new_run_id()
    _publish_roi(
        view, state, status="surveying", i=i + 1, n=total, run_id=run_id,
        passes=number, survey_dwell_s=float(study["survey_dwell_s"]),
    )
    reason: Optional[str] = None
    try:
        _roi_map_region(
            microscope, view, caps=caps, state=state, i=i,
            eds_dwell=float(study["survey_dwell_s"]), note=note,
            run_id=run_id, sample_id=sample_id, data_root=data_root,
            budget=budget, t0=t0,
        )
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as exc:  # noqa: BLE001 — the survey is retryable
        reason = _exc_reason(exc)
    else:
        study["survey_runs"].append(run_id)
    # The live view comes back the way the setup pass leaves it, on both
    # paths: a failed pass parks the operator in front of the same decision as
    # a good one, and deciding it with a dead screen is deciding it blind.
    try:
        _set_live(microscope, {"on": True}, caps=caps, state=state)
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as exc:  # noqa: BLE001 — the verdict still stands
        log.warning(
            "companion could not resume the live view after a survey pass "
            "(%s)", _exc_reason(exc),
        )
    _roi_survey_park(view, state, reason=reason)


def _roi_read_defocus(microscope: Any) -> Optional[float]:
    reader = getattr(microscope, "get_defocus", None)
    if not callable(reader):
        return None
    try:
        value = float(reader())
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:  # noqa: BLE001 — an unreadable focus is not a failed pose
        log.warning("companion could not read the defocus for an roi pose")
        return None
    return value if math.isfinite(value) else None


def _roi_read_beam_shift(microscope: Any) -> Optional[tuple[float, float]]:
    reader = getattr(microscope, "get_beam_shift", None)
    if not callable(reader):
        return None
    try:
        value = reader()
        shift = (float(value["X"]), float(value["Y"]))
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:  # noqa: BLE001 — an unreadable shift is not a failed pose
        log.warning("companion could not read the beam shift for an roi pose")
        return None
    if not all(math.isfinite(v) for v in shift):
        return None
    return shift


def _roi_study_skip_on_request(
    microscope: Any,
    view: CompanionView,
    params: dict[str, Any],
    *,
    offset: tuple[float, float],
    caps: dict[str, bool],
    state: "_LoopState",
    sample_id: Optional[str] = None,
    data_root: Optional[str | Path] = None,
) -> tuple[str, Optional[str]]:
    """Leave this region unmapped and move on.

    In the setup pass that means centring on the next region; in a stalled
    acquire pass it drops the failing region's map and resumes the automated
    run where it left off. Either way the manifest records the skip.
    """
    study = state.study
    if study is None:
        return "rejected", NO_ROI_STUDY_REASON
    if study["phase"] == "dwell_survey":
        return _roi_survey_skip(view, state, params)
    if study["phase"] == "surveying":
        return "rejected", ROI_SURVEY_RUNNING_REASON
    refusal = _roi_step_refusal(study, params, allow_stalled=True)
    if refusal is not None:
        return "rejected", refusal
    i, total = int(study["i"]), int(study["n"])
    study["skipped"][i] = True
    study["centred"] = False
    if study["phase"] == "stalled_acquire":
        _roi_drop_reference(study, i)
        study["acq_step"] = "restoring"
        study["phase"] = "acquiring"
        return "done", f"roi {i + 1}/{total} left unmapped"
    study["phase"] = "advancing"
    return "done", f"roi {i + 1}/{total} skipped"


def _roi_study_pump(
    microscope: Any,
    view: CompanionView,
    *,
    offset: tuple[float, float],
    caps: dict[str, bool],
    state: "_LoopState",
    sample_id: Optional[str] = None,
    data_root: Optional[str | Path] = None,
    budget: Optional[float] = None,
    t0: Optional[float] = None,
) -> None:
    """Advance the study by exactly one step per relay pass.

    Runs after every queued row has been dispatched, and does one thing per
    call — the next centring, one pose restore, or one map. The granularity
    is the point: an ``abort_workflow`` queued behind any of these lands
    before the next stage move or acquisition, which is the only abort a
    non-interruptible map allows.
    """
    study = state.study
    if study is None:
        return
    sample_id = _session_sample_id({}, state, sample_id)
    if study["phase"] == "acquiring":
        _roi_acquire_step(
            microscope, view, caps=caps, state=state, sample_id=sample_id,
            data_root=data_root, budget=budget, t0=t0,
        )
        return
    if study["phase"] == "surveying":
        _roi_survey_pass(
            microscope, view, caps=caps, state=state, sample_id=sample_id,
            data_root=data_root, budget=budget, t0=t0,
        )
        return
    if study["phase"] == "confirming":
        status, reason = _roi_study_continue_on_request(
            microscope, view, {}, dwell=state.scan_dwell,
            shape=state.scan_shape, offset=offset, caps=caps, state=state,
            sample_id=sample_id, data_root=data_root, budget=budget, t0=t0,
            auto=True,
        )
        if status != "done" and study["phase"] == "confirming":
            _roi_hand_back(view, state, reason)
        return
    if study["phase"] != "advancing":
        return
    study["i"] = int(study["i"]) + 1
    if study["i"] >= int(study["n"]):
        _roi_acquire_begin(microscope, view, caps=caps, state=state)
        return
    _roi_centre(microscope, view, offset=offset, caps=caps, state=state)


def _roi_acquire_begin(
    microscope: Any,
    view: CompanionView,
    *,
    caps: dict[str, bool],
    state: "_LoopState",
) -> None:
    """Cross from setup into the automated acquire pass.

    Rewinds to the first region, stops the live view and blanks: from here
    the microscope works unattended, and the beam belongs to the blanking
    brackets of the maps and of the alignment's verification frames alone. A blanker that refuses parks the study in
    ``stalled_acquire`` before anything moves, because the pass that follows
    restores poses with nobody watching the screen.
    """
    study = state.study
    if study is None:
        return
    study["i"] = 0
    study["acq_step"] = "restoring"
    study["phase"] = "acquiring"
    study["pass"] = "acquire"
    study["centred"] = False
    state.live = False
    state.busy = None
    _roi_blank_or_stall(microscope, view, caps=caps, state=state)


def _roi_blank_or_stall(
    microscope: Any,
    view: CompanionView,
    *,
    caps: dict[str, bool],
    state: "_LoopState",
) -> bool:
    """Blank for the acquire pass — fallibly, unlike everywhere else.

    Every acquire-pass step ends in a stage move nobody is watching, so a
    refusing blanker must stop the pass rather than be logged past. Called
    at the boundary and again at every restoring step: a failure skipped
    over once must not be able to advance into another live-beam restore.
    """
    study = state.study
    if study is None:
        return False
    try:
        _blank(microscope, caps, state)
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as exc:  # noqa: BLE001 — the study is retryable
        study["phase"] = "stalled_acquire"
        _publish_roi_error(view, state, _exc_reason(exc))
        return False
    return True


def _roi_acquire_step(
    microscope: Any,
    view: CompanionView,
    *,
    caps: dict[str, bool],
    state: "_LoopState",
    sample_id: Optional[str] = None,
    data_root: Optional[str | Path] = None,
    budget: Optional[float] = None,
    t0: Optional[float] = None,
) -> None:
    """One acquire-pass step: a pose restore, a map, or the finish.

    ``restoring`` is published before any mag or stage work so every failure
    in this pass lands at or after a ``restoring`` on the wire — that is how
    the browser tells an acquire-pass error from a setup one. A failure parks
    the study in ``stalled_acquire``, where skip drops just this region's map
    and abort archives what exists; skipped and unconfirmed regions emit
    nothing at all.
    """
    study = state.study
    if study is None:
        return
    i, total = int(study["i"]), int(study["n"])
    if i >= total:
        _roi_study_finish(
            microscope, view, state=state, sample_id=sample_id,
            data_root=data_root, reason="roi study complete", aborted=False,
        )
        return
    if study["skipped"][i] or study["poses"][i] is None:
        _roi_drop_reference(study, i)
        study["i"] = i + 1
        study["acq_step"] = "restoring"
        return
    if study["acq_step"] == "restoring":
        _publish_roi(view, state, status="restoring", i=i + 1, n=total)
        if not _roi_blank_or_stall(
            microscope, view, caps=caps, state=state
        ):
            return
        try:
            _roi_restore_pose(
                microscope, study, i, caps=caps, state=state
            )
        except (KeyboardInterrupt, SystemExit):
            raise
        except _RoiAlignRefused as exc:
            study["phase"] = "stalled_acquire"
            _publish_roi_error(view, state, str(exc))
            return
        except BaseException as exc:  # noqa: BLE001 — the study is retryable
            study["phase"] = "stalled_acquire"
            _publish_roi_error(view, state, _exc_reason(exc))
            return
        study["acq_step"] = "mapping"
        return
    _roi_acquire_map(
        microscope, view, caps=caps, state=state, sample_id=sample_id,
        data_root=data_root, budget=budget, t0=t0,
    )


def _roi_restore_pose(
    microscope: Any,
    study: dict[str, Any],
    i: int,
    *,
    caps: dict[str, bool],
    state: "_LoopState",
) -> None:
    """Mag out, move, mag in — in that order, as the operator would.

    The move happens at the reference magnification so a landing error is a
    fraction of a wide field rather than a whole narrow one; the same
    survey-derived delta cap that guards centring guards this move. The mag
    readback after mag-in is recorded beside the pose as what the scope
    landed on, never over it, because TFS snaps to its discrete series and a
    retry must still target the magnification the operator confirmed;
    defocus is restored at the magnification it was recorded at, then the
    confirmed beam shift, and last the cross-correlation onto the confirmed
    view that turns a hysteretic stage landing into the framed field.
    """
    pose = study["poses"][i]
    _roi_mag_out(microscope, study)
    current = microscope.get_stage_position()
    dx = float(pose["x"]) - float(current.x)
    dy = float(pose["y"]) - float(current.y)
    refusal = _roi_delta_refusal(dx, dy, _roi_move_limit_m(study["survey"]))
    if refusal is not None:
        raise _RoiMoveRefused(refusal)
    microscope.move_stage_by(dx=dx, dy=dy)
    microscope.set_stem_magnification(float(pose["mag"]))
    effective = study["effective"][i]
    if effective is not None:
        effective["restored_mag"] = float(microscope.get_stem_magnification())
    _roi_restore_defocus(microscope, pose)
    _roi_restore_beam_shift(microscope, pose, study["effective"][i])
    _roi_align_to_reference(
        microscope, study, i, caps=caps, state=state
    )


def _roi_apply_beam_shift(
    microscope: Any, wanted: Optional[tuple[float, float]]
) -> bool:
    if wanted is None:
        return False
    setter = getattr(microscope, "set_beam_shift", None)
    if callable(setter):
        setter(float(wanted[0]), float(wanted[1]))
        return True
    reader = getattr(microscope, "get_beam_shift", None)
    adder = getattr(microscope, "add_beam_shift", None)
    if not callable(reader) or not callable(adder):
        return False
    now = reader()
    adder(
        float(wanted[0]) - float(now["X"]),
        float(wanted[1]) - float(now["Y"]),
    )
    return True


def _roi_restore_baseline_beam_shift(
    microscope: Any, study: dict[str, Any]
) -> None:
    try:
        _roi_apply_beam_shift(microscope, study.get("beam_shift_baseline"))
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:  # noqa: BLE001 — the study is ending either way
        log.warning(
            "companion could not put the beam shift back where the roi study "
            "found it"
        )


def _roi_restore_beam_shift(
    microscope: Any,
    pose: dict[str, Any],
    effective: Optional[dict[str, Any]],
) -> None:
    # A replay is verified, never assumed: the map is about to be taken
    # through whatever shift the optics actually carry, and a deflector that
    # silently clamped or refused is indistinguishable from success without
    # the readback.
    wanted = pose.get("beam_shift")
    if not _roi_apply_beam_shift(microscope, wanted):
        return
    if not callable(getattr(microscope, "get_beam_shift", None)):
        return
    got = _roi_read_beam_shift(microscope)
    if got is None:
        _roi_align_status(effective, "refused")
        raise _RoiAlignRefused(
            "the beam shift was replayed onto the confirmed pose and will "
            "not read back — nothing says the optics carry the shift the "
            "map would be taken at"
        )
    for axis, want, have in (
        ("x", float(wanted[0]), got[0]), ("y", float(wanted[1]), got[1]),
    ):
        tolerance = (
            ROI_BEAM_SHIFT_REPLAY_ATOL
            + ROI_BEAM_SHIFT_REPLAY_RTOL * abs(want)
        )
        if abs(have - want) > tolerance:
            _roi_align_status(effective, "refused")
            raise _RoiAlignRefused(
                f"the beam shift replayed to {have:g} in {axis} where the "
                f"pose was confirmed at {want:g} — the map would be taken "
                "through optics that are not the ones that framed the region"
            )


def _roi_acquire_bracketed(
    microscope: Any,
    caps: dict[str, bool],
    state: "_LoopState",
    dwell: float,
    shape: tuple[int, int],
    offset: tuple[float, float],
) -> Any:
    """Unblank, acquire one verification frame, re-blank — on every path.

    The acquire pass keeps the beam blanked between maps; a frame taken
    through a closed blanker is dark, and a dark frame can correlate as
    "no displacement" — a false verification. The bracket re-blanks on
    failure too, so the map after it always starts from the known state.
    """
    if caps.get("beam_blank") and state.blanked:
        microscope.set_beam_blanked(False)
        state.blanked = False
    try:
        frame = microscope.acquire_haadf(dwell, shape, offset)
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException:
        _blank_quietly(microscope, caps, state)
        raise
    _blank(microscope, caps, state)
    return frame


def _roi_align_to_reference(
    microscope: Any,
    study: dict[str, Any],
    i: int,
    *,
    caps: dict[str, bool],
    state: "_LoopState",
) -> None:
    """Null the restore residual against the operator's confirmed view.

    Measure, correct, measure: only the terminal measurement decides —
    ``converged`` at two pixels, ``exhausted`` maps anyway under the warn
    threshold, anything worse parks. A correction that *grows* the residual
    parks immediately: non-contraction is the one visible symptom of a
    calibration measured in a different optical state, and nobody is
    watching to catch it any other way.
    """
    pose = study["poses"][i]
    calibration = study.get("calibration")
    reference = None if pose is None else pose.get("reference")
    effective = study["effective"][i]
    if calibration is None or reference is None:
        _roi_align_status(effective, "skipped")
        return
    from ..workflows.beam_shift import null_residual

    dwell = float(pose.get("dwell", 0.0))
    shape = tuple(int(n) for n in pose["shape"])
    offset = tuple(float(v) for v in pose.get("offset", (0.0, 0.0)))
    before: Optional[tuple[float, float]] = None
    previous: Optional[float] = None
    frames = 0
    for correction in range(ROI_ALIGN_ITERS + 1):
        try:
            frame = _roi_acquire_bracketed(
                microscope, caps, state, dwell, shape, offset
            )
            frames += 1
            dx, dy = _roi_measure_shift_m(reference, frame)
        except (KeyboardInterrupt, SystemExit):
            raise
        except _RoiAlignRefused:
            _roi_record_frames(effective, frames)
            _roi_align_status(effective, "refused")
            raise
        except BaseException as exc:  # noqa: BLE001 — reported as a park
            _roi_record_frames(effective, frames)
            _roi_align_status(effective, "refused")
            raise _RoiAlignRefused(
                f"roi {i + 1} could not be correlated against the view it was "
                f"confirmed at ({_exc_reason(exc)}) — the map would have been "
                "taken on an unverified field"
            ) from exc
        if before is None:
            before = (dx, dy)
        _roi_record_residuals(effective, before, (dx, dy), correction, frames)
        residual = float(math.hypot(dx, dy))
        rows, cols = (int(n) for n in frame.image.shape[:2])
        pixel = float(frame.pixel_size_m)
        if (
            residual > ROI_BEAM_SHIFT_WARN_M
            or abs(dx) > 0.5 * cols * pixel
            or abs(dy) > 0.5 * rows * pixel
        ):
            _roi_align_status(effective, "refused")
            raise _RoiAlignRefused(
                f"roi {i + 1} sits {residual * 1e9:.0f} nm "
                f"({dx * 1e9:+.0f}, {dy * 1e9:+.0f}) from the view it was "
                f"confirmed at, past the {ROI_BEAM_SHIFT_WARN_M * 1e9:.0f} nm "
                "the beam shift can carry — the stage, not the beam, is what "
                "is wrong"
            )
        if residual <= ROI_ALIGN_TOL_PX * pixel:
            _roi_align_status(effective, "converged")
            return
        if previous is not None and residual > previous:
            _roi_align_status(effective, "refused")
            raise _RoiAlignRefused(
                f"roi {i + 1}'s beam shift grew the residual from "
                f"{previous * 1e9:.0f} nm to {residual * 1e9:.0f} nm instead "
                "of nulling it — the calibration does not describe the optics "
                "this pose was confirmed at"
            )
        if correction >= ROI_ALIGN_ITERS:
            _roi_align_status(effective, "exhausted")
            return
        previous = residual
        try:
            null_residual(microscope, calibration, dx, dy)
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:  # noqa: BLE001 — reported as a park
            _roi_align_status(effective, "refused")
            raise _RoiAlignRefused(
                f"roi {i + 1}'s beam shift could not be corrected "
                f"({_exc_reason(exc)}) — the map would have been taken on an "
                "unverified field"
            ) from exc


def _roi_align_status(
    effective: Optional[dict[str, Any]], status: str
) -> None:
    if effective is None:
        return
    effective["align_status"] = status
    effective["aligned"] = status == "converged"


def _roi_record_frames(
    effective: Optional[dict[str, Any]], frames: int
) -> None:
    if effective is None:
        return
    effective["align_frames"] = int(frames)


def _roi_record_residuals(
    effective: Optional[dict[str, Any]],
    before: tuple[float, float],
    after: tuple[float, float],
    corrections: int,
    frames: int,
) -> None:
    if effective is None:
        return
    effective["residual_before_m"] = (float(before[0]), float(before[1]))
    effective["residual_after_m"] = (float(after[0]), float(after[1]))
    effective["align_iters"] = int(corrections)
    effective["align_frames"] = int(frames)


def _roi_restore_defocus(microscope: Any, pose: dict[str, Any]) -> None:
    wanted = pose.get("defocus")
    if wanted is None:
        return
    changer = getattr(microscope, "change_defocus", None)
    if not callable(changer):
        return
    now = _roi_read_defocus(microscope)
    if now is None:
        return
    changer(float(wanted) - float(now))


def _roi_acquire_map(
    microscope: Any,
    view: CompanionView,
    *,
    caps: dict[str, bool],
    state: "_LoopState",
    sample_id: Optional[str] = None,
    data_root: Optional[str | Path] = None,
    budget: Optional[float] = None,
    t0: Optional[float] = None,
) -> None:
    study = state.study
    if study is None:
        return
    if sample_id is None:
        study["phase"] = "stalled_acquire"
        _publish_roi_error(view, state, EDS_NEEDS_SAMPLE_ID_REASON)
        return
    i, total = int(study["i"]), int(study["n"])
    label = f"roi_{i + 1:02d}/{total:02d}"
    note = label if study["note"] is None else f"{study['note']} {label}"
    effective = study["effective"][i] or {}

    from ..runs.sink import new_run_id

    run_id = new_run_id()
    _publish_roi(view, state, status="mapping", i=i + 1, n=total, run_id=run_id)
    try:
        _roi_map_region(
            microscope, view, caps=caps, state=state, i=i,
            eds_dwell=float(effective.get("eds_dwell_s", study["eds_dwell_s"])),
            note=note, run_id=run_id, sample_id=sample_id,
            data_root=data_root, budget=budget, t0=t0,
        )
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as exc:  # noqa: BLE001 — the study is retryable
        study["phase"] = "stalled_acquire"
        _publish_roi_error(view, state, _exc_reason(exc))
        return
    study["run_ids"][i] = run_id
    _roi_drop_reference(study, i)
    _publish_roi(view, state, status="mapped", i=i + 1, n=total, run_id=run_id)
    study["i"] = i + 1
    study["acq_step"] = "restoring"


def _roi_map_region(
    microscope: Any,
    view: CompanionView,
    *,
    caps: dict[str, bool],
    state: "_LoopState",
    i: int,
    eds_dwell: float,
    note: str,
    run_id: str,
    sample_id: str,
    data_root: Optional[str | Path] = None,
    budget: Optional[float] = None,
    t0: Optional[float] = None,
) -> None:
    """Map region ``i`` where the stage already stands, at ``eds_dwell``.

    The one place the study turns a confirmed region into a map run — the
    acquire pass's unattended map and the dwell survey's cheap passes are the
    same acquisition at different dwells, and a survey pass that measured
    something the batch maps cannot reproduce would be a survey of nothing.
    Raises what the acquisition raises; the caller decides where that parks.
    """
    study = state.study
    if study is None:
        return
    effective = study["effective"][i] or {}
    rows = int(effective.get("scan_h", study["scan_h"]))
    cols = int(effective.get("scan_w", study["scan_w"]))
    frame_rows = int(effective.get("frame_rows", 0)) or int(
        study["survey"].image.shape[0]
    )
    frame_cols = int(effective.get("frame_cols", 0)) or int(
        study["survey"].image.shape[1]
    )
    pose = study["poses"][i]
    # The reference the region was aligned onto minutes ago, reused as the
    # map's own: it is the view the operator confirmed, and it is still alive
    # here because _roi_drop_reference runs after the map, not before it.
    reference = None if pose is None else pose.get("reference")
    drift_correct = bool(study.get("drift_correct")) and reference is not None
    state.live = False
    state.busy = None
    _declare_busy(
        view,
        "roi_study_map",
        _expected_seconds(
            "eds_map",
            {"scan_w": cols, "scan_h": rows, "eds_dwell_s": eds_dwell},
        ),
    )
    try:
        _acquire_eds_map(
            microscope, view, dwell=state.scan_dwell, shape=state.scan_shape,
            caps=caps, state=state, rows=rows, cols=cols, eds_dwell=eds_dwell,
            note=note, map_offset_m=(0.0, 0.0),
            corners=(0.0, 0.0, float(frame_cols - 1), float(frame_rows - 1)),
            run_id=run_id, sample_id=sample_id, data_root=data_root,
            budget=budget, t0=t0, drift_correct=drift_correct,
            band_rows=study.get("band_rows"),
            calibration=study.get("calibration"),
            offset=tuple(
                float(v) for v in (pose or {}).get("offset", (0.0, 0.0))
            ),
            reference=reference,
            align_dwell=None if pose is None else float(pose.get("dwell", 0.0)),
            align_shape=None if pose is None else tuple(
                int(n) for n in pose["shape"]
            ),
            # Driven by the study pump, not by one click: no command owns it.
            origin="workflow",
        )
    finally:
        _clear_busy(view)


def _roi_drop_reference(study: dict[str, Any], i: int) -> None:
    pose = study["poses"][i]
    if pose is not None:
        pose["reference"] = None


def _roi_study_abort(
    microscope: Any,
    view: CompanionView,
    *,
    state: "_LoopState",
    sample_id: Optional[str] = None,
    data_root: Optional[str | Path] = None,
) -> tuple[str, Optional[str]]:
    study = state.study
    if study is None:
        return "rejected", NO_WORKFLOW_REASON
    sample_id = _session_sample_id({}, state, sample_id)
    total = int(study["n"])
    i = min(int(study["i"]), total - 1)
    if study["phase"] == "finalizing":
        return _roi_study_finish(
            microscope, view, state=state, sample_id=sample_id,
            data_root=data_root, reason="roi study finished",
            aborted=bool(study["aborted"]),
        )
    return _roi_study_finish(
        microscope, view, state=state, sample_id=sample_id,
        data_root=data_root, reason=f"roi study aborted at roi {i + 1}/{total}",
        aborted=True,
    )


def _abort_study_quietly(
    microscope: Any,
    view: CompanionView,
    *,
    state: "_LoopState",
    sample_id: Optional[str] = None,
    data_root: Optional[str | Path] = None,
) -> None:
    try:
        _roi_study_abort(
            microscope, view, state=state, sample_id=sample_id,
            data_root=data_root,
        )
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:  # noqa: BLE001 — the loop is ending either way
        log.warning("companion could not archive the roi study it aborted")


def _roi_records(study: dict[str, Any]) -> list[Any]:
    from ..experiments.roi_study import RoiRecord

    survey = study["survey"]
    survey_rows, survey_cols = (int(n) for n in survey.image.shape[:2])
    survey_pixel_size = float(getattr(survey, "pixel_size_m", 0.0) or 0.0)
    records = []
    for index in range(int(study["n"])):
        effective = study["effective"][index] or {}
        pose = study["poses"][index]
        records.append(
            RoiRecord(
                roi_index=index + 1,
                stage_confirmed_m=(
                    None if pose is None
                    else (float(pose["x"]), float(pose["y"]))
                ),
                confirmed_mag=None if pose is None else float(pose["mag"]),
                requested_mag=_optional_float(study["requested_mag"][index]),
                remembered_mag=_optional_float(study["point_mag"][index]),
                mag_asked=bool(study["mag_asked"][index]),
                confirmed_defocus_m=None if pose is None else pose["defocus"],
                confirmed_beam_shift=(
                    None if pose is None else pose.get("beam_shift")
                ),
                restored_mag=effective.get("restored_mag"),
                residual_before_m=effective.get("residual_before_m"),
                residual_after_m=effective.get("residual_after_m"),
                aligned=bool(effective.get("aligned", False)),
                align_iters=int(effective.get("align_iters", 0)),
                align_frames=int(effective.get("align_frames", 0)),
                align_status=str(effective.get("align_status", "skipped")),
                pixel_position=(study["x_px"][index], study["y_px"][index]),
                stage_target_m=study["targets"][index],
                run_id=study["run_ids"][index],
                skipped=bool(study["skipped"][index]),
                scan_shape=(
                    int(effective.get("scan_h", study["scan_h"])),
                    int(effective.get("scan_w", study["scan_w"])),
                ),
                eds_dwell_s=float(
                    effective.get("eds_dwell_s", study["eds_dwell_s"])
                ),
                frame_shape=(
                    int(effective.get("frame_rows", survey_rows)),
                    int(effective.get("frame_cols", survey_cols)),
                ),
                frame_pixel_size_m=float(
                    effective.get("frame_pixel_size_m", survey_pixel_size)
                ),
            )
        )
    return records


def _roi_calibration_record(calibration: Any) -> Optional[dict[str, float]]:
    if calibration is None:
        return None
    record: dict[str, float] = {}
    matrix = np.asarray(
        getattr(calibration, "matrix_m_per_unit", ()), dtype=float
    )
    if matrix.shape == (2, 2):
        record.update({
            "calib_m_xx": float(matrix[0, 0]),
            "calib_m_xy": float(matrix[0, 1]),
            "calib_m_yx": float(matrix[1, 0]),
            "calib_m_yy": float(matrix[1, 1]),
        })
    for name in ("x_step", "y_step"):
        value = getattr(calibration, name, None)
        if value is not None:
            record[f"calib_{name}"] = float(value)
    origin = getattr(calibration, "origin", None)
    if origin is not None:
        record["calib_origin_x"] = float(origin[0])
        record["calib_origin_y"] = float(origin[1])
    for name in ("x_response_m", "y_response_m"):
        value = getattr(calibration, name, None)
        if value is not None:
            record[f"calib_{name}_x"] = float(value[0])
            record[f"calib_{name}_y"] = float(value[1])
    return record or None


def _roi_study_finish(
    microscope: Any,
    view: CompanionView,
    *,
    state: "_LoopState",
    sample_id: Optional[str],
    data_root: Optional[str | Path],
    reason: str,
    aborted: bool,
) -> tuple[str, Optional[str]]:
    study = state.study
    if study is None:
        return "done", reason
    study["phase"] = "finalizing"
    study["aborted"] = bool(study["aborted"]) or bool(aborted)
    aborted = bool(study["aborted"])
    total = int(study["n"])
    for index in range(total):
        _roi_drop_reference(study, index)
    _roi_restore_baseline_beam_shift(microscope, study)
    manifest_run_id: Optional[str] = None
    if sample_id is not None:
        from ..experiments.roi_study import archive_roi_study
        from ..runs.sink import new_run_id

        try:
            manifest = archive_roi_study(
                microscope,
                sample_id=sample_id,
                survey=study["survey"],
                rois=_roi_records(study),
                note=study["note"],
                scan_shape=(int(study["scan_h"]), int(study["scan_w"])),
                eds_dwell=float(study["eds_dwell_s"]),
                reference_mag=study.get("reference_mag"),
                mag_mode=str(study["mag_mode"]),
                beam_calibrated=study.get("calibration") is not None,
                beam_calibration=_roi_calibration_record(
                    study.get("calibration")
                ),
                survey_dwell_s=(
                    None if not study["dwell_survey"]
                    else _optional_float(study["survey_dwell_s"])
                ),
                survey_run_ids=list(study["survey_runs"]),
                locked_dwell_s=_optional_float(study["locked_dwell_s"]),
                aborted=aborted,
                data_root=data_root,
                run_id=new_run_id(),
            )
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:  # noqa: BLE001 — the study is not lost
            _publish_roi_error(view, state, _exc_reason(exc))
            return "error", (
                f"{reason} — the study manifest was not archived "
                f"({_exc_reason(exc)}); the study is held, abort_workflow "
                "retries it"
            )
        manifest_run_id = manifest.run_id
    study_id = study["id"]
    study_pass = study["pass"]
    index = min(int(study["i"]), total - 1)
    skipped = sum(1 for flag in study["skipped"] if flag)
    run_ids = list(study["run_ids"])
    # Absent unless a survey was asked for, so a study without one publishes
    # exactly the message it always did.
    survey_fields: dict[str, Any] = {} if not study["dwell_survey"] else {
        "survey_run_ids": list(study["survey_runs"]),
        "survey_dwell_s": _optional_float(study["survey_dwell_s"]),
        "eds_dwell_s": float(study["eds_dwell_s"]),
        "locked_dwell_s": _optional_float(study["locked_dwell_s"]),
    }
    state.study = None
    if aborted:
        view.publish_state(
            "roi_study", study=study_id, status="aborted", i=index + 1,
            n=total, **{"pass": study_pass},
        )
    else:
        view.publish_state(
            "roi_study",
            study=study_id,
            status="done",
            n=total,
            run_ids=run_ids,
            skipped=skipped,
            **{"pass": study_pass},
            **survey_fields,
        )
    if manifest_run_id is None:
        return "done", reason
    return "done", f"{reason} — study archived as run {manifest_run_id}"


def _exc_reason(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def _publish_roi_error(
    view: CompanionView, state: "_LoopState", reason: str
) -> None:
    study = state.study
    if study is None:
        return
    _publish_roi(
        view,
        state,
        status="error",
        i=min(int(study["i"]), int(study["n"]) - 1) + 1,
        n=int(study["n"]),
        reason=reason,
    )


def _tilt_series_on_request(
    microscope: Any,
    view: CompanionView,
    link: KernelRelay,
    params: dict[str, Any],
    *,
    dwell: float,
    shape: tuple[int, int],
    offset: tuple[float, float],
    caps: dict[str, bool],
    state: "_LoopState",
    sample_id: Optional[str] = None,
    data_root: Optional[str | Path] = None,
    calibration: Any = None,
) -> tuple[str, Optional[str]]:
    """One tracked tilt series, archived as a run; blocks the loop throughout.

    Absolute degrees off the wire become the experiment's delta-radian steps,
    anchored on a stage read so the series starts at ``alpha_start_deg``
    rather than wherever the stage sat. ``live=view`` streams every tilt's
    frame with the experiment's own "track i/n" titles; the between-tilt
    relay poll inside ``should_stop`` is the entire abort mechanism — an
    ``abort_workflow`` row stops at the next step boundary and anything else
    polled mid-run is rejected with the running reason.
    """
    if sample_id is None:
        return "rejected", TILT_SERIES_NEEDS_SAMPLE_ID_REASON
    alphas_deg = tilt_alphas_deg(params)
    total = len(alphas_deg)
    model = None
    if bool(params.get("use_teach")):
        model, refusal = _teach_model_for(state, view, alphas_deg)
        if refusal is not None:
            return "rejected", refusal
    state.live = False
    state.busy = None
    dwell_us = params.get("dwell_us")
    seconds = dwell if dwell_us is None else float(dwell_us) * 1e-6
    af_dwell_us = params.get("af_dwell_us")
    af_seconds = None if af_dwell_us is None else float(af_dwell_us) * 1e-6
    autofocus = params.get("autofocus")
    autofocus = True if autofocus is None else bool(autofocus)
    note = params.get("note")
    note = note if isinstance(note, str) and note.strip() else None

    start = microscope.get_stage_position()
    step_rad = (
        float(np.deg2rad(alphas_deg[1] - alphas_deg[0])) if total > 1 else 0.0
    )
    first_rad = float(np.deg2rad(alphas_deg[0]) - float(start.alpha))
    tilt_steps_rad = [first_rad] + [step_rad] * (total - 1)

    from ..runs.sink import new_run_id

    run_id = new_run_id()
    progress = {"done": 0}

    def on_tilt(completed: int, alpha_rad: float) -> None:
        progress["done"] = int(completed)
        view.publish_state(
            "tilt_series",
            status="running",
            i=int(completed),
            n=total,
            alpha_deg=float(np.rad2deg(alpha_rad)),
            run_id=run_id,
        )

    def should_stop() -> bool:
        # A displaced relay can neither receive a real abort nor honestly
        # refuse other rows — letting the series finish and archive beats
        # killing an hour of dose on a relay handover.
        if getattr(link, "displaced", False):
            return False
        try:
            rows = link.poll(0.0)
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception:  # noqa: BLE001 — an injected relay may be anything
            return False
        stop = False
        for row in rows:
            if not isinstance(row, dict) or not row.get("id"):
                continue
            if row.get("kind") == "abort_workflow":
                _report(
                    link, row, "done",
                    f"tilt series aborted at tilt {progress['done']}/{total}",
                )
                stop = True
            else:
                _report(link, row, "rejected", WORKFLOW_RUNNING_REASON)
        return stop

    view.publish_state(
        "tilt_series",
        status="running",
        i=0,
        n=total,
        alpha_deg=float(alphas_deg[0]),
        run_id=run_id,
    )
    try:
        from ..experiments.tomography import run_tracked_tilt_series

        # The experiment streams its tilts through the ``live=`` duck type and
        # knows nothing about commands; the provenance is stamped from out
        # here so those frames are not mistaken for a commanded acquire.
        with view.publishing_as("workflow"):
            result = run_tracked_tilt_series(
                microscope,
                sample_id=sample_id,
                note=note,
                tilt_steps_rad=tilt_steps_rad,
                dwell=seconds,
                shape=shape,
                offset=offset,
                use_live_scan=False,
                calibration=calibration,
                model=model,
                stage_feedforward=model is not None,
                align_dwell=af_seconds,
                autofocus=autofocus,
                af_dwell=af_seconds,
                data_root=data_root,
                run_id=run_id,
                live=view,
                should_stop=should_stop,
                on_tilt=on_tilt,
            )
    except (KeyboardInterrupt, SystemExit):
        raise
    # Deliberately broad: _require refuses with TypeError and that refusal
    # must reach the browser verbatim — accepting that a genuine TypeError
    # bug inside the experiment would be mislabelled as a rejection.
    except TypeError as exc:
        view.publish_state(
            "tilt_series", status="error", run_id=run_id,
            i=progress["done"], n=total,
        )
        return "rejected", str(exc)
    except BaseException:
        view.publish_state(
            "tilt_series", status="error", run_id=run_id,
            i=progress["done"], n=total,
        )
        _blank_quietly(microscope, caps, state)
        raise
    _blank(microscope, caps, state)
    frames = len(result.acquisitions)
    view.publish_state(
        "tilt_series",
        status="aborted" if result.aborted else "done",
        run_id=run_id,
        i=frames,
        n=total,
    )
    if result.aborted:
        return "done", (
            f"aborted at tilt {frames}/{total} — archived as run {run_id}"
        )
    return "done", f"archived as run {run_id}"


def _tilt_direction(alphas_deg: list[float]) -> str:
    return "up" if alphas_deg[-1] >= alphas_deg[0] else "down"


def _mag_kx(view: Any) -> Optional[float]:
    try:
        mag = getattr(view, "mag_kx", None)
        return None if mag is None else float(mag)
    except (TypeError, ValueError):
        return None


def _teach_model_for(
    state: "_LoopState", view: Any, alphas_deg: list[float]
) -> tuple[Any, Optional[str]]:
    """The retained teach model, or the reason a taught series must refuse.

    Three gates, all cheap and all before anything moves: a model must exist,
    the requested sweep must run in the taught direction (the hysteresis a
    teach pass measures is one-directional), and the magnification must be
    within 10% of the taught one (the anchors' pixel scale is meaningless at
    a different mag). Refusing here costs a sentence; refusing mid-series
    costs a sample.
    """
    teach = state.teach
    if teach is None:
        return None, NO_TEACH_MODEL_REASON
    direction = _tilt_direction(alphas_deg)
    if direction != teach["direction"]:
        return None, (
            f"the teach pass ran {teach['direction']}wards and this series runs "
            f"{direction}wards — the stage hysteresis a teach pass measures is "
            "direction-specific, so re-teach in the acquisition direction"
        )
    taught_mag = teach.get("mag_kx")
    mag_now = _mag_kx(view)
    if taught_mag is not None and mag_now is not None and taught_mag > 0.0:
        if abs(mag_now - taught_mag) > TEACH_MAG_TOLERANCE * taught_mag:
            return None, (
                f"the teach pass was taught at {taught_mag:g} kx and the scope "
                f"is at {mag_now:g} kx — the taught positions no longer "
                "describe this field of view, so re-teach at this "
                "magnification"
            )
    return teach["model"], None


def _teach_review_row(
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
    sample_id: Optional[str],
    data_root: Optional[str | Path],
    run_id: str,
    index: int,
    total: int,
) -> Optional[tuple]:
    """Judge one relayed row against the anchor currently under review.

    Returns the verdict tuple for ``run_teach_pass`` when the row is a valid
    ``teach_review`` for *this* anchor, and ``None`` when the row was something
    else — already executed (a drive command), already refused, or simply not
    an answer — so the caller keeps waiting. Every check lives here on
    purpose: a bad verdict must be a refusal the operator can correct, never
    an exception that ends the pass.
    """
    kind = row.get("kind")
    params = row.get("params")
    if not isinstance(params, dict):
        params = {}
    if kind == "abort_workflow":
        _report(link, row, "done", f"teach pass aborted at anchor {index}/{total}")
        return ("abort",)
    if kind == "teach_review":
        bad = validate_params("teach_review", params)
        if bad is not None:
            _report(link, row, "rejected", f"invalid parameters — {bad}")
            return None
        asked_run = params.get("run_id")
        if asked_run is not None and str(asked_run) != run_id:
            _report(link, row, "rejected", (
                f"that verdict answers run {asked_run} — this pass is run "
                f"{run_id}"
            ))
            return None
        asked = int(params["i"])
        if asked != index:
            _report(link, row, "rejected", (
                f"the pass is on anchor {index}/{total}, not anchor "
                f"{asked} — look, then act"
            ))
            return None
        verdict = str(params["verdict"])
        if verdict in ("nudge", "refocus") and not isinstance(
            microscope, FocusControl
        ):
            _report(link, row, "rejected", TEACH_REVIEW_NO_FOCUS_REASON)
            return None
        if verdict == "nudge":
            delta = float(params["delta_m"])
            _report(link, row, "done", (
                f"verdict accepted — nudging anchor {index}/{total} by "
                f"{delta * 1e9:+.0f} nm"
            ))
            return ("nudge", delta)
        _report(
            link, row, "done",
            TEACH_VERDICT_DONE[verdict].format(i=index, n=total),
        )
        return (verdict,)
    if kind in TEACH_REVIEW_DRIVE_KINDS:
        try:
            status, reason = _dispatch(
                microscope, view, link, row, dwell=dwell, shape=shape,
                offset=offset, caps=caps, state=state, sample_id=sample_id,
                data_root=data_root,
            )
        except (KeyboardInterrupt, SystemExit):
            raise
        except InstrumentBusyError as exc:
            status, reason = "rejected", _busy_reason(exc)
        except Exception as exc:  # noqa: BLE001 — the review outlives one move
            status, reason = "error", f"{type(exc).__name__}: {exc}"
        _report(link, row, status, reason)
        return None
    if kind == "change_defocus":
        _report(link, row, "rejected", TEACH_REVIEW_DEFOCUS_REASON)
        return None
    _report(link, row, "rejected", TEACH_REVIEW_BUSY_REASON)
    return None


def _teach_pass_on_request(
    microscope: Any,
    view: CompanionView,
    link: KernelRelay,
    params: dict[str, Any],
    *,
    dwell: float,
    shape: tuple[int, int],
    offset: tuple[float, float],
    caps: dict[str, bool],
    state: "_LoopState",
    sample_id: Optional[str] = None,
    data_root: Optional[str | Path] = None,
) -> tuple[str, Optional[str]]:
    """One automated teach pass, then the model is retained for use_teach.

    Publishes ``teach`` state three times per anchor — tilt-start, settled,
    landed — because settle plus autofocus plus a frame can outlast the 15 s
    publisher timeout, and an anchor boundary is too coarse a heartbeat. An
    abort archives the partial pass but discards its model: a model missing
    the range's far end clamps there, and clamped feed-forward drives the
    stage confidently to the wrong place.

    With ``review`` on, each anchor additionally parks in an ``awaiting``
    state (re-published every few seconds) and waits — indefinitely, handoffs
    never time out — for a ``teach_review`` verdict from the browser; stage
    and beam-shift moves are allowed during the wait, focus changes only
    through the verdict. Without the flag the behaviour above is unchanged.
    """
    if sample_id is None:
        return "rejected", TEACH_PASS_NEEDS_SAMPLE_ID_REASON
    state.live = False
    state.busy = None
    alphas_deg = teach_alphas_deg(params)
    total = len(alphas_deg)
    dwell_us = params.get("dwell_us")
    seconds = dwell if dwell_us is None else float(dwell_us) * 1e-6
    af_dwell_us = params.get("af_dwell_us")
    af_seconds = seconds if af_dwell_us is None else float(af_dwell_us) * 1e-6
    autofocus = params.get("autofocus")
    autofocus = True if autofocus is None else bool(autofocus)
    note = params.get("note")
    note = note if isinstance(note, str) and note.strip() else None

    from ..runs.sink import new_run_id

    run_id = new_run_id()
    progress = {"done": 0}

    def publish(status: str, alpha_deg: Optional[float]) -> None:
        view.publish_state(
            "teach",
            status=status,
            i=progress["done"],
            n=total,
            alpha_deg=alpha_deg,
            run_id=run_id,
        )

    # What the awaiting publication offers is the handoff card's whole input:
    # the browser renders exactly these verdicts, so a client that cannot
    # focus never shows a nudge it would have to refuse.
    offered = [
        verdict for verdict in TEACH_VERDICTS
        if isinstance(microscope, FocusControl)
        or verdict not in ("nudge", "refocus")
    ]

    # The one non-operator exit is displacement: a displaced relay can never
    # be answered, and returning abort beats holding the scope forever.
    def review_anchor(anchor: Any) -> tuple:
        index = int(anchor.anchor_index) + 1
        alpha_deg = float(np.rad2deg(float(anchor.alpha_rad)))

        def publish_quietly(status: str, **fields: Any) -> None:
            try:
                view.publish_state(
                    "teach", status=status, n=total, alpha_deg=alpha_deg,
                    run_id=run_id, **fields,
                )
            except (KeyboardInterrupt, SystemExit):
                raise
            except Exception:  # noqa: BLE001 — a lost publication is not a lost anchor
                log.warning("companion could not publish a teach review state")

        def publish_awaiting() -> None:
            publish_quietly(
                "awaiting",
                i=index,
                attempt=int(anchor.attempt),
                focus_score=float(anchor.focus_score),
                defocus_m=(
                    None if anchor.defocus_m is None else float(anchor.defocus_m)
                ),
                verdicts=list(offered),
            )

        publish_awaiting()
        heard = time.monotonic()
        while True:
            if getattr(link, "displaced", False):
                publish_quietly("aborted", i=progress["done"])
                return ("abort",)
            try:
                rows = link.poll(TEACH_REVIEW_POLL_S)
            except (KeyboardInterrupt, SystemExit):
                raise
            except Exception:  # noqa: BLE001 — an injected relay may be anything
                rows = []
            rows = [
                row for row in rows
                if isinstance(row, dict) and row.get("id")
            ]
            aborting = any(row.get("kind") == "abort_workflow" for row in rows)
            decision: Optional[tuple] = None
            for row in rows:
                if getattr(link, "displaced", False):
                    break
                if decision is not None or (
                    aborting and row.get("kind") != "abort_workflow"
                ):
                    _report(link, row, "rejected", WORKFLOW_RUNNING_REASON)
                    continue
                decision = _teach_review_row(
                    microscope, view, link, row, dwell=dwell, shape=shape,
                    offset=offset, caps=caps, state=state,
                    sample_id=sample_id, data_root=data_root, run_id=run_id,
                    index=index, total=total,
                )
                if decision is None and row.get("kind") in TEACH_REVIEW_DRIVE_KINDS:
                    publish_awaiting()
                    heard = time.monotonic()
            if decision is not None:
                if decision[0] != "abort":
                    publish_quietly("running", i=progress["done"])
                return decision
            now = time.monotonic()
            if now - heard >= TEACH_REVIEW_HEARTBEAT_S:
                publish_awaiting()
                heard = now

    def on_anchor(i: int, _n: int, alpha_rad: float, _pos: Any) -> None:
        progress["done"] = int(i) + 1
        publish("running", float(np.rad2deg(alpha_rad)))

    def on_settled(_i: int, _n: int, alpha_rad: float) -> None:
        publish("running", float(np.rad2deg(alpha_rad)))

    def should_stop() -> bool:
        publish("running", alphas_deg[min(progress["done"], total - 1)])
        if getattr(link, "displaced", False):
            return False
        try:
            rows = link.poll(0.0)
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception:  # noqa: BLE001 — an injected relay may be anything
            return False
        stop = False
        for row in rows:
            if not isinstance(row, dict) or not row.get("id"):
                continue
            if row.get("kind") == "abort_workflow":
                _report(
                    link, row, "done",
                    f"teach pass aborted at anchor {progress['done']}/{total}",
                )
                stop = True
            else:
                _report(link, row, "rejected", WORKFLOW_RUNNING_REASON)
        return stop

    publish("running", float(alphas_deg[0]))
    try:
        from ..experiments.tomography import run_teach_pass

        # Same as the tilt series: the anchors it streams are workflow frames.
        with view.publishing_as("workflow"):
            model, result = run_teach_pass(
                microscope,
                sample_id=sample_id,
                note=note,
                teach_alphas_rad=[float(np.deg2rad(a)) for a in alphas_deg],
                dwell=seconds,
                shape=shape,
                offset=offset,
                align_dwell=af_seconds,
                af_dwell=af_seconds,
                autofocus=autofocus,
                data_root=data_root,
                run_id=run_id,
                live=view,
                should_stop=should_stop,
                on_settled=on_settled,
                on_anchor=on_anchor,
                review=review_anchor if bool(params.get("review")) else None,
            )
    except (KeyboardInterrupt, SystemExit):
        raise
    except TypeError as exc:
        publish("error", None)
        return "rejected", str(exc)
    except BaseException:
        publish("error", None)
        _blank_quietly(microscope, caps, state)
        raise
    _blank(microscope, caps, state)
    anchors = len(result.anchors)
    progress["done"] = anchors
    publish("aborted" if result.aborted else "done", None)
    if result.aborted:
        return "done", (
            f"aborted at anchor {anchors}/{total} — archived as run {run_id}, "
            "and the partial model was discarded"
        )
    state.teach = {
        "model": model,
        "run_id": run_id,
        "n_anchors": anchors,
        "alpha_min_deg": float(min(alphas_deg)),
        "alpha_max_deg": float(max(alphas_deg)),
        "direction": _tilt_direction(alphas_deg),
        "taught_at": time.time(),
        "mag_kx": _mag_kx(view),
    }
    _publish_teach_model(view, state)
    return "done", f"taught {anchors} anchors — archived as run {run_id}"


def _beam_position_m(frame: Any, x_px: float, y_px: float) -> tuple[float, float]:
    """The click in metres from the frame centre, or NaN where that is unknown.

    An external scan controller's survey carries no pixel calibration, and on
    that column the metres are not what aims anything — the fraction is. This
    used to call ``float(None)`` and raise, so a point or a map clicked on an
    uncalibrated frame failed with a ``TypeError`` about floats before the
    fraction that would have worked was ever looked at.

    NaN rather than a substituted number: it archives as "not computable",
    which is what it is, and it cannot be mistaken for a position downstream.
    """
    pixel_size_m = getattr(frame, "pixel_size_m", None)
    if pixel_size_m is None:
        return float("nan"), float("nan")
    return pixel_to_beam_position_m(
        (int(round(y_px)), int(round(x_px))),
        tuple(int(n) for n in frame.image.shape),
        float(pixel_size_m),
        rot90_k=int(getattr(frame, "rot90_k", 0) or 0),
    )


def _beam_fraction(frame: Any, x_px: float, y_px: float) -> tuple[float, float]:
    """A clicked pixel as ``(x, y)`` in ``[-1, 1]``, the way a separate scan
    controller addresses its field.

    Computed from the PUBLISHED frame's shape and ``rot90_k`` — the array the
    operator clicked on — and needing no pixel calibration, which is why it
    works on a column where the metres are not established. The convention is
    the server's own ``normalised_axis``: ``-1 + 2 * index / count``, a
    left-edge axis spanning ``[-1, 1)``.

    **Assumes the published frame and the controller's field cover the same
    area.** The fraction is measured in this frame and spent in the
    controller's; nothing in the companion can check that the two coincide, and
    ``nimbus verify-targeting`` is the on-scope proof that they do.
    """
    return pixel_to_normalised(
        (int(round(y_px)), int(round(x_px))),
        tuple(int(n) for n in frame.image.shape),
        rot90_k=int(getattr(frame, "rot90_k", 0) or 0),
    )


def _map_region_px(
    frame: Any,
    corners: tuple[float, float, float, float],
    survey_shape: tuple[int, int],
    grid: tuple[int, int],
) -> tuple[int, int, int, int]:
    """The drawn box -> ``(left, top, width, height)`` in raw survey pixels.

    **The region is the grid.** A controller that collects one spectrum per
    region pixel makes the box's size and the requested ``rows x cols`` the
    same number, so this honours the box's *centre* and takes its size from the
    grid. The map therefore covers ``cols x rows`` survey pixels around what
    was drawn — the pitch is the survey's, not the box's — and it is clamped so
    the whole grid stays inside the survey.

    The corners cross frames the same way a clicked point does: through
    :func:`_beam_fraction`, so the box and the points it might contain cannot
    disagree about where the field is. That carries the same dependency —
    **the published frame and the controller's field cover the same area**,
    which only ``nimbus verify-targeting`` can confirm.
    """
    x0_px, y0_px, x1_px, y1_px = corners
    rows, cols = int(grid[0]), int(grid[1])
    survey_rows, survey_cols = int(survey_shape[0]), int(survey_shape[1])
    if rows > survey_rows or cols > survey_cols:
        raise ValueError(
            f"a {cols}x{rows} map needs {cols}x{rows} survey pixels and the "
            f"survey is {survey_cols}x{survey_rows}. The region cannot be "
            "placed, and centring a smaller one would put the map somewhere "
            "other than where it was drawn. Ask for a smaller grid or a "
            "larger survey."
        )

    a = _beam_fraction(frame, x0_px, y0_px)
    b = _beam_fraction(frame, x1_px, y1_px)
    # Rotation can swap which corner is which, so the centre is taken from the
    # midpoint rather than from either corner's identity.
    centre = ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)
    row_c, col_c = normalised_to_pixel(centre, (survey_rows, survey_cols), 0)

    left = min(max(_anchor(col_c, cols), 0), survey_cols - cols)
    top = min(max(_anchor(row_c, rows), 0), survey_rows - rows)
    return left, top, cols, rows


def _anchor(centre_px: int, extent: int) -> int:
    """The first index of a run of ``extent`` pixels centred on ``centre_px``.

    A run covering ``left .. left + extent - 1`` has its centre at
    ``left + (extent - 1) / 2``, so the anchor is ``centre - (extent - 1) / 2``
    — **not** ``centre - extent / 2``, which is half a pixel out and lands a
    1x1 grid one pixel before the point it was aimed at.

    Rounded half-**up** rather than through ``round()``, whose ties-to-even
    would make that half-pixel depend on the parity of the coordinate: an even
    extent always produces a tie, so the same box would aim correctly at one
    column and one pixel short at the next. A rule that is wrong predictably is
    worth more here than one that is right on average.
    """
    return math.floor(centre_px - (extent - 1) / 2.0 + 0.5)


def _counts(values: Any) -> list[int]:
    return np.asarray(values).ravel().round().astype(np.int64).tolist()


def _total_counts(eds_map: Any) -> list[int]:
    cube = np.asarray(eds_map.cube)
    return cube.sum(axis=-1).round().astype(np.int64).ravel().tolist()


def _energy(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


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


def _set_scan(
    view: CompanionView,
    params: dict[str, Any],
    *,
    state: "_LoopState",
) -> tuple[str, Optional[str]]:
    dwell_us = params.get("dwell_us")
    if dwell_us is not None:
        state.scan_dwell = float(dwell_us) * 1e-6
        view.dwell_us = float(dwell_us)
    size = params.get("size")
    if size is not None:
        state.scan_shape = (int(size), int(size))
    _publish_scan(view, state)
    return "done", (
        f"live view now {state.scan_dwell * 1e6:g} µs · "
        f"{state.scan_shape[0]}×{state.scan_shape[1]}"
    )


def _restore_bookmark(
    microscope: Any, params: dict[str, Any]
) -> tuple[str, Optional[str]]:
    """Drive the stage back to a bookmarked pose.

    The pose arrives embedded in the command (the companion resolved the id
    before queuing it), so this is the same call a notebook would make —
    :func:`nimbus.workflows.stage_bookmark.restore_state`, which already knows
    the ordering and backlash discipline the tilt series uses. Imported lazily:
    the workflows package pulls in the analysis stack, and a relay loop that
    never restores a bookmark should not pay for it at import time.

    v1 restores the stage only. Beta stays where it is (a single-tilt holder
    has none, and knocking it is worse than not restoring it) and so do beam
    shift and defocus, neither of which the companion records — silently
    undoing an autofocus is not something a click on a thumbnail should do.
    """
    from nimbus.workflows.stage_bookmark import StageBookmark, restore_state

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
