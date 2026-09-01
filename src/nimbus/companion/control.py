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
import errno
import math
import shutil
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Optional

from ..metadata.conventions import validate_sample_id
from ..runs.storage import resolve_data_root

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
    "point_eds",
    "eds_map",
    "detect_blobs",
    "point_study",
    "roi_study",
    "roi_study_continue",
    "roi_study_skip",
    "set_blank",
    "set_live",
    "set_scan",
    "restore_bookmark",
    "tilt_series",
    "teach_pass",
    "teach_review",
    "abort_workflow",
)
# Kinds that produce a run and so inherit the session sample id when the
# command carries none. ``roi_study_continue``/``roi_study_skip``/
# ``teach_review`` are deliberately absent: they continue a run whose identity
# was pinned at start, and injecting the session id here would let a mid-study
# change of the title-bar field override that pin.
RUN_KINDS = (
    "acquire_frame",
    "point_eds",
    "eds_map",
    "detect_blobs",
    "point_study",
    "roi_study",
    "tilt_series",
    "teach_pass",
)

PAUSE_STEPS: tuple[tuple[str, dict[str, Any]], ...] = (
    ("set_live", {"on": False}),
    ("set_blank", {"on": True}),
)

CAPABILITY_FOR: dict[str, str] = {
    "set_blank": "beam_blank",
    "point_eds": "eds_point",
    "eds_map": "eds_map",
    "detect_blobs": "detect_blobs",
    "point_study": "point_study",
    "roi_study": "roi_study",
    "tilt_series": "tilt_series",
    "teach_pass": "tilt_series",
    "teach_review": "tilt_series",
}

# Numeric parameters per kind: (required, optional). Anything else a caller
# sends is ignored, but a listed field that is present and not a finite number
# is a rejection — see :func:`validate_params`.
NUMERIC_PARAMS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "move_stage_by": ((), ("dx_m", "dy_m", "dz_m")),
    "move_stage_z": (("dz_m",), ()),
    "change_defocus": (("delta_m",), ()),
    "add_beam_shift": (("dx_m", "dy_m"), ()),
    "acquire_frame": ((), ("dwell_us", "size")),
    "point_eds": (("x_px", "y_px"), ("eds_dwell_s",)),
    "eds_map": (
        ("x0_px", "y0_px", "x1_px", "y1_px"),
        ("eds_dwell_s", "scan_w", "scan_h", "band_rows"),
    ),
    "detect_blobs": (
        (),
        ("dwell_us", "size", "min_sigma", "max_sigma", "threshold"),
    ),
    "point_study": ((), ("eds_dwell_s",)),
    "roi_study": (
        (),
        ("eds_dwell_s", "survey_dwell_s", "scan_w", "scan_h", "band_rows"),
    ),
    "roi_study_continue": (
        (), ("eds_dwell_s", "scan_w", "scan_h", "i", "passes")
    ),
    "roi_study_skip": ((), ("i",)),
    "set_blank": ((), ()),
    "set_live": ((), ()),
    "set_scan": ((), ("dwell_us", "size")),
    # The pose is *not* required here: at intake the browser has only sent a
    # ``bookmark_id`` and the companion has not resolved it yet. Once it has,
    # every axis it embedded is checked field by field — see
    # :data:`RESTORE_POSE_PARAMS` below and the kind-specific block in
    # :func:`validate_params`.
    "restore_bookmark": ((), ()),
    "tilt_series": (
        ("alpha_start_deg", "alpha_end_deg", "alpha_step_deg"),
        ("dwell_us", "af_dwell_us"),
    ),
    "teach_pass": (
        ("alpha_start_deg", "alpha_end_deg", "anchor_step_deg"),
        ("dwell_us", "af_dwell_us"),
    ),
    "teach_review": ((), ("delta_m",)),
    "abort_workflow": ((), ()),
}

# The operator's answer to a waiting teach anchor. A ``nudge`` carries
# ``delta_m`` — a *defocus* delta in metres, handed straight to
# ``change_defocus`` by ``_review_anchor`` — not a stage or beam-shift vector;
# the handoff card's nudge control is a focus stepper.
TEACH_VERDICTS = ("accept", "nudge", "refocus", "retake", "abort")

# What the operator may drive while an anchor waits. Stage and beam-shift
# moves are safe because the anchor pose is read *after* the review — a move
# made here is exactly what gets taught. Focus is verdict-only (nudge or
# refocus): a raw change_defocus would move the lens without entering the
# taught model's defocus bookkeeping.
TEACH_REVIEW_DRIVE_KINDS = ("move_stage_by", "move_stage_z", "add_beam_shift")

# The pose ``restore_bookmark`` carries once the companion has resolved the id.
# Bare axis names, in the microscope's own units (metres and radians) — the
# same shape :class:`nimbus.workflows.stage_bookmark.StageBookmark` takes, and
# the shape the browser's audit formatting already knows.
RESTORE_POSE_PARAMS = ("x", "y", "z", "alpha", "beta")

# What ``acquire_frame`` may ask for. Bounds rather than a free number: dwell
# is time the beam spends on every pixel, and a fat-fingered 6400 µs is a
# hundred-fold dose increase on someone's sample. The sizes are the ones the
# scanner is configured for; anything else comes back from the server as an
# error one frame later, which is a worse way to learn it.
DWELL_US_RANGE = (0.1, 64.0)
FRAME_SIZES = (256, 512, 1024, 2048)

# Dose bounds, same argument as DWELL_US_RANGE: 300 s is already five
# minutes of beam on one spot, and a map side past 256 at even the minimum
# dwell is hours nobody should start from a browser click. Below the
# minima the detector records noise and the run is a wasted archive.
EDS_POINT_DWELL_RANGE = (0.001, 300.0)
EDS_MAP_DWELL_RANGE = (0.0001, 60.0)
SCAN_SIDE_RANGE = (4, 256)
DEFAULT_SCAN_SIDE = 32

# Bands of a drift-corrected map. One row is a legitimate band on a slow map
# and the widest is the map itself; past that the number is a typo, and the
# band height only ever divides a grid whose side is already capped at 256.
BAND_ROWS_RANGE = (1, 256)

# Kinds whose acquisition can be asked to correct drift between row bands.
DRIFT_CORRECT_KINDS = ("eds_map", "roi_study")

DRIFT_NEEDS_CALIBRATION_REASON = (
    "drift correction needs a beam-shift calibration and this session holds "
    "none — the drift could be measured but not corrected. Pass a calibration "
    "to attend(), or leave drift correction off"
)

DRIFT_NEEDS_BANDS_REASON = (
    "drift correction needs a microscope that can acquire an EDS map one row "
    "band at a time; this session's cannot, so there is no moment inside a map "
    "at which to correct anything"
)

#: Shown wherever drift correction is offered. It has not run on a microscope
#: yet: the band cycling and the beam shift's effect on the next band's beam
#: positions are reasoned from the single-set path, not measured.
DRIFT_UNVALIDATED_NOTE = "first hardware validation pending"

ROI_PARAMS = ("x0_px", "y0_px", "x1_px", "y1_px")

# The pass echo is optional (an older browser sends neither) yet checked
# when present: a setup-pass click arriving after the acquire pass has
# rewound the region index must not act on the acquire pass.
ROI_PASSES = ("setup", "acquire")

# How the reference loop sets magnification per region: ask_every stops at
# every region (a remembered value is pre-dialled but a human still frames);
# ask_once stops only where no answer exists and reuses the first; target_auto
# is listed so the wizard can draw it disabled, but refused at intake — see
# the reason below.
ROI_MAG_MODES = ("ask_every", "ask_once", "target_auto")

ROI_MAG_MODES_IMPLEMENTED = ("ask_every", "ask_once")

ROI_MAG_MODE_UNIMPLEMENTED_REASON = (
    "mag_mode target_auto is not implemented — no target magnification "
    "reaches the loop, and nothing has checked that an unattended magnify-in "
    "lands on the region, so every reference image would be framed blind; "
    "use ask_every or ask_once"
)

ROI_MAG_RANGE = (1.0, 1e7)

# The operator's answer to a parked dwell survey: ``pass`` maps the first
# region again at the survey dwell and the counts accumulate, ``accept`` locks
# passes x survey dwell as the batch's map dwell. Skip and abort are the
# ordinary study commands and are not verdicts.
SURVEY_VERDICTS = ("pass", "accept")

SURVEY_NEEDS_DWELL_REASON = (
    "survey_dwell_s is required when dwell_survey is on — the survey's whole "
    "point is a dwell cheaper than the one nobody has chosen yet"
)

# The pass count the operator was looking at when they formed the verdict.
# Required, unlike the ``i`` echo, because a verdict queued behind a pass that
# is still mapping would otherwise accept a count nobody has seen.
SURVEY_NEEDS_PASSES_REASON = (
    "passes is required with a survey_verdict — a verdict answers the pass "
    "count it was formed on, not whatever the survey has reached since"
)


def survey_max_passes(survey_dwell_s: float) -> int:
    """How many passes can still be locked as one map dwell.

    The accumulated dwell is handed to every map in the batch, so it is held
    to the same ceiling a map dwell was always held to — an operator adding
    passes must be told where the batch stops being runnable, not discover it
    when the first region maps for an hour.
    """
    _low, high = EDS_MAP_DWELL_RANGE
    return int(math.floor(float(high) / float(survey_dwell_s)))

BLOB_MIN_SIGMA_RANGE = (0.5, 100.0)
BLOB_MAX_SIGMA_RANGE = (1.0, 200.0)
BLOB_THRESHOLD_RANGE = (0.001, 1.0)

DEFAULT_BLOB_MIN_SIGMA = 1.0
DEFAULT_BLOB_MAX_SIGMA = 50.0
DEFAULT_BLOB_THRESHOLD = 0.2

MAX_STUDY_POINTS = 200

MAX_LIST_ITEMS = MAX_STUDY_POINTS

# Holder shadowing sets the hard tilt wall near ±80°; a step under 0.1°
# is below what recentering can resolve and one over 15° is not a series;
# 401 = a full ±80° sweep at 0.4°, the densest run worth a browser click.
ALPHA_DEG_RANGE = (-80.0, 80.0)
ALPHA_STEP_DEG_RANGE = (0.1, 15.0)
MAX_TILTS = 401

ANCHOR_STEP_DEG_RANGE = (1.0, 20.0)
MAX_ANCHORS = 81

# ``move_stage_by`` with no axis at all is not a move; rejecting it here is
# cheaper than a round trip that does nothing.
ANY_OF_PARAMS: dict[str, tuple[str, ...]] = {
    "move_stage_by": ("dx_m", "dy_m", "dz_m"),
    "set_scan": ("dwell_us", "size"),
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
#
# ``abort_workflow`` is the strongest case of all: a running series pauses
# the live loop, so the view is stale precisely when aborting matters most.
#
# ``teach_review`` for the same reason as the roi_study pair: the live view is
# off for the whole teach pass, so the view is stale exactly when a verdict
# matters.
STALE_EXEMPT = (
    "acquire_frame", "detect_blobs", "set_blank", "set_live", "set_scan",
    "abort_workflow", "roi_study_continue", "roi_study_skip", "teach_review",
)

NO_KERNEL_REASON = "no kernel attached — run attend() in the notebook"

NO_PEN_REASON = "pen not held"

OTHER_SESSION_REASON = "pen held from another session"

ABORT_PENDING_REASON = (
    "abort not confirmed by the kernel — the pen is still yours, try again"
)

ABORT_FAILED_REASON = "the kernel could not stop the workflow"

PEN_CHANGED_REASON = "the pen changed hands while the abort was confirming"

CANCELLED_BY_PAUSE_REASON = "cancelled — paused"

CANCELLED_BY_END_REASON = "cancelled — session ended"

ENDING_REASON = "session is ending — command refused"

DISK_REFRESH_SECONDS = 30.0

#: How long ``end_session`` waits for its ``abort_workflow`` to reach a
#: terminal result before refusing to release the pen.
END_ABORT_SECONDS = 15.0

SETTLE_POLL_SECONDS = 0.02

TERMINAL_STATUS = ("done", "rejected", "error")

#: Seconds a busy declaration extends the kernel's leash beyond its own
#: duration estimate — covers the survey, archive write, and report that the
#: estimate (dwell x points) deliberately leaves out.
BUSY_GRACE_MARGIN = 30.0

BUSY_EXPECTED_SLACK = 1.5

#: Absolute ceiling on any busy hold, however long the declared estimate.
#: A declaration is a claim, not proof of life: a kernel that dies mid-command
#: must still be found, so the hold is bounded even when the estimate is not.
#: Hooked commands (the rastered map) never need the ceiling — every progress
#: publication is fresh evidence — so only a single unhookable blocking call
#: longer than this can be falsely declared lost.
MAX_BUSY_GRACE = 900.0

MAX_BUSY_GRACE_ESTIMATED = 4 * 3600.0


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


def disk_status(root: str | Path | None = None) -> Optional[dict[str, Any]]:
    try:
        path = resolve_data_root(root)
    except RuntimeError:
        return None
    # The data root may be configured before anything has created it. Walking
    # to the nearest existing parent still measures the right filesystem, so
    # the status bar can warn about a disk that no run has touched yet.
    probe = path
    while True:
        try:
            usage = shutil.disk_usage(probe)
        except OSError as exc:
            # Only "does not exist yet" walks up. A mount answering EIO,
            # ESTALE or EACCES is a broken data disk, and ENOTDIR means a
            # component of the configured path is a file, so the root is
            # unusable rather than merely uncreated — reporting the parent
            # filesystem's healthy numbers would mask exactly the condition
            # the status bar exists to surface.
            if exc.errno != errno.ENOENT:
                return None
            parent = probe.parent
            if parent == probe:
                return None
            probe = parent
            continue
        return {
            "path": str(path),
            "free_bytes": int(usage.free),
            "total_bytes": int(usage.total),
        }


def _step_ref(client_ref: Any, step: int) -> Optional[str]:
    # The browser joins audit rows to its own in-flight commands by client_ref,
    # so every composed step needs a distinct one; the suffix keeps the
    # caller's ref recognisable while making each step unique.
    ref = _optional_text(client_ref, MAX_CLIENT_REF - 4)
    return None if ref is None else f"{ref}:{step}"


def _joined(base: str, detail: Any) -> str:
    text = _optional_text(detail, MAX_TEXT)
    return base if text is None else f"{base} — {text}"


def is_number(value: Any) -> bool:
    """A finite JSON number. ``bool`` is excluded on purpose: ``True`` is an
    ``int`` in Python and a stage move of one metre is not what the browser
    meant when it sent a checkbox."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def dwell_us_error(params: dict[str, Any], field: str = "dwell_us") -> Optional[str]:
    if field not in params:
        return None
    low, high = DWELL_US_RANGE
    if not (low <= float(params[field]) <= high):
        return (
            f"{field} must be between {low:g} and {high:g} µs, got "
            f"{params[field]!r}"
        )
    return None


def scan_settings_error(params: dict[str, Any]) -> Optional[str]:
    bad = dwell_us_error(params)
    if bad is not None:
        return bad
    if "size" in params:
        size = params["size"]
        if not isinstance(size, int) or isinstance(size, bool):
            return f"size must be an integer, got {size!r}"
        if size not in FRAME_SIZES:
            return (
                f"size must be one of {', '.join(str(n) for n in FRAME_SIZES)}, "
                f"got {size!r}"
            )
    return None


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
    if "sample_id" in params:
        try:
            validate_sample_id(params["sample_id"])
        except ValueError as exc:
            return str(exc)

    if kind in ("set_blank", "set_live"):
        # Strict bool for both: a coerced ``False`` is a beam nobody unblanked,
        # and a coerced live flag is a view nobody resumed.
        if "on" not in params:
            return "on is required"
        if not isinstance(params["on"], bool):
            return f"on must be true or false, got {params['on']!r}"
    if kind in ("acquire_frame", "detect_blobs", "set_scan"):
        bad = scan_settings_error(params)
        if bad is not None:
            return bad
    if kind == "detect_blobs":
        # Strict bool for the same reason as `on`: a coerced truthy string
        # would silently spend a frame of dose the caller asked to avoid.
        if "reuse_frame" in params and not isinstance(
            params["reuse_frame"], bool
        ):
            return (
                f"reuse_frame must be true or false, got "
                f"{params['reuse_frame']!r}"
            )
        for field, (low, high) in (
            ("min_sigma", BLOB_MIN_SIGMA_RANGE),
            ("max_sigma", BLOB_MAX_SIGMA_RANGE),
            ("threshold", BLOB_THRESHOLD_RANGE),
        ):
            if field in params and not (low <= float(params[field]) <= high):
                return (
                    f"{field} must be between {low:g} and {high:g}, got "
                    f"{params[field]!r}"
                )
        min_sigma = float(params.get("min_sigma", DEFAULT_BLOB_MIN_SIGMA))
        max_sigma = float(params.get("max_sigma", DEFAULT_BLOB_MAX_SIGMA))
        if min_sigma >= max_sigma:
            return (
                f"min_sigma must be smaller than max_sigma, got {min_sigma:g} "
                f"and {max_sigma:g}"
            )
    if kind in ("point_study", "roi_study"):
        for field in ("x_px", "y_px"):
            if field not in params:
                return f"{field} is required"
            if not isinstance(params[field], (list, tuple)):
                return (
                    f"{field} must be a list of pixel coordinates, got "
                    f"{type(params[field]).__name__}"
                )
        xs, ys = list(params["x_px"]), list(params["y_px"])
        if not xs:
            study = "an ROI study" if kind == "roi_study" else "a point study"
            return f"x_px is empty — {study} needs at least one point"
        if len(xs) != len(ys):
            return (
                f"x_px and y_px must be the same length, got {len(xs)} and "
                f"{len(ys)}"
            )
        if len(xs) > MAX_STUDY_POINTS:
            return (
                f"that is {len(xs)} points, at most {MAX_STUDY_POINTS} allowed "
                "— deselect some before firing"
            )
        for field, values in (("x_px", xs), ("y_px", ys)):
            for value in values:
                if not is_number(value):
                    return (
                        f"{field} must hold finite numbers, got {value!r}"
                    )
    if kind in ("point_eds", "eds_map", "point_study", "roi_study",
                "roi_study_continue"):
        low, high = (
            EDS_POINT_DWELL_RANGE
            if kind in ("point_eds", "point_study")
            else EDS_MAP_DWELL_RANGE
        )
        if "eds_dwell_s" in params and not (
            low <= float(params["eds_dwell_s"]) <= high
        ):
            return (
                f"eds_dwell_s must be between {low:g} and {high:g} s, got "
                f"{params['eds_dwell_s']!r}"
            )
    if kind == "roi_study":
        # Strict bool, same rule as ``on``: a coerced truthy string would park
        # the run in an interactive phase nobody asked for.
        if "dwell_survey" in params and not isinstance(
            params["dwell_survey"], bool
        ):
            return (
                f"dwell_survey must be true or false, got "
                f"{params['dwell_survey']!r}"
            )
        low, high = EDS_MAP_DWELL_RANGE
        if "survey_dwell_s" in params and not (
            low <= float(params["survey_dwell_s"]) <= high
        ):
            return (
                f"survey_dwell_s must be between {low:g} and {high:g} s, got "
                f"{params['survey_dwell_s']!r}"
            )
        if params.get("dwell_survey") and "survey_dwell_s" not in params:
            return SURVEY_NEEDS_DWELL_REASON
    if kind == "roi_study_continue":
        if "passes" in params:
            passes = params["passes"]
            if not isinstance(passes, int) or isinstance(passes, bool):
                return f"passes must be an integer, got {passes!r}"
            if passes < 0:
                return f"passes must be 0 or greater, got {passes!r}"
        if "survey_verdict" in params:
            verdict = params["survey_verdict"]
            if not isinstance(verdict, str) or verdict not in SURVEY_VERDICTS:
                return (
                    f"survey_verdict must be one of "
                    f"{', '.join(SURVEY_VERDICTS)}, got {verdict!r}"
                )
            if "passes" not in params:
                return SURVEY_NEEDS_PASSES_REASON
    if kind in DRIFT_CORRECT_KINDS:
        # Strict bool, same rule as ``on``: a coerced truthy string would put
        # the beam shift into the middle of a map nobody asked to correct.
        if "drift_correct" in params and not isinstance(
            params["drift_correct"], bool
        ):
            return (
                f"drift_correct must be true or false, got "
                f"{params['drift_correct']!r}"
            )
        if "band_rows" in params:
            low, high = BAND_ROWS_RANGE
            rows = params["band_rows"]
            if not isinstance(rows, int) or isinstance(rows, bool):
                return f"band_rows must be an integer, got {rows!r}"
            if not (low <= rows <= high):
                return (
                    f"band_rows must be between {low} and {high}, got {rows!r}"
                )
    if kind == "roi_study":
        bad = roi_mag_mode_error(params.get("mag_mode"))
        if bad is not None:
            return bad
        bad = roi_point_mag_error(
            params.get("point_mag"), len(list(params["x_px"]))
        )
        if bad is not None:
            return bad
    if kind in ("roi_study_continue", "roi_study_skip"):
        if "pass" in params:
            which = params["pass"]
            if not isinstance(which, str) or which not in ROI_PASSES:
                return (
                    f"pass must be one of {', '.join(ROI_PASSES)}, got "
                    f"{which!r}"
                )
    if kind in ("roi_study_continue", "roi_study_skip", "teach_review"):
        if "i" in params:
            index = params["i"]
            if not isinstance(index, int) or isinstance(index, bool):
                return f"i must be an integer, got {index!r}"
            if index < 1:
                return f"i must be 1 or greater, got {index!r}"
    if kind == "teach_review":
        verdict = params.get("verdict")
        if verdict is None:
            return "verdict is required"
        if not isinstance(verdict, str) or verdict not in TEACH_VERDICTS:
            return (
                f"verdict must be one of {', '.join(TEACH_VERDICTS)}, got "
                f"{verdict!r}"
            )
        if verdict == "nudge" and "delta_m" not in params:
            return "delta_m is required for a nudge verdict"
        if "i" not in params:
            return "i is required — a verdict must name the anchor it judges"
        if "run_id" in params:
            run_id = params["run_id"]
            if not isinstance(run_id, str) or not run_id.strip():
                return f"run_id must be a non-empty string, got {run_id!r}"
    if kind in ("eds_map", "roi_study", "roi_study_continue"):
        low, high = SCAN_SIDE_RANGE
        for field in ("scan_w", "scan_h"):
            if field not in params:
                continue
            side = params[field]
            if not isinstance(side, int) or isinstance(side, bool):
                return f"{field} must be an integer, got {side!r}"
            if not (low <= side <= high):
                return f"{field} must be between {low} and {high}, got {side!r}"
    if kind == "eds_map":
        for axis in ("x", "y"):
            span = abs(
                float(params[f"{axis}1_px"]) - float(params[f"{axis}0_px"])
            )
            if span < 1.0:
                return (
                    f"{axis}0_px and {axis}1_px must be at least one pixel "
                    f"apart, got a span of {span:g}"
                )
    if kind in ("tilt_series", "teach_pass"):
        low, high = ALPHA_DEG_RANGE
        for field in ("alpha_start_deg", "alpha_end_deg"):
            if not (low <= float(params[field]) <= high):
                return (
                    f"{field} must be between {low:g} and {high:g} deg, got "
                    f"{params[field]!r}"
                )
        step_field = (
            "alpha_step_deg" if kind == "tilt_series" else "anchor_step_deg"
        )
        step_low, step_high = (
            ALPHA_STEP_DEG_RANGE if kind == "tilt_series"
            else ANCHOR_STEP_DEG_RANGE
        )
        step = float(params[step_field])
        if not (step_low <= step <= step_high):
            return (
                f"{step_field} must be between {step_low:g} and "
                f"{step_high:g} deg, got {params[step_field]!r}"
            )
        span = abs(
            float(params["alpha_end_deg"]) - float(params["alpha_start_deg"])
        )
        if span == 0.0:
            return (
                "alpha_start_deg and alpha_end_deg must differ, got "
                f"{params['alpha_start_deg']!r} for both"
            )
        if kind == "tilt_series":
            count = len(tilt_alphas_deg(params))
            if count > MAX_TILTS:
                return (
                    f"that is {count} tilts, at most {MAX_TILTS} allowed — "
                    "widen alpha_step_deg or narrow the range"
                )
        else:
            count = len(teach_alphas_deg(params))
            if count > MAX_ANCHORS:
                return (
                    f"that is {count} anchors, at most {MAX_ANCHORS} allowed "
                    "— widen anchor_step_deg or narrow the range"
                )
        for field in ("dwell_us", "af_dwell_us"):
            bad = dwell_us_error(params, field)
            if bad is not None:
                return bad
        if "autofocus" in params and not isinstance(params["autofocus"], bool):
            return (
                f"autofocus must be true or false, got {params['autofocus']!r}"
            )
        if kind == "tilt_series":
            if "use_teach" in params and not isinstance(
                params["use_teach"], bool
            ):
                return (
                    f"use_teach must be true or false, got "
                    f"{params['use_teach']!r}"
                )
        else:
            if "review" in params and not isinstance(params["review"], bool):
                return (
                    f"review must be true or false, got {params['review']!r}"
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


def tilt_alphas_deg(params: dict[str, Any]) -> list[float]:
    """The absolute tilt targets a ``tilt_series`` command asks for, degrees.

    The single source of the tilt count: validation and the kernel both call
    this, so what was accepted is exactly what runs.
    """
    start = float(params["alpha_start_deg"])
    end = float(params["alpha_end_deg"])
    step = abs(float(params["alpha_step_deg"]))
    count = int(math.floor(abs(end - start) / step)) + 1
    direction = 1.0 if end >= start else -1.0
    return [start + direction * step * k for k in range(count)]


def teach_alphas_deg(params: dict[str, Any]) -> list[float]:
    return tilt_alphas_deg(
        {
            "alpha_start_deg": params["alpha_start_deg"],
            "alpha_end_deg": params["alpha_end_deg"],
            "alpha_step_deg": params["anchor_step_deg"],
        }
    )


def roi_mag_mode_error(mode: Any) -> Optional[str]:
    """The reason a magnification mode is unusable, or None.

    Shared by the browser's intake and the kernel's re-check so an operator
    reading a refusal in the audit log sees one sentence, not two spellings of
    it.
    """
    if mode is None:
        return None
    if not isinstance(mode, str) or mode not in ROI_MAG_MODES:
        return (
            f"mag_mode must be one of {', '.join(ROI_MAG_MODES)}, got {mode!r}"
        )
    if mode not in ROI_MAG_MODES_IMPLEMENTED:
        return ROI_MAG_MODE_UNIMPLEMENTED_REASON
    return None


def roi_point_mag_error(mags: Any, points: int) -> Optional[str]:
    """The reason a remembered-magnification list is unusable, or None.

    Shape before contents: a list of the wrong length is one sentence about
    the list, and only a list that lines up with the regions is worth checking
    value by value. ``None`` entries are the point of the list — they are the
    regions Run-this-again has nothing to reload.
    """
    if mags is None:
        return None
    if not isinstance(mags, (list, tuple)):
        return (
            "point_mag must be a list of remembered magnifications, got "
            f"{type(mags).__name__}"
        )
    if len(mags) != points:
        return (
            f"point_mag holds {len(mags)} magnifications for {points} regions "
            "— one per region, null where none is remembered"
        )
    low, high = ROI_MAG_RANGE
    for value in mags:
        if value is None:
            continue
        if not is_number(value) or not (low <= float(value) <= high):
            return (
                f"point_mag must hold null or a magnification between {low:g} "
                f"and {high:g}, got {value!r}"
            )
    return None


def normalize_roi(params: dict[str, Any]) -> tuple[float, float, float, float]:
    x0, x1 = float(params["x0_px"]), float(params["x1_px"])
    y0, y1 = float(params["y0_px"]), float(params["y1_px"])
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    return x0, y0, x1, y1


def scan_shape_for(params: dict[str, Any]) -> tuple[int, int]:
    width = params.get("scan_w")
    height = params.get("scan_h")
    return (
        DEFAULT_SCAN_SIDE if height is None else int(height),
        DEFAULT_SCAN_SIDE if width is None else int(width),
    )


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
        elif isinstance(value, (list, tuple)) and _depth < 1:
            clean[name] = [
                v for v in list(value)[:MAX_LIST_ITEMS] if is_number(v)
            ]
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

    ``on_kernel_change`` is called after the kernel badge has been broadcast,
    told whether the badge went back to *attached*. The browser drops a
    workflow's handoff card while the badge says detached, so what the server
    caches for those cards has to be re-stated behind the badge that makes it
    believable again — and dropped outright when the kernel that produced it
    has been replaced, because its workflows do not exist in the new one.
    """

    def __init__(
        self,
        broadcast: Optional[Callable[[dict[str, Any]], None]] = None,
        on_kernel_change: Optional[Callable[[bool], None]] = None,
    ):
        self.broadcast: Callable[[dict[str, Any]], None] = broadcast or (lambda _m: None)
        self.on_kernel_change: Callable[[bool], None] = (
            on_kernel_change or (lambda _reattached: None)
        )
        self.pen: Optional[dict[str, Any]] = None
        self.capabilities: dict[str, bool] = {}
        self.dose: dict[str, Any] = {"auto_stop_in_sec": None, "beam_on": False}
        # Whether the relay loop is currently acquiring. False until a kernel
        # says otherwise: with nothing attached there is no live view, and a
        # browser that opened before the notebook did must not be told there
        # is one.
        self.live = False
        self.sample_id: Optional[str] = None
        self.disk: Optional[dict[str, Any]] = None
        self.disk_checked: Optional[float] = None
        self._disk_probe: Optional[Any] = None
        self.busy: Optional[dict[str, Any]] = None
        self.busy_until: Optional[float] = None
        self.teach_awaiting = False
        self.commands: deque[dict[str, Any]] = deque(maxlen=AUDIT_RING)
        self.queue: deque[dict[str, Any]] = deque()
        self._priority_queued = 0
        self.ending = False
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

    def busy_message(self) -> dict[str, Any]:
        return {"type": "busy", "busy": None if self.busy is None else dict(self.busy)}

    def live_message(self) -> dict[str, Any]:
        return {"type": "live", "on": self.live}

    def kernel_message(self) -> dict[str, Any]:
        return {
            "type": "kernel",
            "attached": self.kernel_attached,
            "kernel_id": self.kernel_id,
        }

    def sample_message(self) -> dict[str, Any]:
        return {"type": "sample", "sample_id": self.sample_id}

    def disk_message(self) -> dict[str, Any]:
        return {
            "type": "disk",
            "disk": None if self.disk is None else dict(self.disk),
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

    def _pen_veto(self, session: Any) -> Optional[str]:
        if self.pen is None:
            return NO_PEN_REASON
        bound = self.pen.get("session")
        if bound is not None and _optional_text(session, MAX_CLIENT_REF) != bound:
            return OTHER_SESSION_REASON
        return None

    # -- the session: sample id, disk, pause and end -----------------------

    def set_sample_id(
        self, sample_id: Any, session: Any = None
    ) -> tuple[int, dict[str, Any]]:
        reason = self._pen_veto(session)
        clean: Optional[str] = None
        if sample_id is not None:
            clean = _text(sample_id, "", MAX_TEXT)
            if reason is None:
                try:
                    validate_sample_id(clean)
                except ValueError as exc:
                    reason = f"invalid sample id — {exc}"
        if reason is not None:
            return 409, {
                "error": "sample id rejected",
                "reason": reason,
                "sample_id": self.sample_id,
            }
        if clean != self.sample_id:
            self.sample_id = clean
            self.broadcast(self.sample_message())
        return 200, {"sample_id": self.sample_id}

    def _clear_sample_id(self) -> None:
        if self.sample_id is not None:
            self.sample_id = None
            self.broadcast(self.sample_message())

    def refresh_disk(
        self, now: Optional[float] = None, force: bool = False
    ) -> Optional[dict[str, Any]]:
        # statvfs on a hung network mount can block for minutes, and this is
        # called from the async control plane — so the probe runs in a thread
        # and every caller gets the cached reading immediately. An in-flight
        # probe is never joined and never doubled: one hung mount must cost at
        # most one thread, not one per caller.
        now = time.monotonic() if now is None else now
        if self._disk_probe is not None and not self._disk_probe.done():
            return self.disk
        if (
            not force
            and self.disk_checked is not None
            and now - self.disk_checked < DISK_REFRESH_SECONDS
        ):
            return self.disk
        self.disk_checked = now
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self._note_disk(disk_status())
        else:
            self._disk_probe = loop.create_task(self._probe_disk())
        return self.disk

    async def _probe_disk(self) -> None:
        try:
            disk = await asyncio.to_thread(disk_status)
        except Exception:  # noqa: BLE001 — a mount that answers with anything
            return
        self._note_disk(disk)

    def _note_disk(self, disk: Optional[dict[str, Any]]) -> None:
        if disk != self.disk:
            self.disk = disk
            self.broadcast(self.disk_message())

    def pause(
        self,
        *,
        latest_frame_id: Optional[int],
        latest_frame_age: Optional[float],
        frame_id: Any = None,
        holder: Any = None,
        holder_kind: Any = None,
        session: Any = None,
        client_ref: Any = None,
    ) -> tuple[int, dict[str, Any]]:
        steps: list[dict[str, Any]] = []
        codes: list[int] = []
        for step, (kind, params) in enumerate(PAUSE_STEPS, start=1):
            code, body = self.submit(
                kind,
                dict(params),
                frame_id,
                latest_frame_id=latest_frame_id,
                latest_frame_age=latest_frame_age,
                holder=holder,
                holder_kind=holder_kind,
                session=session,
                client_ref=_step_ref(client_ref, step),
                priority=True,
            )
            codes.append(code)
            steps.append({"kind": kind, "code": code, **body})
        # Any queued step is a success: Themis has no remote blank route, and
        # requiring every step would make Pause permanently fail there. The
        # per-step codes let the UI say "scan stopped, beam not blanked".
        if 200 in codes:
            return 200, {
                "steps": steps,
                "cancelled": self._cancel_queued(CANCELLED_BY_PAUSE_REASON),
            }
        return 409, {
            "error": "pause refused",
            "reason": steps[0].get("reason"),
            "steps": steps,
        }

    async def end_session(
        self,
        *,
        latest_frame_id: Optional[int],
        latest_frame_age: Optional[float],
        frame_id: Any = None,
        holder: Any = None,
        holder_kind: Any = None,
        session: Any = None,
        client_ref: Any = None,
        timeout: Optional[float] = None,
    ) -> tuple[int, dict[str, Any]]:
        reason = self._pen_veto(session)
        if reason is not None:
            return 409, {"error": "session not ended", "reason": reason}
        steps: list[dict[str, Any]] = []
        if not self.kernel_attached:
            # With no relay polling, nothing executes through the companion,
            # and holding the pen hostage to a dead kernel would lock the
            # console — so the session still ends. The step is reported
            # rather than omitted: the operator must know nothing was aborted.
            steps.append(
                {"kind": "abort_workflow", "code": 409, "reason": NO_KERNEL_REASON}
            )
            return self._release(steps, [])
        code, body = self.submit(
            "abort_workflow",
            {},
            frame_id,
            latest_frame_id=latest_frame_id,
            latest_frame_age=latest_frame_age,
            holder=holder,
            holder_kind=holder_kind,
            session=session,
            client_ref=_step_ref(client_ref, 1),
            priority=True,
        )
        steps.append({"kind": "abort_workflow", "code": code, **body})
        if code != 200:
            return self._release(steps, [])
        # Intake closes for the duration: flushing the queue cannot recall a
        # row the kernel has already taken, so nothing new may enter it while
        # the abort confirms. Cleared on every exit, including a raised one.
        self.ending = True
        try:
            return await self._end_when_aborted(
                body["id"], steps, session=session, timeout=timeout
            )
        finally:
            self.ending = False

    async def _end_when_aborted(
        self,
        cmd_id: str,
        steps: list[dict[str, Any]],
        *,
        session: Any,
        timeout: Optional[float],
    ) -> tuple[int, dict[str, Any]]:
        cancelled = self._cancel_queued(CANCELLED_BY_END_REASON)
        # The pen is held until the abort is terminal: releasing first would
        # let another holder take control while the old workflow is still
        # driving the scope. Every 409 below leaves pen and sample id
        # untouched — the session did not end. The rev snapshot is the
        # identity check for the wait: if the pen expires, is stolen, or a
        # sibling end request wins while the abort confirms, this request must
        # not clear the next holder's pen.
        held = self.pen_rev
        status = await self._settled(
            cmd_id, END_ABORT_SECONDS if timeout is None else timeout
        )
        row = self._row_of(cmd_id)
        if row is not None:
            steps[-1]["status"] = row.get("status")
            if row.get("reason"):
                steps[-1]["reason"] = row["reason"]
        refusal: Optional[str] = None
        if status is None:
            refusal = ABORT_PENDING_REASON
        elif status == "error":
            refusal = _joined(ABORT_FAILED_REASON, steps[-1].get("reason"))
        elif self._pen_veto(session) is not None or self.pen_rev != held:
            refusal = PEN_CHANGED_REASON
        if refusal is not None:
            return 409, {
                "error": "session not ended",
                "reason": refusal,
                "steps": steps,
                "cancelled": cancelled,
            }
        return self._release(steps, cancelled)

    def _release(
        self, steps: list[dict[str, Any]], cancelled: list[str]
    ) -> tuple[int, dict[str, Any]]:
        # Cancelled again on purpose: a command that got in before intake
        # closed would otherwise survive into the released-pen world.
        cancelled = cancelled + self._cancel_queued(CANCELLED_BY_END_REASON)
        released = dict(self.pen) if self.pen is not None else None
        self._clear_sample_id()
        self._clear_pen()
        self.broadcast(self.pen_message())
        return 200, {
            "pen": self.pen,
            "rev": self.pen_rev,
            "released": released,
            "steps": steps,
            "cancelled": cancelled,
        }

    def _cancel_queued(self, reason: str) -> list[str]:
        # The priority head (the composite's own steps) is kept; everything
        # behind it is rejected and broadcast like any other decision. The
        # verdict is stamped on the row this queue holds rather than looked up
        # by id: the queue is unbounded and the audit ring is not, so a row
        # queued long enough ago may no longer be in the ring to find.
        keep: deque[dict[str, Any]] = deque()
        cancelled: list[dict[str, Any]] = []
        for index, row in enumerate(self.queue):
            if index < self._priority_queued:
                keep.append(row)
            else:
                cancelled.append(row)
        self.queue = keep
        if not self.queue:
            self.queued.clear()
        for row in cancelled:
            row["status"] = "rejected"
            row["reason"] = reason
            self.command_taker.pop(row["id"], None)
            self.broadcast({"type": "command", "row": row})
        return [row["id"] for row in cancelled]

    async def _settled(self, cmd_id: str, timeout: float) -> Optional[str]:
        deadline = time.monotonic() + max(0.0, float(timeout))
        while True:
            row = self._row_of(cmd_id)
            status = None if row is None else row.get("status")
            if status in TERMINAL_STATUS:
                return status
            if time.monotonic() >= deadline:
                return None
            await asyncio.sleep(SETTLE_POLL_SECONDS)

    def _row_of(self, cmd_id: str) -> Optional[dict[str, Any]]:
        for row in reversed(self.commands):
            if row["id"] == cmd_id:
                return row
        return None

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

    def set_busy(self, state: Any, now: Optional[float] = None) -> None:
        """Adopt a kernel's busy declaration from the state topic.

        ``{"busy": true, "command", "cmd_id", "expected_s"}`` announces that
        the attend loop is about to block on a command and will be silent for
        roughly ``expected_s``; ``{"busy": false}`` takes it back. The
        declaration buys the kernel
        ``expected_s * BUSY_EXPECTED_SLACK + BUSY_GRACE_MARGIN`` of leash
        (capped at MAX_BUSY_GRACE_ESTIMATED) before ``expire_kernel`` treats
        its silence as death; an absent estimate degrades to the bare margin
        (capped at MAX_BUSY_GRACE).
        """
        if not isinstance(state, dict):
            return
        if not state.get("busy"):
            self.clear_busy()
            return
        now = time.monotonic() if now is None else now
        expected = state.get("expected_s")
        try:
            expected = None if expected is None else float(expected)
        except (TypeError, ValueError):
            expected = None
        if expected is None or not math.isfinite(expected) or expected < 0.0:
            expected = None
        if expected is None:
            grace = min(MAX_BUSY_GRACE, BUSY_GRACE_MARGIN)
        else:
            grace = min(
                MAX_BUSY_GRACE_ESTIMATED,
                expected * BUSY_EXPECTED_SLACK + BUSY_GRACE_MARGIN,
            )
        busy = {
            "command": _text(state.get("command"), "command"),
            "cmd_id": _optional_text(state.get("cmd_id"), MAX_CLIENT_REF),
            "expected_s": expected,
            "since": time.time(),
        }
        self.busy_until = now + grace
        if busy != self.busy:
            self.busy = busy
            self.broadcast(self.busy_message())

    def set_teach(self, state: Any) -> None:
        # The kernel is blocked inside the review callback and cannot be asked
        # anything, so the teach status flowing past on its way to the browser
        # is the companion's only evidence that an anchor is open. The flag is
        # a veto input, not browser state — no broadcast, no snapshot field.
        if not isinstance(state, dict):
            return
        self.teach_awaiting = state.get("status") == "awaiting"

    def clear_busy(self) -> None:
        self.busy_until = None
        if self.busy is not None:
            self.busy = None
            self.broadcast(self.busy_message())

    def busy_holds(self, now: Optional[float] = None) -> bool:
        if self.busy_until is None:
            return False
        now = time.monotonic() if now is None else now
        return now < self.busy_until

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
        reattached = False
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
            reattached = True
        if changed:
            self.broadcast(self.kernel_message())
            self.on_kernel_change(reattached)
        return False

    def mark_kernel_lost(self, exclude: Optional[str] = None) -> list[dict[str, Any]]:
        """Terminate every command still marked ``executing``.

        Called when the relay that took them is displaced or goes silent. The
        companion cannot know whether the stage moved before the loop vanished,
        so the row is closed as an error that says exactly that rather than
        being left spinning forever in the browser — an audit trail with a
        permanently in-flight move is worse than one that admits the gap.
        """
        self.teach_awaiting = False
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
            # A declared-busy kernel is silent because it is working, not
            # because it is gone: an eds_map blocks the attend loop for its
            # whole duration. Honour the declaration up to its bounded grace;
            # past that, the declaration itself has expired and silence means
            # what it always meant.
            if self.busy_holds(now):
                return
            self.clear_busy()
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
        priority: bool = False,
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
        params = self._with_sample_id(kind, params)
        reason = self._veto(
            kind, params, frame_id, latest_frame_id, latest_frame_age, session,
            _optional_text(veto), priority,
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
        # Safety composites (pause, end-session) jump the queue: a stop must
        # not wait behind queued acquisitions. Priority rows keep their own
        # FIFO order at the head — `_priority_queued` marks where the next one
        # lands, and resets when `take_queued` drains everything.
        if priority:
            self.queue.insert(self._priority_queued, row)
            self._priority_queued += 1
        else:
            self.queue.append(row)
        self.queued.set()
        self.broadcast({"type": "command", "row": row})
        return 200, {"id": row["id"], "status": "queued"}

    def _with_sample_id(self, kind: str, params: Any) -> Any:
        if (
            kind not in RUN_KINDS
            or self.sample_id is None
            or not isinstance(params, dict)
            or _optional_text(params.get("sample_id"), MAX_TEXT) is not None
        ):
            return params
        return {**params, "sample_id": self.sample_id}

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
        priority: bool = False,
    ) -> Optional[str]:
        """Why this command must not run, or ``None``.

        Ordered so the operator hears the most actionable problem first: an
        unknown kind is a bug, no pen is one click away, the wrong session is
        another tab, a session already ending takes nothing new, no kernel
        needs the notebook, and staleness needs a fresh
        frame (except for the kinds in :data:`STALE_EXEMPT`, which are how you
        get one). Parameter parsing comes last of the cheap checks so the
        operator is not told about a malformed field on a command they were
        never allowed to send — with one exception after it, the
        drift-correction check, which is conditional on a parameter and so must
        not speak before that parameter is known to be well formed.
        """
        if kind not in COMMAND_KINDS:
            return f"unknown command kind {kind!r}"
        denied = self._pen_veto(session)
        if denied is not None:
            return denied
        if self.ending and not priority:
            return ENDING_REASON
        if not self.kernel_attached:
            return NO_KERNEL_REASON
        # While a teach anchor waits, the scope is blanked and not scanning:
        # no new frame will ever arrive, and the anchor frame on screen is the
        # current truth. Exempting the drive kinds is the handoff working as
        # designed — recentring against that frame is the whole job — and the
        # exemption dies with the wait (any other teach status, or kernel
        # loss, clears it).
        if kind not in STALE_EXEMPT and not (
            self.teach_awaiting and kind in TEACH_REVIEW_DRIVE_KINDS
        ):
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
        # After the parameters, not before: a malformed band_rows is a typo the
        # operator can fix, and hearing "this session cannot correct drift"
        # instead would send them looking at the microscope. Conditional on a
        # parameter rather than on the kind, so it cannot live in
        # CAPABILITY_FOR either — an uncorrected map is still perfectly
        # runnable on a session that cannot correct one.
        if (
            kind in DRIFT_CORRECT_KINDS
            and isinstance(params, dict)
            and params.get("drift_correct") is True
        ):
            if not self.capabilities.get("eds_map_bands", False):
                return DRIFT_NEEDS_BANDS_REASON
            if not self.capabilities.get("beam_calibrated", False):
                return DRIFT_NEEDS_CALIBRATION_REASON
        return None

    def take_queued(self, kernel_id: Any = None) -> list[dict[str, Any]]:
        """Hand the next queued command to the kernel and mark it executing.

        One row per poll, deliberately: rows the kernel has not taken yet can
        still be overtaken by a priority composite or cancelled by it, so the
        queue stays the ordering and cancellation authority until the moment
        a command actually executes.

        ``kernel_id`` is remembered per command so its result is still accepted
        after that relay has been displaced: whoever took the command is the
        only one who can say what happened to it.
        """
        kernel_id = _optional_text(kernel_id, MAX_CLIENT_REF)
        rows: list[dict[str, Any]] = []
        if self.queue:
            row = self.queue.popleft()
            row["status"] = "executing"
            if self._priority_queued:
                self._priority_queued -= 1
            if kernel_id is not None:
                if len(self.command_taker) > 2 * AUDIT_RING:
                    # Bounded like the ring it shadows: rows older than the
                    # audit trail cannot be reported against anyway.
                    self.command_taker.clear()
                self.command_taker[row["id"]] = kernel_id
            rows.append(row)
            self.broadcast({"type": "command", "row": row})
        if not self.queue:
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
            "busy": None if self.busy is None else dict(self.busy),
            "live": self.live,
            "sample_id": self.sample_id,
            "disk": None if self.disk is None else dict(self.disk),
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
            self.busy_message(),
            self.sample_message(),
            self.disk_message(),
        ]
        rows = list(self.commands)[-max(0, int(commands)):] if commands else []
        messages.extend({"type": "command", "row": row} for row in rows)
        return messages
