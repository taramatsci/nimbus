"""Guided first session for the nanobeam work on the F200.

Everything built for the alignment and the 4D-STEM capture rests on API
behaviour that has not been seen on the column yet. This walks through those
questions in a safe order -- read-only first, then small writes that are put
back -- and records one answer per step, so a booking produces answers rather
than improvisation.

    nimbus nbd-session --host <microscope-pc> [--out <dir>]
    nimbus nbd-session --plan next --kept-alignment <alignment_decisions.jsonl> \
        --baseline <normal_stem_baseline.json | earlier session.json> [--out <dir>]

``--plan first`` (default) is the 2026-11-16 session: the API questions, then
the recorded manual alignment. ``--plan next`` is the booking after it: read
back the alignment kept on the column, aligned-probe camera frames, one
camera-driven centring, the probe-size follow-up, return to normal STEM, and
a fresh normal-STEM baseline.

**Run with the operator at the console.** Every write asks first and goes
through ``OpticsSession``, so the step caps apply and the column is restored
(the manual-alignment step is the exception: it keeps a completed alignment,
as it would in use).

Each step appends to ``session.json`` in ``--out``; frames go beside it as
``.npy``. A step can be skipped, the session quit and restarted later: steps
already answered are not asked again.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

#: Every route the steps below use. A server missing any of them is stale.
ROUTES_USED = frozenset({
    "get_optics_state", "set_lens_flc", "release_lens_flc", "set_deflector",
    "get_function_mode", "select_function_mode", "get_screen_position",
    "get_beam_camera_settings", "acquire_beam_image", "get_detector_inserted",
    "insert_detector", "retract_detector", "acquire_haadf", "park_beam", "acquire_ed",
    "get_aperture", "set_aperture_hole",
})

#: Routes the ``next`` plan uses.
ROUTES_USED_NEXT = frozenset({
    "get_optics_state", "set_lens_flc", "release_lens_flc", "set_deflector",
    "get_function_mode", "select_function_mode", "get_screen_position",
    "acquire_beam_image", "get_instrument_state",
    # n07: the 4D-STEM route
    "acquire_haadf_mdp", "acquire_signal_at", "acquire_ed_at",
    "get_detector_inserted", "insert_detector", "retract_detector",
    "get_aperture", "set_aperture_hole",
})


class Stop(Exception):
    """The operator, or a precondition, ended the session."""


@dataclass
class Session:
    microscope: Any
    ask: Callable[[str], str]
    out: Path
    results: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.out.mkdir(parents=True, exist_ok=True)
        path = self.out / "session.json"
        if path.exists():
            self.results = json.loads(path.read_text())

    # --- talking to the operator ------------------------------------------------

    def say(self, text: str) -> None:
        print(text)

    def yes(self, question: str) -> bool:
        while True:
            reply = str(self.ask(f"{question} [y/n] ")).strip().lower()
            if reply in ("y", "yes"):
                return True
            if reply in ("n", "no"):
                return False
            if reply == "quit":
                raise Stop("quit by the operator")

    def text(self, question: str, default: str = "") -> str:
        reply = str(self.ask(f"{question}{f' [{default}]' if default else ''} ")).strip()
        if reply == "quit":
            raise Stop("quit by the operator")
        return reply or default

    def ready(self, instruction: str) -> None:
        """An operator action, confirmed before going on."""
        while True:
            reply = str(self.ask(f"{instruction}\n  'done' when ready, or 'quit': ")).strip().lower()
            if reply == "done":
                return
            if reply == "quit":
                raise Stop("quit by the operator")

    # --- recording ------------------------------------------------------------------

    def record(self, step: str, entry: dict[str, Any]) -> None:
        entry["recorded_utc"] = datetime.now(timezone.utc).isoformat()
        self.results[step] = entry
        (self.out / "session.json").write_text(
            json.dumps(self.results, indent=2, default=_plain), encoding="utf-8")

    def save_frame(self, name: str, image: Any) -> str:
        path = self.out / f"{name}.npy"
        np.save(path, np.asarray(image))
        return path.name


def _plain(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    if hasattr(value, "value"):
        return value.value
    return repr(value)


def _raw_screen(m: Any) -> Any:
    """The raw screen index from the server, not the client's mapping of it."""
    if hasattr(m, "_call"):
        return m._call("get_screen_position")
    position = m.get_screen_position()
    return getattr(position, "value", repr(position))


def _hex_lens(state: dict, name: str) -> dict:
    lens = state["lenses"][name]
    return {"value": hex(lens["value"]), "flc": lens["flc"]}


def _session(m: Any):
    from ..alignments.optics_session import OpticsSession

    return OpticsSession(m)


# --- the steps, in a safe order ---------------------------------------------------------


def s00_server(s: Session, routes: frozenset = ROUTES_USED) -> dict:
    build = getattr(s.microscope, "server_build", None)
    if build is None:
        return {"server_build": None, "note": "not a remote server (no build reported)"}
    problems = build.problems()
    missing = sorted(routes - build.routes) if build.routes else ["(no route list)"]
    entry = {"server_revision": build.server_revision, "client_revision": build.client_revision,
             "problems": problems, "missing_routes": missing}
    if missing:
        s.record("s00_server", {**entry, "status": "stale"})
        raise Stop(f"the server lacks {missing}: re-stage it from this branch first")
    if not build.client_revision:
        # 2026-11-26: n00 passed with client_revision null while pcstem44 ran a
        # stale site-packages snapshot; the whole morning ran old code.
        s.record("s00_server", {**entry, "status": "stale", "why": "client has no revision"})
        raise Stop("the client reports no git revision, so it is not the checkout you "
                   "pulled. Check `python -c \"import nimbus; print(nimbus.__file__)\"` "
                   "is under the checkout; if not, `pip install -e <checkout>`, then "
                   "re-stage the server and restart")
    return entry


def s01_snapshot(s: Session) -> dict:
    m = s.microscope
    entry = {"optics": m.get_optics_state(), "function_mode": m.get_function_mode(),
             "screen_raw": _raw_screen(m),
             "capabilities": getattr(m, "declared_capabilities", None),
             "undetermined": getattr(m, "undetermined_capabilities", None)}
    if hasattr(m, "get_detector_inserted"):
        entry["haadf_inserted"] = m.get_detector_inserted()
    return entry


def s02_screen_index(s: Session) -> dict:
    """Which raw GetScreen value means down? The client assumes 0 = down, 2 = up."""
    s.ready("Lower the large screen fully (intercepting the beam).")
    down = _raw_screen(s.microscope)
    s.ready("Raise the large screen fully.")
    up = _raw_screen(s.microscope)
    mapping = getattr(type(s.microscope), "SCREEN_POSITIONS", None)
    return {"raw_when_down": down, "raw_when_up": up,
            "client_assumes": {str(k): getattr(v, "value", repr(v)) for k, v in (mapping or {}).items()},
            "client_mapping_correct": (mapping is not None and down == 0 and up == 2)}


def s03_camera_settings(s: Session) -> dict:
    m = s.microscope
    from ..microscopes.capabilities import has_capability

    if has_capability(m, "beam_camera") is False:
        return {"status": "not configured",
                "next": "restart the server with --beam-camera \"Screen Camera\" "
                        "--beam-camera-package detector, then rerun this step"}
    return m.get_beam_camera_settings()


def s04_camera_frame(s: Session) -> dict:
    m = s.microscope
    s.ready("STEM ALIGN, lowest beam intensity, the probe on the LOWERED screen.")
    exposure = float(s.text("Exposure in seconds?", "0.01"))
    reply = m.acquire_beam_image(exposure)
    image = np.asarray(reply["image"])
    from ..processing.probe_metrics import locate_spot

    spot = locate_spot(image)
    full = np.iinfo(image.dtype).max if image.dtype.kind in "ui" else None
    return {
        "frame": s.save_frame("screen_camera_frame", image),
        "shape": list(image.shape), "dtype": str(image.dtype),
        "min": float(image.min()), "max": float(image.max()),
        "saturated_fraction": float(np.mean(image >= full)) if full else None,
        "exposure_readback_s": reply.get("exposure_s"),
        "screen_before": reply.get("screen_position_before"),
        "screen_after": reply.get("screen_position"),
        "probe_found": {"x": spot.x, "y": spot.y, "sigma": spot.sigma_major,
                        "confidence": spot.confidence},
        "operator_frame_shows_screen": s.yes("Does the saved frame show the screen and the probe?"),
        "operator_screen_moved": s.yes("Did the screen move when the camera started?"),
    }


def _mode_readouts(m: Any) -> dict:
    """What the archive would record for the mode-dependent fields, and why.

    Answers two open questions per mode: whether ALIGN's magnification and
    camera length are kept out of the record, and what GetProbeMode reads in
    STEM (quoted in the probe_mode reason, since it is not archived there).
    """
    if not hasattr(m, "get_instrument_state"):
        return {"status": "no instrument state"}
    state = m.get_instrument_state()
    why = state.get("_unavailable") or {}
    fields = ("imaging_mode", "function_mode", "probe_mode", "magnification", "camera_length")
    return {f: {"value": state.get(f), "unavailable": why.get(f)} for f in fields}


def s05_mode_switch(s: Session) -> dict:
    m = s.microscope
    trips = []
    for name in ("Alignment", "MAG", "Alignment"):
        t0 = time.monotonic()
        reply = m.select_function_mode(name, settle_s=0.0)
        seconds = round(time.monotonic() - t0, 3)
        trips.append({"to": name, "reply": reply, "seconds": seconds,
                      "readouts": _mode_readouts(m)})
    settle = s.text("By eye, how many seconds until the probe/image stopped changing after a switch?", "")
    return {"switches": trips, "operator_settle_s": settle}


def s06_flc_writes(s: Session) -> dict:
    m = s.microscope
    out = {}
    with _session(m) as optics:
        optics.select_function_mode("Alignment", why="nbd-session FLC writes")
        for lens in ("CL1", "CL2", "CL3"):
            if not s.yes(f"Write {lens} +0x10 through FLC (then Reset)?"):
                continue
            before = _hex_lens(optics.state(), lens)
            optics.nudge_lens(lens, 0x10, why="nbd-session")
            written = _hex_lens(optics.state(), lens)
            panel = s.yes(f"Does the FLC dialogue show {lens} = {written['value']}?")
            optics.release_lens(lens, why="nbd-session")
            released = _hex_lens(optics.state(), lens)
            out[lens] = {"before": before, "written": written, "panel_agrees": panel,
                         "released": released, "back_to_start": released == before}
        if s.yes("Rock OLf +0x10 through FLC and release it?"):
            before = _hex_lens(optics.state(), "OLf")
            with optics.olf_rocked(+0x10, why="nbd-session"):
                rocked = _hex_lens(optics.state(), "OLf")
            released = _hex_lens(optics.state(), "OLf")
            out["OLf"] = {"before": before, "rocked": rocked, "released": released,
                          "release_returns_to_panel_value": released == before}
    out["restore_complete"] = optics.restore_report.complete
    return out


def s07_flc_per_mode(s: Session) -> dict:
    """Is a lens's FLC value shared by ALIGN and MAG, or kept per mode?

    Answered on the F200 on 2026-11-16: **shared** (one register per lens).
    Kept so the question can be re-asked on another instrument; the step
    reports the model it observes rather than passing or failing on one.
    """
    if not s.yes("Test whether FLC values are per mode (CM +0x10 in ALIGN, +0x20 in MAG)?"):
        return {"status": "skipped by operator"}
    with _session(s.microscope) as optics:
        optics.select_function_mode("Alignment")
        start = optics.state()["lenses"]["CM"]["value"]
        optics.nudge_lens("CM", 0x10)
        optics.select_function_mode("MAG")
        mag_after_align_write = _hex_lens(optics.state(), "CM")
        optics.nudge_lens("CM", 0x20)
        optics.select_function_mode("Alignment")
        align_after_mag_write = _hex_lens(optics.state(), "CM")
        optics.release_lens("CM")
        optics.select_function_mode("MAG")
        mag_after_align_release = _hex_lens(optics.state(), "CM")
    shared = (mag_after_align_write == {"value": hex(start + 0x10), "flc": True}
              and align_after_mag_write == {"value": hex(start + 0x30), "flc": True}
              and not mag_after_align_release["flc"])
    per_mode = (not mag_after_align_write["flc"]
                and align_after_mag_write == {"value": hex(start + 0x10), "flc": True}
                and mag_after_align_release["flc"])
    return {"mag_after_align_write": mag_after_align_write,
            "align_after_mag_write": align_after_mag_write,
            "mag_after_align_release": mag_after_align_release,
            "model": "shared" if shared else "per_mode" if per_mode else "neither",
            "restore_complete": optics.restore_report.complete}


def s08_deflectors(s: Session) -> dict:
    out = {}
    with _session(s.microscope) as optics:
        for mode, knob in (("Alignment", "BA2"), ("Alignment", "CL_STIG"), ("MAG", "PLA")):
            if not s.yes(f"Write {knob} X +1 in {mode} (then back)?"):
                continue
            optics.select_function_mode(mode)
            before = optics.state()["deflectors"][knob]
            optics.nudge_deflector(knob, dx=1, why="nbd-session")
            after = optics.state()["deflectors"][knob]
            panel = s.yes(f"Does the panel show {knob} = {after[0]:04X}/{after[1]:04X}?")
            optics.nudge_deflector(knob, dx=-1, why="nbd-session")
            out[knob] = {"before": [hex(v) for v in before], "after": [hex(v) for v in after],
                         "panel_agrees": panel}
    out["restore_complete"] = optics.restore_report.complete
    return out


def s09_probe_size(s: Session) -> dict:
    if not s.yes("Put CL1 and CL2 under FLC (+0x10), then you press probe size?"):
        return {"status": "skipped by operator"}
    with _session(s.microscope) as optics:
        optics.select_function_mode("Alignment")
        optics.nudge_lens("CL1", 0x10)
        optics.nudge_lens("CL2", 0x10)
        before = {n: _hex_lens(optics.state(), n) for n in ("CL1", "CL2")}
        s.ready("Press probe size once (any step), then set it back to where it was.")
        after = {n: _hex_lens(optics.state(), n) for n in ("CL1", "CL2")}
    return {"under_flc_before": before, "after_probe_size": after,
            "probe_size_releases_flc": all(not v["flc"] for v in after.values()),
            "restore_complete": optics.restore_report.complete}


def s10_haadf(s: Session) -> dict:
    m = s.microscope
    if not hasattr(m, "retract_detector"):
        return {"status": "no detector mechanics on this instrument"}
    if not s.yes("Retract and re-insert the HAADF, timing each move? (path below the specimen clear)"):
        return {"status": "skipped by operator"}
    start = bool(m.get_detector_inserted())
    moves = []
    for action in (("retract_detector", "insert_detector") if start
                   else ("insert_detector", "retract_detector")):
        t0 = time.monotonic()
        state = getattr(m, action)()
        moves.append({"call": action, "readback": state, "seconds": round(time.monotonic() - t0, 3)})
    settle = s.text("By eye/sound, how long after each call was the detector settled (s)?", "")
    return {"started_inserted": start, "moves": moves, "operator_settle_s": settle,
            "ended_as_started": bool(m.get_detector_inserted()) == start}


def s11_park_beam(s: Session) -> dict:
    m = s.microscope
    if not s.yes("Take a 128x128 survey, retract the HAADF, and park the beam at 3 points?"):
        return {"status": "skipped by operator"}
    start = bool(m.get_detector_inserted()) if hasattr(m, "get_detector_inserted") else None
    if start is False:
        m.insert_detector()
    survey = m.acquire_haadf(dwell=float(s.text("Survey dwell (s)?", "2e-6")), shape=(128, 128))
    if hasattr(m, "retract_detector"):
        m.retract_detector()
    half = 128 * survey.pixel_size_m / 2
    parks = []
    try:
        for fx, fy in ((0.0, 0.0), (0.5, 0.0), (0.0, -0.5)):
            t0 = time.monotonic()
            reply = m.park_beam((fx * half, fy * half))
            parks.append({"fraction": [fx, fy], "reply": reply,
                          "seconds": round(time.monotonic() - t0, 3)})
        moved = s.yes("Did the parked probe visibly move between the three points?")
    finally:
        if start and hasattr(m, "insert_detector"):
            m.insert_detector()
    return {"survey_pixel_size_m": survey.pixel_size_m, "parks": parks,
            "operator_saw_it_move": moved}


#: What s12 offers the camera by default. In the per-CM loop (2026-12-11) the
#: camera can judge the BA2 tilt on the OLf-condensed beam, the BA1 and PLA
#: centring, and the CA check (OLf rock). The CL3 focus is on the HAADF image
#: in MAG and the CL stigmator on the condensed spot: both the operator's for
#: now, so ``focus`` and ``stigmation`` do nothing in this procedure.
S12_CAMERA_DEFAULT = "centre,tilt,aperture"
#: The kinds the per-CM loop gives the camera to judge.
S12_CAMERA_KINDS = ("centre", "tilt", "aperture")

#: The knob each camera-judged kind writes, for asking its move limit.
_S12_LIMIT_KNOBS = {"centre": "BA1", "tilt": "BA2", "stigmation": "CL_STIG"}


def _decisions_path(out: Path) -> Path:
    """``alignment_decisions.jsonl``, or ``_2``, ``_3``... if a run already wrote it.

    One file per attempt: on 2026-12-04 a ``--redo`` that the operator aborted
    at once overwrote the log of the 45-minute attempt before it.
    """
    path = out / "alignment_decisions.jsonl"
    n = 1
    while path.exists():
        n += 1
        path = out / f"alignment_decisions_{n}.jsonl"
    return path


def _move_limits(s: Session, kinds: frozenset[str]) -> dict[str, int]:
    """The largest single write per knob the camera will move, asked once per run.

    A fixed first-run cap did not work on the column (BA2 0x70 needed ~12
    moves for a 6 px tilt, 2026-12-04), so the operator states it; the
    default is the first-run value and the ceiling ten times that.
    ``limit <counts>`` at any proposal changes it again mid-run.
    """
    from ..alignments.nanobeam.procedure import MAX_STEP_CAPS, _parse_counts
    from ..alignments.optics_session import STEP_CAPS

    caps = dict(STEP_CAPS)
    knobs = [_S12_LIMIT_KNOBS[k] for k in ("centre", "tilt", "stigmation") if k in kinds]
    if "centre" in kinds:
        knobs.append("PLA")   # 3.13 centres the beam with PLA, in ALIGN
    for knob in knobs:
        while True:
            reply = s.text(f"Largest single {knob} move per correction, in counts (decimal, or "
                           f"hex as 0x...; at most {MAX_STEP_CAPS[knob]})?", str(caps[knob]))
            counts = _parse_counts(reply)
            if counts is not None and 0 < counts <= MAX_STEP_CAPS[knob]:
                caps[knob] = counts
                break
            s.say(f"not a {knob} limit: 1 to {MAX_STEP_CAPS[knob]} counts")
    return caps


def _olf_rock(s: Session, kinds: frozenset[str]) -> int | None:
    """The OLf rock for the camera's CA check (3.11), asked once per run.

    None when the camera does not judge the aperture (the tilt is judged on
    the held, condensed beam and does not rock). The operator rocks "mostly in
    0x1000 steps" (2026-12-11); there is no fixed ceiling, the maximum OLf
    bounds it. ``rock <counts>`` at the step changes it again mid-run.
    """
    from ..alignments.nanobeam.procedure import _parse_counts
    from ..alignments.optics_session import OPERATOR_OLF_ROCK

    if "aperture" not in kinds:
        return None
    while True:
        reply = s.text("OLf rock for the aperture check, counts either side of the reference "
                       "(decimal, or hex as 0x...)?", hex(OPERATOR_OLF_ROCK))
        counts = _parse_counts(reply)
        if counts is not None and counts > 0:
            return counts
        s.say("not an OLf rock: a positive number of counts")


def _olf_max(s: Session) -> int:
    """The maximum OLf value, the operator's: no OLf write above it, and a condense
    left above it is handed back (user decision 2026-12-11: no fixed OLf limit).

    Asked every run, with OLf as it reads now; it must be above that reading,
    or nothing could be rocked or condensed upwards.
    """
    from ..alignments.nanobeam.procedure import _parse_counts

    olf = int(s.microscope.get_optics_state()["lenses"]["OLf"]["value"])
    while True:
        reply = s.text(f"Maximum OLf value (hex, e.g. 0x9017)? OLf reads {olf:#06x} now; nimbus "
                       "writes no OLf above the maximum, and you keep your condense at or "
                       "below it.", "").strip()
        if reply and not reply.lower().startswith("0x"):
            reply = "0x" + reply
        value = _parse_counts(reply) if reply else None
        if value is not None and olf < value <= 0xFFFF:
            return value
        s.say(f"a maximum OLf is a hex value above the current {olf:#06x}, at most 0xffff")


def _small_cla_hole(s: Session) -> int | None:
    """The CLA hole of the smallest condenser aperture, for nimbus to insert at SOP 6.6.

    None (the operator inserts it) when the server cannot move apertures or
    the operator answers 'hand'. The hole is not guessed: hole numbers and
    sizes differ per holder.
    """
    from ..microscopes.capabilities import has_capability

    m = s.microscope
    if not callable(getattr(m, "set_aperture_hole", None)) \
            or has_capability(m, "aperture_control") is False:
        return None
    while True:
        reply = s.text("nimbus takes the condenser aperture out at every CM (3.5) and puts it "
                       "back (3.10). Which CLA hole is the small (10 µm) aperture (1-4), or "
                       "'hand' to move it yourself?", "hand").strip().lower()
        if reply == "hand":
            return None
        if reply in ("1", "2", "3", "4"):
            return int(reply)
        s.say("a CLA hole is 1 to 4, or 'hand'")


def _camera_for(s: Session) -> tuple[Any, frozenset[str]]:
    """The Screen Camera observer and the step kinds it judges, or (None, {})."""
    from ..microscopes.capabilities import has_capability
    from ..alignments.nanobeam.procedure import CONTROLLER_KINDS
    from ..alignments.nanobeam.observers import CameraObserver

    m = s.microscope
    if not hasattr(m, "acquire_beam_image") or has_capability(m, "beam_camera") is False:
        s.say("No Screen Camera on this server: every judged step is yours, by hand.")
        return None, frozenset()
    while True:
        reply = s.text("Judge which steps on the Screen Camera? 'none', or kinds from "
                       f"{','.join(CONTROLLER_KINDS)}", S12_CAMERA_DEFAULT).replace(" ", "")
        if reply.lower() == "none":
            return None, frozenset()
        kinds = frozenset(k for k in reply.split(",") if k)
        unknown = sorted(kinds - set(CONTROLLER_KINDS))
        if not unknown:
            break
        s.say(f"not a camera-judged kind: {unknown}")
    exposure = {"probe": float(s.text("Probe exposure in s (ALIGN)?", "0.001"))}
    unused = sorted(kinds - set(S12_CAMERA_KINDS))
    if unused:
        s.say(f"{unused}: not judged by the camera in the per-CM loop (the operator does "
              "them); ignored.")
    return CameraObserver(m, exposure_s=exposure), kinds


def s12_manual_alignment(s: Session) -> dict:
    """The nanobeam alignment: nimbus makes the writes, and judges on the Screen
    Camera the steps the operator hands it; the operator judges the rest.

    The step id is kept from when every step was the operator's, so session
    files and ``--redo s12_manual_alignment`` keep working.
    """
    if not s.yes("Run the nanobeam alignment now (nimbus writes and records; you choose "
                 "which steps the camera judges)?"):
        return {"status": "skipped by operator"}
    from ..alignments.decision_records import DecisionLog
    from ..alignments.nanobeam.procedure import (PER_CM_FINAL, PER_CM_STEP, SUPERVISION,
                                                AlignmentEngine, per_cm_procedure)

    s.say("The per-CM loop (operator, 2026-12-11): start in MAG on the specimen after the "
          f"regular STEM alignment at CM 0. At each CM, {PER_CM_STEP:#x} apart: CM up and CL3 "
          "focus on the HAADF image in MAG; then in vacuum, in ALIGN: CA and HAADF out, rock "
          "OLf, condense with OLf, BA2/BA1 on that spot, OLf back, CA in and checked, PLA; "
          "then MAG and HAADF in.")
    target = int(s.text("Final CM (hex)?", f"{PER_CM_FINAL:x}"), 16)
    olf_max = _olf_max(s)
    camera, kinds = _camera_for(s)
    supervise = "off"
    if camera is not None:
        supervise = ""
        while supervise not in SUPERVISION:
            supervise = s.text("Supervise the camera: 'move' (approve each correction), "
                               "'step' (approve each step), or 'off'?", "move").lower()
    caps = _move_limits(s, kinds) if camera is not None else None
    rock = _olf_rock(s, kinds) if camera is not None else None
    small_cla = _small_cla_hole(s)
    log = DecisionLog()
    path = _decisions_path(s.out)
    try:
        result = AlignmentEngine(s.microscope, ask=s.ask, camera=camera, log=log,
                                 camera_for=kinds if camera is not None else None,
                                 supervise=supervise, step_caps=caps, olf_rock=rock,
                                 small_cla_hole=small_cla, olf_max=olf_max,
                                 # Beside the log, same attempt number:
                                 # alignment_decisions_2.jsonl <-> alignment_frames_2/
                                 frames_dir=path.with_name(
                                     path.stem.replace("decisions", "frames"))
                                 ).run(per_cm_procedure(final_cm=target))
    except BaseException as exc:   # Ctrl-C too
        # The log is the record of what was done to the column; a failure is
        # exactly when it is needed. Written, then the failure goes on.
        log.write_jsonl(path)
        s.say(f"[s12] the alignment failed; its decisions are in {path}")
        exc.nbd_saved = {"decisions": path.name}
        raise
    log.write_jsonl(path)
    judged = {}
    for record in result.log.records:
        if record.decision == "step done" and "judged_by" in record.reasoning:
            judged[record.step] = record.reasoning["judged_by"]
    return {"completed": result.completed, "reason": result.reason,
            "stopped_at": result.stopped_at, "decisions": path.name,
            "procedure": "per_cm_loop_2026-12-11",
            "final_cm": hex(target), "olf_max": hex(olf_max),
            "camera_for": sorted(kinds), "supervise": supervise,
            "move_limits": ({k: caps[k] for k in sorted(set(_S12_LIMIT_KNOBS.values()) | {"PLA"})}
                            if caps else None),
            "olf_rock": hex(rock) if rock is not None else None,
            "small_cla_hole": small_cla,
            "judged_by_camera": sorted(k for k, v in judged.items() if v == "camera"),
            "judged_by_operator": sorted(k for k, v in judged.items() if v == "operator"),
            "kept": bool(result.restore_report and result.restore_report.kept)}


def s13_tiny_scan(s: Session) -> dict:
    if not s.yes("Run a 4x4 point-by-point 4D-STEM scan (fires TVCAM_B, moves the HAADF)?"):
        return {"status": "skipped by operator"}
    from ..experiments.pointwise_4dstem import run_pointwise_4dstem

    result = run_pointwise_4dstem(
        s.microscope,
        sample_id=s.text("Sample id?", ""),
        scan_shape=(4, 4),
        step_m=float(s.text("Step (m)?", "10e-9")),
        ed_exposure=float(s.text("Pattern exposure (s)? Start at the shortest.", "0.0172")),
        survey_dwell=float(s.text("Survey dwell (s)?", "2e-6")),
        survey_shape=(256, 256),
        ed_binning=int(s.text("Camera binning?", "2")),
        # No drift re-survey: on JEOL the scan runs on the MDP LUT with one
        # survey (user decision 2026-11-16); drift is not built there yet.
    )
    seconds = result.seconds_per_point[np.isfinite(result.seconds_per_point)]
    return {"done": int(result.done.sum()), "cube_shape": list(result.cube_shape),
            "seconds_per_point": {"median": float(np.median(seconds)), "max": float(seconds.max())},
            "run_directory": str(result.directory), "drift_log": result.drift_log}


# --- the next booking (after 2026-11-16) ---------------------------------------------
#
# The column was left in quasi-parallel STEM with the alignment kept under FLC.
# Settings the next steps need are on the Session as ``options`` (from the CLI).


def _options(s: Session) -> dict:
    """The session's options, as a dict a step may also write to (r01 does)."""
    if getattr(s, "options", None) is None:
        s.options = {}
    return s.options


def n00_server(s: Session) -> dict:
    return s00_server(s, routes=ROUTES_USED_NEXT)


def _expected_from_decisions(path: str | Path) -> dict | None:
    """The optics at the end of a recorded alignment (its ``end`` record)."""
    end = None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            if record.get("step") == "end":
                end = record
    return (end or {}).get("state_before")


def _compare(expected: dict, now: dict) -> dict:
    out = {}
    for name, want in (expected.get("lenses") or {}).items():
        have = (now.get("lenses") or {}).get(name)
        if have != want:
            out["lens:" + name] = {"kept": _hex_dict(want), "now": _hex_dict(have)}
    for name, want in (expected.get("deflectors") or {}).items():
        have = (now.get("deflectors") or {}).get(name)
        if list(have or []) != list(want):
            out["deflector:" + name] = {"kept": [hex(v) for v in want],
                                        "now": [hex(v) for v in (have or [])]}
    return out


def _hex_dict(lens: dict | None) -> dict | None:
    return None if lens is None else {"value": hex(lens["value"]), "flc": lens["flc"]}


def n01_kept_alignment(s: Session) -> dict:
    """Read the alignment left on the column and compare it with how it was left."""
    m = s.microscope
    m.select_function_mode("Alignment", settle_s=0.0)
    align = m.get_optics_state()
    m.select_function_mode("MAG", settle_s=0.0)
    mag = m.get_optics_state()
    m.select_function_mode("Alignment", settle_s=0.0)
    entry = {"optics": align, "optics_mag": mag,
             "under_flc": sorted(n for n, lens in align["lenses"].items() if lens.get("flc"))}
    path = _options(s).get("kept_alignment")
    if not path:
        entry["compared"] = "no --kept-alignment given"
        return entry
    expected = _expected_from_decisions(path)
    if not expected:
        entry["compared"] = f"no 'end' record in {path}"
        return entry
    differences = _compare(expected, align)
    entry.update(compared=str(path), differences=differences,
                 alignment_intact=not any(k.startswith("lens:") for k in differences))
    if differences:
        s.say("  differences from the kept alignment: " + ", ".join(sorted(differences)))
    return entry


def n02_aligned_probe_frames(s: Session) -> dict:
    """Screen Camera frames of the aligned probe: ground truth for the observer."""
    m = s.microscope
    from ..processing.probe_metrics import infer_full_scale, locate_spot

    s.ready("STEM ALIGN, HAADF out, the probe on the LOWERED screen.")
    m.select_function_mode("Alignment", settle_s=2.5)
    exposures = [float(v) for v in s.text("Exposures in ms?", "10,50,200").split(",") if v.strip()]
    frames = {}
    for ms in exposures:
        reply = m.acquire_beam_image(ms / 1000.0)
        image = np.asarray(reply["image"])
        spot = locate_spot(image)
        full = infer_full_scale(image)
        readback = reply.get("exposure_s")
        reached = readback is None or abs(float(readback) * 1000.0 - ms) <= 0.05 * ms
        frames[f"{ms:g}ms"] = {
            "frame": s.save_frame(f"aligned_probe_{ms:g}ms", image),
            "exposure_readback_s": readback,
            # 2026-11-20: 200 ms was asked and 50 ms taken; the request is not
            # the record, and a suggestion built on it was wrong.
            "exposure_reached": bool(reached),
            "max": float(image.max()),
            "full_scale": full,
            "saturated_fraction": spot.saturated_fraction,
            "saturated_pixels": int(np.sum(image >= full)) if full else None,
            "probe": {"x": spot.x, "y": spot.y, "sigma_major": spot.sigma_major,
                      "ellipticity": spot.ellipticity, "confidence": spot.confidence},
        }
    # The longest exposure that was really taken and neither saturates nor
    # loses the probe: the most signal the camera observer can use.
    usable = [k for k in frames if frames[k]["exposure_reached"]
              and not frames[k]["saturated_pixels"]
              and frames[k]["probe"]["confidence"] >= 0.5]
    best = max(usable, key=lambda k: float(k[:-2])) if usable else None
    out = {"frames": frames, "suggested_probe_exposure": best,
           "frame_shape": list(np.asarray(reply["image"]).shape) if exposures else None}
    if best is None:
        out["advice"] = ("every frame saturated or missed its exposure: try shorter "
                         "exposures (e.g. 1,2,5 ms) or less current")
    return out


def n03_camera_centre(s: Session) -> dict:
    """One camera-driven step: centre the probe with BA1 (SOP 6.2 / 6.4)."""
    if not s.yes("Centre the probe with BA1 from the camera (nimbus measures and writes)?"):
        return {"status": "skipped by operator"}
    from ..alignments.nanobeam.controllers import centre
    from ..alignments.decision_records import DecisionLog
    from ..alignments.nanobeam.observers import CameraObserver

    m = s.microscope
    exposure = float(s.text("Probe exposure in s?", "0.05"))
    log = DecisionLog()
    with _session(m) as optics:
        optics.select_function_mode("Alignment", why="camera-driven centring")
        result = centre(optics, CameraObserver(m, exposure_s={"probe": exposure}), log)
        keep = result.converged and s.yes(
            f"{result.reason}. Keep the centred position (n = restore BA1)?")
        if keep:
            optics.keep()
    path = log.write_jsonl(s.out / "camera_centre_decisions.jsonl")
    return {"converged": result.converged, "iterations": result.iterations,
            "reason": result.reason, "handover": result.handover, "kept": keep,
            "decisions": path.name,
            "restore_complete": bool(optics.restore_report and optics.restore_report.complete)}


#: How many more times n04 asks for the probe size back before it stops.
N04_RETURN_TRIES = 3


def n04_probe_size_follow_up(s: Session) -> dict:
    """What pressing probe size does while CL1/CL2 are under FLC.

    2026-11-16: after pressing and returning, CL1/CL2 read their FLC values,
    yet the probe visibly changed during the press. Read *at* the other size.
    """
    m = s.microscope
    names = ("CL1", "CL2", "CL3", "CM")

    def read():
        state = m.get_optics_state()
        out = {n: _hex_lens(state, n) for n in names}
        out["SPOT_A"] = [hex(v) for v in state["deflectors"].get("SPOT_A", [])]
        out["spot_size_index"] = state.get("spot_size_index")
        return out

    if not s.yes("Read the condenser before, AT another probe size, and after returning?"):
        return {"status": "skipped by operator"}
    m.select_function_mode("Alignment", settle_s=0.0)
    before = read()
    original = s.text("Which probe size is set now (panel number)?", "1")
    s.ready("Press probe size to a different value and LEAVE it there.")
    at_other = read()
    seen = s.text("What did the probe do on the screen?", "")
    s.ready(f"Set probe size back to {original}.")
    after = read()
    # The operator's "done" is a claim; the read-back is the check. On
    # 2026-11-26 n04 finished with the spot left at index 4, and the next step
    # ran on the wrong probe size.
    tries = 0
    while after["spot_size_index"] != before["spot_size_index"]:
        tries += 1
        if tries > N04_RETURN_TRIES:
            raise Stop(
                f"n04: the spot size still reads index {after['spot_size_index']}, not "
                f"{before['spot_size_index']} as it started. Set probe size back to "
                f"{original} by hand before going on; the condenser is not as it was.")
        s.say(f"  the spot size reads index {after['spot_size_index']}, but it started at "
              f"{before['spot_size_index']}")
        s.ready(f"Probe size is not back yet: set it to {original}.")
        after = read()
    changed = sorted(k for k in before if before[k] != at_other[k])
    return {"before": before, "at_other_size": at_other, "after_return": after,
            "changed_at_other_size": changed, "back_as_before": after == before,
            "operator_saw": seen}


def n05_return_to_normal(s: Session) -> dict:
    """SOP 6.11: release FLC, deflectors to the normal-STEM baseline."""
    from ..alignments.nanobeam.normal_stem import load_baseline, return_to_normal_stem

    path = _options(s).get("baseline")
    if not path and (s.out / "normal_stem_baseline_start.json").exists():
        # r01 ran in an earlier invocation of this session: its file is the
        # baseline (2026-11-20 -- a restarted session skips r01 as done).
        path = str(s.out / "normal_stem_baseline_start.json")
    if not path:
        # Stop, not a quiet status: on 2026-11-20 this returned a status, the
        # session went on to n06, and the column was left aligned under FLC
        # while the operator believed it normal.
        raise Stop(
            "n05 has NO normal-STEM baseline, so the column is NOT being returned "
            "to normal and is still aligned (lenses under FLC). Give --baseline "
            "<normal_stem_baseline_start.json>, or reset FLC and the deflectors "
            "by hand before anyone else uses the microscope.")
    baseline = load_baseline(path)
    s.say(f"  baseline from {baseline.get('source')}; modes {sorted(baseline.get('modes', {}))}")
    if not s.yes("Return to normal STEM now (releases the alignment)?"):
        return {"status": "skipped by operator"}
    report = return_to_normal_stem(s.microscope, baseline, ask=s.ask)
    if not report.get("complete"):
        s.say(f"  WARNING: the column does not read back as the baseline: "
              f"{report.get('mismatches')}. Check it before anyone else uses it.")
    return {"baseline_source": baseline.get("source"), **report}


def n06_record_baseline(s: Session) -> dict:
    """A full normal-STEM baseline, both modes, for every later return."""
    if not s.yes("Is the column in normal STEM (nothing under FLC, normal aperture)?"):
        return {"status": "skipped: not in normal STEM"}
    baseline, path = _record_baseline(s, "normal_stem_baseline.json", f"nbd-session {s.out}")
    return _baseline_entry(baseline, path)


def _record_baseline(s: Session, filename: str, source: str) -> tuple[dict, Path | None]:
    """Capture a normal-STEM baseline; save it ONLY if the read-back agrees.

    The operator's "yes, normal STEM" is a claim; the read-back is the check.
    On 2026-11-20 n06 was answered "yes" with CL1/CL2/CL3/CM still under FLC
    and BA2 at the aligned value, and a baseline of the aligned column was
    written under the normal-STEM name. A lens under FLC now refuses the save.
    """
    from ..alignments.nanobeam.normal_stem import capture_baseline, save_baseline

    baseline = capture_baseline(s.microscope, source=source)
    if baseline.get("warnings"):
        s.say("  NOT SAVED: the column reads as not normal STEM:\n    "
              + "\n    ".join(baseline["warnings"])
              + "\n  Return to normal STEM first (n05), then run this step again.")
        return baseline, None
    return baseline, save_baseline(baseline, s.out / filename)


def _baseline_entry(baseline: dict, path: Path | None) -> dict:
    entry = {"warnings": baseline.get("warnings", []),
             "shared": {k: [hex(v) for v in xy] for k, xy in baseline["shared"].items()},
             "modes": {m: {k: [hex(v) for v in xy] for k, xy in d.items()}
                       for m, d in baseline["modes"].items()}}
    if path is None:
        # Not "done": a refused baseline is asked again on the next run.
        entry["status"] = "refused: lenses under FLC -- not a normal-STEM column"
    else:
        entry["file"] = path.name
    return entry


def r01_baseline_before(s: Session) -> dict:
    """Record normal STEM before anything is aligned; n05 returns to it.

    The best baseline there is: the column as the facility left it, both modes,
    nothing under FLC. Saved as ``normal_stem_baseline_start.json`` and used by
    n05 unless ``--baseline`` names another.
    """
    if not s.yes("Is the column in normal STEM now (nothing aligned, normal aperture)?"):
        return {"status": "skipped: not in normal STEM"}
    baseline, path = _record_baseline(s, "normal_stem_baseline_start.json",
                                      f"nbd-session {s.out} (before aligning)")
    entry = _baseline_entry(baseline, path)
    if path is not None:
        options = _options(s)
        if not options.get("baseline"):
            options["baseline"] = str(path)
        entry["used_by_n05"] = options["baseline"] == str(path)
    return entry


def n07_lut_hold(s: Session) -> dict:
    """The 4D-STEM route on the column: survey, targeting, a held pattern at two points.

    One MDP survey with the HAADF in, the targeting check (offset-free since
    2026-12-01: a ladder of survey levels fitted against the probe, the
    bright/dark ratio recorded beside it; 2026-11-16: 12 010 vs 253), then the HAADF out and one TVCAM_B pattern
    with the beam held by the LUT at the bright point and at the dark one.
    The two patterns must differ the way the survey says, and the LUT
    read-back must not change during either exposure.
    """
    m = s.microscope
    if not hasattr(m, "acquire_ed_at"):
        return {"status": "this client has no acquire_ed_at"}
    if not s.yes("Check the 4D route: a 128x128 MDP survey, probe a bright and a dark "
                 "point, retract the HAADF, one TVCAM_B pattern at each?"):
        return {"status": "skipped by operator"}
    from ..experiments.lut_4dstem import grid_px, pick_targets, targeting_check
    from ..processing.probe_metrics import infer_full_scale, measure_disc

    s.ready("STEM MAG, a field with contrast (particle and support), screen UP, "
            "beam current safe for TVCAM_B.")
    exposure = float(s.text("TVCAM_B exposure, seconds?", "0.1"))
    started_in = bool(m.get_detector_inserted())
    if not started_in:
        m.insert_detector()
    survey = m.acquire_haadf_mdp(dwell=float(s.text("Survey dwell, seconds?", "2e-5")),
                                 shape=(128, 128))
    shape = np.asarray(survey.image).shape
    rows, cols = grid_px((16, 16), None, shape)
    targets = pick_targets(survey, rows, cols)
    check = targeting_check(m, targets, min_ratio=2.0, dwell=3e-5, samples=8)
    out: dict[str, Any] = {"survey": s.save_frame("lut_survey", survey.image),
                           "targets": targets, "targeting": check, "patterns": {}}
    m.retract_detector()
    try:
        mask = None
        for label in ("bright", "dark"):
            held = m.acquire_ed_at(tuple(targets[label]["lut"]), exposure)
            image = np.asarray(held.frame.image)
            # The camera's real read-out depth, not the dtype's (2026-11-20).
            full = infer_full_scale(image)
            saturated = float(np.mean(image >= full)) if full else 0.0
            readback = held.frame.exposure_s
            if mask is None:
                disc = measure_disc(image)
                yy, xx = np.mgrid[0:image.shape[0], 0:image.shape[1]]
                mask = np.hypot(xx - disc.x, yy - disc.y) <= max(disc.diameter_px / 2, 1.0) * 1.2
            beam = held.beam
            out["patterns"][label] = {
                "frame": s.save_frame(f"lut_pattern_{label}", image),
                "exposure_readback_s": readback,
                # 2026-11-20: 0.1 s asked, 0.0517 s taken, and nothing said so.
                "exposure_reached": readback is None
                or abs(float(readback) - exposure) <= 0.05 * exposure,
                "full_scale": full,
                "saturated_fraction": saturated,
                "virtual_df": float(image[~mask].sum()), "virtual_bf": float(image[mask].sum()),
                "beam": beam,
                "lut_moved": (beam.get("lut_position_before") is not None
                              and beam.get("lut_position_before") != beam.get("lut_position_after")),
            }
            if saturated > 1e-4:
                out["stopped"] = f"{label} pattern saturated {saturated:.2%}: second skipped"
                break
    finally:
        if bool(m.get_detector_inserted()) != started_in:
            (m.insert_detector if started_in else m.retract_detector)()
    pats = out["patterns"]
    if "bright" in pats and "dark" in pats:
        out["df_ratio_bright_over_dark"] = (pats["bright"]["virtual_df"]
                                            / max(pats["dark"]["virtual_df"], 1.0))
    out["held"] = bool(check["passed"]) and not any(p["lut_moved"] for p in pats.values())
    out["exposures_reached"] = all(p["exposure_reached"] for p in pats.values())
    return out


NEXT_STEPS: list[tuple[str, str, Callable[[Session], dict]]] = [
    ("n00_server", "Is the server the build this session expects?", n00_server),
    ("n01_kept_alignment", "Read back the alignment kept on the column", n01_kept_alignment),
    ("n02_aligned_probe_frames", "Screen Camera frames of the aligned probe", n02_aligned_probe_frames),
    ("n03_camera_centre", "One camera-driven step: BA1 centring", n03_camera_centre),
    ("n04_probe_size_follow_up", "Probe size under FLC: read AT the other size", n04_probe_size_follow_up),
    ("n07_lut_hold", "4D route: MDP survey, targeting, a held TVCAM_B pattern at two points", n07_lut_hold),
    ("n05_return_to_normal", "Return to normal STEM (SOP 6.11)", n05_return_to_normal),
    ("n06_record_baseline", "Record a normal-STEM baseline (both modes)", n06_record_baseline),
]

#: The booking after the alignment was lost (2026-11-20, a PC restart): record
#: normal STEM, align again (the recorded alignment of 2026-11-16), then the
#: next-booking steps without n01's comparison against a kept alignment.
REALIGN_STEPS: list[tuple[str, str, Callable[[Session], dict]]] = [
    NEXT_STEPS[0],
    ("r01_baseline_before", "Record normal STEM before aligning (both modes)", r01_baseline_before),
    ("s12_manual_alignment", "The nanobeam alignment (camera-judged steps where chosen)", s12_manual_alignment),
    # n02 (camera exposures) and n03 (one BA1 centring) proved the camera
    # before s12 judged steps on it; s12 now does both on every run, so the
    # realign plan leaves them out (operator, 2026-12-08). The next plan keeps
    # them, for a new microscope or camera.
    *[step for step in NEXT_STEPS if step[0] not in (
        "n00_server", "n01_kept_alignment", "n02_aligned_probe_frames", "n03_camera_centre")],
]

PLANS = {"first": None, "next": NEXT_STEPS, "realign": REALIGN_STEPS}


STEPS: list[tuple[str, str, Callable[[Session], dict]]] = [
    ("s00_server", "Is the server the build this session expects?", s00_server),
    ("s01_snapshot", "Read everything, write nothing", s01_snapshot),
    ("s02_screen_index", "Which raw screen value means down?", s02_screen_index),
    ("s03_camera_settings", "Screen Camera settings, without starting it", s03_camera_settings),
    ("s04_camera_frame", "One Screen Camera frame, and whether the screen moves", s04_camera_frame),
    ("s05_mode_switch", "STEM ALIGN <-> MAG by name, and settle time", s05_mode_switch),
    ("s06_flc_writes", "FLC writes on CL1/CL2/CL3, and the OLf rock", s06_flc_writes),
    ("s07_flc_per_mode", "Are FLC values per mode?", s07_flc_per_mode),
    ("s08_deflectors", "BA2, CL stig, PLA +1 writes", s08_deflectors),
    ("s09_probe_size", "Does pressing probe size release CL1/CL2 from FLC?", s09_probe_size),
    ("s10_haadf", "HAADF retract/insert timing", s10_haadf),
    ("s11_park_beam", "park_beam with the HAADF retracted", s11_park_beam),
    ("s12_manual_alignment", "The nanobeam alignment (camera-judged steps where chosen)", s12_manual_alignment),
    ("s13_tiny_scan", "A 4x4 point-by-point 4D-STEM scan", s13_tiny_scan),
]


def run_session(microscope: Any, *, ask: Callable[[str], str], out: str | Path,
                steps: list[tuple[str, str, Callable[[Session], dict]]] | None = None,
                options: dict | None = None, redo: tuple[str, ...] = ()) -> Session:
    """Walk the steps; record each answer; never ask a finished step again.

    ``redo`` names finished steps to ask again; their old answer is kept under
    ``<step>__previous`` so a redo never loses what the first run measured.
    """
    session = Session(microscope, ask, Path(out))
    session.options = dict(options or {})
    known = {step_id for step_id, _, _ in (steps or STEPS)}
    for step_id in redo:
        if step_id not in known:
            raise ValueError(f"--redo {step_id}: not a step of this plan ({sorted(known)})")
        if step_id in session.results:
            session.results[f"{step_id}__previous"] = session.results.pop(step_id)
    for step_id, title, run in steps or STEPS:
        if session.results.get(step_id, {}).get("status") == "done":
            session.say(f"[{step_id}] already answered; skipping")
            continue
        choice = ""
        while choice not in ("run", "skip", "quit"):
            choice = str(ask(f"\n[{step_id}] {title}\n  run / skip / quit? ")).strip().lower()
        if choice == "quit":
            break
        if choice == "skip":
            session.record(step_id, {"status": "skipped"})
            continue
        try:
            entry = run(session)
        except Stop as stop:
            if step_id not in session.results or session.results[step_id].get("status") != "stale":
                session.record(step_id, {"status": "stopped", "why": str(stop)})
            session.say(f"stopped: {stop}")
            break
        except Exception as exc:  # noqa: BLE001 - an answer, not a crash
            # A step may say what it saved before failing (s12: its decision log).
            session.record(step_id, {"status": "error", "error": f"{type(exc).__name__}: {exc}",
                                     **getattr(exc, "nbd_saved", {})})
            session.say(f"[{step_id}] failed: {type(exc).__name__}: {exc}")
            continue
        session.record(step_id, {"status": "done", **entry})
        session.say(f"[{step_id}] done: {summarise(entry)}")
    return session


def summarise(entry: dict, width: int = 200) -> str:
    """One line: the step's short scalar answers, so a pass is visible at once.

    The full answer is in ``session.json``; this only saves opening it after
    every step (2026-11-16: steps printed nothing on success).
    """
    parts = []
    for key, value in entry.items():
        if key in ("recorded_utc",):
            continue
        if isinstance(value, (bool, int, float, str)) or value is None:
            text = f"{key}={value}"
        elif isinstance(value, (list, tuple)) and len(value) <= 4 and all(
                isinstance(v, (int, float, str)) for v in value):
            text = f"{key}={list(value)}"
        elif isinstance(value, dict) and value and all(
                isinstance(v, (bool, int, float, str)) or v is None for v in value.values()) \
                and len(value) <= 4:
            text = f"{key}={value}"
        else:
            continue
        parts.append(text)
    line = "; ".join(parts) or "(see session.json)"
    return line if len(line) <= width else line[: width - 3] + "..."


def default_out() -> Path:
    """This login session's ``nbd-session`` folder, or a timestamped one here.

    Inside the session folder when a data root is configured, so a booking's
    guided-session files sit with its runs instead of loose in the operator's
    folder (user decision 2026-11-20).
    """
    from ..runs.storage import session_output_directory

    try:
        return session_output_directory("nbd-session", create=False)
    except RuntimeError:          # no data root configured
        return Path(f"nbd_session_{datetime.now():%Y%m%d_%H%M%S}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="nimbus nbd-session", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=7002)
    parser.add_argument("--out", default=None,
                        help="where the answers and frames go; default: this login "
                             "session's folder, <data root>/<operator>/<session>/nbd-session/")
    parser.add_argument("--plan", choices=sorted(PLANS), default="first",
                        help="first: the 2026-11-16 API session; next: the booking after it, "
                             "alignment kept; realign: the alignment was lost, align again")
    parser.add_argument("--kept-alignment", default=None,
                        help="alignment_decisions.jsonl of the alignment left on the column")
    parser.add_argument("--redo", action="append", default=[], metavar="STEP",
                        help="ask a finished step again (repeatable); its old answer is kept "
                             "as <step>__previous")
    parser.add_argument("--baseline", default=None,
                        help="normal-STEM baseline: a normal_stem_baseline.json, or an "
                             "earlier session.json (its s01 snapshot, one mode)")
    args = parser.parse_args(argv)
    if args.out is None:
        args.out = str(default_out())
    print(f"session files: {args.out}")

    from ..microscopes.jeol import F200Microscope

    microscope = F200Microscope.connect(host=args.host, port=args.port)
    try:
        run_session(microscope, ask=input, out=args.out, steps=PLANS[args.plan],
                    options={"kept_alignment": args.kept_alignment, "baseline": args.baseline},
                    redo=tuple(args.redo))
    finally:
        microscope.close()
    print(f"\nanswers in {Path(args.out) / 'session.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
