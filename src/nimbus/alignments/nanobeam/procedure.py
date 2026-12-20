"""The nanobeam (quasi-parallel STEM) alignment as data, and the engine that runs it.

:func:`per_cm_procedure` writes the operator's **per-CM loop** (2026-12-11, F200
NBD SOP section 3) as a list of :class:`StepSpec`: at CM 2000, 4000, 6000 and
8000 in turn, raise CM and focus the HAADF image with CL3 in MAG on the
specimen; then in vacuum, in ALIGN (the beam in reciprocal space at a very high
camera length, not a real-space probe), take the CA and HAADF out, rock OLf,
condense the beam **with OLf** to the smallest spot and judge the tilt (BA2,
spot in halo) and the centring (BA1) on it, return OLf, put the CA back and
check it with an OLf rock, centre with PLA; then MAG, HAADF in, a CL3
touch-up. CM 0 is the regular STEM alignment, done before.

:func:`one_step_procedure` is the **one-step route** (operator 2026-12-17, SOP
§3-short; the default of ``align_nanobeam`` since 2026-12-18): CM straight to
the final CM and CL3 to its recorded value in one write each (``jump_lens``,
the one named exception to the step caps), the same ALIGN work on the
condensed spot (BA2/BA1 trimmed twice, no PLA), and the sample focused by
stage Z with the lens state fixed (``z_focus``: Z read and recorded; the step
is handed back if OLf, CM or CL3 moved). The per-CM loop is its fallback.

:func:`nanobeam_procedure` (the CM ramp in ALIGN alone, SOP v0.2 6.2–6.6) is
**superseded and wrong for the F200**: it read ALIGN as a real-space probe and
focused there with CL3. It is kept only as the engine's test fixture.

:class:`AlignmentEngine` runs a list step by step inside one
:class:`~.optics_session.OpticsSession`:

- **Judged steps** (centre, tilt, focus, stigmation, aperture, condense) are
  judged **per step**: by the camera, through its controller, when the
  engine has a camera and the step's kind (or name) is in ``camera_for``;
  otherwise the engine asks the operator to do the step by hand and confirm,
  and records the values they set. So the camera can take over one step at a
  time, as each is qualified on the column. ``condense`` has no controller
  yet (its stopping rule is the operator's eye) and is always by hand. The
  deterministic writes (the CM ramp, copying the condenser into MAG, mode
  switches) are made by nimbus either way.
- **Supervision** (``supervise``): ``"off"`` runs camera steps unattended;
  ``"step"`` asks before each camera step starts, and the operator may take
  it by hand instead; ``"move"`` also proposes every correction (knob, delta,
  expected result) before it is written. Each answer is a decision record.
- **Operator steps** (probe size, the DF detector, PLA neutral) are never done
  by nimbus: the engine says what is needed, waits for "done", and records it.
- **The HAADF is retracted by nimbus** at SOP 6.3 (``retract_detector``, read
  back), or by the operator where the server cannot; the operator still
  checks the DF detector, which may be another one.
- **Aperture steps** (``set_aperture``) move a motorised aperture to a hole
  (0 = open) through the server, read back and logged (SOP 6.3: the CLA out;
  6.6: the small CLA, when the operator named its hole). On a server that
  cannot, with no hole named, or when the move fails, the step's instruction
  goes to the operator instead. An aperture is **not** put back by the
  restore on abort: the optics are, the aperture is the operator's.
- **A handover** (a controller could not finish, or needs the aperture
  centred) asks the operator to fix it and retries the step. Each step has a
  fixed number of attempts; the whole run has a loop guard.
- **A failed check with an edge** goes back to the named step (the MAG ↔ ALIGN
  round trip failing goes back to the copy).

- **The operator sets the move limit and checks each result** (``"move"``
  supervision, F200 2026-12-04, where a fixed BA2 limit of 0x70 was far too
  small): a proposal can be answered ``limit <counts>`` to change that knob's
  largest single write (up to :data:`MAX_STEP_CAPS`), and the correction is
  re-clipped and proposed again; after each correction is written, the
  result (before, expected, now) is shown and the operator keeps it or has it
  put back and takes the step by hand.
- **The operator sets the OLf rock** of the tilt and aperture checks (F200
  2026-12-04: 0x300 was too small to see the beam's shadow): ``rock
  <counts>`` at the step's "go", at a BA2 proposal, or at a result. There is
  no fixed ceiling (2026-12-11): every OLf write is refused above the
  **maximum OLf value** the operator gives (``olf_max``). Set mid-step, the step is measured
  again with the new rock (corrections already kept stay). Under ``"move"``,
  a rock that shows nothing to correct ("no tilt", "aperture centred") is
  put to the operator too: too small a rock also shows nothing.
- **A failed camera frame** (the camera refuses, the server errors) does not
  end the run: the step is offered to the operator, by hand or a camera
  retry, and the knobs it already moved are listed. Measuring nudges are
  undone even when their frame fails. (F200, 2026-12-04: one
  ``Select Detector is not Active!`` at CM 4000 restored the whole column,
  twice.)

On success the column is **kept** aligned (``OpticsSession.keep``). A run that
stops (aborted, a step out of attempts, the loop guard) asks the operator:
``restore`` the starting state or ``keep`` the column as it is (F200
2026-12-07: an abort threw away a BA2 aligned by hand); anything but ``keep``
restores. A failed write, or any other exception, always restores. Every step,
answer and correction is a :class:`~.decision_records.DecisionRecord`.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Collection

import numpy as np

from . import controllers
from .controllers import RECAP
from ..decision_records import DecisionLog, DecisionRecord, optics_digest
from ..optics_session import STEP_CAPS, OpticsSession, RestoreReport

#: Step kinds that rock OLf, so take ``rock <counts>``.
ROCK_KINDS = ("tilt", "aperture")

#: STEM function-mode indices on the F200, by the names the steps use.
MODE_INDEX = {"Alignment": 0, "MAG": 2}

#: Lenses copied from ALIGN into MAG (SOP 6.5). Each mode keeps its own value
#: for a lens under FLC, so nothing carries over by itself.
COPIED_LENSES = ("CL1", "CL2", "CL3", "CM")

CONTROLLER_KINDS = ("centre", "tilt", "focus", "stigmation", "aperture")
#: Steps judged on the beam: by a controller, or by the operator's eye.
#: These have no controller yet, so are always by hand:
#: ``condense`` (CL3, old procedure), ``haadf_focus`` (CL3 on the HAADF image
#: in MAG, per-CM loop 3.2/3.14), ``olf_condense`` (OLf to the smallest spot,
#: 3.7), ``stig_check`` (CL stigmator on the condensed spot, 3.8: the
#: stigmation controller scans CL3, which is not used in ALIGN).
#: ``z_focus`` (the HAADF image focused with stage Z only, the lens state
#: fixed; one-step route, user 2026-12-18): nimbus reads and records Z.
BY_HAND_KINDS = ("condense", "haadf_focus", "olf_condense", "stig_check", "z_focus")
JUDGED_KINDS = CONTROLLER_KINDS + BY_HAND_KINDS
KINDS = JUDGED_KINDS + ("operator", "set_lens", "jump_lens", "set_aperture", "retract_detector",
                        "insert_detector", "olf_back", "copy_to_mag", "round_trip")
SUPERVISION = ("off", "step", "move")

#: What the operator is asked to do when a controller step runs without a camera.
_BY_HAND = {
    "centre": "Centre the {quantity} on the screen with {knob}.",
    "tilt": ("Rock OLf; on the side where the faint halo shows around the bright spot, "
             "correct with Beam Align 2 until the spot is in the middle of the halo."),
    "focus": "Focus the probe with CL3 (not OLf).",
    "stigmation": "Make the probe round with the CL stigmator.",
    "aperture": ("Rock OLf: if the bright spot moves sideways, centre the condenser aperture with "
                 "its knobs (not Beam Align 2)."),
    "condense": "Condense a little more with CL3, as judged on the screen.",
    "haadf_focus": ("Focus the HAADF image on the specimen with CL3 only (scan on). "
                    "Do not touch OLf."),
    "olf_condense": ("Condense the beam with OLf to the smallest spot, and leave OLf "
                     "there{olf_max}. nimbus puts OLf back after the tilt and centring."),
    "tilt_held": ("On the condensed spot (OLf held): correct with Beam Align 2 until the bright "
                  "spot sits in the middle of the faint halo (offset under a tenth of the halo "
                  "width)."),
    "stig_check": ("If the condensed spot is elliptical, make it round with the CL "
                   "stigmator; otherwise leave it."),
    "z_focus": ("Focus the HAADF image on the specimen with the stage height (Z) only "
                "(scan on). Do not touch OLf or CL3: the lens state stays fixed, so the "
                "scan scale does. nimbus records Z for this sample."),
}

#: What a camera step will do, said before it starts under supervision.
_BY_CAMERA = {
    "centre": "centre the {quantity} with {knob}: two small response nudges (undone), then "
              "capped corrections",
    "tilt": "look at OLf 0 and ±{rock:#x}, and on the side where the halo is most lopsided correct "
            "Beam Align 2 until the bright spot is in the middle of the halo (within a tenth "
            "of its width)",
    "tilt_held": "judge the condensed beam as it is (OLf held) and correct Beam Align 2 until "
                 "the bright spot is in the middle of the halo (within a tenth of its width)",
    "focus": "scan CL3 around its value, fit the V-curve on the unclipped frames, and go "
             "to its vertex",
    "stigmation": "judge the probe's shape off focus on both sides of CL3 and correct the "
                  "CL stigmator until it is round",
    "aperture": "rock OLf by ±{rock:#x} and check the bright spot stays put (nimbus never "
                "moves the aperture)",
}


#: The largest move limit an operator may set per knob: ten times the
#: first-run cap, i.e. the largest single step logged by hand on 2026-11-05
#: (the first-run caps were one tenth of it, ``optics_session.STEP_CAPS``).
MAX_STEP_CAPS = {knob: 10 * cap for knob, cap in STEP_CAPS.items() if knob != "OLf"}


def _parse_counts(text: str) -> int | None:
    """``"0x200"`` (hex) or ``"512"`` (decimal) DAC counts; None if neither."""
    try:
        return int(text, 16) if text.lower().startswith("0x") else int(text, 10)
    except ValueError:
        return None


class _Aborted(Exception):
    """The operator typed 'abort' while a controller was running."""


class _RockChanged(Exception):
    """The operator changed the OLf rock mid-step: measure the step again."""


class CameraFailed(Exception):
    """A camera observation raised inside a controller step.

    Raised by :class:`_GuardedObserver` in place of the original error (kept
    as ``error`` and as ``__cause__``), so the engine can tell "the camera
    could not take a frame" from a failed write, which still ends the run.
    """

    def __init__(self, error: BaseException):
        self.error = error
        super().__init__(f"{type(error).__name__}: {error}")


class _GuardedObserver:
    """The camera as a controller sees it: a failed frame is :class:`CameraFailed`."""

    def __init__(self, observer: Any):
        self._observer = observer
        self.name = getattr(observer, "name", None)

    def __getattr__(self, attr: str) -> Any:
        return getattr(self._observer, attr)

    def observe(self, quantity: str) -> Any:
        try:
            return self._observer.observe(quantity)
        except Exception as exc:  # noqa: BLE001 - any failed frame goes to the operator
            raise CameraFailed(exc) from exc


def _moved_since(before: dict, after: dict) -> dict[str, str]:
    """Each deflector or lens that differs between two optics states, as text."""
    moved = {}
    for name, (x0, y0) in (before.get("deflectors") or {}).items():
        now = (after.get("deflectors") or {}).get(name)
        if now is not None and (now[0], now[1]) != (x0, y0):
            moved[name] = f"{int(now[0]) - int(x0):+#x}, {int(now[1]) - int(y0):+#x}"
    for name, lens in (before.get("lenses") or {}).items():
        now = (after.get("lenses") or {}).get(name)
        if now is not None and now.get("value") != lens.get("value"):
            moved[name] = f"{int(now['value']) - int(lens['value']):+#x}"
    return moved


@dataclass(frozen=True)
class StepSpec:
    name: str
    sop: str
    kind: str
    #: Function mode the step runs in ("Alignment", "MAG"), or None for any.
    mode: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    #: For operator steps: what to do.
    instruction: str | None = None
    #: Step to go back to when this one fails (not a handover).
    on_fail: str | None = None
    max_attempts: int = 3

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown step kind {self.kind!r}")
        needs_text = ("operator", "set_aperture", "retract_detector", "insert_detector")
        if self.kind in needs_text and not self.instruction:
            raise ValueError(f"{self.kind} step {self.name!r} needs an instruction")


def _holds_olf(spec: StepSpec) -> bool:
    """A tilt judged on the beam as it is (OLf held condensed), not by rocking."""
    return spec.kind == "tilt" and spec.params.get("rock") == 0


def _rocks(spec: StepSpec) -> bool:
    """The step rocks OLf, so takes ``rock <counts>``."""
    return spec.kind in ROCK_KINDS and not _holds_olf(spec)


#: The CM values of the per-CM loop (operator 2026-12-11): CM 0 is the
#: regular STEM alignment, done before; the loop runs at each of these.
PER_CM_STEP = 0x2000
PER_CM_FINAL = 0x8000


def per_cm_procedure(*, final_cm: int = PER_CM_FINAL,
                     cm_step: int = PER_CM_STEP) -> list[StepSpec]:
    """The operator's per-CM nanobeam alignment (2026-12-11) as data.

    F200 NBD SOP section 3, steps 3.1–3.14, once at each CM from ``cm_step``
    to ``final_cm`` in ``cm_step`` (default 0x2000 → 0x8000). The run starts
    in MAG on the specimen after the regular STEM alignment at CM 0, with the
    small (10 µm) CA in and the HAADF in.

    At each CM:

    ====  =====  ==========================================  ==================
    SOP   mode   step                                        by
    ====  =====  ==========================================  ==================
    3.1   MAG    CM up one step (FLC)                        nimbus
    3.2   MAG    focus the HAADF image with CL3 only         operator
    3.3   MAG    move to a nearby vacuum region              operator
    3.4   ALIGN  switch (no CL3 in ALIGN)                    nimbus
    3.5   ALIGN  CA out, HAADF out                           nimbus or operator
    3.6   ALIGN  rock OLf (~0x1000): symmetric?              operator
    3.7   ALIGN  OLf to the smallest spot, held              operator
    3.8   ALIGN  BA2 spot-in-halo, BA1 centre, CL stig       camera or operator
    3.9   ALIGN  OLf back to the reference                   nimbus
    3.10  ALIGN  small CA in                                 nimbus or operator
    3.11  ALIGN  rock OLf: the beam must not move (CA)       camera or operator
    3.12  ALIGN  OLf back to the reference                   nimbus
    3.13  ALIGN  centre with PLA                             camera or operator
    3.14  MAG    back to the specimen, HAADF in, CL3 touch   nimbus / operator
    ====  =====  ==========================================  ==================

    CL3 is never touched in ALIGN, and OLf is only borrowed there: every
    rock and condense returns to the reference OLf the run started with.
    """
    final_cm, cm_step = int(final_cm), int(cm_step)
    if cm_step <= 0:
        raise ValueError("cm_step must be positive")
    if not cm_step <= final_cm <= 0xFFFF:
        raise ValueError(f"final CM {final_cm:#x} is outside {cm_step:#x}..0xFFFF")
    cms = list(range(cm_step, final_cm, cm_step)) + [final_cm]
    steps = [
        StepSpec("start_state", "2", "operator", "MAG",
                 instruction="Start state: the regular STEM alignment is done at CM 0; MAG, "
                             "on the specimen, small (10 µm) condenser aperture in, HAADF in, "
                             "scan on."),
    ]
    for cm in cms:
        t = f"cm_{cm:04x}"
        steps += [
            StepSpec(f"{t}_raise", "3.1", "set_lens", "MAG", params={"lens": "CM", "value": cm}),
            StepSpec(f"{t}_haadf_focus", "3.2", "haadf_focus", "MAG"),
            StepSpec(f"{t}_to_vacuum", "3.3", "operator", "MAG",
                     instruction="Move to a nearby vacuum region."),
            StepSpec(f"{t}_haadf_out", "3.5", "retract_detector", "Alignment",
                     instruction="Retract the HAADF detector."),
            StepSpec(f"{t}_ca_out", "3.5", "set_aperture", "Alignment",
                     params={"aperture": "CLA", "hole": 0},
                     instruction="Take the condenser aperture out. The whole beam should "
                                 "be on the screen camera."),
            StepSpec(f"{t}_rock_check", "3.6", "operator", "Alignment", params={"olf": True},
                     instruction="Rock OLf, mostly in 0x1000 steps: does the beam expand and "
                                 "contract symmetrically? (Asymmetry is corrected with BA2 on "
                                 "the condensed spot next.)"),
            StepSpec(f"{t}_olf_condense", "3.7", "olf_condense", "Alignment"),
            StepSpec(f"{t}_tilt", "3.8", "tilt", "Alignment", params={"rock": 0}),
            StepSpec(f"{t}_centre", "3.8", "centre", "Alignment"),
            StepSpec(f"{t}_stig", "3.8", "stig_check", "Alignment"),
            StepSpec(f"{t}_olf_back", "3.9", "olf_back", "Alignment"),
            StepSpec(f"{t}_ca_in", "3.10", "set_aperture", "Alignment",
                     params={"aperture": "CLA", "hole": "small"},
                     instruction="Put the small (10 µm) condenser aperture back in."),
            StepSpec(f"{t}_aperture_check", "3.11", "aperture", "Alignment", max_attempts=4),
            StepSpec(f"{t}_olf_back_2", "3.12", "olf_back", "Alignment"),
            StepSpec(f"{t}_pla", "3.13", "centre", "Alignment",
                     params={"knob": "PLA", "quantity": "probe"}),
            StepSpec(f"{t}_to_specimen", "3.14", "operator", "MAG",
                     instruction="Move back to the specimen."),
            StepSpec(f"{t}_haadf_in", "3.14", "insert_detector", "MAG",
                     instruction="Insert the HAADF detector."),
            StepSpec(f"{t}_haadf_touch_up", "3.14", "haadf_focus", "MAG",
                     params={"touch_up": True}),
        ]
    names = [s.name for s in steps]
    if len(set(names)) != len(names):
        raise AssertionError("step names must be unique")
    return steps


#: How many BA2 → BA1 passes the one-step route makes on the condensed spot.
ONE_STEP_PASSES = 2


def one_step_procedure(*, final_cm: int = PER_CM_FINAL, cl3: int | None = None,
                       passes: int = ONE_STEP_PASSES) -> list[StepSpec]:
    """The one-step nanobeam route (operator 2026-12-17, F200 NBD SOP §3-short) as data.

    The default route of ``align_nanobeam`` since the user's decision of
    2026-12-18; :func:`per_cm_procedure` is the fallback. From the regular
    STEM alignment at CM 0 (MAG, on the specimen, small CA in, HAADF in):

    ======  =====  ==========================================  ==================
    SOP     mode   step                                        by
    ======  =====  ==========================================  ==================
    3s.1    MAG    CM straight to ``final_cm``, one FLC write  nimbus
    3s.2    MAG    CL3 typed to ``cl3``, one FLC write         nimbus
                   (no ``cl3``: focus the HAADF with CL3)      operator
    3.3     MAG    move to a nearby vacuum region              operator
    3.5     ALIGN  HAADF out, CA out                           nimbus or operator
    3.6     ALIGN  rock OLf: symmetric?                        operator
    3.7     ALIGN  OLf to the smallest spot, held              operator
    3s.3-5  ALIGN  BA2 spot-in-halo, BA1 centre, ``passes``×   camera or operator
    3.8     ALIGN  CL stig on the condensed spot, if needed    operator
    3.9     ALIGN  OLf back to the reference                   nimbus
    3.10    ALIGN  small CA in                                 nimbus or operator
    3.11    ALIGN  rock OLf: the beam must not move (CA)       camera or operator
    3.12    ALIGN  OLf back to the reference                   nimbus
    3s.6    MAG    back to the specimen, HAADF in              operator / nimbus
    3s.7    MAG    focus with stage Z only; Z recorded         operator / nimbus
    ======  =====  ==========================================  ==================

    The lens state is fixed (user 2026-12-18): OLf stays where the CM 0
    alignment left it (every rock and condense returns to it) and each sample
    is focused by stage height, so the scan scale measured in this state holds.
    PLA is not touched: it was not on 2026-12-17.
    """
    final_cm, passes = int(final_cm), int(passes)
    if not 0 < final_cm <= 0xFFFF:
        raise ValueError(f"final CM {final_cm:#x} is outside 0x1..0xFFFF")
    if cl3 is not None and not 0 < int(cl3) <= 0xFFFF:
        raise ValueError(f"CL3 {int(cl3):#x} is outside 0x1..0xFFFF")
    if passes < 1:
        raise ValueError("passes must be at least 1")
    fixed = {"CM": final_cm, **({"CL3": int(cl3)} if cl3 is not None else {})}
    steps = [
        StepSpec("start_state", "2", "operator", "MAG",
                 instruction="Start state: the regular STEM alignment is done at CM 0; MAG, "
                             "on the specimen, small (10 µm) condenser aperture in, HAADF in, "
                             "scan on."),
        StepSpec("cm_jump", "3s.1", "jump_lens", "MAG", params={"lens": "CM", "value": final_cm}),
        (StepSpec("cl3_typed", "3s.2", "jump_lens", "MAG", params={"lens": "CL3", "value": int(cl3)})
         if cl3 is not None else StepSpec("cl3_focus", "3s.2", "haadf_focus", "MAG")),
        StepSpec("to_vacuum", "3.3", "operator", "MAG",
                 instruction="Move to a nearby vacuum region."),
        StepSpec("haadf_out", "3.5", "retract_detector", "Alignment",
                 instruction="Retract the HAADF detector."),
        StepSpec("ca_out", "3.5", "set_aperture", "Alignment",
                 params={"aperture": "CLA", "hole": 0},
                 instruction="Take the condenser aperture out. The whole beam should "
                             "be on the screen camera."),
        StepSpec("rock_check", "3.6", "operator", "Alignment", params={"olf": True},
                 instruction="Rock OLf, mostly in 0x1000 steps: does the beam expand and "
                             "contract symmetrically? (Asymmetry is corrected with BA2 on "
                             "the condensed spot next.)"),
        StepSpec("olf_condense", "3.7", "olf_condense", "Alignment"),
    ]
    for p in range(1, passes + 1):
        tag = "" if p == 1 else f"_{p}"
        steps += [
            StepSpec(f"tilt{tag}", "3s.3", "tilt", "Alignment", params={"rock": 0}),
            StepSpec(f"centre{tag}", "3s.4", "centre", "Alignment"),
        ]
    steps += [
        StepSpec("stig", "3.8", "stig_check", "Alignment"),
        StepSpec("olf_back", "3.9", "olf_back", "Alignment"),
        StepSpec("ca_in", "3.10", "set_aperture", "Alignment",
                 params={"aperture": "CLA", "hole": "small"},
                 instruction="Put the small (10 µm) condenser aperture back in."),
        StepSpec("aperture_check", "3.11", "aperture", "Alignment", max_attempts=4),
        StepSpec("olf_back_2", "3.12", "olf_back", "Alignment"),
        StepSpec("to_specimen", "3s.6", "operator", "MAG",
                 instruction="Move back to the specimen."),
        StepSpec("haadf_in", "3s.6", "insert_detector", "MAG",
                 instruction="Insert the HAADF detector."),
        StepSpec("z_focus", "3s.7", "z_focus", "MAG", params={"fixed": fixed}),
    ]
    return steps


def nanobeam_procedure(*, target_cm: int = 0x4000, cm_step: int = 0x1000,
                       stig_from_cm: int = 0x6000) -> list[StepSpec]:
    """SUPERSEDED, wrong for the F200 (2026-12-11): use :func:`per_cm_procedure`.

    It ramps CM in ALIGN alone and focuses there with CL3, reading ALIGN as a
    real-space probe; ALIGN is the beam in reciprocal space at a very high
    camera length (operator). Kept only as the engine's test fixture.

    SOP 6.2–6.6 as data, with the operator's corrections of 2026-11-26.

    - **Probe size 1 and the condenser aperture out come first** (6.3 before
      6.2): the centring and tilt are done on the probe the ramp starts from.
    - ``target_cm`` is the operator's choice (0x4000 on 11-16/11-20, 0x5000
      on 11-26). The ramp goes up in ``cm_step`` and always ends **at** the
      target, also when it is not a multiple of the step.
    - **At the target, a refinement pass**: focus (CL3) → centre (BA1) → tilt
      (OLf rock / BA2) → condense a little more (CL3) → centre (BA1). Below
      the target each step is focus → centre → tilt → re-centre, as before.
    - **The aperture check rocks OLf** and centres the condenser aperture; it
      no longer rocks CL3.
    """
    target_cm, cm_step = int(target_cm), int(cm_step)
    if not 0 < target_cm <= 0xFFFF:
        raise ValueError(f"target CM {target_cm:#x} is outside 0x1..0xFFFF")
    if cm_step <= 0:
        raise ValueError("cm_step must be positive")
    steps = [
        StepSpec("align_start", "6.2", "operator", "Alignment",
                 instruction="Stop the scan and press PLA neutral."),
        StepSpec("haadf_out", "6.3", "retract_detector", None,
                 instruction="Retract the HAADF detector."),
        StepSpec("spot1_df_out", "6.3", "operator", "Alignment",
                 instruction="Set probe size 1, and check that the DF detector is retracted "
                             "(nimbus has retracted the HAADF)."),
        StepSpec("ca_out", "6.3", "set_aperture", "Alignment",
                 params={"aperture": "CLA", "hole": 0},
                 instruction="Remove the condenser aperture."),
        StepSpec("centre_dot", "6.2", "centre", "Alignment"),
        StepSpec("tilt", "6.2", "tilt", "Alignment"),
        StepSpec("centre_after_tilt", "6.2", "centre", "Alignment"),
    ]
    ramp = list(range(cm_step, target_cm, cm_step)) + [target_cm]
    for cm in ramp:
        tag = f"cm_{cm:04x}"
        at_target = cm == target_cm
        sop = "6.4 refine" if at_target else "6.4"
        steps += [
            StepSpec(f"{tag}_raise", "6.4", "set_lens", "Alignment",
                     params={"lens": "CM", "value": cm}),
            StepSpec(f"{tag}_focus", sop, "focus", "Alignment"),
            StepSpec(f"{tag}_centre", sop, "centre", "Alignment"),
            StepSpec(f"{tag}_tilt", sop, "tilt", "Alignment"),
        ]
        if cm >= stig_from_cm:
            steps.append(StepSpec(f"{tag}_stig", sop, "stigmation", "Alignment"))
        if at_target:
            steps.append(StepSpec(f"{tag}_condense", sop, "condense", "Alignment"))
        steps.append(StepSpec(f"{tag}_recentre", sop, "centre", "Alignment"))
    steps += [
        StepSpec("copy_to_mag", "6.5", "copy_to_mag", "Alignment"),
        StepSpec("centre_disc", "6.5", "centre", "MAG",
                 params={"knob": "PLA", "quantity": "disc"}),
        StepSpec("round_trip", "6.5", "round_trip", None, on_fail="copy_to_mag"),
        StepSpec("check_align_centred", "6.5", "centre", "Alignment"),
        StepSpec("insert_small_ca", "6.6", "set_aperture", "MAG",
                 params={"aperture": "CLA", "hole": "small"},
                 instruction="Insert the smallest condenser aperture (e.g. 10 µm)."),
        StepSpec("focus_small_ca", "6.6", "focus", "Alignment"),
        StepSpec("aperture_check", "6.6", "aperture", "Alignment", max_attempts=4),
        StepSpec("final_centre", "6.6", "centre", "Alignment"),
    ]
    names = [s.name for s in steps]
    if len(set(names)) != len(names):
        raise AssertionError("step names must be unique")
    return steps


@dataclass
class EngineResult:
    completed: bool
    #: Name of the step the run stopped at, when it did not complete.
    stopped_at: str | None
    reason: str
    log: DecisionLog
    restore_report: RestoreReport | None
    #: The optics of every mode as first entered: the way back to normal STEM.
    baselines: dict[tuple, dict] = field(default_factory=dict)


class AlignmentEngine:
    """Runs a procedure. ``ask`` is how the operator is reached: a prompt in,
    a reply out (``input`` at the console, a GUI, or a script in tests).

    ``camera_for``: the step kinds (or step names) the camera judges. ``None``
    means every controller kind, when there is a camera. Steps outside it are
    the operator's, by hand. ``supervise``: ``"off"``, ``"step"`` or
    ``"move"`` (see the module docstring).
    """

    def __init__(self, microscope: Any, *, ask: Callable[[str], str],
                 camera: Any = None, log: DecisionLog | None = None,
                 step_caps: dict[str, int] | None = None, loop_factor: int = 3,
                 camera_for: Collection[str] | None = None, supervise: str = "off",
                 frames_dir: str | Path | None = None, olf_rock: int | None = None,
                 small_cla_hole: int | None = None, olf_max: int | None = None):
        if supervise not in SUPERVISION:
            raise ValueError(f"supervise must be one of {SUPERVISION}, not {supervise!r}")
        self.microscope = microscope
        self.ask = ask
        self.camera = camera
        self.log = log if log is not None else DecisionLog()
        self.step_caps = step_caps
        self.loop_factor = int(loop_factor)
        self.camera_for = frozenset(CONTROLLER_KINDS if camera_for is None else camera_for)
        self.supervise = supervise
        #: Where the frame behind each "Keep it?" is saved as a picture, or None.
        self.frames_dir = Path(frames_dir) if frames_dir is not None else None
        self._frames_saved = 0
        #: The OLf rock the run starts with (None: the session default).
        self.olf_rock = olf_rock
        #: The largest OLf value any write may set, the operator's (None: no
        #: limit). Also checked on what the operator leaves after a condense.
        self.olf_max = None if olf_max is None else int(olf_max)
        #: The CLA hole of the smallest condenser aperture (SOP 6.6), or None:
        #: then the operator inserts it.
        self.small_cla_hole = small_cla_hole

    def _check_camera_for(self, procedure: list[StepSpec]) -> None:
        names = {spec.name for spec in procedure}
        unknown = sorted(self.camera_for - set(CONTROLLER_KINDS) - names)
        if unknown:
            raise ValueError(
                f"camera_for names {unknown}: neither a camera-judged kind "
                f"{CONTROLLER_KINDS} nor a step of this procedure")
        by_name = {spec.name: spec for spec in procedure}
        no_controller = sorted(n for n in self.camera_for & names
                               if by_name[n].kind not in CONTROLLER_KINDS)
        if no_controller:
            raise ValueError(f"camera_for names {no_controller}, which the camera cannot judge")

    def judged_by(self, spec: StepSpec) -> str:
        """``"camera"`` or ``"operator"`` for a judged step."""
        if (self.camera is not None and spec.kind in CONTROLLER_KINDS
                and (spec.kind in self.camera_for or spec.name in self.camera_for)):
            return "camera"
        return "operator"

    # --- the run ---------------------------------------------------------------

    def run(self, procedure: list[StepSpec]) -> EngineResult:
        self._check_camera_for(procedure)
        index = {spec.name: i for i, spec in enumerate(procedure)}
        attempts: Counter[str] = Counter()
        executions = 0
        limit = self.loop_factor * len(procedure)
        stopped_at, reason, completed = None, "", False
        with OpticsSession(self.microscope, step_caps=self.step_caps,
                           olf_rock=self.olf_rock, olf_max=self.olf_max) as optics:
            self._engine(optics, "start", "run started",
                         camera=getattr(self.camera, "name", None),
                         camera_for=sorted(self.camera_for) if self.camera is not None else [],
                         supervise=self.supervise, olf_rock=optics.olf_rock,
                         olf_max=optics.olf_max, olf_reference=optics.olf_reference,
                         judged_by={s.name: self.judged_by(s) for s in procedure
                                    if s.kind in JUDGED_KINDS},
                         steps=[s.name for s in procedure])
            run_start = optics.state()
            i = 0
            while i < len(procedure):
                spec = procedure[i]
                executions += 1
                if executions > limit:
                    stopped_at, reason = spec.name, f"loop guard: more than {limit} step runs"
                    break
                self._ensure_mode(optics, spec)
                status, message = self._execute(spec, optics)
                if status == "retry":
                    # The operator asked for the camera again after a failed
                    # frame, or changed the OLf rock: not an attempt used, but
                    # the loop guard counts it.
                    continue
                if status == "ok":
                    self._engine(optics, spec.name, "step done", sop=spec.sop,
                                 **({"judged_by": self._judge} if spec.kind in JUDGED_KINDS else {}))
                    i += 1
                    continue
                if status == "abort":
                    # The operator said stop. Never re-asked, never retried.
                    stopped_at, reason = spec.name, "aborted by the operator"
                    break
                attempts[spec.name] += 1
                if attempts[spec.name] >= spec.max_attempts:
                    stopped_at = spec.name
                    reason = f"{spec.name} failed {attempts[spec.name]} times: {message}"
                    break
                if status == "failed" and spec.on_fail:
                    self._engine(optics, spec.name, f"go back to {spec.on_fail}", why=message)
                    i = index[spec.on_fail]
                    continue
                if not self._operator_fixes(optics, spec, message):
                    stopped_at, reason = spec.name, "aborted by the operator"
                    break
            else:
                completed, reason = True, "procedure complete"
                optics.keep()
            if not completed and self._keep_after_stop(optics, stopped_at, reason, run_start):
                optics.keep()
            self._engine(optics, stopped_at or "end", reason, completed=completed)
            baselines = optics.baselines
        return EngineResult(completed, stopped_at, reason, self.log,
                            optics.restore_report, baselines)

    # --- one step ------------------------------------------------------------------

    def _execute(self, spec: StepSpec, optics: OpticsSession) -> tuple[str, str]:
        if spec.kind == "operator":
            if spec.params.get("olf"):
                self._free_olf_knob(optics, spec)
            text = spec.instruction + (self._olf_limit_note(optics)
                                       if spec.params.get("olf") else "")
            return ("ok", "") if self._operator_does(optics, spec, text) \
                else ("abort", "aborted")
        if spec.kind == "set_lens":
            self._focus_fit = None   # a new CM: the last focus fit no longer applies
            optics.move_lens(spec.params["lens"], int(spec.params["value"]),
                             why=f"{spec.name} (SOP {spec.sop})")
            return "ok", ""
        if spec.kind == "jump_lens":
            self._focus_fit = None
            lens, value = spec.params["lens"], int(spec.params["value"])
            before = int(optics.state()["lenses"][lens]["value"])
            optics.jump_lens(lens, value, why=f"{spec.name} (SOP {spec.sop}): one write")
            after = int(optics.state()["lenses"][lens]["value"])
            self._engine(optics, spec.name, f"{lens} jumped", sop=spec.sop, lens=lens,
                         before=hex(before), target=hex(value), after=hex(after))
            if after != value:
                return "failed", f"{lens} reads {after:#06x} after the jump, not {value:#06x}"
            return "ok", ""
        if spec.kind == "z_focus":
            return self._z_focus(optics, spec)
        if spec.kind == "set_aperture":
            return self._set_aperture(optics, spec)
        if spec.kind == "retract_detector":
            return self._retract_detector(optics, spec)
        if spec.kind == "insert_detector":
            return self._insert_detector(optics, spec)
        if spec.kind == "olf_back":
            return self._olf_back(optics, spec)
        if spec.kind == "copy_to_mag":
            return self._copy_to_mag(optics, spec)
        if spec.kind == "round_trip":
            return self._round_trip(optics, spec)
        # Judged kinds: the camera's, or the operator's by hand.
        self._judge = self.judged_by(spec)
        if self._judge == "camera" and self.supervise in ("step", "move"):
            choice = self._go_or_hand(optics, spec)
            if choice == "abort":
                return "abort", "aborted"
            if choice == "hand":
                self._judge = "operator"
        if self._judge == "camera" and _rocks(spec) and optics.olf_max is not None \
                and optics.olf_reference + optics.olf_rock > optics.olf_max:
            # The camera's rock would be refused mid-step, which ends the run.
            self._engine(optics, spec.name, "OLf rock past the maximum: taken by hand",
                         olf_reference=hex(optics.olf_reference), rock=hex(optics.olf_rock),
                         olf_max=hex(optics.olf_max))
            self._judge = "operator"
        if self._judge == "operator":
            if spec.kind == "focus":
                self._focus_fit = None
            if spec.kind in ("olf_condense", "aperture") or (spec.kind == "tilt"
                                                              and not _holds_olf(spec)):
                self._free_olf_knob(optics, spec)
            status, message = self._by_hand(optics, spec)
            if status == "ok" and spec.kind == "olf_condense":
                return self._check_condensed(optics, spec)
            return status, message
        step_start = optics.state()
        try:
            result = self._controller(spec, optics)
        except _Aborted:
            return "abort", "aborted"
        except _RockChanged:
            return "retry", "OLf rock changed"
        except CameraFailed as failed:
            return self._camera_failed(optics, spec, failed, step_start)
        if result.converged:
            if spec.kind == "focus":
                # The stigmation that follows judges the shape where this fit
                # says the probe's area has doubled.
                self._focus_fit = dict(result.details)
            return "ok", ""
        return "handover", result.handover or result.reason

    def _camera_failed(self, optics: OpticsSession, spec: StepSpec, failed: CameraFailed,
                       step_start: dict) -> tuple[str, str]:
        """A frame failed mid-step: the operator takes the step, retries, or aborts.

        Nothing is undone here beyond the measuring nudges (the controllers
        undo those themselves): corrections already approved stay, and are
        listed, so the operator starts from where the camera left the column.
        """
        moved = _moved_since(step_start, optics.state())
        shown = "; ".join(f"{k} {v}" for k, v in moved.items()) or "nothing"
        self._engine(optics, spec.name, "camera failed", error=str(failed),
                     moved_since_step_start=moved)
        reply = self._reply(
            f"[SOP {spec.sop}] {spec.name}: the Screen Camera failed: {failed}\n"
            f"  Moved by this step and kept: {shown}.\n"
            "Type 'hand' (do this step by hand), 'retry' (the camera again), or 'abort': ",
            ("hand", "retry", "abort"))
        self.log.add(DecisionRecord(
            step=spec.name, decided_by="operator",
            decision={"hand": "taken by hand after a camera failure",
                      "retry": "camera retried after a failure",
                      "abort": "aborted"}[reply],
            state_before=optics_digest(optics.state()),
            reasoning={"error": str(failed), "moved_since_step_start": moved}))
        if reply == "abort":
            return "abort", "aborted"
        if reply == "retry":
            return "retry", str(failed)
        self._judge = "operator"
        return self._by_hand(optics, spec)

    def _by_hand(self, optics: OpticsSession, spec: StepSpec) -> tuple[str, str]:
        key = "tilt_held" if _holds_olf(spec) else spec.kind
        text = _BY_HAND[key].format(
            quantity=spec.params.get("quantity", "probe"),
            knob={"PLA": "PLA"}.get(spec.params.get("knob", "BA1"), "Beam Align 1"),
            olf_max=(f", at or below the maximum OLf {optics.olf_max:#06x}"
                     if optics.olf_max is not None else ""))
        if spec.kind == "haadf_focus" and spec.params.get("touch_up"):
            text = "If needed, a slight CL3 touch-up of the HAADF image. " + text
        return ("ok", "") if self._operator_does(optics, spec, text) else ("abort", "aborted")

    def _z_focus(self, optics: OpticsSession, spec: StepSpec) -> tuple[str, str]:
        """3s.7: the operator focuses with stage Z; nimbus records Z and holds the lenses.

        The lens state is fixed (user 2026-12-18): if OLf has left the reference,
        or CM/CL3 their recorded values, the step goes back to the operator,
        because a refocus by OLf moved the scan scale +2.3 % on 2026-12-18.
        """
        self._judge = "operator"
        status, message = self._by_hand(optics, spec)
        if status != "ok":
            return status, message
        lenses = optics.state()["lenses"]
        want = {"OLf": optics.olf_reference, **spec.params.get("fixed", {})}
        moved = {name: f"{int(lenses[name]['value']):#06x} (should be {int(value):#06x})"
                 for name, value in want.items() if int(lenses[name]["value"]) != int(value)}
        z_um = None
        reader = getattr(self.microscope, "get_stage_position", None)
        if callable(reader):
            try:
                z_um = round(float(reader().z) * 1e6, 3)
            except Exception as exc:  # noqa: BLE001 - an unreadable Z is recorded, not fatal
                self._engine(optics, spec.name, "Z not readable", error=f"{type(exc).__name__}: {exc}")
        self._engine(optics, spec.name, "Z recorded" if z_um is not None else "Z not recorded",
                     sop=spec.sop, stage_z_um=z_um,
                     olf=hex(int(lenses["OLf"]["value"])),
                     **{name.lower(): hex(int(lenses[name]["value"])) for name in ("CM", "CL3")},
                     lens_state_moved=moved)
        if moved:
            shown = "; ".join(f"{k} {v}" for k, v in moved.items())
            return "handover", (f"the lens state moved during the Z focus: {shown}. Put it back "
                                "and focus with stage Z only")
        return "ok", ""

    def _olf_limit_note(self, optics: OpticsSession) -> str:
        if optics.olf_max is None:
            return ""
        return (f" Keep OLf at or below the maximum {optics.olf_max:#06x} (reference "
                f"{optics.olf_reference:#06x}).")

    def _check_condensed(self, optics: OpticsSession, spec: StepSpec) -> tuple[str, str]:
        """3.7 done by hand: record where OLf was left, and hold the operator's maximum."""
        olf = optics.state()["lenses"]["OLf"]
        value = int(olf["value"])
        over = optics.olf_max is not None and value > optics.olf_max
        self._engine(optics, spec.name, "OLf above the maximum" if over else "OLf condensed",
                     sop=spec.sop, olf=hex(value), flc=bool(olf["flc"]),
                     olf_reference=hex(optics.olf_reference),
                     olf_offset=f"{value - optics.olf_reference:+#x}",
                     olf_max=hex(optics.olf_max) if optics.olf_max is not None else None)
        if over:
            return "handover", (f"OLf reads {value:#06x}, above the maximum OLf "
                                f"{optics.olf_max:#06x}: condense at or below it")
        return "ok", ""

    def _olf_back(self, optics: OpticsSession, spec: StepSpec) -> tuple[str, str]:
        """3.9, 3.12: OLf back to the reference the run started with, read back.

        **The OLf knob is dead while OLf is under FLC** (the FLC value wins, as
        the simulator models it), and the operator rocks and condenses with
        the knob. So nimbus does not simply write the reference under FLC:

        - its own FLC writes are released (back to the knob's value);
        - if the knob itself has moved, the operator turns it back, and nimbus
          reads it back; ``write`` is the fallback (the reference under FLC,
          released again before the next step where the operator uses the knob);
        - a run that started with OLf under FLC gets its starting value written.
        """
        reference = optics.olf_reference
        start = optics.olf_start
        before = optics.state()["lenses"]["OLf"]
        why = f"{spec.name} (SOP {spec.sop})"
        how = "already at the reference"
        if before != start:
            if start["flc"]:
                optics.return_olf(why=why)
                how = "written back under FLC"
            else:
                if before["flc"]:
                    optics.release_lens("OLf", why=f"{why}: release nimbus's OLf write")
                    how = "released to the knob"
                now = optics.state()["lenses"]["OLf"]
                if int(now["value"]) != reference:
                    how = self._olf_knob_back(optics, spec)
                    if how == "abort":
                        return "abort", "aborted"
        after = optics.state()["lenses"]["OLf"]
        back = int(after["value"]) == reference
        self._engine(optics, spec.name, "OLf back to the reference" if back
                     else "OLf NOT back to the reference", sop=spec.sop, how=how,
                     olf_before=hex(int(before["value"])), olf_after=hex(int(after["value"])),
                     olf_reference=hex(reference), flc_after=bool(after["flc"]))
        return ("ok", "") if back else (
            "failed", f"OLf reads {int(after['value']):#06x}, not the reference "
                      f"{reference:#06x}")

    def _olf_knob_back(self, optics: OpticsSession, spec: StepSpec) -> str:
        """The operator turns the OLf knob back to the reference; 'write' lets nimbus."""
        reference = optics.olf_reference
        for _ in range(5):
            now = int(optics.state()["lenses"]["OLf"]["value"])
            if now == reference:
                return "turned back by the operator"
            reply = self._reply(
                f"[SOP {spec.sop}] {spec.name}: turn the OLf knob back to the reference "
                f"{reference:#06x} (it reads {now:#06x}, {now - reference:+#x}).\nType 'done', "
                "'write' (nimbus writes the reference under FLC; the knob is inactive until "
                "nimbus releases OLf before your next OLf step), or 'abort': ",
                ("done", "write", "abort"))
            self.log.add(DecisionRecord(
                step=spec.name, decided_by="operator",
                decision={"done": "OLf knob turned back", "write": "OLf reference written",
                          "abort": "aborted"}[reply],
                state_before=optics_digest(optics.state()),
                reasoning={"olf_reads": hex(now), "olf_reference": hex(reference)}))
            if reply == "abort":
                return "abort"
            if reply == "write":
                optics.set_lens("OLf", reference, why=f"{spec.name}: the operator asked")
                return "written under FLC (operator's choice)"
        return "not turned back"

    def _free_olf_knob(self, optics: OpticsSession, spec: StepSpec) -> None:
        """Before the operator uses the OLf knob: release an FLC hold nimbus left on it.

        Only for a run that started with OLf off FLC; the beam goes to the
        knob's value, which is recorded.
        """
        olf = optics.state()["lenses"]["OLf"]
        if olf["flc"] and not optics.olf_start["flc"]:
            optics.release_lens("OLf", why=f"{spec.name}: free the OLf knob for the operator")
            after = optics.state()["lenses"]["OLf"]
            self._engine(optics, spec.name, "OLf released for the knob",
                         olf_before=hex(int(olf["value"])), olf_after=hex(int(after["value"])))

    def _go_or_hand(self, optics: OpticsSession, spec: StepSpec) -> str:
        """Supervised: may the camera step start? 'go', 'hand' or 'abort'."""
        rocks = _rocks(spec)
        reply, note = "abort", ""
        for _ in range(5):
            plan = _BY_CAMERA["tilt_held" if _holds_olf(spec) else spec.kind].format(
                quantity=spec.params.get("quantity", "probe"),
                knob=spec.params.get("knob", "BA1"), rock=optics.olf_rock)
            answer = str(self.ask(
                f"{note}[SOP {spec.sop}] {spec.name}: nimbus will {plan}, on the Screen Camera."
                "\nType 'go', 'hand' (you do it by hand), "
                + (f"'rock <counts>' (rock OLf wider or narrower{self._max_text(optics)}), "
                   if rocks else "") + "or 'abort': ")).strip().lower()
            if answer in ("go", "hand", "abort"):
                reply = answer
                break
            if rocks:
                changed, note = self._set_rock(optics, spec.name, answer)
                if changed:
                    note = ""
        self.log.add(DecisionRecord(
            step=spec.name, decided_by="operator",
            decision={"go": "camera step approved", "hand": "taken by hand",
                      "abort": "aborted"}[reply],
            state_before=optics_digest(optics.state()), reasoning={"plan": plan}))
        return reply

    def _approve(self, optics: OpticsSession, step: str, action: dict,
                 kind: str | None = None) -> bool | str:
        """Supervised 'move': one correction, proposed before it is written.

        A deflector correction may be answered ``limit <counts>``: the knob's
        move limit changes for the rest of the run, and :data:`RECAP` asks the
        controller to clip again and re-propose. In a step that rocks OLf,
        ``rock <counts>`` changes the rock and measures the step again.
        """
        shown = ", ".join(f"{k} {v}" for k, v in action.items())
        knob = action.get("knob")
        can_limit = "delta" in action and knob in MAX_STEP_CAPS
        options = ("'y', 'n' (you make it by hand), "
                   + (f"'limit <counts>' (largest {knob} move; now {optics.step_caps[knob]}, "
                      f"at most {MAX_STEP_CAPS[knob]}), " if can_limit else "")
                   + (f"'rock <counts>' (OLf rock, now {optics.olf_rock:#x}; measure again), "
                      if kind in ROCK_KINDS else "")
                   + "or 'abort': ")
        reply, note = None, ""
        for _ in range(5):
            answer = str(self.ask(f"{note}  {step}: propose {shown}\n  Apply? {options}")
                         ).strip().lower()
            if answer in ("y", "n", "abort"):
                reply = answer
                break
            words = answer.split()
            if kind in ROCK_KINDS and words[:1] == ["rock"]:
                changed, note = self._set_rock(optics, step, answer)
                if changed:
                    raise _RockChanged()
                continue
            if can_limit and len(words) == 2 and words[0] == "limit":
                counts = _parse_counts(words[1])
                if counts is None or not 0 < counts <= MAX_STEP_CAPS[knob]:
                    note = (f"  not a {knob} limit: give 1 to {MAX_STEP_CAPS[knob]} counts "
                            "(decimal, or hex as 0x...)\n")
                    continue
                old = optics.step_caps[knob]
                optics.step_caps[knob] = counts
                self.log.add(DecisionRecord(
                    step=step, decided_by="operator", decision=f"{knob} move limit changed",
                    action={"knob": knob, "limit_before": old, "limit": counts},
                    state_before=optics_digest(optics.state())))
                return RECAP
        reply = reply or "abort"
        self.log.add(DecisionRecord(
            step=step, decided_by="operator",
            decision={"y": "correction approved", "n": "correction declined",
                      "abort": "aborted"}[reply],
            action=dict(action), state_before=optics_digest(optics.state())))
        if reply == "abort":
            raise _Aborted()
        return reply == "y"

    def _confirm(self, optics: OpticsSession, step: str, report: dict,
                 obs: Any = None, kind: str | None = None) -> bool:
        """Supervised 'move': after a correction is written, keep it or put it back.

        The correction is already on the column when this is asked, so the
        operator can judge it on the screen; the frame nimbus judged is saved
        with its markers (``frames_dir``) to compare with.

        A report with a ``verdict`` ("no tilt", "aperture centred") wrote
        nothing: the operator accepts it, or rocks again (``rock <counts>``),
        or takes the step by hand.
        """
        verdict = report.get("verdict")
        frame = self._save_check_frame(step, report, obs)
        halo = "halo_x" in (getattr(obs, "values", None) or {})
        where = ((f"\n  The frame nimbus judged: {frame}\n  (green +: the halo centre, red o: "
                  "the bright spot)" if halo else
                  f"\n  The frame nimbus judged: {frame}\n  (green +: target, red o: the probe "
                  "now, yellow o: before)") if frame else "")
        rock = (f"'rock <counts>' (rock OLf again, now {optics.olf_rock:#x}"
                f"{self._max_text(optics)}), " if kind in ROCK_KINDS else "")
        if verdict and "core_offset_px" in report:
            prompt = (f"  {step}: nimbus sees {verdict}: the bright spot is "
                      f"{report['core_offset_px']} px from the halo centre, with OLf at "
                      f"{report.get('olf_side', '+0x0')} (halo {report.get('halo_width_px')} px "
                      f"wide, tolerance {report.get('tol_px')} px).{where}\n  Accept? 'y', "
                      f"'n' (you check it by hand), {rock}or 'abort': ")
            decisions = {"y": f"'{verdict}' accepted", "n": f"'{verdict}' not accepted",
                         "abort": "aborted"}
        elif verdict:
            shift = report.get("through_focus_shift_px")
            prompt = (f"  {step}: nimbus sees {verdict}: the probe moves {shift} px with OLf "
                      f"rocked ±{report.get('rock', optics.olf_rock):#x} (tolerance "
                      f"{report.get('tol_px')} px).{where}\n  A rock too small to show the "
                      "beam's shadow also shows nothing. Accept? 'y', 'n' (you check it by "
                      f"hand), {rock}or 'abort': ")
            decisions = {"y": f"'{verdict}' accepted", "n": f"'{verdict}' not accepted",
                         "abort": "aborted"}
        else:
            shown = ", ".join(f"{k} {v}" for k, v in report.items() if k != "warning")
            warning = f"\n  WARNING: {report['warning']}." if report.get("warning") else ""
            prompt = (f"  {step}: applied {shown}{warning}{where}\n  The correction is ON the "
                      "column now. Keep it? 'y', 'n' (put it back; you take the step by hand), "
                      + (rock.replace("rock OLf again", "keep it, rock OLf again")
                         if rock else "") + "or 'abort': ")
            decisions = {"y": "correction kept", "n": "correction not kept", "abort": "aborted"}
        reply, note = "abort", ""
        for _ in range(5):
            answer = str(self.ask(note + prompt)).strip().lower()
            if answer in ("y", "n", "abort"):
                reply = answer
                break
            if kind in ROCK_KINDS and answer.split()[:1] == ["rock"]:
                changed, note = self._set_rock(optics, step, answer)
                if changed:
                    # A correction on the column stays: the step measures
                    # again from here.
                    raise _RockChanged()
        self.log.add(DecisionRecord(
            step=step, decided_by="operator",
            decision=decisions[reply],
            action=dict(report), state_before=optics_digest(optics.state()),
            reasoning={"frame": frame.name} if frame else {}))
        if reply == "abort":
            raise _Aborted()
        return reply == "y"

    def _set_rock(self, optics: OpticsSession, step: str, answer: str) -> tuple[bool, str]:
        """``rock <counts>``: set the OLf rock. (True, "") if set, else (False, a note)."""
        words = answer.split()
        counts = _parse_counts(words[1]) if len(words) == 2 and words[0] == "rock" else None
        if counts is None or counts <= 0:
            return False, ("  not an OLf rock: 'rock <counts>', a positive number of counts "
                           "(decimal, or hex as 0x...)\n")
        if optics.olf_max is not None and optics.olf_reference + counts > optics.olf_max:
            return False, (f"  OLf rock {counts:#x} would take OLf to "
                           f"{optics.olf_reference + counts:#06x}, above the maximum OLf "
                           f"{optics.olf_max:#06x}\n")
        old = optics.olf_rock
        optics.set_olf_rock(counts)
        self.log.add(DecisionRecord(
            step=step, decided_by="operator", decision="OLf rock changed",
            action={"rock_before": old, "rock": counts},
            state_before=optics_digest(optics.state())))
        return True, ""

    @staticmethod
    def _max_text(optics: OpticsSession) -> str:
        return (f"; OLf at most {optics.olf_max:#06x}" if optics.olf_max is not None else "")

    def _save_check_frame(self, step: str, report: dict, obs: Any) -> Path | None:
        """The observation's frame as a marked picture, or None (no dir, no image, or failed).

        A picture that cannot be written must not stop an alignment: the
        operator still has the numbers and the screen.
        """
        image = getattr(obs, "image", None)
        if self.frames_dir is None or image is None:
            return None
        from ..check_frames import write_check_frame

        rows, cols = np.asarray(image).shape[:2]
        target = getattr(self.camera, "target", None) or ((cols - 1) / 2.0, (rows - 1) / 2.0)
        values = getattr(obs, "values", {}) or {}
        probe = None
        legend = None
        if "halo_x" in values and "core_x" in values:
            # The tilt is judged spot against halo, not against the frame centre.
            target = (float(values["halo_x"]), float(values["halo_y"]))
            probe = (float(values["core_x"]), float(values["core_y"]))
            legend = "green +: halo centre   red o: bright spot"
        elif "dx_px" in values and "dy_px" in values:
            probe = (target[0] + float(values["dx_px"]), target[1] + float(values["dy_px"]))
        before = report.get("offset_px_before")
        before_xy = (target[0] + before[0], target[1] + before[1]) if before else None
        self._frames_saved += 1
        name = f"{self._frames_saved:03d}_{step}.png"
        side = report.get("olf_side")
        at = f", OLf {side}" if side is not None else ""
        try:
            # The raw frame beside the picture: the picture is stretched for
            # the eye, the numbers need the counts (F200, 2026-12-07).
            self.frames_dir.mkdir(parents=True, exist_ok=True)
            np.save(self.frames_dir / name.replace(".png", ".npy"), np.asarray(image))
            return write_check_frame(
                image, self.frames_dir / name, target_xy=target, probe_xy=probe,
                before_xy=before_xy, legend=legend,
                title=(f"{step}: {report['verdict']}, OLf rock ±{report.get('rock', 0):#x}{at}"
                       if report.get("verdict") else
                       f"{step}: {report['label']}" if report.get("label") else
                       f"{step}: after {report.get('knob')} {report.get('delta')}{at}"))
        except Exception as exc:  # noqa: BLE001 - a picture is never worth a run
            self._engine_note(step, f"check frame not written: {type(exc).__name__}: {exc}")
            return None

    def _engine_note(self, step: str, decision: str) -> None:
        self.log.add(DecisionRecord(step=step, decided_by="engine", decision=decision))

    def _controller(self, spec: StepSpec, optics: OpticsSession) -> controllers.ControllerResult:
        kwargs = dict(spec.params)
        kwargs["step"] = spec.name
        if spec.kind == "stigmation" and getattr(self, "_focus_fit", None):
            kwargs.setdefault("focus_fit", self._focus_fit)
        # A tilt judged on the held beam does not rock, so offers no 'rock'.
        rock_kind = spec.kind if _rocks(spec) else None
        if self.supervise == "move":
            kwargs["approve"] = (lambda step, action:
                                 self._approve(optics, step, action, kind=rock_kind))
            if spec.kind in ("centre", "tilt", "stigmation", "aperture"):
                kwargs["confirm"] = (lambda step, report, obs=None:
                                     self._confirm(optics, step, report, obs, kind=rock_kind))
        if spec.kind == "tilt" and self.frames_dir is not None:
            kwargs["show"] = lambda step, label, obs: self._save_check_frame(
                step, {"label": label}, obs)
        run = {
            "centre": controllers.centre,
            "tilt": controllers.correct_tilt,
            "focus": controllers.focus,
            "stigmation": controllers.correct_stigmation,
            "aperture": controllers.check_aperture,
        }[spec.kind]
        return run(optics, _GuardedObserver(self.camera), self.log, **kwargs)

    def _ensure_mode(self, optics: OpticsSession, spec: StepSpec) -> None:
        if spec.mode is None:
            return
        here = (self.microscope.get_function_mode() or {}).get("index")
        if here != MODE_INDEX[spec.mode]:
            optics.select_function_mode(spec.mode, why=f"{spec.name} runs in {spec.mode}")

    # --- deterministic steps -----------------------------------------------------------

    def _set_aperture(self, optics: OpticsSession, spec: StepSpec) -> tuple[str, str]:
        """Move a motorised aperture to the step's hole, or hand the step to the operator."""
        from ...microscopes.capabilities import has_capability

        aperture = spec.params["aperture"]
        hole = spec.params["hole"]
        if hole == "small":
            hole = self.small_cla_hole
        mover = getattr(self.microscope, "set_aperture_hole", None)
        why = None
        if hole is None:
            why = "no hole named for it"
        elif not callable(mover) or has_capability(self.microscope, "aperture_control") is False:
            why = "this server cannot move apertures"
        else:
            try:
                reply = mover(aperture, int(hole))
            except Exception as exc:  # noqa: BLE001 - the operator can still do it
                why = f"the move failed: {type(exc).__name__}: {exc}"
            else:
                self._engine(optics, spec.name, f"{aperture} to hole {int(hole)}",
                             sop=spec.sop, **dict(reply))
                return "ok", ""
        self._engine(optics, spec.name, f"{aperture} left to the operator", why=why)
        text = spec.instruction + ("" if hole is None or "cannot" in why
                                   else f" (nimbus could not: {why})")
        if not self._operator_does(optics, spec, text):
            return "abort", "aborted"
        self._read_aperture(optics, spec, aperture, hole)
        return "ok", ""

    def _retract_detector(self, optics: OpticsSession, spec: StepSpec) -> tuple[str, str]:
        """SOP 6.3: the HAADF out of the beam, by the server where it can, else the operator.

        The server reports the state *after* the call, so "retracted" is read,
        not assumed. Whether the operator's "DF detector" is this HAADF is not
        yet known (2026-12-07), so the operator step after this one still asks
        them to check it.
        """
        from ...microscopes.capabilities import has_capability

        retract = getattr(self.microscope, "retract_detector", None)
        why = None
        if not callable(retract) or has_capability(self.microscope, "detector_mechanics") is False:
            why = "this server cannot move the detector"
        else:
            try:
                inserted = retract()
            except Exception as exc:  # noqa: BLE001 - the operator can still do it
                why = f"the retract failed: {type(exc).__name__}: {exc}"
            else:
                if not inserted:
                    self._engine(optics, spec.name, "HAADF retracted", sop=spec.sop,
                                 inserted_after=bool(inserted))
                    return "ok", ""
                why = "the HAADF still reads inserted after the retract"
        self._engine(optics, spec.name, "HAADF left to the operator", why=why)
        text = spec.instruction + ("" if "cannot" in why else f" (nimbus could not: {why})")
        return ("ok", "") if self._operator_does(optics, spec, text) else ("abort", "aborted")

    def _insert_detector(self, optics: OpticsSession, spec: StepSpec) -> tuple[str, str]:
        """3.14: the HAADF back in, by the server where it can, else the operator; read back."""
        from ...microscopes.capabilities import has_capability

        insert = getattr(self.microscope, "insert_detector", None)
        why = None
        if not callable(insert) or has_capability(self.microscope, "detector_mechanics") is False:
            why = "this server cannot move the detector"
        else:
            try:
                inserted = insert()
            except Exception as exc:  # noqa: BLE001 - the operator can still do it
                why = f"the insert failed: {type(exc).__name__}: {exc}"
            else:
                if inserted:
                    self._engine(optics, spec.name, "HAADF inserted", sop=spec.sop,
                                 inserted_after=bool(inserted))
                    return "ok", ""
                why = "the HAADF still reads retracted after the insert"
        self._engine(optics, spec.name, "HAADF left to the operator", why=why)
        text = spec.instruction + ("" if "cannot" in why else f" (nimbus could not: {why})")
        return ("ok", "") if self._operator_does(optics, spec, text) else ("abort", "aborted")

    def _read_aperture(self, optics: OpticsSession, spec: StepSpec, aperture: str,
                       wanted: Any) -> None:
        """Record which hole the operator left the aperture on, where the server can read it.

        2026-12-07: a hole put in by hand was recorded only as "done". A read
        that fails is noted and never stops the run.
        """
        from ...microscopes.capabilities import has_capability

        reader = getattr(self.microscope, "get_aperture", None)
        if not callable(reader) or has_capability(self.microscope, "aperture_control") is False:
            return
        try:
            reply = dict(reader(aperture))
        except Exception as exc:  # noqa: BLE001 - a record, not a gate
            self._engine(optics, spec.name, f"{aperture} could not be read",
                         error=f"{type(exc).__name__}: {exc}")
            return
        read = reply.get("hole")
        self._engine(optics, spec.name, f"{aperture} read as hole {read} after the operator",
                     sop=spec.sop, **reply,
                     **({"expected_hole": int(wanted), "matches": read == int(wanted)}
                        if wanted is not None else {}))

    def _copy_to_mag(self, optics: OpticsSession, spec: StepSpec) -> tuple[str, str]:
        """SOP 6.5: MAG gets the condenser reached in ALIGN.

        **FLC is global on the F200** (measured 2026-11-16): a lens under FLC
        has one value in every mode, so CL3 and CM -- moved through FLC in the
        CM ramp -- are already in MAG. A lens still off FLC (CL1, CL2 when only
        the probe size set them) reads its *own* preset in each mode, so it is
        **pinned** first: put under FLC at the value it already has in ALIGN.
        That is a zero-size write -- nothing on the beam changes -- and it makes
        the ALIGN value the MAG value too. Then MAG is read back.

        If MAG still disagrees -- an instrument where FLC is per mode after
        all -- the lens is moved in MAG in capped writes, as this step used to
        do, and the record says so.
        """
        align = optics.state()
        values = {n: align["lenses"][n]["value"] for n in COPIED_LENSES}
        pinned = [n for n in COPIED_LENSES if not align["lenses"][n]["flc"]]
        for name in pinned:
            optics.set_lens(name, values[name], why=f"{spec.name}: pin {name} under FLC in ALIGN")
        optics.select_function_mode("MAG", why="check the condenser in MAG")
        mag = optics.state()["lenses"]
        moved = []
        for name, value in values.items():
            if mag[name] != {"value": value, "flc": True}:
                moved.append(name)
                optics.move_lens(name, value, why=f"{spec.name}: MAG disagreed; copy {name} from ALIGN")
        self._copied = values
        decision = ("condenser already shared with MAG" if not moved
                    else "MAG disagreed; copied the condenser into MAG")
        self._engine(optics, spec.name, decision,
                     values={k: hex(v) for k, v in values.items()},
                     pinned_in_align=pinned, moved_in_mag=moved)
        return "ok", ""

    def _round_trip(self, optics: OpticsSession, spec: StepSpec) -> tuple[str, str]:
        """SOP 6.5 step 4: the values must survive MAG -> ALIGN -> MAG."""
        copied = getattr(self, "_copied", None)
        if not copied:
            return "failed", "nothing has been copied into MAG yet"
        optics.select_function_mode("Alignment", why="round-trip check")
        align = {n: optics.state()["lenses"][n]["value"] for n in COPIED_LENSES}
        optics.select_function_mode("MAG", why="round-trip check")
        mag = {n: optics.state()["lenses"][n]["value"] for n in COPIED_LENSES}
        bad = {n: (hex(align[n]), hex(mag[n])) for n in COPIED_LENSES
               if not (align[n] == mag[n] == copied[n])}
        self._engine(optics, spec.name, "round trip " + ("failed" if bad else "held"),
                     differences=bad)
        return ("failed", f"MAG and ALIGN disagree after a round trip: {bad}") if bad \
            else ("ok", "")

    # --- the operator ---------------------------------------------------------------------

    def _keep_after_stop(self, optics: OpticsSession, stopped_at: str | None, reason: str,
                         run_start: dict) -> bool:
        """A run that stopped: put the column back, or leave it as the operator has it?

        On 2026-12-07 the operator aligned BA2 by hand, aborted at the next
        step, and the abort put BA2 back to where the run started. Now the
        operator chooses. Anything but 'keep' restores: the safe default. A
        failed write or another exception never gets here and always restores.
        """
        moved = _moved_since(run_start, optics.state())
        shown = "; ".join(f"{k} {v}" for k, v in moved.items()) or "nothing"
        prompt = (f"The run stopped at {stopped_at}: {reason}.\n  Changed since the run "
                  f"started: {shown}.\nType 'restore' (put the column back as the run found "
                  "it) or 'keep' (leave it as it is now): ")
        reply = "restore"
        for _ in range(3):
            answer = str(self.ask(prompt)).strip().lower()
            if answer in ("restore", "keep"):
                reply = answer
                break
        self.log.add(DecisionRecord(
            step=stopped_at or "end", decided_by="operator",
            decision="column kept as it is" if reply == "keep" else "column restored",
            state_before=optics_digest(optics.state()),
            reasoning={"changed_since_start": moved}))
        return reply == "keep"

    def _reply(self, prompt: str, accepted: tuple[str, ...]) -> str:
        for _ in range(5):
            reply = str(self.ask(prompt)).strip().lower()
            if reply in accepted:
                return reply
        return "abort"

    def _operator_does(self, optics: OpticsSession, spec: StepSpec, text: str) -> bool:
        before = optics.state()
        reply = self._reply(f"[SOP {spec.sop}] {text}\nType 'done' when finished, "
                            "or 'abort': ", ("done", "abort"))
        self.log.add(DecisionRecord(
            step=spec.name, decided_by="operator",
            decision="done by hand" if reply == "done" else "aborted",
            state_before=optics_digest(before), state_after=optics_digest(optics.state()),
            reasoning={"instruction": text}))
        return reply == "done"

    def _operator_fixes(self, optics: OpticsSession, spec: StepSpec, message: str) -> bool:
        before = optics.state()
        reply = self._reply(f"[SOP {spec.sop}] {spec.name}: {message}\nFix it and type "
                            "'done' to retry the step, or 'abort': ", ("done", "abort"))
        self.log.add(DecisionRecord(
            step=spec.name, decided_by="operator",
            decision="fixed, retry" if reply == "done" else "aborted",
            state_before=optics_digest(before), state_after=optics_digest(optics.state()),
            reasoning={"handover": message}))
        return reply == "done"

    def _engine(self, optics: OpticsSession, step: str, decision: str, **reasoning: Any) -> None:
        self.log.add(DecisionRecord(step=step, decided_by="engine", decision=decision,
                                    state_before=optics_digest(optics.state()),
                                    reasoning=reasoning))
