"""The nanobeam (quasi-parallel STEM) alignment as one call.

``align_nanobeam`` is the building block a session calls before a nanobeam
acquisition: it saves the normal-STEM starting state (the way back), runs the
alignment through ``AlignmentEngine`` and writes every decision to the session
folder, also when the run fails.

Two routes (``route``): ``"one_step"``, the default since the user's decision
of 2026-12-18 (``one_step_procedure``: CM and CL3 typed to their values in one
write each, BA2/BA1 trimmed on the condensed spot, each sample focused by
stage Z with the lens state fixed, Z recorded); ``"per_cm"``, the operator's
per-CM loop of 2026-12-11 (``per_cm_procedure``), kept as the fallback. The acquisition after
it is the caller's: ``examples/nanobeam_alignment.ipynb`` only aligns;
``examples/particle_4dstem.ipynb`` can align first (or point at an earlier
session folder, ``load_alignment_summary``) and archives the summary with every
scan.

Who judges each step is a parameter, not a different function: today the
operator judges most steps (``camera=None``); as the camera controllers are
settled on the column, ``camera_for`` grows and the same call needs fewer
answers, until it runs unattended.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Collection

from ..decision_records import DecisionLog
from .normal_stem import capture_baseline, save_baseline
from .procedure import (ONE_STEP_PASSES, PER_CM_FINAL, PER_CM_STEP, AlignmentEngine,
                        EngineResult, one_step_procedure, per_cm_procedure)

#: The routes ``align_nanobeam`` can take, the default first.
ROUTES = ("one_step", "per_cm")

#: Written in the session folder, and by ``write_decisions`` beside an archive.
DECISIONS_FILE = "alignment_decisions.jsonl"
BASELINE_FILE = "normal_stem_baseline.json"
#: ``NanobeamAlignment.summary()``, so a later session can name this alignment.
SUMMARY_FILE = "alignment_summary.json"
FRAMES_DIR = "alignment_frames"


@dataclass
class NanobeamAlignment:
    """What ``align_nanobeam`` did. ``completed`` is the only go/no-go."""

    completed: bool
    reason: str
    stopped_at: str | None
    final_cm: int
    olf_max: int
    session_dir: Path
    decisions_path: Path
    #: The normal-STEM deflectors read before the alignment, for
    #: ``return_to_normal_stem``; None when ``save_baseline=False``.
    baseline: dict | None
    baseline_path: Path | None
    #: Step name -> "camera" or "operator", for every step that was judged.
    judged_by: dict[str, str]
    log: DecisionLog
    engine: EngineResult = field(repr=False)
    #: "one_step" or "per_cm".
    route: str = "one_step"
    #: CL3 as typed by the one-step route, or None (focused by hand / the loop).
    cl3: int | None = None
    #: Stage Z read after the Z focus, in µm, or None (not reached, unreadable,
    #: or the per-CM loop, which focuses with CL3).
    stage_z_um: float | None = None
    #: OLf the run started with: the fixed value every rock returned to.
    olf_reference: int | None = None

    def summary(self) -> dict[str, Any]:
        """JSON-able, for an acquisition's ``extra_parameters``."""
        return {
            "completed": self.completed,
            "reason": self.reason,
            "stopped_at": self.stopped_at,
            "final_cm": self.final_cm,
            "olf_max": self.olf_max,
            "judged_by": dict(self.judged_by),
            "session_dir": str(self.session_dir),
            "decisions": DECISIONS_FILE,
            "baseline_warnings": list((self.baseline or {}).get("warnings", [])),
            "route": self.route,
            "cl3": None if self.cl3 is None else hex(self.cl3),
            "olf_reference": None if self.olf_reference is None else hex(self.olf_reference),
            "stage_z_um": self.stage_z_um,
        }

    def write_decisions(self, directory: str | Path) -> Path:
        """The decision log again, beside an archive (``<directory>/alignment_decisions.jsonl``).

        Call it after the acquisition so decisions added since (e.g. the
        operator's go-ahead to scan) are included.
        """
        self.log.write_jsonl(self.decisions_path)
        Path(directory).mkdir(parents=True, exist_ok=True)
        return self.log.write_jsonl(Path(directory) / DECISIONS_FILE)


def _recorded(log: DecisionLog, decision: str, key: str) -> Any:
    """The last value of ``key`` the engine recorded with ``decision``, or None."""
    for r in reversed(log.records):
        if r.decided_by == "engine" and r.decision == decision and key in r.reasoning:
            return r.reasoning[key]
    return None


def _judged_by(log: DecisionLog) -> dict[str, str]:
    return {r.step: r.reasoning["judged_by"] for r in log.records
            if r.decision == "step done" and "judged_by" in r.reasoning}


def align_nanobeam(
    microscope: Any,
    *,
    ask: Callable[[str], str],
    olf_max: int,
    session_dir: str | Path,
    route: str = "one_step",
    final_cm: int = PER_CM_FINAL,
    cl3: int | None = None,
    passes: int = ONE_STEP_PASSES,
    cm_step: int = PER_CM_STEP,
    camera: Any = None,
    camera_for: Collection[str] | None = None,
    supervise: str = "off",
    small_cla_hole: int | None = None,
    step_caps: dict | None = None,
    save_baseline_first: bool = True,
    log: DecisionLog | None = None,
) -> NanobeamAlignment:
    """Align the nanobeam from normal STEM at CM 0 up to ``final_cm``.

    Start in MAG on the specimen after the regular STEM alignment at CM 0,
    small CA and HAADF in (SOP 3.1).

    ``route="one_step"`` (default): CM jumps to ``final_cm`` and CL3 to
    ``cl3`` in one write each (``cl3=None``: the operator focuses with CL3),
    then ``passes`` BA2/BA1 trims on the condensed spot, and the sample is
    focused by stage Z with OLf left as the run found it; Z is recorded
    (``stage_z_um``). ``route="per_cm"``: the per-CM loop in ``cm_step``, the
    fallback; ``cl3`` and ``passes`` do not apply to it. ``ask`` puts each handover to the
    operator (``input`` at the microscope) and must return their answer;
    ``abort`` stops the run, which then asks to restore or keep the column.

    ``olf_max`` is required: the largest OLf value nimbus may write, given by
    the operator for this column (there is no fixed limit). ``camera`` with
    ``camera_for`` lets the screen camera judge those step kinds, each
    correction proposed to the operator first under ``supervise="move"``.

    ``save_baseline_first`` reads the normal-STEM deflectors in ALIGN and MAG
    (it switches between them and comes back) and saves them in
    ``session_dir`` for ``return_to_normal_stem``. A baseline warning means
    the column was not in normal STEM; it is returned, not raised.

    Never raises for a stopped alignment: check ``completed``.
    """
    if olf_max is None:
        raise ValueError("olf_max is required: the largest OLf value nimbus may write")
    if route not in ROUTES:
        raise ValueError(f"route must be one of {ROUTES}, not {route!r}")
    if route == "per_cm" and cl3 is not None:
        raise ValueError("cl3 is typed only on the one-step route; the per-CM loop focuses with CL3")
    procedure = (one_step_procedure(final_cm=final_cm, cl3=cl3, passes=passes)
                 if route == "one_step" else per_cm_procedure(final_cm=final_cm, cm_step=cm_step))
    session = Path(session_dir)
    session.mkdir(parents=True, exist_ok=True)
    decisions = session / DECISIONS_FILE

    baseline = baseline_path = None
    if save_baseline_first:
        baseline = capture_baseline(microscope, source="align_nanobeam, before the alignment")
        baseline_path = save_baseline(baseline, session / BASELINE_FILE)

    log = log if log is not None else DecisionLog()
    try:
        result = AlignmentEngine(
            microscope, ask=ask, camera=camera, log=log,
            camera_for=camera_for if camera is not None else None,
            supervise=supervise if camera is not None else "off",
            olf_max=olf_max, small_cla_hole=small_cla_hole,
            frames_dir=session / FRAMES_DIR, step_caps=step_caps,
        ).run(procedure)
    finally:
        log.write_jsonl(decisions)        # the record of what was done to the column

    aligned = NanobeamAlignment(
        completed=result.completed, reason=result.reason, stopped_at=result.stopped_at,
        final_cm=final_cm, olf_max=olf_max, session_dir=session, decisions_path=decisions,
        baseline=baseline, baseline_path=baseline_path, judged_by=_judged_by(log),
        log=log, engine=result, route=route,
        cl3=None if route != "one_step" or cl3 is None else int(cl3),
        stage_z_um=_recorded(log, "Z recorded", "stage_z_um"),
        olf_reference=_olf_reference(log),
    )
    (session / SUMMARY_FILE).write_text(json.dumps(aligned.summary(), indent=1), encoding="utf-8")
    return aligned


def _olf_reference(log: DecisionLog) -> int | None:
    value = _recorded(log, "run started", "olf_reference")
    return None if value is None else int(value)


def load_alignment_summary(session_dir: str | Path) -> dict[str, Any]:
    """The summary ``align_nanobeam`` saved in ``session_dir``, for a later acquisition.

    Raises ``FileNotFoundError`` when the folder holds no alignment.
    """
    return json.loads((Path(session_dir) / SUMMARY_FILE).read_text(encoding="utf-8"))


def copy_decisions(session_dir: str | Path, directory: str | Path) -> Path:
    """An alignment session's decision log, copied beside an archive."""
    Path(directory).mkdir(parents=True, exist_ok=True)
    return Path(shutil.copy2(Path(session_dir) / DECISIONS_FILE, Path(directory) / DECISIONS_FILE))
