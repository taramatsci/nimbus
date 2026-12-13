"""The nanobeam (quasi-parallel STEM) alignment as one call.

``align_nanobeam`` is the building block a session calls before a nanobeam
acquisition: it saves the normal-STEM starting state (the way back), runs the
per-CM loop (``per_cm_procedure`` through ``AlignmentEngine``) and writes every
decision to the session folder, also when the run fails. The acquisition after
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
from .procedure import PER_CM_FINAL, PER_CM_STEP, AlignmentEngine, EngineResult, per_cm_procedure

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
        }

    def write_decisions(self, directory: str | Path) -> Path:
        """The decision log again, beside an archive (``<directory>/alignment_decisions.jsonl``).

        Call it after the acquisition so decisions added since (e.g. the
        operator's go-ahead to scan) are included.
        """
        self.log.write_jsonl(self.decisions_path)
        Path(directory).mkdir(parents=True, exist_ok=True)
        return self.log.write_jsonl(Path(directory) / DECISIONS_FILE)


def _judged_by(log: DecisionLog) -> dict[str, str]:
    return {r.step: r.reasoning["judged_by"] for r in log.records
            if r.decision == "step done" and "judged_by" in r.reasoning}


def align_nanobeam(
    microscope: Any,
    *,
    ask: Callable[[str], str],
    olf_max: int,
    session_dir: str | Path,
    final_cm: int = PER_CM_FINAL,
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
    small CA and HAADF in (SOP 3.1). ``ask`` puts each handover to the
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
        ).run(per_cm_procedure(final_cm=final_cm, cm_step=cm_step))
    finally:
        log.write_jsonl(decisions)        # the record of what was done to the column

    aligned = NanobeamAlignment(
        completed=result.completed, reason=result.reason, stopped_at=result.stopped_at,
        final_cm=final_cm, olf_max=olf_max, session_dir=session, decisions_path=decisions,
        baseline=baseline, baseline_path=baseline_path, judged_by=_judged_by(log),
        log=log, engine=result,
    )
    (session / SUMMARY_FILE).write_text(json.dumps(aligned.summary(), indent=1), encoding="utf-8")
    return aligned


def load_alignment_summary(session_dir: str | Path) -> dict[str, Any]:
    """The summary ``align_nanobeam`` saved in ``session_dir``, for a later acquisition.

    Raises ``FileNotFoundError`` when the folder holds no alignment.
    """
    return json.loads((Path(session_dir) / SUMMARY_FILE).read_text(encoding="utf-8"))


def copy_decisions(session_dir: str | Path, directory: str | Path) -> Path:
    """An alignment session's decision log, copied beside an archive."""
    Path(directory).mkdir(parents=True, exist_ok=True)
    return Path(shutil.copy2(Path(session_dir) / DECISIONS_FILE, Path(directory) / DECISIONS_FILE))
