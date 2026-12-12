"""Align the quasi-parallel probe, then capture point-by-point 4D-STEM with it.

The two halves already exist: ``nanobeam_procedure.AlignmentEngine`` running
the per-CM loop (SOP section 3, 2026-12-11) and ``pointwise_4dstem.run_pointwise_4dstem`` (the capture). This
joins them with the three things the join itself needs:

1. **No alignment, no scan.** The scan runs only if the alignment completed;
   an aborted or failed alignment has already been restored by its session.
2. **The operator confirms before the camera fires.** The alignment ends with
   the probe on the screen; the capture needs the screen up and the camera
   length set -- both the operator's (nimbus never moves the screen). The
   HAADF is moved by the scan itself, in for surveys and out for patterns
   (user decision 2026-11-11). The workflow says what it needs and waits for
   "scan".
3. **The alignment's decision records go with the capture**, as
   ``alignment_decisions.jsonl`` in the scan's run directory, so the data and
   the record of how its probe was made sit together. (The optics state
   itself is in every archived event already.)

Known gap, for the column: the SOP surveys HAADF at a short camera length
(~60 mm) and records patterns at a long one (~300 mm). nimbus can set the
camera length only in TEM DIFF, so a drift re-survey during the scan is taken
at the pattern camera length, where the HAADF may be faint. The drift check
then reports a low confidence and applies no correction -- safe, but drift
correction may in effect be off until the STEM camera length is controllable.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from ..experiments.pointwise_4dstem import Pointwise4DResult, run_pointwise_4dstem
from .decision_records import DecisionLog, DecisionRecord
from .nanobeam_procedure import AlignmentEngine, EngineResult, StepSpec, per_cm_procedure

DECISIONS_FILE = "alignment_decisions.jsonl"


@dataclass
class AlignAndScanResult:
    alignment: EngineResult
    scan: Pointwise4DResult | None
    #: Why no scan was taken, when none was.
    stopped: str | None = None
    decisions_path: Path | None = None


def align_and_scan(
    microscope: Any,
    *,
    ask: Callable[[str], str],
    scan: dict[str, Any],
    camera: Any = None,
    procedure: list[StepSpec] | None = None,
    log: DecisionLog | None = None,
) -> AlignAndScanResult:
    """Run the alignment; on success, confirm with the operator and scan.

    ``scan`` is the keyword arguments of ``run_pointwise_4dstem`` (sample_id,
    scan_shape, step_m, ed_exposure, survey_dwell, ...).
    """
    log = log if log is not None else DecisionLog()
    alignment = AlignmentEngine(microscope, ask=ask, camera=camera, log=log).run(
        procedure if procedure is not None else per_cm_procedure())
    if not alignment.completed:
        return AlignAndScanResult(alignment, None, stopped=f"alignment did not complete: "
                                  f"{alignment.reason}")

    shape = scan.get("scan_shape")
    prompt = (
        f"Alignment complete. Before the {shape[0]}x{shape[1]} point scan: raise the "
        "screen and set the camera length. nimbus moves the HAADF itself -- in for "
        "the survey, out for the patterns (on JEOL: one survey, out once) -- so the "
        "path below the specimen must be clear for it to move. Type 'scan' to start, "
        "or 'abort': "
        if shape else "Alignment complete. Type 'scan' to start the capture, or 'abort': "
    )
    reply = ""
    for _ in range(5):
        reply = str(ask(prompt)).strip().lower()
        if reply in ("scan", "abort"):
            break
    log.add(DecisionRecord(step="capture", decided_by="operator",
                           decision="start the scan" if reply == "scan" else "no scan",
                           reasoning={"prompt": prompt, "reply": reply}))
    if reply != "scan":
        return AlignAndScanResult(alignment, None, stopped="operator did not start the scan")

    # The capture is taken in STEM MAG, where the per-CM loop ends.
    select = getattr(microscope, "select_function_mode", None)
    if callable(select):
        select("MAG")
    result = run_pointwise_4dstem(microscope, **scan)

    path = None
    if result.directory is not None:
        path = log.write_jsonl(Path(result.directory) / DECISIONS_FILE)
    return AlignAndScanResult(alignment, result, decisions_path=path)
