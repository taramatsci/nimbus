"""Particle surveys an agent session refers to by id.

The notebooks' particle workflows are a survey, particles found on it, a
person choosing which to measure, and one run per chosen particle
(``examples/particle_4dstem.ipynb``, ``examples/particle_eds.ipynb``). Through
an agent the same steps are separate requests: a survey request, then a
request naming that survey's id and the chosen particle numbers. So the
coordinator keeps each survey, with the particles found on it, between the
two.

A survey belongs to the principal that asked for it and to the ownership epoch
it was taken in, and it goes stale: the specimen drifts and the stage can be
moved. A request against a survey that is another agent's, from an earlier
epoch or too old is refused, not re-surveyed silently.

What a model is told about a survey (:meth:`Survey.public`) is a table of
numbers. The image itself never reaches the model: the operator sees it, with
the particles numbered and the chosen ones marked, as a file written by
:func:`write_overlay`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Optional, Sequence

import numpy as np

from ..processing.particle_targets import ParticleTarget, particle_box

logger = logging.getLogger(__name__)

Purpose = Literal["4dstem", "eds"]

#: A survey older than this is refused as a reference: the field has had time
#: to drift past what registration recovers. Seconds of the coordinator's clock.
MAX_AGE_S = 1800.0
#: The notebook's box rule: half-width = BOX_SCALE x radius + MARGIN_PX.
BOX_SCALE = 1.5
MARGIN_PX = 4
#: How many particles a survey's table lists for a model. A survey can find
#: more; the table says how many it left out.
MAX_LISTED = 32


@dataclass(frozen=True)
class SurveyDraft:
    """What a survey run hands back; the coordinator makes it a :class:`Survey`."""

    purpose: Purpose
    sample_id: str
    frame: Any  # HAADFFrame: image, pixel_size_m, rot90_k
    dwell_s: float
    detection: dict[str, Any]
    targets: tuple[ParticleTarget, ...]


@dataclass(frozen=True)
class Survey:
    survey_id: str
    principal: str
    run_id: str
    epoch: int
    created: float
    purpose: Purpose
    sample_id: str
    frame: Any
    dwell_s: float
    detection: dict[str, Any]
    targets: tuple[ParticleTarget, ...]

    @classmethod
    def from_draft(cls, draft: SurveyDraft, *, survey_id: str, principal: str,
                   run_id: str, epoch: int, created: float) -> "Survey":
        return cls(survey_id=survey_id, principal=principal, run_id=run_id, epoch=epoch,
                   created=created, purpose=draft.purpose, sample_id=draft.sample_id,
                   frame=draft.frame, dwell_s=draft.dwell_s, detection=dict(draft.detection),
                   targets=tuple(draft.targets))

    @property
    def image(self) -> np.ndarray:
        return np.asarray(self.frame.image)

    @property
    def shape(self) -> tuple[int, int]:
        rows, cols = self.image.shape[:2]
        return int(rows), int(cols)

    def target(self, number: int) -> Optional[ParticleTarget]:
        return next((t for t in self.targets if t.index == number), None)

    def box(self, number: int, scan_points: int
            ) -> tuple[Optional[tuple[int, int, int, int]], Optional[str]]:
        """The scan box over particle ``number`` for a square scan, by the notebook's rule."""
        t = self.target(number)
        if t is None:
            return None, "no such particle"
        return particle_box(t.row, t.col, t.radius_px, self.shape, (scan_points, scan_points),
                            box_scale=BOX_SCALE, margin_px=MARGIN_PX)

    def max_scan_points(self, number: int) -> int:
        """The largest square scan the particle's box takes: one survey pixel per point."""
        box, _ = self.box(number, 1)
        return 0 if box is None else int(min(box[2], box[3]))

    def fraction(self, t: ParticleTarget) -> tuple[float, float]:
        """Survey pixel -> field fraction, -1 at one edge, +1 at the other."""
        rows, cols = self.shape
        return (round(2 * t.row / max(rows - 1, 1) - 1, 3),
                round(2 * t.col / max(cols - 1, 1) - 1, 3))

    def particle(self, t: ParticleTarget) -> dict[str, Any]:
        row, col = self.fraction(t)
        out: dict[str, Any] = {"number": t.index, "row_fraction": row, "col_fraction": col,
                               "radius_px": round(t.radius_px, 1)}
        pixel = getattr(self.frame, "pixel_size_m", None)
        if pixel:
            out["radius_nm"] = round(t.radius_px * pixel * 1e9, 2)
        if self.purpose == "4dstem":
            out["max_scan_points"] = self.max_scan_points(t.index)
        return out

    def public(self, now: float) -> dict[str, Any]:
        """The survey as plain data for a model: no image, path or sample id."""
        rows, cols = self.shape
        pixel = getattr(self.frame, "pixel_size_m", None)
        return {
            "survey_id": self.survey_id,
            "purpose": self.purpose,
            "shape": [rows, cols],
            "pixel_nm": None if not pixel else round(pixel * 1e9, 4),
            "age_s": round(max(now - self.created, 0.0), 1),
            "detection_threshold": self.detection.get("threshold"),
            "particles_found": len(self.targets),
            "particles": [self.particle(t) for t in self.targets[:MAX_LISTED]],
        }

    def record(self) -> dict[str, Any]:
        """What each per-particle run archives about the survey it was chosen on."""
        return {
            "survey_id": self.survey_id,
            "survey_run_id": self.run_id,
            "purpose": self.purpose,
            "shape": list(self.shape),
            "dwell_s": self.dwell_s,
            "pixel_size_m": getattr(self.frame, "pixel_size_m", None),
            "rot90_k": int(getattr(self.frame, "rot90_k", 0) or 0),
            "detection": dict(self.detection),
            "box_rule": {"box_scale": BOX_SCALE, "margin_px": MARGIN_PX},
            "found": [vars(t) | {"box": None if t.box is None else list(t.box)}
                      for t in self.targets],
        }


def write_overlay(survey: Survey, path: Path, *, chosen: Sequence[int] | None = None,
                  scan_points: int | None = None) -> Optional[Path]:
    """The survey with its particles numbered, for the operator. Best effort.

    ``chosen`` marks the particles a request names (the notebook's
    ``CONFIRMED``); with ``scan_points`` each chosen particle's scan box is
    drawn at that scan size. Returns None, and the caller prints the table
    instead, when matplotlib is missing or cannot draw.
    """
    try:
        from matplotlib.figure import Figure

        from ..processing.particle_targets import plot_targets
    except ImportError:
        return None
    targets = _boxed(survey, scan_points)
    try:
        figure = Figure(figsize=(7, 7))
        axes = figure.add_subplot()
        plot_targets(survey.image, targets, chosen=None if chosen is None else list(chosen),
                     ax=axes)
        axes.set_axis_off()
        axes.set_title(f"survey {survey.survey_id[:8]}: "
                       + ("all particles" if chosen is None
                          else f"chosen {', '.join(str(n) for n in chosen)}"))
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=100)
    except (ImportError, OSError, RuntimeError, ValueError):
        logger.exception("Could not draw the survey overlay")
        return None
    return path


def _boxed(survey: Survey, scan_points: int | None) -> list[ParticleTarget]:
    """The survey's particles, each with its box for a ``scan_points`` square scan."""
    if scan_points is None:
        return list(survey.targets)
    return [ParticleTarget(t.index, t.row, t.col, t.sigma_px, t.radius_px,
                           *survey.box(t.index, scan_points)) for t in survey.targets]


def table(survey: Survey, chosen: Sequence[int] | None = None,
          scan_points: int | None = None) -> str:
    """The particle table as text, for the operator console."""
    from ..processing.particle_targets import describe_targets

    marks = "" if chosen is None else f"\nchosen: {', '.join(str(n) for n in chosen)}"
    return describe_targets(_boxed(survey, scan_points)) + marks
