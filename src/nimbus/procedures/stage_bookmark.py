"""Save and restore full microscope pose — a bookmark for "put it back".

Remote tomography prep is a sequence of risky moves (tilt, Z hunts, hand
nudges) any of which can walk the region of interest out of the field of view.
When that happens there is no operator at the column to eyeball it back. This
module is the safety net: capture the complete pose *before* the risky step, and
restore it if the ROI wanders off.

A :class:`StageBookmark` records the five stage axes (x, y, z, alpha, beta) plus
the fine correctors that also move the FOV — beam shift and defocus. It can be
kept in a notebook variable and/or written to JSON so it survives a kernel
restart.

Restore is deliberately conservative about ordering and backlash: the tilt axis
is moved first (at ``tilt_speed``), then the linear axes, optionally each
approached from a consistent side to take up gear backlash — the same discipline
the tilt series uses. Only what you ask for is restored (XY/Z/alpha default on;
beta and defocus default off) so a bookmark can't silently undo an autofocus or
knock a single-tilt holder's beta.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

from ..microscopes.capabilities import BeamShiftable, FocusControl, Tiltable
from ..microscopes.types import StagePosition


@dataclass(slots=True)
class StageBookmark:
    """A restorable snapshot of the microscope pose.

    Linear axes in metres, tilts in radians (matching :class:`StagePosition`).
    ``beam_shift`` is the native-unit ``{"X":.., "Y":..}`` dict; ``defocus`` is
    metres. ``label`` and ``timestamp`` are bookkeeping only.
    """

    x: float
    y: float
    z: float
    alpha: float
    beta: float
    beam_shift: Optional[dict] = None
    defocus: Optional[float] = None
    label: Optional[str] = None
    timestamp: Optional[float] = None

    @property
    def stage_position(self) -> StagePosition:
        return StagePosition(self.x, self.y, self.z, self.alpha, self.beta)

    def to_dict(self) -> dict:
        return {
            "x": self.x, "y": self.y, "z": self.z,
            "alpha": self.alpha, "beta": self.beta,
            "beam_shift": self.beam_shift, "defocus": self.defocus,
            "label": self.label, "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "StageBookmark":
        return cls(
            x=float(d["x"]), y=float(d["y"]), z=float(d["z"]),
            alpha=float(d["alpha"]), beta=float(d["beta"]),
            beam_shift=d.get("beam_shift"),
            defocus=None if d.get("defocus") is None else float(d["defocus"]),
            label=d.get("label"), timestamp=d.get("timestamp"),
        )

    def save_json(self, path: Union[str, Path]) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))
        return path

    @classmethod
    def load_json(cls, path: Union[str, Path]) -> "StageBookmark":
        return cls.from_dict(json.loads(Path(path).read_text()))

    def describe(self) -> str:
        bs = ""
        if self.beam_shift is not None:
            bs = f"  bs=({self.beam_shift.get('X', 0):.2e},{self.beam_shift.get('Y', 0):.2e})"
        df = "" if self.defocus is None else f"  df={self.defocus * 1e9:+.0f} nm"
        import numpy as np

        return (
            f"{self.label or 'bookmark'}: "
            f"x={self.x * 1e9:+.0f} nm  y={self.y * 1e9:+.0f} nm  z={self.z * 1e9:+.0f} nm  "
            f"α={np.rad2deg(self.alpha):+.2f}°  β={np.rad2deg(self.beta):+.2f}°{df}{bs}"
        )


def save_state(
    microscope,
    *,
    path: Optional[Union[str, Path]] = None,
    label: Optional[str] = None,
    read_beam_shift: bool = True,
    read_defocus: bool = True,
    verbose: bool = True,
) -> StageBookmark:
    """Capture the current pose as a :class:`StageBookmark`.

    Reads the stage position and, when the microscope supports them, the beam
    shift and current defocus. Writes JSON to ``path`` if given. Call this before
    any move that could lose the ROI — then :func:`restore_state` brings it back.
    """
    p = microscope.get_stage_position()

    bs = None
    if read_beam_shift and isinstance(microscope, BeamShiftable):
        try:
            bs = microscope.get_beam_shift()
        except Exception:  # noqa: BLE001 — beam shift optional
            bs = None

    df = None
    if read_defocus and isinstance(microscope, FocusControl):
        try:
            df = float(microscope.change_defocus(0.0))  # no-op read
        except Exception:  # noqa: BLE001 — focus read optional
            df = None

    bm = StageBookmark(
        x=float(p.x), y=float(p.y), z=float(p.z),
        alpha=float(p.alpha), beta=float(p.beta),
        beam_shift=bs, defocus=df, label=label, timestamp=time.time(),
    )
    if path is not None:
        saved = bm.save_json(path)
        if verbose:
            print(f"[bookmark] saved -> {saved}")
    if verbose:
        print(f"[bookmark] {bm.describe()}")
    return bm


def restore_state(
    microscope,
    bookmark: Union[StageBookmark, str, Path],
    *,
    restore_xy: bool = True,
    restore_z: bool = True,
    restore_alpha: bool = True,
    restore_beta: bool = False,
    restore_beam_shift: bool = True,
    restore_defocus: bool = False,
    tilt_speed: Optional[float] = 0.05,
    xyz_speed: Optional[float] = None,
    z_backlash: float = 0.0,
    alpha_backlash: float = 0.0,
    verbose: bool = True,
) -> StagePosition:
    """Drive the microscope back to a saved :class:`StageBookmark`.

    ``bookmark`` may be a :class:`StageBookmark` or a path to a JSON file written
    by :meth:`StageBookmark.save_json`. Tilt is restored first (at ``tilt_speed``),
    then the linear axes; set ``*_backlash`` > 0 to approach the tilt / Z target
    from a fixed side (over-travel then return) so gear backlash is taken up the
    same way each time. By default XY, Z and alpha are restored; enable
    ``restore_beta`` / ``restore_defocus`` explicitly.
    """
    if not isinstance(bookmark, StageBookmark):
        bookmark = StageBookmark.load_json(bookmark)
    if not isinstance(microscope, Tiltable):
        raise TypeError("restore_state requires a Tiltable microscope "
                        "(move_stage_by + get_stage_position).")

    def _goto_axis(target: float, current: float, key: str, backlash: float,
                   speed: Optional[float]) -> None:
        if backlash > 0:
            microscope.move_stage_by(**{key: float((target - backlash) - current)}, speed=speed)
            current = _axis_now(key)
        microscope.move_stage_by(**{key: float(target - current)}, speed=speed)

    def _axis_now(key: str) -> float:
        p = microscope.get_stage_position()
        return {"da": p.alpha, "db": p.beta, "dx": p.x, "dy": p.y, "dz": p.z}[key]

    # --- tilt first (largest FOV effect, wants controlled speed) -------------
    if restore_alpha:
        cur = microscope.get_stage_position()
        if abs(bookmark.alpha - cur.alpha) > 0:
            _goto_axis(bookmark.alpha, float(cur.alpha), "da", alpha_backlash, tilt_speed)
    if restore_beta:
        cur = microscope.get_stage_position()
        if abs(bookmark.beta - cur.beta) > 0:
            microscope.move_stage_by(db=float(bookmark.beta - cur.beta), speed=tilt_speed)

    # --- linear axes ---------------------------------------------------------
    if restore_z:
        cur = microscope.get_stage_position()
        if abs(bookmark.z - cur.z) > 0:
            _goto_axis(bookmark.z, float(cur.z), "dz", z_backlash, xyz_speed)
    if restore_xy:
        cur = microscope.get_stage_position()
        dx, dy = bookmark.x - cur.x, bookmark.y - cur.y
        if abs(dx) > 0 or abs(dy) > 0:
            microscope.move_stage_by(dx=float(dx), dy=float(dy), speed=xyz_speed)

    # --- fine correctors -----------------------------------------------------
    if restore_beam_shift and bookmark.beam_shift is not None and isinstance(
        microscope, BeamShiftable
    ):
        microscope.set_beam_shift(
            float(bookmark.beam_shift.get("X", 0.0)),
            float(bookmark.beam_shift.get("Y", 0.0)),
        )
    if restore_defocus and bookmark.defocus is not None and isinstance(
        microscope, FocusControl
    ):
        microscope.set_defocus(float(bookmark.defocus))

    pos = microscope.get_stage_position()
    if verbose:
        import numpy as np

        print(f"[bookmark] restored -> x={pos.x * 1e9:+.0f} nm  y={pos.y * 1e9:+.0f} nm  "
              f"z={pos.z * 1e9:+.0f} nm  α={np.rad2deg(pos.alpha):+.2f}°")
    return pos
