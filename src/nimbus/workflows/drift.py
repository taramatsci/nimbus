"""Drift: how a map is split into correctable bands, and how fast it moves.

An EDS map is one long unattended acquisition, and the field moves under it.
:func:`band_bounds` cuts the grid into row bands short enough that the
correction between them is worth making; :func:`measure_drift_rate` reports how
fast the field is moving, in metres per second, from two timed frames.

The rate is measurement only. Feeding it to TIA's own drift compensation
(``ScanningServer.SetDriftRate``) is the next session's experiment — nothing
here writes it, because nothing here knows whether TIA applies it to the
spot-mode positions an EDS map is made of.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from ..microscopes.types import HAADFFrame

#: How long one band should take. Short enough that drift within a band stays
#: under the correction it is worth stopping for, long enough that the ~1-2 s
#: realign between bands is a small fraction of the map. A guess informed by
#: the tilt-series recentring cadence, not a measurement: the drift rate that
#: would set it properly is scope question 4.
DRIFT_BAND_TARGET_S = 45.0


@dataclass(slots=True)
class DriftRate:
    """Field velocity measured between two frames.

    ``dx_m``/``dy_m`` is the displacement ``displacement_between`` measured
    from the first frame to the second, and the rates are that divided by the
    time actually elapsed between the two acquisitions.
    """

    x_m_per_s: float
    y_m_per_s: float
    dx_m: float
    dy_m: float
    elapsed_s: float


def band_bounds(
    rows: int,
    cols: int,
    eds_dwell: float,
    *,
    band_rows: int | None = None,
    target_s: float = DRIFT_BAND_TARGET_S,
) -> list[tuple[int, int]]:
    """Split an ``rows`` x ``cols`` map grid into ``(row_start, row_end)`` bands.

    With ``band_rows`` the caller has decided; otherwise the height is whole
    rows fitting in ``target_s`` at ``cols * eds_dwell`` seconds per row. A row
    that alone overruns the target still gets its own band — a band is at least
    one row, because half a row is not a thing the server can acquire.
    """
    rows, cols = int(rows), int(cols)
    if rows < 1 or cols < 1:
        raise ValueError(f"a map grid must have rows and columns, got {rows}x{cols}")
    if band_rows is not None:
        height = int(band_rows)
        if height < 1:
            raise ValueError(f"band_rows must be 1 or more, got {band_rows}")
    else:
        row_s = float(cols) * float(eds_dwell)
        height = rows if row_s <= 0.0 else int(float(target_s) // row_s)
    height = max(1, min(height, rows))
    return [(start, min(start + height, rows)) for start in range(0, rows, height)]


def measure_drift_rate(
    microscope,
    *,
    dwell: float,
    shape: tuple[int, int],
    offset: tuple[float, float] = (0.0, 0.0),
    interval_s: float = 30.0,
) -> DriftRate:
    """Two frames ``interval_s`` apart, and the velocity between them.

    Blocks for the interval with the beam wherever the caller left it — this
    is a measurement of the specimen's motion, so it deliberately changes
    nothing about the instrument. Returns metres per second in the image frame,
    in the sign convention every other correlation in this package uses
    (:func:`~nimbus.workflows.stage_alignment.displacement_between`).
    """
    from .stage_alignment import displacement_between

    first: HAADFFrame = microscope.acquire_haadf(dwell, shape, offset)
    t0 = time.monotonic()
    time.sleep(max(0.0, float(interval_s)))
    second: HAADFFrame = microscope.acquire_haadf(dwell, shape, offset)
    elapsed = time.monotonic() - t0
    dx, dy = displacement_between(first, second)
    if elapsed <= 0.0:
        raise RuntimeError(
            "the two frames came back in no measurable time — a drift rate "
            "cannot be divided out of zero seconds"
        )
    return DriftRate(
        x_m_per_s=dx / elapsed,
        y_m_per_s=dy / elapsed,
        dx_m=dx,
        dy_m=dy,
        elapsed_s=elapsed,
    )
