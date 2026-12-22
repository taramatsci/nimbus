"""4D-STEM with the beam placed by the MDP lookup table (the F200 route).

User decisions (2026-11-16, 2026-11-18):

- **One HAADF survey, then every pattern.** The HAADF goes in once for an
  MDP survey and out once for the patterns. No re-surveys during the run.
- **The beam is placed by the MDP LUT**, not ``park_beam``: with the HAADF out
  the TEM scan handle refuses every setter, and the MDP does not. The survey is
  rastered by the same controller, so a survey pixel IS a beam position
  (``pixel_to_normalised``) with no pixel calibration in between.
- **The beam holds the LUT position during a TVCAM_B exposure** (operator,
  2026-11-18). It is still confirmed, three ways, all recorded:

  1. *Targeting, before the patterns*: a ladder of survey positions from the
     darkest to the brightest of the whole field (2026-12-18; until then only
     grid points) is probed with ``acquire_signal_at`` and fitted against the
     survey, measured = gain x survey + offset; the run refuses unless the fit
     is positive with ``r`` above the bar for that many rungs
     (``targeting_min_r``: a beam landing somewhere unrelated passes with
     probability <= ``TARGETING_FALSE_PASS``) or ``min_targeting_r`` if given
     (2026-12-01, 13c: offset-free, since a HAADF pedestal defeated the
     original bright/dark ratio on 2026-11-26). The ratio is still recorded,
     and ``targeting_test="ratio"`` restores it.
  2. *Targeting, after*: if the HAADF is back in at the end, the same
     points are probed again -- the mapping held over the run.
  3. *Hold, over the whole scan*: the virtual dark and bright fields built
     from the patterns are correlated with the survey at the grid points. A
     beam that was not where it was asked to be during the exposures
     decorrelates both; the check passes when either follows the survey
     (``hold_score``), since which one carries the contrast depends on the
     optics.

- **No drift correction yet.** ``drift_every`` is the seam: later the user
  says after how many frames drift is measured. Today it is refused.

Resume: ``resume_from=<store>`` takes one new MDP survey (the HAADF goes in
once more), registers it to the original and shifts the remaining points;
it refuses if the registration is not confident.

Safety: this fires the bottom camera at every point. Run it with a scientist
present (SAFETY.md).
"""

from __future__ import annotations

import contextlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ...metadata.conventions import pixel_size_caveat, pixel_size_source
from ...metadata.sample import SampleSource
from ...metadata.snapshot import acquisition_metadata
from ...microscopes.capabilities import LUTPositioner
from ...microscopes.geometry import pixel_to_normalised
from ...microscopes.types import HAADFFrame
from ...nxem.datacube import DatacubeWriter
from ...processing.drift import ambiguity_warning, drift_record, measure_drift
from ...processing.probe_metrics import measure_disc
from ...runs import Sink, run_context
from ...runs.errors import ServerStopped
from ...runs.storage import archived_run
from ...runs.teardown import not_masking
from ...processing.point_timing import PointTimings
from ..pointwise_4dstem.pointwise_4dstem import (
    HAADF_SETTLE_S,
    CameraProtectionStop,  # noqa: F401 - re-exported
    ResumeError,
    _check_saturation,
    _HaadfPath,
    _stored_run_id,
    scan_order,
)


class TargetingError(RuntimeError):
    """The MDP did not land where the survey says: bright and dark read alike."""


def take_mdp_survey(microscope: Any, *, dwell: float, shape: tuple[int, int] = (256, 256),
                    settle_s: float = HAADF_SETTLE_S) -> HAADFFrame:
    """The HAADF put in (checked by read-back), then one MDP survey.

    The survey a region is picked on and later passed to ``run_lut_4dstem``
    as ``reference_survey``. The HAADF is left in: each run takes its own
    survey and moves it out for the patterns itself. The same survey the run
    takes (``acquire_haadf_mdp``), so its pixels are LUT positions.
    """
    _HaadfPath(microscope, enabled=True, settle_s=settle_s).put(True, "a reference survey")
    return microscope.acquire_haadf_mdp(dwell=dwell, shape=tuple(shape))


class RegistrationError(RuntimeError):
    """The run's survey could not be matched to the caller's reference survey."""


def register_to_reference(reference: Any, survey: Any, min_confidence: float
                          ) -> dict[str, Any]:
    """How far the field moved since ``reference``, judged before it is used.

    ``reference`` is an earlier MDP survey of the same field (a ``HAADFFrame``,
    or its image): the one a region was picked on, e.g. by particle finding.
    The shift is in survey pixels, ``(d_row, d_col)``: a feature at (r, c) in
    the reference is at (r + d_row, c + d_col) in ``survey``. Refused when the
    two are not comparable (shape, pixel size, rotation) or the match is not
    confident -- a guess would put the scan beside the particle, unrecorded.
    """
    ref_image = np.asarray(getattr(reference, "image", reference), dtype=float)
    image = np.asarray(survey.image, dtype=float)
    if ref_image.shape != image.shape:
        raise RegistrationError(
            f"the reference survey is {ref_image.shape} and this run's is {image.shape}: "
            "take both with the same survey_shape")
    ref_pixel = getattr(reference, "pixel_size_m", None)
    pixel = getattr(survey, "pixel_size_m", None)
    if ref_pixel and pixel and not np.isclose(float(ref_pixel), float(pixel), rtol=1e-3):
        raise RegistrationError(
            f"the reference survey's pixel is {float(ref_pixel):.4g} m and this run's "
            f"{float(pixel):.4g} m: the magnification or camera length changed between them")
    ref_k = getattr(reference, "rot90_k", None)
    k = getattr(survey, "rot90_k", None)
    if ref_k is not None and k is not None and int(ref_k) != int(k):
        raise RegistrationError(
            f"the reference survey is displayed with rot90_k={ref_k} and this run's with "
            f"{k}: they are not the same view")
    drift = measure_drift(ref_image, image)
    if drift.confidence < min_confidence:
        raise RegistrationError(
            f"cannot register this run's survey to the reference (confidence "
            f"{drift.confidence:.2f} < {min_confidence}; {'; '.join(drift.reasons) or 'no reason given'}). "
            "Nothing was acquired: re-survey and pick the region again.")
    warning = ambiguity_warning(drift, "the reference registration")
    if warning:
        print(f"[WARN] {warning}", flush=True)
    return {"shift_px": [float(drift.d_row), float(drift.d_col)], **drift_record(drift),
            "min_confidence": float(min_confidence)}


def _shift_grid(rows_px: np.ndarray, cols_px: np.ndarray, shift: list[float],
                shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """The grid moved with the specimen; refused if any point leaves the field."""
    rows, cols = rows_px + shift[0], cols_px + shift[1]
    if (rows.min() < -0.5 or cols.min() < -0.5
            or rows.max() > shape[0] - 0.5 or cols.max() > shape[1] - 0.5):
        raise RegistrationError(
            f"the field moved ({shift[0]:+.1f}, {shift[1]:+.1f}) px since the reference: "
            "part of the region is now outside the survey. Nothing was acquired.")
    return rows, cols


# --- grid ---------------------------------------------------------------------


def grid_px(scan_shape: tuple[int, int], region_px: tuple[int, int, int, int] | None,
            survey_shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Survey-pixel coordinates of the scan points: cell centres of the region.

    ``region_px`` is ``(top, left, height, width)`` in the displayed survey;
    ``None`` is the whole field.
    """
    rows, cols = (int(v) for v in scan_shape)
    if rows < 1 or cols < 1:
        raise ValueError(f"scan_shape must be positive, got {scan_shape}")
    top, left, height, width = region_px or (0, 0, survey_shape[0], survey_shape[1])
    if (top < 0 or left < 0 or height <= 0 or width <= 0
            or top + height > survey_shape[0] or left + width > survey_shape[1]):
        raise ValueError(f"region {region_px} is not inside the {survey_shape} survey")
    r = top + (np.arange(rows) + 0.5) * height / rows - 0.5
    c = left + (np.arange(cols) + 0.5) * width / cols - 0.5
    return r, c


def grid_px_from_metres(scan_shape: tuple[int, int], step_m: float,
                        centre_m: tuple[float, float], survey_shape: tuple[int, int],
                        pixel_size_m: float) -> tuple[np.ndarray, np.ndarray]:
    """A metre grid (``run_pointwise_4dstem``'s ``step_m``/``centre_m``) in survey pixels.

    The same points ``scan_grid_m`` gives, expressed in the MDP survey's pixels
    through its pixel size, so the metre axes archived from them equal that
    grid exactly. x runs along rows, as in ``scan_grid_m``. Refused when it
    leaves the survey field.
    """
    rows, cols = (int(v) for v in scan_shape)
    if rows < 1 or cols < 1 or step_m <= 0 or pixel_size_m <= 0:
        raise ValueError("scan_shape, step_m and the survey pixel size must be positive")
    step_px = float(step_m) / float(pixel_size_m)
    r = survey_shape[0] / 2.0 + centre_m[0] / pixel_size_m + (np.arange(rows) - (rows - 1) / 2.0) * step_px
    c = survey_shape[1] / 2.0 + centre_m[1] / pixel_size_m + (np.arange(cols) - (cols - 1) / 2.0) * step_px
    if r.min() < -0.5 or c.min() < -0.5 or r.max() > survey_shape[0] - 0.5 or c.max() > survey_shape[1] - 0.5:
        raise ValueError(
            f"the scan grid ({rows}x{cols} at {step_m:.3g} m, centre {centre_m}) leaves the "
            f"survey field of {survey_shape[0] * pixel_size_m:.3g} x "
            f"{survey_shape[1] * pixel_size_m:.3g} m")
    return r, c


def lut_position(row_px: float, col_px: float, shape: tuple[int, int], rot90_k: int
                 ) -> tuple[float, float]:
    """A (fractional) displayed survey pixel -> normalised LUT ``(x, y)``."""
    return tuple(float(v) for v in pixel_to_normalised((row_px, col_px), shape, rot90_k))


#: Gaussian sigma (pixels) for smoothing the survey before picking targets.
SMOOTH_SIGMA_PX = 2.0


def _smoothed(image: np.ndarray, sigma: float = SMOOTH_SIGMA_PX) -> np.ndarray:
    """The survey smoothed by a Gaussian; numpy only.

    The same filter as ``scipy.ndimage.gaussian_filter(image, sigma)``: the
    same kernel, truncated at 4 sigma, with the same ``reflect`` edges (numpy's
    ``symmetric`` pad), applied along each axis in turn. It replaced that call
    on 2026-11-30, because this is the acquisition path and scipy belongs to
    the ``analysis`` extra: without it the bare install could not take a 4D
    scan. ``tests/test_lut_4dstem.py`` checks the two agree.
    """
    out = np.asarray(image, dtype=float)
    radius = int(4.0 * sigma + 0.5)
    x = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()
    for axis in range(out.ndim):
        pad = [(0, 0)] * out.ndim
        pad[axis] = (radius, radius)
        padded = np.pad(out, pad, mode="symmetric")
        out = np.apply_along_axis(
            lambda line: np.convolve(line, kernel, mode="valid"), axis, padded
        )
    return out


def _sample(image: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """The image at the grid points (nearest pixel), shape (len(rows), len(cols))."""
    ri = np.clip(np.rint(rows).astype(int), 0, image.shape[0] - 1)
    ci = np.clip(np.rint(cols).astype(int), 0, image.shape[1] - 1)
    return np.asarray(image, dtype=float)[np.ix_(ri, ci)]


# --- the confirmations ----------------------------------------------------------


#: Rungs on the targeting ladder. 6 from 2026-12-01 (13c); 16 from 2026-12-18,
#: when eight ladders on an F200 cross-grating showed the beam landing within
#: one survey pixel of where it was sent while r >= 0.9 over 6 rungs still
#: failed 6 of 10 checks before a scan. Few rungs make Pearson r too noisy to
#: set a strict bar.
TARGETING_POINTS = 16

#: The chance, at most, that a beam landing somewhere unrelated to the survey
#: passes the ladder test (one-sided, Pearson r of independent pairs).
TARGETING_FALSE_PASS = 1e-3

#: The r a ladder of n rungs must reach so that a beam landing somewhere
#: unrelated passes with probability <= ``TARGETING_FALSE_PASS``: the critical
#: value of Student's t with n - 2 degrees of freedom, r = t / sqrt(t^2 + n - 2).
#: Precomputed because scipy is not on the acquisition path;
#: ``tests/test_targeting_field_ladder.py`` recomputes it.
_MIN_R_FOR_RUNGS = {
    3: 1.0, 4: 0.998, 5: 0.9859, 6: 0.9633, 7: 0.935, 8: 0.9049, 9: 0.8751,
    10: 0.8467, 11: 0.8199, 12: 0.795, 13: 0.7717, 14: 0.7501, 15: 0.7301,
    16: 0.7114, 17: 0.694, 18: 0.6777, 19: 0.6624, 20: 0.6481,
}


def targeting_min_r(n_rungs: int) -> float:
    """The r a ladder of ``n_rungs`` must reach (``TARGETING_FALSE_PASS``)."""
    n = int(n_rungs)
    if n < 3:
        return 1.0
    return _MIN_R_FOR_RUNGS[min(n, max(_MIN_R_FOR_RUNGS))]


#: The bar of the full ladder, for the plan text and the record.
MIN_TARGETING_R = targeting_min_r(TARGETING_POINTS)

#: The targeting tests: ``linear`` is offset-free (13c); ``ratio`` is the
#: original bright >= min_ratio x dark, which a HAADF pedestal defeats.
TARGETING_TESTS = ("linear", "ratio")

#: Ladder rungs are taken this far (a fraction of each side) inside the survey's
#: edges, away from the raster's turn-around, and at least this many survey
#: pixels apart (four smoothing sigmas), so neighbouring rungs are not one
#: smoothed patch read twice.
LADDER_MARGIN = 0.1
LADDER_MIN_SEPARATION_PX = 4.0 * SMOOTH_SIGMA_PX


def pick_targets(survey: HAADFFrame, rows: np.ndarray, cols: np.ndarray,
                 n_points: int = TARGETING_POINTS) -> dict[str, Any]:
    """The grid's brightest and darkest point, and a ladder over the whole survey field.

    ``bright`` and ``dark`` are grid points (the carry-over check takes
    patterns there). The ladder (2026-12-18) is ``n_points`` survey positions
    anywhere in the field, inside ``LADDER_MARGIN``, at evenly spaced levels of
    the smoothed survey from its 2nd to its 98th percentile, each the flattest
    candidate near its level and at least ``LADDER_MIN_SEPARATION_PX`` from the
    others. The mapping from survey pixel to beam position is one map for the
    whole field, so testing it across the field tests the grid's points too,
    and the field has the contrast a small grid lacks (on 2026-12-18 a 4x4 grid
    at 30 nm spanned 11 survey pixels of a gold texture).

    Limitation: on a periodic specimen a beam off by exactly one period reads
    the same levels and passes. The previous grid-only ladder had the same blind
    spot.
    """
    smooth = _smoothed(survey.image)
    values = _sample(smooth, rows, cols)
    bright = np.unravel_index(int(np.argmax(values)), values.shape)
    dark = np.unravel_index(int(np.argmin(values)), values.shape)
    shape = np.asarray(survey.image).shape
    k = int(getattr(survey, "rot90_k", 0))

    def grid_point(i: int, j: int) -> dict[str, Any]:
        px = (float(rows[i]), float(cols[j]))
        return {"grid_index": [int(i), int(j)], "survey_px": list(px),
                "survey_value": float(values[i, j]), "lut": list(lut_position(*px, shape, k))}

    out: dict[str, Any] = {"bright": grid_point(*bright), "dark": grid_point(*dark)}
    out["ladder"] = _field_ladder(smooth, shape, k, int(n_points))
    out["ladder_source"] = "survey field"
    return out


def _field_ladder(smooth: np.ndarray, shape: tuple[int, ...], k: int,
                  n_points: int) -> list[dict[str, Any]]:
    """``n_points`` flat survey positions at evenly spaced levels across the field."""
    gy, gx = np.gradient(smooth)
    slope = np.hypot(gy, gx)
    n_rows, n_cols = smooth.shape
    step = max(1, int(min(n_rows, n_cols) // 64))
    r0, c0 = int(np.ceil(LADDER_MARGIN * n_rows)), int(np.ceil(LADDER_MARGIN * n_cols))
    rr, cc = np.meshgrid(np.arange(r0, n_rows - r0, step), np.arange(c0, n_cols - c0, step),
                         indexing="ij")
    rr, cc = rr.ravel(), cc.ravel()
    level = smooth[rr, cc]
    flat = slope[rr, cc]
    lo, hi = (float(v) for v in np.percentile(level, [2, 98]))
    n = max(int(n_points), 2)
    band = max((hi - lo) / max(2 * (n - 1), 1), 1e-12)
    chosen: list[int] = []

    def far_enough(idx: np.ndarray) -> np.ndarray:
        ok = np.ones(idx.size, dtype=bool)
        for c in chosen:
            ok &= np.hypot(rr[idx] - rr[c], cc[idx] - cc[c]) >= LADDER_MIN_SEPARATION_PX
        return ok

    every = np.arange(rr.size)
    for target in np.linspace(lo, hi, n):
        near = every[np.abs(level - target) <= band]
        near = near[far_enough(near)]
        if near.size == 0:
            free = every[far_enough(every)]
            if free.size == 0:
                break
            near = free[[int(np.argmin(np.abs(level[free] - target)))]]
        chosen.append(int(near[np.argmin(flat[near])]))

    ladder = []
    for c in chosen:
        px = (float(rr[c]), float(cc[c]))
        ladder.append({"grid_index": None, "survey_px": list(px),
                       "survey_value": float(level[c]),
                       "lut": list(lut_position(*px, shape, k))})
    return ladder


def _linear_fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """(slope, intercept, Pearson r) of y on x; r is 0 when either is flat."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    sx, sy = float(np.std(x)), float(np.std(y))
    if x.size < 2 or sx == 0.0 or sy == 0.0:
        return 0.0, float(np.mean(y)) if y.size else 0.0, 0.0
    slope, intercept = np.polyfit(x, y, 1)
    r = float(np.corrcoef(x, y)[0, 1])
    return float(slope), float(intercept), r


def targeting_check(microscope: Any, targets: dict[str, Any], *, min_ratio: float,
                    dwell: float, samples: int, test: str = "linear",
                    min_r: float | None = None) -> dict[str, Any]:
    """Probe the targets and judge whether the beam lands where the survey says.

    ``linear`` (default, 2026-12-01, 13c): every ladder point is probed and
    the readings are fitted against the survey, ``measured = gain x survey +
    offset``. It passes when the fit is positive and ``r >= min_r``. Neither
    the HAADF offset nor its gain enters: on 2026-11-26 a 12 000-20 000
    pedestal made bright/dark <= 1.03 on a field whose patterns differed
    1.4-1.6x, and the operator lowering the offset gave 4.99. A beam landing
    elsewhere reads levels that do not follow the survey, and a field with
    no contrast cannot reach ``min_r`` either.

    ``ratio``: the original test, bright >= ``min_ratio`` x dark. Both are
    recorded either way; ``test`` decides ``passed``.

    ``min_r`` None (the default, 2026-12-18) takes the bar from the number of
    rungs actually probed, ``targeting_min_r(n)``: the r that a beam landing
    somewhere unrelated reaches with probability <= ``TARGETING_FALSE_PASS``.
    """
    if test not in TARGETING_TESTS:
        raise ValueError(f"targeting test must be one of {TARGETING_TESTS}, got {test!r}")
    ladder = targets.get("ladder") or [targets["dark"], targets["bright"]]
    positions = [tuple(targets["bright"]["lut"]), tuple(targets["dark"]["lut"])]
    positions += [tuple(p["lut"]) for p in ladder]
    readings = [float(v) for v in microscope.acquire_signal_at(
        positions, dwell=dwell, samples_per_point=samples)]
    bright, dark, measured = readings[0], readings[1], readings[2:]
    ratio = float(bright / dark) if dark > 0 else float("inf") if bright > 0 else 0.0
    ratio_passed = bool(bright > dark and ratio >= min_ratio)
    survey = [float(p["survey_value"]) for p in ladder]
    slope, offset, r = _linear_fit(np.array(survey), np.array(measured))
    derived = min_r is None
    if derived:
        min_r = targeting_min_r(len(ladder))
    linear_passed = bool(len(ladder) >= 3 and slope > 0 and r >= min_r)
    return {"signal_bright": bright, "signal_dark": dark, "ratio": ratio,
            "min_ratio": float(min_ratio), "ratio_passed": ratio_passed,
            "ladder_survey": survey, "ladder_signal": measured,
            "gain": slope, "offset": offset, "r": r, "min_r": float(min_r),
            "n_rungs": len(ladder), "min_r_source": (
                f"derived: false pass <= {TARGETING_FALSE_PASS:g} at {len(ladder)} rungs"
                if derived else "set by the caller"),
            "ladder_source": targets.get("ladder_source", "scan grid"),
            "linear_passed": linear_passed, "test": test,
            "passed": linear_passed if test == "linear" else ratio_passed,
            "time_unix": time.time()}


#: A carry-over frame must score at least this on its own point's side
#: (+0.5 is the template itself, -0.5 the other point's): below it, part of
#: the frame may be the previous point's.
CARRY_OVER_MIN_SCORE = 0.25

#: Alternating A/B pairs the carry-over check takes with the live camera.
CARRY_OVER_PAIRS = 4

#: How a 4D point and its frame are kept in step: there is no hardware
#: trigger (user decision, 2026-11-27), so the guarantee is the request.
SYNC_SCHEME = ("per-point request (software): the MDP lookup table places the beam, the "
               "server waits for it, then requests one camera frame for that point; no "
               "hardware trigger")


#: The same scheme with the frame taken from SightX's live cache (2026-12-16).
SYNC_SCHEME_CACHE = ("per-point request (software): the MDP lookup table places the beam, the "
                     "server waits for it, then takes a frame that SightX's live image "
                     "cache received after the request; no hardware trigger, and no frame "
                     "number or timestamp from the camera")


#: How far a requested exposure may be from a whole number of camera steps.
#: 1/58 s and the F200's measured step (17.2213 ms) differ by 0.12 %.
EXPOSURE_STEP_TOLERANCE = 0.005


def exposure_in_steps(exposure_s: float, step_s: float) -> int:
    """``exposure_s`` as a whole number of camera steps, or ``ValueError``.

    The F200's TVCAM_B takes multiples of 1/58 s and silently snaps any other
    value: on 2026-12-10 and 11-20, 0.01 s and 0.1 s both ran at 51.7 ms.
    Exact steps (2/58, checked 2026-12-21) are taken as asked.
    """
    exposure_s, step_s = float(exposure_s), float(step_s)
    if not (np.isfinite(exposure_s) and step_s > 0):
        raise ValueError(f"exposure {exposure_s!r} s with a step of {step_s!r} s")
    n = int(round(exposure_s / step_s))
    if n < 1 or abs(exposure_s - n * step_s) > EXPOSURE_STEP_TOLERANCE * n * step_s:
        lower = max(1, int(np.floor(exposure_s / step_s)))
        per = round(1.0 / step_s)
        steps = sorted({lower, lower + 1})
        options = " or ".join(f"{k}/{per} = {k * step_s:.4f} s" for k in steps)
        raise ValueError(
            f"exposure {exposure_s:g} s is not a whole number of camera steps "
            f"(1/{per} s); the camera would expose something else. Use {options}.")
    return n


class CameraCacheUnavailable(RuntimeError):
    """SightX's live cache was asked for and cannot be used; nothing was moved."""


def require_camera_cache(microscope: Any) -> dict[str, Any]:
    """Refuse before anything moves when SightX's live cache cannot be used.

    User decision, 2026-12-16: a scan planned at ~0.4 s per point must not
    quietly run at the snapshot's speed, with its 30 s stalls.
    """
    check = getattr(microscope, "check_camera_cache", None)
    status = check() if check is not None else {
        "available": False, "reason": "this microscope has no SightX live cache"}
    if not status.get("available"):
        raise CameraCacheUnavailable(
            f"the SightX camera cache cannot be used: {status.get('reason')}. Nothing was "
            "moved. Open SightX on the microscope PC (nimbus starts its camera itself), then "
            "start again.")
    return status


#: With the SightX cache, the carry-over templates come from the cache too
#: (2026-12-21), taken slowly enough that no frame can belong to another point:
#: the server's survey settle after ``livestart`` and the most frames a hold
#: may discard. Until 12-21 they were snapshots, and a "counts" comparison
#: between the two routes decided which camera the scan used; the two routes
#: read the same sensor but their counts differ by a factor that grows with
#: the exposure (0.32 / 0.655 / 1.0 / 6.2 at 1-3, 6 x 1/58 s), so that check
#: refused the cache at every exposure but 3/58 and fell back to the snapshot,
#: once with a settle meant for the cache (overlapping patterns). User
#: decision 2026-12-21: one camera route, SightX, and no check that chooses
#: between routes. Why the counts differ is an open measurement, not a gate.
CACHE_TEMPLATE_SETTLE_S = 0.5
CACHE_TEMPLATE_DISCARD_FRAMES = 5


class CameraCarryOverError(RuntimeError):
    """The live camera's frames lag their point; nothing was acquired."""


def carry_over_scores(templates_a: list[np.ndarray], templates_b: list[np.ndarray],
                      labels: list[str], frames: list[np.ndarray]) -> list[float]:
    """Where each frame lies between its own point's template and the other's.

    The frame minus the templates' midpoint, projected on (A - B) and scaled
    so a frame of A scores +0.5 and one of B -0.5 (then signed by the frame's
    own label). A projection rather than a correlation: on Au the direct
    beam dominates every pattern, so any two frames correlate near 1. The
    difference of the templates is what differs, and the projection
    averages the shot noise over every pixel of it.

    **Two templates per point, crossed** (midpoint and scale from the first
    pair, direction from the second): with one, the templates' own noise
    inflates |A - B|^2 and shrinks every score toward 0, so a dim pattern
    would read inconclusive. Independent noise averages out of the cross
    products, so the scale is unbiased at +-0.5.
    """
    a1, a2 = (np.asarray(t, dtype=float) for t in templates_a[:2])
    b1, b2 = (np.asarray(t, dtype=float) for t in templates_b[:2])
    mid = (a1 + b1) / 2.0
    direction = a2 - b2
    norm = float(np.sum((a1 - b1) * direction))
    if norm <= 0:
        return [0.0 for _ in frames]
    out = []
    for label, frame in zip(labels, frames):
        p = float(np.sum((np.asarray(frame, dtype=float) - mid) * direction)) / norm
        out.append(p if label == "A" else -p)
    return out


def judge_carry_over(scores: list[float], min_score: float = CARRY_OVER_MIN_SCORE
                     ) -> str:
    """``pass`` (every frame its own point's), ``carry-over``, or ``inconclusive``."""
    if not scores:
        return "inconclusive"
    if min(scores) >= min_score:
        return "pass"
    if float(np.median(scores)) < 0:
        return "carry-over"
    return "inconclusive"


def carry_over_check(microscope: Any, targets: dict[str, Any], a: dict,
                     pairs: int = CARRY_OVER_PAIRS) -> dict[str, Any]:
    """Does the live camera hand back the frame of the point the beam is at?

    Two templates each at the bright (A) and dark (B) point are taken the
    proven way, in a hold with the camera started and stopped per point. Then a hold with
    the camera live, as the scan would run it, alternates A, B, A, B: a frame
    that lags its point by one scores -0.5 instead of +0.5. Nothing here is
    stored in the cube; the result is archived with the run.

    ``a["discard_frames"]`` is a count, or ``"auto"`` (2026-12-15): nimbus
    then chooses it, see ``AUTO_DISCARD_FRAMES``. The templates are taken
    once and the live part is repeated per candidate count, so the check at
    0 discards scores exactly the frame a discard of 1 would throw away.

    With ``a["camera_cache"]`` both parts read SightX's cache: the templates
    with ``CACHE_TEMPLATE_SETTLE_S`` and ``CACHE_TEMPLATE_DISCARD_FRAMES``, the
    live part as the scan will run. Like is compared with like, so the
    verdict is about lag only, never about which route counts how.
    """
    held_mdp = getattr(microscope, "held_mdp", None)
    if held_mdp is None:
        return {"verdict": "inconclusive", "why": "this microscope cannot hold the MDP"}
    lease = max(30.0, 20.0 * float(a["ed_kwargs"].get("exposure", 0.0)) + 10.0)
    common = {"point_settle_s": a.get("point_settle_s"),
              "setup_once": bool(a.get("setup_once", False)),
              "cache_reads": bool(a.get("cache_reads", False))}
    lut = {"A": tuple(targets["bright"]["lut"]), "B": tuple(targets["dark"]["lut"])}
    cache = bool(a.get("camera_cache", False))
    template_hold = ({**common, "point_settle_s": CACHE_TEMPLATE_SETTLE_S,
                      "camera_live": True,
                      "discard_frames": CACHE_TEMPLATE_DISCARD_FRAMES,
                      "lut_offset_stepping": bool(a.get("lut_offset_stepping", False)),
                      **_cache_option(a)} if cache else common)
    with held_mdp(lease, **template_hold) as held:
        if not held:
            return {"verdict": "inconclusive", "why": "the server has no MDP hold"}
        if cache and not (getattr(microscope, "mdp_hold_reply", None) or {}).get(
                "camera_cache"):
            return {"verdict": "inconclusive",
                    "why": "the server did not use SightX's cache (predates the option)"}
        template: dict[str, list[np.ndarray]] = {"A": [], "B": []}
        for k in ("A", "B", "A", "B"):
            template[k].append(np.asarray(
                microscope.acquire_ed_at(lut[k], **a["ed_kwargs"]).frame.image))
    labels = ["A", "B"] * int(pairs)
    auto = a.get("discard_frames", 1) == "auto"
    if auto:
        candidates = AUTO_CACHE_DISCARD_FRAMES if cache else AUTO_DISCARD_FRAMES
    else:
        candidates = (int(a.get("discard_frames", 1)),)
    attempts: list[dict[str, Any]] = []
    for discard in candidates:
        frames = []
        # The live hold runs as the scan will, offset stepping included: the
        # templates were placed by a table per point, so a beam the offset
        # failed to move gives A and B the same frame, and the check fails too.
        with held_mdp(lease, camera_live=True, discard_frames=int(discard),
                      lut_offset_stepping=bool(a.get("lut_offset_stepping", False)),
                      **_cache_option(a), **common) as held:
            reply = getattr(microscope, "mdp_hold_reply", None) or {}
            if not held or not reply.get("camera_live"):
                return {"verdict": "inconclusive", "chosen_by": "auto" if auto else "operator",
                        "attempts": attempts,
                        "why": "the server did not run the camera live (predates the option)"}
            if cache and not reply.get("camera_cache"):
                return {"verdict": "inconclusive", "chosen_by": "auto" if auto else "operator",
                        "attempts": attempts,
                        "why": "the server did not use SightX's cache (predates the option)"}
            for label in labels:
                frames.append(np.asarray(microscope.acquire_ed_at(
                    lut[label], **a["ed_kwargs"]).frame.image))
        scores = carry_over_scores(template["A"], template["B"], labels, frames)
        attempts.append({"discard_frames": int(discard), "verdict": judge_carry_over(scores),
                         "scores": [round(v, 3) for v in scores],
                         "residual_ratio": [round(v, 3) for v in residual_ratios(
                             template["A"], template["B"], labels, frames)]})
        if attempts[-1]["verdict"] == "pass":
            break
    last = attempts[-1]
    return {"verdict": last["verdict"], "scores": last["scores"],
            "residual_ratio": last["residual_ratio"],
            "camera_route": "sightx_cache" if cache else "snapshot",
            **({"template_settle_s": CACHE_TEMPLATE_SETTLE_S,
                "template_discard_frames": CACHE_TEMPLATE_DISCARD_FRAMES} if cache else {}),
            "labels": labels, "min_score": CARRY_OVER_MIN_SCORE,
            "discard_frames": last["discard_frames"] if last["verdict"] == "pass" else None,
            "chosen_by": "auto" if auto else "operator", "attempts": attempts,
            "a_grid_index": targets["bright"]["grid_index"],
            "b_grid_index": targets["dark"]["grid_index"]}


#: The discard counts ``discard_frames="auto"`` tries, smallest first; the
#: first whose carry-over check passes is used (2026-12-15). Not beyond 2: on
#: the F200 a live frame costs ~0.2 s and the per-point camera ~0.68 s
#: (snapshot 0.535 + start 0.095 + stop 0.052, 12-15 run A), so three
#: discards would cost more than the fallback.
AUTO_DISCARD_FRAMES = (0, 1, 2)


#: The same for SightX's cache: since 2026-12-22 one count, 5, checked but not
#: chosen. **The check cannot choose it.** On the F200 (2026-12-22, 2/58 s, 15x15,
#: the same box) the cache frames carried a ghost of the beam near the previous
#: point: clearly at 1 discard, slightly at 2, none by eye at 5, which matched the
#: per-point camera (hold correlation BF -0.54/-0.62, -0.57, -0.67; per-point
#: -0.67). The check passed at 1 every time (scores +0.47..+0.50): a ghost of a
#: few percent is far inside its +0.25 pass mark, and its residual was too noisy
#: to judge (max 1.6 to 11 between runs). 3 and 4 are untested. A frame costs one
#: exposure here, so 5 is ~0.17 s at 2/58 s (0.57 s per point against 0.42 at 1).
AUTO_CACHE_DISCARD_FRAMES = (5,)


def _cache_option(a: dict) -> dict[str, Any]:
    """The hold's camera options, only when asked for: other microscopes need not know them."""
    if a.get("camera_cache"):
        return {"camera_cache": True}
    if not a.get("camera_live") and a.get("snapshot_camera", "detectorext") != "detectorext":
        return {"snapshot_camera": a["snapshot_camera"]}
    return {}


#: Where a per-point picture can come from (``run_lut_4dstem``'s ``snapshot_camera``).
SNAPSHOT_CAMERAS = ("sightx", "detectorext")


def _require_sightx_snapshot(microscope: Any, a: dict, held: bool) -> None:
    """Refuse, before any pattern, a per-point SightX camera the server did not apply."""
    if a.get("camera_live") or a.get("snapshot_camera") != "sightx":
        return
    reply = getattr(microscope, "mdp_hold_reply", None) if held else None
    if not held or (reply or {}).get("snapshot_camera") != "sightx":
        raise CameraCacheUnavailable(
            "the server did not take its per-point pictures through SightX: it predates the "
            "option (2026-12-22, wire 1.5). Re-stage the server. No pattern was taken.")


def _settle_sightx_discards(carry_over: dict[str, Any], a: dict, notes: list[str]) -> None:
    """The discard count for a SightX scan, or refuse. Never another camera route.

    ``pass``: the count the check chose. ``carry-over`` (frames proven to lag
    their point at every count tried): ``CameraCarryOverError``, before any
    pattern. ``inconclusive`` with scores (A and B too alike to tell apart, as
    on a field without contrast): the largest count of the candidates, said
    plainly as unverified. ``inconclusive`` without scores means the server
    could not run the check at all: ``CameraCacheUnavailable``.
    """
    verdict = carry_over["verdict"]
    if verdict == "pass":
        a["discard_frames"] = int(carry_over["discard_frames"])
        return
    attempts = carry_over.get("attempts") or []
    if verdict == "carry-over":
        tried = ", ".join(str(t["discard_frames"]) for t in attempts)
        raise CameraCarryOverError(
            f"SightX's frames lag their point at every discard count tried ({tried}; "
            f"scores {carry_over.get('scores')}, own point +0.5, previous -0.5). Nothing "
            "was acquired. Check that SightX is open and untouched, give a larger "
            "discard_frames (5 at most), or take the camera per point (camera_cache=False).")
    if not attempts:
        raise CameraCacheUnavailable(
            f"the carry-over check could not run through SightX: {carry_over.get('why')}. "
            "Nothing was acquired.")
    if a.get("discard_frames", "auto") == "auto":
        discard = max(AUTO_CACHE_DISCARD_FRAMES)
    else:
        discard = int(a["discard_frames"])
    a["discard_frames"] = discard
    carry_over["discard_frames"] = discard
    notes.append(f"carry-over check inconclusive (scores {carry_over.get('scores')}): the "
                 f"two check points look too alike to tell a lag. SightX's cache used with "
                 f"{discard} discard(s) per point, NOT verified.")


def residual_ratios(templates_a: list[np.ndarray], templates_b: list[np.ndarray],
                    labels: list[str], frames: list[np.ndarray]) -> list[float]:
    """How far each frame is from its own point's templates, in units of their noise.

    ``|frame - mean(own templates)|^2 / (0.75 |T1 - T2|^2)``: the expected
    value is 1 for a frame of that point with the templates' shot noise
    (the frame contributes sigma^2, the two-template mean sigma^2/2, and
    ``|T1 - T2|^2`` is 2 sigma^2 per pixel). Well above 1, something else is
    in the frame. Unlike the score, this also sees signal from a *third*
    position (such as the beam parked between points), which the projection
    on A - B does not. Recorded to characterise the discarded frame, not
    used to decide: what "well above" means has not been measured.
    """
    out = []
    for label, frame in zip(labels, frames):
        own = templates_a if label == "A" else templates_b
        t1, t2 = (np.asarray(t, dtype=float) for t in own[:2])
        noise = 0.75 * float(np.sum((t1 - t2) ** 2))
        dev = float(np.sum((np.asarray(frame, dtype=float) - (t1 + t2) / 2.0) ** 2))
        out.append(dev / noise if noise > 0 else float("nan"))
    return out


def hold_correlation(survey: np.ndarray, rows: np.ndarray, cols: np.ndarray,
                     virtual: np.ndarray, done: np.ndarray) -> float | None:
    """Pearson r between the survey at the grid points and a virtual image.

    The virtual dark field should follow the survey (r near +1) and the
    virtual bright field mirror it (r near -1); see ``hold_score``. None when
    there are too few points or no contrast to correlate.
    """
    ref = _sample(_smoothed(survey), rows, cols)[done]
    got = np.asarray(virtual, dtype=float)[done]
    if ref.size < 4 or np.std(ref) == 0 or np.std(got) == 0:
        return None
    return float(np.corrcoef(ref, got)[0, 1])


def hold_score(r_df: float | None, r_bf: float | None) -> float | None:
    """How well the patterns follow the survey: the better of r(DF) and -r(BF).

    **Either image is evidence the beam was where it was asked to be.** A
    beam that wandered makes both near 0; only the sign of a good one differs
    with the optics. With a convergent probe the dark field carries the
    contrast. With a quasi-parallel one (2026-12-10, F200, CM 8000, 10 um CA)
    it does not: a crystal scatters part of the beam off the camera, so the
    total, and with it the dark field, falls where the survey is bright, while
    the bright field (the direct beam) mirrors the survey cleanly. On that run
    r(DF) = +0.3 and r(BF) = -0.6, with targeting before and after, the
    carry-over check and the operator's BF/DF maps all confirming the placement.
    """
    scores = [v for v in (r_df, None if r_bf is None else -r_bf) if v is not None]
    return max(scores) if scores else None


#: Block size, in pixels, of the coarse search in ``bright_disc_centre``.
DISC_SEARCH_BLOCK_PX = 8


def bright_disc_centre(frame: np.ndarray, diameter_px: float,
                       block: int = DISC_SEARCH_BLOCK_PX) -> tuple[float, float]:
    """(row, col) of the pattern's brightest disc, to about a pixel; numpy only.

    **The bright-field circle follows the beam, pattern by pattern.** On
    2026-12-10 (F200, quasi-parallel, 20x20 over a Si/vacuum edge) the direct
    beam moved ~33 px on the camera across the scan (descan) while the circle
    stayed where the first pattern put it, 19 px across. At the far corner the
    direct beam fell outside it, counted as dark field, and the hold check read
    r = -0.86 on a scan whose placement every other check confirmed. Following
    the disc took r(BF) from -0.10 to -0.63 on the same data, at ~2 ms a frame.

    Blocks of ``block`` pixels are summed, smoothed over about one disc, and
    the brightest taken; the centre is then the centroid of the pixels above
    half that disc's height, within a disc's width of it. The brightest disc is
    usually the transmitted beam; in a thick crystal a Bragg disc can outshine
    it, and then that disc is the one followed. Either is fine for the hold
    check, which asks only whether the patterns follow the survey.
    """
    img = np.asarray(frame)                 # no float copy of the whole frame
    h, w = img.shape
    b = max(1, min(int(block), h // 4 or 1, w // 4 or 1))
    hb, wb = h // b, w // b
    coarse = img[:hb * b, :wb * b].reshape(hb, b, wb, b).sum(axis=(1, 3), dtype=float)
    k = max(1, int(round(float(diameter_px) / b)))
    padded = np.pad(coarse, ((k // 2, k - 1 - k // 2),) * 2, mode="edge")
    summed = padded.cumsum(0).cumsum(1)
    summed = np.pad(summed, ((1, 0), (1, 0)))
    box = summed[k:, k:] - summed[:-k, k:] - summed[k:, :-k] + summed[:-k, :-k]
    i, j = np.unravel_index(int(np.argmax(box)), box.shape)
    cy, cx = (i + 0.5) * b - 0.5, (j + 0.5) * b - 0.5
    half = int(np.ceil(max(float(diameter_px), 2.0 * b)))
    r0, r1 = max(0, int(cy) - half), min(h, int(cy) + half + 2)
    c0, c1 = max(0, int(cx) - half), min(w, int(cx) + half + 2)
    window = img[r0:r1, c0:c1].astype(float) - float(np.median(coarse)) / (b * b)
    peak = float(window.max())
    if peak <= 0:
        return float(cy), float(cx)
    weight = np.where(window >= peak / 2.0, window, 0.0)
    yy, xx = np.mgrid[r0:r1, c0:c1]
    total = float(weight.sum())
    return float((weight * yy).sum() / total), float((weight * xx).sum() / total)


def _r(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


# --- camera stalls -------------------------------------------------------------

#: The shortest camera time per point counted as a stall, in seconds.
#:
#: 2026-11-30, F200: in three of four 10x10 runs one or two points took
#: 30.0-30.3 s in ``camera.snapshot`` or ``camera.discard``, per-point and
#: live camera alike, against ~0.2-0.5 s otherwise. A round 30 s is a wait
#: inside TEM Center or the camera service (nimbus's own PyJEM HTTP bound is
#: 120 s, and that would raise), and the call then returned a frame that
#: nothing has checked. The beam stays on the point meanwhile, so the point
#: also takes ~30 s of extra dose.
CAMERA_STALL_MIN_S = 5.0

#: Calls that make up a point's camera time on the server.
_CAMERA_CALLS = ("camera.snapshot", "camera.discard", "camera.cache_wait")


def camera_stall_threshold_s(exposure_s: float | None) -> float:
    """Camera seconds per point above which a point is flagged as stalled.

    Ten exposures, never under ``CAMERA_STALL_MIN_S``: a per-point camera
    costs ~0.7 s at 0.05 s and a live one with five discards six exposures
    plus their overhead, so a legitimate point stays well below it.
    """
    exposure = float(exposure_s) if exposure_s else 0.0
    return max(CAMERA_STALL_MIN_S, 10.0 * exposure)


def _camera_seconds(beam: dict) -> float:
    """The server's camera time for a point: snapshots and discards.

    From the per-call timings when the server sends them, else the camera
    phase (``camera_call_s``) an older server reports; NaN with neither.
    """
    calls = beam.get("calls_s")
    if calls:
        times = [float(t) for name, t in calls if str(name) in _CAMERA_CALLS]
        if times:
            return float(sum(times))
    value = beam.get("camera_call_s")
    return float(value) if value is not None else float("nan")


#: ``point_setup`` per point, as archived: what the server did, not what the
#: hold asked for at its start (2026-11-30).
POINT_SETUP_CODES = {"set": 1, "reused": 0}
POINT_SETUP_UNKNOWN = -1


# --- the scan -------------------------------------------------------------------


@dataclass
class LUT4DResult:
    survey: HAADFFrame
    #: (scan_rows, scan_cols, det_rows, det_cols), as stored.
    cube_shape: tuple[int, ...]
    done: np.ndarray
    #: Normalised LUT (x, y) each pattern was taken at, (rows, cols, 2).
    positions_lut: np.ndarray
    #: The same positions in metres, (rows, cols, 2), from the MDP survey's
    #: pixel size (uncalibrated on the F200) -- what ``Pointwise4DResult`` carries.
    positions_m: np.ndarray
    virtual_bf: np.ndarray
    virtual_df: np.ndarray
    targeting_before: dict[str, Any]
    #: None when the HAADF did not end inserted (nothing to probe with).
    targeting_after: dict[str, Any] | None
    #: Survey vs virtual dark field at the grid points; None if no contrast.
    hold_correlation: float | None
    #: Points whose LUT read-back changed during the exposure.
    lut_moved: np.ndarray
    seconds_per_point: np.ndarray
    run_id: str | None = None
    #: Survey vs virtual bright field (expected near -1); see ``hold_score``.
    hold_correlation_bf: float | None = None
    #: Where each point's time went, call by call (``processing.point_timing.PointTimings``);
    #: since the last resume only, when the run was resumed.
    timing: dict[str, Any] | None = None
    #: ``carry_over_check``'s result when a live camera was asked for, else None.
    carry_over: dict[str, Any] | None = None
    points_taken: int = 0
    resumed: bool = False
    directory: Path | None = None
    notes: list[str] = field(default_factory=list)
    #: True when ``stop_requested`` ended the scan early (an operator's stop).
    stopped: bool = False
    #: Always empty: no drift is measured on this route yet. Kept so callers
    #: written for ``Pointwise4DResult`` read it unchanged.
    drift_log: list[tuple[int, float, float, float, bool]] = field(default_factory=list)
    #: With ``reference_survey``: the shift applied to the grid before any
    #: pattern (``register_to_reference``); None without one.
    registration: dict[str, Any] | None = None


@dataclass
class _Cube:
    writer: DatacubeWriter
    rows_px: np.ndarray
    cols_px: np.ndarray
    reference: np.ndarray
    rot90_k: int
    pixel_size_m: float
    bf_disc: tuple[float, float, float]
    positions: np.ndarray
    signal: np.ndarray
    seconds: np.ndarray
    lut_moved: np.ndarray
    vbf: np.ndarray
    vdf: np.ndarray
    #: Per point (2026-12-11): where the bright-field circle sat, (row, col)
    #: on the camera, following the brightest disc (``bright_disc_centre``).
    bf_centre: np.ndarray
    #: Per point (2026-11-27): the server's time, the transport (round trip
    #: minus server), the write, and the wall period from the previous start.
    seconds_server: np.ndarray
    seconds_transport: np.ndarray
    seconds_write: np.ndarray
    seconds_period: np.ndarray
    #: Per point (2026-11-30): the server's camera time (snapshots and
    #: discards), whether it was a stall, whether the frame is byte-identical
    #: to the previous point's (a stale frame), and the MDP setup the server
    #: applied (``POINT_SETUP_CODES``; -1 unknown).
    seconds_camera: np.ndarray
    camera_stalled: np.ndarray
    frame_repeats_previous: np.ndarray
    point_setup: np.ndarray
    #: Per point (2026-11-30, the camera-dose work, brief item 16): the
    #: pattern's brightest pixel, usually the central beam. Divided by the
    #: exposure it is a dose-rate number comparable from session to session.
    peak_counts: np.ndarray
    shift_px: tuple[float, float] = (0.0, 0.0)
    timing: PointTimings = field(default_factory=PointTimings)
    camera_stall_s: float = CAMERA_STALL_MIN_S
    #: The exposure the camera **reported** using; the request until a frame
    #: has reported one (``read_exposure``).
    exposure_s: float = float("nan")
    exposure_requested_s: float = float("nan")
    #: Set by ``read_exposure`` when the camera used another exposure than asked.
    exposure_note: str | None = None
    #: Where the survey's pixel size, and so the scan axes' metres, came from
    #: (``HAADFFrame.pixel_size_source``), and what that means (2.2.1).
    scale_source: str = "unknown"
    scan_axes_note: str = ""
    _exposure_read: bool = field(default=False, repr=False)
    _frame_dtype: Any = field(default=None, repr=False)
    _last_frame: np.ndarray | None = field(default=None, repr=False)

    def position(self, r: int, c: int) -> tuple[float, float]:
        return lut_position(self.rows_px[r] + self.shift_px[0], self.cols_px[c] + self.shift_px[1],
                            self.reference.shape, self.rot90_k)

    def read_exposure(self, frame: Any) -> None:
        """Take the exposure the camera reports, once; warn when it is not the one asked.

        **The camera rounds the exposure, and the read-back is the record.**
        2026-12-10, F200: ``--exposure 0.01`` on TVCAM_B exposed 51.7 ms (3/58 s;
        the SkySight takes multiples of 1/58 s, at least 17.2 ms). The server
        said so on its own console only, while this route archived 0.01 s as
        ``exposure_s`` and divided the peak counts by it, 5x too high. The
        frame's ``exposure_s`` is read back after setting
        (``DiffractionFrame.exposure_s``), so it is what is used from here.
        """
        if self._exposure_read:
            return
        self._exposure_read = True
        used = getattr(frame, "exposure_s", None)
        if used is None or not float(used) > 0:
            return
        used, asked = float(used), float(self.exposure_requested_s)
        self.exposure_s = used
        self.camera_stall_s = camera_stall_threshold_s(used)
        if asked > 0 and abs(used - asked) > 0.01 * asked:
            import warnings

            self.exposure_note = (
                f"the camera exposed {used * 1e3:.1f} ms, not the {asked * 1e3:.1f} ms asked "
                "for: it sets the nearest exposure it can (TVCAM_B, the SkySight: multiples "
                "of 1/58 s, at least 17.2 ms). Every pattern of this run is at "
                f"{used * 1e3:.1f} ms; that is what is archived as exposure_s (the request "
                "as exposure_requested_s) and what the peak counts per second use.")
            warnings.warn(self.exposure_note, RuntimeWarning, stacklevel=2)

    def bright_field(self, frame: np.ndarray) -> tuple[float, float, float]:
        """(sum, row, col): the counts in the bright-field circle, centred on this frame's disc.

        The circle's radius is 1.2x the first pattern's disc, as before; only
        its centre now follows the beam (``bright_disc_centre``).
        """
        diameter = max(float(self.bf_disc[2]), 2.0)
        cy, cx = bright_disc_centre(frame, diameter)
        radius = diameter / 2.0 * 1.2
        r0, r1 = max(0, int(cy - radius) - 1), min(frame.shape[0], int(cy + radius) + 2)
        c0, c1 = max(0, int(cx - radius) - 1), min(frame.shape[1], int(cx + radius) + 2)
        yy, xx = np.mgrid[r0:r1, c0:c1]
        inside = np.hypot(yy - cy, xx - cx) <= radius
        return float(np.asarray(frame[r0:r1, c0:c1], dtype=float)[inside].sum()), cy, cx

    def store(self, r: int, c: int, frame: np.ndarray, pos: tuple[float, float],
              beam: dict, dt: float, started: float | None = None) -> None:
        t_write = time.monotonic()
        self.writer.write(r, c, frame)
        write_s = time.monotonic() - t_write
        row = self.timing.add(beam, started=time.monotonic() - dt if started is None else started,
                              write_s=write_s)
        self.seconds_server[r, c] = row["server"]
        self.seconds_transport[r, c] = row["transport"]
        self.seconds_write[r, c] = row["write"]
        self.seconds_period[r, c] = row["period"]
        camera_s = _camera_seconds(beam)
        self.seconds_camera[r, c] = camera_s
        stalled = bool(np.isfinite(camera_s) and camera_s >= self.camera_stall_s)
        self.camera_stalled[r, c] = stalled
        repeated = self._last_frame is not None and np.array_equal(frame, self._last_frame)
        self.frame_repeats_previous[r, c] = repeated
        self._last_frame = frame
        self.point_setup[r, c] = POINT_SETUP_CODES.get(beam.get("point_setup"),
                                                       POINT_SETUP_UNKNOWN)
        self.peak_counts[r, c] = float(np.max(frame)) if frame.size else np.nan
        self._frame_dtype = frame.dtype
        if stalled or repeated:
            what = []
            if stalled:
                what.append(f"camera took {camera_s:.1f} s")
            if repeated:
                what.append("pattern identical to the previous point's")
            print(f"[WARN] point ({r}, {c}): {'; '.join(what)}. Flagged in the archive; "
                  "check this pattern before using it.", flush=True)
        self.positions[r, c] = pos
        self.signal[r, c] = float(beam.get("signal", np.nan))
        before, after = beam.get("lut_position_before"), beam.get("lut_position_after")
        moved = before is not None and after is not None and before != after
        # Offset stepping (2026-12-14): the Position is the centre table's and
        # the offset is where the beam went, so a change in either is a move.
        o_before, o_after = beam.get("lut_offset_before"), beam.get("lut_offset_after")
        if o_before is not None and o_after is not None and o_before != o_after:
            moved = True
        self.lut_moved[r, c] = moved
        self.seconds[r, c] = dt
        bf, cy, cx = self.bright_field(frame)
        self.vbf[r, c] = bf
        self.bf_centre[r, c] = (cy, cx)
        self.vdf[r, c] = float(frame.sum(dtype=float)) - bf

    def save(self, haadf: _HaadfPath, **extra: Any) -> None:
        import json

        if haadf.enabled:
            extra["haadf_moves"] = json.dumps(
                [{"why": w, "to": s, "time_unix": t} for w, s, t in haadf.moves])
        for key, value in list(extra.items()):
            if isinstance(value, (dict, list)) or value is None:
                extra[key] = json.dumps(value)
        self.writer.add_metadata(
            positions_lut=self.positions, beam_signal=self.signal,
            lut_moved_during_exposure=self.lut_moved.astype(np.uint8),
            seconds_per_point=self.seconds,
            seconds_server=self.seconds_server, seconds_transport=self.seconds_transport,
            seconds_write=self.seconds_write, seconds_period=self.seconds_period,
            seconds_camera=self.seconds_camera,
            camera_stalled=self.camera_stalled.astype(np.uint8),
            camera_stall_threshold_s=float(self.camera_stall_s),
            frame_repeats_previous=self.frame_repeats_previous.astype(np.uint8),
            mdp_point_setup_applied=self.point_setup.astype(np.int8),
            peak_counts=self.peak_counts,
            peak_counts_per_s=self.peak_counts / self.exposure_s
            if self.exposure_s > 0 else np.full_like(self.peak_counts, np.nan),
            exposure_s=float(self.exposure_s),
            exposure_requested_s=float(self.exposure_requested_s),
            dose_rate_note=("peak_counts: the brightest pixel of each pattern, usually "
                            "the central beam; peak_counts_per_s: that over exposure_s, "
                            "counts per pixel per second, a dose-rate figure to compare "
                            "between sessions. Not a calibrated dose: the camera's "
                            "counts-per-electron and its safe limit are not known to "
                            "nimbus (2026-11-30)."),
            point_checks_note=("seconds_camera: the server's snapshot and discard time per "
                               "point; camera_stalled: 1 where it reached "
                               "camera_stall_threshold_s, whose pattern is unverified; "
                               "frame_repeats_previous: 1 where the pattern is byte-identical "
                               "to the previous point's (a stale frame); "
                               "mdp_point_setup_applied: 1 dwell and scan mode set at this "
                               "point, 0 reused from the hold, -1 not reported."),
            call_timings=json.dumps(self.timing.summary()),
            timing_note=("seconds_per_point: the client's call and decode, start to "
                         "return; seconds_server: the server's own time for the point; "
                         "seconds_transport: the difference (serialising, network); "
                         "seconds_write: the store; seconds_period: start to start. "
                         "call_timings: each PyJEM call per point (median / p90 / max), "
                         "since the last resume."),
            virtual_bright_field=self.vbf, virtual_dark_field=self.vdf,
            bright_field_disc_px=list(self.bf_disc),
            bright_field_centre_px=self.bf_centre,
            virtual_images_note=("virtual_bright_field: the counts within 1.2x the first "
                                 "pattern's disc radius (bright_field_disc_px: x, y, "
                                 "diameter) of each pattern's brightest disc, whose (row, "
                                 "col) is bright_field_centre_px (since 2026-12-11; before, "
                                 "the circle stayed at the first pattern's disc). "
                                 "virtual_dark_field: the rest of the frame, offset included. "
                                 "A quick check of the placement, not an analysis: descan "
                                 "and calibrated detectors belong to the analysis tools."),
            grid_rows_px=self.rows_px, grid_cols_px=self.cols_px,
            reference_survey=self.reference,
            reference_survey_pixel_size_m=self.pixel_size_m,
            reference_survey_rot90_k=self.rot90_k,
            positions_note=("normalised MDP lookup-table (x, y), [-1, 1] over the MDP "
                            "survey field; x along columns, y along rows"),
            scan_axes_scale_source=self.scale_source,
            scan_axes_note=self.scan_axes_note or scan_axes_note(self.scale_source, None),
            **extra,
        )


def run_lut_4dstem(
    microscope: Any,
    *,
    sample_id: str,
    scan_shape: tuple[int, int],
    ed_exposure: float,
    survey_dwell: float,
    survey_shape: tuple[int, int] = (256, 256),
    region_px: tuple[int, int, int, int] | None = None,
    step_m: float | None = None,
    centre_m: tuple[float, float] = (0.0, 0.0),
    ed_image_size: int | None = None,
    ed_binning: int | None = None,
    order: str = "serpentine",
    beam_dwell: float = 3e-5,
    beam_samples: int = 8,
    min_targeting_ratio: float = 2.0,
    targeting_test: str = "linear",
    min_targeting_r: float | None = None,
    allow_failed_targeting: bool = False,
    min_hold_correlation: float = 0.5,
    drift_every: int | None = None,
    drift_min_confidence: float = 0.5,
    reference_survey: Any = None,
    extra_parameters: dict[str, Any] | None = None,
    max_saturated_fraction: float = 1e-4,
    max_bytes: float = 4e9,
    run_id: str | None = None,
    data_root: Any = None,
    sink: Sink | None = None,
    sample_source: SampleSource | None = None,
    elements: list[str] | str | None = None,
    note: str | None = None,
    resume_from: str | Path | None = None,
    allow_unregistered_resume: bool = False,
    move_haadf: bool = True,
    detector_settle_s: float = HAADF_SETTLE_S,
    routed_from: str | None = None,
    progress: Any = None,
    hold_mdp: bool = True,
    point_settle_s: float | None = 0.1,
    setup_once: bool = True,
    cache_reads: bool = False,
    camera_live: bool = False,
    discard_frames: int | str = "auto",
    lut_offset_stepping: bool = False,
    camera_cache: bool = False,
    snapshot_camera: str = "sightx",
    ed_exposure_step_s: float | None = None,
    stop_requested: Callable[[], bool] | None = None,
    deposit_incomplete: bool | Callable[[Any], bool] = True,
) -> LUT4DResult:
    """One MDP survey, a targeting check, the HAADF out once, a pattern per point.

    The grid is either ``region_px`` (a box in the survey, cells at its centres)
    or ``step_m`` + ``centre_m`` (the metre grid of ``run_pointwise_4dstem``,
    converted with the MDP survey's pixel size). Not both.

    ``progress(done, total, seconds_per_point)`` is called before the first
    pattern and after every stored one (user, 2026-11-20: a 10x10 scan ran
    5 min with no sign of life). ``seconds_per_point`` is the median so far.
    Its own errors never stop a scan.

    ``point_settle_s`` and ``setup_once`` apply inside the held MDP session
    only (2026-11-26, a held point at ~2.2 s): the wait after ``livestart`` at
    each point (the server's 0.5 s when None) and the MDP dwell and scan mode
    set once per hold instead of per point. What the server actually applied
    is archived, not what was asked.

    ``stop_requested()`` is polled between patterns (2026-11-26: a Ctrl-C
    raised inside a server call, and a second one broke the HAADF re-insert).
    When it answers True the scan ends after the pattern in hand and takes
    the ordinary way out -- hold released, HAADF back, after-check, cube
    described -- and the run is marked incomplete. ``deposit_incomplete`` goes
    to ``archived_run``: whether such a run is deposited, or who is asked.

    ``discard_frames`` (with ``camera_live``): frames thrown away at each
    point before the one kept, 0 to 5, or ``"auto"`` (the default since
    2026-12-15): the carry-over check tries ``AUTO_DISCARD_FRAMES`` (0, 1, 2)
    and the scan uses the first that passes, else the per-point camera. Every
    attempt's scores and residual ratios are archived in
    ``carry_over_check``, and the choice is in the run's notes.

    ``lut_offset_stepping`` (2026-12-14, off by default; run on the F200
    2026-12-15, where it placed the beam as a table per point does): inside
    the hold the point table is loaded once at the centre and each point moves
    it with ``set_LUT_offset`` (~23 ms), instead of loading a table per point
    (~300 ms). The server reads the offset
    back at every point and ends the scan on a mismatch; the hold correlation
    is the check that the beam really moved. What the server applied is
    archived.

    ``camera_cache`` (2026-12-16, off by default; run on the F200 2026-12-17,
    passed at 51.7 ms, refused by the counts check at 17.2 and 103.4 ms): the
    live camera's frames come from SightX's raw image cache instead of
    ``snapshot_rawdata()``, which on the F200 takes four exposures and stalls
    for 30 s about once in 200 calls. Turns ``camera_live`` on. SightX must be
    open: if it is not, ``CameraCacheUnavailable`` is raised before anything
    moves. With ``discard_frames="auto"`` the scan discards 5 frames per point
    (``AUTO_CACHE_DISCARD_FRAMES``, 2026-12-22: fewer left a ghost of the previous
    point that the check did not see); the carry-over check runs at that count against
    templates also read from the cache (``CACHE_TEMPLATE_SETTLE_S``,
    ``CACHE_TEMPLATE_DISCARD_FRAMES``). **There is no fallback to another
    camera route** (user decision 2026-12-21): frames proven to lag raise
    ``CameraCarryOverError`` before any pattern; an inconclusive check (no
    contrast between its two points) runs with the largest candidate count
    and says so in the notes. Until 12-21 a counts comparison with the
    snapshot could switch the scan to the per-point snapshot camera.

    ``snapshot_camera`` (2026-12-22): where the per-point picture comes from
    when the camera is not live across the hold (``camera_live=False``, or a
    detectorext live camera that failed its carry-over check). ``"sightx"``
    (the default, user decision 2026-12-21: every camera route through SightX)
    is SightX's ``snapshot_rawdata()``; ``"detectorext"`` is the older
    ``TVCAM_B.snapshot_rawdata()``, kept as a control. The camera is started
    after the beam is on the point either way, so no frame can hold another
    point. ``"sightx"`` needs the hold and SightX open: refused before anything
    moves otherwise, and by the hold when the server predates it.

    ``ed_exposure_step_s`` (2026-12-21): the camera's exposure step, e.g.
    1/58 s for the F200's TVCAM_B. Given, an ``ed_exposure`` that is not a
    whole number of steps (to 0.5 %), or is below one step, is refused before
    anything moves instead of being snapped by the camera. None: unchecked.

    ``reference_survey`` (2026-12-13): an earlier MDP survey of the same field,
    the one ``region_px`` was picked on (by eye, or by particle finding). The
    run's own survey is registered to it with ``processing.drift`` and the
    grid shifted by the measured drift before the targeting check, so the
    scan lands on the particle even if the specimen moved since. Below
    ``drift_min_confidence``, or with the region pushed off the field, the run
    refuses before any pattern (``RegistrationError``). The shift, confidence
    and the reference image are archived. This corrects drift up to the start
    of the scan, not during it.

    ``extra_parameters``: what the caller decided before the run (a particle's
    position and box, the detection settings), archived with the run's own
    parameters under ``caller``. JSON-serialisable values only.
    """
    if region_px is not None and step_m is not None:
        raise ValueError("give region_px or step_m, not both")
    if reference_survey is not None and resume_from is not None:
        raise ValueError("a resume registers to the interrupted scan's own survey: "
                         "give reference_survey or resume_from, not both")
    if not isinstance(microscope, LUTPositioner):
        raise TypeError("LUT 4D-STEM needs a microscope with an MDP lookup table "
                        "(acquire_haadf_mdp, acquire_signal_at, acquire_ed_at).")
    if drift_every is not None:
        raise NotImplementedError(
            "drift correction during a LUT 4D-STEM run is not built yet: run without "
            "drift_every. (The seam: every drift_every frames, measure and shift.)")
    if min_targeting_ratio <= 1.0:
        raise ValueError("min_targeting_ratio must be above 1: bright has to beat dark")
    if targeting_test not in TARGETING_TESTS:
        raise ValueError(f"targeting_test must be one of {TARGETING_TESTS}")
    if min_targeting_r is not None and not 0.0 < min_targeting_r <= 1.0:
        raise ValueError("min_targeting_r must be in (0, 1]")
    if discard_frames != "auto" and not (isinstance(discard_frames, int)
                                         and 0 <= discard_frames <= 5):
        raise ValueError(f"discard_frames must be 0 to 5 or 'auto', got {discard_frames!r}")
    exposure_steps = (exposure_in_steps(ed_exposure, ed_exposure_step_s)
                      if ed_exposure_step_s is not None else None)
    if snapshot_camera not in SNAPSHOT_CAMERAS:
        raise ValueError(f"snapshot_camera must be one of {SNAPSHOT_CAMERAS}, "
                         f"got {snapshot_camera!r}")
    if snapshot_camera == "sightx" and not camera_cache:
        # The per-point picture may be needed: always without the live camera,
        # and after a detectorext live camera fails its carry-over check.
        if not hold_mdp:
            raise ValueError("snapshot_camera='sightx' is an option of the MDP hold: it cannot "
                             "run with hold_mdp=False (use snapshot_camera='detectorext')")
        require_camera_cache(microscope)
    if camera_cache:
        if not hold_mdp:
            raise ValueError("camera_cache keeps the camera live across an MDP hold: it "
                             "cannot run with hold_mdp=False")
        if discard_frames == 0:
            raise ValueError("camera_cache needs discard_frames of at least 1 (or 'auto'): the "
                             "first new frame may have begun before the beam was in place")
        require_camera_cache(microscope)
        camera_live = True

    parameters = {
        "scan_shape": list(scan_shape), "region_px": list(region_px) if region_px else None,
        "step_m": step_m, "centre_m": list(centre_m) if step_m is not None else None,
        "routed_from": routed_from,
        "order": order, "ed_exposure_s": ed_exposure, "ed_image_size": ed_image_size,
        "ed_binning": ed_binning, "survey_dwell_s": survey_dwell,
        "survey_shape": list(survey_shape), "beam_dwell_s": beam_dwell,
        "beam_samples": beam_samples, "min_targeting_ratio": min_targeting_ratio,
        "targeting_test": targeting_test, "min_targeting_r": min_targeting_r,
        "allow_failed_targeting": allow_failed_targeting,
        "min_hold_correlation": min_hold_correlation, "drift_every": None,
        "max_saturated_fraction": max_saturated_fraction, "move_haadf": move_haadf,
        "detector_settle_s": detector_settle_s, "beam_positioning": "MDP lookup table",
        "hold_mdp": hold_mdp, "point_settle_s": point_settle_s, "setup_once": setup_once,
        "cache_reads": cache_reads, "camera_live": camera_live,
        "discard_frames": discard_frames, "lut_offset_stepping": lut_offset_stepping,
        "camera_cache": camera_cache, "snapshot_camera": snapshot_camera,
        "ed_exposure_step_s": ed_exposure_step_s, "ed_exposure_steps": exposure_steps,
        "reference_survey_given": reference_survey is not None,
    }
    if extra_parameters:
        parameters["caller"] = json.loads(json.dumps(extra_parameters))
    ed_kwargs: dict[str, Any] = {"exposure": ed_exposure, "dwell": beam_dwell,
                                 "samples": beam_samples}
    if ed_image_size is not None:
        ed_kwargs["image_size"] = ed_image_size
    if ed_binning is not None:
        ed_kwargs["binning"] = ed_binning
    stored_run_id = _stored_run_id(resume_from) if resume_from is not None else None

    with archived_run("lut_4dstem", sample_id=sample_id, run_id=stored_run_id or run_id,
                      data_root=data_root, sink=sink, resume_from=resume_from,
                      deposit_incomplete=deposit_incomplete) as run_files:
        with run_context("lut_4dstem", sink=run_files.sink, run_id=run_files.run_id,
                         sample_id=sample_id, microscope=microscope) as run:
            haadf = _HaadfPath(microscope, enabled=move_haadf, settle_s=detector_settle_s)
            try:
                return _scan(microscope, run_files, run, haadf, locals_=dict(
                    scan_shape=scan_shape, region_px=region_px, step_m=step_m,
                    centre_m=centre_m, order=order,
                    survey_dwell=survey_dwell, survey_shape=survey_shape,
                    ed_kwargs=ed_kwargs, beam_dwell=beam_dwell, beam_samples=beam_samples,
                    min_targeting_ratio=min_targeting_ratio,
                    targeting_test=targeting_test, min_targeting_r=min_targeting_r,
                    allow_failed_targeting=allow_failed_targeting,
                    min_hold_correlation=min_hold_correlation,
                    drift_min_confidence=drift_min_confidence,
                    reference_survey=reference_survey,
                    max_saturated_fraction=max_saturated_fraction, max_bytes=max_bytes,
                    resume_from=resume_from, allow_unregistered_resume=allow_unregistered_resume,
                    sample_id=sample_id, note=note, sample_source=sample_source,
                    elements=elements, parameters=parameters, progress=progress,
                    hold_mdp=hold_mdp, point_settle_s=point_settle_s,
                    setup_once=setup_once, cache_reads=cache_reads,
                    camera_live=camera_live, discard_frames=discard_frames,
                    lut_offset_stepping=lut_offset_stepping, camera_cache=camera_cache,
                    snapshot_camera=snapshot_camera, stop_requested=stop_requested))
            except ServerStopped as exc:
                # Where the patterns taken so far are, for the operator's resume.
                exc.run_directory = getattr(run_files, "directory", None)
                raise
            finally:
                haadf.restore()


def _scan(microscope, run_files, run, haadf, locals_) -> LUT4DResult:
    a = locals_
    haadf.put(True, "the one MDP survey")
    survey = microscope.acquire_haadf_mdp(dwell=a["survey_dwell"], shape=a["survey_shape"])
    shape = np.asarray(survey.image).shape
    if a["step_m"] is not None:
        rows_px, cols_px = grid_px_from_metres(a["scan_shape"], a["step_m"], a["centre_m"],
                                               shape, float(survey.pixel_size_m))
    else:
        rows_px, cols_px = grid_px(a["scan_shape"], a["region_px"], shape)
    points = scan_order(a["scan_shape"], a["order"])
    notes: list[str] = []
    registration = None
    if a.get("reference_survey") is not None:
        registration = register_to_reference(a["reference_survey"], survey,
                                             a["drift_min_confidence"])
        rows_px, cols_px = _shift_grid(rows_px, cols_px, registration["shift_px"], shape)
        a["registration"] = registration
        a["parameters"]["reference_registration"] = registration
        d_row, d_col = registration["shift_px"]
        notes.append(f"registered to the reference survey: the field moved "
                     f"({d_row:+.1f}, {d_col:+.1f}) px (confidence "
                     f"{registration['confidence']:.2f}); the grid was shifted with it."
                     + (" AMBIGUOUS: " + "; ".join(r for r in registration["reasons"]
                                                   if r.startswith("ambiguous"))
                        if registration["ambiguous"] else ""))

    if a["resume_from"] is not None:
        cube, todo = _reopen(run_files.sink, rows_px, cols_px, points, survey,
                             a["drift_min_confidence"], a["allow_unregistered_resume"])
        cube.camera_stall_s = camera_stall_threshold_s(a["ed_kwargs"].get("exposure"))
        cube.exposure_s = cube.exposure_requested_s = float(
            a["ed_kwargs"].get("exposure") or np.nan)
    else:
        cube, todo = None, list(enumerate(points))
    shift = cube.shift_px if cube is not None else (0.0, 0.0)
    _offer_preview(run_files, survey, rows_px + shift[0], cols_px + shift[1])

    targets = pick_targets(survey, rows_px + shift[0], cols_px + shift[1])
    before = {**targets, **_check_targets(microscope, targets, a)}
    if not before["passed"]:
        message = ("targeting check failed: " + describe_targeting(before) + ". "
                   + targeting_hint(survey.image, targets, before))
        print(ladder_table(before), flush=True)
        saved = _save_failed_targeting(run_files, survey, before)
        if saved is not None:
            message += f" The readings and the survey are in {saved}."
        if not a["allow_failed_targeting"]:
            raise TargetingError(message + " Nothing was acquired.")
        notes.append(message + " Continued: allow_failed_targeting.")

    haadf.put(False, "all patterns")
    carry_over = None
    if a.get("camera_live") and not a.get("hold_mdp", True):
        notes.append("live camera NOT used: it lives in an MDP hold, and the hold was off.")
        a["camera_live"] = False
    if a.get("camera_live"):
        # A live camera only for a scan it has been shown not to lag
        # (2026-11-29): anything else falls back to the per-point camera.
        carry_over = carry_over_check(microscope, targets, a)
        if a.get("camera_cache"):
            # SightX is the only camera route (user, 2026-12-21): no fallback.
            _settle_sightx_discards(carry_over, a, notes)
        elif carry_over["verdict"] != "pass":
            notes.append(f"live camera NOT used: carry-over check {carry_over['verdict']} "
                         f"({carry_over.get('why') or carry_over.get('scores')}); the "
                         "camera was started and stopped per point.")
            a["camera_live"] = False
        else:
            a["discard_frames"] = int(carry_over["discard_frames"])
        if carry_over.get("chosen_by") == "auto" and carry_over.get("attempts"):
            tried = "; ".join(
                f"{t['discard_frames']}: {t['verdict']}, scores {min(t['scores']):+.2f}.."
                f"{max(t['scores']):+.2f}" for t in carry_over["attempts"])
            chosen = (f"{carry_over['discard_frames']} frame(s) discarded per point"
                      if carry_over["verdict"] == "pass" else "none passed")
            notes.append(
                f"discard frames: {chosen}, nimbus's default for the SightX cache (checked: "
                f"{tried})." if a.get("camera_cache") else
                f"discard frames chosen by nimbus: {chosen} (tried {tried}).")
    if not a.get("camera_live"):
        notes.append("camera: started and stopped per point, the picture through "
                     + ("SightX's snapshot_rawdata" if a.get("snapshot_camera") == "sightx"
                        else "detectorext's snapshot_rawdata (TVCAM_B)") + ".")
    taken = 0
    after = r_hold = r_bf = None
    mdp_held = False
    stopped = False
    failure: BaseException | None = None
    stop = a.get("stop_requested")
    try:
        # One MDP session across every pattern (2026-11-22), released before
        # the HAADF goes back and before the after-check, which open their own.
        with _mdp_hold(microscope, a) as mdp_held:
            if cube is None:
                cube = _start(microscope, run_files, run, rows_px, cols_px, points,
                              survey, a)
                todo, taken = todo[1:], 1
            _report(a.get("progress"), cube, len(points))
            for index, (r, c) in todo:
                # The caller's flag (lut-4dstem's Ctrl-C), or the watchdog's
                # stop file through the run (2026-12-01).
                if (stop is not None and _asked_to_stop(stop)) or run.should_stop():
                    stopped = True
                    break
                pos = cube.position(r, c)
                t0 = time.monotonic()
                held = microscope.acquire_ed_at(pos, **a["ed_kwargs"])
                frame = np.asarray(held.frame.image)
                _check_saturation(frame, a["max_saturated_fraction"], index)
                cube.read_exposure(held.frame)          # the first after a resume
                cube.store(r, c, frame, pos, held.beam, time.monotonic() - t0, started=t0)
                taken += 1
                run.step_done()
                _report(a.get("progress"), cube, len(points))
    except BaseException as exc:
        failure = exc
        raise
    finally:
        # Runs on a stop too (camera protection, a refused pattern): the HAADF
        # is put back, and whatever was taken is checked and described. The
        # hold was released when the ``with`` above exited, before this.
        haadf.restore()
        if stopped:
            done_now = int(cube.writer.done_mask().sum()) if cube is not None else 0
            who = run.stop_reason or "the operator"
            notes.append(f"stopped by {who} after {done_now} of {len(points)} "
                         "patterns; the run is incomplete")
            mark = getattr(run_files.sink, "mark_incomplete", None)
            if mark is not None:
                mark()
        if cube is not None:
            with not_masking(failure, "describing the cube"):
                after, r_hold, r_bf = _describe(microscope, run_files, haadf, cube,
                                                targets, points, before, carry_over,
                                                mdp_held, a, notes)

    return LUT4DResult(
        survey=survey, cube_shape=cube.writer.shape, done=cube.writer.done_mask(),
        positions_lut=cube.positions,
        positions_m=_positions_m(cube),
        virtual_bf=cube.vbf, virtual_df=cube.vdf, targeting_before=before,
        targeting_after=after, hold_correlation=r_hold, hold_correlation_bf=r_bf,
        lut_moved=cube.lut_moved,
        seconds_per_point=cube.seconds, timing=cube.timing.summary(),
        carry_over=carry_over, run_id=run_files.run_id, points_taken=taken,
        resumed=a["resume_from"] is not None,
        directory=getattr(run_files, "directory", None), notes=notes, stopped=stopped,
        registration=registration,
    )


def _describe(microscope, run_files, haadf, cube, targets, points, before, carry_over,
              mdp_held, a, notes):
    """The after-check, the hold judgement, and the cube's description; on every exit."""
    after = _targeting_after(microscope, haadf, targets, a, notes)
    done = cube.writer.done_mask()
    rows, cols = cube.rows_px + cube.shift_px[0], cube.cols_px + cube.shift_px[1]
    r_hold = hold_correlation(cube.reference, rows, cols, cube.vdf, done)
    r_bf = hold_correlation(cube.reference, rows, cols, cube.vbf, done)
    _judge_hold(r_hold, r_bf, a["min_hold_correlation"], cube.lut_moved, notes)
    _note_point_checks(cube, points, notes)
    if cube.exposure_note and cube.exposure_note not in notes:
        notes.append(cube.exposure_note)
    _note_dose_rate(cube, notes)
    cube.save(haadf, targeting_before=before, targeting_after=after,
              hold_correlation=r_hold if r_hold is not None else float("nan"),
              hold_correlation_bf=r_bf if r_bf is not None else float("nan"),
              notes=notes, beam_positioning="MDP lookup table",
              synchronisation=(SYNC_SCHEME_CACHE if a.get("camera_cache")
                               else SYNC_SCHEME), carry_over_check=carry_over,
              mdp_session="held across points" if mdp_held else "one per point",
              **_hold_options_applied(microscope, mdp_held),
              routed_from=a["parameters"].get("routed_from") or "none",
              # The snapshot's ``parameters`` reach no NXem field for a
              # datacube run, so what was asked for is kept here.
              run_parameters=a["parameters"])
    return after, r_hold, r_bf


#: Up to this many points are also numbered on the preview; above it the box
#: alone (a 10x10 scan's hundred labels would hide the particle).
PREVIEW_MAX_NUMBERED = 25


@contextlib.contextmanager
def _mdp_hold(microscope: Any, a: dict):
    """Hold the MDP across the patterns when the microscope can; yields whether held.

    The lease outlasts the slowest point seen on the F200 (6.4 s, 2026-11-20)
    many times over, and the exposure itself.
    """
    held_mdp = getattr(microscope, "held_mdp", None)
    if not a.get("hold_mdp", True) or held_mdp is None:
        yield False
        return
    lease = max(30.0, 20.0 * float(a["ed_kwargs"].get("exposure", 0.0)) + 10.0)
    with held_mdp(lease, point_settle_s=a.get("point_settle_s"),
                  setup_once=bool(a.get("setup_once", False)),
                  cache_reads=bool(a.get("cache_reads", False)),
                  camera_live=bool(a.get("camera_live", False)),
                  # "auto" is resolved by the carry-over check before a live
                  # hold; without the live camera the count is ignored.
                  discard_frames=(int(a["discard_frames"]) if a.get("camera_live")
                                  and a.get("discard_frames", 1) != "auto" else 1),
                  lut_offset_stepping=bool(a.get("lut_offset_stepping", False)),
                  **_cache_option(a)) as held:
        _require_sightx_snapshot(microscope, a, bool(held))
        yield bool(held)


def _asked_to_stop(stop: Callable[[], bool]) -> bool:
    """The caller's stop flag; a flag that raises must not end the scan uncleanly."""
    try:
        return bool(stop())
    except Exception:  # noqa: BLE001 - a broken flag is not a stop
        return False


def _hold_options_applied(microscope: Any, held: bool) -> dict[str, Any]:
    """What the server applied to the held points, from its own reply.

    Archived beside ``mdp_session`` so a run says which way it ran; absent
    keys mean the server predates the options (or there was no hold).
    """
    reply = getattr(microscope, "mdp_hold_reply", None) if held else None
    if not reply:
        return {"mdp_point_settle_s": float("nan"), "mdp_point_setup": "every point",
                "mdp_reads": "every point", "camera_mode": "started and stopped per point",
                "mdp_beam_positioning": "lookup table per point"}
    settle = reply.get("point_settle_s")
    refused = ({"mdp_lut_offset_refused": str(reply["lut_offset_refused"])}
               if reply.get("lut_offset_refused") else {})
    return {**refused, "mdp_point_settle_s": float("nan") if settle is None else float(settle),
            "mdp_point_setup": "once per hold" if reply.get("setup_once") else "every point",
            "mdp_reads": (f"cached per hold, refreshed every "
                          f"{reply.get('cache_refresh_points')} points")
            if reply.get("cache_reads") else "every point",
            "camera_mode": ((f"SightX live cache ({reply.get('sightx_camera_name')})"
                             if reply.get("camera_cache") else "live")
                            + f" across the hold, {reply.get('discard_frames')} frame(s) "
                            "discarded per point") if reply.get("camera_live")
            else "started and stopped per point" + (
                f", SightX snapshot ({reply.get('sightx_camera_name')})"
                if reply.get("snapshot_camera") == "sightx" else ", detectorext snapshot"),
            "mdp_beam_positioning": "centre table once, LUT offset per point"
            if reply.get("lut_offset_stepping") else "lookup table per point"}


def _report(progress, cube: _Cube, total: int) -> None:
    """Tell the caller how far the scan is. Never raises: a progress display
    must not be able to stop an acquisition."""
    if progress is None:
        return
    try:
        seconds = cube.seconds[np.isfinite(cube.seconds)]
        progress(int(seconds.size), int(total),
                 float(np.median(seconds)) if seconds.size else None)
    except Exception:  # noqa: BLE001
        pass


def _offer_preview(run_files, survey: HAADFFrame, rows_px: np.ndarray,
                   cols_px: np.ndarray) -> None:
    """The survey with the scanned area boxed (user, 2026-11-20: the first
    LUT scan's preview was the bare survey -- it did not say where the scan
    was). The box is the grid's cells: half a step beyond the outer points."""
    half_r = (rows_px[1] - rows_px[0]) / 2 if len(rows_px) > 1 else 0.5
    half_c = (cols_px[1] - cols_px[0]) / 2 if len(cols_px) > 1 else 0.5
    top, left = rows_px.min() - half_r, cols_px.min() - half_c
    height, width = rows_px.max() + half_r - top, cols_px.max() + half_c - left
    region = (int(round(left)), int(round(top)), max(int(round(width)), 1),
              max(int(round(height)), 1))
    points = None
    if len(rows_px) * len(cols_px) <= PREVIEW_MAX_NUMBERED:
        points = [(int(round(r)), int(round(c))) for r in rows_px for c in cols_px]
    run_files.offer_preview(survey.image, survey.pixel_size_m, region_px=region,
                            points_px=points)


def _positions_m(cube: _Cube) -> np.ndarray:
    """Metres per point, as the archived axes: (pixel - half the field) x pixel size."""
    rows, cols = cube.reference.shape
    out = np.full(cube.positions.shape, np.nan)
    r = (cube.rows_px + cube.shift_px[0] - rows / 2.0) * cube.pixel_size_m
    c = (cube.cols_px + cube.shift_px[1] - cols / 2.0) * cube.pixel_size_m
    taken = np.isfinite(cube.positions[..., 0])
    grid = np.stack(np.meshgrid(r, c, indexing="ij"), axis=-1)
    out[taken] = grid[taken]
    return out


def _judge_hold(r_hold, r_bf, minimum, lut_moved, notes) -> None:
    """Warn -- never refuse, the patterns are taken -- when the hold looks wrong."""
    import warnings

    problems = []
    score = hold_score(r_hold, r_bf)
    if score is not None and score < minimum:
        problems.append(
            f"neither virtual image follows the survey: dark field r = {_r(r_hold)} "
            f"(expected >= {minimum}), bright field r = {_r(r_bf)} (expected <= "
            f"-{minimum}): the beam may not have been where it was asked to be during "
            "the exposures")
    if lut_moved.any():
        problems.append(f"the LUT read-back changed during {int(lut_moved.sum())} "
                        "exposure(s): see lut_moved_during_exposure")
    for problem in problems:
        notes.append(problem)
        warnings.warn(problem, RuntimeWarning, stacklevel=3)


#: A pattern whose brightest pixel reaches this fraction of the camera's full
#: scale is "near saturation": a warning, not the damage threshold (2026-11-30).
NEAR_SATURATION = 0.9


def _note_dose_rate(cube: _Cube, notes: list[str]) -> None:
    """The run's peak counts/pixel/s, and how many patterns came near full scale."""
    taken = np.isfinite(cube.peak_counts)
    if not taken.any() or not cube.exposure_s > 0:
        return
    rate = cube.peak_counts[taken] / cube.exposure_s
    note = (f"peak counts/pixel/s (brightest pixel over the {cube.exposure_s:g} s "
            f"exposure): median {np.median(rate):.4g}, max {np.max(rate):.4g}.")
    dtype = cube._frame_dtype
    full = np.iinfo(dtype).max if dtype is not None and np.issubdtype(dtype, np.integer) \
        else None
    if full:
        near = int((cube.peak_counts[taken] >= NEAR_SATURATION * full).sum())
        if near:
            note += (f" {near} pattern(s) reached {NEAR_SATURATION:.0%} of full scale "
                     f"({full}): spread the beam, use the beam stop, or a weaker spot "
                     "size or smaller condenser aperture.")
    notes.append(note)


def _note_point_checks(cube: _Cube, points, notes: list[str]) -> None:
    """Name the stalled and repeated points in the run's notes."""
    def listed(mask) -> str:
        idx = [i for i, p in enumerate(points) if mask[p]]
        shown = ", ".join(f"{i} {tuple(int(v) for v in points[i])}" for i in idx[:10])
        return shown + (f", ... ({len(idx)} in all)" if len(idx) > 10 else "")

    if cube.camera_stalled.any():
        worst = float(np.nanmax(np.where(cube.camera_stalled, cube.seconds_camera, np.nan)))
        notes.append(
            f"camera stalled at {int(cube.camera_stalled.sum())} point(s) (scan index "
            f"(row, col): {listed(cube.camera_stalled)}; up to {worst:.1f} s, threshold "
            f"{cube.camera_stall_s:.1f} s). The beam stayed on each for that time. Their "
            "patterns are unverified: `nimbus check-points <run dir>` compares them with "
            "their neighbours and the survey (camera_stalled).")
    if cube.frame_repeats_previous.any():
        notes.append(
            f"{int(cube.frame_repeats_previous.sum())} pattern(s) byte-identical to the "
            f"previous point's ({listed(cube.frame_repeats_previous)}): stale frames, not "
            "patterns of their own point (frame_repeats_previous).")


def _check_targets(microscope, targets, a) -> dict[str, Any]:
    return targeting_check(microscope, targets, min_ratio=a["min_targeting_ratio"],
                           dwell=a["beam_dwell"], samples=a["beam_samples"],
                           test=a.get("targeting_test", "linear"),
                           min_r=a.get("min_targeting_r"))


#: Below this share of the survey's own contrast inside the grid, a failed
#: targeting check is put down to the grid, not to the MDP.
GRID_CONTRAST_SHARE = 0.5


def targeting_hint(survey: np.ndarray, targets: dict[str, Any],
                   check: dict[str, Any] | None = None) -> str:
    """The likely cause of a failed targeting check, in the operator's terms.

    2026-12-10, F200: two 20x20 scans failed with "the MDP is not landing where
    the survey says, or the region has no contrast", and it was the region: the
    vacuum the operator meant to include lay outside it, so the darkest grid
    point was thin Si (survey ~1400) where vacuum reads ~100-350. The probe was
    landing fine. So the grid's survey range is compared with the whole field's
    before blaming the MDP.

    That applies to the ``ratio`` test and to a grid-only ladder. A ladder over
    the whole field (2026-12-18) does not depend on the region, so its hint
    names what is left.
    """
    test = (check or {}).get("test", "linear")
    if test == "linear" and targets.get("ladder_source") == "survey field":
        return ("The ladder spans the whole survey field, so the scan region is not the "
                "cause. Likely causes: the MDP not landing where the survey says, a field "
                "too uniform for a ladder, or a specimen that changed between the survey and "
                "the probe (drift, contamination). Check the ladder printed above and the "
                "saved survey.")
    smooth = _smoothed(np.asarray(survey, dtype=float))
    lo, hi = float(smooth.min()), float(smooth.max())
    dark = float(targets["dark"]["survey_value"])
    bright = float(targets["bright"]["survey_value"])
    if hi > lo and (bright - dark) < GRID_CONTRAST_SHARE * (hi - lo):
        share = (bright - dark) / (hi - lo)
        return (f"Likely cause: the grid has little contrast. It spans survey levels "
                f"{dark:.0f} to {bright:.0f}, {share:.0%} of the field's {lo:.0f} to {hi:.0f}, "
                "so its darkest point is not the field's dark area (vacuum or a hole). Move "
                "--region (top,left,height,width in survey pixels) to take in the dark area, "
                "or on a uniform specimen pass --allow-failed-targeting.")
    return ("The grid spans most of the field's contrast, so the likely cause is the MDP "
            "not landing where the survey says: check the ladder printed above and the saved survey.")


def describe_targeting(check: dict[str, Any]) -> str:
    """One line: the deciding test first, the other for comparison."""
    ratio = (f"bright {check['signal_bright']:.0f} / dark {check['signal_dark']:.0f} = "
             f"{check['ratio']:.2f} (need {check['min_ratio']:g})")
    if "r" not in check:
        return ratio
    linear = (f"ladder r {check['r']:.2f} (need {check['min_r']:g}), gain "
              f"{check['gain']:.3g}, offset {check['offset']:.0f}")
    if check.get("test", "linear") == "linear":
        return f"{linear}; for comparison, {ratio}"
    return f"{ratio}; for comparison, {linear}"


def ladder_table(check: dict[str, Any]) -> str:
    """Each ladder rung: where it is, what the survey says, what the probe read.

    Printed when the check fails (2026-12-08: the failures said only r and
    bright/dark, so whether one rung was off or all of them could not be
    told, and the threshold could not be reviewed).
    """
    ladder = check.get("ladder") or []
    measured = check.get("ladder_signal") or []
    lines = ["targeting ladder (survey level against the probe's reading at that point):",
             f"  {'rung':>4}  {'where':>20}  {'survey':>9}  {'reading':>9}"]
    for n, (point, reading) in enumerate(zip(ladder, measured)):
        if point.get("grid_index") is not None:
            i, j = point["grid_index"]
            where = f"grid ({i}, {j})"
        else:
            i, j = point.get("survey_px", ("?", "?"))
            where = f"survey px ({i:.0f}, {j:.0f})" if i != "?" else "?"
        lines.append(f"  {n:>4}  {where:>20}  {point['survey_value']:>9.0f}  "
                     f"{float(reading):>9.0f}")
    if check.get("min_r") is not None and check.get("n_rungs"):
        lines.append(f"  r {check.get('r', float('nan')):.2f} over {check['n_rungs']} rungs, "
                     f"need {check['min_r']:g} ({check.get('min_r_source', '')})")
    if not ladder:
        lines.append("  (no ladder: only bright and dark were probed)")
    lines.append(f"  bright {check.get('signal_bright', float('nan')):.0f}, "
                 f"dark {check.get('signal_dark', float('nan')):.0f}")
    return "\n".join(lines)


def _save_failed_targeting(run_files, survey: HAADFFrame,
                           check: dict[str, Any]) -> Path | None:
    """Keep a failed check's readings and its survey beside the run. Never raises.

    A failure stops the run before any pattern, so nothing else records them.
    """
    directory = getattr(run_files, "directory", None)
    if directory is None:
        return None
    try:
        path = Path(directory) / TARGETING_FAILED_NAME
        path.write_text(json.dumps(check, indent=2, default=float))
        np.save(Path(directory) / TARGETING_SURVEY_NAME,
                np.asarray(survey.image, dtype=float))
        return path
    except Exception as exc:  # noqa: BLE001 - the failure being reported matters more
        print(f"[WARN] could not save the targeting readings: {type(exc).__name__}: {exc}",
              flush=True)
        return None


#: Written into the run folder when the targeting check stops a run.
TARGETING_FAILED_NAME = "targeting_failed.json"
TARGETING_SURVEY_NAME = "targeting_survey.npy"


def _targeting_after(microscope, haadf, targets, a, notes) -> dict[str, Any] | None:
    """Probe the two points again if the HAADF ended inserted. Never raises."""
    try:
        if not (haadf.enabled and microscope.get_detector_inserted()):
            return None
        return _check_targets(microscope, targets, a)
    except Exception as exc:  # noqa: BLE001 - runs on the failure path
        notes.append(f"targeting check after the run failed: {type(exc).__name__}: {exc}")
        return None


def _empty(n_rows: int, n_cols: int) -> dict[str, np.ndarray]:
    return dict(positions=np.full((n_rows, n_cols, 2), np.nan),
                signal=np.full((n_rows, n_cols), np.nan),
                seconds=np.full((n_rows, n_cols), np.nan),
                lut_moved=np.zeros((n_rows, n_cols), dtype=bool),
                vbf=np.zeros((n_rows, n_cols)), vdf=np.zeros((n_rows, n_cols)),
                bf_centre=np.full((n_rows, n_cols, 2), np.nan),
                seconds_server=np.full((n_rows, n_cols), np.nan),
                seconds_transport=np.full((n_rows, n_cols), np.nan),
                seconds_write=np.full((n_rows, n_cols), np.nan),
                seconds_period=np.full((n_rows, n_cols), np.nan),
                seconds_camera=np.full((n_rows, n_cols), np.nan),
                camera_stalled=np.zeros((n_rows, n_cols), dtype=bool),
                frame_repeats_previous=np.zeros((n_rows, n_cols), dtype=bool),
                point_setup=np.full((n_rows, n_cols), POINT_SETUP_UNKNOWN, dtype=np.int8),
                peak_counts=np.full((n_rows, n_cols), np.nan))


#: Free disk the scan needs, as a multiple of the uncompressed cube: the
#: working store and the packaged archive exist side by side until packaging
#: ends. Both are compressed in practice (a 0.84 GB cube made a 0.34 GB
#: archive on 2026-12-10), so 2x is a ceiling, not an estimate.
DISK_SPACE_FACTOR = 2.0


def _check_disk_space(run_files: Any, cube_bytes: int) -> None:
    """Refuse, after the first pattern, a scan the disk could not hold.

    Raising the size limit (``--max-gb``, 2026-12-11) moves the guard from a
    fixed number to the disk itself: a full disk mid-scan would end the run
    without its archive. Skipped when the run has no directory of its own
    (a caller-supplied sink archives elsewhere).
    """
    import shutil

    directory = getattr(run_files, "directory", None)
    if directory is None:
        return
    path = Path(directory)
    while not path.exists() and path != path.parent:
        path = path.parent
    free = shutil.disk_usage(path).free
    need = DISK_SPACE_FACTOR * cube_bytes
    if free < need:
        raise ValueError(
            f"the disk holding {directory} has {free / 1e9:.1f} GB free; this scan needs up "
            f"to {need / 1e9:.1f} GB ({DISK_SPACE_FACTOR:g}x its {cube_bytes / 1e9:.2f} GB "
            "cube, for the working store and the archive). Free space, bin the camera, or "
            "scan fewer points.")


def _start(microscope, run_files, run, rows_px, cols_px, points, survey, a) -> _Cube:
    """A fresh scan: first pattern, size check, the cube, that pattern stored."""
    shape = np.asarray(survey.image).shape
    k = int(getattr(survey, "rot90_k", 0))
    r0, c0 = points[0]
    pos0 = lut_position(rows_px[r0], cols_px[c0], shape, k)
    t0 = time.monotonic()
    held = microscope.acquire_ed_at(pos0, **a["ed_kwargs"])
    frame0 = np.asarray(held.frame.image)
    # Timed here, not at store(): the size check, disc, metadata and cube creation
    # below are setup, and once put ~0.4 s into the first point's time.
    dt0 = time.monotonic() - t0
    n_rows, n_cols = len(rows_px), len(cols_px)
    cube_bytes = n_rows * n_cols * frame0.nbytes
    if cube_bytes > a["max_bytes"]:
        raise ValueError(
            f"this scan would store {cube_bytes / 1e9:.2f} GB ({n_rows}x{n_cols} patterns of "
            f"{frame0.shape} {frame0.dtype}); the limit is {a['max_bytes'] / 1e9:.2f} GB. "
            "Bin or crop the camera, scan fewer points, or raise the limit (--max-gb).")
    _check_disk_space(run_files, cube_bytes)
    _check_saturation(frame0, a["max_saturated_fraction"], 0)
    disc = measure_disc(frame0)

    metadata = acquisition_metadata(microscope, sample_id=a["sample_id"], note=a["note"],
                                    sample_source=a["sample_source"], elements=a["elements"],
                                    parameters=a["parameters"])
    # The manifest's start time, vendor, model and note come from here: the
    # datacube writer bypasses the sink's per-step snapshot, so run.json read
    # all four as null (2026-11-26).
    if hasattr(run_files, "snapshot"):
        run_files.snapshot = metadata
    pixel = float(survey.pixel_size_m)
    axes = ((rows_px - shape[0] / 2.0) * pixel, (cols_px - shape[1] / 2.0) * pixel)
    dtype = str(frame0.dtype) if frame0.dtype.kind in "ui" else "float32"
    writer = DatacubeWriter.create(run_files.sink, 0, metadata, scan_axes_m=axes,
                                   frame_shape=frame0.shape, dtype=dtype, survey=survey,
                                   detector_scale_inv_nm=held.frame.pixel_to_inv_nm)
    cube = _Cube(writer=writer, rows_px=np.asarray(rows_px, dtype=float),
                 cols_px=np.asarray(cols_px, dtype=float),
                 reference=np.asarray(survey.image, dtype=np.float32), rot90_k=k,
                 pixel_size_m=pixel, scale_source=pixel_size_source(survey),
                 scan_axes_note=scan_axes_note(
                     pixel_size_source(survey),
                     pixel_size_caveat(pixel_size_source(survey),
                                       (metadata or {}).get("optics_state"))),
                 bf_disc=(float(disc.x), float(disc.y), float(disc.diameter_px)),
                 camera_stall_s=camera_stall_threshold_s(a["ed_kwargs"].get("exposure")),
                 exposure_s=float(a["ed_kwargs"].get("exposure") or np.nan),
                 exposure_requested_s=float(a["ed_kwargs"].get("exposure") or np.nan),
                 **_empty(n_rows, n_cols))
    cube.read_exposure(held.frame)
    cube.store(r0, c0, frame0, pos0, held.beam, dt0, started=t0)
    # Written now, not at save(): an interrupted scan must still say what camera
    # length its patterns were taken at, or it cannot be calibrated later
    # (2026-11-20: the first Au scan archived none of this).
    writer.add_metadata(pattern_geometry=json.dumps(pattern_geometry(held.frame)))
    registration = a.get("registration")
    if registration is not None:
        # Also now: a resume compares the requested grid with the stored one,
        # which carries this shift, and the reference is the decision's input.
        writer.add_metadata(
            registration_shift_px=list(registration["shift_px"]),
            registration=json.dumps(registration),
            registration_reference_survey=np.asarray(
                getattr(a["reference_survey"], "image", a["reference_survey"]),
                dtype=np.float32),
            registration_note=("the run's survey registered to the reference survey the "
                               "region was picked on; grid_rows_px / grid_cols_px already "
                               "include registration_shift_px."))
    run.step_done()
    return cube


def scan_axes_note(source: str, caveat: str | None) -> str:
    """What the scan axes' metres are worth, for the archive (2.2.1)."""
    note = (f"metres from the MDP survey's pixel size, {source.replace('_', '-')}: the "
            "instrument's own scale for the magnification, not checked against a "
            "specimen (8-10 % off on the F200 in normal STEM, 2026-12-11)"
            if source == "vendor_reported" else
            f"metres from the MDP survey's pixel size ({source})")
    return note + (f". {caveat}" if caveat else "")


def pattern_geometry(frame: Any) -> dict[str, Any]:
    """What a later reciprocal calibration needs to know about the patterns."""
    binning = getattr(frame, "binning", None)
    return {
        "camera_name": getattr(frame, "camera_name", None),
        "camera_length_m": getattr(frame, "camera_length_m", None),
        "camera_length_note": "nominal, as the instrument reports it",
        "sensor_pitch_m": getattr(frame, "sensor_pitch_m", None),
        "binning": list(binning) if binning else None,
        "high_tension_v": getattr(frame, "high_tension_v", None),
        "exposure_s": getattr(frame, "exposure_s", None),
        "pixel_to_inv_nm": getattr(frame, "pixel_to_inv_nm", None),
        "calibration_source": getattr(frame, "calibration_source", None),
        "illumination": getattr(frame, "illumination", None),
        # The ED calibration key's CM (2.2.1), as the lookup read it.
        "cm_dac": getattr(frame, "cm_dac", None),
        "frame_shape": list(np.asarray(frame.image).shape),
    }


def _reopen(sink, rows_px, cols_px, points, survey, min_confidence, allow_unregistered
            ) -> tuple[_Cube, list[tuple[int, tuple[int, int]]]]:
    """An interrupted scan: the same grid, registered to the original survey."""
    try:
        writer = DatacubeWriter.reopen(sink, 0)
    except KeyError as exc:
        raise ResumeError("the store holds no 4D-STEM datacube to resume") from exc
    meta = writer.read_metadata
    stored_r, stored_c = meta("grid_rows_px"), meta("grid_cols_px")
    pre_shift = meta("registration_shift_px")
    if pre_shift is not None:
        # Registered to a reference before the first pattern: the stored grid
        # carries that shift, the requested one (the same region) does not.
        rows_px = np.asarray(rows_px, dtype=float) + float(pre_shift[0])
        cols_px = np.asarray(cols_px, dtype=float) + float(pre_shift[1])
    if (stored_r is None or np.shape(stored_r) != rows_px.shape
            or np.shape(stored_c) != cols_px.shape
            or not np.allclose(stored_r, rows_px) or not np.allclose(stored_c, cols_px)):
        raise ResumeError("the requested grid differs from the interrupted scan's; resume "
                          "with the same scan_shape, region_px and survey_shape")
    done = writer.done_mask()
    if done.all():
        raise ResumeError("every point of this scan is already done; nothing to resume")
    reference = meta("reference_survey")
    if reference is None or np.shape(reference) != np.shape(survey.image):
        raise ResumeError("the interrupted scan has no reference survey of this shape")

    drift = measure_drift(reference, survey.image)
    registered = drift.confidence >= min_confidence
    if not registered and not allow_unregistered:
        raise ResumeError(
            f"cannot register the new survey to the interrupted scan's (confidence "
            f"{drift.confidence:.2f} < {min_confidence}): the remaining points would land "
            "somewhere unrecorded. Check the field, or pass allow_unregistered_resume=True.")
    shift = (float(drift.d_row), float(drift.d_col)) if registered else (0.0, 0.0)
    print(f"resume: the new survey registered to the interrupted scan's at "
          f"({drift.d_row:+.1f}, {drift.d_col:+.1f}) px, confidence {drift.confidence:.2f}"
          + ("" if registered else " (NOT registered: continuing without a correction)"),
          flush=True)
    warning = ambiguity_warning(drift, "resume")
    if warning:
        print(f"[WARN] {warning}", flush=True)

    n_rows, n_cols = len(rows_px), len(cols_px)
    arrays = _empty(n_rows, n_cols)
    for key, name in (("positions", "positions_lut"), ("signal", "beam_signal"),
                      ("seconds", "seconds_per_point"), ("vbf", "virtual_bright_field"),
                      ("vdf", "virtual_dark_field"), ("bf_centre", "bright_field_centre_px"),
                      ("lut_moved", "lut_moved_during_exposure"),
                      ("seconds_server", "seconds_server"),
                      ("seconds_transport", "seconds_transport"),
                      ("seconds_write", "seconds_write"), ("seconds_period", "seconds_period"),
                      ("seconds_camera", "seconds_camera"), ("camera_stalled", "camera_stalled"),
                      ("frame_repeats_previous", "frame_repeats_previous"),
                      ("point_setup", "mdp_point_setup_applied"),
                      ("peak_counts", "peak_counts")):
        value = meta(name)
        if value is not None:
            arrays[key] = np.asarray(value, dtype=arrays[key].dtype)
    cube = _Cube(writer=writer, rows_px=np.asarray(rows_px, dtype=float),
                 cols_px=np.asarray(cols_px, dtype=float),
                 reference=np.asarray(reference, dtype=np.float32),
                 rot90_k=int(meta("reference_survey_rot90_k") or 0),
                 pixel_size_m=float(meta("reference_survey_pixel_size_m")),
                 scale_source=str(meta("scan_axes_scale_source") or "unknown"),
                 scan_axes_note=str(meta("scan_axes_note") or ""),
                 bf_disc=tuple(float(v) for v in meta("bright_field_disc_px")),
                 shift_px=shift, **arrays)
    resume_index = next(i for i, p in enumerate(points) if not done[p])
    sink.record_discontinuity({
        "resumed": True, "resumed_at_point": int(resume_index),
        "points_done_before": int(done.sum()),
        "registered_to_original_survey": bool(registered),
        "registration_confidence": float(drift.confidence),
        "registration_shift_px": list(shift),
        "registration_json": json.dumps(drift_record(drift)),
        "note": ("Interrupted and resumed. One new MDP survey was taken and registered to "
                 "the original; positions after the seam carry this shift."),
    })
    return cube, [(i, p) for i, p in enumerate(points) if not done[p]]
