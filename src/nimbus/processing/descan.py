"""Descan correction of a 4D-STEM run, by quantEM.

    from nimbus.processing.descan import correct_descan
    result = correct_descan("run-20261222T101500-abc123")              # a new file
    result = correct_descan("path/to/run", output="append")            # into the archive

The diffraction pattern moves on the camera as the beam moves over the field
(on the F200, 2026-12-10: the direct beam moved ~33 px across a 20x20,
~250 nm quasi-parallel scan). This puts every pattern's origin back in one
place, after the scan. The raw archive is never changed unless asked
(``output="append"``), and even then its raw cube is left as it was.

**nimbus does no fitting here.** quantEM measures and corrects
(``CenterOfMassOriginModel``: the centre of mass of each pattern, a fit over
the scan, every pattern resampled so its fitted origin sits at one detector
position). nimbus feeds it the run (cube, taken points, scan positions) and
archives what was done: the quantEM version, the fit, the residual and the
fitted origins. The default (user, 2026-12-22): **centre of mass with a plane
fit**, since the descan is usually a translation linear in the beam position.

**The background is taken off before measuring** (2026-12-22): measured on
the whole frame, two 20x20 cross-grating runs on the F200 gave about half the
expected descan and 1.6-5.1 px rms scatter, since background spread over a
~1000 px frame pulls every centre of mass toward its middle. Each pattern's
median is subtracted and pixels below 5 % of its peak zeroed, for the
measurement only. ``method="brightest"`` measures the direct beam's brightest
spot instead.

**Every correction is checked**: the direct beam is found by its brightest
spot in the raw and the corrected patterns, and its spread across the scan is
reported before and after, with a verdict.

The cube is processed in blocks, so a run larger than memory works; the fit
uses the taken points only, and an untaken point stays empty. quantEM's
resampling **wraps around** the frame edges (a pattern shifted by 30 px
brings 30 px of the opposite edge in); every output records that.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .._optional import missing

#: Where a 4D-STEM run's cube sits in a nimbus archive.
CUBE_GROUP = "entry/measurement/event_00000/diffraction_4d"
CUBE_DATA = f"{CUBE_GROUP}/image_4d/real"

#: ``output="append"`` puts the corrected cube here, beside the raw one.
APPENDED_GROUP = "entry/measurement/event_00000/diffraction_4d_descan_corrected"

#: The file ``output="new"`` writes beside the archive.
CORRECTED_NAME = "acquisition_descan_corrected.nxs"

#: quantEM's fit methods (``fit_origin_from_measured``).
FIT_METHODS = ("plane", "parabola", "bezier_two", "constant")

#: ``torch.nn.functional.grid_sample`` modes quantEM passes through.
INTERPOLATIONS = ("bilinear", "nearest", "bicubic")

#: Raw frames held in memory at once, as float32, per block.
BLOCK_BYTES = 256 * 2**20

WRAP_NOTE = ("quantEM's resampling wraps around the frame edges: a pattern shifted by "
             "n px has n px of the opposite edge brought in.")
BACKGROUND_NOTE = ("the centre of mass is of the whole frame, background included: a uniform "
                   "background pulls each measured origin toward the frame centre, so the "
                   "fitted slope is a lower bound on the descan.")

#: How each pattern's origin is measured: quantEM's centre of mass, or the
#: direct beam's brightest spot (nimbus, ``beam_positions``).
METHODS = ("com", "brightest")

#: What is taken off a pattern before its centre of mass is measured (the
#: shifted patterns are never altered). On 2026-12-22 two 20x20 cross-grating
#: runs on the F200 (~1000 px frames) measured with the whole frame gave about
#: half the expected descan and 1.6-5.1 px rms scatter: background spread over
#: the frame pulls every centre of mass toward its middle.
BACKGROUNDS = ("median", "none")

#: With ``background="median"``: pixels below this fraction of the pattern's
#: peak (after the median is taken off) are zeroed before the centre of mass,
#: so the noise left above zero does not pull the origin toward the middle.
DEFAULT_THRESHOLD = 0.05

#: Half-width of the window around the brightest spot that ``beam_positions``
#: takes the centroid in. The F200's quasi-parallel disc was 19 px across on
#: 2026-12-10.
BEAM_WINDOW_PX = 24

#: The before/after check: the direct beam's spread across the scan after the
#: correction must be within this, or the summary says it was NOT removed.
CHECK_TOLERANCE_PX = 2.0

#: The spread is the 2nd-98th percentile range, so one bad frame (a stall)
#: does not decide it.
CHECK_PERCENTILES = (2.0, 98.0)


def for_measurement(block: np.ndarray, background: str = "median",
                    threshold: float | None = DEFAULT_THRESHOLD) -> np.ndarray:
    """Patterns ``(n, H, W)`` with the background taken off, for measuring only."""
    out = np.array(block, dtype=np.float32, copy=True)
    if background == "median":
        out -= np.median(out.reshape(out.shape[0], -1), axis=1)[:, None, None]
        np.clip(out, 0, None, out=out)
        if threshold:
            peak = out.reshape(out.shape[0], -1).max(axis=1)[:, None, None]
            out[out < float(threshold) * peak] = 0
    elif background != "none":
        raise ValueError(f"background must be one of {', '.join(BACKGROUNDS)}, "
                         f"got {background!r}")
    return out


def beam_positions(block: np.ndarray, window: int = BEAM_WINDOW_PX, bin_px: int = 4
                   ) -> np.ndarray:
    """``(n, 2)`` direct-beam ``(row, col)`` per pattern: the brightest spot, refined.

    The brightest ``bin_px`` x ``bin_px`` block (so one hot pixel cannot win),
    then the centroid of the top half of the window around it, above the
    window's median (so a saturated, flat-topped beam is centred too). NaN for
    an empty pattern.
    """
    block = np.asarray(block, dtype=np.float32)
    n, height, width = block.shape
    hb, wb = height // bin_px, width // bin_px
    binned = block[:, :hb * bin_px, :wb * bin_px].reshape(n, hb, bin_px, wb, bin_px).mean((2, 4))
    out = np.full((n, 2), np.nan)
    for i in range(n):
        if not binned[i].max() > 0:
            continue
        y, x = np.unravel_index(int(np.argmax(binned[i])), binned[i].shape)
        y, x = y * bin_px + bin_px // 2, x * bin_px + bin_px // 2
        y0, x0 = max(y - window, 0), max(x - window, 0)
        w = block[i, y0:y + window + 1, x0:x + window + 1].astype(np.float64)
        w = w - np.median(w)
        top = w.max()
        if not top > 0:
            continue
        w[w < 0.5 * top] = 0
        yy, xx = np.mgrid[0:w.shape[0], 0:w.shape[1]]
        total = w.sum()
        out[i] = (y0 + (w * yy).sum() / total, x0 + (w * xx).sum() / total)
    return out


def _spread(positions: np.ndarray) -> list[float]:
    """The 2-98 % range of ``(..., 2)`` positions, per axis, ignoring NaN."""
    flat = positions.reshape(-1, 2)
    flat = flat[np.isfinite(flat).all(axis=1)]
    if flat.shape[0] < 2:
        return [float("nan"), float("nan")]
    low, high = np.percentile(flat, CHECK_PERCENTILES, axis=0)
    return [float(v) for v in high - low]


class DescanError(ValueError):
    """The run cannot be corrected as asked; nothing was written."""


@dataclass
class DescanResult:
    """What ``correct_descan`` did, and where it put it."""

    archive: Path                      #: the run's archive (read)
    output: Path                       #: the file the corrected cube is in
    dataset: str                       #: the corrected cube's path in ``output``
    mode: str                          #: "new" or "append"
    fit: str
    target_px: tuple[float, float]     #: (row, col) every fitted origin was moved to
    origin_measured_px: np.ndarray     #: (rows, cols, 2), NaN where not taken
    origin_fitted_px: np.ndarray       #: (rows, cols, 2), NaN where not taken
    residual_rms_px: float
    residual_max_px: float
    shift_max_px: float                #: the largest shift any pattern was given
    plane: dict[str, Any] | None       #: plane coefficients, for fit="plane"
    points: int                        #: patterns corrected
    method: str = "com"
    check: dict[str, Any] = field(default_factory=dict)   #: the before/after beam spread
    record: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        how = {"com": "centre of mass", "brightest": "brightest spot"}.get(self.method,
                                                                           self.method)
        lines = [f"descan corrected ({how}, {self.fit} fit, {self.points} patterns) -> "
                 f"{self.output}"
                 + ("" if self.mode == "new" else f" at {self.dataset}"),
                 f"  every origin moved to (row {self.target_px[0]:.2f}, col "
                 f"{self.target_px[1]:.2f}) px; largest shift {self.shift_max_px:.1f} px",
                 f"  residual (measured - fitted): rms {self.residual_rms_px:.2f} px, "
                 f"max {self.residual_max_px:.2f} px"]
        if self.plane:
            p = self.plane
            lines.append("  plane: d(row)/d(scan row) {:+.3f}, d(row)/d(scan col) {:+.3f}, "
                         "d(col)/d(scan row) {:+.3f}, d(col)/d(scan col) {:+.3f} px per step"
                         .format(*p["px_per_step"]))
            if p.get("px_per_nm"):
                lines.append("         = {:+.3f}, {:+.3f}, {:+.3f}, {:+.3f} px per nm"
                             .format(*p["px_per_nm"]))
        c = self.check
        if c:
            b, a = c.get("before_px", []), c.get("after_px", [])
            if c.get("verdict") == "not checked":
                lines.append("  check: the direct beam could not be found in the corrected "
                             "patterns; NOT checked")
            else:
                lines.append(
                    f"  check (direct beam, brightest spot, 2-98 % spread): before row "
                    f"{b[0]:.1f} / col {b[1]:.1f} px, after row {a[0]:.1f} / col {a[1]:.1f} px"
                    f" -> {c['verdict']}"
                    + ("" if c.get("verdict") != "NOT removed" else
                       f" (more than {c['tolerance_px']:g} px left)")
                    + ("" if c.get("independent", True) else
                       "; measured the same way as the correction, so not independent"))
        return "\n".join(lines)


# --- finding the run ---------------------------------------------------------


def resolve_archive(run: str | Path, root: str | Path | None = None) -> Path:
    """A run directory, an ``acquisition.nxs``, or a run id under the data root."""
    from ..runs.storage import ARCHIVE_NAME, resolve_data_root

    path = Path(run).expanduser()
    if path.is_dir():
        path = path / ARCHIVE_NAME
    if path.is_file():
        return path
    if path.suffix or os.sep in str(run) or "/" in str(run):
        raise FileNotFoundError(f"no archive at {path}")
    try:
        base = resolve_data_root(root)
    except RuntimeError as exc:
        raise FileNotFoundError(
            f"{run!r} is neither a run directory nor an archive, and there is no data "
            f"root to look for it as a run id: {exc}") from exc
    found = sorted(p for p in base.rglob(f"{run}/{ARCHIVE_NAME}") if p.is_file())
    if not found:
        raise FileNotFoundError(f"no run {run!r} under {base}")
    if len(found) > 1:
        raise FileNotFoundError(f"run id {run!r} matches {len(found)} archives under {base}: "
                                + ", ".join(str(p) for p in found) + "; give the path")
    return found[0]


def _manifest(archive: Path) -> dict[str, Any]:
    from ..runs.storage import MANIFEST_NAME

    path = archive.parent / MANIFEST_NAME
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


# --- quantEM -----------------------------------------------------------------


def _quantem():
    """quantEM's pieces, or a named error saying how to install them."""
    try:
        import torch  # noqa: F401  - quantEM's origin model is torch
        from quantem.core.datastructures import Dataset
        from quantem.diffractive_imaging.origin_models import (
            CenterOfMassOriginModel, fit_origin_from_measured)
    except ImportError as exc:
        raise missing("Descan correction", exc, extra="quantem") from exc
    return Dataset, CenterOfMassOriginModel, fit_origin_from_measured


class _quiet_torch:
    """Silence torch's CUDA probe on a machine whose GPU driver cannot run it.

    On pcstem44 (2026-12-22) every run printed "Can't initialize NVML" and
    "CUDA initialization: ... Error 804" and then worked on the CPU.
    """

    def __enter__(self):
        import warnings

        self._ctx = warnings.catch_warnings()
        self._ctx.__enter__()
        warnings.filterwarnings("ignore", message=r".*(NVML|CUDA initialization).*",
                                category=UserWarning)
        return self

    def __exit__(self, *exc):
        return self._ctx.__exit__(*exc)


def quantem_provenance() -> dict[str, Any]:
    """quantEM's version, and its git commit when it is a source checkout."""
    import subprocess

    import quantem

    info: dict[str, Any] = {"name": "quantem",
                            "version": getattr(quantem, "__version__", None)}
    source = Path(quantem.__file__).resolve().parent
    try:
        commit = subprocess.run(["git", "-C", str(source), "rev-parse", "HEAD"],
                                capture_output=True, text=True, timeout=10)
        if commit.returncode == 0:
            info["commit"] = commit.stdout.strip()
            dirty = subprocess.run(["git", "-C", str(source), "status", "--porcelain",
                                    "--untracked-files=no"],
                                   capture_output=True, text=True, timeout=10)
            info["uncommitted_changes"] = bool(dirty.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        import torch

        info["torch"] = torch.__version__
    except ImportError:
        pass
    return info


# --- the correction ----------------------------------------------------------


def _blocks(rows: int, cols: int, frame_bytes: int, block_bytes: int):
    """``(row, col0, col1)`` blocks of at most ``block_bytes`` of float32 frames."""
    per = max(1, int(block_bytes // max(frame_bytes, 1)))
    for r in range(rows):
        for c0 in range(0, cols, per):
            yield r, c0, min(cols, c0 + per)


def _plane(fitted: np.ndarray, done: np.ndarray, steps_nm: tuple[float, float] | None
           ) -> dict[str, Any]:
    """Coefficients of a planar fitted origin: origin = a + b*row + c*col, per axis."""
    rr, cc = np.nonzero(done)
    design = np.stack([np.ones(rr.size), rr, cc], axis=1).astype(float)
    coef = np.linalg.lstsq(design, fitted[done], rcond=None)[0]   # (3, 2)
    per_step = [float(coef[1, 0]), float(coef[2, 0]), float(coef[1, 1]), float(coef[2, 1])]
    out: dict[str, Any] = {
        "origin_at_first_point_px": [float(coef[0, 0]), float(coef[0, 1])],
        "px_per_step": per_step,
        "px_per_step_order": ["d(row)/d(scan row)", "d(row)/d(scan col)",
                              "d(col)/d(scan row)", "d(col)/d(scan col)"],
    }
    if steps_nm and all(s and np.isfinite(s) for s in steps_nm):
        sr, sc = steps_nm
        out["px_per_nm"] = [per_step[0] / sr, per_step[1] / sc,
                            per_step[2] / sr, per_step[3] / sc]
        out["scan_step_nm"] = [float(sr), float(sc)]
    return out


def _step_nm(axis_m: np.ndarray | None) -> float | None:
    if axis_m is None or np.size(axis_m) < 2:
        return None
    step = float(np.median(np.abs(np.diff(np.asarray(axis_m, float))))) * 1e9
    return step if step > 0 else None


def correct_descan(
    run: str | Path,
    *,
    output: str = "new",
    method: str = "com",
    background: str = "median",
    threshold: float | None = DEFAULT_THRESHOLD,
    fit: str = "plane",
    target_px: tuple[float, float] | None = None,
    interpolation: str = "bilinear",
    dtype: str = "float32",
    out_path: str | Path | None = None,
    overwrite: bool = False,
    max_residual_px: float | None = None,
    beam_window_px: int = BEAM_WINDOW_PX,
    device: str = "cpu",
    root: str | Path | None = None,
    block_bytes: int = BLOCK_BYTES,
    progress=None,
) -> DescanResult:
    """Correct a 4D-STEM run's descan with quantEM; never alters the raw cube.

    ``run``: a run directory, its ``acquisition.nxs``, or a run id (looked up
    under ``root`` or ``NIMBUS_DATA_ROOT``).

    ``output``: ``"new"`` (default) writes a copy of the archive with the
    corrected cube in place of the raw one, ``acquisition_descan_corrected.nxs``
    beside it (or ``out_path``), so every reader of a nimbus archive (quantEM's
    ``read_nxem``, ``nimbus plot-4d``) reads it unchanged. ``"append"`` adds
    the corrected cube to the archive itself at ``APPENDED_GROUP``, beside the
    raw one; a deposited catalog copy then no longer matches the local file.

    ``method``: how each origin is measured. ``"com"`` (default): quantEM's
    centre of mass, of the pattern with ``background`` taken off first
    (``"median"``, default: each pattern's median subtracted and pixels below
    ``threshold`` x its peak zeroed; ``"none"``: the whole frame). The
    patterns that are shifted are never altered. ``"brightest"``: the direct
    beam's brightest spot, refined to a centroid within ``beam_window_px``
    (``beam_positions``).

    ``fit``: quantEM's ``"plane"`` (default), ``"parabola"``, ``"bezier_two"``
    or ``"constant"``. ``target_px``: the ``(row, col)`` every fitted origin is
    moved to; by default the mean fitted origin, so the shifts are as small as
    they can be. ``interpolation``: quantEM's resampling (``"bilinear"``,
    ``"nearest"``, ``"bicubic"``). ``dtype``: ``"float32"`` (default; resampled
    counts are not integers) or ``"uint16"`` (rounded and clipped, half the
    size). ``max_residual_px``: refuse, writing nothing, when any measured
    origin is further than this from the fit.

    **The check** (always): the direct beam is found by its brightest spot in
    the raw and in the corrected patterns, and its spread across the scan
    (2-98 %) reported before and after. ``result.check["verdict"]`` is
    ``"removed"`` when it is within ``CHECK_TOLERANCE_PX`` after, ``"nothing to
    remove"`` when it already was before, else ``"NOT removed"``; the file is
    written either way, and says which.
    """
    import h5py

    if output not in ("new", "append"):
        raise ValueError(f"output must be 'new' or 'append', got {output!r}")
    if method not in METHODS:
        raise ValueError(f"method must be one of {', '.join(METHODS)}, got {method!r}")
    if background not in BACKGROUNDS:
        raise ValueError(f"background must be one of {', '.join(BACKGROUNDS)}, "
                         f"got {background!r}")
    if threshold is not None and not 0 <= float(threshold) < 1:
        raise ValueError(f"threshold must be in [0, 1), got {threshold!r}")
    if fit not in FIT_METHODS:
        raise ValueError(f"fit must be one of {', '.join(FIT_METHODS)}, got {fit!r}")
    if interpolation not in INTERPOLATIONS:
        raise ValueError(f"interpolation must be one of {', '.join(INTERPOLATIONS)}, "
                         f"got {interpolation!r}")
    if dtype not in ("float32", "uint16"):
        raise ValueError(f"dtype must be 'float32' or 'uint16', got {dtype!r}")
    if output == "append" and out_path is not None:
        raise ValueError("out_path is for output='new'; append writes into the archive")

    archive = resolve_archive(run, root)
    manifest = _manifest(archive)
    if manifest and manifest.get("complete") is False:
        raise DescanError(f"{archive.parent.name} did not complete (run.json says so): "
                          "correct it after it has been resumed or finished")
    target_file = (archive.parent / CORRECTED_NAME if out_path is None
                   else Path(out_path).expanduser())
    if output == "new":
        if target_file.resolve() == archive.resolve():
            raise DescanError("out_path is the archive itself; use output='append'")
        if target_file.exists() and not overwrite:
            raise DescanError(f"{target_file} exists; pass overwrite=True to replace it")

    with _quiet_torch():
        Dataset, Model, fit_origin = _quantem()
        import torch

    # --- read, and measure each pattern's origin ------------------------------
    with h5py.File(archive, "r") as h:
        if CUBE_DATA not in h:
            raise DescanError(f"{archive} holds no 4D-STEM cube at {CUBE_DATA}")
        if output == "append" and APPENDED_GROUP in h and not overwrite:
            raise DescanError(f"{archive} already holds a corrected cube at {APPENDED_GROUP}; "
                              "pass overwrite=True to replace it")
        cube = h[CUBE_DATA]
        if cube.ndim != 4:
            raise DescanError(f"the cube at {CUBE_DATA} is {cube.ndim}-D, not 4-D")
        rows, cols, height, width = (int(v) for v in cube.shape)
        acq = h[f"{CUBE_GROUP}/acquisition"] if f"{CUBE_GROUP}/acquisition" in h else {}
        done = (np.asarray(acq["points_done"][()], dtype=bool) if "points_done" in acq
                else np.ones((rows, cols), bool))
        axes = h[f"{CUBE_GROUP}/image_4d"]
        axis_rows = np.asarray(axes["axis_m"][()]) if "axis_m" in axes else None
        axis_cols = np.asarray(axes["axis_k"][()]) if "axis_k" in axes else None

        measured = np.full((rows, cols, 2), np.nan)
        beam_before = np.full((rows, cols, 2), np.nan)
        frame_bytes = height * width * 4
        blocks = list(_blocks(rows, cols, frame_bytes, block_bytes))
        for i, (r, c0, c1) in enumerate(blocks):
            take = done[r, c0:c1]
            if not take.any():
                continue
            block = np.asarray(cube[r, c0:c1], dtype=np.float32)
            sums = block.reshape(block.shape[0], -1).sum(axis=1)
            beams = beam_positions(block, beam_window_px)
            if method == "brightest":
                origin = beams.copy()
            else:
                shown = for_measurement(block, background, threshold)
                with _quiet_torch():
                    model = Model.from_dataset(Dataset.from_array(shown), device=device)
                    model.calculate_origin()
                origin = model.origin_measured.detach().cpu().numpy().astype(float)
            keep = take & (sums > 0)
            origin[~keep] = np.nan
            beams[~keep] = np.nan
            measured[r, c0:c1] = origin
            beam_before[r, c0:c1] = beams
            if progress is not None:
                progress("measure", i + 1, len(blocks))

    ok = np.isfinite(measured).all(axis=-1)
    empty = int((done & ~ok).sum())
    if ok.sum() < 3:
        raise DescanError(f"only {int(ok.sum())} pattern(s) with counts: too few to fit")

    # --- fit over the scan (quantEM) -----------------------------------------
    rr, cc = np.nonzero(ok)
    positions = torch.tensor(np.stack([rr, cc], axis=1), dtype=torch.float)
    with _quiet_torch():
        fitted_ok = fit_origin(torch.tensor(measured[ok], dtype=torch.float), positions,
                               fit_method=fit, device="cpu")
    fitted_ok = fitted_ok.detach().cpu().numpy().astype(float)
    if fitted_ok.ndim == 1:                                    # "constant": the mean
        fitted_ok = np.broadcast_to(fitted_ok, (int(ok.sum()), 2))
    fitted = np.full((rows, cols, 2), np.nan)
    fitted[ok] = fitted_ok

    residual = np.linalg.norm(measured[ok] - fitted_ok, axis=1)
    rms, worst = float(np.sqrt(np.mean(residual ** 2))), float(residual.max())
    if max_residual_px is not None and worst > float(max_residual_px):
        raise DescanError(
            f"a measured origin is {worst:.2f} px from the {fit} fit (limit "
            f"{float(max_residual_px):g} px, rms {rms:.2f} px): the measured origins "
            "follow more than the descan here. Nothing was written.")
    target = (tuple(float(v) for v in np.mean(fitted_ok, axis=0)) if target_px is None
              else (float(target_px[0]), float(target_px[1])))
    shifts = np.linalg.norm(fitted_ok - np.asarray(target), axis=1)
    steps = (_step_nm(axis_rows), _step_nm(axis_cols))
    plane = _plane(fitted, ok, steps) if fit == "plane" else None

    measured_by = ("quantEM CenterOfMassOriginModel.calculate_origin, of each pattern "
                   + ("with its median subtracted and pixels below "
                      f"{float(threshold or 0):g} x its peak zeroed (for measuring only)"
                      if background == "median" else "as taken (whole frame)")
                   if method == "com" else
                   "nimbus beam_positions: the brightest 4x4 block, refined to the centroid of "
                   f"the top half of a +-{beam_window_px} px window above its median")
    notes = [WRAP_NOTE]
    if method == "com" and background == "none":
        notes.append(BACKGROUND_NOTE)
    record = {
        "program": quantem_provenance(),
        "method": method,
        "measured_by": measured_by,
        "background": background if method == "com" else None,
        "threshold": (float(threshold) if threshold else None)
        if method == "com" and background == "median" else None,
        "fitted_and_shifted_by": "quantEM fit_origin_from_measured, "
                                 "CenterOfMassOriginModel.shift_origin_to",
        "fit": fit,
        "fit_positions": "scan indices (row, col) of the taken points with counts",
        "interpolation": interpolation,
        "target_px": list(target),
        "dtype": dtype,
        "residual_rms_px": rms,
        "residual_max_px": worst,
        "shift_max_px": float(shifts.max()),
        "points_corrected": int(ok.sum()),
        "points_taken_without_counts": empty,
        "plane": plane,
        "source_archive": str(archive),
        "source_run_id": manifest.get("run_id") or archive.parent.name,
        "source_cube": CUBE_DATA,
        "notes": notes,
        "corrected_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "by": "nimbus.processing.descan.correct_descan",
    }
    try:
        from importlib.metadata import version

        record["nimbus_version"] = version("nimbus")
    except Exception:  # noqa: BLE001 - provenance, not a requirement
        pass

    def finish(beam_after: np.ndarray) -> dict[str, Any]:
        before, after = _spread(beam_before[ok]), _spread(beam_after[ok])
        if not all(np.isfinite(after)):
            verdict = "not checked"
        elif all(np.isfinite(before)) and max(before) <= CHECK_TOLERANCE_PX:
            verdict = "nothing to remove"
        elif max(after) <= CHECK_TOLERANCE_PX:
            verdict = "removed"
        else:
            verdict = "NOT removed"
        check = {"by": "nimbus beam_positions (the brightest spot), raw and corrected",
                 "independent": method != "brightest",
                 "spread_percentiles": list(CHECK_PERCENTILES),
                 "before_px": before, "after_px": after,
                 "tolerance_px": CHECK_TOLERANCE_PX, "verdict": verdict}
        record["check"] = check
        return check

    # --- write ---------------------------------------------------------------
    beam_after = np.full((rows, cols, 2), np.nan)
    if output == "new":
        record["source_sha256"] = _sha256(archive)
        tmp = target_file.with_name(target_file.name + ".partial")
        if tmp.exists():
            tmp.unlink()
        try:
            with h5py.File(archive, "r") as src, h5py.File(tmp, "w") as dst:
                _copy_except(src, dst, skip=CUBE_DATA)
                out = _create_cube(dst, CUBE_DATA, src[CUBE_DATA], dtype)
                _shift_into(src[CUBE_DATA], out, fitted, ok, target, Dataset, Model,
                            device, interpolation, dtype, block_bytes, progress,
                            beam_after, beam_window_px)
                check = finish(beam_after)
                _write_record(dst[CUBE_GROUP], record, measured, fitted, beam_before,
                              beam_after)
                dst[CUBE_DATA].attrs["long_name"] = "diffracted intensity, descan corrected"
            os.replace(tmp, target_file)
        finally:
            if tmp.exists():
                tmp.unlink()
        written, dataset = target_file, CUBE_DATA
    else:
        dataset = f"{APPENDED_GROUP}/image_4d/real"
        with h5py.File(archive, "r+") as h:
            if APPENDED_GROUP in h:
                del h[APPENDED_GROUP]
            raw_data = h[f"{CUBE_GROUP}/image_4d"]
            group = h.create_group(APPENDED_GROUP)
            for key, value in h[CUBE_GROUP].attrs.items():
                group.attrs[key] = value
            data = group.create_group("image_4d")
            for key, value in raw_data.attrs.items():
                data.attrs[key] = value
            for name, item in raw_data.items():
                if name != "real" and isinstance(item, h5py.Dataset):
                    h.copy(item, data, name=name)
            try:
                out = _create_cube(h, dataset, h[CUBE_DATA], dtype)
                out.attrs["long_name"] = "diffracted intensity, descan corrected"
                _shift_into(h[CUBE_DATA], out, fitted, ok, target, Dataset, Model,
                            device, interpolation, dtype, block_bytes, progress,
                            beam_after, beam_window_px)
                check = finish(beam_after)
                _write_record(group, record, measured, fitted, beam_before, beam_after)
            except BaseException:
                del h[APPENDED_GROUP]
                raise
        written = archive

    return DescanResult(
        archive=archive, output=written, dataset=dataset, mode=output, fit=fit,
        target_px=target, origin_measured_px=measured, origin_fitted_px=fitted,
        residual_rms_px=rms, residual_max_px=worst, shift_max_px=float(shifts.max()),
        plane=plane, points=int(ok.sum()), method=method, check=check, record=record)


def _create_cube(h, path: str, raw, dtype: str):
    """An empty corrected cube shaped and chunked like the raw one."""
    chunks = raw.chunks or (1, 1) + tuple(raw.shape[2:])
    return h.create_dataset(path, shape=raw.shape, dtype=np.dtype(dtype), chunks=chunks,
                            compression=raw.compression, compression_opts=raw.compression_opts,
                            fillvalue=0)


def _shift_into(raw, out, fitted, ok, target, Dataset, Model, device, interpolation,
                dtype, block_bytes, progress, beam_after=None,
                beam_window_px: int = BEAM_WINDOW_PX) -> None:
    """Each taken pattern resampled by quantEM so its fitted origin sits at ``target``."""
    rows, cols, height, width = raw.shape
    blocks = list(_blocks(rows, cols, height * width * 4, block_bytes))
    limit = np.iinfo(np.uint16).max
    for i, (r, c0, c1) in enumerate(blocks):
        take = ok[r, c0:c1]
        if not take.any():
            continue
        block = np.asarray(raw[r, c0:c1], dtype=np.float32)
        origins = np.where(take[:, None], fitted[r, c0:c1], np.asarray(target))
        with _quiet_torch():
            model = Model.from_dataset(Dataset.from_array(block), device=device)
            model.origin_fitted = origins.astype(np.float32)
            model.shift_origin_to(target, mode=interpolation)
        shifted = model.shifted_tensor.detach().cpu().numpy()
        shifted[~take] = 0
        if beam_after is not None:
            beams = beam_positions(shifted, beam_window_px)
            beams[~take] = np.nan
            beam_after[r, c0:c1] = beams
        if dtype == "uint16":
            shifted = np.clip(np.rint(shifted), 0, limit).astype(np.uint16)
        out[r, c0:c1] = shifted
        if progress is not None:
            progress("correct", i + 1, len(blocks))


def _write_record(group, record: dict[str, Any], measured, fitted, beam_before=None,
                  beam_after=None) -> None:
    """The correction's record, an ``NXprocess`` beside the cube it describes."""
    if "descan_correction" in group:
        del group["descan_correction"]
    proc = group.create_group("descan_correction")
    proc.attrs["NX_class"] = "NXprocess"
    text = h5_str()
    proc.create_dataset("program", data=record["program"]["name"], dtype=text)
    if record["program"].get("version"):
        proc.create_dataset("version", data=str(record["program"]["version"]), dtype=text)
    proc.create_dataset("date", data=record["corrected_utc"], dtype=text)
    # NXprocess documents program, version and date only; the rest sits in an
    # NXcollection, as the run's own ``acquisition`` does.
    details = proc.create_group("details")
    details.attrs["NX_class"] = "NXcollection"
    details.create_dataset("record", data=json.dumps(record, indent=1, default=str), dtype=text)
    details.create_dataset("origin_measured_px", data=measured)
    details.create_dataset("origin_fitted_px", data=fitted)
    details.create_dataset("target_px", data=np.asarray(record["target_px"], float))
    if beam_before is not None:
        details.create_dataset("beam_before_px", data=beam_before)
    if beam_after is not None:
        details.create_dataset("beam_after_px", data=beam_after)


def h5_str():
    import h5py

    return h5py.string_dtype("utf-8")


def _copy_except(src, dst, skip: str) -> None:
    """Everything in ``src`` into ``dst``, attributes and links too, but ``skip``."""
    import h5py

    for key, value in src.attrs.items():
        dst.attrs[key] = value

    def walk(s, d, prefix: str) -> None:
        for name in s:
            path = f"{prefix}/{name}" if prefix else name
            link = s.get(name, getlink=True)
            if isinstance(link, h5py.SoftLink):
                d[name] = h5py.SoftLink(link.path)
                continue
            if isinstance(link, h5py.ExternalLink):
                d[name] = h5py.ExternalLink(link.filename, link.path)
                continue
            item = s[name]
            if path == skip:
                continue
            if isinstance(item, h5py.Group):
                if skip.startswith(path + "/"):
                    g = d.create_group(name)
                    for key, value in item.attrs.items():
                        g.attrs[key] = value
                    walk(item, g, path)
                else:
                    s.copy(item, d, name=name)
            else:
                s.copy(item, d, name=name)

    walk(src, dst, "")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()
