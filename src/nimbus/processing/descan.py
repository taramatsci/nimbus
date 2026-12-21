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

The cube is processed in blocks, so a run larger than memory works; the fit
uses the taken points only, and an untaken point stays empty.

Two things quantEM's correction does that a reader should know, recorded in
every output: the resampling **wraps around** the frame edges (a pattern
shifted by 30 px brings 30 px of the opposite edge in), and the centre of
mass includes any uniform background, which pulls each measured origin toward
the frame centre and so under-measures the slope.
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
    record: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        lines = [f"descan corrected ({self.fit} fit, {self.points} patterns) -> {self.output}"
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
    fit: str = "plane",
    target_px: tuple[float, float] | None = None,
    interpolation: str = "bilinear",
    dtype: str = "float32",
    out_path: str | Path | None = None,
    overwrite: bool = False,
    max_residual_px: float | None = None,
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

    ``fit``: quantEM's ``"plane"`` (default), ``"parabola"``, ``"bezier_two"``
    or ``"constant"``. ``target_px``: the ``(row, col)`` every fitted origin is
    moved to; by default the mean fitted origin, so the shifts are as small as
    they can be. ``interpolation``: quantEM's resampling (``"bilinear"``,
    ``"nearest"``, ``"bicubic"``). ``dtype``: ``"float32"`` (default; resampled
    counts are not integers) or ``"uint16"`` (rounded and clipped, half the
    size). ``max_residual_px``: refuse, writing nothing, when any measured
    origin is further than this from the fit.
    """
    import h5py

    if output not in ("new", "append"):
        raise ValueError(f"output must be 'new' or 'append', got {output!r}")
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

    Dataset, Model, fit_origin = _quantem()
    import torch

    # --- read, and measure the centre of mass per pattern ---------------------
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
        frame_bytes = height * width * 4
        blocks = list(_blocks(rows, cols, frame_bytes, block_bytes))
        for i, (r, c0, c1) in enumerate(blocks):
            take = done[r, c0:c1]
            if not take.any():
                continue
            block = np.asarray(cube[r, c0:c1], dtype=np.float32)
            sums = block.reshape(block.shape[0], -1).sum(axis=1)
            model = Model.from_dataset(Dataset.from_array(block), device=device)
            model.calculate_origin()
            com = model.origin_measured.detach().cpu().numpy().astype(float)
            com[~take | ~(sums > 0)] = np.nan
            measured[r, c0:c1] = com
            if progress is not None:
                progress("measure", i + 1, len(blocks))

    ok = np.isfinite(measured).all(axis=-1)
    empty = int((done & ~ok).sum())
    if ok.sum() < 3:
        raise DescanError(f"only {int(ok.sum())} pattern(s) with counts: too few to fit")

    # --- fit over the scan (quantEM) -----------------------------------------
    rr, cc = np.nonzero(ok)
    positions = torch.tensor(np.stack([rr, cc], axis=1), dtype=torch.float)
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
            f"{float(max_residual_px):g} px, rms {rms:.2f} px): the patterns' centre of mass "
            "follows more than the descan here. Nothing was written.")
    target = (tuple(float(v) for v in np.mean(fitted_ok, axis=0)) if target_px is None
              else (float(target_px[0]), float(target_px[1])))
    shifts = np.linalg.norm(fitted_ok - np.asarray(target), axis=1)
    steps = (_step_nm(axis_rows), _step_nm(axis_cols))
    plane = _plane(fitted, ok, steps) if fit == "plane" else None

    record = {
        "program": quantem_provenance(),
        "method": "CenterOfMassOriginModel: calculate_origin, fit_origin_from_measured, "
                  "shift_origin_to",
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
        "notes": [WRAP_NOTE, BACKGROUND_NOTE],
        "corrected_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "by": "nimbus.processing.descan.correct_descan",
    }
    try:
        from importlib.metadata import version

        record["nimbus_version"] = version("nimbus")
    except Exception:  # noqa: BLE001 - provenance, not a requirement
        pass

    # --- write ---------------------------------------------------------------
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
                            device, interpolation, dtype, block_bytes, progress)
                _write_record(dst[CUBE_GROUP], record, measured, fitted)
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
                            device, interpolation, dtype, block_bytes, progress)
                _write_record(group, record, measured, fitted)
            except BaseException:
                del h[APPENDED_GROUP]
                raise
        written = archive

    return DescanResult(
        archive=archive, output=written, dataset=dataset, mode=output, fit=fit,
        target_px=target, origin_measured_px=measured, origin_fitted_px=fitted,
        residual_rms_px=rms, residual_max_px=worst, shift_max_px=float(shifts.max()),
        plane=plane, points=int(ok.sum()), record=record)


def _create_cube(h, path: str, raw, dtype: str):
    """An empty corrected cube shaped and chunked like the raw one."""
    chunks = raw.chunks or (1, 1) + tuple(raw.shape[2:])
    return h.create_dataset(path, shape=raw.shape, dtype=np.dtype(dtype), chunks=chunks,
                            compression=raw.compression, compression_opts=raw.compression_opts,
                            fillvalue=0)


def _shift_into(raw, out, fitted, ok, target, Dataset, Model, device, interpolation,
                dtype, block_bytes, progress) -> None:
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
        model = Model.from_dataset(Dataset.from_array(block), device=device)
        model.origin_fitted = origins.astype(np.float32)
        model.shift_origin_to(target, mode=interpolation)
        shifted = model.shifted_tensor.detach().cpu().numpy()
        shifted[~take] = 0
        if dtype == "uint16":
            shifted = np.clip(np.rint(shifted), 0, limit).astype(np.uint16)
        out[r, c0:c1] = shifted
        if progress is not None:
            progress("correct", i + 1, len(blocks))


def _write_record(group, record: dict[str, Any], measured, fitted) -> None:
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
