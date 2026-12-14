"""Check the stalled (and stale) points of a 4D-STEM run against the rest of the scan.

    nimbus check-points <run dir or acquisition.nxs>
    nimbus check-points <run dir> --threshold 5 --json

Written 2026-11-30, after a ~30 s ``camera.snapshot`` stall recurred in three
of four 10x10 LUT runs on the F200 and returned a frame nothing had checked.
For each stalled point it says whether the pattern is:

- **stale**: byte-identical to another point's pattern;
- **empty**: under a tenth of its neighbours' total counts;
- **unlike its neighbours**: its correlation with the mean of its taken
  4-neighbours sits more than 5 robust sigma below the scan's normal points
  (not below their 5th percentile, which by definition one normal point in
  twenty fails: two stalled points on 2026-11-30 were flagged that way);
- **off the survey**: its virtual dark field departs from the survey's HAADF
  at that point by more than 5 robust sigma of the scan's fit;

or consistent with its neighbours and the survey. A consistent pattern is
not proof of a fresh frame: a stall in a uniform region cannot be told from
a good point this way. Any byte-identical pair anywhere in the scan is
reported too.

A path that holds no 4D-STEM cube (a survey-only or aborted run) is skipped
with a note, so ``nimbus check-points run-*`` covers a whole sample folder.

Stalls come from the archive's ``camera_stalled`` (runs from 2026-11-30 on),
else its ``seconds_camera``, else ``seconds_server``: the per-point server
time, which is all an older archive has, and which a stall dominates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from .plot_4d import CUBE, _archive

#: Each pattern is block-averaged to at most this many pixels a side for the
#: neighbour comparison: enough for the disc and the Bragg spots, small enough
#: to hold a 64x64 scan's worth.
_SMALL = 64

#: Robust sigma (1.4826 MAD) beyond which a point's vDF is "off the survey".
#: Not 3: on a 4x4 mock scan a fresh point reached 3.2 against a 14-point fit.
_VDF_SIGMA = 5.0

#: Robust sigma below the normal points' median r beyond which a stalled point
#: is "unlike its neighbours". The same 5 as the vDF.
_R_SIGMA = 5.0


class NoCube(ValueError):
    """The path holds no 4D-STEM cube: skipped, not an error."""


def _robust_z(values: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """(values - median) / (1.4826 MAD) of ``ref``; NaN where the spread is zero."""
    med = float(np.median(ref))
    sigma = 1.4826 * float(np.median(np.abs(ref - med)))
    if not sigma > 0:
        return np.full(np.shape(values), np.nan)
    return (np.asarray(values, float) - med) / sigma


def _small(frame: np.ndarray) -> np.ndarray:
    f = np.asarray(frame, dtype=np.float64)
    step = max(1, max(f.shape) // _SMALL)
    h, w = (f.shape[0] // step) * step, (f.shape[1] // step) * step
    f = f[:h, :w].reshape(h // step, step, w // step, step).mean(axis=(1, 3))
    return np.log1p(np.clip(f, 0, None))


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.ravel() - a.mean(), b.ravel() - b.mean()
    den = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / den) if den > 0 else float("nan")


def _text(acq, name):
    raw = acq[name][()] if name in acq else acq.attrs.get(f"_field_{name}")
    if raw is None:
        return None
    if isinstance(raw, np.ndarray):
        raw = raw.item()
    return raw.decode() if isinstance(raw, bytes) else str(raw)


def point_report(path: str | Path, threshold_s: float | None = None) -> dict[str, Any]:
    """Every stalled point with its checks, plus byte-identical patterns anywhere."""
    import h5py

    from ..experiments.lut_4dstem.lut_4dstem import camera_stall_threshold_s
    from ..experiments.pointwise_4dstem.pointwise_4dstem import scan_order

    path = _archive(path)
    with h5py.File(path, "r") as h:
        if f"{CUBE}/image_4d/real" not in h:
            raise NoCube(f"{path} holds no 4D-STEM cube at {CUBE}")
        cube = h[f"{CUBE}/image_4d/real"]
        acq = h[f"{CUBE}/acquisition"]
        rows, cols = cube.shape[:2]

        def arr(name):
            return np.asarray(acq[name][()]) if name in acq else None

        done = arr("points_done")
        done = np.ones((rows, cols), bool) if done is None else done.astype(bool)
        params = json.loads(_text(acq, "run_parameters") or "{}")
        geometry = json.loads(_text(acq, "pattern_geometry") or "{}")
        exposure = geometry.get("exposure_s") or params.get("ed_exposure_s")
        threshold = float(threshold_s) if threshold_s is not None else \
            camera_stall_threshold_s(exposure)

        stalled_flag, source = arr("camera_stalled"), "camera_stalled"
        seconds = arr("seconds_camera")
        if seconds is not None:
            seconds_source = "seconds_camera"
        else:
            seconds, seconds_source = arr("seconds_server"), "seconds_server"
        if stalled_flag is None or threshold_s is not None:
            if seconds is None:
                raise ValueError(f"{path} has no per-point timing (seconds_camera or "
                                 "seconds_server): it predates 2026-11-27")
            stalled_flag = np.nan_to_num(seconds, nan=0.0) >= threshold
            source = f"{seconds_source} >= {threshold:.1f} s"
        stalled = np.asarray(stalled_flag, dtype=bool) & done

        small = np.zeros((rows, cols), dtype=object)
        totals = np.full((rows, cols), np.nan)
        hashes: dict[str, list[tuple[int, int]]] = {}
        for r in range(rows):
            for c in range(cols):
                if not done[r, c]:
                    continue
                frame = np.asarray(cube[r, c])
                small[r, c] = _small(frame)
                totals[r, c] = float(frame.sum(dtype=np.float64))
                key = hashlib.blake2b(frame.tobytes(), digest_size=16).hexdigest()
                hashes.setdefault(key, []).append((r, c))

        vdf, survey = arr("virtual_dark_field"), arr("reference_survey")
        grid_r, grid_c = arr("grid_rows_px"), arr("grid_cols_px")

    def neighbours(r, c):
        return [(r + dr, c + dc) for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                if 0 <= r + dr < rows and 0 <= c + dc < cols and done[r + dr, c + dc]
                and not stalled[r + dr, c + dc]]

    r_nb = np.full((rows, cols), np.nan)
    for r in range(rows):
        for c in range(cols):
            nb = neighbours(r, c)
            if done[r, c] and nb:
                r_nb[r, c] = _corr(small[r, c], np.mean([small[p] for p in nb], axis=0))
    normal = done & ~stalled & np.isfinite(r_nb)
    r_ref = r_nb[normal]
    r_z = _robust_z(r_nb, r_ref) if r_ref.size >= 4 else np.full((rows, cols), np.nan)

    resid_z = np.full((rows, cols), np.nan)
    if vdf is not None and survey is not None and grid_r is not None and grid_c is not None:
        sr = np.clip(np.rint(grid_r).astype(int), 0, survey.shape[0] - 1)
        sc = np.clip(np.rint(grid_c).astype(int), 0, survey.shape[1] - 1)
        haadf = np.asarray(survey, dtype=float)[np.ix_(sr, sc)]
        fit = done & ~stalled
        if fit.sum() >= 4 and np.std(haadf[fit]) > 0:
            slope, icept = np.polyfit(haadf[fit], np.asarray(vdf, float)[fit], 1)
            resid = np.asarray(vdf, float) - (slope * haadf + icept)
            sigma = 1.4826 * float(np.median(np.abs(resid[fit] - np.median(resid[fit]))))
            if sigma > 0:
                resid_z = resid / sigma

    identical = [sorted(v) for v in hashes.values() if len(v) > 1]
    same_as = {p: [q for q in group if q != p] for group in identical for p in group}
    order = scan_order((rows, cols), params.get("order", "serpentine"))
    index_of = {p: i for i, p in enumerate(order)}

    points = []
    for r, c in zip(*np.nonzero(stalled)):
        p = (int(r), int(c))
        nb = neighbours(*p)
        nb_total = float(np.median([totals[q] for q in nb])) if nb else float("nan")
        found = []
        if p in same_as:
            found.append("stale: identical to " + ", ".join(map(str, same_as[p])))
        if np.isfinite(nb_total) and totals[p] < 0.1 * nb_total:
            found.append("empty")
        if np.isfinite(r_z[p]) and r_z[p] < -_R_SIGMA:
            found.append("unlike its neighbours")
        if np.isfinite(resid_z[p]) and abs(resid_z[p]) > _VDF_SIGMA:
            found.append("off the survey")
        points.append({
            "point": list(p), "scan_index": index_of.get(p),
            "seconds": None if seconds is None else float(seconds[p]),
            "total_vs_neighbours": float(totals[p] / nb_total) if nb_total else None,
            "r_neighbours": float(r_nb[p]), "r_neighbours_sigma": float(r_z[p]),
            "r_neighbours_percentile": (float(100.0 * np.mean(r_ref < r_nb[p]))
                                        if r_ref.size and np.isfinite(r_nb[p]) else None),
            "vdf_residual_sigma": float(resid_z[p]),
            "verdict": "; ".join(found) or "consistent with its neighbours and the survey",
        })
    return {
        "path": str(path), "scan_shape": [rows, cols], "points_taken": int(done.sum()),
        "stall_source": source, "threshold_s": threshold, "stalled": points,
        "r_neighbours_median": float(np.median(r_ref)) if r_ref.size else None,
        "r_neighbours_p5": float(np.percentile(r_ref, 5)) if r_ref.size else None,
        "identical_patterns": [[list(p) for p in g] for g in identical],
    }


def format_report(rep: dict[str, Any]) -> str:
    if "skipped" in rep:
        return f"{rep['path']}: skipped, {rep['skipped']}"
    lines = [f"{rep['path']}: {rep['points_taken']} of "
             f"{rep['scan_shape'][0] * rep['scan_shape'][1]} points taken; stalls from "
             f"{rep['stall_source']}"]
    if rep["r_neighbours_median"] is not None:
        lines.append(f"  normal points: r with neighbours median "
                     f"{rep['r_neighbours_median']:.3f}, 5th percentile "
                     f"{rep['r_neighbours_p5']:.3f}")
    if not rep["stalled"]:
        lines.append("  no stalled points")
    for p in rep["stalled"]:
        secs = "-" if p["seconds"] is None else f"{p['seconds']:.1f} s"
        ratio = "-" if p["total_vs_neighbours"] is None else f"{p['total_vs_neighbours']:.2f}"
        lines.append(f"  point {tuple(p['point'])} (scan index {p['scan_index']}): {secs}; "
                     f"counts x{ratio} of neighbours, r {p['r_neighbours']:.3f} "
                     f"({_rank(p)}), vDF "
                     f"{p['vdf_residual_sigma']:+.1f} sigma -> {p['verdict']}")
    for group in rep["identical_patterns"]:
        lines.append("  byte-identical patterns: " + ", ".join(str(tuple(p)) for p in group))
    return "\n".join(lines)


def _rank(p: dict[str, Any]) -> str:
    z, pct = p.get("r_neighbours_sigma"), p.get("r_neighbours_percentile")
    if z is None or not np.isfinite(z):
        return "no spread to compare"
    rank = "" if pct is None else f", above {pct:.0f}% of normal points"
    return f"{z:+.1f} sigma{rank}"


def _report_or_skip(path: str, threshold_s: float | None) -> dict[str, Any]:
    try:
        return point_report(path, threshold_s)
    except (NoCube, FileNotFoundError) as exc:
        reason = "no 4D-STEM cube" if isinstance(exc, NoCube) else "no acquisition.nxs"
        return {"path": str(path), "skipped": reason}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="nimbus check-points", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", nargs="+", help="run directory or acquisition.nxs")
    parser.add_argument("--threshold", type=float, default=None,
                        help="seconds per point counted as a stall (default: ten "
                             "exposures, at least 5 s; overrides camera_stalled)")
    parser.add_argument("--json", action="store_true", help="print JSON")
    args = parser.parse_args(argv)
    reports = [_report_or_skip(p, args.threshold) for p in args.path]
    if args.json:
        print(json.dumps(reports if len(reports) > 1 else reports[0], indent=2))
    else:
        print("\n\n".join(format_report(r) for r in reports))
    return 0 if any("skipped" not in r for r in reports) else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
