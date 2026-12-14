"""Average diffraction pattern of a 4D-STEM archive, with the survey and virtual images.

    nimbus plot-4d <run dir or acquisition.nxs>
    nimbus plot-4d <run dir> --vmax-percentile 99 --mask-centre 60
    nimbus plot-4d <run dir> --linear --no-show
    nimbus plot-4d <run dir> --d-rings 2.355,2.039     # Au 111, 200 on nm^-1 axes
    nimbus plot-4d <run dir> --camera-length 120mm --camera TVCAM_B \\
        --binning 1x1 --illumination STEM                # a scan from before 2026-11-22

Reads the cube pattern by pattern (a 10x10 scan of 2048^2 frames is ~840 MB,
so it is never loaded whole), averages only the points that were taken, and
plots: the average pattern (log scale by default, the colour scale capped at a
percentile so the transmitted disc does not swallow the Bragg discs), the
survey with the scan points, and the virtual bright- and dark-field maps
stored with the cube. Saves ``average_pattern.png`` and ``.npy`` (the raw,
unmasked average) beside the archive.

Written at the microscope on 2026-11-20 for the first LUT 4D-STEM run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

#: Where ``DatacubeWriter`` puts the cube (event 0).
CUBE = "entry/measurement/event_00000/diffraction_4d"

#: The CM lens setting of the event the cube sits in, as the archive records it
#: for every lens. Read for scans from before 2.2.1, whose ``pattern_geometry``
#: does not carry the CM the calibration key now needs.
LENS_CM = "entry/measurement/event_00000/instrument/ebeam_column/lens_cm/power_setting"


def _archive(path: str | Path) -> Path:
    path = Path(path)
    if path.is_dir():
        path = path / "acquisition.nxs"
    if not path.exists():
        raise FileNotFoundError(f"no archive at {path}")
    return path


def average_pattern(path: str | Path) -> dict[str, Any]:
    """The mean of the taken patterns, plus what the plot shows beside it."""
    import h5py

    path = _archive(path)
    with h5py.File(path, "r") as h:
        if f"{CUBE}/image_4d/real" not in h:
            raise ValueError(f"{path} holds no 4D-STEM cube at {CUBE}")
        cube = h[f"{CUBE}/image_4d/real"]
        acq = h[f"{CUBE}/acquisition"]
        rows, cols = cube.shape[:2]
        done = (np.asarray(acq["points_done"][()], dtype=bool) if "points_done" in acq
                else np.ones((rows, cols), bool))
        total = np.zeros(cube.shape[2:], dtype=np.float64)
        peak = np.zeros(cube.shape[2:], dtype=np.float64)
        n = 0
        for r in range(rows):
            for c in range(cols):
                if done[r, c]:
                    frame = cube[r, c]
                    total += frame
                    np.maximum(peak, frame, out=peak)
                    n += 1

        def get(name):
            return acq[name][()] if name in acq else None

        out = {
            "path": path, "mean": total / max(n, 1), "max": peak, "n": n,
            "scan_shape": (rows, cols),
            "frame_shape": tuple(cube.shape[2:]), "dtype": str(cube.dtype), "done": done,
            "survey": get("reference_survey"), "rows_px": get("grid_rows_px"),
            "cols_px": get("grid_cols_px"), "vbf": get("virtual_bright_field"),
            "vdf": get("virtual_dark_field"), "hold": None, "params": None,
            "geometry": None, "bf_disc": get("bright_field_disc_px"),
            "archived_scale": None,
            "lens_cm": int(h[LENS_CM][()]) if LENS_CM in h else None,
        }
        # A cube written with a calibration carries it in its detector axes.
        axis = h.get(f"{CUBE}/image_4d/axis_j")
        if axis is not None and axis.shape[0] > 1:
            unit = axis.attrs.get("units")
            unit = unit.decode() if isinstance(unit, bytes) else unit
            if unit == "1/nm":
                out["archived_scale"] = float(axis[1] - axis[0])
        if "hold_correlation" in acq:
            out["hold"] = float(acq["hold_correlation"][()])
        for key in ("run_parameters", "pattern_geometry"):
            raw = acq[key][()] if key in acq else acq.attrs.get(f"_field_{key}")
            if raw is None:
                continue
            try:
                out["params" if key == "run_parameters" else "geometry"] = json.loads(
                    raw.decode() if isinstance(raw, bytes) else str(raw))
            except ValueError:
                pass
    return out


def display_range(mean: np.ndarray, *, vmax_percentile: float = 99.5,
                  mask_centre: float = 0.0) -> tuple[np.ndarray, float, float]:
    """The image to show and its colour limits: centre masked, top capped."""
    shown = np.asarray(mean, dtype=float).copy()
    if mask_centre > 0:
        cy, cx = np.unravel_index(np.argmax(shown), shown.shape)
        yy, xx = np.mgrid[0:shown.shape[0], 0:shown.shape[1]]
        shown[np.hypot(yy - cy, xx - cx) <= mask_centre] = np.nan
    vmax = float(np.nanpercentile(shown, vmax_percentile))
    vmin = max(float(np.nanpercentile(shown, 1)), 1e-3)
    return shown, vmin, max(vmax, vmin * 1.001)


def resolve_scale(d: dict[str, Any], *, scale: float | None = None,
                  camera_length: str | None = None, camera: str | None = None,
                  binning: str | None = None, illumination: str | None = None,
                  cm: str | None = None) -> tuple[float | None, str]:
    """``(nm^-1 per pixel or None, where it came from / why it is absent)``.

    In order: given on the command line; the cube's own reciprocal axes; the
    lab's calibration file, looked up with the archive's ``pattern_geometry``
    (anything missing from it given as an option) by the same key a live
    pattern uses -- so a calibration measured after the scan applies to it.
    Never derived from the nominal camera length.
    """
    if scale:
        return float(scale), "given on the command line"
    if d.get("archived_scale"):
        return d["archived_scale"], "the archive's reciprocal axes"

    from ..metadata.ed_calibration import (
        cm_key,
        lookup,
        parse_camera_length_mm,
        parse_cm,
        parse_illumination,
    )
    from .ed_calibration import _parse_binning

    g = d.get("geometry") or {}
    cm_value = archived_cm(d)
    if cm is not None:
        given = parse_cm(cm)
        if cm_value is not None and cm_value != given:
            raise ValueError(f"the archive says CM {cm_key(cm_value)} but --cm is "
                             f"{cm_key(given)}; drop --cm or check the run")
        cm_value = given
    length_m = (parse_camera_length_mm(camera_length) / 1000.0 if camera_length
                else g.get("camera_length_m"))
    name = camera or g.get("camera_name")
    if binning is not None:
        bins = _parse_binning(binning)
    else:
        bins = tuple(g["binning"]) if g.get("binning") else None
    lit = parse_illumination(illumination) if illumination else (g.get("illumination")
                                                                 or "unknown")
    if not name or not length_m:
        return None, ("no reciprocal scale: the archive does not record its camera and "
                      "camera length (scans before 2026-11-22); give --camera and "
                      "--camera-length, or --scale")
    found, _ = lookup(name, length_m, binning=bins, illumination=lit, cm=cm_value,
                      warn=False)
    b = "x".join(map(str, bins)) if bins else "unknown"
    where = (f"{name}, {round(length_m * 1000)} mm, binning {b}, illumination {lit}, "
             f"CM {cm_key(cm_value)}")
    if cm_value is None:
        return None, (f"no reciprocal scale: the archive does not record the CM ({where}); "
                      "give --cm as the FLC dialogue showed it, e.g. 8000")
    if found is None:
        return None, f"no reciprocal scale: no calibration on file for {where}"
    return float(found), f"calibration file, applied at read ({where})"


def archived_cm(d: dict[str, Any]) -> int | None:
    """The CM the patterns were taken at: the pattern geometry's (2.2.1), else the event's lens."""
    g = d.get("geometry") or {}
    if g.get("cm_dac") is not None:
        return int(g["cm_dac"])
    return None if d.get("lens_cm") is None else int(d["lens_cm"])


def plot(d: dict[str, Any], *, linear: bool = False, vmax_percentile: float = 99.5,
         mask_centre: float = 0.0, out: str | Path | None = None, show: bool = True,
         scale: float | None = None, scale_source: str = "",
         d_rings_angstrom: tuple[float, ...] = ()) -> Path:
    try:
        import matplotlib
    except ImportError as exc:
        raise SystemExit("nimbus plot-4d needs matplotlib: pip install 'nimbus[plot]' "
                         f"(or conda install matplotlib) -- {exc}") from exc

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    fig, axes = plt.subplots(2, 2, figsize=(11, 10))
    ax = axes[0, 0]
    shown, vmin, vmax = display_range(d["mean"], vmax_percentile=vmax_percentile,
                                      mask_centre=mask_centre)
    extent = None
    if scale:
        # Spatial frequency about the direct beam (the first pattern's disc).
        rows, cols = shown.shape
        disc = d.get("bf_disc")
        cx, cy = ((float(disc[0]), float(disc[1])) if disc is not None and len(disc) >= 2
                  else ((cols - 1) / 2, (rows - 1) / 2))
        extent = [(-0.5 - cx) * scale, (cols - 0.5 - cx) * scale,
                  (rows - 0.5 - cy) * scale, (-0.5 - cy) * scale]
    norm = None if linear else LogNorm(vmin=vmin, vmax=vmax)
    im = ax.imshow(shown, cmap="inferno", norm=norm, extent=extent,
                   **({"vmin": vmin, "vmax": vmax} if linear else {}))
    if scale:
        ax.set_xlabel("k (nm$^{-1}$)")
        ax.set_ylabel("k (nm$^{-1}$)")
        t = np.linspace(0, 2 * np.pi, 360)
        for d_a in d_rings_angstrom:
            k = 10.0 / float(d_a)
            ax.plot(k * np.cos(t), k * np.sin(t), lw=0.7, color="cyan")
            ax.text(k * 0.71, -k * 0.71, f"{d_a:g} Å", color="cyan", fontsize=8)
    ax.set_title(f"average of {d['n']} patterns ({'linear' if linear else 'log'}, "
                 f"capped at {vmax_percentile:g} %)"
                 + (f"\n{scale:.5g} nm$^{{-1}}$/px: {scale_source}" if scale else
                    "\npixel axes (no reciprocal calibration)"), fontsize=9)
    fig.colorbar(im, ax=ax, shrink=0.8, label="counts / pattern")

    ax = axes[0, 1]
    if d["survey"] is not None:
        ax.imshow(d["survey"], cmap="gray")
        if d["rows_px"] is not None and d["cols_px"] is not None:
            rr, cc = np.meshgrid(d["rows_px"], d["cols_px"], indexing="ij")
            ax.scatter(cc[d["done"]], rr[d["done"]], s=10, c="cyan", label="taken")
            if (~d["done"]).any():
                ax.scatter(cc[~d["done"]], rr[~d["done"]], s=10, c="red", label="not taken")
            ax.legend(loc="lower right", fontsize=8)
        ax.set_title("survey and scan points")
    else:
        ax.set_title("no survey stored")

    for ax, key, title in ((axes[1, 0], "vbf", "virtual bright field"),
                           (axes[1, 1], "vdf", "virtual dark field")):
        if d[key] is not None:
            im = ax.imshow(np.where(d["done"], d[key], np.nan), cmap="viridis")
            fig.colorbar(im, ax=ax, shrink=0.8)
        ax.set_title(title)

    hold = d.get("hold")
    fig.suptitle(d["path"].parent.name + (f" — hold correlation {hold:.2f}"
                                          if hold is not None and np.isfinite(hold) else ""))
    fig.tight_layout()
    target = Path(out) if out else d["path"].with_name("average_pattern.png")
    fig.savefig(target, dpi=150)
    np.save(target.with_suffix(".npy"), d["mean"])
    if show:
        plt.show()
    plt.close(fig)
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="nimbus plot-4d", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", help="run directory or acquisition.nxs")
    parser.add_argument("--linear", action="store_true", help="linear intensity scale")
    parser.add_argument("--vmax-percentile", type=float, default=99.5,
                        help="cap the colour scale at this percentile (centre saturates)")
    parser.add_argument("--mask-centre", type=float, default=0.0,
                        help="blank a disc of this radius (px) around the brightest spot")
    parser.add_argument("--out", default=None, help="PNG path (default: beside the archive)")
    parser.add_argument("--no-show", action="store_true", help="save only, open no window")
    cal = parser.add_argument_group(
        "reciprocal axes", "the scale comes from the archive, else the calibration file "
        "via the archive's pattern geometry; these fill in what an older archive lacks")
    cal.add_argument("--scale", type=float, default=None, help="nm^-1 per pixel, used as given")
    cal.add_argument("--camera-length", default=None, help="e.g. 120mm")
    cal.add_argument("--camera", default=None, help="e.g. TVCAM_B")
    cal.add_argument("--binning", default=None, help="WxH, e.g. 1x1")
    cal.add_argument("--illumination", default=None, help="STEM or TEM/<probe mode>")
    cal.add_argument("--cm", default=None, metavar="HEX",
                     help="the CM the scan was taken at, hexadecimal (8000 = 0x8000), "
                          "when the archive does not record it")
    cal.add_argument("--d-rings", default="", metavar="D1,D2,...",
                     help="draw rings at these d-spacings, angstrom (e.g. Au 2.355,2.039)")
    args = parser.parse_args(argv)

    d = average_pattern(args.path)
    print(f"{d['path']}: {d['n']} of {d['done'].size} patterns averaged, frame "
          f"{d['frame_shape']} {d['dtype']}; mean max {d['mean'].max():.1f}")
    try:
        scale, source = resolve_scale(d, scale=args.scale, camera_length=args.camera_length,
                                      camera=args.camera, binning=args.binning,
                                      illumination=args.illumination, cm=args.cm)
        rings = tuple(float(v) for v in args.d_rings.split(",") if v.strip())
    except ValueError as exc:
        print(f"refused: {exc}")
        return 2
    print(f"reciprocal scale: {scale:.6g} nm^-1/px, {source}" if scale else source)
    if rings and not scale:
        print("--d-rings ignored: no reciprocal scale")
    target = plot(d, linear=args.linear, vmax_percentile=args.vmax_percentile,
                  mask_centre=args.mask_centre, out=args.out, show=not args.no_show,
                  scale=scale, scale_source=source, d_rings_angstrom=rings if scale else ())
    print(f"saved {target} and {target.with_suffix('.npy')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
