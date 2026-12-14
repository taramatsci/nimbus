"""Measure a camera length's reciprocal scale from a gold pattern, and record it.

    nimbus ed-calibration fit <run dir>                       # a LUT 4D-STEM archive
    nimbus ed-calibration fit <run dir> --camera-length 120mm --camera TVCAM_B \\
        --binning 1x1 --illumination STEM                     # an archive from before 2026-11-22
    nimbus ed-calibration fit average_pattern.npy --camera-length 120mm ...
    nimbus ed-calibration fit <run dir> --record              # write it, after a confirmation

Finds the direct beam, the Bragg spots or rings around it, and the scale that
puts them on Au reflections (``processing.ed_ring_fit``). For a 4D-STEM archive
it fits the **maximum over the scan** by default: a nanoparticle's spots move
between points, and the mean dilutes them by the number of points.

Prints the indexing and a figure (rings drawn at the fitted Au radii) so the
operator can see the fit before anything is written. ``--record`` asks for
``record`` and then writes the same entry ``nimbus ed-calibration add`` would.
Refuses when the indexing is ambiguous: give ``--innermost 111`` (or 200, ...),
or the sensor pitch and high tension so the nominal camera length can break
the tie.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..processing.ed_ring_fit import (
    AU_LATTICE_NM,
    RingFit,
    fcc_reflections,
    fit_reciprocal_scale,
    nominal_scale_inv_nm,
)


def load_pattern(path: str | Path, projection: str = "max") -> tuple[np.ndarray, dict[str, Any]]:
    """``(pattern, context)`` from a run dir / ``acquisition.nxs`` or a ``.npy``."""
    path = Path(path)
    if path.suffix == ".npy":
        return np.load(path).astype(float), {"source": str(path), "geometry": None,
                                             "projection": "as saved", "n": None}
    from .plot_4d import average_pattern

    d = average_pattern(path)
    if d["n"] == 0:
        raise ValueError(f"{d['path']} holds no taken patterns")
    from .plot_4d import archived_cm

    geometry = dict(d.get("geometry") or {})
    if geometry.get("cm_dac") is None and archived_cm(d) is not None:
        geometry["cm_dac"] = archived_cm(d)  # the event's lens_cm, for scans before 2.2.1
    return np.asarray(d[projection], dtype=float), {
        "source": str(d["path"]), "geometry": geometry or None,
        "projection": projection, "n": d["n"]}


def _resolve(args: argparse.Namespace, geometry: dict[str, Any] | None,
             shape: tuple[int, int]) -> dict[str, Any]:
    """Camera, length, binning, pitch and HT: the archive's, or the operator's."""
    from ..metadata.ed_calibration import (
        cm_key,
        metres_to_mm,
        parse_camera_length_mm,
        parse_cm,
        parse_illumination,
    )
    from .ed_calibration import _parse_binning

    g = geometry or {}
    archived_mm = (metres_to_mm(g["camera_length_m"]) if g.get("camera_length_m")
                   else None)
    given_mm = parse_camera_length_mm(args.camera_length) if args.camera_length else None
    if archived_mm and given_mm and archived_mm != given_mm:
        raise ValueError(f"the archive says {archived_mm} mm but --camera-length is "
                         f"{given_mm} mm; drop --camera-length or check the run")
    mm = given_mm or archived_mm
    if mm is None:
        raise ValueError("this archive does not record its camera length (LUT scans before "
                         "2026-11-22 did not); give --camera-length, e.g. 120mm")
    camera = args.camera or g.get("camera_name")
    if not camera:
        raise ValueError("this archive does not name its camera; give --camera TVCAM_B")
    if args.binning is not None:
        binning = _parse_binning(args.binning)
    elif "binning" in g:
        binning = tuple(g["binning"]) if g["binning"] else None
    else:
        raise ValueError("this archive does not record the binning; give --binning as the "
                         "camera reported it (n07's JSON shows it), e.g. 1x1")
    archived_lit = g.get("illumination")
    given_lit = parse_illumination(args.illumination) if args.illumination else None
    if archived_lit and given_lit and archived_lit != given_lit:
        raise ValueError(f"the archive says illumination {archived_lit} but --illumination "
                         f"is {given_lit}; drop --illumination or check the run")
    illumination = given_lit or archived_lit
    if not illumination:
        raise ValueError("this archive does not record the illumination (scans before "
                         "2026-11-22 did not); give --illumination, e.g. STEM for a 4D-STEM "
                         "scan")
    archived_cm = g.get("cm_dac")
    given_cm = parse_cm(args.cm) if getattr(args, "cm", None) else None
    if archived_cm is not None and given_cm is not None and int(archived_cm) != given_cm:
        raise ValueError(f"the archive says CM {cm_key(int(archived_cm))} but --cm is "
                         f"{cm_key(given_cm)}; drop --cm or check the run")
    cm = given_cm if given_cm is not None else archived_cm
    if cm is None:
        raise ValueError("this archive does not record the CM; give --cm as the FLC "
                         "dialogue showed it when the pattern was taken, e.g. 8000")
    return {"camera": camera, "camera_length_mm": mm, "binning": binning,
            "illumination": illumination, "cm": int(cm),
            "sensor_pitch_m": args.sensor_pitch or g.get("sensor_pitch_m"),
            "high_tension_v": args.high_tension or g.get("high_tension_v"),
            "image_shape": tuple(int(v) for v in shape)}


def report(fit: RingFit, setup: dict[str, Any], nominal: float | None) -> str:
    lines = [f"centre (row, col) {fit.centre_rc[0]:.1f}, {fit.centre_rc[1]:.1f} px from "
             f"{fit.centre_source}; direct beam radius {fit.disc_radius_px:.0f} px",
             f"{len(fit.radii_px)} radii from {fit.radii_source}: "
             + ", ".join(f"{r:.1f}" + (f" ({n})" if n > 1 else "")
                         for r, n in zip(fit.radii_px, fit.radii_counts))]
    if fit.matches:
        lines.append("  hkl    radius px    g Au nm^-1    g fit nm^-1    d A")
        s = fit.scale_inv_nm or 0.0
        for hkl, r, g in fit.matches:
            lines.append(f"  {hkl:<6} {r:>9.1f}    {g:>10.3f}    "
                         + (f"{r * s:>11.3f}" if s else f"{'--':>11}")
                         + f"    {10 / g:.3f}")
    if fit.unmatched_px:
        lines.append("unindexed radii: " + ", ".join(f"{r:.1f}" for r in fit.unmatched_px))
    if fit.rms_relative is not None:
        lines.append(f"rms misfit {fit.rms_relative:.2%}; chosen by {fit.chosen_by}")
    for alt in fit.alternatives[:3]:
        lines.append(f"  alternative {alt['scale_inv_nm_per_px']:.6g} nm^-1/px: "
                     f"{alt['matched']} matched ({', '.join(alt['hkl'])})")
    if nominal:
        lines.append(f"nominal ({setup['camera_length_mm']} mm, "
                     f"pitch {setup['sensor_pitch_m']:.4g} m): {nominal:.6g} nm^-1/px"
                     + (f"; fit is {fit.scale_inv_nm / nominal - 1:+.1%}"
                        if fit.scale_inv_nm else ""))
    for note in fit.notes:
        lines.append(f"note: {note}")
    if fit.scale_inv_nm:
        lines.append(f"\nSCALE {fit.scale_inv_nm:.6g} nm^-1 per pixel "
                     f"({fit.scale_inv_nm / 10:.6g} A^-1) for {setup['camera']} at "
                     f"{setup['camera_length_mm']} mm, binning "
                     + ("x".join(map(str, setup["binning"])) if setup["binning"] else "unknown")
                     + f", illumination {setup['illumination']}")
    return "\n".join(lines)


def plot(pattern: np.ndarray, fit: RingFit, out: Path, show: bool) -> Path:
    try:
        import matplotlib
    except ImportError as exc:
        raise SystemExit(f"the figure needs matplotlib: pip install 'nimbus[plot]' ({exc}); "
                         "or pass --no-plot") from exc
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    from .plot_4d import display_range

    shown, vmin, vmax = display_range(pattern, vmax_percentile=99.5)
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.imshow(shown, cmap="gray", norm=LogNorm(vmin=vmin, vmax=vmax))
    cy, cx = fit.centre_rc
    t = np.linspace(0, 2 * np.pi, 400)
    if fit.scale_inv_nm:
        for i, (hkl, _, g) in enumerate(fit.matches):
            r = g / fit.scale_inv_nm
            ax.plot(cx + r * np.cos(t), cy + r * np.sin(t), lw=0.8, color="cyan")
            a = np.deg2rad(-45 + 12 * i)          # staggered: close rings stay legible
            ax.text(cx + r * np.cos(a), cy + r * np.sin(a), hkl, color="cyan", fontsize=9)
    for r in fit.unmatched_px:
        ax.plot(cx + r * np.cos(t), cy + r * np.sin(t), lw=0.6, ls="--", color="red")
    if fit.spots_rc is not None and len(fit.spots_rc):
        ax.scatter(fit.spots_rc[:, 1], fit.spots_rc[:, 0], s=14, facecolors="none",
                   edgecolors="yellow", linewidths=0.6)
    ax.plot(cx, cy, "+", color="magenta", ms=12)
    ax.set_xlim(0, pattern.shape[1])
    ax.set_ylim(pattern.shape[0], 0)
    ax.set_title("Au fit: " + (f"{fit.scale_inv_nm:.5g} nm$^{{-1}}$/px" if fit.scale_inv_nm
                               else "REFUSED (see the report)")
                 + "  (cyan = fitted Au rings, red = unindexed, yellow = spots)")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    if show:
        plt.show()
    plt.close(fig)
    return out


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("path", help="run directory, acquisition.nxs, or a pattern .npy")
    parser.add_argument("--projection", choices=("max", "mean"), default="max",
                        help="for a 4D archive: max (default; keeps a particle's spots) or mean")
    parser.add_argument("--camera-length", default=None,
                        help="the lens setting, e.g. 120mm (when the archive lacks it)")
    parser.add_argument("--camera", default=None, help="e.g. TVCAM_B (when the archive lacks it)")
    parser.add_argument("--binning", default=None, help="WxH, e.g. 1x1 (when the archive lacks it)")
    parser.add_argument("--illumination", default=None,
                        help="STEM or TEM/<probe mode> (when the archive lacks it); "
                             "part of the calibration key")
    parser.add_argument("--cm", default=None, metavar="HEX",
                        help="the CM the pattern was taken at, hexadecimal (8000 = 0x8000), "
                             "when the archive lacks it; part of the calibration key")
    parser.add_argument("--sensor-pitch", type=float, default=None,
                        help="m per pixel (4.6155e-6 on the F200); with --high-tension, "
                             "gives the nominal scale as a check and a tie-break")
    parser.add_argument("--high-tension", type=float, default=None, help="volts, e.g. 200e3")
    parser.add_argument("--lattice-nm", type=float, default=AU_LATTICE_NM,
                        help=f"fcc lattice parameter, nm (default Au {AU_LATTICE_NM})")
    parser.add_argument("--innermost", default=None,
                        help="name the innermost indexed reflection (111, 200, 220, ...) "
                             "when the indexing is ambiguous")
    parser.add_argument("--method", choices=("auto", "spots", "rings"), default="auto")
    parser.add_argument("--tolerance", type=float, default=0.015,
                        help="relative misfit allowed per reflection (default 1.5 %%)")
    parser.add_argument("--threshold-sigma", type=float, default=6.0,
                        help="spot threshold above the background noise")
    parser.add_argument("--max-rms", type=float, default=0.01,
                        help="refuse to record above this rms misfit (default 1 %%)")
    parser.add_argument("--record", action="store_true",
                        help="write the result to the calibration file, after typing 'record'")
    parser.add_argument("--note", default=None)
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--no-show", action="store_true")


def run(args: argparse.Namespace, ask: Callable[[str], str] = input) -> int:
    from ..metadata.ed_calibration import calibration_path, write_calibration

    try:
        pattern, ctx = load_pattern(args.path, args.projection)
        setup = _resolve(args, ctx["geometry"], pattern.shape)
    except (ValueError, FileNotFoundError, OSError) as exc:
        print(f"refused: {exc}")
        return 2

    binning = setup["binning"]
    nominal = None
    if setup["sensor_pitch_m"] and setup["high_tension_v"]:
        nominal = nominal_scale_inv_nm(setup["sensor_pitch_m"],
                                       setup["camera_length_mm"] / 1000.0,
                                       setup["high_tension_v"])
    try:
        fit = fit_reciprocal_scale(pattern, lattice_nm=args.lattice_nm, method=args.method,
                                   tolerance=args.tolerance, nominal_scale=nominal,
                                   innermost=args.innermost,
                                   threshold_sigma=args.threshold_sigma)
    except ValueError as exc:
        print(f"refused: {exc}")
        return 2

    print(f"{ctx['source']}" + (f": {ctx['projection']} of {ctx['n']} patterns"
                                if ctx["n"] else ""))
    print(report(fit, setup, nominal))

    source = Path(ctx["source"])
    base = source.parent if source.suffix in (".nxs", ".npy") else source
    summary = {"input": ctx, "setup": {**setup, "binning": list(binning) if binning else None},
               "lattice_nm": args.lattice_nm, "nominal_scale_inv_nm_per_px": nominal,
               "fit": fit.summary()}
    out_json = base / "ed_calibration_fit.json"
    try:
        out_json.write_text(json.dumps(summary, indent=2, default=float))
        print(f"saved {out_json}")
        if not args.no_plot:
            print(f"saved {plot(pattern, fit, base / 'ed_calibration_fit.png', not args.no_show)}")
    except OSError as exc:
        print(f"could not save beside the input ({exc})")

    if fit.scale_inv_nm is None:
        print("\nnot recorded: " + ("ambiguous indexing -- rerun with --innermost <hkl>, or "
                                    "--sensor-pitch and --high-tension" if fit.ambiguous
                                    else "no usable fit"))
        return 1
    if len(fit.matches) < 2 or fit.rms_relative > args.max_rms:
        print(f"\nnot recorded: {len(fit.matches)} reflection(s), rms {fit.rms_relative:.2%} "
              f"(needs >= 2 and <= {args.max_rms:.1%})")
        return 1

    b = "x".join(map(str, binning)) if binning else "unknown"
    command = (f"nimbus ed-calibration add --camera {setup['camera']} --camera-length "
               f"{setup['camera_length_mm']}mm --binning {b} --illumination "
               f"{setup['illumination']} --cm {setup['cm']:04X} --scale {fit.scale_inv_nm:.6g} "
               f"--unit 1/nm --image-shape {setup['image_shape'][0]}x{setup['image_shape'][1]}"
               + (f" --sensor-pitch {setup['sensor_pitch_m']:.6g}"
                  if setup["sensor_pitch_m"] else ""))
    if not args.record:
        print(f"\nTo record it:\n  {command}\nor rerun with --record.")
        return 0
    if calibration_path() is None:
        print("\nnot recorded: no calibration file configured (NIMBUS_ED_CALIBRATION_FILE). "
              f"Once it is:\n  {command}")
        return 2
    if str(ask(f"\nRecord {fit.scale_inv_nm:.6g} nm^-1/px for {setup['camera']} at "
               f"{setup['camera_length_mm']} mm, binning {b}, illumination "
               f"{setup['illumination']}, CM 0x{setup['cm']:04X}? Type 'record': ")
           ).strip().lower() != "record":
        print("not recorded")
        return 1
    note = args.note or (f"Au fit, {len(fit.matches)} reflections "
                         f"({', '.join(h for h, _, _ in fit.matches)}), rms "
                         f"{fit.rms_relative:.2%}, {ctx['projection']} of {ctx['source']}")
    where = write_calibration(setup["camera"], setup["camera_length_mm"], binning=binning,
                              illumination=setup["illumination"], cm=setup["cm"],
                              scale_inv_nm=fit.scale_inv_nm, entered_value=fit.scale_inv_nm,
                              entered_unit="1/nm", sensor_pitch_m=setup["sensor_pitch_m"],
                              image_shape=setup["image_shape"], note=note)
    print(f"recorded in {where}")
    return 0


__all__ = ["add_arguments", "fcc_reflections", "load_pattern", "report", "run"]
