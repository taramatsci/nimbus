"""Record what a diffraction camera's pixels are worth in reciprocal space.

    nimbus ed-calibration add --camera TVCAM_B --camera-length 300mm \
        --illumination STEM --scale 0.000614 --unit 1/A
    nimbus ed-calibration list
    nimbus ed-calibration list --camera TVCAM_B
    nimbus ed-calibration fit <run dir> [--record]   # measure it from an Au pattern

**The instrument cannot answer this and nimbus will not guess it.** FEMTUS
draws a scalebar on a diffraction pattern but does not persist the number:
measured 2026-09-02, its worksheet reports ``{Scale: 216663, Unit: Nanometer}``
in both MAG and DIFF — the sensor's pixels-per-metre, real space, identical in
either mode. So the reciprocal scale is measured by the operator against a
standard and typed in here -- or fitted from an Au pattern with ``fit``.

**Measure it per camera length.** Camera lengths are discrete lens settings and
do not scale linearly, so one entry does not cover another. A length with no
entry leaves ``pixel_to_inv_nm`` as ``None`` and the archive gets bare index
axes, which is the honest outcome — and because the inputs are archived with
every pattern, a calibration measured next month still applies to one taken
today.

**How to measure it.** Polycrystalline gold is the usual standard: its ring
d-spacings are known, so a ring radius in pixels gives the scale directly.
Au(111) is at 4.246 nm⁻¹ (d = 2.355 Å). At 300 mm on the F200 that lands near
690 px from the centre; at 1500 mm every Au ring is off a 1024-px half-width,
so calibrate at a length where the rings are actually on the detector.
"""

from __future__ import annotations

import argparse
import sys

from ..metadata.ed_calibration import (
    CALIBRATION_FILE_ENV_VAR,
    ILLUMINATIONS,
    parse_illumination,
    binning_key,
    STORED_UNIT,
    UNIT_TO_INV_NM,
    calibration_path,
    parse_camera_length_mm,
    read_calibrations,
    to_inv_nm,
    write_calibration,
)


def _cmd_list(camera: str | None) -> int:
    path = calibration_path()
    if path is None:
        print(
            "No calibration file is configured, so nothing can be stored.\n"
            f"  export {CALIBRATION_FILE_ENV_VAR}=/path/to/ed_calibration.json\n\n"
            "Use a path the whole lab shares: a calibration is a property of "
            "the instrument, not of whoever measured it."
        )
        return 2

    store = read_calibrations()
    if camera:
        store = {k: v for k, v in store.items() if k == camera}

    # Counted at the leaf: the store is camera -> length -> binning ->
    # illumination, so summing a middle level would merge distinct entries.
    total = sum(len(i) for lengths in store.values() for b in lengths.values()
                for i in b.values())
    print(f"{total} calibration(s) in {path}")
    if not total:
        print("\n  Nothing measured yet. Every diffraction pattern will carry")
        print("  index axes rather than reciprocal ones, which is correct but")
        print("  means d-spacings cannot be read off it.")
        return 0

    for name in sorted(store):
        print(f"\n  {name}")
        # Sorted numerically: a lens setting list read in string order puts
        # 1500 between 100 and 250, which is where an operator looks for a
        # missing entry and does not find it.
        for length in sorted(store[name], key=lambda v: int(v)):
          for binning, illumination in sorted(
                  (b, i) for b in store[name][length] for i in store[name][length][b]):
            entry = store[name][length][binning][illumination]
            scale = entry.get("scale_inv_nm")
            line = (f"    {length:>6} mm  bin {binning:<8} {illumination:<12} "
                    f"{scale:.6g} {STORED_UNIT}")
            entered = entry.get("entered_unit")
            if entered and entered.lower().replace(" ", "") not in ("1/nm", "nm-1"):
                line += f"   (entered {entry.get('entered_value'):.6g} {entered})"
            print(line)
            shape = entry.get("image_shape")
            pitch = entry.get("sensor_pitch_m")
            if shape or pitch:
                bits = []
                if shape:
                    bits.append(f"{shape[0]}x{shape[1]}")
                if pitch:
                    bits.append(f"pitch {pitch:.4g} m")
                print(f"             measured on {', '.join(bits)}")
            if entry.get("note"):
                print(f"             {entry['note']}")
    return 0


def _parse_binning(text):
    """``"2x2"`` or ``"2"`` -> ``(2, 2)``. ``"unknown"`` -> ``None``."""
    cleaned = str(text).strip().lower()
    if cleaned in ("unknown", "none", ""):
        return None
    parts = cleaned.split("x") if "x" in cleaned else [cleaned, cleaned]
    try:
        width, height = (int(p) for p in parts)
    except ValueError:
        raise ValueError(
            f"binning {text!r} is not WxH. Use 1x1, 2x2, or a single number "
            "for square binning."
        ) from None
    if width < 1 or height < 1:
        raise ValueError("binning must be at least 1x1")
    return (width, height)


def _cmd_add(args) -> int:
    if calibration_path() is None:
        print(
            "No calibration file is configured, so there is nowhere to add to.\n"
            f"  export {CALIBRATION_FILE_ENV_VAR}=/path/to/ed_calibration.json\n\n"
            "Or set NIMBUS_MATERIALS_FILE and it will sit beside that."
        )
        return 2

    try:
        millimetres = parse_camera_length_mm(args.camera_length)
        scale_inv_nm = to_inv_nm(args.scale, args.unit)
        binning = _parse_binning(args.binning)
        illumination = parse_illumination(args.illumination)
    except ValueError as exc:
        print(f"refused: {exc}")
        return 1

    shape = None
    if args.image_shape:
        try:
            rows, cols = (int(v) for v in str(args.image_shape).lower().split("x"))
            shape = (rows, cols)
        except ValueError:
            print(f"refused: --image-shape {args.image_shape!r} is not ROWSxCOLS")
            return 1

    where = write_calibration(
        args.camera,
        millimetres,
        binning=binning,
        illumination=illumination,
        scale_inv_nm=scale_inv_nm,
        entered_value=args.scale,
        entered_unit=args.unit,
        sensor_pitch_m=args.sensor_pitch,
        image_shape=shape,
        note=args.note,
    )

    print(f"{args.camera} at {millimetres} mm, binning {binning_key(binning)}, "
          f"illumination {illumination}: "
          f"{scale_inv_nm:.6g} {STORED_UNIT}")
    # Echoed whenever a conversion happened, so a factor-of-ten mistake is
    # visible at the moment it is made rather than in a d-spacing months later.
    if abs(scale_inv_nm - args.scale) > 1e-15:
        print(f"  converted from {args.scale:.6g} {args.unit} "
              f"({scale_inv_nm / args.scale:g}x)")
    print(f"written to {where}")

    if shape is None and args.sensor_pitch is None:
        print(
            "\nNo readout geometry recorded. Passing --image-shape and "
            "--sensor-pitch lets a later acquisition warn you when the camera "
            "is binned differently from when you measured this."
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Record measured reciprocal calibrations for ED cameras."
    )
    sub = parser.add_subparsers(dest="action", required=True)

    listing = sub.add_parser("list", help="show recorded calibrations")
    listing.add_argument("--camera", default=None, help="filter to one camera")

    adding = sub.add_parser("add", help="record one measured calibration")
    adding.add_argument("--camera", required=True,
                        help="the camera's name, as the instrument reports it "
                             "(TVCAM_B on the F200)")
    adding.add_argument("--camera-length", required=True,
                        help="the lens setting: 300mm, 30cm or 0.3m. A bare "
                             "number is read as millimetres")
    adding.add_argument("--scale", required=True, type=float,
                        help="reciprocal distance per pixel, as you measured it")
    # No argparse `choices` here on purpose. The accepted spellings are stored
    # lower-cased, and `choices` compares before to_inv_nm can normalise — so
    # `--unit 1/A`, which is how anyone writes inverse angstrom, was refused
    # against a list that appeared to contain it. Validation happens in
    # to_inv_nm, which is case-insensitive and names the alternatives.
    adding.add_argument("--unit", required=True, metavar="1/A|1/nm",
                        help="the unit of --scale, case-insensitive. Required "
                             "and never guessed: 0.006 is plausible in both "
                             "1/nm and 1/A, and confusing them is a factor of "
                             "100 in d-spacing. Accepted: "
                             + ", ".join(sorted(set(UNIT_TO_INV_NM))))
    adding.add_argument("--binning", default="1x1",
                        help="the binning this was measured at, as WxH "
                             "(default 1x1). Binning multiplies the effective "
                             "pixel pitch, so a calibration measured at one "
                             "does not hold at another, and they are stored "
                             "separately")
    adding.add_argument("--illumination", required=True,
                        metavar="|".join(ILLUMINATIONS),
                        help="what the standard was measured under: STEM (any STEM "
                             "pattern, e.g. the 4D-STEM route) or TEM/<probe mode>. "
                             "Required and never guessed: a scale is only applied "
                             "to patterns taken under the same illumination")
    adding.add_argument("--sensor-pitch", type=float, default=None,
                        help="metres per sensor pixel at the readout used "
                             "(4.6155e-6 on the F200 at full resolution)")
    adding.add_argument("--image-shape", default=None,
                        help="readout size as ROWSxCOLS, e.g. 2048x2048")
    adding.add_argument("--note", default=None,
                        help="what it was measured against, e.g. 'Au(111) ring'")

    fitting = sub.add_parser("fit", help="measure the scale from an Au pattern or 4D scan")
    from .ed_calibration_fit import add_arguments

    add_arguments(fitting)

    args = parser.parse_args(argv)
    if args.action == "fit":
        from .ed_calibration_fit import run

        return run(args)
    if args.action == "list":
        return _cmd_list(args.camera)
    return _cmd_add(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
