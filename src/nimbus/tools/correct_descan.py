"""Correct a 4D-STEM run's descan with quantEM.

    nimbus correct-descan <run id, run dir or acquisition.nxs>
    nimbus correct-descan <run> --append            # into the archive, beside the raw cube
    nimbus correct-descan <run> --fit parabola --to 128 128

The pattern moves on the camera as the beam moves over the field. quantEM
measures each pattern's centre of mass, fits it over the scan (a plane by
default) and resamples every pattern so its fitted origin sits at one place.
The raw cube is never changed.

By default a new file is written beside the archive,
``acquisition_descan_corrected.nxs``: a copy of the archive with the corrected
cube in the raw one's place, so ``nimbus plot-4d`` and quantEM's ``read_nxem``
read it as they read any run. ``--append`` adds the corrected cube to the
archive itself instead; a catalog copy deposited earlier then no longer
matches the local file.

Needs quantEM (``pip install 'nimbus[quantem]'``), on the analysis machine,
never on the instrument PC. The same in Python:
``nimbus.processing.descan.correct_descan``.
"""

from __future__ import annotations

import argparse
import json
import sys

from ..processing.descan import (
    FIT_METHODS, INTERPOLATIONS, DescanError, correct_descan)


def _progress(stage: str, done: int, total: int) -> None:
    print(f"\r  {stage}: {done}/{total} blocks   ", end="" if done < total else "\n",
          flush=True, file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="nimbus correct-descan", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="run id (under --root or NIMBUS_DATA_ROOT), run "
                                    "directory, or acquisition.nxs")
    parser.add_argument("--append", action="store_true",
                        help="write the corrected cube into the archive itself, beside the "
                             "raw one, instead of a new file")
    parser.add_argument("--out", help="the new file's path (default: "
                                      "acquisition_descan_corrected.nxs beside the archive)")
    parser.add_argument("--fit", choices=FIT_METHODS, default="plane",
                        help="quantEM's fit of the origins over the scan (default: plane)")
    parser.add_argument("--to", nargs=2, type=float, metavar=("ROW", "COL"),
                        help="detector pixel every origin is moved to (default: the mean "
                             "fitted origin, the smallest shifts)")
    parser.add_argument("--interpolation", choices=INTERPOLATIONS, default="bilinear")
    parser.add_argument("--dtype", choices=("float32", "uint16"), default="float32",
                        help="the corrected cube's type (default float32: resampled counts "
                             "are not integers; uint16 is rounded and half the size)")
    parser.add_argument("--max-residual", type=float, metavar="PX",
                        help="refuse, writing nothing, if any measured origin is further "
                             "than this from the fit")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace an earlier corrected file or appended cube")
    parser.add_argument("--device", default="cpu", help="torch device (default cpu)")
    parser.add_argument("--root", help="data root to look a run id up under")
    parser.add_argument("--json", action="store_true", help="print the record as JSON")
    args = parser.parse_args(argv)

    try:
        result = correct_descan(
            args.run, output="append" if args.append else "new", fit=args.fit,
            target_px=tuple(args.to) if args.to else None,
            interpolation=args.interpolation, dtype=args.dtype, out_path=args.out,
            overwrite=args.overwrite, max_residual_px=args.max_residual,
            device=args.device, root=args.root,
            progress=None if args.json else _progress)
    except (DescanError, FileNotFoundError, ValueError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    except ImportError as exc:
        print(str(exc), file=sys.stderr)
        return 3
    if args.json:
        print(json.dumps({**result.record, "output": str(result.output),
                          "dataset": result.dataset}, indent=1, default=str))
    else:
        print(result.summary())
        for note in result.record.get("notes", []):
            print(f"  note: {note}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
