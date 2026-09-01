"""Re-draw a run's preview, marking where the measurements were taken.

    nimbus preview /scratch/nimbus_data/tpm/fkf-au-.../run-...

**For runs acquired before markers existed.** New runs mark themselves, so
this is a repair tool, not part of the normal path.

Positions come out of the archive, not from re-detecting particles: what you
get is where the beam actually went. If a run has no recorded positions this
says so rather than inventing plausible ones — a marker in the wrong place is
worse than no marker, because it looks like evidence.

Writes ``preview_marked.png`` beside the original and leaves ``preview.png``
alone: the deposited archive should keep the picture it was deposited with.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _positions(archive: Path) -> tuple[object, float | None, list[tuple[int, int]]]:
    """The survey image, its pixel size, and every recorded beam position."""
    import h5py
    import numpy as np

    survey = None
    pixel_size_m: float | None = None
    points: list[tuple[int, int]] = []

    with h5py.File(archive, "r") as handle:
        measurement = handle["entry/measurement"]
        for name in sorted(k for k in measurement if k.startswith("event_")):
            event = measurement[name]

            # The first event's image stands in for the survey: particle_loop
            # re-acquires the same field per particle, so any of them shows
            # the area. Taking the first matches what offer_preview keeps.
            if survey is None and "image/image_2d/real" in event:
                survey = np.asarray(event["image/image_2d/real"])
                axis = event.get("image/image_2d/axis_j")
                if axis is not None and len(axis) > 1:
                    pixel_size_m = abs(float(axis[1]) - float(axis[0]))

            beam = event.get("spectrum/beam_position")
            if beam is not None and "row_pixel" in beam and "column_pixel" in beam:
                points.append(
                    (
                        int(np.asarray(beam["row_pixel"])),
                        int(np.asarray(beam["column_pixel"])),
                    )
                )

    return survey, pixel_size_m, points


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Re-draw a run's preview with the measured positions marked."
    )
    parser.add_argument("run_dir", help="a run directory under NIMBUS_DATA_ROOT")
    parser.add_argument(
        "--output", default="preview_marked.png",
        help="written inside the run directory (default: preview_marked.png)",
    )
    args = parser.parse_args(argv)

    run_dir = Path(args.run_dir).expanduser()
    if not run_dir.is_dir():
        print(f"not a directory: {run_dir}")
        return 2

    archive = next(iter(sorted(run_dir.glob("*.nxs"))), None)
    if archive is None:
        print(f"no .nxs archive in {run_dir}")
        return 2

    survey, pixel_size_m, points = _positions(archive)

    if survey is None:
        print(f"{archive.name} holds no image to draw on")
        return 1

    print(f"{len(points)} recorded beam position(s) in {archive.name}")
    for index, (row, col) in enumerate(points):
        print(f"  [{index}] row={row:4d} col={col:4d}")

    if not points:
        print(
            "\nNothing to mark. The spectra in this run were taken through a "
            "path that did not record where — worth knowing, and not something "
            "re-drawing can fix."
        )
        return 1

    from ..nxem.preview import write_preview

    written = write_preview(
        survey, run_dir / args.output, pixel_size_m=pixel_size_m, points_px=points
    )
    if written is None:
        print("\nPillow is not installed, so no image was written.")
        return 1

    print(f"\nwrote {written}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
