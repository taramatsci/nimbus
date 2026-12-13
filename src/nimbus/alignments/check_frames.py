"""The frame a camera-judged correction was checked on, as a picture to look at.

Under ``move`` supervision the operator is asked, after each correction is
written, whether to keep it (F200, 2026-12-04). The numbers alone -- offsets
in Screen Camera pixels -- cannot be compared with the fluorescent screen, so
the frame nimbus judged is saved with what it measured drawn on it:

- a green cross: where nimbus wants the probe (the frame centre, or the
  observer's target);
- a red ring: where nimbus finds the probe now;
- a yellow ring and a line: where it was before the correction (centring
  only; for a tilt or stigmation step the frame is an off-focus one and
  "before" is not a position).

For the tilt (2026-12-07) the cross is the centre of the faint halo and the
ring the bright spot: the tilt is right when the spot sits on the cross.

The picture is for the operator's eye, not a record of the measurement: the
numbers are in the decision log.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..nxem.preview import _to_8bit

#: Frames smaller than this are enlarged (nearest neighbour) so the markers
#: and a few-pixel probe are both visible.
MIN_SIDE_PX = 512


def write_check_frame(image: Any, path: str | Path, *, target_xy: tuple[float, float],
                      probe_xy: tuple[float, float] | None,
                      before_xy: tuple[float, float] | None = None,
                      title: str = "", legend: str | None = None) -> Path:
    """Write ``image`` as a PNG with the target, the probe and (optionally) where it was.

    Positions are ``(x, y)`` = ``(column, row)`` in pixels of ``image``.
    """
    from PIL import Image, ImageDraw

    # Median to maximum, not 1-99 %: the probe is a few pixels, so a percentile
    # stretch spreads the camera noise over the full grey range and the probe
    # drowns in it. This leaves the background dark and the probe bright.
    grey = _to_8bit(np.asarray(image), low=50.0, high=100.0)
    rows, cols = grey.shape
    zoom = max(1, int(np.ceil(MIN_SIDE_PX / max(rows, cols))))
    canvas = Image.fromarray(grey).convert("RGB")
    if zoom > 1:
        canvas = canvas.resize((cols * zoom, rows * zoom), Image.NEAREST)
    draw = ImageDraw.Draw(canvas)
    width = max(2, canvas.width // 256)

    def at(xy):
        # Centre of the source pixel in the enlarged picture.
        return ((xy[0] + 0.5) * zoom, (xy[1] + 0.5) * zoom)

    tx, ty = at(target_xy)
    arm = canvas.width / 25
    draw.line([(tx - arm, ty), (tx + arm, ty)], fill=(0, 220, 0), width=width)
    draw.line([(tx, ty - arm), (tx, ty + arm)], fill=(0, 220, 0), width=width)
    ring = canvas.width / 40
    if before_xy is not None:
        bx, by = at(before_xy)
        draw.ellipse([bx - ring, by - ring, bx + ring, by + ring], outline=(240, 200, 0),
                     width=width)
        if probe_xy is not None:
            draw.line([at(before_xy), at(probe_xy)], fill=(240, 200, 0), width=1)
    if probe_xy is not None:
        px, py = at(probe_xy)
        draw.ellipse([px - ring, py - ring, px + ring, py + ring], outline=(255, 40, 40),
                     width=width)
    if legend is None:
        legend = "green +: target   red o: probe now" + (
            "   yellow o: before" if before_xy is not None else "")
    for xy, text in (((6, 4), title), ((6, canvas.height - 18), legend)):
        box = draw.textbbox(xy, text)
        draw.rectangle([box[0] - 3, box[1] - 2, box[2] + 3, box[3] + 2], fill=(0, 0, 0))
        draw.text(xy, text, fill=(255, 255, 255))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    return path
