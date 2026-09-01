"""A human-lookable image beside the archive.

The ``.nxs`` is for machines and for years from now. This is for the next
thirty seconds: someone wants to see whether the frame is in focus, on the
feature, and not saturated, without opening HDF5 or starting Python.

A scale bar is the point. An electron micrograph without one is a picture, and
the pixel size is already known at the moment of writing — carrying it into the
preview costs nothing and means the quick-look file is still meaningful when it
is pasted into a slide or a message.

**PNG by default, not JPEG.** JPEG is lossy and its ringing artefacts around
high-contrast edges look exactly like real detail in a micrograph, which is a
bad property for the file people glance at when deciding whether an
acquisition worked. TIFF is offered for anyone who wants the frame in an
analysis tool, though the archive is the better source for that.

Pillow is optional. Where it is missing the preview is skipped with a note
rather than failing the run — an acquisition that succeeded must not be
reported as failed because a convenience file could not be drawn.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

#: Bar lengths worth drawing, in metres. A scale bar reading "1 µm" is read at
#: a glance; one reading "1.37 µm" has to be worked out, so the bar is sized to
#: a round number and the *bar* changes length rather than the label.
_NICE_LENGTHS_M = tuple(
    mantissa * 10.0**exponent
    for exponent in range(-12, 0)
    for mantissa in (1.0, 2.0, 5.0)
)

_UNITS = ((1e-3, "mm"), (1e-6, "µm"), (1e-9, "nm"), (1e-12, "pm"))


def _format_length(metres: float) -> str:
    for scale, suffix in _UNITS:
        if metres >= scale:
            value = metres / scale
            # No decimals on a round number: "500 nm", not "500.0 nm".
            text = f"{value:g}"
            return f"{text} {suffix}"
    return f"{metres:.3g} m"


def choose_bar_length(pixel_size_m: float, width_px: int, fraction: float = 0.2):
    """A round bar length near ``fraction`` of the image width.

    Returns ``(length_m, length_px, label)``, or ``None`` when no sensible bar
    fits — which happens if the pixel size is absurd, and is better than
    drawing a bar that spans the whole frame or one pixel.
    """
    if not pixel_size_m or pixel_size_m <= 0 or width_px <= 0:
        return None

    target_m = pixel_size_m * width_px * fraction
    candidates = [
        length
        for length in _NICE_LENGTHS_M
        if 0.04 <= (length / pixel_size_m) / width_px <= 0.6
    ]
    if not candidates:
        return None

    best = min(candidates, key=lambda length: abs(length - target_m))
    return best, int(round(best / pixel_size_m)), _format_length(best)


def _to_8bit(image: Any, low: float = 1.0, high: float = 99.0) -> Any:
    """Percentile-stretched 8-bit view of the frame.

    Min/max scaling is the obvious choice and the wrong one: a single hot or
    dead pixel — and int16 detector frames have them, as this instrument's
    own -32768 and +32767 extremes showed — compresses everything else into a
    narrow band and produces a preview that looks blank. Clipping at the 1st
    and 99th percentiles shows the structure that is actually there.

    This is display only. The archive keeps the raw counts.
    """
    import numpy as np

    data = np.asarray(image, dtype=np.float64)
    lo, hi = np.percentile(data, [low, high])
    if hi <= lo:  # a flat frame; nothing to stretch
        lo, hi = float(data.min()), float(data.max())
    if hi <= lo:
        return np.zeros(data.shape, dtype=np.uint8)

    scaled = (np.clip(data, lo, hi) - lo) / (hi - lo)
    return (scaled * 255.0).astype(np.uint8)


def write_preview(
    image: Any,
    path: str | Path,
    *,
    pixel_size_m: float | None = None,
    fmt: str = "png",
    region_px: tuple[int, int, int, int] | None = None,
    point_px: tuple[int, int] | None = None,
    points_px: Any = None,
) -> Path | None:
    """Write a stretched 8-bit preview with a scale bar. ``None`` if skipped.

    Returns the path written, or ``None`` when Pillow is unavailable — the
    caller should treat that as a missing convenience, not a failed run.

    ``region_px`` is ``(left, top, width, height)`` and ``point_px`` is
    ``(row, col)``, both in pixels of ``image`` as passed. They mark **where
    on the survey the measurement was taken** — the box for a spectrum image,
    the crosshair for a point spectrum.

    ``points_px`` is a sequence of ``(row, col)`` for a run that measured at
    MANY places -- a particle loop taking one spectrum per particle. They are
    numbered in the order given, which is the order the acquisitions appear in
    the archive, so a marker can be matched to its spectrum.

    Without them a survey is only a picture of the area. An operator looking
    at a run a month later cannot tell which part of it the spectrum came
    from, and that is the question they will actually have.
    """
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return None

    import numpy as np

    def _font(px: int):
        """A font sized to the image, falling back to whatever exists.

        The default bitmap font is a fixed ~11 px whatever the image, so a
        label legible on a 512-px survey is unreadable on a 2048-px one -- and
        an index nobody can read cannot be matched to its spectrum, which is
        the only reason it is drawn. ``size=`` needs Pillow 10.1; older
        versions still get the unscaled font rather than an error.
        """
        from PIL import ImageFont

        try:
            return ImageFont.load_default(size=px)
        except TypeError:
            return ImageFont.load_default()

    grey = _to_8bit(image)
    canvas = Image.fromarray(grey).convert("RGB")
    draw = ImageDraw.Draw(canvas)

    height, width = grey.shape
    bar = choose_bar_length(pixel_size_m, width) if pixel_size_m else None

    if bar is not None:
        _length_m, length_px, label = bar
        margin = max(8, width // 40)
        thickness = max(3, height // 120)
        x1 = width - margin
        x0 = x1 - length_px
        y1 = height - margin
        y0 = y1 - thickness

        # Drawn on a dark plate rather than straight onto the image: a white
        # bar over a bright region of a micrograph is invisible, and the one
        # thing a scale bar must never be is unreadable.
        pad = max(4, thickness)
        draw.rectangle(
            [x0 - pad, y0 - pad - 14, x1 + pad, y1 + pad],
            fill=(0, 0, 0),
        )
        draw.rectangle([x0, y0, x1, y1], fill=(255, 255, 255))
        draw.text(
            (x0, y0 - pad - 13), label, fill=(255, 255, 255),
            font=_font(max(11, min(width, height) // 40)),
        )

    # Drawn after the scale bar so a marker near the corner is not hidden by
    # it, and in colour so it cannot be mistaken for image content.
    _MARK = (255, 40, 40)

    if region_px is not None:
        left, top, box_w, box_h = (int(v) for v in region_px)
        outline = max(1, min(width, height) // 200)
        draw.rectangle(
            [left, top, left + box_w - 1, top + box_h - 1],
            outline=_MARK,
            width=outline,
        )
        # A 16x16 map inside a 128x128 survey is a small box; label it so the
        # picture says what it is without a caption.
        draw.text((left, max(0, top - 12)), f"{box_w}x{box_h}", fill=_MARK)

    if points_px is not None:
        marks = [(int(p[0]), int(p[1])) for p in points_px]
        radius = max(3, min(width, height) // 60)
        outline = max(1, min(width, height) // 250)
        for index, (row, col) in enumerate(marks):
            # A RING, not a crosshair. With many markers a crosshair's arms
            # cross neighbouring particles and it stops being clear which
            # number belongs to which; a ring encloses its own and nothing
            # else. Unfilled, so the particle stays visible inside it.
            draw.ellipse(
                [col - radius, row - radius, col + radius, row + radius],
                outline=_MARK,
                width=outline,
            )
            # Numbered in acquisition order, so the picture indexes the
            # spectra: marker 2 is the third acquisition in the archive.
            label = _font(max(12, min(width, height) // 32))
            # Placed outside the ring, and on a dark plate for the same reason
            # the scale bar has one: a red digit on a bright particle is
            # unreadable exactly where the particles are brightest.
            tx, ty = col + radius + 3, row - radius
            box = draw.textbbox((tx, ty), str(index), font=label)
            draw.rectangle(
                [box[0] - 2, box[1] - 1, box[2] + 2, box[3] + 1], fill=(0, 0, 0)
            )
            draw.text((tx, ty), str(index), fill=_MARK, font=label)

    if point_px is not None:
        row, col = int(point_px[0]), int(point_px[1])
        arm = max(4, min(width, height) // 25)
        gap = max(2, arm // 3)
        thickness = max(1, min(width, height) // 250)
        # A cross with a gap at the centre: a filled marker hides the very
        # pixel it is pointing at, which is the one being asked about.
        for x0, y0, x1, y1 in (
            (col - arm, row, col - gap, row),
            (col + gap, row, col + arm, row),
            (col, row - arm, col, row - gap),
            (col, row + gap, col, row + arm),
        ):
            draw.line([x0, y0, x1, y1], fill=_MARK, width=thickness)

    target = Path(path)
    canvas.save(target, format=fmt.upper() if fmt.lower() != "tiff" else "TIFF")
    return target


def write_map_preview(
    image: Any,
    cube: Any,
    path: str | Path,
    *,
    pixel_size_m: float | None = None,
    fmt: str = "png",
) -> Path | None:
    """Quick-look for a spectrum image: survey beside the summed counts.

    Matplotlib Agg without pyplot, so no global state and no display needed
    on a kernel. Returns None when matplotlib is absent, mirroring the
    Pillow-less path of the plain preview — a preview is an offer, never a
    requirement.
    """
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from matplotlib.patches import Rectangle
    except ImportError:
        return None

    import numpy as np

    counts = np.asarray(cube, dtype=np.float64)
    while counts.ndim > 2:
        counts = counts.sum(axis=-1)

    survey = _to_8bit(image) if image is not None else None
    panels: list[tuple[str, Any, str]] = []
    if survey is not None:
        panels.append(("HAADF survey", survey, "gray"))
    panels.append(("EDS total counts", counts, "inferno"))

    figure = Figure(figsize=(4.4 * len(panels), 4.6), dpi=140)
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, len(panels), squeeze=False)[0]

    for axis, (title, data, cmap) in zip(axes, panels):
        rendered = axis.imshow(data, cmap=cmap, interpolation="nearest")
        axis.set_title(title, fontsize=10)
        axis.set_xticks([])
        axis.set_yticks([])
        if cmap != "gray":
            bar = figure.colorbar(rendered, ax=axis, fraction=0.046, pad=0.04)
            bar.ax.tick_params(labelsize=7)

    if survey is not None and pixel_size_m:
        height, width = survey.shape
        bar = choose_bar_length(pixel_size_m, width)
        if bar is not None:
            _length_m, length_px, label = bar
            margin = max(4, width // 25)
            thickness = max(2, height // 100)
            x0 = width - margin - length_px
            y0 = height - margin - thickness
            axes[0].add_patch(
                Rectangle((x0, y0), length_px, thickness, color="white")
            )
            axes[0].text(
                x0,
                y0 - thickness,
                label,
                color="white",
                fontsize=8,
                va="bottom",
            )

    target = Path(path)
    figure.tight_layout()
    figure.savefig(target, format=fmt.lower())
    return target
