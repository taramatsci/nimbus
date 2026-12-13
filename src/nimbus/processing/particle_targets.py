"""Particles found in a survey, each with a scan box: targets for any per-particle scan.

General building blocks, not a workflow (user, 2026-12-13): a notebook finds
particles with ``find_particle_targets``, shows them with ``plot_targets``,
the operator confirms, and the notebook passes each ``box`` to whichever
acquisition it runs (``run_lut_4dstem(region_px=box)`` for 4D-STEM). The
choices -- which particles, in what order, what to do when one fails --
stay in the notebook.

The box is sized from the particle (user, 2026-12-13): LoG returns a blob's
sigma, and a disc's edge sits at about sigma * sqrt(2).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

#: LoG sigma -> disc radius.
SIGMA_TO_RADIUS = math.sqrt(2.0)

#: The particle loop's LoG settings; what a notebook starts from.
DEFAULT_DETECTION = dict(min_sigma=1.0, max_sigma=50.0, num_sigma=10, threshold=0.2,
                         overlap=0.5)


@dataclass
class ParticleTarget:
    """One found particle, in survey pixels, and the box a scan over it covers."""

    index: int
    row: float
    col: float
    sigma_px: float
    radius_px: float
    #: ``(top, left, height, width)``, or None when not scannable (see ``note``).
    box: Optional[tuple[int, int, int, int]]
    #: Why there is no box, or what was changed to make one.
    note: Optional[str] = None


def particle_box(row: float, col: float, radius_px: float, shape: tuple[int, int],
                 scan_shape: tuple[int, int], *, box_scale: float = 1.5,
                 margin_px: int = 4) -> tuple[Optional[tuple[int, int, int, int]], Optional[str]]:
    """A square box over a particle: half-width ``box_scale`` x radius + margin.

    Clipped at the survey's edge (and said so). Refused when the box has fewer
    survey pixels across than the scan has points: a 10x10 over a 6-pixel box
    resamples the survey, it does not scan the particle.
    """
    half = box_scale * radius_px + margin_px
    top, left = int(math.floor(row - half)), int(math.floor(col - half))
    bottom, right = int(math.ceil(row + half)) + 1, int(math.ceil(col + half)) + 1
    clipped = top < 0 or left < 0 or bottom > shape[0] or right > shape[1]
    top, left = max(0, top), max(0, left)
    bottom, right = min(shape[0], bottom), min(shape[1], right)
    height, width = bottom - top, right - left
    if height < scan_shape[0] or width < scan_shape[1]:
        return None, (f"box {height}x{width} px is smaller than the {scan_shape[0]}x"
                      f"{scan_shape[1]} scan" + (" (clipped at the survey edge)"
                                                 if clipped else ""))
    return (top, left, height, width), (
        "clipped at the survey edge: the particle is off-centre in its box" if clipped else None)


def targets_from_blobs(blobs: list[tuple[float, float, float]], shape: tuple[int, int],
                       scan_shape: Optional[tuple[int, int]], *, box_scale: float = 1.5,
                       margin_px: int = 4) -> list[ParticleTarget]:
    """``(row, col, sigma)`` blobs -> numbered targets with boxes.

    ``scan_shape=None``: points only (a spectrum or a pattern per particle), no boxes.
    """
    targets = []
    for i, (row, col, sigma) in enumerate(blobs):
        radius = float(sigma) * SIGMA_TO_RADIUS
        box, note = (None, None) if scan_shape is None else particle_box(
            row, col, radius, shape, scan_shape, box_scale=box_scale, margin_px=margin_px)
        targets.append(ParticleTarget(index=i, row=float(row), col=float(col),
                                      sigma_px=float(sigma), radius_px=radius, box=box,
                                      note=note))
    return targets


def find_particle_targets(image: np.ndarray, scan_shape: Optional[tuple[int, int]], *,
                          box_scale: float = 1.5, margin_px: int = 4,
                          detection: Optional[dict[str, Any]] = None) -> list[ParticleTarget]:
    """LoG particles in ``image`` (``ParticleFinding``), each with its scan box.

    ``scan_shape=None`` finds the particles without boxes, for a workflow that
    takes one acquisition at each particle's centre (``row``, ``col``).
    """
    from .particle_finding import ParticleFinding

    image = np.asarray(image, dtype=float)
    blobs = ParticleFinding(image).log_blob_detection(**{**DEFAULT_DETECTION,
                                                         **(detection or {})})
    return targets_from_blobs(blobs, image.shape, scan_shape, box_scale=box_scale,
                              margin_px=margin_px)


def scannable(targets: list[ParticleTarget]) -> list[int]:
    """The numbers of every target that has a box: the program's proposal."""
    return [t.index for t in targets if t.box is not None]


def describe_targets(targets: list[ParticleTarget]) -> str:
    lines = [" #    row    col  radius  box (top,left,h,w)"]
    for t in targets:
        box = "--" if t.box is None else ",".join(str(v) for v in t.box)
        lines.append(f"{t.index:>2} {t.row:6.1f} {t.col:6.1f} {t.radius_px:6.1f}  {box}"
                     + (f"   ({t.note})" if t.note else ""))
    return "\n".join(lines)


def plot_targets(image: np.ndarray, targets: list[ParticleTarget], *,
                 chosen: Optional[list[int]] = None, ax: Any = None) -> Any:
    """The survey with each target numbered, its circle and its box.

    Green: chosen (every scannable one when ``chosen`` is None); orange:
    scannable, not chosen; grey: neither (no box, not chosen).
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(np.asarray(image), cmap="gray")
    picked = set(scannable(targets) if chosen is None else chosen)
    for t in targets:
        colour = ("tab:green" if t.index in picked
                  else "tab:gray" if t.box is None else "tab:orange")
        ax.add_patch(Circle((t.col, t.row), t.radius_px, fill=False, color=colour, lw=1))
        if t.box is not None:
            top, left, h, w = t.box
            ax.add_patch(Rectangle((left - 0.5, top - 0.5), w, h, fill=False, color=colour,
                                   lw=1, ls="--"))
        ax.annotate(str(t.index), (t.col, t.row), color=colour, fontsize=10, ha="center",
                    va="center", weight="bold")
    ax.set_title(f"{len(targets)} found; green = chosen")
    ax.set_axis_off()
    return ax
