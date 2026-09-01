"""Software-rastered EDS map (spectrum imaging) workflow.

This is the client-side raster: acquire a companion HAADF survey, then step a
grid of beam positions across that field of view and acquire one EDS spectrum
per position via the existing ``acquire_eds`` route. The result is a
hyperspectral cube ``(rows, cols, channels)`` registered to the HAADF.

Mechanism A in the EDS-mapping design. It needs only ``STEMImager +
EDSSpectrometer`` (no new client/server code) and therefore runs unchanged on
``MockMicroscope``. The faster, server-driven alternative is
``TFSMicroscopeBase.acquire_eds_map`` (mechanism B), which satisfies the same
``EDSMap`` contract via a single TIA ``AcquireSet``.

Trade-off: one ZMQ round-trip per pixel makes this slower and more drift-prone
than the native path; the companion HAADF is what a later drift-correction
pass would key off.
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from tqdm.auto import tqdm

from ..microscopes.capabilities import EDSSpectrometer, STEMImager
from ..microscopes.geometry import pixel_to_beam_position_m
from ..microscopes.types import EDSMap


def eds_map_scan(
    microscope: STEMImager,  # also requires EDSSpectrometer
    *,
    scan_shape: tuple[int, int],
    eds_dwell: float,
    haadf_dwell: float,
    haadf_shape: tuple[int, int] = (512, 512),
    offset: tuple[float, float] = (0.0, 0.0),
    dispersion_index: int | None = None,
    spot_size: int | None = None,
    on_progress: Optional[Callable[[int, int], None]] = None,
) -> EDSMap:
    """Acquire an EDS map by stepping the beam over a grid, client-side.

    Parameters
    ----------
    microscope
        Anything satisfying ``acquire_haadf`` + ``acquire_eds`` (i.e.
        ``STEMImager + EDSSpectrometer``).
    scan_shape
        ``(rows, cols)`` of the spectrum image — the number of EDS positions.
    eds_dwell
        Per-position EDS integration time (seconds).
    haadf_dwell, haadf_shape, offset
        Companion HAADF survey parameters; the EDS grid is laid out across
        this survey's field of view so the map stays registered to it.
    dispersion_index, spot_size
        EDS settings forwarded to ``acquire_eds``; ``None`` lets the
        microscope fall back to its own defaults.
    on_progress
        Called as ``on_progress(completed, total)`` after every acquired
        position (mirroring the tilt series' ``on_tilt`` hook). This is how a
        caller stays audible during a long map — the companion relay uses it
        to publish progress and fresh dose state so the kernel is not
        declared lost mid-acquisition. Exceptions from the hook propagate and
        abort the map.

    Returns
    -------
    EDSMap with ``cube`` shaped ``(rows, cols, channels)``.
    """
    if not isinstance(microscope, EDSSpectrometer):
        raise TypeError(
            "eds_map_scan requires a microscope supporting EDSSpectrometer "
            "(acquire_eds)."
        )

    rows, cols = int(scan_shape[0]), int(scan_shape[1])
    if rows < 1 or cols < 1:
        raise ValueError(f"scan_shape must be positive, got {scan_shape!r}")

    # Companion HAADF survey — the spatial reference the map is registered to.
    haadf = microscope.acquire_haadf(haadf_dwell, haadf_shape, offset)

    # Lay the EDS grid across the HAADF field of view by sub-sampling pixel
    # coordinates, then convert each to beam coordinates with the same
    # (rotation-aware) mapping the particle loop uses, so the cube lines up
    # with the survey on both Mock (rot90_k=0) and Themis (rot90_k=1).
    # Taken from the frame, not the instrument: the rotation is a property of
    # the array we just acquired, and this stays correct for a frame that was
    # saved and reloaded.
    rot90_k = haadf.rot90_k
    h, w = haadf.image.shape
    row_px = np.linspace(0, h - 1, rows)
    col_px = np.linspace(0, w - 1, cols)

    beam_positions = np.zeros((rows, cols, 2), dtype=float)
    cube: np.ndarray | None = None
    dispersion_ev = 0.0
    offset_ev = 0.0

    with tqdm(total=rows * cols, desc="EDS map scan") as bar:
        for r in range(rows):
            for c in range(cols):
                beam_x_m, beam_y_m = pixel_to_beam_position_m(
                    (int(round(row_px[r])), int(round(col_px[c]))),
                    haadf.image.shape,
                    haadf.pixel_size_m,
                    rot90_k=rot90_k,
                )
                beam_positions[r, c] = (beam_x_m, beam_y_m)
                spectrum = microscope.acquire_eds(  # type: ignore[union-attr]
                    beam_position=(beam_x_m, beam_y_m),
                    dwell=eds_dwell,
                    dispersion_index=dispersion_index,
                    spot_size=spot_size,
                )
                if cube is None:
                    cube = np.zeros(
                        (rows, cols, spectrum.counts.shape[0]), dtype=np.float32
                    )
                    dispersion_ev = float(spectrum.dispersion_ev)
                    offset_ev = float(spectrum.offset_ev)
                cube[r, c, :] = spectrum.counts
                bar.update(1)
                if on_progress is not None:
                    on_progress(r * cols + c + 1, rows * cols)

    assert cube is not None  # rows*cols >= 1 guaranteed above
    return EDSMap(
        cube=cube,
        dispersion_ev=dispersion_ev,
        offset_ev=offset_ev,
        haadf=haadf,
        beam_positions_m=beam_positions,
        scan_shape=(rows, cols),
    )
