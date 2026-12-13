"""HAADF grid-scan / mosaic workflow.

Ported from ``ThemisClient.get_haadf_grid_scan``. Drives any microscope
satisfying ``Tiltable + STEMImager`` (the ``magnification`` argument from
the original signature is dropped — it was unused).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from tqdm.auto import tqdm

from ..microscopes.capabilities import STEMImager, Tiltable


@dataclass(slots=True)
class GridScanResult:
    mosaic: np.ndarray
    pixel_size_m: float
    n_tiles_x: int
    n_tiles_y: int
    tile_shape: tuple[int, int]


def haadf_grid_scan(
    microscope: STEMImager,  # also requires Tiltable; intersection types in py 3.10 are awkward
    *,
    dwell: float,
    shape: tuple[int, int],
    offset: tuple[float, float] = (0.0, 0.0),
    bounds: tuple[tuple[float, float], tuple[float, float]],
    n_tiles_x: int = 3,
    n_tiles_y: int = 3,
    wait_after_move: float = 1.0,
    return_to_start: bool = True,
) -> GridScanResult:
    """Acquire a tiled HAADF mosaic by stepping the stage in XY.

    Parameters
    ----------
    microscope
        Anything with ``acquire_haadf`` + ``move_stage_by`` + ``get_stage_position``.
    bounds
        ``((x_min, x_max), (y_min, y_max))`` in metres, relative to the *initial*
        stage position. The grid spans these.
    n_tiles_x, n_tiles_y
        Number of tiles in X / Y.
    wait_after_move
        Seconds to wait after each stage move (allows mechanical settling).
    return_to_start
        If True, move back to the initial stage position at the end.

    Returns
    -------
    GridScanResult with ``mosaic`` shaped ``(n_tiles_y * tile_h, n_tiles_x * tile_w)``.
    """
    # Type-check that the microscope can also move the stage.
    if not isinstance(microscope, Tiltable):
        raise TypeError(
            "haadf_grid_scan requires a microscope supporting Tiltable "
            "(move_stage_by + get_stage_position)."
        )

    initial = microscope.get_stage_position()
    x0, y0 = initial.x, initial.y

    (x_min, x_max), (y_min, y_max) = bounds
    x_grid = np.linspace(x0 + x_min, x0 + x_max, n_tiles_x)
    y_grid = np.linspace(y0 + y_min, y0 + y_max, n_tiles_y)

    tile_h, tile_w = shape
    mosaic = np.zeros((n_tiles_y * tile_h, n_tiles_x * tile_w), dtype=np.float32)
    pixel_size_m: float | None = None

    with tqdm(total=n_tiles_x * n_tiles_y, desc="HAADF grid scan") as bar:
        for i, y in enumerate(y_grid):
            for j, x in enumerate(x_grid):
                current = microscope.get_stage_position()
                microscope.move_stage_by(dx=float(x - current.x), dy=float(y - current.y))
                time.sleep(wait_after_move)
                frame = microscope.acquire_haadf(dwell, shape, offset)
                if pixel_size_m is None:
                    pixel_size_m = frame.pixel_size_m
                ys, xs = i * tile_h, j * tile_w
                mosaic[ys : ys + tile_h, xs : xs + tile_w] = frame.image
                bar.update(1)

    if return_to_start:
        current = microscope.get_stage_position()
        microscope.move_stage_by(dx=float(x0 - current.x), dy=float(y0 - current.y))
        time.sleep(wait_after_move)

    return GridScanResult(
        mosaic=mosaic,
        pixel_size_m=float(pixel_size_m or 0.0),
        n_tiles_x=n_tiles_x,
        n_tiles_y=n_tiles_y,
        tile_shape=shape,
    )
