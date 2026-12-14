"""Pure-numpy coordinate helpers shared across acquisition code.

Kept dependency-free (only the standard library + the rotation convention) so
both procedures and experiments can import it without pulling in heavy optional
deps like scikit-image.
"""

from __future__ import annotations


def pixel_to_beam_position_m(
    pixel: tuple[int, int],
    shape: tuple[int, int],
    pixel_size_m: float,
    rot90_k: int = 0,
) -> tuple[float, float]:
    """Convert a ``(row, col)`` pixel in the *displayed* HAADF image to
    ``(beam_x_m, beam_y_m)`` in server coordinates, accounting for the
    ``rot90_k`` rotation applied to the raw image at acquire-time.

    Server convention (un-rotated frame): ``beam_x_m`` is the row direction,
    ``beam_y_m`` is the col direction; both measured from the image centre.
    """
    row, col = pixel
    rows_post, cols_post = shape
    k = rot90_k % 4

    if k == 0:
        row_orig, col_orig = row, col
        rows_orig, cols_orig = rows_post, cols_post
    elif k == 1:
        rows_orig, cols_orig = cols_post, rows_post
        row_orig = col
        col_orig = cols_orig - 1 - row
    elif k == 2:
        rows_orig, cols_orig = rows_post, cols_post
        row_orig = rows_orig - 1 - row
        col_orig = cols_orig - 1 - col
    else:  # k == 3
        rows_orig, cols_orig = cols_post, rows_post
        row_orig = rows_orig - 1 - col
        col_orig = row

    beam_x_m = (row_orig - rows_orig / 2.0) * pixel_size_m
    beam_y_m = (col_orig - cols_orig / 2.0) * pixel_size_m
    return float(beam_x_m), float(beam_y_m)


def pixel_to_normalised(
    pixel: tuple[int, int],
    shape: tuple[int, int],
    rot90_k: int = 0,
) -> tuple[float, float]:
    """A displayed pixel -> ``(x, y)`` as a fraction of the scan field.

    The coordinate space an external scan controller addresses. On JEOL the MDP
    takes a lookup table in normalised ``[-1, 1]``, and this is how a feature
    picked in an image becomes a beam position — without needing the pixel
    calibration that ``pixel_to_beam_position_m`` requires, and which is a
    separate unmeasured quantity on that controller.

    ``normalised_axis`` is **imported rather than reimplemented**. The server
    builds its lookup table with it, and a client that computed the same
    quantity a second way would agree until one of them was edited. The
    dependency runs this way only: the server may not import from the rest of
    nimbus, but the client may import from the server package, and the control
    PC has all of it.

    ``rot90_k`` undoes the rotation applied to the frame at acquire time, the
    same way ``pixel_to_beam_position_m`` does, so a pixel picked in the
    *displayed* image maps to where the beam has to go.
    """
    from ..servers.lutscan import normalised_axis

    row, col = pixel
    rows_post, cols_post = shape
    k = rot90_k % 4

    if k == 0:
        row_orig, col_orig = row, col
        rows_orig, cols_orig = rows_post, cols_post
    elif k == 1:
        rows_orig, cols_orig = cols_post, rows_post
        row_orig = col
        col_orig = cols_orig - 1 - row
    elif k == 2:
        rows_orig, cols_orig = rows_post, cols_post
        row_orig = rows_orig - 1 - row
        col_orig = cols_orig - 1 - col
    else:
        rows_orig, cols_orig = cols_post, rows_post
        row_orig = rows_orig - 1 - col
        col_orig = row

    # x runs along columns and y along rows, matching the lookup table's own
    # [x, y] entries — x varies fastest within a raster row.
    return (
        normalised_axis(col_orig, cols_orig),
        normalised_axis(row_orig, rows_orig),
    )


def rotate_region_px(
    region: tuple[int, int, int, int],
    survey_shape: tuple[int, int],
    rot90_k: int,
) -> tuple[int, int, int, int]:
    """Carry a ``(left, top, width, height)`` box through ``np.rot90``.

    An EDS map's region is expressed in the *raw* survey's pixels, but the
    companion HAADF is rotated by ``rot90_k`` before anyone sees it. Drawing
    the raw box on the rotated image puts it somewhere else entirely — and it
    would look plausible, which is the dangerous part.

    ``survey_shape`` is the raw ``(rows, cols)``, before rotation.
    """
    left, top, width, height = (int(v) for v in region)
    rows, cols = int(survey_shape[0]), int(survey_shape[1])
    k = int(rot90_k) % 4
    if k == 0:
        return left, top, width, height
    if k == 1:
        # np.rot90(m)[i, j] == m[j, cols - 1 - i]: a column becomes a row.
        return top, cols - left - width, height, width
    if k == 2:
        return cols - left - width, rows - top - height, width, height
    return rows - top - height, left, height, width


def normalised_to_pixel(
    fraction: tuple[float, float],
    shape: tuple[int, int],
    rot90_k: int = 0,
) -> tuple[int, int]:
    """``(x, y)`` in ``[-1, 1]`` -> the ``(row, col)`` it came from.

    The inverse of :func:`pixel_to_normalised`, and the reason a point EDS
    spectrum can be shown as a marker on its own survey: the beam position is
    recorded as a fraction of the scan field, and a preview needs a pixel.

    Round-trips with ``pixel_to_normalised`` for every pixel of a frame; the
    tests assert that rather than trusting the algebra.
    """
    x, y = float(fraction[0]), float(fraction[1])
    rows_post, cols_post = int(shape[0]), int(shape[1])
    k = int(rot90_k) % 4

    rows_orig, cols_orig = (
        (rows_post, cols_post) if k in (0, 2) else (cols_post, rows_post)
    )

    # normalised_axis is ``-1 + 2 * index / count`` — a LEFT-EDGE convention
    # spanning [-1, 1) and dividing by ``count``, not ``count - 1``. Inverting
    # it as though the axis were pixel-centred puts every point half a pixel
    # out and lands the last column outside the frame entirely.
    def _index(value: float, n: int) -> int:
        return int(round((value + 1.0) * n / 2.0))

    col_orig = _index(x, cols_orig)
    row_orig = _index(y, rows_orig)

    if k == 0:
        return row_orig, col_orig
    if k == 1:
        return cols_orig - 1 - col_orig, row_orig
    if k == 2:
        return rows_orig - 1 - row_orig, cols_orig - 1 - col_orig
    return col_orig, rows_orig - 1 - row_orig
