"""Coarse cross-correlation pre-alignment of a tilt stack.

The on-scope teach + beam-shift tracking keeps the feature *in frame*; it does
not make the frames pixel-aligned. The deliverable for reconstruction is a
*roughly aligned* stack, which is a post-processing product: cross-correlate
**adjacent** frames (the reliable regime — a distant/fixed reference is garbage
under foreshortening, per the recentering diagnosis), cumulate the per-step
shifts from an anchor frame, and shift every frame into common register.

This is the analogue of IMOD's coarse ``tiltxcorr`` pre-alignment; AreTomo/IMOD
then refine it. We deliberately do only the rough pass — never fiducial or
projection-matched alignment, which the reconstruction package does better.

Correlation is done on lightly-filtered copies (Hann window + high-pass) to
suppress the DC ramp and edge effects that bias the phase-correlation peak; the
measured shifts are applied to the *original* images.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from .._optional import missing

try:
    from scipy.ndimage import gaussian_filter
    from scipy.ndimage import shift as ndshift
    from skimage.registration import phase_cross_correlation
except ImportError as exc:  # pragma: no cover - covered by the core-only CI job
    raise missing("Tilt-stack alignment", exc) from exc


@dataclass(slots=True)
class StackAlignment:
    """Result of a coarse adjacent-correlation pre-alignment."""

    anchor_index: int
    pairwise_px: np.ndarray          # (N,2) per-step (row,col); [i] aligns frame i to i-1, 0 at anchor
    cumulative_px: np.ndarray        # (N,2) shift applied to each frame (row,col)
    cumulative_m: Optional[np.ndarray]  # (N,2) cumulative shift in metres (if pixel size given)
    aligned: Optional[np.ndarray]    # (N,H,W) shifted stack, or None if apply=False


def _prep(img: np.ndarray, window: bool, highpass_sigma: Optional[float]) -> np.ndarray:
    a = np.asarray(img, dtype=float)
    if highpass_sigma:
        a = a - gaussian_filter(a, float(highpass_sigma))
    if window:
        h = np.hanning(a.shape[0])[:, None] * np.hanning(a.shape[1])[None, :]
        a = a * h
    return a


def align_tilt_stack(
    images: Sequence[np.ndarray],
    *,
    pixel_size_m: Optional[float] = None,
    alphas: Optional[Sequence[float]] = None,
    anchor: Optional[int] = None,
    upsample_factor: int = 100,
    window: bool = True,
    highpass_sigma: Optional[float] = 3.0,
    apply: bool = True,
    shift_mode: str = "nearest",
    max_step_px: Optional[float] = None,
) -> StackAlignment:
    """Coarse-align a tilt stack by cumulative adjacent cross-correlation.

    ``images`` are 2-D arrays in tilt order. The anchor frame (held fixed) is the
    one nearest zero tilt when ``alphas`` is given, else the middle frame, else
    ``anchor``. Adjacent pairs are phase-correlated; shifts cumulate outward from
    the anchor and are applied with :func:`scipy.ndimage.shift` (``shift_mode``
    edge handling) when ``apply``.

    ``max_step_px``: if a single pairwise step exceeds this, it is treated as a
    failed correlation, **zeroed**, and reported (a bad step would otherwise
    smear the whole downstream cumulative). Inspect ``pairwise_px`` to review.
    Returns a :class:`StackAlignment`.
    """
    imgs = [np.asarray(im, dtype=float) for im in images]
    n = len(imgs)
    if n == 0:
        raise ValueError("no images to align")
    if anchor is None:
        anchor = int(np.argmin(np.abs(np.asarray(alphas, float)))) if alphas is not None else n // 2
    anchor = int(anchor)

    prepped = [_prep(im, window, highpass_sigma) for im in imgs]

    pairwise = np.zeros((n, 2))
    for i in range(1, n):
        s, _err, _phase = phase_cross_correlation(
            prepped[i - 1], prepped[i], upsample_factor=upsample_factor
        )
        s = np.asarray(s, dtype=float)  # (row, col): shift to align img[i] onto img[i-1]
        if max_step_px is not None and float(np.hypot(*s)) > max_step_px:
            print(f"  [warn] pairwise step {i}: |{np.hypot(*s):.1f}| px exceeds "
                  f"{max_step_px:.0f} px — zeroing (likely a bad correlation).")
            s = np.zeros(2)
        pairwise[i] = s

    cumulative = np.zeros((n, 2))
    for i in range(anchor + 1, n):
        cumulative[i] = cumulative[i - 1] + pairwise[i]
    for i in range(anchor - 1, -1, -1):
        cumulative[i] = cumulative[i + 1] - pairwise[i + 1]

    aligned = None
    if apply:
        aligned = np.stack([
            ndshift(im, tuple(cumulative[i]), order=1, mode=shift_mode)
            for i, im in enumerate(imgs)
        ])

    cumulative_m = cumulative * float(pixel_size_m) if pixel_size_m is not None else None
    return StackAlignment(
        anchor_index=anchor,
        pairwise_px=pairwise,
        cumulative_px=cumulative,
        cumulative_m=cumulative_m,
        aligned=aligned,
    )


def align_tracked_result(result, **kwargs) -> StackAlignment:
    """Coarse-align the HAADF stack from a ``TrackedSeriesResult`` (or any object
    with ``.acquisitions`` exposing ``.haadf.image`` and ``.alpha_rad``)."""
    accs = result.acquisitions
    images = [a.haadf.image for a in accs]
    alphas = [a.alpha_rad for a in accs]
    px = accs[0].haadf.pixel_size_m if accs else None
    kwargs.setdefault("alphas", alphas)
    kwargs.setdefault("pixel_size_m", px)
    return align_tilt_stack(images, **kwargs)


def save_aligned_stack(
    alignment: StackAlignment,
    path: str,
    *,
    pixel_size_m: Optional[float] = None,
    alphas_deg: Optional[Sequence[float]] = None,
) -> str:
    """Save the aligned stack + shift table. Writes MRC if ``mrcfile`` is
    installed and ``path`` ends in ``.mrc``; otherwise ``.npy`` + a ``.shifts.csv``.
    Returns the stack path written."""
    if alignment.aligned is None:
        raise ValueError("alignment has no applied stack (align with apply=True)")
    stack = alignment.aligned.astype(np.float32)

    wrote = path
    if path.endswith(".mrc"):
        try:
            import mrcfile  # type: ignore
        except ImportError as exc:  # pragma: no cover - env dependent
            raise ImportError("mrcfile not installed; use a .npy path or `pip install mrcfile`.") from exc
        with mrcfile.new(path, overwrite=True) as m:
            m.set_data(stack)
            if pixel_size_m is not None:
                m.voxel_size = float(pixel_size_m) * 1e10  # Angstrom
    else:
        if not path.endswith(".npy"):
            wrote = path + ".npy"
        np.save(wrote, stack)

    # shift table alongside
    csv = (wrote.rsplit(".", 1)[0]) + ".shifts.csv"
    hdr_cols = ["index", "alpha_deg", "cum_row_px", "cum_col_px"]
    rows = []
    for i in range(len(alignment.cumulative_px)):
        a = "" if alphas_deg is None else f"{alphas_deg[i]:.2f}"
        rows.append(f"{i},{a},{alignment.cumulative_px[i,0]:.3f},{alignment.cumulative_px[i,1]:.3f}")
    with open(csv, "w") as f:
        f.write(",".join(hdr_cols) + "\n" + "\n".join(rows) + "\n")
    return wrote
