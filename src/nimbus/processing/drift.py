"""How far the specimen has moved between two surveys of the same field.

Used by point-by-point 4D-STEM to correct beam positions for drift during a
long scan. numpy only.

**The confidence is not the correlation peak.** The F200 notes record both
ways that goes wrong: phase correlation scored 0.0618 on a real displacement
that normalised cross-correlation put at 0.513, and a self-test that rolls an
image and recovers the roll passes on pure noise (1.0000). So the shift is
*found* with phase correlation, and *judged* by the normalised
cross-correlation of the two images over their actual overlap at that shift --
which is near zero for noise and near one for a real, unchanged field.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Drift:
    #: Shift of the new image relative to the reference, pixels (rows, cols):
    #: a feature at (r, c) in the reference is at (r + d_row, c + d_col) now.
    d_row: float
    d_col: float
    #: Normalised cross-correlation over the overlap at that shift, 0..1.
    confidence: float
    reasons: tuple[str, ...] = ()


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    denom = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / denom) if denom > 0 else 0.0


def measure_drift(reference: np.ndarray, image: np.ndarray, *,
                  max_shift_fraction: float = 0.25) -> Drift:
    """Integer-pixel shift plus a parabolic sub-pixel refinement."""
    ref = np.asarray(reference, dtype=float)
    img = np.asarray(image, dtype=float)
    if ref.shape != img.shape or ref.ndim != 2:
        raise ValueError(f"need two 2-D images of one shape, got {ref.shape} and {img.shape}")
    rows, cols = ref.shape
    window = np.outer(np.hanning(rows), np.hanning(cols))
    fa = np.fft.fft2((ref - ref.mean()) * window)
    fb = np.fft.fft2((img - img.mean()) * window)
    cross = fb * np.conj(fa)
    cross /= np.abs(cross) + 1e-12
    corr = np.real(np.fft.ifft2(cross))
    peak = np.unravel_index(int(np.argmax(corr)), corr.shape)
    shift = [p if p <= n // 2 else p - n for p, n in zip(peak, corr.shape)]

    sub = []
    for axis, (p, n) in enumerate(zip(peak, corr.shape)):
        idx = list(peak)
        idx[axis] = (p - 1) % n
        lo = corr[tuple(idx)]
        idx[axis] = (p + 1) % n
        hi = corr[tuple(idx)]
        mid = corr[peak]
        denom = lo - 2 * mid + hi
        sub.append(0.5 * (lo - hi) / denom if denom != 0 else 0.0)
    d_row, d_col = shift[0] + sub[0], shift[1] + sub[1]

    reasons: list[str] = []
    if abs(shift[0]) > max_shift_fraction * rows or abs(shift[1]) > max_shift_fraction * cols:
        reasons.append("shift larger than a quarter of the field: little overlap to trust")

    # Judge it on the overlap at the integer shift.
    r, c = shift
    a = ref[max(0, -r):rows - max(0, r), max(0, -c):cols - max(0, c)]
    b = img[max(0, r):rows - max(0, -r), max(0, c):cols - max(0, -c)]
    confidence = max(0.0, _ncc(a, b)) if a.size > 16 else 0.0
    if confidence < 0.5:
        reasons.append(f"the two surveys match poorly at this shift (NCC {confidence:.2f})")
    if reasons and "quarter" in reasons[0]:
        confidence *= 0.5
    return Drift(float(d_row), float(d_col), float(confidence), tuple(reasons))
