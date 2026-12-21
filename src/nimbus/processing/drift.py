"""How far the specimen has moved between two surveys of the same field.

Used by point-by-point 4D-STEM to correct beam positions for drift during a
long scan. numpy only.

**The confidence is not the correlation peak.** The F200 notes record both
ways that goes wrong: phase correlation scored 0.0618 on a real displacement
that normalised cross-correlation put at 0.513, and a self-test that rolls an
image and recovers the roll passes on pure noise (1.0000). So the shift is
*found* with phase correlation (low-passed at the smoothing scale), and *judged* by the normalised
cross-correlation of the two images over their actual overlap at that shift --
which is near zero for noise and near one for a real, unchanged field.

**Judged on the smoothed overlap** (F200, 2026-12-18): on 20 µs MDP surveys the
raw, pixel-by-pixel NCC of the *same* field was 0.31-0.38, below the 0.5 bar
every caller uses, although the shifts found agreed to ±0.3 px; shot noise
dominates single pixels. Smoothed by :data:`SMOOTH_SIGMA_PX` the same field
scored 0.80-0.92 and a wrong shift at most 0.45 (median 0). The raw NCC is kept
as ``raw_confidence``.

**A periodic specimen is ambiguous** (same data, Au cross-grating): a shift off by
one lattice vector scored 0.73-0.80 smoothed, against 0.91 at the true shift. So
the best few candidate shifts of the phase correlation are each judged, the best
is taken, and the runner-up is recorded; when it comes within
:data:`AMBIGUITY_MARGIN` the result is ``ambiguous`` and says so in ``reasons``.
It is not refused: the callers decide (user, 2026-12-20: record and warn).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: Gaussian smoothing (pixels) of both surveys before the match is judged.
SMOOTH_SIGMA_PX = 2.0
#: Candidate shifts judged on the overlap: the phase correlation's highest
#: peaks (it finds the shift) plus those of the smoothed surveys' plain
#: cross-correlation (it shows a periodic specimen's lattice, which the
#: phase correlation of noisy surveys often does not).
CANDIDATES = 5
LATTICE_CANDIDATES = 10
#: Candidates closer than this (pixels) to the shift found, or to each other,
#: are the same match (12-18: shifts 8-24 px off scored at most 0.45).
CANDIDATE_SEPARATION_PX = 4 * SMOOTH_SIGMA_PX
#: The runner-up within this much of the best confidence: ``ambiguous``. The
#: 12-18 grating had 0.91 vs 0.80; non-periodic shifts scored at most 0.45.
AMBIGUITY_MARGIN = 0.2


@dataclass(frozen=True)
class Drift:
    #: Shift of the new image relative to the reference, pixels (rows, cols):
    #: a feature at (r, c) in the reference is at (r + d_row, c + d_col) now.
    d_row: float
    d_col: float
    #: Normalised cross-correlation over the overlap at that shift, 0..1.
    confidence: float
    reasons: tuple[str, ...] = ()
    #: The NCC of the raw (unsmoothed) overlap, as judged before 2026-12-20.
    raw_confidence: float | None = None
    #: The best other candidate shift and its confidence, or None if none.
    runner_up_shift: tuple[int, int] | None = None
    runner_up_confidence: float | None = None
    #: The runner-up came within ``AMBIGUITY_MARGIN``: e.g. one period off on
    #: a periodic specimen. Recorded and warned about, not refused here.
    ambiguous: bool = False


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    denom = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / denom) if denom > 0 else 0.0


def _smooth(image: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian, reflected at the edges (numpy only)."""
    radius = max(1, int(round(3 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()
    out = np.pad(np.asarray(image, dtype=float), radius, mode="reflect")
    rows, cols = image.shape
    out = sum(w * out[i:i + rows, :] for i, w in enumerate(kernel))
    return sum(w * out[:, i:i + cols] for i, w in enumerate(kernel))


def _overlap(ref: np.ndarray, img: np.ndarray, r: int, c: int) -> tuple[np.ndarray, np.ndarray]:
    rows, cols = ref.shape
    return (ref[max(0, -r):rows - max(0, r), max(0, -c):cols - max(0, c)],
            img[max(0, r):rows - max(0, -r), max(0, c):cols - max(0, -c)])


def _judge(ref: np.ndarray, img: np.ndarray, r: int, c: int) -> float:
    a, b = _overlap(ref, img, r, c)
    return max(0.0, _ncc(a, b)) if a.size > 16 else 0.0


def _candidates(corr: np.ndarray, n: int, separation: float) -> list[tuple[int, int]]:
    """The ``n`` highest local maxima of ``corr``, at least ``separation`` apart (circularly)."""
    rows, cols = corr.shape
    peak = np.ones(corr.shape, dtype=bool)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr or dc:
                peak &= corr >= np.roll(corr, (dr, dc), axis=(0, 1))
    flat = np.flatnonzero(peak)
    flat = flat[np.argsort(corr.ravel()[flat])[::-1]]
    found: list[tuple[int, int]] = []
    for index in flat:
        r, c = divmod(int(index), cols)
        if all(min(abs(r - q[0]), rows - abs(r - q[0])) ** 2
               + min(abs(c - q[1]), cols - abs(c - q[1])) ** 2 >= separation ** 2
               for q in found):
            found.append((r, c))
            if len(found) == n:
                break
    return found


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
    # Low-passed at the smoothing scale: whitening gives the noise at high
    # frequencies the same weight as the field, and on a sparse field under
    # survey noise the plain phase correlation found the wrong shift 17 times
    # in 20 (synthetic, 2026-12-20); low-passed, 0 in 20. The 12-18 F200 shifts
    # moved by at most 0.4 px.
    fr = np.fft.fftfreq(rows)[:, None]
    fc = np.fft.fftfreq(cols)[None, :]
    cross *= np.exp(-2 * np.pi ** 2 * SMOOTH_SIGMA_PX ** 2 * (fr ** 2 + fc ** 2))
    corr = np.real(np.fft.ifft2(cross))

    # Judge the best few peaks on the smoothed overlap and keep the best.
    ref_s, img_s = _smooth(ref, SMOOTH_SIGMA_PX), _smooth(img, SMOOTH_SIGMA_PX)

    def signed(p: tuple[int, int]) -> tuple[int, int]:
        return tuple(int(v) if v <= n // 2 else int(v) - n  # type: ignore[return-value]
                     for v, n in zip(p, corr.shape))

    fa_s = np.fft.fft2((ref_s - ref_s.mean()) * window)
    fb_s = np.fft.fft2((img_s - img_s.mean()) * window)
    plain = np.real(np.fft.ifft2(fb_s * np.conj(fa_s)))
    # The shift is the phase correlation's peak: precise. Smoothing broadens
    # the match, so it judges the shift but never moves it (a candidate a few
    # pixels off scores as well as the true one).
    peak = np.unravel_index(int(np.argmax(corr)), corr.shape)
    peak = (int(peak[0]), int(peak[1]))
    shift = list(signed(peak))
    confidence = _judge(ref_s, img_s, shift[0], shift[1])

    def apart(q: tuple[int, int]) -> bool:
        dr = min(abs(q[0] - peak[0]), rows - abs(q[0] - peak[0]))
        dc = min(abs(q[1] - peak[1]), cols - abs(q[1] - peak[1]))
        return dr * dr + dc * dc >= CANDIDATE_SEPARATION_PX ** 2

    others = [q for q in (_candidates(corr, CANDIDATES + 1, CANDIDATE_SEPARATION_PX)
                          + _candidates(plain, LATTICE_CANDIDATES, CANDIDATE_SEPARATION_PX))
              if apart(q)]
    judged = sorted(((_judge(ref_s, img_s, *signed(q)), q) for q in set(others)),
                    key=lambda t: -t[0])
    runner = judged[0] if judged else None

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
    far = abs(shift[0]) > max_shift_fraction * rows or abs(shift[1]) > max_shift_fraction * cols
    if far:
        reasons.append("shift larger than a quarter of the field: little overlap to trust")
    if confidence < 0.5:
        reasons.append(f"the two surveys match poorly at this shift (NCC {confidence:.2f}, "
                       f"smoothed by {SMOOTH_SIGMA_PX:g} px)")
    ambiguous = runner is not None and confidence >= 0.5 \
        and runner[0] >= confidence - AMBIGUITY_MARGIN
    better = runner is not None and runner[0] > confidence
    if ambiguous:
        r_shift = signed(runner[1])
        reasons.append(
            f"ambiguous: a shift of ({r_shift[0]:+d}, {r_shift[1]:+d}) px matches almost as well "
            f"({runner[0]:.2f} vs {confidence:.2f}); on a periodic specimen this is one period off"
            + (": it matches BETTER than the shift used" if better else ""))
    if far:
        confidence *= 0.5
    raw = _judge(ref, img, shift[0], shift[1])
    return Drift(float(d_row), float(d_col), float(confidence), tuple(reasons),
                 raw_confidence=float(raw),
                 runner_up_shift=None if runner is None else signed(runner[1]),
                 runner_up_confidence=None if runner is None else float(runner[0]),
                 ambiguous=bool(ambiguous))


def drift_record(drift: Drift) -> dict:
    """The judging fields of a :class:`Drift`, JSON-able, for a run's record."""
    return {
        "confidence": float(drift.confidence),
        "confidence_method": f"NCC of the overlap, both smoothed by {SMOOTH_SIGMA_PX:g} px",
        "raw_confidence": None if drift.raw_confidence is None else float(drift.raw_confidence),
        "runner_up_shift_px": None if drift.runner_up_shift is None else list(drift.runner_up_shift),
        "runner_up_confidence": (None if drift.runner_up_confidence is None
                                 else float(drift.runner_up_confidence)),
        "ambiguous": bool(drift.ambiguous),
        "reasons": list(drift.reasons),
    }


def ambiguity_warning(drift: Drift, what: str) -> str | None:
    """One line for the operator when ``drift`` is ambiguous, else None."""
    if not drift.ambiguous:
        return None
    r, c = drift.runner_up_shift or (0, 0)
    return (f"{what}: registered at ({drift.d_row:+.1f}, {drift.d_col:+.1f}) px "
            f"(confidence {drift.confidence:.2f}), but a shift of ({r:+d}, {c:+d}) px matches "
            f"almost as well ({drift.runner_up_confidence:.2f}). On a periodic specimen that is "
            "one period away: check the field before trusting the placement.")
