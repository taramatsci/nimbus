"""Measurements the quasi-parallel alignment makes from a single image.

Each function turns pixels into a number **and says how far to trust it**:
every result carries a ``confidence`` in ``[0, 1]`` and the ``reasons`` that
lowered it. A controller acts only on a confident measurement; an unconfident
one goes to the operator. The rule this module is built around comes from the
F200 notes: a self-test that rolls an image and recovers the roll is vacuous,
because pure noise passes it too. So every test here includes pure noise, and
pure noise must come back with low confidence.

numpy only, so it runs wherever frames do.

**How unconfident is noise?** Measured over 200 Poisson-noise frames per
level, 1 to 1000 counts per pixel, 256x256: :func:`locate_spot` and
:func:`measure_disc` never exceeded 0.03; :func:`sharpness` had a median near
0, a 95th percentile below 0.17 and a maximum of 0.28 (at 1 count per pixel,
where the noise estimate itself varies by ~6%). So a controller should act
only on a confidence of **0.5 or more**; the tests hold these bounds.

What is measured, and where it is used in the SOP:

- :func:`locate_spot` -- the probe in ALIGN (6.2, 6.4): centre, size, shape.
- :func:`through_focus_shift` -- how far the probe moves between two focus
  settings (6.2 tilt/shift; 6.6 aperture check, OLf rocked with the small aperture in).
- :func:`measure_disc` -- the transmitted disc in MAG (6.5, centring with
  PLA) and its diameter for the convergence angle (6.9).
- :func:`sharpness` -- HAADF sharpness for focusing with CL3 (6.7).
- :func:`convergence_semi_angle` -- alpha from a pattern of a known crystal (6.9).

Coordinates are ``(x, y)`` = ``(column, row)`` in pixels, origin at the
centre of the top-left pixel.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

#: Below this many pixels above threshold, a "spot" is a handful of noise.
_MIN_SPOT_PIXELS = 4

#: The 2026-11-05 log: the probe is judged centred and round by eye; these
#: thresholds only decide how much a number is trusted, not whether the
#: alignment passes. Pass/fail tolerances belong to the step specs.
_SIGNIFICANCE_FLOOR = 1.5
_SIGNIFICANCE_FULL = 3.0


@dataclass(frozen=True)
class SpotMeasurement:
    x: float
    y: float
    #: Intensity-weighted standard deviations along the principal axes, px.
    sigma_major: float
    sigma_minor: float
    #: Angle of the major axis from +x towards +y, radians.
    angle_rad: float
    #: 1 - minor/major. 0 is round; the CL stigmator drives this towards 0.
    ellipticity: float
    #: Background-subtracted flux inside the measurement window.
    flux: float
    #: Peak height over background, in units of the smoothed noise.
    peak_snr: float
    saturated_fraction: float
    confidence: float
    reasons: tuple[str, ...] = field(default_factory=tuple)
    #: Whether ``sigma_*`` and ``ellipticity`` can be trusted. False when any
    #: pixel in the window is saturated (the top is flattened) or the peak
    #: pixel is under 10 noise sigma (the 3-sigma cut drops the tails). The
    #: centre may still be good: ``confidence`` is about finding the spot.
    #: A focus or stigmation fit must use only frames where this is True.
    size_valid: bool = True


@dataclass(frozen=True)
class ShiftMeasurement:
    dx: float
    dy: float
    magnitude: float
    #: sigma_major(b) / sigma_major(a): >1 means the probe grew.
    size_ratio: float
    confidence: float
    reasons: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class DiscMeasurement:
    x: float
    y: float
    #: Diameter of a circle with the area above half the disc's height, px.
    diameter_px: float
    confidence: float
    reasons: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class SharpnessMeasurement:
    #: Mean squared gradient with the noise contribution removed, divided by
    #: the squared mean. Maximise it. Only comparable between frames taken
    #: with the same dwell, size and detector settings.
    gradient_energy: float
    #: var / mean**2, the metric ``procedures.autofocus`` already uses.
    normalised_variance: float
    #: Fraction of the gradient energy that is not explained by noise.
    confidence: float
    reasons: tuple[str, ...] = field(default_factory=tuple)


# --- noise and smoothing ------------------------------------------------------


def noise_sigma(image: np.ndarray) -> float:
    """Per-pixel noise, from the median absolute first difference.

    Differences cancel smooth structure, and the median ignores the few large
    differences at a probe's edge, so this estimates the noise even when the
    frame is mostly signal.
    """
    img = np.asarray(image, dtype=float)
    # At a few counts per pixel the differences take only a handful of integer
    # values and their median absolute value is biased low (measured: 1.05
    # against a true 1.41 at a mean of 2 counts). Summing b x b blocks of
    # independent noise multiplies sigma by b and makes the values far less
    # discrete, so estimate there and scale back.
    block = 1
    while (
        np.median(np.abs(np.diff(_bin(img, block), axis=1))) < 10.0
        and min(img.shape) // (block * 2) >= 16
    ):
        block *= 2
    binned = _bin(img, block)
    diffs = np.concatenate(
        [np.diff(binned, axis=1).ravel(), np.diff(binned, axis=0).ravel()]
    )
    if diffs.size == 0:
        return 0.0
    mad = np.median(np.abs(diffs - np.median(diffs)))
    return float(mad / 0.6745 / math.sqrt(2.0) / block)


def _bin(img: np.ndarray, block: int) -> np.ndarray:
    """Sum ``block`` x ``block`` tiles, dropping any partial edge tile."""
    if block == 1:
        return img
    r, c = (img.shape[0] // block) * block, (img.shape[1] // block) * block
    return img[:r, :c].reshape(r // block, block, c // block, block).sum(axis=(1, 3))


def _box3(img: np.ndarray) -> np.ndarray:
    """3x3 mean filter with edge padding (numpy only)."""
    p = np.pad(img, 1, mode="edge")
    out = np.zeros_like(img, dtype=float)
    for dr in range(3):
        for dc in range(3):
            out += p[dr : dr + img.shape[0], dc : dc + img.shape[1]]
    return out / 9.0


def _significance_confidence(peak_snr: float, n_pixels: int) -> tuple[float, str | None]:
    """How unlikely a peak this high is from noise alone.

    The largest of N Gaussian noise samples is about sqrt(2 ln N) sigma, so a
    peak is judged against that, not against 1 sigma. A 512x512 frame of pure
    noise has a maximum near 5 sigma; calling that a probe is the mistake this
    prevents.
    """
    expected_noise_max = math.sqrt(2.0 * math.log(max(n_pixels, 2)))
    significance = peak_snr / expected_noise_max
    conf = (significance - _SIGNIFICANCE_FLOOR) / (_SIGNIFICANCE_FULL - _SIGNIFICANCE_FLOOR)
    conf = float(min(1.0, max(0.0, conf)))
    reason = None
    if conf < 1.0:
        reason = (
            f"peak is {peak_snr:.1f} noise sigma, against ~{expected_noise_max:.1f} "
            "expected from noise alone in a frame this size"
        )
    return conf, reason


# --- the probe ----------------------------------------------------------------


#: Read-out depths of cameras that deliver their counts in wider words. The
#: F200 Screen Camera is 12-bit in uint16: a focused probe topped out at
#: exactly 4095 in every frame (2026-11-20), which the dtype's 65535 never
#: flagged.
READOUT_BITS = (12, 14)


def infer_full_scale(image: np.ndarray) -> float | None:
    """The detector's full-scale count, inferred from the frame.

    The smallest of 12, 14 and the dtype's own depth whose full scale the
    frame does not exceed. A frame whose maximum is *exactly* 2^n - 1 is
    therefore treated as clipped at n bits -- the safe reading: a 16-bit
    camera hitting 4095 exactly is unlikely, a 12-bit one hitting it is the
    saturation this exists to catch. ``None`` for a float frame.
    """
    raw = np.asarray(image)
    if not np.issubdtype(raw.dtype, np.integer):
        return None
    dtype_max = int(np.iinfo(raw.dtype).max)
    top = int(raw.max()) if raw.size else 0
    for bits in READOUT_BITS:
        full = (1 << bits) - 1
        if full >= dtype_max:
            break
        if top <= full:
            return float(full)
    return float(dtype_max)


def locate_spot(
    image: np.ndarray,
    *,
    saturation: float | None = None,
    initial_half_window: int = 8,
) -> SpotMeasurement:
    """Centre, size and shape of the brightest compact spot in ``image``.

    Finds the peak of a lightly smoothed frame, then takes intensity-weighted
    moments in a window around it, re-centring and growing the window until it
    holds about four sigma either side. Pixels within three noise sigma of the
    background are ignored, so the background does not pull the centroid
    towards the frame centre.

    ``saturation``: the detector's full-scale count. Defaults to
    ``infer_full_scale`` for integer frames (12-, 14- or 16-bit read-out). Saturated pixels flatten the top of the probe:
    the centre survives, the size does not.
    """
    raw = np.asarray(image)
    if raw.ndim != 2 or min(raw.shape) < 5:
        raise ValueError(f"need a 2-D image at least 5x5, got shape {raw.shape}")
    if saturation is None:
        saturation = infer_full_scale(raw)
    img = raw.astype(float)
    rows, cols = img.shape
    reasons: list[str] = []

    background = float(np.median(img))
    noise = noise_sigma(img)
    smoothed = _box3(img)
    peak_r, peak_c = np.unravel_index(int(np.argmax(smoothed)), smoothed.shape)
    smoothed_noise = noise / 3.0 if noise > 0 else 1e-12
    peak_snr = float((smoothed[peak_r, peak_c] - background) / smoothed_noise)

    signal = img - background
    signal[signal < 3.0 * noise] = 0.0
    yy, xx = np.mgrid[0:rows, 0:cols]

    cy, cx = float(peak_r), float(peak_c)
    half = max(2, int(initial_half_window))
    max_half = max(rows, cols)
    sxx = syy = sxy = 0.0
    flux = 0.0
    n_above = 0
    window = (slice(0, 0), slice(0, 0))
    for _ in range(30):
        r0, r1 = max(0, int(round(cy)) - half), min(rows, int(round(cy)) + half + 1)
        c0, c1 = max(0, int(round(cx)) - half), min(cols, int(round(cx)) + half + 1)
        window = (slice(r0, r1), slice(c0, c1))
        w = signal[window]
        flux = float(w.sum())
        n_above = int(np.count_nonzero(w))
        if flux <= 0 or n_above < _MIN_SPOT_PIXELS:
            break
        x, y = xx[window], yy[window]
        cx_new = float((w * x).sum() / flux)
        cy_new = float((w * y).sum() / flux)
        sxx = float((w * (x - cx_new) ** 2).sum() / flux)
        syy = float((w * (y - cy_new) ** 2).sum() / flux)
        sxy = float((w * (x - cx_new) * (y - cy_new)).sum() / flux)
        moved = abs(cx_new - cx) + abs(cy_new - cy)
        cx, cy = cx_new, cy_new
        needed = int(math.ceil(4.0 * math.sqrt(max(sxx, syy, 1e-9)))) + 1
        if needed > half and half < max_half:
            half = min(max_half, max(needed, half + 2))
            continue
        if moved < 0.05:
            break

    if flux <= 0 or n_above < _MIN_SPOT_PIXELS:
        return SpotMeasurement(
            x=float(peak_c), y=float(peak_r), sigma_major=0.0, sigma_minor=0.0,
            angle_rad=0.0, ellipticity=0.0, flux=max(flux, 0.0), peak_snr=peak_snr,
            saturated_fraction=0.0, confidence=0.0,
            reasons=("fewer than %d pixels stand above the noise: no spot found" % _MIN_SPOT_PIXELS,),
            size_valid=False,
        )

    cov = np.array([[sxx, sxy], [sxy, syy]])
    evals, evecs = np.linalg.eigh(cov)
    minor, major = (math.sqrt(max(v, 0.0)) for v in evals)
    vx, vy = evecs[:, 1]
    angle = math.atan2(vy, vx)
    if angle > math.pi / 2:
        angle -= math.pi
    elif angle <= -math.pi / 2:
        angle += math.pi
    ellipticity = 1.0 - (minor / major) if major > 0 else 0.0

    confidence, why = _significance_confidence(peak_snr, img.size)
    if why:
        reasons.append(why)

    size_valid = True
    pixel_snr = float((img[peak_r, peak_c] - background) / noise) if noise > 0 else float("inf")
    if pixel_snr < 10.0:
        size_valid = False
        reasons.append(
            f"peak pixel is only {pixel_snr:.1f} noise sigma: the 3-sigma cut drops "
            "the probe's tails, so its size is underestimated (the centre is not affected)"
        )

    edge = min(cx, cy, cols - 1 - cx, rows - 1 - cy)
    if edge < 3.0 * major:
        confidence *= 0.3
        reasons.append(
            f"spot is {edge:.1f} px from the frame edge, within 3 sigma: it may be cut off"
        )

    saturated_fraction = 0.0
    if saturation is not None:
        saturated_fraction = float(np.mean(raw[window] >= saturation))
        if saturated_fraction > 0:
            size_valid = False
            confidence *= 0.5
            reasons.append(
                f"{saturated_fraction:.1%} of the window is saturated: the centre is "
                "usable, the size and shape are underestimated"
            )

    return SpotMeasurement(
        x=cx, y=cy, sigma_major=major, sigma_minor=minor, angle_rad=angle,
        ellipticity=ellipticity, flux=flux, peak_snr=peak_snr,
        saturated_fraction=saturated_fraction, confidence=float(confidence),
        reasons=tuple(reasons), size_valid=size_valid,
    )


def through_focus_shift(
    image_a: np.ndarray, image_b: np.ndarray, *, saturation: float | None = None
) -> ShiftMeasurement:
    """How far the probe moves between two focus settings, and how it changes size.

    On 2026-11-05 this was judged by eye: with the beam aligned, going through
    focus grows and shrinks the probe *in place*; a sideways move means a
    residual tilt (SOP 6.2) or, when OLf is rocked after the small aperture
    goes in, an off-centre condenser aperture (6.6; operator, 2026-11-26 --
    the 2026-11-05 log rocked CL3). Centroids, not correlation, because
    the probe's shape changes between the two frames by design.
    """
    a = locate_spot(image_a, saturation=saturation)
    b = locate_spot(image_b, saturation=saturation)
    dx, dy = b.x - a.x, b.y - a.y
    reasons = [f"a: {r}" for r in a.reasons] + [f"b: {r}" for r in b.reasons]
    ratio = b.sigma_major / a.sigma_major if a.sigma_major > 0 else float("nan")
    return ShiftMeasurement(
        dx=dx, dy=dy, magnitude=math.hypot(dx, dy), size_ratio=ratio,
        confidence=min(a.confidence, b.confidence), reasons=tuple(reasons),
    )


# --- the bright spot in its halo (the BA2 tilt, as the operator judges it) ------


@dataclass(frozen=True)
class HaloMeasurement:
    """Where the bright spot sits inside the faint halo around it.

    The F200 operator's tilt criterion (2026-12-07): with OLf rocked, the
    probe is a bright (often saturated) spot inside a faint, larger,
    asymmetric halo; Beam Align 2 moves the halo. The tilt is right when the
    spot is in the middle of the halo -- the halo equally wide on every side.
    """

    core_x: float
    core_y: float
    #: Centre of the halo's outline (unweighted: the bright spot must not
    #: drag it towards itself).
    halo_x: float
    halo_y: float
    #: Diameter of a circle with the halo's area, px.
    halo_width_px: float
    halo_area_px: int
    core_area_px: int
    #: Whether the spot was found as saturated pixels (True) or as the top
    #: half of the peak (False).
    core_saturated: bool
    confidence: float
    reasons: tuple[str, ...] = field(default_factory=tuple)
    #: How far the spot alone can be trusted, halo or not: the aperture check
    #: follows the spot through the rock and does not need a halo.
    core_confidence: float = 0.0
    #: Share of a disc of the spot's own area, around the spot's centre, that
    #: the spot fills: ~0.7-0.95 for a real spot, near 0 for the saturated
    #: rim of a defocused disc, whose "centre" is no bright spot at all.
    core_fill: float = 1.0

    @property
    def offset(self) -> tuple[float, float]:
        """Spot minus halo centre, px: (0, 0) when the spot is centred."""
        return (self.core_x - self.halo_x, self.core_y - self.halo_y)


#: The halo is every pixel at least this fraction of the peak above the
#: background (and above the noise). The F200 halo was ~10-20 % of the
#: saturated spot on 2026-12-07.
HALO_FRACTION = 0.04

#: A halo no larger than this many times the spot is not a halo. For a
#: saturated spot (the F200 frames of 2026-12-07: 3.7-5.2) the spot is the
#: flat top; for an unsaturated one it is the top half of the peak, and a
#: plain Gaussian spot with no halo at all already reaches ~4.6 (above 4 %
#: against above 50 %), so it needs more.
_MIN_HALO_TO_CORE = {True: 3.0, False: 6.0}

#: Noise after two 3x3 box filters (a 5x5 kernel of weights (1,2,3,2,1)/9
#: per axis), as a fraction of the per-pixel noise.
_DOUBLE_BOX_NOISE = 19.0 / 81.0

#: Below this fill the "spot" is a ring, not a spot: on 2026-12-08 the F200
#: showed, at OLf -0x1000 and CM 1000, a defocused disc with a saturated rim
#: (fill 0.00-0.28) where real spots filled 0.73-0.94. The ring's centroid sat
#: in the disc's middle and passed as a centred spot.
_MIN_SPOT_FILL = 0.5


def _connected(mask: np.ndarray, seed: np.ndarray) -> np.ndarray:
    """The pixels of ``mask`` 4-connected to ``seed`` (numpy only)."""
    grown = seed & mask
    if not grown.any():
        return grown
    while True:
        nxt = grown.copy()
        nxt[1:, :] |= grown[:-1, :]
        nxt[:-1, :] |= grown[1:, :]
        nxt[:, 1:] |= grown[:, :-1]
        nxt[:, :-1] |= grown[:, 1:]
        nxt &= mask
        if np.array_equal(nxt, grown):
            return grown
        grown = nxt


def measure_core_in_halo(image: np.ndarray, *, saturation: float | None = None,
                         halo_fraction: float = HALO_FRACTION) -> HaloMeasurement:
    """Centre of the bright spot and of the faint halo around it, from one frame.

    The spot is the saturated pixels when there are some (the F200 probe
    saturates at the exposures the operator uses), otherwise the pixels above
    half the peak. The halo is the region above ``halo_fraction`` of the peak
    that is connected to the spot; its centre is the unweighted centroid of
    that region. Confidence drops when no halo stands out from the spot, when
    the halo is cut by the frame edge, or when the peak is close to noise.
    """
    raw = np.asarray(image)
    if raw.ndim != 2 or min(raw.shape) < 5:
        raise ValueError(f"need a 2-D image at least 5x5, got shape {raw.shape}")
    if saturation is None:
        saturation = infer_full_scale(raw)
    img = raw.astype(float)
    rows, cols = img.shape
    reasons: list[str] = []

    background = float(np.median(img))
    noise = noise_sigma(img)
    smoothed = _box3(_box3(img)) - background
    smoothed_noise = noise * _DOUBLE_BOX_NOISE if noise > 0 else 1e-12
    peak = float(smoothed.max())
    confidence, why = _significance_confidence(peak / smoothed_noise, img.size)
    if why:
        reasons.append(why)

    saturated = raw >= saturation if saturation is not None else np.zeros(raw.shape, bool)
    core_saturated = int(saturated.sum()) >= _MIN_SPOT_PIXELS
    if core_saturated:
        core = saturated
    else:
        core = smoothed >= 0.5 * peak
    halo_level = max(4.0 * smoothed_noise, halo_fraction * peak)
    halo = _connected(smoothed >= halo_level, core) | core
    core = core & _connected(halo, core)

    def _nothing(reason: str) -> HaloMeasurement:
        return HaloMeasurement(
            core_x=float("nan"), core_y=float("nan"), halo_x=float("nan"),
            halo_y=float("nan"), halo_width_px=0.0, halo_area_px=int(halo.sum()),
            core_area_px=int(core.sum()), core_saturated=core_saturated, confidence=0.0,
            reasons=tuple(reasons + [reason]))

    if confidence <= 0.0 or core.sum() < _MIN_SPOT_PIXELS:
        return _nothing("no bright spot stands out of the noise")
    ys, xs = np.nonzero(core)
    hy, hx = np.nonzero(halo)
    core_area, halo_area = int(xs.size), int(hx.size)
    result = dict(core_x=float(xs.mean()), core_y=float(ys.mean()),
                  halo_x=float(hx.mean()), halo_y=float(hy.mean()),
                  halo_width_px=2.0 * math.sqrt(halo_area / math.pi),
                  halo_area_px=halo_area, core_area_px=core_area,
                  core_saturated=core_saturated)

    radius = math.sqrt(core_area / math.pi)
    near = ((np.arange(rows)[:, None] - result["core_y"]) ** 2
            + (np.arange(cols)[None, :] - result["core_x"]) ** 2) <= radius * radius
    fill = float((core & near).sum()) / max(int(near.sum()), 1)
    result["core_fill"] = fill
    if fill < _MIN_SPOT_FILL:
        confidence = min(confidence, 0.2)
        reasons.append(f"the bright region is a ring, not a spot (it fills {fill:.0%} of its "
                       "own disc): a defocused disc, not a spot in a halo")
    result["core_confidence"] = float(confidence)
    if halo_area < _MIN_HALO_TO_CORE[core_saturated] * core_area:
        confidence = min(confidence, 0.2)
        reasons.append(f"no halo stands out around the spot (halo {halo_area} px, spot "
                       f"{core_area} px): try the other side of the OLf rock, or rock wider")
    if hx.min() == 0 or hy.min() == 0 or hx.max() == cols - 1 or hy.max() == rows - 1:
        confidence = min(confidence, 0.3)
        reasons.append("the halo reaches the frame edge: its centre is cut off")
    return HaloMeasurement(**result, confidence=float(confidence), reasons=tuple(reasons))


# --- the transmitted disc -------------------------------------------------------


def measure_disc(image: np.ndarray, *, saturation: float | None = None) -> DiscMeasurement:
    """Centre and diameter of the brightest disc: the transmitted (000) beam in MAG.

    The centre is the moment centroid from :func:`locate_spot`. The diameter
    is that of a circle with the same area as the pixels above half the disc's
    height -- for a flat-topped disc, its geometric diameter.
    """
    spot = locate_spot(image, saturation=saturation)
    reasons = list(spot.reasons)
    if spot.confidence == 0.0:
        return DiscMeasurement(spot.x, spot.y, 0.0, 0.0, tuple(reasons))
    img = np.asarray(image, dtype=float)
    background = float(np.median(img))
    half = int(math.ceil(4.0 * max(spot.sigma_major, 1.0))) + 2
    r0, r1 = max(0, int(round(spot.y)) - half), min(img.shape[0], int(round(spot.y)) + half + 1)
    c0, c1 = max(0, int(round(spot.x)) - half), min(img.shape[1], int(round(spot.x)) + half + 1)
    window = img[r0:r1, c0:c1] - background
    # The disc's height: the median of its brightest pixels, so one hot pixel
    # does not set the half-maximum.
    top = np.sort(window.ravel())[-max(1, window.size // 50):]
    height = float(np.median(top))
    area = int(np.count_nonzero(window > height / 2.0))
    diameter = 2.0 * math.sqrt(area / math.pi)
    confidence = spot.confidence
    if diameter < 3.0:
        confidence *= 0.3
        reasons.append(f"disc is only {diameter:.1f} px across: the diameter is coarse")
    return DiscMeasurement(spot.x, spot.y, diameter, float(confidence), tuple(reasons))


# --- focus ------------------------------------------------------------------------


def sharpness(image: np.ndarray) -> SharpnessMeasurement:
    """How sharp a HAADF frame is, with the noise's share removed.

    For pure noise of sigma s, the mean squared first difference along x plus
    along y is about 4 s**2. That part is subtracted, so a noisy blurry frame
    does not score as sharp just because noise has large gradients; and the
    confidence says how much of the gradient energy is structure.
    """
    img = np.asarray(image, dtype=float)
    mean = float(img.mean())
    reasons: list[str] = []
    if mean <= 0:
        return SharpnessMeasurement(0.0, 0.0, 0.0, ("frame mean is not positive",))
    gx = np.diff(img, axis=1)
    gy = np.diff(img, axis=0)
    total = float((gx**2).mean() + (gy**2).mean())
    noise = noise_sigma(img)
    noise_part = 4.0 * noise**2
    structure = max(total - noise_part, 0.0)
    confidence = structure / total if total > 0 else 0.0
    if confidence < 0.5:
        reasons.append(
            f"only {confidence:.0%} of the gradient energy is above the noise; "
            "longer dwell or a sharper feature would help"
        )
    return SharpnessMeasurement(
        gradient_energy=structure / mean**2,
        normalised_variance=float(img.var() / mean**2),
        confidence=float(confidence),
        reasons=tuple(reasons),
    )


# --- convergence angle ---------------------------------------------------------------


def electron_wavelength_m(high_tension_v: float) -> float:
    """Relativistic electron wavelength. 200 kV -> 2.508 pm."""
    h, m0, e, c = 6.62607015e-34, 9.1093837015e-31, 1.602176634e-19, 299792458.0
    v = float(high_tension_v)
    return h / math.sqrt(2.0 * m0 * e * v * (1.0 + e * v / (2.0 * m0 * c**2)))


def convergence_semi_angle(
    disc_diameter_px: float,
    disc_spacing_px: float,
    d_hkl_m: float,
    high_tension_v: float = 200e3,
) -> float:
    """alpha = (X / Y) * lambda / (2 d_hkl), in radians (SOP 6.9).

    ``disc_diameter_px`` X is the diameter of one disc; ``disc_spacing_px`` Y
    is the distance from the transmitted disc to the hkl disc, in the same
    pattern. The ratio cancels the camera length, so no reciprocal-space
    calibration is needed -- which matters on the F200, where none is stored
    with the probe mode. Au 111: d = 0.2355 nm.
    """
    if disc_spacing_px <= 0 or d_hkl_m <= 0:
        raise ValueError("disc spacing and d_hkl must be positive")
    return (disc_diameter_px / disc_spacing_px) * electron_wavelength_m(high_tension_v) / (
        2.0 * d_hkl_m
    )
