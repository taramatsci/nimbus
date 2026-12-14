"""Reciprocal scale of a diffraction camera from a pattern of a known fcc standard.

    fit = fit_reciprocal_scale(pattern, lattice_nm=AU_LATTICE_NM)
    fit.scale_inv_nm            # nm^-1 per pixel
    fit.matches                 # [(hkl, radius_px, g_inv_nm), ...]

Works on rings (polycrystalline Au) and on spots (a nanoparticle in a 4D-STEM
scan, where the max over the scan holds a few orientations' worth of spots):

1. **Centre** = the transmitted disc's weighted centroid, then refined by
   Friedel pairs (spot ``p`` and ``q`` with ``p + q = 2c``) when there are any.
   A saturated or clipped disc is not centred where its centroid is; a pair
   of Bragg spots is, by symmetry.
2. **Radii**: spots (local maxima of a band-pass image, outside the disc)
   grouped by radius; or, when fewer than two spot radii are found, peaks of
   the azimuthal average (rings).
3. **Assignment**: every (measured radius, fcc reflection) pair proposes a
   scale; the one that puts the most radii on allowed reflections (within
   ``tolerance``) wins, then a least-squares fit over those matches.

**Nothing is guessed.** If two different scales index the radii equally well
(one radius only, or a family whose ratios happen to coincide), the fit is
marked ambiguous and the caller must resolve it -- with the nominal camera
length as a tie-break the operator can see, or by naming the innermost
reflection. A nominal-derived scale is never returned as the answer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import product
from typing import Any

import numpy as np

from .._optional import missing


def _scipy():
    """scipy's ``ndimage`` and ``signal``, or an error naming the extra.

    Imported lazily so the CLI that reaches this module still starts without
    the ``analysis`` extra; a bare ``ModuleNotFoundError`` would not say how
    to fix it.
    """
    try:
        from scipy import ndimage, signal
    except ImportError as exc:
        raise missing("ED ring and spot fitting", exc) from exc
    return ndimage, signal

#: Au lattice parameter, nm (room temperature; 4.0782 A).
AU_LATTICE_NM = 0.40782

#: Two radii closer than this (relative) are one ring.
_GROUP_TOLERANCE = 0.012


def fcc_reflections(lattice_nm: float, g_max_inv_nm: float = 14.0) -> list[tuple[str, float]]:
    """Allowed fcc reflections (h,k,l all odd or all even), one per |g|, ascending."""
    seen: dict[int, tuple[str, float]] = {}
    top = int(math.ceil(g_max_inv_nm * lattice_nm)) + 1
    for h, k, l in product(range(top + 1), repeat=3):
        if not (h >= k >= l) or (h, k, l) == (0, 0, 0):
            continue
        parity = {h % 2, k % 2, l % 2}
        if len(parity) != 1:
            continue
        s = h * h + k * k + l * l
        g = math.sqrt(s) / lattice_nm
        if g <= g_max_inv_nm and s not in seen:
            seen[s] = (f"{h}{k}{l}", g)
    return [seen[s] for s in sorted(seen)]


@dataclass
class RingFit:
    scale_inv_nm: float | None          # nm^-1 per pixel; None when refused
    centre_rc: tuple[float, float]
    centre_source: str                  # "disc centroid" or "Friedel pairs (n)"
    disc_radius_px: float
    radii_px: list[float]               # every radius found, ascending
    radii_counts: list[int]             # spots per radius (ring: weight, strongest = 10)
    radii_source: str                   # "spots" or "rings"
    matches: list[tuple[str, float, float]] = field(default_factory=list)
    unmatched_px: list[float] = field(default_factory=list)
    rms_relative: float | None = None
    ambiguous: bool = False
    alternatives: list[dict[str, Any]] = field(default_factory=list)
    chosen_by: str = "best match"
    spots_rc: np.ndarray | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def d_spacings_nm(self) -> list[tuple[str, float]]:
        return [(hkl, 1.0 / g) for hkl, _, g in self.matches]

    def summary(self) -> dict[str, Any]:
        return {
            "scale_inv_nm_per_px": self.scale_inv_nm,
            "centre_row_col_px": list(self.centre_rc), "centre_source": self.centre_source,
            "disc_radius_px": self.disc_radius_px,
            "radii_px": self.radii_px, "radii_counts": self.radii_counts,
            "radii_source": self.radii_source,
            "matches": [{"hkl": h, "radius_px": r, "g_inv_nm": g,
                         "g_measured_inv_nm": (r * self.scale_inv_nm
                                               if self.scale_inv_nm else None)}
                        for h, r, g in self.matches],
            "unmatched_radii_px": self.unmatched_px, "rms_relative": self.rms_relative,
            "ambiguous": self.ambiguous, "chosen_by": self.chosen_by,
            "alternatives": self.alternatives, "notes": self.notes,
        }


# --- centre ---------------------------------------------------------------------------


def find_disc(pattern: np.ndarray) -> tuple[tuple[float, float], float]:
    """Weighted centroid and equivalent radius of the brightest blob (the direct beam)."""
    ndimage, _ = _scipy()

    img = ndimage.gaussian_filter(np.asarray(pattern, dtype=float), 2.0)
    peak = float(img.max())
    floor = float(np.median(img))
    mask = img > floor + 0.5 * (peak - floor)
    labels, _ = ndimage.label(mask)
    target = labels[np.unravel_index(np.argmax(img), img.shape)]
    blob = labels == target
    weights = np.where(blob, img - floor, 0.0)
    r, c = ndimage.center_of_mass(weights)
    return (float(r), float(c)), float(math.sqrt(blob.sum() / math.pi))


def find_spots(pattern: np.ndarray, centre_rc: tuple[float, float], exclude_radius: float,
               *, min_separation: int = 6, threshold_sigma: float = 6.0,
               max_spots: int = 200, edge: int = 8) -> np.ndarray:
    """``(n, 3)`` rows of (row, col, strength): band-pass maxima outside the disc."""
    ndimage, _ = _scipy()

    img = np.asarray(pattern, dtype=float)
    band = ndimage.gaussian_filter(img, 1.5) - ndimage.gaussian_filter(img, 12.0)
    yy, xx = np.indices(img.shape)
    radius = np.hypot(yy - centre_rc[0], xx - centre_rc[1])
    usable = radius > exclude_radius
    usable[:edge] = usable[-edge:] = False
    usable[:, :edge] = usable[:, -edge:] = False
    values = band[usable]
    med = float(np.median(values))
    mad = float(np.median(np.abs(values - med))) * 1.4826 or 1e-12
    local_max = band == ndimage.maximum_filter(band, size=2 * min_separation + 1)
    hit = local_max & usable & (band > med + threshold_sigma * mad)
    rows, cols = np.nonzero(hit)
    strength = band[rows, cols]
    order = np.argsort(strength)[::-1][:max_spots]
    return np.column_stack([rows[order], cols[order], strength[order]]).astype(float)


def refine_centre_friedel(spots: np.ndarray, centre_rc: tuple[float, float],
                          tolerance_px: float = 4.0) -> tuple[tuple[float, float], int]:
    """Centre from spot pairs symmetric about it; ``(centre, pairs used)``."""
    if spots is None or len(spots) < 2:
        return centre_rc, 0
    pts = spots[:, :2]
    c = np.asarray(centre_rc, dtype=float)
    mids, used = [], set()
    for i, p in enumerate(pts):
        if i in used:
            continue
        mirror = 2 * c - p
        d = np.hypot(*(pts - mirror).T)
        d[i] = np.inf
        j = int(np.argmin(d))
        if d[j] <= 2 * tolerance_px and j not in used:
            mids.append((p + pts[j]) / 2)
            used.update((i, j))
    if not mids:
        return centre_rc, 0
    mids = np.asarray(mids)
    # One pass of rejection: a coincidental pair sits far from the others.
    centre = np.median(mids, axis=0)
    keep = np.hypot(*(mids - centre).T) <= tolerance_px
    if keep.any():
        centre = mids[keep].mean(axis=0)
    return (float(centre[0]), float(centre[1])), int(keep.sum())


# --- radii ----------------------------------------------------------------------------


def group_radii(radii: np.ndarray, weights: np.ndarray,
                tolerance: float = _GROUP_TOLERANCE) -> tuple[list[float], list[int]]:
    """Radii within ``tolerance`` (relative) of their neighbour are one ring."""
    if len(radii) == 0:
        return [], []
    order = np.argsort(radii)
    radii, weights = np.asarray(radii)[order], np.asarray(weights)[order]
    groups: list[list[int]] = [[0]]
    for i in range(1, len(radii)):
        if radii[i] - radii[groups[-1][-1]] <= tolerance * radii[i]:
            groups[-1].append(i)
        else:
            groups.append([i])
    out_r = [float(np.average(radii[g], weights=np.maximum(weights[g], 1e-12))) for g in groups]
    return out_r, [len(g) for g in groups]


def ring_peaks(pattern: np.ndarray, centre_rc: tuple[float, float], exclude_radius: float,
               *, prominence_sigma: float = 4.0, min_relative: float = 0.05
               ) -> tuple[list[float], list[float]]:
    """``(radii, prominences)`` of the azimuthal average of a band-passed pattern.

    The average over a full circle is nearly noise-free, so a noise threshold
    alone keeps the band-pass filter's own ripples; a peak must also reach
    ``min_relative`` of the strongest one's prominence.
    """
    ndimage, signal = _scipy()
    find_peaks = signal.find_peaks

    img = np.asarray(pattern, dtype=float)
    band = ndimage.gaussian_filter(img, 1.5) - ndimage.gaussian_filter(img, 12.0)
    yy, xx = np.indices(img.shape)
    r = np.hypot(yy - centre_rc[0], xx - centre_rc[1])
    r_max = int(min(centre_rc[0], centre_rc[1], img.shape[0] - centre_rc[0],
                    img.shape[1] - centre_rc[1]))
    ri = r.astype(int)
    sel = ri < r_max
    sums = np.bincount(ri[sel], weights=band[sel], minlength=r_max)
    counts = np.bincount(ri[sel], minlength=r_max)
    profile = sums / np.maximum(counts, 1)
    start = int(math.ceil(exclude_radius))
    tail = profile[start:]
    if tail.size < 5:
        return [], []
    noise = float(np.median(np.abs(np.diff(tail)))) * 1.4826 or 1e-12
    peaks, props = find_peaks(tail, prominence=prominence_sigma * noise, distance=5)
    if not len(peaks):
        return [], []
    prom = props["prominences"]
    keep = prom >= min_relative * prom.max()
    radii, weights = [], []
    for p, w in zip(peaks[keep], prom[keep]):  # parabolic refinement
        if 0 < p < tail.size - 1:
            a, b, c = tail[p - 1], tail[p], tail[p + 1]
            den = a - 2 * b + c
            radii.append(float(start + p + (0.5 * (a - c) / den if den else 0.0)))
            weights.append(float(w))
    return radii, weights


# --- assignment -----------------------------------------------------------------------


def _index(radii: list[float], weights: list[int], reflections: list[tuple[str, float]],
           scale: float, tolerance: float):
    """Each radius to its nearest reflection at this scale, within tolerance; one each."""
    matches, taken = [], set()
    for r, w in sorted(zip(radii, weights), key=lambda t: -t[1]):
        g = r * scale
        best = min(range(len(reflections)), key=lambda k: abs(reflections[k][1] - g))
        if best not in taken and abs(reflections[best][1] - g) <= tolerance * reflections[best][1]:
            taken.add(best)
            matches.append((reflections[best][0], r, reflections[best][1], w))
    return sorted(matches, key=lambda m: m[1])


def _least_squares(matches) -> tuple[float, float]:
    r = np.array([m[1] for m in matches])
    g = np.array([m[2] for m in matches])
    w = np.array([m[3] for m in matches], dtype=float)
    scale = float(np.sum(w * g * r) / np.sum(w * r * r))
    rms = float(np.sqrt(np.average(((r * scale - g) / g) ** 2, weights=w)))
    return scale, rms


def assign(radii: list[float], weights: list[int], reflections: list[tuple[str, float]], *,
           tolerance: float = 0.015, nominal_scale: float | None = None,
           innermost: str | None = None) -> dict[str, Any]:
    """Best scale and indexing of ``radii``; see the module docstring."""
    candidates: dict[float, dict[str, Any]] = {}
    pairs = ([(radii[0], g) for h, g in reflections if h == innermost] if innermost
             else [(r, g) for r in radii for _, g in reflections])
    if innermost and not pairs:
        raise ValueError(f"{innermost!r} is not an allowed reflection of this lattice "
                         f"(allowed: {', '.join(h for h, _ in reflections[:8])}, ...)")
    for r, g in pairs:
        matches = _index(radii, weights, reflections, g / r, tolerance)
        if not matches or (innermost and matches[0][1] != radii[0]):
            continue
        scale, rms = _least_squares(matches)
        matches = _index(radii, weights, reflections, scale, tolerance) or matches
        scale, rms = _least_squares(matches)
        key = round(scale, 6)
        candidates[key] = {"scale": scale, "rms": rms, "matches": matches,
                           "n": len(matches), "spots": sum(m[3] for m in matches)}
    if not candidates:
        return {"best": None, "alternatives": [], "ambiguous": False, "chosen_by": "none"}

    ranked = sorted(candidates.values(), key=lambda c: (-c["n"], -c["spots"], c["rms"]))
    # Distinct answers only: two candidates within the tolerance are one scale.
    distinct: list[dict[str, Any]] = []
    for c in ranked:
        if all(abs(c["scale"] - d["scale"]) > tolerance * d["scale"] for d in distinct):
            distinct.append(c)
    best = distinct[0]
    # A rival indexes as many radii, carrying comparable weight, about as well.
    # Coincidences among the dense high-order Au rings are what this excludes.
    rivals = [c for c in distinct[1:] if c["n"] == best["n"]
              and c["spots"] >= 0.8 * best["spots"]
              and c["rms"] <= max(3 * best["rms"], 0.003)]
    ambiguous = not innermost and (best["n"] < 2 or bool(rivals))
    chosen_by = "named innermost reflection" if innermost else "best match"
    if ambiguous and nominal_scale:
        # The nominal camera length is 10-20 % off on a JEOL, so it may only
        # pick between rivals it separates clearly: the nearest within 25 %,
        # and the runner-up at least 15 % further away (in log scale).
        tied = sorted([best] + rivals,
                      key=lambda c: abs(math.log(c["scale"] / nominal_scale)))
        d = [abs(math.log(c["scale"] / nominal_scale)) for c in tied]
        if d[0] <= math.log(1.25) and (len(d) == 1 or d[1] - d[0] >= 0.15):
            best, ambiguous, chosen_by = tied[0], False, "closest to the nominal camera length"
    return {"best": best, "ambiguous": ambiguous, "chosen_by": chosen_by,
            "alternatives": [c for c in distinct if c is not best][:4]}


def nominal_scale_inv_nm(sensor_pitch_m: float, camera_length_m: float,
                         high_tension_v: float, binning: int = 1) -> float:
    """``pitch / (lambda L)`` in nm^-1 per pixel -- a sanity check, never the answer."""
    from .probe_metrics import electron_wavelength_m

    return float(sensor_pitch_m) * binning / (
        electron_wavelength_m(high_tension_v) * float(camera_length_m)) * 1e-9


def fit_reciprocal_scale(pattern: np.ndarray, *, lattice_nm: float = AU_LATTICE_NM,
                         method: str = "auto", tolerance: float = 0.015,
                         nominal_scale: float | None = None, innermost: str | None = None,
                         threshold_sigma: float = 6.0) -> RingFit:
    """Scale (nm^-1 per pixel) of ``pattern`` against an fcc standard."""
    pattern = np.asarray(pattern, dtype=float)
    if pattern.ndim != 2:
        raise ValueError(f"a pattern is 2-D; got shape {pattern.shape}")
    (r0, c0), disc_r = find_disc(pattern)
    exclude = max(disc_r * 1.6, 10.0)
    notes: list[str] = []

    spots = find_spots(pattern, (r0, c0), exclude, threshold_sigma=threshold_sigma)
    centre, pairs = refine_centre_friedel(spots, (r0, c0))
    centre_source = f"Friedel pairs ({pairs})" if pairs >= 2 else "disc centroid"
    if pairs == 1:
        notes.append("only one Friedel pair; centre left at the disc centroid")
        centre = (r0, c0)
    if pairs >= 2 and math.hypot(centre[0] - r0, centre[1] - c0) > disc_r:
        notes.append("Friedel centre is more than a disc radius from the disc; "
                     "kept the disc centroid")
        centre, centre_source = (r0, c0), "disc centroid"

    radii_source = "spots"
    radii: list[float] = []
    counts: list[int] = []
    if method in ("auto", "spots") and len(spots):
        dist = np.hypot(spots[:, 0] - centre[0], spots[:, 1] - centre[1])
        radii, counts = group_radii(dist, spots[:, 2])
    if method == "rings" or (method == "auto" and len(radii) < 2):
        radii_source = "rings"
        radii, prominence = ring_peaks(pattern, centre, exclude)
        top = max(prominence, default=1.0)
        # Relative weights, in "spots": the strongest ring counts as 10.
        counts = [max(1, int(round(10 * w / top))) for w in prominence]

    reflections = fcc_reflections(lattice_nm)
    fit = RingFit(scale_inv_nm=None, centre_rc=centre, centre_source=centre_source,
                  disc_radius_px=disc_r, radii_px=[float(r) for r in radii],
                  radii_counts=counts, radii_source=radii_source, spots_rc=spots,
                  notes=notes)
    if not radii:
        fit.notes.append("no spots or rings found outside the direct beam")
        return fit

    result = assign(radii, counts, reflections, tolerance=tolerance,
                    nominal_scale=nominal_scale, innermost=innermost)
    best = result["best"]
    fit.ambiguous, fit.chosen_by = result["ambiguous"], result["chosen_by"]
    fit.alternatives = [{"scale_inv_nm_per_px": c["scale"], "matched": c["n"],
                         "rms_relative": c["rms"],
                         "hkl": [m[0] for m in c["matches"]]} for c in result["alternatives"]]
    if best is None:
        fit.notes.append("no radius lands on an allowed reflection at any scale")
        return fit
    fit.matches = [(h, float(r), float(g)) for h, r, g, _ in best["matches"]]
    matched = {m[1] for m in fit.matches}
    fit.unmatched_px = [r for r in fit.radii_px if r not in matched]
    fit.rms_relative = best["rms"]
    if fit.ambiguous:
        fit.notes.append("more than one scale indexes these radii equally well; name the "
                         "innermost reflection or give the nominal camera length")
    else:
        fit.scale_inv_nm = best["scale"]
    if nominal_scale and fit.scale_inv_nm:
        off = fit.scale_inv_nm / nominal_scale - 1
        if abs(off) > 0.25:
            fit.notes.append(f"the fit is {off:+.0%} from the nominal camera length; "
                             "check the indexing before recording it")
    return fit
