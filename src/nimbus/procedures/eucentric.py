"""Find the eucentric height by a self-calibrating secant search on Z.

**The geometry.** Tilting the stage rotates the specimen about the alpha (tilt)
axis. A feature that sits a height ``h`` off the eucentric plane (the plane
containing the tilt axis) projects, at tilt ``alpha``, to image position

    y(alpha) = y0 * cos(alpha) - h * sin(alpha)

so as you tilt it wanders laterally by the ``-h * sin(alpha)`` term. At the
eucentric height ``h = 0`` and the feature stays put under tilt — which is the
whole point for tomography: recentre once, then every tilt keeps it in frame.
Moving stage **Z** by ``dz`` changes ``h`` by ``dz`` (one-to-one), so the image
displacement measured over a fixed tilt swing is an *exactly linear* function of
Z that crosses zero at the eucentric height.

**The algorithm (self-calibrating secant).** We never need to know the tilt-axis
orientation in the image, the sign of Z-vs-image motion, or any magnification
constant — the routine derives them from two measurements:

1. Measure the image-shift **vector** ``d0`` over a small tilt wobble at the
   current Z (phase cross-correlation of the two end frames).
2. Nudge Z by ``z_probe`` and measure ``d1``.
3. Because ``d(z)`` is linear, ``g = (d1 - d0) / z_probe`` is the per-metre-Z
   image response. The Z that minimises ``|d|`` is
   ``z* = z - (g . d0) / (g . g)``. Go there.
4. Re-measure to verify; iterate if needed, then repeat with a **larger** wobble
   to sharpen (coarse-to-fine keeps the feature in frame when far off-eucentric,
   where a big swing would fling it out, yet gets a strong signal once close).

**Safety, for unattended remote use.** The full pose is bookmarked (and optional
JSON) before Z is touched, so a bad hunt is one :func:`restore_state` from
recovery. Every wobble checks whether the feature left the field of view (shift
past ``out_of_frame_frac`` of the FOV, or the Z probe barely moved the image) and
aborts cleanly, restoring Z. Total Z travel is capped. Z and alpha moves approach
from a consistent side to take up backlash, matching the tilt-series discipline.

Requires ``STEMImager & Tiltable``. Pass ``live=LiveView(...)`` to watch every
frame stream into the notebook while it runs — see :mod:`nimbus.procedures.live_view`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np

from .._optional import missing

try:
    from skimage.registration import phase_cross_correlation
except ImportError as exc:  # pragma: no cover - covered by the core-only CI job
    raise missing("Eucentric height", exc) from exc

from ..microscopes.capabilities import STEMImager, Tiltable
from ..microscopes.types import HAADFFrame
from .live_view import LiveView
from .stage_bookmark import StageBookmark, save_state


class EucentricOutOfFrame(RuntimeError):
    """The feature left (or nearly left) the field of view during a wobble.

    Raised so the caller knows the automated search bailed for a physical
    reason, not a bug. Z is restored to the search's starting height before this
    propagates. Recover by re-centering, lowering magnification, or shrinking
    the first entry of ``half_ranges_deg``, then retry.
    """


@dataclass(slots=True)
class TiltDisplacement:
    """One wobble measurement: how far the feature moved between two tilts."""

    displacement_m: tuple[float, float]  # (dx, dy) image metres, target vs ref
    correlation_error: float             # phase_cross_correlation error (0=perfect)
    delta_sin: float                     # sin(alpha_hi) - sin(alpha_lo)
    fov_m: float                         # min(shape) * pixel_size — field of view
    pixel_size_m: float
    alpha_lo: float
    alpha_hi: float
    ref: HAADFFrame
    target: HAADFFrame

    @property
    def magnitude_m(self) -> float:
        return float(np.hypot(*self.displacement_m))

    @property
    def height_error_m(self) -> float:
        """Residual off-eucentric height implied by this shift (``|d|/|Δsin|``)."""
        if self.delta_sin == 0:
            return float("nan")
        return self.magnitude_m / abs(self.delta_sin)


@dataclass(slots=True)
class EucentricResult:
    """Outcome of :func:`find_eucentric_height`."""

    z_start: float
    z_final: float
    dz_applied: float
    residual_shift_m: tuple[float, float]
    residual_height_m: float
    sensitivity_ratio: float            # |g|/|Δsin|: ~1 if image scale == stage scale
    converged: bool
    iterations: int
    bookmark: StageBookmark
    history: list[dict] = field(default_factory=list)

    def describe(self) -> str:
        return (
            f"eucentric: z {self.z_start * 1e9:+.0f} -> {self.z_final * 1e9:+.0f} nm "
            f"(Δz={self.dz_applied * 1e9:+.0f} nm)  "
            f"residual {np.hypot(*self.residual_shift_m) * 1e9:.1f} nm shift "
            f"/ {self.residual_height_m * 1e9:.0f} nm height  "
            f"{'converged' if self.converged else 'NOT converged'} "
            f"in {self.iterations} iters"
        )


def _goto_axis(microscope, key: str, target: float, *, backlash: float,
               speed: Optional[float]) -> float:
    """Move a single stage axis to ``target``, optionally approaching from a
    fixed side (over-travel by ``backlash`` then return) to take up backlash.
    ``key`` is one of ``dx/dy/dz/da/db``. Returns the achieved axis value."""
    idx = {"dx": 0, "dy": 1, "dz": 2, "da": 3, "db": 4}[key]
    cur = float(microscope.get_stage_position().__getattribute__(
        ("x", "y", "z", "alpha", "beta")[idx]))
    if backlash > 0:
        microscope.move_stage_by(**{key: float((target - backlash) - cur)}, speed=speed)
        cur = float(microscope.get_stage_position().__getattribute__(
            ("x", "y", "z", "alpha", "beta")[idx]))
    microscope.move_stage_by(**{key: float(target - cur)}, speed=speed)
    return float(microscope.get_stage_position().__getattribute__(
        ("x", "y", "z", "alpha", "beta")[idx]))


def measure_tilt_displacement(
    microscope,
    *,
    half_range_rad: float,
    dwell: float,
    shape: tuple[int, int],
    offset: tuple[float, float] = (0.0, 0.0),
    tilt_speed: Optional[float] = 0.05,
    settle_seconds: float = 2.0,
    alpha_backlash_rad: float = 0.0,
    upsample_factor: int = 100,
    restore_alpha: bool = True,
    live: Optional[LiveView] = None,
    tag: str = "",
) -> TiltDisplacement:
    """Wobble the tilt by ``±half_range_rad`` about the current alpha and measure
    how far the field of view moved (phase cross-correlation of the two end
    frames), in image metres.

    Both tilt endpoints are approached in the acquisition (+) direction when
    ``alpha_backlash_rad > 0`` so the hysteresis state matches the real series.
    Restores alpha to where it started unless ``restore_alpha=False``. Acquires
    two frames; streams them to ``live`` if given.
    """
    a_ref = float(microscope.get_stage_position().alpha)
    a_lo = a_ref - float(half_range_rad)
    a_hi = a_ref + float(half_range_rad)

    _goto_axis(microscope, "da", a_lo, backlash=alpha_backlash_rad, speed=tilt_speed)
    if settle_seconds > 0:
        time.sleep(float(settle_seconds))
    ref = microscope.acquire_haadf(dwell, shape, offset)
    if live is not None:
        live.update(ref.image, title=f"eucentric {tag}  α={np.rad2deg(a_lo):+.1f}° (ref)")

    _goto_axis(microscope, "da", a_hi, backlash=alpha_backlash_rad, speed=tilt_speed)
    if settle_seconds > 0:
        time.sleep(float(settle_seconds))
    target = microscope.acquire_haadf(dwell, shape, offset)

    shift_px, error, _phase = phase_cross_correlation(
        ref.image, target.image, upsample_factor=upsample_factor
    )
    row_shift, col_shift = float(shift_px[0]), float(shift_px[1])
    dx_m = col_shift * target.pixel_size_m
    dy_m = row_shift * target.pixel_size_m

    if live is not None:
        live.update(
            target.image,
            title=f"eucentric {tag}  α={np.rad2deg(a_hi):+.1f}°",
            info=f"|d|={np.hypot(dx_m, dy_m) * 1e9:.0f} nm over {np.rad2deg(2 * half_range_rad):.0f}°",
        )

    if restore_alpha:
        _goto_axis(microscope, "da", a_ref, backlash=alpha_backlash_rad, speed=tilt_speed)
        if settle_seconds > 0:
            time.sleep(float(settle_seconds))

    return TiltDisplacement(
        displacement_m=(float(dx_m), float(dy_m)),
        correlation_error=float(error),
        delta_sin=float(np.sin(a_hi) - np.sin(a_lo)),
        fov_m=float(min(shape) * target.pixel_size_m),
        pixel_size_m=float(target.pixel_size_m),
        alpha_lo=float(a_lo),
        alpha_hi=float(a_hi),
        ref=ref,
        target=target,
    )


def find_eucentric_height(
    microscope,
    *,
    dwell: float,
    shape: tuple[int, int] = (512, 512),
    offset: tuple[float, float] = (0.0, 0.0),
    half_ranges_deg: Sequence[float] = (3.0, 10.0),
    z_probe: float = 1e-6,
    tilt_speed: Optional[float] = 0.05,
    settle_seconds: float = 2.0,
    alpha_backlash_deg: float = 3.0,
    z_backlash: float = 2e-6,
    z_speed: Optional[float] = None,
    max_iters_per_stage: int = 4,
    tol_m: float = 15e-9,
    max_z_travel: float = 30e-6,
    out_of_frame_frac: float = 0.35,
    magnification: Optional[float] = None,
    restore_magnification: Optional[float] = None,
    mag_settle_seconds: float = 1.0,
    live: Optional[LiveView] = None,
    save_path: Optional[Union[str, Path]] = None,
    apply: bool = True,
    verbose: bool = True,
) -> EucentricResult:
    """Drive stage Z to the eucentric height by the self-calibrating secant.

    Assumes the feature is currently **centred and roughly focused** at the
    current tilt (typically alpha ≈ 0). Bookmarks the full pose first (to
    ``save_path`` if given), then for each wobble in ``half_ranges_deg``
    (coarse→fine) iterates: measure the tilt shift, and if above ``tol_m``,
    probe Z by ``z_probe`` and secant-solve the Z that nulls the shift. Stops a
    stage when the residual shift is under ``tol_m`` or ``max_iters_per_stage``
    is hit. Leaves the stage at the found eucentric Z (unless ``apply=False``,
    which restores the starting Z and only reports the estimate).

    Raises :class:`EucentricOutOfFrame` (after restoring Z) if the feature leaves
    the FOV or a Z probe produces no measurable image motion. Total Z travel is
    capped at ``max_z_travel``. Set ``live`` to watch it work remotely.

    **Magnification.** If the feature is far off eucentric it can leave the FOV
    even on the smallest wobble — the usual fix is to search at *lower* mag,
    where the FOV in metres is larger so the same physical excursion is a smaller
    fraction (eucentric height is a physical Z, mag-independent, so a low-mag
    result is valid at working mag). Pass ``magnification`` to set a low STEM mag
    for the search and ``restore_magnification`` to return to your working mag on
    success. On an out-of-frame abort the mag is **left at the search value** (the
    bigger FOV helps you find the feature again), not restored.

    Returns an :class:`EucentricResult` with the applied Δz, residual, a
    ``sensitivity_ratio`` sanity number (image-metres of motion per metre of Z,
    divided by ``|Δsin|`` — expect ≈ 1 if the HAADF pixel scale matches the stage
    Z scale), and a per-measurement ``history``.
    """
    for cap, name in ((STEMImager, "STEMImager"), (Tiltable, "Tiltable")):
        if not isinstance(microscope, cap):
            raise TypeError(f"find_eucentric_height requires a {name} microscope.")
    if z_probe <= 0:
        raise ValueError("z_probe must be positive.")

    bookmark = save_state(microscope, path=save_path, label="pre-eucentric",
                          verbose=verbose)
    z0 = bookmark.z
    alpha_backlash_rad = float(np.deg2rad(alpha_backlash_deg))
    history: list[dict] = []
    iterations = 0
    last: Optional[TiltDisplacement] = None
    last_g_ratio = float("nan")

    if magnification is not None:
        if not callable(getattr(microscope, "set_stem_magnification", None)):
            raise TypeError(
                "magnification= requires a microscope with set_stem_magnification()."
            )
        microscope.set_stem_magnification(float(magnification))
        if mag_settle_seconds > 0:
            time.sleep(float(mag_settle_seconds))
        if verbose:
            tgt = ("left as-is" if restore_magnification is None
                   else f"{restore_magnification:g}")
            print(f"  [mag] search magnification set to {magnification:g} "
                  f"(bigger FOV; restore on success -> {tgt})")

    def _measure(hr: float, tag: str) -> TiltDisplacement:
        return measure_tilt_displacement(
            microscope, half_range_rad=hr, dwell=dwell, shape=shape, offset=offset,
            tilt_speed=tilt_speed, settle_seconds=settle_seconds,
            alpha_backlash_rad=alpha_backlash_rad, live=live, tag=tag,
        )

    def _log(m: TiltDisplacement, stage_idx: int, it: int, z_here: float) -> None:
        history.append({
            "stage": stage_idx, "iter": it, "z_m": float(z_here),
            "half_range_deg": float(np.rad2deg(m.alpha_hi - m.alpha_lo) / 2),
            "shift_nm": float(m.magnitude_m * 1e9),
            "height_error_nm": float(m.height_error_m * 1e9),
            "corr_error": float(m.correlation_error),
        })
        if verbose:
            print(f"  [s{stage_idx} it{it}] z={z_here * 1e9:+.0f} nm  "
                  f"shift={m.magnitude_m * 1e9:6.1f} nm  "
                  f"(≈{m.height_error_m * 1e9:+.0f} nm off eucentric)  "
                  f"corr_err={m.correlation_error:.3f}")

    try:
        for stage_idx, hr_deg in enumerate(half_ranges_deg):
            hr = float(np.deg2rad(hr_deg))
            for it in range(int(max_iters_per_stage)):
                iterations += 1
                z_here = float(microscope.get_stage_position().z)
                m0 = _measure(hr, tag=f"s{stage_idx} it{it}")
                last = m0
                _log(m0, stage_idx, it, z_here)

                if m0.magnitude_m > out_of_frame_frac * m0.fov_m:
                    raise EucentricOutOfFrame(
                        f"feature moved {m0.magnitude_m * 1e9:.0f} nm — "
                        f">{out_of_frame_frac:.0%} of the {m0.fov_m * 1e9:.0f} nm FOV — "
                        f"during a {2 * hr_deg:.0f}° wobble. It is far from eucentric or "
                        f"off the tilt axis. Re-centre, lower magnification, or reduce "
                        f"half_ranges_deg[0], then retry."
                    )
                if m0.magnitude_m < tol_m:
                    if verbose:
                        print(f"  [s{stage_idx}] converged (< {tol_m * 1e9:.0f} nm).")
                    break

                # --- probe Z and secant-solve for the eucentric height -------
                d0 = np.array(m0.displacement_m)
                _goto_axis(microscope, "dz", z_here + z_probe,
                           backlash=z_backlash, speed=z_speed)
                m1 = _measure(hr, tag=f"s{stage_idx} it{it} probe")
                d1 = np.array(m1.displacement_m)

                if m1.magnitude_m > out_of_frame_frac * m1.fov_m:
                    _goto_axis(microscope, "dz", z_here, backlash=z_backlash, speed=z_speed)
                    raise EucentricOutOfFrame(
                        f"Z probe of {z_probe * 1e9:.0f} nm pushed the feature "
                        f"{m1.magnitude_m * 1e9:.0f} nm (>{out_of_frame_frac:.0%} of FOV). "
                        f"Reduce z_probe or re-centre first. Z restored."
                    )

                delta = d1 - d0
                if float(np.hypot(*delta)) < 3 * m0.pixel_size_m:
                    _goto_axis(microscope, "dz", z_here, backlash=z_backlash, speed=z_speed)
                    raise EucentricOutOfFrame(
                        f"Z probe of {z_probe * 1e9:.0f} nm moved the image by only "
                        f"{float(np.hypot(*delta)) * 1e9:.1f} nm (< 3 px) — no usable Z "
                        f"sensitivity. Increase z_probe. Z restored."
                    )

                g = delta / z_probe  # image metres of shift per metre of Z
                if m0.delta_sin != 0:
                    last_g_ratio = float(np.hypot(*g) / abs(m0.delta_sin))
                dz = -float(g @ d0) / float(g @ g)
                z_star = z_here + dz

                # cap cumulative travel from the start height
                if abs(z_star - z0) > max_z_travel:
                    z_star = z0 + float(np.clip(z_star - z0, -max_z_travel, max_z_travel))
                    if verbose:
                        print(f"  [warn] Z solution clamped to ±{max_z_travel * 1e6:.0f} µm "
                              f"of start — check the search is converging.")
                _goto_axis(microscope, "dz", z_star, backlash=z_backlash, speed=z_speed)

        # final verify at the finest wobble, reflecting the achieved Z
        z_here = float(microscope.get_stage_position().z)
        final = _measure(float(np.deg2rad(half_ranges_deg[-1])), tag="verify")
        last = final
        _log(final, len(half_ranges_deg) - 1, max_iters_per_stage, z_here)

        z_final = float(microscope.get_stage_position().z)
        if not apply:
            _goto_axis(microscope, "dz", z0, backlash=z_backlash, speed=z_speed)
            z_final = float(microscope.get_stage_position().z)

        residual = last.displacement_m if last is not None else (0.0, 0.0)
        residual_height = last.height_error_m if last is not None else float("nan")
        converged = bool(np.hypot(*residual) < tol_m)

        result = EucentricResult(
            z_start=z0, z_final=z_final, dz_applied=z_final - z0,
            residual_shift_m=(float(residual[0]), float(residual[1])),
            residual_height_m=float(residual_height),
            sensitivity_ratio=last_g_ratio,
            converged=converged, iterations=iterations,
            bookmark=bookmark, history=history,
        )
        if restore_magnification is not None:
            microscope.set_stem_magnification(float(restore_magnification))
            if mag_settle_seconds > 0:
                time.sleep(float(mag_settle_seconds))
            if verbose:
                print(f"  [mag] restored working magnification -> {restore_magnification:g}")

        if verbose:
            print(result.describe())
            if not (0.3 < last_g_ratio < 3.0) and not np.isnan(last_g_ratio):
                print(f"  [note] Z→image sensitivity ratio {last_g_ratio:.2f} is far from 1 "
                      f"— HAADF pixel scale and stage-Z scale may differ (the secant still "
                      f"self-calibrates, so the result stands).")
        return result

    except EucentricOutOfFrame:
        # bail-out already restored Z where it probed; make doubly sure we are
        # back at the starting height before surfacing the failure.
        try:
            _goto_axis(microscope, "dz", z0, backlash=z_backlash, speed=z_speed)
        except Exception:  # noqa: BLE001
            pass
        if verbose:
            print(f"  [abort] Z restored to start ({z0 * 1e9:+.0f} nm). "
                  f"Use restore_state(mic, result.bookmark) to fully reset if needed.")
            if magnification is not None:
                print(f"  [mag] left at search magnification {magnification:g} (bigger FOV "
                      f"to help recovery). Lower it further or re-center, then retry.")
        raise
