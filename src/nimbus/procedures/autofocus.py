from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .._optional import missing
from ..microscopes.capabilities import (
    FocusControl,
    STEMImager,
    require_capability,
)
from ..microscopes.types import HAADFFrame

try:
    from scipy.signal import argrelextrema
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern
except ImportError as exc:  # pragma: no cover - covered by a sys.modules test
    raise missing("Autofocus", exc) from exc


class _Focusable(Protocol):
    """The minimal microscope surface the autofocus workflow needs.

    Equivalent to ``STEMImager & FocusControl`` — defined locally to avoid an
    intersection-type at the call site.
    """

    def set_defocus(self, df_m: float) -> float: ...

    def acquire_haadf(
        self,
        dwell: float,
        shape: tuple[int, int],
        offset: tuple[float, float] = (0.0, 0.0),
        park_beam_at: tuple[float, float] | None = None,
    ) -> HAADFFrame: ...


def evaluate_focus_quality(
    microscope: _Focusable,
    defocus: float,
    dwell: float,
    shape: tuple[int, int],
    offset: tuple[float, float] = (0.0, 0.0),
) -> float:
    """Set the defocus, acquire a HAADF frame, return its normalised variance.

    Reference: Optical-property objective from
    https://doi.org/10.1016/0304-3991(90)90081-V.
    """
    for cap, name in ((FocusControl, "FocusControl"), (STEMImager, "STEMImager")):
        if not isinstance(microscope, cap):
            raise TypeError(f"evaluate_focus_quality requires a {name} microscope.")
    require_capability(microscope, "defocus", "autofocus")

    microscope.set_defocus(float(defocus))
    frame = microscope.acquire_haadf(dwell, shape, offset)
    image = frame.image
    return float(np.var(image) / np.mean(image) ** 2)


def bayesian_optimisation(
    microscope: _Focusable,
    *,
    dwell: float,
    shape: tuple[int, int],
    offset: tuple[float, float] = (0.0, 0.0),
    bounds: tuple[float, float],
    num_iterations: int = 10,
    ucb_factor: float = 2.0,
    early_stop_factor: float = 0.9,
    rng: np.random.Generator | None = None,
) -> float:
    """Bayesian-optimisation autofocus.

    Search defocus over ``bounds`` using a Gaussian-process surrogate of the
    normalised-variance objective with upper-confidence-bound acquisition.
    Returns the defocus at which the last evaluation was made.

    Algorithm ported from
    ``4DSTEM_EDS/microscopeControl/themis_client.py:306-376``; microscope-
    agnostic — any object that satisfies ``set_defocus`` + ``acquire_haadf``
    works (so the same routine runs under ``MockMicroscope`` in tests and
    against a real ``ThemisMicroscope`` in production).

    Reference: https://doi.org/10.1088/1361-6528/acf938
    """
    for cap, name in ((FocusControl, "FocusControl"), (STEMImager, "STEMImager")):
        if not isinstance(microscope, cap):
            raise TypeError(f"bayesian_optimisation requires a {name} microscope.")
    require_capability(microscope, "defocus", "autofocus")

    if rng is None:
        rng = np.random.default_rng()

    kernel = ConstantKernel() * Matern()
    gp = GaussianProcessRegressor(kernel=kernel, alpha=1e-10)

    x_min, x_max = bounds
    X = np.array([[float(rng.uniform(x_min, x_max))]])
    y = np.array(
        [evaluate_focus_quality(microscope, X[0, 0], dwell, shape, offset)]
    )

    for i in range(num_iterations):
        gp.fit(X, y)
        x = np.linspace(x_min, x_max, 1000).reshape(-1, 1)
        mean, std = gp.predict(x, return_std=True)
        ucb = mean + ucb_factor * std
        x_next = x[np.argmax(ucb)]

        if np.any(np.isclose(X, x_next)):
            continue

        y_next = evaluate_focus_quality(
            microscope, float(x_next[0]), dwell, shape, offset
        )
        X = np.vstack((X, x_next))
        y = np.append(y, y_next)

        if i > 2:
            maxima = argrelextrema(ucb, np.greater)[0]
            if len(maxima) > 0:
                max_ucb = float(np.max(ucb))
                if np.all(ucb[maxima] < max_ucb * early_stop_factor):
                    break

    return float(X[-1, 0])


@dataclass(slots=True)
class AutofocusResult:
    """Outcome of a two-stage variance autofocus."""

    best_defocus: float
    best_score: float
    start_defocus: float
    coarse: list[tuple[float, float]]  # (defocus_m, score) per coarse probe
    fine: list[tuple[float, float]]    # (defocus_m, score) per fine probe


def autofocus_variance(
    microscope: _Focusable,
    *,
    dwell: float,
    shape: tuple[int, int],
    offset: tuple[float, float] = (0.0, 0.0),
    center_defocus: float | None = None,
    coarse_half_range: float = 200e-9,
    coarse_step: float = 25e-9,
    fine_step: float | None = 5e-9,
    fine_half_range: float | None = None,
    max_half_range: float = 300e-9,
    restore_if_worse: bool = True,
) -> AutofocusResult:
    """Two-stage variance ("passive") autofocus — ThermoFisher AutoTomo style.

    Stage 1 (coarse): sweep defocus in ``coarse_step`` increments over
    ``center ± coarse_half_range`` and take the maximum normalised-variance
    frame. Stage 2 (fine): re-sweep ``fine_step`` increments over
    ``coarse_best ± fine_half_range`` (default ± one coarse step). Set
    ``fine_step=None`` to skip the fine stage (coarse-only). The scope is left at
    the best defocus found — or restored to ``center`` if every probe was worse
    and ``restore_if_worse`` is set.

    ``center_defocus`` defaults to the current defocus, read via the no-op
    ``change_defocus(0.0)``. Reuses :func:`evaluate_focus_quality` (normalised
    variance ``var/mean**2``, the metric TFS/optical autofocus maximises).

    Keep the ranges tight: SAFETY.md caps the defocus search at a few hundred
    nm to avoid stressing the C1 lens loop — ``coarse_half_range`` above
    ``max_half_range`` raises. Cost is ``~(2·coarse_half_range/coarse_step) +
    (2·fine_half_range/fine_step) + 2`` acquisitions, so keep ``dwell`` low
    (this runs every tilt).
    """
    for cap, name in ((FocusControl, "FocusControl"), (STEMImager, "STEMImager")):
        if not isinstance(microscope, cap):
            raise TypeError(f"autofocus_variance requires a {name} microscope.")
    require_capability(microscope, "defocus", "autofocus")

    if coarse_half_range > max_half_range:
        raise ValueError(
            f"coarse_half_range {coarse_half_range * 1e9:.0f} nm exceeds the "
            f"{max_half_range * 1e9:.0f} nm safety cap (C1 lens stress)."
        )

    if center_defocus is None:
        # change_defocus(0.0) is a no-op that returns the current defocus.
        center_defocus = float(microscope.change_defocus(0.0))  # type: ignore[attr-defined]
    start_defocus = float(center_defocus)

    def _sweep(center: float, half: float, step: float) -> list[tuple[float, float]]:
        n = int(np.floor(half / step))
        grid = float(center) + step * np.arange(-n, n + 1)
        return [
            (
                float(d),
                evaluate_focus_quality(microscope, float(d), dwell, shape, offset),
            )
            for d in grid
        ]

    coarse = _sweep(center_defocus, coarse_half_range, coarse_step)
    coarse_best_df, coarse_best_score = max(coarse, key=lambda t: t[1])

    if fine_step is None:
        fine: list[tuple[float, float]] = []
        best_df, best_score = coarse_best_df, coarse_best_score
    else:
        if fine_half_range is None:
            fine_half_range = coarse_step
        fine = _sweep(coarse_best_df, fine_half_range, fine_step)
        best_df, best_score = max(coarse + fine, key=lambda t: t[1])

    if restore_if_worse:
        start_score = evaluate_focus_quality(
            microscope, start_defocus, dwell, shape, offset
        )
        if start_score >= best_score:
            best_df, best_score = start_defocus, start_score

    microscope.set_defocus(float(best_df))
    return AutofocusResult(
        best_defocus=float(best_df),
        best_score=float(best_score),
        start_defocus=start_defocus,
        coarse=coarse,
        fine=fine,
    )
