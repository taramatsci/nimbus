"""A phantom specimen for testing point-by-point 4D-STEM without the instrument.

Crystalline particles (gold-like) on a thin amorphous support. What it gives:

- **a HAADF survey**: bright discs (particles) on a dim, slightly textured
  support, so a re-survey can be correlated against the first one;
- **a diffraction pattern for any beam position**: the transmitted disc
  always; on a particle, a ring of Bragg discs at that particle's own
  orientation; on the support, a diffuse halo;
- **drift**: a shift added to every position, settable per acquisition, so a
  drift correction can be tested against a known answer.

Coordinates are beam metres from the field centre, in the same convention as
``geometry.pixel_to_beam_position_m``: ``x`` along image rows, ``y`` along
columns (server frame, ``rot90_k = 0``). Deterministic for a given seed.
Not physics: discs and Gaussians in plausible places.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Particle:
    x_m: float
    y_m: float
    radius_m: float
    #: In-plane orientation of the Bragg pattern, radians.
    orientation_rad: float


@dataclass
class SpecimenPhantom:
    #: Full width of the field the particles are scattered over.
    field_m: float = 200e-9
    n_particles: int = 12
    radius_range_m: tuple[float, float] = (6e-9, 14e-9)
    seed: int = 3
    #: Drift added to every position, metres (x, y). Tests move it.
    drift_m: tuple[float, float] = (0.0, 0.0)
    #: Detector geometry of the simulated pattern, pixels.
    transmitted_radius_px: float = 4.0
    bragg_radius_px: float = 22.0
    bragg_orders: int = 6
    #: Counts per second in the transmitted disc, and the dark level.
    flux_per_s: float = 2.0e5
    background: float = 5.0
    particles: list[Particle] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.particles:
            rng = np.random.default_rng(self.seed)
            half = self.field_m / 2 * 0.85
            for _ in range(self.n_particles):
                self.particles.append(Particle(
                    float(rng.uniform(-half, half)), float(rng.uniform(-half, half)),
                    float(rng.uniform(*self.radius_range_m)), float(rng.uniform(0, math.pi)),
                ))

    # --- what is under the beam ----------------------------------------------

    def particle_at(self, x_m: float, y_m: float) -> Particle | None:
        x, y = x_m + self.drift_m[0], y_m + self.drift_m[1]
        for p in self.particles:
            if math.hypot(x - p.x_m, y - p.y_m) <= p.radius_m:
                return p
        return None

    # --- HAADF survey -------------------------------------------------------------

    def haadf(self, shape: tuple[int, int], pixel_size_m: float,
              rng: np.random.Generator) -> np.ndarray:
        rows, cols = shape
        r = (np.arange(rows) - rows / 2) * pixel_size_m
        c = (np.arange(cols) - cols / 2) * pixel_size_m
        x, y = np.meshgrid(r, c, indexing="ij")
        x = x + self.drift_m[0]
        y = y + self.drift_m[1]
        image = 0.2 + 0.03 * np.sin(x / 7e-9) * np.cos(y / 9e-9)  # textured support
        for p in self.particles:
            d = np.hypot(x - p.x_m, y - p.y_m)
            image += 1.0 / (1.0 + np.exp((d - p.radius_m) / 0.8e-9))
        return (image + 0.02 * rng.standard_normal(shape)).astype(np.float32)

    def haadf_at(self, x_m: float, y_m: float) -> float:
        """The noiseless HAADF signal at one beam position (same model as ``haadf``)."""
        x, y = x_m + self.drift_m[0], y_m + self.drift_m[1]
        value = 0.2 + 0.03 * math.sin(x / 7e-9) * math.cos(y / 9e-9)
        for p in self.particles:
            d = math.hypot(x - p.x_m, y - p.y_m)
            value += 1.0 / (1.0 + math.exp(min((d - p.radius_m) / 0.8e-9, 700.0)))
        return float(value)

    # --- diffraction ----------------------------------------------------------------

    def pattern(self, x_m: float, y_m: float, n: int, exposure_s: float,
                rng: np.random.Generator) -> np.ndarray:
        """The camera frame (``n`` x ``n``, uint16) with the beam parked at (x, y)."""
        yy, xx = np.mgrid[0:n, 0:n].astype(float)
        cy = cx = (n - 1) / 2.0
        scale = n / 128.0
        tr = self.transmitted_radius_px * scale

        def disc(ox: float, oy: float, radius: float) -> np.ndarray:
            return 1.0 / (1.0 + np.exp((np.hypot(xx - ox, yy - oy) - radius) / 0.6))

        signal = disc(cx, cy, tr)
        particle = self.particle_at(x_m, y_m)
        if particle is not None:
            br = self.bragg_radius_px * scale
            for k in range(self.bragg_orders):
                angle = particle.orientation_rad + 2 * math.pi * k / self.bragg_orders
                signal += 0.25 * disc(cx + br * math.cos(angle), cy + br * math.sin(angle), tr)
        else:
            r = np.hypot(xx - cx, yy - cy)
            signal += 0.01 * np.exp(-0.5 * ((r - 0.6 * self.bragg_radius_px * scale) / (6 * scale)) ** 2)
        total = self.flux_per_s * float(exposure_s)
        expected = self.background + total * signal / signal.sum() * (signal.sum() / disc(cx, cy, tr).sum())
        counts = rng.poisson(np.clip(expected, 0, None))
        return np.minimum(counts, 65535).astype(np.uint16)
