"""A deterministic model of what the camera sees during the nanobeam alignment.

Not physics: a small, explicit model whose *behaviour* matches what was logged
on the F200 on 2026-11-05 and 2026-11-09, so the alignment controllers can be
developed and tested without the instrument. Every coefficient below names the
log entry it came from, and every one is a guess about magnitude even where the
direction is measured.

**Anchored on the recorded alignment of 2026-11-16** (CL1 67C0, CM 0 -> 4000):
the centring BA1, the tilt-free BA2 and the MAG PLA are the operator's logged
values at each CM step, interpolated, and the 2026-11-05 CL1 67C0 -> 8000 step
is applied on top. So the state left on the column renders as a centred, round,
tilt-free probe -- the simulator reproduces the real alignment, not only the
presets. The preset anchor (CL1 E000) keeps the original law. What is still a
guess: the pixel scale per count, the probe size and convergence laws, and
anything between CL1 8000 and E000, where nothing was measured.

What it reproduces, in the camera's own pixels (frame centre = optical axis):

**ALIGN** (real-space image of the probe):

- **Beam Align 1 moves the probe.** The BA1 value that centres it is not
  fixed: it walks as CM rises (logged per CM step on 2026-11-16) and jumps
  when CL1 changes (67C0 -> 8000 needed BA1 +0x1D40 / -0x2D30, 2026-11-05).
- **The tilt-free BA2 walks with CM too** (2026-11-16: X 6BC3 -> 6405 from
  CM 0 to 4000).
- **Focus is set by CL3, and its best value follows CM**: B6C0 at CM 0, A410
  at 3000, A3B0 at 5000, A210 at 8000. OLf also defocuses (it was the focus
  knob in plain STEM).
- **The focused probe grows with CM, and grows less through focus**: lower
  convergence, larger crossover. CM 8000 was too blurry to find an Au particle.
- **Above about CM 6000 the probe turns astigmatic**, and the CL stigmator
  corrects it. Modelled as astigmatism, not as a fixed ellipse: the two
  principal axes focus at CL3 settings ``2A`` apart, so the probe is
  elongated one way on one side of focus, the perpendicular way on the other,
  and **round (but larger) at best focus**. (Until 2026-11-27 the model
  stretched the probe the same way at every focus, most visibly at focus --
  which a real astigmatic probe does not do, and which hid that a stigmator
  judged at focus has nothing to measure.)
- **A tilt error (BA2 away from its ideal) makes the probe move when OLf is
  rocked**; at focus it hardly moves ("a bright core stays where the dot was").
- **An off-centre condenser aperture makes the probe move when OLf is
  rocked**, like a tilt: the rays through an off-axis aperture reach the
  specimen inclined. This is how the operator checks it on the F200 (SOP
  6.6, operator 2026-11-26: "rock OLf, centre the CA"). The aperture is set
  only by the operator, so its offset is a model attribute, never a writable
  knob. The model used to move the probe through **CL3** defocus instead
  ("rock CL3: if the spot moves, centre the aperture"); that was the
  2026-11-05 log's reading and the operator has replaced it. A CL3 term is
  not kept: nothing measured says how large it would be.

A tilt error and an aperture error therefore look the same to one OLf rock.
The SOP tells them apart by **order**, not by the signal: BA2 is corrected
with the condenser aperture out, so a through-focus shift that appears only
after the small aperture goes in belongs to the aperture, and the aperture
is what gets centred -- not BA2.

**MAG** (the camera sees the transmitted disc): PLA moves the disc, and its
diameter follows the convergence, so it shrinks as CM rises.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np


def _interp(x: float, points: tuple[tuple[float, float], ...]) -> float:
    xs, ys = zip(*points)
    return float(np.interp(x, xs, ys))


#: A measured trajectory: ``(CM, X, Y)`` rows, CM ascending.
Trajectory = tuple[tuple[int, int, int], ...]

#: **The 2026-11-16 recorded alignment** (``f200-session-20261116.md``, s12),
#: ALIGN, CL1 67C0 / CL2 8515 (spot 1). The operator's centred BA1 and tilted
#: BA2 at each CM step. The CM 4000 BA1 is the FINAL centre, with the small CA
#: in (7DD2/74E0) -- the state left on the column; before the CA it was
#: 7C22/7A20. The CA is not a knob in this model, so the column's state is the
#: one it reproduces. Rows above CM 4000 are extrapolated with the 2026-11-05
#: drift (BA1 X +0xA0, Y -0x3A0 per 0x1000 of CM); BA2 is held at its last value.
BA1_CL1_67C0: Trajectory = (
    (0x0000, 0x8092, 0x7AD0), (0x1000, 0x80A2, 0x81F0), (0x2000, 0x7F32, 0x7CA0),
    (0x3000, 0x7F42, 0x7CE0), (0x4000, 0x7DD2, 0x74E0),
    (0x8000, 0x7DD2 + 4 * 0xA0, 0x74E0 - 4 * 0x3A0),
)
BA2_CL1_67C0: Trajectory = (
    (0x0000, 0x6BC3, 0x855C), (0x1000, 0x6705, 0x882C), (0x2000, 0x65B5, 0x878C),
    (0x3000, 0x6525, 0x862C), (0x4000, 0x6405, 0x83BC),
)
#: PLA that centres the disc in MAG after the 2026-11-16 alignment (CM 4000).
PLA_CL1_67C0: Trajectory = ((0x4000, 0x7F86, 0x8039),)

#: **CL1 67C0 -> 8000 needed BA1 +0x1D40 / -0x2D30** (2026-11-05, ALIGN, at CM
#: 8000). Applied as a constant offset to the 67C0 trajectory: the one CL1 step
#: ever measured, and only over that range.
BA1_CL1_STEP_8000: tuple[int, int] = (0x1D40, -0x2D30)


@dataclass
class ProbeOpticsModel:
    frame: int = 256

    # --- centring: Beam Align 1 -----------------------------------------
    #: BA1 that centres the probe at CM 0 with the ALIGN preset CL1 E000 (F200,
    #: 2026-11-09). With ``cm_ba1_drift`` it is the preset anchor's trajectory.
    ideal_ba1: tuple[int, int] = (0x7800, 0x7EE0)
    #: Image pixels per BA1 count, and the rotation between BA1 axes and the
    #: camera's. Magnitude guessed; the rotation exists on every column.
    ba1_px_per_count: float = 1.0 / 16.0
    ba1_rotation_deg: float = 12.0
    #: Change in the centring BA1 per CM count (2026-11-05: X +0xA0, Y -0x3A0
    #: per 0x1000 while focus was chased with OLf).
    cm_ba1_drift: tuple[float, float] = (0xA0 / 0x1000, -0x3A0 / 0x1000)
    #: **Measured trajectories by CL1** (CL1 -> ``Trajectory``), added to the
    #: preset anchor built from ``ideal_ba1``/``ideal_ba2``/``ideal_pla``. The
    #: model interpolates in CM along each, then linearly in CL1 between them,
    #: and holds the nearest outside the measured range. It used to extrapolate
    #: one CL1 slope from the preset (E000) to any CL1: at the real spot-1 CL1
    #: (67C0) that put the centring BA1 ~0x9000 counts away and the probe far
    #: off the frame. Between 8000 and E000 nothing was measured: the line
    #: between the two anchors is a guess and says so.
    ba1_by_cl1: dict[int, Trajectory] = field(default_factory=lambda: {
        0x67C0: BA1_CL1_67C0,
        0x8000: tuple((cm, x + BA1_CL1_STEP_8000[0], y + BA1_CL1_STEP_8000[1])
                      for cm, x, y in BA1_CL1_67C0),
    })
    ba2_by_cl1: dict[int, Trajectory] = field(default_factory=lambda: {0x67C0: BA2_CL1_67C0})
    pla_by_cl1: dict[int, Trajectory] = field(default_factory=lambda: {0x67C0: PLA_CL1_67C0})
    #: The ALIGN preset CL1 the ``ideal_*`` anchors were read at.
    cl1_preset: int = 0xE000

    # --- tilt: Beam Align 2 -----------------------------------------------
    ideal_ba2: tuple[int, int] = (0x6A90, 0x854C)
    #: Sideways pixels per BA2 count per unit of OLf defocus. **0 since
    #: 2026-12-07**: on the F200 the through-focus probe shift and the
    #: operator's halo criterion disagreed (the shift was nulled at BA2
    #: 0x681D,0x8828; the operator centred the halo at 0x65BD,0x8A68), and
    #: the halo is what the operator aligns by. The tilt shows as the halo.
    tilt_px_per_count_per_defocus: float = 0.0
    #: **The halo** (operator, 2026-12-07): with OLf rocked to one side the
    #: probe is a bright spot in a faint, larger halo; BA2 away from tilt-free
    #: puts the halo off-centre around the spot. Shape guessed: a uniform disc
    #: ``halo_radius_sigmas`` probe sigmas wide at ``halo_level`` of the
    #: spot's peak, moved ``halo_px_per_count`` per BA2 count (rotated like
    #: BA1), visible on the ``halo_side`` of OLf from ``halo_onset`` units of
    #: defocus. 0 for ``halo_level`` turns it off.
    halo_level: float = 0.3
    #: Halo radius per unit of OLf defocus (0x300 -> ~45 px, 0x1000 -> the frame).
    halo_px_per_defocus: float = 15.0
    #: How much of the OLf defocus blurs the spot itself. On the F200 the spot
    #: stays a compact, saturated core while OLf is rocked (2026-12-07): the
    #: rock spreads the halo, not the spot.
    olf_spot_blur: float = 0.25
    halo_px_per_count: float = 1.0 / 32.0
    halo_side: int = +1
    halo_onset: float = 1.0

    # --- focus -------------------------------------------------------------
    #: Best-focus CL3 against CM, as logged (OLf at its reference).
    cl3_focus_points: tuple[tuple[float, float], ...] = (
        (0x0000, 0xB6C0), (0x3000, 0xA410), (0x5000, 0xA3B0), (0x8000, 0xA210),
    )
    olf_ref: int = 0x8017
    #: Counts of CL3 (or OLf) that make one unit of defocus.
    defocus_counts: float = 0x200
    #: OLf is a stronger focus than CL3 per count; guessed.
    olf_weight: float = 2.0
    #: Focused probe size (sigma, px) at CM 0, and how it grows with CM.
    sigma0_px: float = 2.0
    sigma0_growth_per_cm: float = 1.0 / 0x3000
    #: Growth of the probe per unit defocus at CM 0, and how CM reduces it.
    convergence0: float = 6.0
    convergence_halving_cm: float = 0x1000

    # --- astigmatism ---------------------------------------------------------
    ideal_cls: tuple[int, int] = (0x8BE0, 0x80C0)
    astig_onset_cm: int = 0x5000
    #: Astigmatism ``A`` (half the focus separation of the two axes, in units
    #: of defocus) per CM count above the onset, along ``astig_angle_deg``.
    astig_per_cm: float = 4.0 / 0x2000
    astig_angle_deg: float = 35.0
    #: Correction per CL stig count, in the same units.
    astig_per_cls_count: float = 1.0 / 0x100

    # --- the condenser aperture (operator-only) ------------------------------
    #: Sideways pixels per unit of OLf defocus, as for a tilt. (0, 0) = centred.
    aperture_offset: tuple[float, float] = (0.0, 0.0)

    # --- MAG: the transmitted disc ------------------------------------------
    ideal_pla: tuple[int, int] = (0x8010, 0x7FB0)
    pla_px_per_count: float = 1.0 / 8.0
    disc_radius0_px: float = 40.0

    # --- intensity -------------------------------------------------------------
    #: Counts per second in the whole probe or disc, and the dark level.
    flux_per_s: float = 4.0e6
    background: float = 20.0
    full_scale: int = 65535

    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))

    # --- the model ---------------------------------------------------------------

    def _lens(self, optics: dict, name: str) -> int:
        return int(optics["lenses"][name]["value"])

    def cl3_focus(self, cm: float) -> float:
        return _interp(cm, self.cl3_focus_points)

    @staticmethod
    def _along(trajectory: Trajectory, cm: float) -> tuple[float, float]:
        cms = [row[0] for row in trajectory]
        return (float(np.interp(cm, cms, [row[1] for row in trajectory])),
                float(np.interp(cm, cms, [row[2] for row in trajectory])))

    def _anchored(self, measured: dict[int, Trajectory], preset: Trajectory,
                  cl1: float, cm: float) -> tuple[float, float]:
        """CM along each CL1's trajectory, then linear in CL1 between them."""
        anchors = sorted({**measured, self.cl1_preset: preset}.items())
        cl1s = [c for c, _ in anchors]
        at_cm = [self._along(t, cm) for _, t in anchors]
        return (float(np.interp(cl1, cl1s, [v[0] for v in at_cm])),
                float(np.interp(cl1, cl1s, [v[1] for v in at_cm])))

    def _preset_ba1(self) -> Trajectory:
        x0, y0 = self.ideal_ba1
        return ((0, x0, y0), (0x8000, round(x0 + self.cm_ba1_drift[0] * 0x8000),
                              round(y0 + self.cm_ba1_drift[1] * 0x8000)))

    def centring_ba1(self, optics: dict) -> tuple[float, float]:
        """The BA1 that would put the probe on the optical axis right now."""
        return self._anchored(self.ba1_by_cl1, self._preset_ba1(),
                              self._lens(optics, "CL1"), self._lens(optics, "CM"))

    def tilt_free_ba2(self, optics: dict) -> tuple[float, float]:
        """The BA2 at which rocking OLf leaves the probe in place."""
        return self._anchored(self.ba2_by_cl1, ((0,) + tuple(self.ideal_ba2),),
                              self._lens(optics, "CL1"), self._lens(optics, "CM"))

    def centring_pla(self, optics: dict) -> tuple[float, float]:
        """The PLA that centres the transmitted disc in MAG."""
        return self._anchored(self.pla_by_cl1, ((0,) + tuple(self.ideal_pla),),
                              self._lens(optics, "CL1"), self._lens(optics, "CM"))

    def truth(self, optics: dict) -> dict[str, Any]:
        """The probe (ALIGN) or disc (MAG) the camera would see, without noise."""
        mode = optics.get("function_mode") or {}
        cm = self._lens(optics, "CM")
        cl3 = self._lens(optics, "CL3")
        olf = self._lens(optics, "OLf")
        defl = optics["deflectors"]
        centre = (self.frame - 1) / 2.0

        defocus_cl3 = (cl3 - self.cl3_focus(cm)) / self.defocus_counts
        defocus_olf = self.olf_weight * (olf - self.olf_ref) / self.defocus_counts
        defocus = defocus_cl3 + self.olf_spot_blur * defocus_olf

        convergence = self.convergence0 / (1.0 + cm / self.convergence_halving_cm)

        if mode.get("index") != 0:
            pla = self.centring_pla(optics)
            dx = (defl["PLA"][0] - pla[0]) * self.pla_px_per_count
            dy = (defl["PLA"][1] - pla[1]) * self.pla_px_per_count
            radius = self.disc_radius0_px * convergence / self.convergence0
            return {"kind": "disc", "x": centre + dx, "y": centre + dy, "radius": radius}

        # Shift: BA1 away from the value that centres it, rotated into the frame.
        want = self.centring_ba1(optics)
        bx = (defl["BA1"][0] - want[0]) * self.ba1_px_per_count
        by = (defl["BA1"][1] - want[1]) * self.ba1_px_per_count
        rot = math.radians(self.ba1_rotation_deg)
        sx = math.cos(rot) * bx - math.sin(rot) * by
        sy = math.sin(rot) * bx + math.cos(rot) * by

        # Tilt and an off-centre aperture both show through OLf defocus; the
        # SOP tells them apart by order (BA2 first, with the aperture out).
        ba2 = self.tilt_free_ba2(optics)
        tx = (defl["BA2"][0] - ba2[0]) * self.tilt_px_per_count_per_defocus * defocus_olf
        ty = (defl["BA2"][1] - ba2[1]) * self.tilt_px_per_count_per_defocus * defocus_olf
        ax = self.aperture_offset[0] * defocus_olf
        ay = self.aperture_offset[1] * defocus_olf

        sigma0 = self.sigma0_px * (1.0 + cm * self.sigma0_growth_per_cm)

        # Astigmatism as a 2-vector in defocus units: CM adds it above the
        # onset, CL stig removes it. Along ``angle`` the probe is in focus at
        # defocus -A, across it at +A; best focus (round) is in between.
        theta = math.radians(2.0 * self.astig_angle_deg)
        amount = max(0.0, cm - self.astig_onset_cm) * self.astig_per_cm
        ax2 = amount * math.cos(theta) - (defl["CL_STIG"][0] - self.ideal_cls[0]) * self.astig_per_cls_count
        ay2 = amount * math.sin(theta) - (defl["CL_STIG"][1] - self.ideal_cls[1]) * self.astig_per_cls_count
        astig = math.hypot(ax2, ay2)
        angle = 0.5 * math.atan2(ay2, ax2)
        along = math.hypot(sigma0, convergence * (defocus + astig))
        across = math.hypot(sigma0, convergence * (defocus - astig))
        if across > along:
            along, across = across, along
            angle += math.pi / 2

        hx_err = (defl["BA2"][0] - ba2[0]) * self.halo_px_per_count
        hy_err = (defl["BA2"][1] - ba2[1]) * self.halo_px_per_count
        halo_shift = (math.cos(rot) * hx_err - math.sin(rot) * hy_err,
                      math.sin(rot) * hx_err + math.cos(rot) * hy_err)
        halo_on = min(1.0, max(0.0, self.halo_side * defocus_olf / self.halo_onset))

        return {
            "kind": "probe",
            "halo": halo_on * self.halo_level,
            "halo_dx": -halo_shift[0],
            "halo_dy": -halo_shift[1],
            "x": centre + sx + tx + ax,
            "y": centre + sy + ty + ay,
            "sigma_major": along,
            "sigma_minor": across,
            "angle_rad": angle,
            "ellipticity": 1.0 - across / along,
            "astigmatism": astig,
            "defocus": defocus,
            "defocus_cl3": defocus_cl3,
            "defocus_olf": defocus_olf,
        }

    def render(self, optics: dict, exposure_s: float) -> np.ndarray:
        """The camera frame: Poisson counts, clipped at full scale, uint16."""
        t = self.truth(optics)
        n = self.frame
        yy, xx = np.mgrid[0:n, 0:n].astype(float)
        total = self.flux_per_s * float(exposure_s)
        if t["kind"] == "disc":
            r = np.hypot(xx - t["x"], yy - t["y"])
            shape = 1.0 / (1.0 + np.exp((r - t["radius"]) / 0.8))
        else:
            dx, dy = xx - t["x"], yy - t["y"]
            c, s = math.cos(t["angle_rad"]), math.sin(t["angle_rad"])
            u, v = c * dx + s * dy, -s * dx + c * dy
            shape = np.exp(-0.5 * ((u / t["sigma_major"]) ** 2 + (v / t["sigma_minor"]) ** 2))
        norm = shape.sum()
        if t.get("halo", 0.0) > 0 and norm > 0:
            # The halo, as a fraction of the spot's peak: it has to stay below
            # the spot per pixel, as on the F200, or it is the spot.
            radius = max(2.0 * t["sigma_major"],
                         self.halo_px_per_defocus * abs(t["defocus_olf"]))
            r = np.hypot(xx - t["x"] - t["halo_dx"], yy - t["y"] - t["halo_dy"])
            shape = shape + t["halo"] / (1.0 + np.exp((r - radius) / 1.5))
        # A beam entirely off the camera leaves a frame of background, not
        # nothing: that is what the real camera shows, and what a controller
        # has to recognise as "no probe".
        expected = np.full((n, n), self.background) + (total * shape / norm if norm > 0 else 0.0)
        counts = self.rng.poisson(expected)
        return np.minimum(counts, self.full_scale).astype(np.uint16)
