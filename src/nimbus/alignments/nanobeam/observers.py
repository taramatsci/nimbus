"""How the alignment looks at the beam.

Every step of the nanobeam alignment is *measure -> act -> check*, and the
measuring can be done three ways. They all answer the same questions with the
same :class:`Observation`, so the engine above them does not change when one
is swapped for another:

- **C, :class:`OperatorObserver`** -- the operator at the console answers. Zero
  risk and available today; a judgement, not a number.
- **B, :class:`HaadfObserver`** -- HAADF in MAG. No camera exposure. Gives
  sharpness, for focusing with CL3.
- **A, :class:`CameraObserver`** -- the **Screen Camera** (TEM Center's Large
  Screen Camera, ``--beam-camera``) sees the probe in ALIGN and the disc in
  MAG, exactly as the operator does, measured with
  ``processing.probe_metrics``. The bottom camera (TVCAM_B) is for the final
  capture only and is not an alignment observer.

An observation is a measurement, never an instruction. The controllers decide
what to do with it, and they act only on one that is :attr:`Observation.usable`;
anything less goes to the operator.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Protocol

import numpy as np

from ...microscopes.capabilities import BeamImager, STEMImager, require_capability
from ...processing.probe_metrics import locate_spot, measure_core_in_halo, measure_disc, sharpness

#: Below this, an observation is not acted on (see ``processing.probe_metrics``:
#: pure noise reaches at most 0.03 for a spot or disc and 0.28 for sharpness).
ACT_THRESHOLD = 0.5

#: What can be asked. ``probe`` and ``halo`` need ALIGN; ``disc`` and ``sharpness`` need MAG.
#: ``halo`` is the bright spot's offset from the centre of the faint halo
#: around it: the BA2 tilt as the F200 operator judges it (2026-12-07).
QUANTITIES = ("probe", "halo", "disc", "sharpness")

#: STEM function-mode index of ALIGN on the F200 (``[0, 'Alignment']``).
ALIGN_INDEX = 0


@dataclass(frozen=True)
class Observation:
    #: ``camera``, ``haadf`` or ``operator``.
    source: str
    #: One of :data:`QUANTITIES`.
    quantity: str
    #: Numbers from an instrument, or judgements (``centred``: bool) from a person.
    values: dict[str, Any]
    confidence: float
    reasons: tuple[str, ...] = ()
    function_mode: dict[str, Any] | None = None
    exposure_s: float | None = None
    taken_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    #: The frame it came from, kept for the decision record; not compared.
    image: np.ndarray | None = field(default=None, repr=False, compare=False)

    @property
    def usable(self) -> bool:
        return self.confidence >= ACT_THRESHOLD

    def record(self) -> dict[str, Any]:
        """Plain data for a decision record (no image)."""
        return {
            "source": self.source,
            "quantity": self.quantity,
            "values": dict(self.values),
            "confidence": self.confidence,
            "reasons": list(self.reasons),
            "function_mode": self.function_mode,
            "exposure_s": self.exposure_s,
            "taken_utc": self.taken_utc,
        }


class Observer(Protocol):
    name: str

    def observe(self, quantity: str) -> Observation: ...


def _mode_of(microscope: Any) -> dict[str, Any] | None:
    get = getattr(microscope, "get_function_mode", None)
    return get() if callable(get) else None


def _check_quantity(quantity: str, supported: tuple[str, ...], who: str) -> None:
    if quantity not in supported:
        raise ValueError(f"{who} cannot observe {quantity!r}; it observes {', '.join(supported)}.")


def _require_mode(quantity: str, mode: dict[str, Any] | None) -> None:
    """``probe`` and ``halo`` are real-space images of the beam (ALIGN); the rest are MAG."""
    in_align = bool(mode) and mode.get("index") == ALIGN_INDEX
    if quantity in ("probe", "halo") and not in_align:
        raise RuntimeError(f"the probe is imaged in ALIGN; the column reports {mode!r}.")
    if quantity in ("disc", "sharpness") and in_align:
        raise RuntimeError(f"{quantity} is observed in MAG; the column is in ALIGN.")


# --- A: the camera -------------------------------------------------------------


class CameraObserver:
    """The probe in ALIGN, or the transmitted disc in MAG, from a camera frame.

    **Always the Screen Camera** (operator, 2026-11-11): the alignment is
    judged on the fluorescent screen, in ALIGN and in MAG alike. The bottom
    camera (TVCAM_B) is for the final diffraction capture and is never used
    here.

    ``exposure_s`` is per quantity, because they differ by orders of magnitude:
    the probe is a few pixels and saturates quickly; the disc spreads the same
    flux over thousands. ``max_exposure_s`` is the camera's protection and is
    checked when the observer is built, not after a frame has been taken.
    """

    name = "camera"
    SUPPORTED = ("probe", "halo", "disc")

    def __init__(
        self,
        microscope: Any,
        *,
        exposure_s: dict[str, float] | None = None,
        max_exposure_s: float = 0.5,
        target: tuple[float, float] | None = None,
    ):
        if not isinstance(microscope, BeamImager):
            raise TypeError(
                f"{type(microscope).__name__} cannot image the beam (no acquire_beam_image)."
            )
        self.microscope = microscope
        self.exposure_s = {"probe": 0.01, "disc": 0.1, **(exposure_s or {})}
        # The halo is the probe seen differently: same frame, same exposure.
        self.exposure_s.setdefault("halo", self.exposure_s["probe"])
        for quantity, value in self.exposure_s.items():
            if not 0 < value <= max_exposure_s:
                raise ValueError(
                    f"exposure for {quantity} is {value} s; the camera limit here is "
                    f"{max_exposure_s} s."
                )
        #: Where "centred" is, in camera pixels. Default: the frame centre.
        self.target = target

    def observe(self, quantity: str) -> Observation:
        _check_quantity(quantity, self.SUPPORTED, "the camera")
        mode = _mode_of(self.microscope)
        _require_mode(quantity, mode)
        exposure = self.exposure_s[quantity]
        # Refuses on a declared False only: a server started without
        # --beam-camera says so, and the alignment then uses the operator.
        require_capability(self.microscope, "beam_camera", "seeing the beam on the screen")
        frame = self.microscope.acquire_beam_image(exposure)
        image = np.asarray(frame["image"])
        rows, cols = image.shape
        tx, ty = self.target if self.target is not None else ((cols - 1) / 2.0, (rows - 1) / 2.0)

        if quantity == "probe":
            m = locate_spot(image)
            values = {
                "dx_px": m.x - tx, "dy_px": m.y - ty,
                "sigma_major_px": m.sigma_major, "sigma_minor_px": m.sigma_minor,
                "ellipticity": m.ellipticity, "angle_rad": m.angle_rad,
                "saturated_fraction": m.saturated_fraction,
                "size_valid": m.size_valid,
            }
            reasons = list(m.reasons)
            if m.saturated_fraction > 0:
                reasons.append("reduce the probe exposure")
        elif quantity == "halo":
            # Offsets are spot minus halo centre, not from the target: the
            # tilt is right when the spot is in the middle of its halo,
            # wherever the beam is on the screen.
            m = measure_core_in_halo(image)
            dx, dy = m.offset
            values = {
                "dx_px": dx, "dy_px": dy,
                "core_x": m.core_x, "core_y": m.core_y,
                "halo_x": m.halo_x, "halo_y": m.halo_y,
                "halo_width_px": m.halo_width_px, "halo_area_px": m.halo_area_px,
                "core_area_px": m.core_area_px, "core_saturated": m.core_saturated,
                "core_confidence": m.core_confidence, "core_fill": m.core_fill,
            }
            reasons = list(m.reasons)
        else:
            m = measure_disc(image)
            values = {"dx_px": m.x - tx, "dy_px": m.y - ty, "diameter_px": m.diameter_px}
            reasons = list(m.reasons)

        # The server retries a frame the camera refused (2026-12-04); that it
        # had to stays on the record of the observation it produced.
        refusals = frame.get("camera_refusals") or []
        if refusals:
            reasons.append(f"the camera refused {len(refusals)} time(s) before this frame "
                           f"(server frame {refusals[0].get('frame')})")
        return Observation(
            source=self.name, quantity=quantity, values=values,
            confidence=m.confidence, reasons=tuple(reasons),
            function_mode=mode, exposure_s=exposure, image=image,
        )


# --- B: HAADF in MAG --------------------------------------------------------------


class HaadfObserver:
    """Sharpness of a HAADF frame, for focusing with CL3 (SOP 6.7).

    Sharpness is only comparable between frames with the same dwell, size and
    detector settings, so they are fixed when the observer is built.
    """

    name = "haadf"
    SUPPORTED = ("sharpness",)

    def __init__(self, microscope: Any, *, dwell_s: float, shape: tuple[int, int]):
        if not isinstance(microscope, STEMImager):
            raise TypeError(f"{type(microscope).__name__} cannot acquire a HAADF frame.")
        self.microscope = microscope
        self.dwell_s = float(dwell_s)
        self.shape = tuple(shape)

    def observe(self, quantity: str) -> Observation:
        _check_quantity(quantity, self.SUPPORTED, "HAADF")
        mode = _mode_of(self.microscope)
        _require_mode(quantity, mode)
        frame = self.microscope.acquire_haadf(self.dwell_s, self.shape)
        image = np.asarray(frame.image)
        m = sharpness(image)
        return Observation(
            source=self.name, quantity=quantity,
            values={"gradient_energy": m.gradient_energy, "normalised_variance": m.normalised_variance},
            confidence=m.confidence, reasons=m.reasons,
            function_mode=mode, exposure_s=self.dwell_s, image=image,
        )


# --- C: the operator --------------------------------------------------------------


class OperatorObserver:
    """The operator looks at the screen and answers.

    ``ask`` is anything that takes a prompt and returns the reply -- ``input``
    at the console, a GUI dialog, or a script in tests. A clear answer has
    confidence 1: it is a person's judgement and is recorded as one. An
    unclear one is asked again, up to ``max_tries``; "?" means the operator
    cannot judge, and comes back with confidence 0 so nothing acts on it.
    """

    name = "operator"
    SUPPORTED = QUANTITIES

    _QUESTIONS: dict[str, tuple[tuple[str, str], ...]] = {
        "probe": (
            ("centred", "Is the probe centred on the screen?"),
            ("round", "Is it round and evenly lit, with no tail?"),
        ),
        "halo": (("centred", "Is the bright spot in the middle of the faint halo around it?"),),
        "disc": (("centred", "Is the transmitted disc centred?"),),
        "sharpness": (("sharper", "Is the image sharper than the previous one?"),),
    }
    _YES = {"y", "yes"}
    _NO = {"n", "no"}

    def __init__(self, ask: Callable[[str], str], *, microscope: Any = None, max_tries: int = 3):
        self.ask = ask
        self.microscope = microscope
        self.max_tries = int(max_tries)

    def _yes_no(self, question: str) -> bool | None:
        prompt = f"{question} [y/n, ? = cannot tell] "
        for _ in range(self.max_tries):
            reply = str(self.ask(prompt)).strip().lower()
            if reply in self._YES:
                return True
            if reply in self._NO:
                return False
            if reply == "?":
                return None
        return None

    def observe(self, quantity: str) -> Observation:
        _check_quantity(quantity, self.SUPPORTED, "the operator")
        mode = _mode_of(self.microscope) if self.microscope is not None else None
        if mode is not None:
            _require_mode(quantity, mode)
        values: dict[str, Any] = {}
        reasons: list[str] = []
        for key, question in self._QUESTIONS[quantity]:
            answer = self._yes_no(question)
            values[key] = answer
            if answer is None:
                reasons.append(f"operator could not judge: {question}")
        confidence = 0.0 if reasons else 1.0
        return Observation(
            source=self.name, quantity=quantity, values=values,
            confidence=confidence, reasons=tuple(reasons), function_mode=mode,
        )
