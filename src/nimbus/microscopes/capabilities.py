from __future__ import annotations

from typing import Protocol, runtime_checkable

from .types import (
    DiffractionFrame,
    EDSMap,
    EDSSpectrum,
    HAADFFrame,
    HeldBeamPattern,
    ScreenPosition,
    StagePosition,
    TEMCameraFrame,
)


class CapabilityUnavailableError(RuntimeError):
    """The instrument declared it cannot do what was asked.

    Raised at the point of asking rather than at the point of failing, so an
    operator finds out before an acquisition has spent specimen exposure on it.
    """


def has_capability(microscope: object, name: str) -> bool | None:
    """Whether the instrument declared ``name``.

    ``True``, ``False``, or **``None`` for "could not be determined"** —
    which is a different claim from absent and must not collapse into it.
    A server too old to declare anything returns ``None`` for everything,
    so nothing that predates this negotiation starts refusing.
    """
    return getattr(microscope, "declared_capabilities", {}).get(name)


def require_capability(microscope: object, name: str, what_for: str) -> None:
    """Refuse now if the instrument has said it cannot do this.

    Refuses only on a declared **False**. Unknown proceeds: a capability
    probe that failed is not evidence of absent hardware, and blocking an
    acquisition because a check errored would be worse than the silence
    this replaces.

    The point is *when* it fails. "EDS detector is not ready" arrived after
    the beam had been taken and a survey rastered; asked at connect it
    costs nothing and the operator can go and insert it.
    """
    declared = has_capability(microscope, name)
    if declared is False:
        reason = getattr(microscope, "undetermined_capabilities", {}).get(name)
        raise CapabilityUnavailableError(
            f"this instrument reports no {name!r}, which {what_for} "
            f"requires. Refusing before the beam is touched"
            + (f" ({reason})" if reason else "")
            + "."
        )


@runtime_checkable
class STEMImager(Protocol):
    def acquire_haadf(
        self,
        dwell: float,
        shape: tuple[int, int],
        offset: tuple[float, float] = (0.0, 0.0),
        park_beam_at: tuple[float, float] | None = None,
    ) -> HAADFFrame: ...


@runtime_checkable
class EDSSpectrometer(Protocol):
    def acquire_eds(
        self,
        beam_position: tuple[float, float],
        dwell: float,
        dispersion_index: int = ...,
        spot_size: int = ...,
    ) -> EDSSpectrum: ...


@runtime_checkable
class EDSMapper(Protocol):
    """Native spectrum-imaging capability: acquire a full EDS map in one call.

    Distinct from the software-rastered ``eds_map_scan`` workflow (which only
    needs ``STEMImager + EDSSpectrometer``); this marks instruments that drive
    the whole grid server-side (e.g. TIA ``AcquireSet`` over a full
    ``PositionCollection``).
    """

    def acquire_eds_map(
        self,
        scan_shape: tuple[int, int],
        eds_dwell: float,
        haadf_dwell: float,
        haadf_shape: tuple[int, int],
        offset: tuple[float, float] = (0.0, 0.0),
        dispersion_index: int = ...,
        spot_size: int = ...,
        #: Seconds at each pixel, once per pass, and the number of passes over
        #: the grid. These are the two numbers that determine a map on any
        #: instrument, so they belong here; ``eds_dwell`` is then the resulting
        #: total, recorded rather than divided up into a sweep count.
        #:
        #: FEMTUS's ``collection_mode`` is deliberately **absent** — it is one
        #: vendor's notion of how to terminate, and an instrument that has only
        #: one way to collect should not have to accept an argument naming it.
        dwell_per_pixel: float = ...,
        sweep_count: int = ...,
    ) -> EDSMap: ...


@runtime_checkable
class Diffractor(Protocol):
    def acquire_ed(
        self,
        exposure: float,
        image_size: int = ...,
        binning: int = ...,
        spot_size: int = ...,
    ) -> DiffractionFrame: ...


@runtime_checkable
class LUTPositioner(Protocol):
    """Beam placed by an external scan controller's lookup table (JEOL MDP).

    Positions are normalised ``[-1, 1]`` in the field of the MDP survey, so a
    survey pixel becomes a beam position through ``pixel_to_normalised`` with
    no pixel calibration in between.
    """

    def acquire_haadf_mdp(self, dwell: float, shape: tuple[int, int] = ...) -> HAADFFrame: ...

    def acquire_signal_at(
        self, positions: list[tuple[float, float]], dwell: float = ...,
        samples_per_point: int = ...,
    ) -> list[float]: ...

    def acquire_ed_at(
        self, position: tuple[float, float], exposure: float, image_size: int | None = ...,
        binning: int | None = ...,
    ) -> HeldBeamPattern: ...


@runtime_checkable
class TEMCameraImager(Protocol):
    def get_function_mode(self) -> dict: ...

    def select_function_mode(
        self, name: str, settle_s: float = ...
    ) -> dict: ...

    def acquire_tem_image(
        self,
        exposure: float,
        image_size: int = ...,
        binning: int = ...,
    ) -> TEMCameraFrame: ...


@runtime_checkable
class Tiltable(Protocol):
    def move_stage_by(
        self,
        dx: float = 0.0,
        dy: float = 0.0,
        dz: float = 0.0,
        da: float = 0.0,
        db: float = 0.0,
        speed: float | None = None,
    ) -> StagePosition: ...

    def get_stage_position(self) -> StagePosition: ...


class DualTiltable(Tiltable, Protocol):
    """Both alpha and beta tilt usable. Runtime detection (via Stage.Holder)
    lands in PR 2; for now this is a marker subclass of Tiltable."""


@runtime_checkable
class LiveScannable(Protocol):
    def start_live_scan(
        self,
        dwell: float,
        shape: tuple[int, int],
        offset: tuple[float, float] = (0.0, 0.0),
    ) -> None: ...

    def stop_live_scan(self) -> None: ...


@runtime_checkable
class FocusControl(Protocol):
    def set_defocus(self, df_m: float) -> float: ...

    def change_defocus(self, df_m: float) -> float: ...

    def get_defocus(self) -> float:
        """Current defocus in metres.

        Read-only companion to the two setters, which already had to read the
        value in order to return it. Note the unit: NXem types ``defocus`` as
        NX_LENGTH, so a vendor exposing only a raw lens DAC cannot satisfy this
        without a calibration.
        """
        ...


@runtime_checkable
class BeamShiftable(Protocol):
    """Backlash-free fine field-of-view corrector via ``Illumination.Shift``.

    In STEM a static probe deflection translates the whole FOV on the sample.
    Values are native TIA shift units; the image-metres mapping is calibrated
    per session (see the beam-shift calibration workflow), not assumed.
    """

    def get_beam_shift(self) -> dict[str, float]: ...

    def set_beam_shift(self, x: float, y: float) -> dict[str, float]: ...

    def add_beam_shift(self, dx: float, dy: float) -> dict[str, float]: ...


@runtime_checkable
class MagnificationReadable(Protocol):
    """STEM magnification read-back (``Illumination.StemMagnification``).

    Separate from ``set_stem_magnification``: a client may be able to command
    a magnification on a server that predates the read-back route, so the
    remote view can't assume one implies the other.

    Scope: client-side shape check only, as for :class:`BeamBlanker` — the
    remote answer comes from
    ``TFSMicroscopeBase.probe_stem_magnification()``.
    """

    def get_stem_magnification(self) -> float: ...


@runtime_checkable
class InstrumentState(Protocol):
    """Read the instrument's scalar state in a **single** round trip.

    Deliberately one method returning a dict rather than a dozen individual
    getters, for two reasons.

    *Clock skew.* The hard constraint is one full snapshot per acquisition,
    taken at acquisition time and never reconciled from separate logs. Twelve
    getters over a network transport are twelve round trips at twelve different
    moments; one call is one moment. On JEOL this matters more still, because
    column state, detector settings and EDS status live behind three separate
    services.

    *Partial support is the norm.* Vendors differ per field, not per group —
    JEOL exposes high tension but may expose no beam current at all, and its
    defocus is a raw DAC. A twelve-method protocol nobody can fully implement
    is not a contract. Implementations return every key in
    ``INSTRUMENT_STATE_FIELDS`` and set unavailable ones to ``None``, so a gap
    is visible rather than absent.
    """

    def get_instrument_state(self) -> dict[str, object]: ...


@runtime_checkable
class ScreenReadable(Protocol):
    """Can report where the fluorescent screen is.

    Split out from ``ScreenControl`` when JEOL arrived, because the two are
    genuinely separate capabilities and bundling them made the metadata lie.
    JEOL can read the screen position but must never move it —
    ``Detector3.SetScreen`` is on the ``SAFETY.md`` DO NOT TOUCH list — so an
    instrument that satisfied only half of a combined protocol was recorded by
    ``acquisition_snapshot`` as unable to read it at all.

    Read capability is what the snapshot needs; drive capability is a
    different question and belongs to ``ScreenControl`` below.
    """

    def get_screen_position(self) -> ScreenPosition: ...


@runtime_checkable
class ScreenControl(ScreenReadable, Protocol):
    """Can also drive the screen. Strictly stronger than ``ScreenReadable``.

    TFS satisfies this; JEOL deliberately does not.
    """

    def screen_up(self) -> None: ...

    def screen_down(self) -> None: ...


@runtime_checkable
class BeamBlanker(Protocol):
    """Read and set the beam blanker.

    Optional: not every instrument exposes it, and an acquisition on one that
    does not is still valid. Gate with ``isinstance`` like the other
    capabilities.

    The contract is **state-restoring**, and that is the whole design. A
    caller unblanks to acquire and puts back what it found, so an operator who
    blanked deliberately — a beam-sensitive specimen, or stepping away — does
    not return to an irradiated sample. Leaving the beam on is the risk;
    reading the blanker never was.

    ``isinstance`` here is a client-side shape check only: it passes even when
    the server on the other end of the socket predates the blanker routes.
    The remote truth comes from ``TFSMicroscopeBase.probe_beam_blank()``.
    """

    def get_beam_blanked(self) -> bool: ...

    def set_beam_blanked(self, blanked: bool) -> bool: ...


@runtime_checkable
class DetectorMechanics(Protocol):
    """Can move the HAADF detector in and out of the beam path.

    Optional and vendor-specific: JEOL exposes it, TFS does not. Gate with
    ``isinstance`` like every other optional capability here.

    Separate from ``STEMImager`` on purpose. Acquiring a HAADF frame and moving
    the detector that acquires it are different powers, and a vendor may have
    the first without the second — the same reason ``ScreenReadable`` was split
    from ``ScreenControl`` when JEOL arrived.

    **This exists because the modalities conflict.** An inserted HAADF sits in
    the beam path, so the camera cannot see past it and diffraction requires
    retracting it first. Any workflow acquiring both has to sequence that, and
    sequencing is the workflow's decision — this protocol only provides the
    means.
    """

    def get_detector_inserted(self) -> bool: ...

    def insert_detector(self) -> bool: ...

    def retract_detector(self) -> bool: ...


@runtime_checkable
class ApertureControl(Protocol):
    """Can read and move motorised apertures by hole (0 = open, out of the beam).

    The hole only: centring an aperture is not part of it. Names are the
    instrument's ("CLA", "OLA", "HCA", "SAA" on JEOL). Declared on the server
    as the ``aperture_control`` capability.
    """

    def get_aperture(self, aperture: str) -> dict: ...

    def set_aperture_hole(self, aperture: str, hole: int) -> dict: ...


@runtime_checkable
class FunctionModeControl(Protocol):
    """Can read and change the column's imaging function mode.

    Optional and vendor-specific: JEOL exposes it through ``EOS3``, TFS does
    not, and the two vendors do not describe their optics with the same set of
    modes — so this is deliberately *not* a mapping onto common names. The mode
    names are the instrument's own, and ``get_function_mode`` reports which
    vocabulary is in force.

    **Reading is separate from changing in practice, not in this protocol.**
    Every instrument that can switch can also read, so splitting them the way
    ``ScreenReadable`` and ``ScreenControl`` are split would buy nothing;
    ``imaging_mode`` is already reported by ``InstrumentState`` for a column
    that can only be read.

    Changing mode is a lens excursion that alters the dose condition on the
    specimen, so a workflow that does it unattended is making a claim about the
    specimen's tolerance. That is the workflow's decision — this protocol only
    provides the means, exactly as ``DetectorMechanics`` does for the detector
    the two modalities fight over.
    """

    def get_function_mode(self) -> dict[str, object]: ...

    def select_function_mode(
        self, name: str, settle_s: float = 0.0
    ) -> dict[str, object]: ...


@runtime_checkable
class OpticsControl(Protocol):
    """Reads and writes the condenser optics used to align a quasi-parallel probe.

    JEOL-specific in practice: the lens and deflector names are the F200's,
    each identified on the instrument by perturbation (2026-11-09). Values are
    raw 16-bit DAC integers, and FLC (free lens control) is per lens.

    Writes are primitives: a range check and a read-back, nothing else. Step
    limits, per-mode baselines and restoring the column belong to
    ``alignments.optics_session.OpticsSession``; call these through it.
    """

    def get_optics_state(self) -> dict[str, object]: ...

    def set_deflector(self, name: str, x: int, y: int) -> dict[str, object]: ...

    def set_lens_flc(self, name: str, value: int) -> dict[str, object]: ...

    def release_lens_flc(self, name: str) -> dict[str, object]: ...


@runtime_checkable
class BeamImager(Protocol):
    """Can show the beam on the screen camera: the probe in STEM ALIGN, the
    transmitted disc in MAG. Every alignment observation comes from here; the
    bottom camera (TVCAM_B) is for the final diffraction capture only.

    On JEOL this is the camera watching the fluorescent screen ("Flu Cam" in
    TEM Center), declared on the server with ``--beam-camera`` once its name
    is known; until then the ``beam_camera`` capability is False. Returns at
    least ``{"image": array, "exposure_s": float, "function_mode": dict}``,
    the exposure being the camera's read-back.
    """

    def acquire_beam_image(self, exposure_s: float) -> dict[str, object]: ...



@runtime_checkable
class BeamParker(Protocol):
    """Can move a parked STEM beam within the last survey's field, without
    rastering again. What makes point-by-point 4D-STEM affordable: one survey,
    then a park and a pattern per point. Refuses without a survey to refer to.
    """

    def park_beam(self, position_m: tuple[float, float]) -> dict[str, object]: ...
