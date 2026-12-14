from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np


@dataclass(slots=True)
class StagePosition:
    """Five-axis TFS stage position. Linear axes in metres, tilts in radians."""

    x: float
    y: float
    z: float
    alpha: float
    beta: float


@dataclass(slots=True)
class HAADFFrame:
    """Single HAADF acquisition.

    ``rot90_k`` records the number of CCW 90-degree rotations **already applied
    to** ``image`` at acquire time, so the frame is self-describing. Without it
    a frame cannot state its own orientation, and any pixel -> beam conversion
    has to interrogate the instrument instead — which silently returns wrong
    coordinates for a frame that was saved, passed around, or acquired by a
    differently-configured client. Pass it to
    ``geometry.pixel_to_beam_position_m``.
    """

    image: np.ndarray
    pixel_size_m: float
    unit: str
    rot90_k: int = 0

    #: Where ``pixel_size_m`` came from: one of
    #: ``metadata.conventions.PIXEL_CALIBRATION_SOURCES`` (``"vendor_reported"``,
    #: ``"measured"``, ``"unknown"``), or ``None`` for unknown. On JEOL and TFS
    #: it is ``"vendor_reported"``: the instrument's own scale for the
    #: magnification, never checked against a specimen. On the F200 that scale
    #: is 8-10 % off in normal STEM, and in quasi-parallel mode it ignores CM
    #: altogether (2026-12-11).
    pixel_size_source: str | None = None


@dataclass(slots=True)
class EDSSpectrum:
    """Single EDS spectrum, and where on the specimen it was taken."""

    counts: np.ndarray
    dispersion_ev: float
    offset_ev: float

    #: The survey the beam was positioned within, where the mechanism takes
    #: one. On JEOL the external controller acquires it as part of the same
    #: sequence and FEMTUS positions inside it, so it is the only frame the
    #: spectrum can honestly be registered to.
    haadf: "HAADFFrame | None" = None

    #: Where the beam sat, as ``(row, col)`` in pixels of ``haadf.image`` **as
    #: stored**, rotation already applied.
    #:
    #: A spectrum without this records what was measured but not where, and
    #: the survey beside it is then only a picture of the neighbourhood. The
    #: same gap ``EDSMap.region_px`` closes for a spectrum image.
    point_px: tuple[int, int] | None = None

    #: The position as it was actually sent, a fraction of the scan field in
    #: ``[-1, 1]``. Kept beside the pixel because it is what the instrument
    #: was given; the pixel is derived from it for display.
    beam_fraction: tuple[float, float] | None = None


@dataclass(slots=True)
class EDSMap:
    """Hyperspectral EDS map: one spectrum per scan position, plus a companion
    HAADF survey acquired over the same field of view for spatial reference.

    ``cube`` is the spectrum image shaped ``(rows, cols, channels)``;
    ``beam_positions_m`` holds the ``(beam_x_m, beam_y_m)`` actually used at
    each grid point so the map stays registered to ``haadf``.
    """

    cube: np.ndarray  # (rows, cols, channels)
    dispersion_ev: float
    offset_ev: float
    haadf: HAADFFrame
    beam_positions_m: np.ndarray  # (rows, cols, 2)
    scan_shape: tuple[int, int]  # (rows, cols)

    #: Where the map sits in its own survey: ``(left, top, width, height)`` in
    #: pixels of ``haadf.image`` **as returned**, rotation already applied.
    #:
    #: This is what lets a map be drawn as a box on its survey. Without it a
    #: spectrum image records what was collected but not where, which no
    #: amount of later processing can recover — the survey and the cube are
    #: both intact and the relationship between them is simply gone.
    #:
    #: ``None`` where the mechanism does not report one: the software-rastered
    #: path knows its positions in metres instead (``beam_positions_m``), and
    #: on JEOL the reverse is true.
    region_px: tuple[int, int, int, int] | None = None


@dataclass(slots=True)
class DiffractionFrame:
    """Single electron-diffraction pattern.

    ``pixel_to_inv_nm`` is **optional**, and that is the point. TFS reads a
    reciprocal calibration from TIA; JEOL exposes no equivalent accessor, and
    the arithmetic that would fill the gap —
    ``sensor_pitch / (camera_length * wavelength)`` — rests on a *nominal*
    camera length that differs from the true one by 10-20% until somebody
    calibrates against a standard. A reciprocal axis derived from it would be
    present, correctly typed, plausible and wrong, which is worse than absent:
    nothing downstream could tell. ``None`` here means "not measured", and
    ``nxem.build._image_2d`` writes bare index axes for it, exactly as it
    already does for an MDP survey with no pixel calibration.

    The inputs are recorded whether or not the calibration was resolved, so a
    calibration measured later applies to archives taken today.
    """

    image: np.ndarray
    pixel_to_inv_nm: float | None = None
    unit: str | None = None

    #: Physical pixel pitch on the sensor, metres. Measured on the F200 from
    #: ``OutputImageInformation.PixelsPerMeter`` (216663 -> 4.6155 um).
    #: Real space on the detector, **not** a reciprocal quantity.
    sensor_pitch_m: float | None = None

    #: Metres. **Nominal**, as the instrument reports it. Recorded as an input
    #: to a calibration rather than as a calibration.
    camera_length_m: float | None = None

    #: ``(width, height)`` as the camera reports it, or ``None`` when it does
    #: not. **Read back, never the request.** Binning multiplies the effective
    #: pixel pitch and so multiplies the reciprocal scale, which makes a
    #: calibration measured at one binning wrong at another — and a pattern
    #: acquired without specifying binning inherits whatever the camera was
    #: left on. ``None`` means unknown and is kept distinct from 1x1.
    binning: tuple[int, int] | None = None

    #: Volts. With the camera length this determines the wavelength, so the two
    #: together are what a later calibration needs.
    high_tension_v: float | None = None

    #: Seconds, **read back after setting**, never the requested value. The
    #: F200 camera quantises exposure to a ladder of 1740 rungs
    #: (~17.221 ms each): asking for 200 ms yields 206.656 ms, and the setter's
    #: reply reports the *index* under a key named ``ExposureTimeValue``.
    exposure_s: float | None = None

    #: Where ``pixel_to_inv_nm`` came from, or why it is absent. One of
    #: ``"femtus_worksheet"``, ``"calibration_file"``, ``"vendor"`` (TFS/TIA),
    #: or ``None``. A reader must be able to tell a measured axis from a
    #: derived one without knowing which vendor wrote the file.
    calibration_source: str | None = None

    #: The illumination the pattern was formed under, as the ED calibration
    #: key: ``"STEM"``, ``"TEM/<probe mode>"``, ``"TEM/unknown"`` or
    #: ``"unknown"`` (``metadata.ed_calibration.illumination_key``). ``None``
    #: where the vendor supplies its own calibration and no key is needed.
    illumination: str | None = None

    #: Which camera produced the pattern, in the instrument's own name for it
    #: (``TVCAM_B`` on the F200, ``BM-Ceta`` on the Themis). Same argument as
    #: ``scan_controller`` on a frame: a microscope can carry more than one
    #: camera, they differ in pixel pitch and sensor size, and an archive that
    #: does not say which took the pattern cannot be compared with another.
    camera_name: str | None = None

    #: The CM lens's DAC value the pattern was taken at, as the calibration
    #: lookup read it: part of the ED calibration key since 2.2.1, because CM
    #: changes the reciprocal scale at a fixed camera length. ``None`` where it
    #: was not read, or the vendor supplies its own calibration.
    cm_dac: int | None = None


@dataclass(slots=True)
class TEMCameraFrame:
    """Real-space image acquired by a TEM camera.

    ``sensor_pixel_size_m`` is the physical pitch on the camera sensor, not a
    calibrated specimen pixel size. It must not be used as the image's spatial
    axis without a magnification calibration.
    """

    image: np.ndarray
    sensor_pixel_size_m: float | None = None
    binning: tuple[int, int] | None = None
    exposure_s: float | None = None
    camera_name: str | None = None


@dataclass(slots=True)
class HeldBeamPattern:
    """A diffraction pattern taken with the beam held at an MDP LUT position.

    ``beam`` is what the server could see of where the beam was: ``requested``
    (normalised ``[x, y]``), ``signal`` (detector mean at the point just before
    the exposure), ``lut_position_before`` / ``lut_position_after`` (the
    controller's own read-back either side of it) and timing.
    """

    frame: DiffractionFrame
    beam: dict


class ScreenPosition(str, Enum):
    UP = "up"
    DOWN = "down"
    MOVING = "moving"
    UNKNOWN = "unknown"
