"""TFS Spectra server — runs on the microscope PC; talks COM, speaks ZMQ.

The routes are PORTED FROM ``themis_server.py`` and await on-scope
validation: ``probe_spec`` is the only body here that has been round-tripped
against the instrument. What the Talos survey (2026-08-24) did settle is
which of the Themis assumptions cannot hold, and those are the only places
this file diverges:

  - ``Stage.Holder = 1`` — a single-tilt holder, so B is absent. Every stage
    axis is read on its own and an unreadable one reports NaN rather than
    taking the whole position down with it; a move that asks for a delta on
    an axis this holder does not have is refused by name.
  - ``Acquisition.Cameras`` is EMPTY — this is a Velox-era Talos and BM-Ceta
    is reachable only from AutoScript. ``point_ed_without_window`` therefore
    raises a ``RuntimeError`` saying so, rather than searching a collection
    that is known to have nothing in it.
  - ``XrayServer().DispersionNames`` has 9 entries (0-8), so the Themis
    default of 14 addresses a dispersion this scope does not have.

Everything else is the Themis code. TIA is present and answers, and
``Acquisition.Detectors`` contains ``HAADF``, so the TIA window management
and the HAADF and EDS routes are ported whole; values that could not be
checked from a read-only survey are marked "unvalidated on the Talos" where
they appear.

Foot-gun warning: ``ESVision.Application`` exposes a ``.Microscope()`` server
with read/write properties ``StemMagnification``, ``HighTension``, etc. Those
writes change TIA's own opinion of the column for image-header purposes — they
do **not** drive the column. Use ``TEMScripting.Instrument`` (``self._scope``)
for all column control. This module never writes through ``self._tia.Microscope()``.

Run on the Spectra PC:

    python -m nimbus.servers.tfs.spectra_server --port 7001
"""

from __future__ import annotations

import argparse
import contextlib
import pickle
import signal
import sys

import numpy as np

# COM imports are guarded so this module is at least *importable* on dev
# machines (where comtypes can't bind to anything). Construction of
# ``TIAControl`` still fails outside Windows + TIA, which is the right
# behaviour — only the microscope PC should be instantiating it.
#
# themis_server also imports ``comtypes.safearray.safearray_as_ndarray``, which
# it needs to read a camera image out of a SAFEARRAY. Nothing here does: this
# instrument has no TEMScripting camera, so there is no such read on this path.
try:
    from comtypes.client import CreateObject

    _HAS_COMTYPES = True
except ImportError:  # pragma: no cover — server is Windows-only
    CreateObject = None  # type: ignore[assignment]
    _HAS_COMTYPES = False

import zmq

from ..runlock import RunLock


# --- Instrument-state field set ------------------------------------------
#
# Duplicated from ``nimbus.metadata.fields.INSTRUMENT_STATE_FIELDS`` and it has
# to be: this server runs standalone on the microscope PC and deliberately
# imports nothing from the nimbus package, so it cannot share the constant.
#
# The duplication is made safe rather than tidy — a test asserts the two lists
# are identical, so they cannot drift apart silently. If you add a field in one
# place the test fails until you add it in the other.
_INSTRUMENT_STATE_FIELDS = (
    "defocus",
    "magnification",
    "camera_length",
    "semi_convergence_angle",
    "field_of_view",
    "probe",
    "probe_current",
    "emission_current",
    "rotation",
    "imaging_mode",
    "function_mode",
    "high_tension",
    "screen_current",
    "dwell_time",
    "detector_gain",
    "detector_offset",
    "eds_dead_time",
    "eds_input_count_rate",
    "eds_output_count_rate",
)


# --- Stage axis mask constants (TEMScripting StageAxes enum) -------------
AXIS_X = 1
AXIS_Y = 2
AXIS_XY = 3
AXIS_Z = 4
AXIS_A = 8
AXIS_B = 16

#: COM property names of the stage axes, in the order the wire tuple carries
#: them. Named rather than unrolled because each one has to be read on its own
#: — see ``_read_axis``.
STAGE_AXES = ("X", "Y", "Z", "A", "B")

# --- TIA enum constants --------------------------------------------------
# Names are documented in the auto-generated comtypes wrappers; integer
# values verified against `_A95A2BC4_..._0_1_0.py` in the FEI venv snapshot.
TIA_ACQUIRE_MODE_CONTINUOUS = 0
TIA_ACQUIRE_MODE_SINGLE = 1
TIA_SCAN_MODE_SPOT = 0
TIA_SCAN_MODE_LINE = 1
TIA_SCAN_MODE_FRAME = 2

# --- VARIANT_BOOL read-back values ---------------------------------------
# comtypes normally hands a Python bool back from a VARIANT_BOOL property,
# but raw/marshalled values also turn up: 0 is VARIANT_FALSE and -1 is
# VARIANT_TRUE (some paths give 1). Nothing else is a state.
VARIANT_FALSE_VALUES = (0,)
VARIANT_TRUE_VALUES = (-1, 1)


def _variant_bool(value, what: str) -> bool:
    """Normalise a COM VARIANT_BOOL read-back to a plain Python bool.

    Constraint: an unrecognised value must **raise**, never collapse to
    ``False``. ``None`` is what an absent/failed property read looks like,
    and for the beam blanker ``False`` means "beam is on the sample" — so a
    silent coercion would report a definite unblanked state we never read.
    Callers are on a dose-safety path; unknown is an error, not a value.
    """
    if value is True or value is False:
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        if value in VARIANT_FALSE_VALUES:
            return False
        if value in VARIANT_TRUE_VALUES:
            return True
    raise RuntimeError(f"{what} unknown (COM returned {value!r})")


# --- Camera.MainScreen ScreenPosition enum -------------------------------
SCREEN_MOVING = 1
SCREEN_UP = 2
SCREEN_DOWN = 3


class TIAControl:
    """Thin Pythonic wrapper around the four FEI/TFS COM objects used by
    the Spectra acquisition stack: TEMScripting.Instrument + ESVision.Application
    (XrayServer / AcquisitionManager / ScanningServer / CCDServer).

    Methods correspond 1:1 to ZMQ message ``type`` values dispatched by
    ``spectra_server.main``. They return raw tuples / primitives suitable for
    pickling onto the wire; the client (``TFSMicroscopeBase``) parses them
    into typed dataclasses.
    """

    def __init__(self) -> None:
        if not _HAS_COMTYPES:
            raise RuntimeError(
                "comtypes is unavailable — TIAControl can only run on the "
                "microscope PC."
            )
        self._scope = CreateObject("TEMScripting.Instrument")
        self._tia = CreateObject("ESVision.Application")
        self._acq = self._scope.Acquisition
        self._ill = self._scope.Illumination
        self._proj = self._scope.Projection
        self._stage = self._scope.Stage
        self._cam = self._scope.Camera
        self._acq_manager = self._tia.AcquisitionManager()
        self._xray = self._tia.XrayServer()
        self._ccd = self._tia.CCDServer()
        self._scan = self._tia.ScanningServer()

        self._acq.RemoveAllAcqDevices()

    # ----- internal helpers ----------------------------------------------

    def _detector_by_name(self, name: str):
        detectors = self._acq.Detectors
        for i in range(detectors.Count):
            d = detectors.Item(i)
            if d.Info.Name == name:
                return d
        names = [detectors.Item(i).Info.Name for i in range(detectors.Count)]
        raise KeyError(f"Detector {name!r} not found. Available: {names!r}")

    def _ensure_window(self, sizeX: int, sizeY: int, window_name: str) -> None:
        win_names = self._tia.DisplayWindowNames()
        for i in range(win_names.count):
            if win_names[i] == window_name:
                self._w2d = self._tia.FindDisplayWindow(window_name)
                self._d1 = self._w2d.FindDisplay("Image 1 Display")
                self._tia.ActivateDisplayWindow(window_name)
                if self._d1 is not None:
                    self._disp = self._d1.Image
                else:
                    self._d1 = self._w2d.addDisplay("Image 1 Display", 0, 0, 3, 1)
                    self._disp = self._d1.AddImage(
                        "Image 1", sizeX, sizeY, self._tia.Calibration2D(0, 0, 1, 1, 0, 0)
                    )
                return
        self._w2d = self._tia.AddDisplayWindow()
        self._w2d.name = window_name
        self._d1 = self._w2d.addDisplay("Image 1 Display", 0, 0, 3, 1)
        self._disp = self._d1.AddImage(
            "Image 1", sizeX, sizeY, self._tia.Calibration2D(0, 0, 1, 1, 0, 0)
        )
        self._tia.ActivateDisplayWindow(window_name)

    def _ensure_edx_window(self, window_name: str) -> None:
        win_names = self._tia.DisplayWindowNames()
        for i in range(win_names.count):
            if win_names[i] == window_name:
                self._w_edx = self._tia.FindDisplayWindow(window_name)
                self._d_edx = self._w_edx.FindDisplay("EDX Display")
                self._tia.ActivateDisplayWindow(window_name)
                if self._d_edx is not None:
                    self._pr1 = self._d_edx.FindObject("EDX Spectrum")
                else:
                    self._d_edx = self._w_edx.addDisplay("EDX Display", 2, 2, 3, 1)
                    self._pr1 = self._d_edx.AddSpectrum(
                        "EDX Spectrum", 4000, self._tia.Calibration1D(0, 1, 0)
                    )
                return
        self._w_edx = self._tia.AddDisplayWindow()
        self._w_edx.name = window_name
        self._d_edx = self._w_edx.addDisplay("EDX Display", 2, 2, 3, 1)
        self._pr1 = self._d_edx.AddSpectrum(
            "EDX Spectrum", 4000, self._tia.Calibration1D(0, 1, 0)
        )
        self._tia.ActivateDisplayWindow(window_name)

    # ----- column / stage state ------------------------------------------

    @staticmethod
    def _read_axis(position, axis: str) -> float:
        """One stage axis, or NaN when this holder does not have it.

        ``Stage.Holder`` reads 1 on the Talos — a single-tilt holder — so B is
        absent and the COM read either raises or answers with nothing usable.
        NaN rather than 0.0 because zero claims a beta tilt of zero degrees
        that nothing measured, while NaN says "no such axis" and surfaces
        immediately if anything does arithmetic with it. Same convention as
        ``AutoScriptTransport._get_stage_pos``, which found ``b is None`` on
        this instrument.
        """
        try:
            value = getattr(position, axis)
        except Exception:  # noqa: BLE001 — an absent axis is a COM error here
            return float("nan")
        if value is None:
            return float("nan")
        return float(value)

    def get_stage_pos(self):
        p = self._stage.Position
        return tuple(self._read_axis(p, axis) for axis in STAGE_AXES)

    def move_stage_delta(
        self, dX=0.0, dY=0.0, dZ=0.0, dA=0.0, dB=0.0, axis=AXIS_XY, speed=None
    ):
        """Move stage by deltas. If ``speed`` is given, use
        ``Stage.GotoWithSpeed`` (m/s for linear, rad/s for tilt). ``speed``
        is per the TFS COM API: typical safe range is ~1e-6 to ~1e-4 m/s
        for linear axes; lower values reduce backlash.

        Unlike the Themis, an axis is only incremented once it has been read
        back: a single-tilt holder has no B, and adding to a property that
        does not answer would fail the whole move. An axis that cannot be read
        is skipped when its delta is zero and named in an error when it is
        not — a requested motion is never silently dropped.
        """
        p = self._stage.Position
        deltas = (dX, dY, dZ, dA, dB)
        for name, delta in zip(STAGE_AXES, deltas):
            delta = float(delta)
            current = self._read_axis(p, name)
            if current != current:  # NaN: the axis did not read
                if delta:
                    raise RuntimeError(
                        f"stage axis {name} does not read on this holder "
                        f"(Stage.Holder={self._stage.Holder}); cannot move it "
                        f"by {delta}"
                    )
                continue
            if delta:
                setattr(p, name, current + delta)
        if speed is None:
            self._stage.GoTo(p, axis)
        else:
            self._stage.GotoWithSpeed(p, axis, float(speed))
        return self.get_stage_pos()

    def change_defocus(self, df: float) -> float:
        self._proj.Defocus = float(self._proj.Defocus) + float(df)
        return float(self._proj.Defocus)

    def set_defocus(self, df: float) -> float:
        """Absolute defocus setter — used by the client-side autofocus loop."""
        self._proj.Defocus = float(df)
        return float(self._proj.Defocus)

    def get_defocus(self) -> float:
        """Current defocus, metres."""
        return float(self._proj.Defocus)

    def get_instrument_state(self) -> dict:
        """Every scalar in one COM sweep, read as close together as possible.

        Per-field isolation is deliberate. These are COM property reads whose
        availability varies with instrument configuration, mode and installed
        options: camera length is meaningless outside diffraction/STEM mode,
        EDS counters only exist while the detector is live. A single try block
        would mean one unsupported property nulls the whole snapshot, which is
        exactly the failure the null list is meant to prevent.

        Each field therefore fails independently and records **why** in
        ``_unavailable``, so a caller can distinguish "this instrument does not
        have it" from "nobody looked" from "the property name is wrong". On
        this scope that isolation is doing real work rather than guarding a
        hypothetical: the fields that need a TIA display window or a
        TEMScripting camera have neither here, and they land in
        ``_unavailable`` instead of taking the snapshot down.

        UNVALIDATED on the Talos: every property below except Defocus has yet
        to be read from this instrument. Expect some to move.
        """
        state = {name: None for name in _INSTRUMENT_STATE_FIELDS}
        unavailable = {}

        def read(field, getter):
            try:
                state[field] = getter()
            except Exception as exc:  # COMError and friends
                unavailable[field] = "%s: %s" % (type(exc).__name__, exc)

        read("defocus", lambda: float(self._proj.Defocus))
        read("magnification", lambda: float(self._proj.Magnification))
        read("camera_length", lambda: float(self._proj.CameraLength))
        read("semi_convergence_angle", lambda: float(self._ill.ConvergenceAngle))
        # StemFullScanFieldOfView is a Vector, not a scalar — float() on the
        # raw pointer is what the 2026-08-24 live run recorded as
        # "could not convert string to float: <POINTER(Vector)>". The scan is
        # square, so X alone is the field of view.
        read("field_of_view", lambda: float(self._ill.StemFullScanFieldOfView.X))
        read("probe", lambda: int(self._ill.SpotsizeIndex))
        # TFS exposes a real beam current at the specimen, so probe_current
        # here means what the schema says it means. The JEOL side does not:
        # its only current reading is gun emission, which is a different
        # quantity by orders of magnitude and is recorded as emission_current.
        # Live 2026-08-24: Illumination.BeamCurrent does not exist on this
        # Talos (AttributeError) — the read stays so the miss is recorded,
        # and dose needs another source here.
        read("probe_current", lambda: float(self._ill.BeamCurrent))
        read("high_tension", lambda: float(self._scope.Gun.HTValue))
        read("screen_current", lambda: float(self._cam.ScreenCurrent))

        def _scan_rotation():
            # This TIA build answered "Unknown name" for ScanRotation on the
            # 2026-08-24 live run; Rotation is the other name the wrappers
            # use. Whichever answers first wins; both missing is a finding.
            try:
                return float(self._scan.ScanRotation)
            except Exception:
                return float(self._scan.Rotation)

        read("rotation", _scan_rotation)

        # Imaging mode. NXem has no term for this, so it is written into our
        # own collection — but it is what makes magnification and camera_length
        # interpretable, since camera_length still reads outside STEM where it
        # means nothing.
        #
        # Reading InstrumentMode is safe. Only the *setter* is on the DO NOT
        # TOUCH list (switching mode mid-acquisition), and nothing here writes.
        # TEMScripting InstrumentMode: 0 = TEM, 1 = STEM.
        read(
            "imaging_mode",
            lambda: ("TEM", "STEM")[int(self._scope.InstrumentModeControl.InstrumentMode)],
        )
        # TFS names the projection sub-mode differently from JEOL's function
        # mode, but it answers the same question: imaging or diffraction.
        # ProjectionSubMode: 1 = LM, 2 = Mi, 3 = SA, 4 = Mh, 5 = LAD, 6 = D.
        read("function_mode", lambda: str(self._proj.SubModeString))
        # ScanningServer.DwellTime read 2.5e-07 on this scope's TIA
        # (2026-08-24 check), so it is a real accessor, not a guess.
        read("dwell_time", lambda: float(self._scan.DwellTime))
        # Detector gain/offset are TIA detector settings whose accessor is
        # still unconfirmed. EDS counters live on the XrayServer and are only
        # meaningful while an acquisition is running. Explicit nulls, not
        # guesses.
        for field in (
            "detector_gain",
            "detector_offset",
            "eds_dead_time",
            "eds_input_count_rate",
            "eds_output_count_rate",
        ):
            unavailable[field] = "not yet mapped to a TIA accessor"

        state["_unavailable"] = unavailable
        return state

    def set_stem_magnification(self, mag: float) -> float:
        self._ill.StemMagnification = float(mag)
        return float(self._proj.Magnification)

    def get_stem_magnification(self) -> float:
        """Read the STEM magnification (TEM scripting:
        ``Instrument.Illumination.StemMagnification``, a double).

        Note this is the *illumination* STEM mag, the same property
        ``set_stem_magnification`` writes — not ``Projection.Magnification``
        (the TEM-mode imaging mag), which reads meaninglessly in STEM.

        The ``float()`` cast is load-bearing: the reply is pickled to a client
        running numpy 2.x while this server runs numpy<2, so only plain Python
        scalars may go on the wire.
        """
        return float(self._ill.StemMagnification)

    # ----- beam blanker ---------------------------------------------------

    def _force_blank(self) -> str:
        """Best-effort re-blank after a failed or ambiguous blanker operation.

        Never raises: the caller is already reporting an error and needs the
        outcome of this attempt in that message, not to be pre-empted by a
        second COM failure. Returns a phrase naming the *final* state, which
        is either confirmed blanked or explicitly unknown — never assumed.
        """
        try:
            if self.set_beam_blanked(True) is True:
                return "beam re-blanked, final state CONFIRMED BLANKED"
            return (
                "re-blank attempted but final state is UNKNOWN "
                "(read-back did not confirm blanked)"
            )
        except Exception as exc:  # noqa: BLE001 — best effort, must not mask
            return (
                f"re-blank attempted but final state is UNKNOWN "
                f"(COM error during re-blank: {exc!r})"
            )

    def blank_beam(self, on: bool) -> bool:
        """Blank (``on=True``) or unblank the beam.

        TEM scripting: ``Instrument.Illumination.BeamBlanked`` (bool,
        get/set) — the same property the acquisition routines toggle around
        every exposure. Not ``BlankerShutter``, which overrides the shutter
        interlocks.

        Fail-closed contract, because this is a dose guard:
          * ``on`` must be a real bool — a stray ``None`` coerced to ``False``
            would silently unblank;
          * the write is always verified by a read-back;
          * if the read-back raises, is unrecognised, or disagrees with the
            request, the beam is force-blanked and an error is raised naming
            whether the final state is confirmed blanked or unknown.

        Returns the confirmed read-back state as a plain Python bool (never a
        COM VARIANT_BOOL or numpy bool_ — the wire is pickle and the client
        runs a different numpy major version).
        """
        if not isinstance(on, bool):
            raise TypeError(f"blank_beam 'on' must be a bool, got {on!r}")
        try:
            actual = self.set_beam_blanked(on)
        except Exception as exc:  # noqa: BLE001 — COM error or unknown state
            # We do not know where the beam is. This is worst on an unblank
            # (the sample may be under an unverified beam), so blank first and
            # report second.
            outcome = self._force_blank()
            raise RuntimeError(
                f"blank_beam({on}) failed: {exc}; {outcome}"
            ) from exc
        if actual != on:
            outcome = self._force_blank()
            raise RuntimeError(
                f"blank_beam requested {on} but instrument reads {actual}; {outcome}"
            )
        return actual

    def get_beam_blank(self) -> bool:
        """The ``get_beam_blank`` wire route; delegates to
        :meth:`get_beam_blanked`, which raises rather than guessing if the
        property does not read as a recognised VARIANT_BOOL.
        """
        return self.get_beam_blanked()

    def rotation_center(self, new_center=None) -> dict[str, float]:
        rc = self._ill.RotationCenter
        if new_center is not None:
            rc.X = float(new_center[0])
            rc.Y = float(new_center[1])
        return {"X": rc.X, "Y": rc.Y}

    def beam_shift(self, new_shift=None) -> dict[str, float]:
        """Read (and optionally set) the STEM beam shift (``Illumination.Shift``).

        In STEM the image is the probe raster, so a static probe deflection via
        ``Illumination.Shift`` translates the whole field of view on the sample —
        a backlash-free fine corrector, unlike the stage. ``Shift`` is a COM
        Vector returned by value, so we read it, mutate ``.X``/``.Y``, and assign
        the whole Vector back (the documented TEM-scripting pattern for settable
        Vector properties). Units are native TIA shift units — the image-metres
        mapping is calibrated separately, not assumed here.
        """
        s = self._ill.Shift
        if new_shift is not None:
            s.X = float(new_shift[0])
            s.Y = float(new_shift[1])
            self._ill.Shift = s
        return {"X": s.X, "Y": s.Y}

    # ----- screen --------------------------------------------------------

    def screen_up(self) -> None:
        self._cam.MainScreen = SCREEN_UP

    def screen_down(self) -> None:
        self._cam.MainScreen = SCREEN_DOWN

    def get_screen_position(self) -> str:
        pos = self._cam.MainScreen
        return {SCREEN_UP: "up", SCREEN_DOWN: "down", SCREEN_MOVING: "moving"}.get(
            pos, "unknown"
        )

    # ----- HAADF ---------------------------------------------------------

    # --- beam blanker -----------------------------------------------------
    # The single COM reader/writer for the blanker: the acquisition
    # bracketing (_beam_unblanked), the blank_beam route, and _force_blank
    # all funnel through these two methods, so the fail-closed VARIANT_BOOL
    # read-back ("unknown is an error", see _variant_bool) holds on every
    # path. A structural test enforces that no other line assigns
    # Illumination.BeamBlanked.

    def get_beam_blanked(self) -> bool:
        return _variant_bool(self._ill.BeamBlanked, "beam blank state")

    def set_beam_blanked(self, blanked) -> bool:
        self._ill.BeamBlanked = bool(blanked)
        return _variant_bool(self._ill.BeamBlanked, "beam blank state")

    @contextlib.contextmanager
    def _beam_unblanked(self):
        """Unblank for the acquisition, then restore what was found.

        An acquisition should not change instrument state it was not asked to
        change: a session that had the beam unblanked must not get it blanked
        by taking a picture. Restoration runs on the failure path too — that
        is when leaving the beam on matters most, because nobody is watching a
        run that already failed.
        """
        was_blanked = self.get_beam_blanked()
        if was_blanked:
            self.set_beam_blanked(False)
        try:
            yield was_blanked
        finally:
            if was_blanked:
                self.set_beam_blanked(True)

    def acquire_haadf(self, dwell, shape, offset=(0, 0)):
        self._acq.AddAcqDevice(self._detector_by_name("HAADF"))
        sizeX, sizeY = int(shape[0]), int(shape[1])
        if self._acq_manager.IsAcquiring:
            self._acq_manager.Stop()
        self._ensure_window(sizeX, sizeY, "HAADF")
        if not self._acq_manager.DoesSetupExist("HAADF"):
            self._acq_manager.AddSetup("HAADF")
        self._acq_manager.SelectSetup("HAADF")
        scrange = self._scan.GetTotalScanRange
        length = np.maximum(sizeX, sizeY)
        startX = scrange.StartX / length * sizeX
        endX = scrange.EndX / length * sizeX
        startY = scrange.StartY / length * sizeY
        endY = scrange.EndY / length * sizeY
        resolution = (endX - startX) / sizeX
        self._scan.SetFrameScan(
            self._tia.Range2D(startX, startY, endX, endY), resolution
        )
        self._scan.DwellTime = float(dwell)
        calX = self._scan.ScanResolution
        calY = self._scan.ScanResolution
        self._scan.AcquireMode = TIA_ACQUIRE_MODE_SINGLE
        self._scan.ScanMode = TIA_SCAN_MODE_FRAME
        # "Analog3" is the Themis signal name, unvalidated on the Talos.
        self._acq_manager.LinkSignal("Analog3", self._d1.Image)
        with self._beam_unblanked():
            self._acq_manager.Start()
            while self._acq_manager.IsAcquiring:
                pass
        image_data = np.array(self._disp.Data.Array)
        unit_name = self._d1.SpatialUnit.unitString
        self._acq_manager.unlinkAllSignals()
        self._acq.RemoveAllAcqDevices()
        return image_data, calX, calY, unit_name

    def acquire_haadf_move_beam(self, dwell, shape, offset=(0, 0), beam_posX=0, beam_posY=0):
        """Acquire a HAADF survey, then park the beam at ``(beam_posX, beam_posY)``.

        Note: the beam-park happens *after* acquisition (the survey is taken
        with the normal scan), so this is "acquire survey then position beam
        for a follow-up", not "acquire HAADF with beam parked."
        """
        image_data, calX, calY, unit_name = self.acquire_haadf(dwell, shape, offset)

        scrange = self._scan.GetTotalScanRange
        if (
            beam_posX < scrange.StartX
            or beam_posX > scrange.EndX
            or beam_posY < scrange.StartY
            or beam_posY > scrange.EndY
        ):
            print(
                f"[WARN] Beam position ({beam_posX}, {beam_posY}) outside scan "
                f"range X:[{scrange.StartX},{scrange.EndX}] "
                f"Y:[{scrange.StartY},{scrange.EndY}]; not parking."
            )
            return image_data, calX, calY, unit_name

        marker = self._d1.FindObject("wtipBeamMarker")
        if marker is None:
            self._d1.AddBeamPositionMarker(
                "wtipBeamMarker", self._tia.Position2D(beam_posX, beam_posY)
            )
        else:
            marker.Position = self._tia.Position2D(beam_posX, beam_posY)
        self._scan.BeamPosition = self._tia.Position2D(beam_posX, beam_posY)
        return image_data, calX, calY, unit_name

    def acquire_haadf_live_scan(self, dwell, shape, offset=(0, 0)):
        self._acq.AddAcqDevice(self._detector_by_name("HAADF"))
        sizeX, sizeY = int(shape[0]), int(shape[1])
        if self._acq_manager.IsAcquiring:
            self._acq_manager.Stop()
        self._ensure_window(sizeX, sizeY, "HAADF Live Scan")
        if not self._acq_manager.DoesSetupExist("HAADF Live Scan"):
            self._acq_manager.AddSetup("HAADF Live Scan")
        self._acq_manager.SelectSetup("HAADF Live Scan")
        scrange = self._scan.GetTotalScanRange
        length = np.maximum(sizeX, sizeY)
        startX = scrange.StartX / length * sizeX
        endX = scrange.EndX / length * sizeX
        startY = scrange.StartY / length * sizeY
        endY = scrange.EndY / length * sizeY
        resolution = (endX - startX) / sizeX
        self._scan.SetFrameScan(
            self._tia.Range2D(startX, startY, endX, endY), resolution
        )
        self._scan.DwellTime = float(dwell)
        self._scan.AcquireMode = TIA_ACQUIRE_MODE_CONTINUOUS
        self._scan.ScanMode = TIA_SCAN_MODE_FRAME
        # "Analog3" is the Themis signal name, unvalidated on the Talos.
        self._acq_manager.LinkSignal("Analog3", self._d1.Image)
        # A start/stop pair cannot use the context manager: the beam stays
        # unblanked between two separate calls. The state found at start is
        # remembered so stop restores it, rather than blanking unconditionally
        # and changing what the operator had set.
        self._blank_state_before_live = self.get_beam_blanked()
        if self._blank_state_before_live:
            self.set_beam_blanked(False)
        self._acq_manager.Start()

    def stop_haadf_live_scan(self) -> None:
        if self._acq_manager.IsAcquiring:
            self._acq_manager.Stop()
        # Defaults to True if stop is called without a matching start: a live
        # scan that nobody started is not a reason to leave the beam on.
        if getattr(self, "_blank_state_before_live", True):
            self.set_beam_blanked(True)
        self._acq_manager.unlinkAllSignals()
        self._acq.RemoveAllAcqDevices()

    # ----- EDS -----------------------------------------------------------

    # The Themis defaults were dispersion 14 and spot 3. Index 14 addresses a
    # dispersion this scope does not have — ``probe_spec`` read 9 entries here,
    # so 0-8 is the whole range — and the client sends the index explicitly on
    # every call, so these defaults only ever fire for a direct caller. They
    # are set to the Talos values so that caller gets a working acquisition
    # rather than an out-of-range COM error.
    def acquire_point_edx(
        self, beamposition, eds_dwell=0.1, dispersion_number=0, spotnumber=5
    ):
        self._acq_manager.Reset()
        if self._acq_manager.IsAcquiring:
            self._acq_manager.Stop()
        prev_spotnumber = self._ill.SpotsizeIndex
        self._ill.SpotsizeIndex = int(spotnumber)
        self._ensure_edx_window("EDX Window")
        if not self._acq_manager.DoesSetupExist("EDX Window"):
            self._acq_manager.AddSetup("EDX Window")
        self._acq_manager.SelectSetup("EDX Window")
        self._xray.AcquireMode = TIA_ACQUIRE_MODE_SINGLE
        self._xray.DwellTime = float(eds_dwell)
        self._xray.Dispersion = self._xray.DispersionNames[int(dispersion_number)]
        self._acq_manager.LinkSignal("EDX", self._pr1)
        self._acq_manager.Stop()
        if not self._acq_manager.CanStart:
            print("[WARN] EDX cannot start")
        self._acq_manager.Reset()
        pos = self._tia.PositionCollection()
        pos.AddPosition(beamposition[0], beamposition[1])
        with self._beam_unblanked():
            self._acq_manager.AcquireSet(pos, eds_dwell)
            while self._acq_manager.IsAcquiring:
                pass
        edx = np.array(self._pr1.Data.Array)
        dispersion = self._pr1.Calibration.Delta
        self._ill.SpotsizeIndex = prev_spotnumber
        # Release the EDX signal and clear the accumulated spectrum series so
        # TIA frees the temporary series file
        # (C:\ProgramData\FEI\TIA\Temporary Files\EDXSeries*.ser). Without this,
        # repeated point acquisitions into the same reused display — e.g. the
        # software-rastered EDS map looping over many pixels — keep writing the
        # same .SER and TIA eventually fails with "Can't write .SER file".
        try:
            self._pr1.ClearSeries()
        except Exception:
            pass
        self._acq_manager.unlinkAllSignals()
        return edx, dispersion

    def acquire_eds_map(
        self,
        scan_shape,
        eds_dwell=0.1,
        haadf_dwell=3e-5,
        haadf_shape=(512, 512),
        offset=(0, 0),
        dispersion_number=0,
        spotnumber=5,
    ):
        """Native spectrum image: one ``AcquireSet`` over a full grid of beam
        positions, plus a companion HAADF survey acquired over the same field.

        Returns ``(cube, dispersion, haadf_image, calX, unit, beam_positions)``
        where ``cube`` is ``(rows, cols, channels)`` and ``beam_positions`` is
        ``(rows, cols, 2)`` in TIA scan coordinates — both registered to the
        companion HAADF.

        The grid spans ``GetTotalScanRange`` (same range math as
        ``acquire_haadf``); each position's spectrum is read back from the
        linked EDX spectrum object after the set completes.
        """
        rows, cols = int(scan_shape[0]), int(scan_shape[1])

        # Companion HAADF first (same field of view, normal frame raster).
        haadf_image, calX, _calY, unit_name = self.acquire_haadf(
            haadf_dwell, haadf_shape, offset
        )

        # Configure the X-ray (EDS) acquisition exactly as point EDS does.
        self._acq_manager.Reset()
        if self._acq_manager.IsAcquiring:
            self._acq_manager.Stop()
        prev_spotnumber = self._ill.SpotsizeIndex
        self._ill.SpotsizeIndex = int(spotnumber)
        self._ensure_edx_window("EDX Window")
        if not self._acq_manager.DoesSetupExist("EDX Window"):
            self._acq_manager.AddSetup("EDX Window")
        self._acq_manager.SelectSetup("EDX Window")
        self._xray.AcquireMode = TIA_ACQUIRE_MODE_SINGLE
        self._xray.DwellTime = float(eds_dwell)
        self._xray.Dispersion = self._xray.DispersionNames[int(dispersion_number)]
        self._acq_manager.LinkSignal("EDX", self._pr1)
        self._acq_manager.Stop()
        if not self._acq_manager.CanStart:
            print("[WARN] EDX map cannot start")
        self._acq_manager.Reset()

        # Build the full-grid PositionCollection across the scan range. Mirror
        # acquire_haadf's range normalisation so the grid lines up with the
        # companion HAADF field of view.
        scrange = self._scan.GetTotalScanRange
        xs = np.linspace(scrange.StartX, scrange.EndX, cols)
        # Rows run high-Y -> low-Y so cube row 0 is the top of the displayed
        # (rotated) companion HAADF, matching the software-rastered map.
        # Without this the native cube comes out vertically flipped (np.flipud)
        # relative to the HAADF and the rastered map. Both `cube` and
        # `beam_positions` are built from this order, so they stay registered.
        ys = np.linspace(scrange.EndY, scrange.StartY, rows)
        pos = self._tia.PositionCollection()
        beam_positions = np.zeros((rows, cols, 2), dtype=float)
        for r in range(rows):
            for c in range(cols):
                bx, by = float(xs[c]), float(ys[r])
                pos.AddPosition(bx, by)
                beam_positions[r, c] = (bx, by)

        # One acquisition over the whole grid.
        with self._beam_unblanked():
            self._acq_manager.AcquireSet(pos, eds_dwell)
            while self._acq_manager.IsAcquiring:
                pass

        # Read back per-position spectra into a cube. ``AcquireSet`` stores one
        # spectrum per position as a SERIES on the linked spectrum object — it
        # does NOT expose them through ``Data.Array``, which only ever returns
        # the *current* series frame. Walk the series via the ``NumberInSeries``
        # property (confirmed on the Themis: ``SeriesCount`` == n_positions, the
        # ``NumberInSeries`` setter selects a frame, and ``MoveSeries`` is not
        # available on that TIA build). Positions were added row-major
        # (index = r*cols + c), so frame i maps straight to (r, c).
        dispersion = self._pr1.Calibration.Delta
        n_positions = rows * cols
        try:
            series_count = int(self._pr1.SeriesCount)
        except Exception:
            series_count = 0

        if series_count >= n_positions:
            channels = np.asarray(self._pr1.Data.Array).shape[0]
            flat = np.zeros((n_positions, channels), dtype=float)
            for i in range(n_positions):
                self._pr1.NumberInSeries = i
                flat[i] = np.asarray(self._pr1.Data.Array)
            cube = flat.reshape(rows, cols, channels)
        else:
            # No usable series (older/!= TIA build): tile the single spectrum so
            # the shape is still correct, but warn — the map is NOT spatially
            # resolved in this case.
            print(
                f"[WARN] EDX SeriesCount={series_count} < {n_positions} "
                f"positions; returning a tiled single spectrum (the EDS map "
                f"will be spatially flat). Validate the series read-back."
            )
            raw = np.asarray(self._pr1.Data.Array)
            channels = raw.shape[0]
            cube = np.zeros((rows, cols, channels), dtype=float)
            cube[:] = raw

        self._ill.SpotsizeIndex = prev_spotnumber
        self._acq_manager.unlinkAllSignals()
        return cube, dispersion, haadf_image, calX, unit_name, beam_positions

    # ----- drift compensation (option (b) scope experiment) ---------------

    def set_drift_rate(self, x, y):
        """``ScanningServer.SetDriftRate`` — units and effect UNVALIDATED.

        TIA lists the members and documents no semantics: whether the rate
        applies to spot-mode ``AcquireSet`` positions (which is what an EDS map
        is made of), and in what units, is exactly what the next scope session
        is meant to settle. Ported whole from the Themis — the Talos survey
        found the same ``ScanningServer`` — and unvalidated on both.
        """
        self._scan.SetDriftRate(float(x), float(y))
        return self.get_drift_rate()

    def get_drift_rate(self):
        try:
            return (float(self._scan.DriftRateX), float(self._scan.DriftRateY))
        except Exception:
            return None

    # ----- ED (electron diffraction) -------------------------------------

    def acquire_point_ed_without_window(
        self,
        ExposureTime=0.1,
        ImageSize=2,
        binning=2,
        spotnumber=9,
        camera_name="BM-Ceta",
    ):
        """Refused on this instrument — there is no camera on this COM surface.

        ``probe_spec`` read ``Acquisition.Cameras`` as EMPTY here. This is a
        Velox-era Talos: BM-Ceta is real hardware, but it is presented by
        AutoScript and not by TEMScripting, so no camera name can resolve on
        this path. The Themis body would have raised a ``KeyError`` naming an
        empty candidate list, which reads like a mis-typed camera name rather
        than the structural fact it is.
        """
        raise RuntimeError(
            f"TEMScripting exposes no cameras on this instrument, so the ZMQ "
            f"route cannot acquire diffraction with camera {camera_name!r}: "
            f"Acquisition.Cameras is empty on this Velox-era Talos and BM-Ceta "
            f"is reachable only through AutoScript. Use the AutoScript "
            f"transport for camera work; the COM path here covers the scanning "
            f"detectors (HAADF) and the TIA EDS stack only."
        )

    # ----- probe ---------------------------------------------------------

    def probe_spec(self) -> dict:
        """One-time COM survey for client-side InstrumentSpec.

        Ported from ``themis_server.py`` (the working precedent), with one
        difference: every field is gathered independently, so a COM surface
        that only partly matches the Themis still returns everything it can
        and reports the failures in band. On first contact with the Talos
        each miss is a finding, and one broken accessor must not cost the
        rest of the survey.
        """
        spec: dict = {}
        failures: dict[str, str] = {}

        def gather(field, read):
            try:
                spec[field] = read()
            except Exception as exc:  # noqa: BLE001 — a miss is a finding
                failures[field] = f"{type(exc).__name__}: {exc}"

        gather(
            "product_family",
            lambda: int(self._scope.Configuration.ProductFamily),
        )
        gather(
            "condenser_lens_system",
            lambda: int(self._scope.Configuration.CondenserLensSystem),
        )
        gather("stage_holder", lambda: int(self._stage.Holder))
        gather(
            "detector_names",
            lambda: [
                self._acq.Detectors.Item(i).Info.Name
                for i in range(self._acq.Detectors.Count)
            ],
        )
        gather(
            "camera_names",
            lambda: [
                self._acq.Cameras.Item(i).Info.Name
                for i in range(self._acq.Cameras.Count)
            ],
        )
        gather(
            "eds_dispersions",
            lambda: [
                self._xray.DispersionNames[i]
                for i in range(self._xray.DispersionNames.count)
            ],
        )

        if failures:
            spec["_unavailable"] = failures
        return spec


# --- ZMQ server loop -----------------------------------------------------


#: Instructions that only read state. Everything else drives the instrument —
#: acquisitions included, since they move the beam and occupy a detector — and
#: so requires ownership.
_READ_ONLY = frozenset(
    {
        "ping",
        "get_stage_pos",
        "get_screen_position",
        "get_defocus",
        "get_instrument_state",
        "get_beam_blank",
        "get_stem_magnification",
        "get_drift_rate",
        "probe_spec",
        "lock_status",
    }
)


def _dispatch(microscope: TIAControl, msg: dict, lock=None) -> dict:
    instruction = msg.get("type")
    client_id = msg.get("client_id")

    if lock is not None:
        if instruction == "acquire_lock":
            return {
                "reply_message": "ok",
                "reply_data": lock.acquire(client_id, msg.get("info")),
            }
        if instruction == "release_lock":
            return {"reply_message": "ok", "reply_data": lock.release(client_id)}
        if instruction == "lock_status":
            return {"reply_message": "ok", "reply_data": lock.status()}
        if instruction not in _READ_ONLY:
            lock.require(client_id)

    if instruction == "ping":
        return {"reply_message": "pinged", "reply_data": None}
    elif instruction == "get_stage_pos":
        return {"reply_message": "ok", "reply_data": microscope.get_stage_pos()}
    elif instruction == "HAADF":
        data = microscope.acquire_haadf(msg["dwell"], msg["shape"], msg["offset"])
        return {"reply_message": "ok", "reply_data": data}
    elif instruction == "HAADF_beampos":
        data = microscope.acquire_haadf_move_beam(
            msg["dwell"], msg["shape"], msg["offset"], msg["x"], msg["y"]
        )
        return {"reply_message": "ok", "reply_data": data}
    elif instruction == "acquire_haadf_live_scan":
        microscope.acquire_haadf_live_scan(msg["dwell"], msg["shape"], msg["offset"])
        return {"reply_message": "ok", "reply_data": None}
    elif instruction == "stop_haadf_live_scan":
        microscope.stop_haadf_live_scan()
        return {"reply_message": "ok", "reply_data": None}
    elif instruction == "point_edx":
        data = microscope.acquire_point_edx(
            msg["beamposition"],
            msg["eds_dwell"],
            msg["dispersion_number"],
            msg["spotnumber"],
        )
        return {"reply_message": "ok", "reply_data": data}
    elif instruction == "eds_map":
        data = microscope.acquire_eds_map(
            msg["scan_shape"],
            msg["eds_dwell"],
            msg["haadf_dwell"],
            msg["haadf_shape"],
            msg["offset"],
            msg["dispersion_number"],
            msg["spotnumber"],
        )
        return {"reply_message": "ok", "reply_data": data}
    elif instruction == "set_drift_rate":
        data = microscope.set_drift_rate(msg["x"], msg["y"])
        return {"reply_message": "ok", "reply_data": data}
    elif instruction == "get_drift_rate":
        return {"reply_message": "ok", "reply_data": microscope.get_drift_rate()}
    elif instruction == "point_ed_without_window":
        data = microscope.acquire_point_ed_without_window(
            msg["ExposureTime"],
            msg["ImageSize"],
            msg["binning"],
            msg["spotnumber"],
            camera_name=msg.get("camera_name", "BM-Ceta"),
        )
        return {"reply_message": "ok", "reply_data": data}
    elif instruction == "move_stage_delta":
        # Infer axis bitmask from non-zero deltas.
        mask = 0
        if msg["dX"] or msg["dY"]:
            mask |= AXIS_XY
        if msg["dZ"]:
            mask |= AXIS_Z
        if msg["dA"]:
            mask |= AXIS_A
        if msg["dB"]:
            mask |= AXIS_B
        data = microscope.move_stage_delta(
            msg["dX"],
            msg["dY"],
            msg["dZ"],
            msg["dA"],
            msg["dB"],
            mask or AXIS_XY,
            speed=msg.get("speed"),
        )
        return {"reply_message": "ok", "reply_data": data}
    elif instruction == "change_defocus":
        df = microscope.change_defocus(msg["df"])
        return {"reply_message": "ok", "reply_data": df}
    elif instruction == "set_defocus":
        df = microscope.set_defocus(msg["df"])
        return {"reply_message": "ok", "reply_data": df}
    elif instruction == "get_defocus":
        return {"reply_message": "ok", "reply_data": microscope.get_defocus()}
    elif instruction == "get_instrument_state":
        data = microscope.get_instrument_state()
        return {"reply_message": "ok", "reply_data": data}
    elif instruction == "set_stem_magnification":
        mag = microscope.set_stem_magnification(msg["magIndex"])
        return {"reply_message": "ok", "reply_data": mag}
    elif instruction == "get_stem_magnification":
        mag = microscope.get_stem_magnification()
        return {"reply_message": "ok", "reply_data": mag}
    elif instruction == "blank_beam":
        blanked = microscope.blank_beam(msg["on"])
        return {"reply_message": "ok", "reply_data": blanked}
    elif instruction == "get_beam_blank":
        return {"reply_message": "ok", "reply_data": microscope.get_beam_blank()}
    elif instruction == "RotationCenter":
        new_center = msg.get("new_center")
        data = microscope.rotation_center(new_center)
        return {"reply_message": "ok", "reply_data": data}
    elif instruction == "BeamShift":
        new_shift = msg.get("new_shift")
        data = microscope.beam_shift(new_shift)
        return {"reply_message": "ok", "reply_data": data}
    elif instruction == "screen_up":
        microscope.screen_up()
        return {"reply_message": "ok", "reply_data": None}
    elif instruction == "screen_down":
        microscope.screen_down()
        return {"reply_message": "ok", "reply_data": None}
    elif instruction == "get_screen_position":
        data = microscope.get_screen_position()
        return {"reply_message": "ok", "reply_data": data}
    elif instruction == "probe_spec":
        return {"reply_message": "ok", "reply_data": microscope.probe_spec()}
    else:
        return {
            "reply_message": f"Unknown instruction: {instruction}",
            "reply_data": None,
        }


def main(port: int = 7001) -> None:
    microscope = TIAControl()
    lock = RunLock()
    ctx = zmq.Context()
    socket = ctx.socket(zmq.REP)
    socket.setsockopt(zmq.LINGER, 0)
    address = f"tcp://*:{port}"
    try:
        socket.bind(address)
    except zmq.ZMQError as exc:
        if getattr(exc, "errno", None) in (zmq.EADDRINUSE, 98, 10048):
            print(
                f"[ERROR] Port {port} is still in use. "
                f"Close the conflicting process and try again."
            )
            socket.close(0)
            ctx.term()
            sys.exit(1)
        raise
    print(f"[INFO] Spectra server online at {address}")

    def shutdown(_signum, _frame):
        print("\n[INFO] Shutting down Spectra server.")
        socket.close(0)
        ctx.term()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    while True:
        message = pickle.loads(socket.recv())
        instruction = message.get("type")
        print(f"[INFO] {instruction}")
        try:
            reply = _dispatch(microscope, message, lock)
        except Exception as exc:  # noqa: BLE001 — wrap any COM error into reply
            reply = {"reply_message": f"error: {exc!r}", "reply_data": None}
            print(f"[ERROR] {instruction}: {exc!r}")
        socket.send(pickle.dumps(reply))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="TFS Spectra microscope server (ZMQ + COM)."
    )
    parser.add_argument("--port", type=int, default=7001, help="ZMQ REP port")
    args = parser.parse_args()
    main(args.port)
