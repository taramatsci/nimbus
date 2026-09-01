"""TFS Themis server — runs on the microscope PC; talks COM, speaks ZMQ.

Originally written by Tara Mishra (LBL) as ``themis_server_new.py`` for the
NCEM Themis. This module ports that code into the ``nimbus`` package
with the following changes:

  - typo fix:   ``set_stem_mangification`` → ``set_stem_magnification``
  - typo fix:   ``Acqparams.ExpsosureTime`` → ``Acqparams.ExposureTime``
                (previously silently dropped the exposure-time value)
  - case fix:   ``Ill.SpotsizeIndex`` vs ``SpotSizeIndex`` — unified on
                ``SpotsizeIndex`` (the TLB-defined name)
  - new route:  ``set_defocus`` (absolute defocus, so client-side autofocus
                can drive an absolute Bayesian search rather than incremental)
  - new route:  ``probe_spec`` (returns COM-discoverable instrument metadata
                for client-side ``InstrumentSpec`` — used by Phase 1.5
                runtime probing)
  - new route:  ``eds_map`` (native spectrum imaging — one ``AcquireSet`` over
                a full grid of beam positions + a companion HAADF survey;
                optionally one row *band* of that grid, so a client can correct
                drift between bands)
  - new routes: ``set_drift_rate`` / ``get_drift_rate`` (``ScanningServer``
                drift compensation — semantics unvalidated, see the method)
  - new routes: ``blank_beam`` / ``get_beam_blank`` / ``get_stem_magnification``
                (explicit beam-blanker control and magnification read-back, so a
                remote client can park the beam safely and label live frames)
  - safer:      HAADF detector and ED camera looked up by name (`Info.Name`)
                rather than hardcoded ``Item(0)``

Foot-gun warning: ``ESVision.Application`` exposes a ``.Microscope()`` server
with read/write properties ``StemMagnification``, ``HighTension``, etc. Those
writes change TIA's own opinion of the column for image-header purposes — they
do **not** drive the column. Use ``TEMScripting.Instrument`` (``self._scope``)
for all column control. This module never writes through ``self._tia.Microscope()``.

Run on the Themis PC:

    python -m nimbus.servers.tfs.themis_server --port 7001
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
try:
    from comtypes.client import CreateObject
    from comtypes.safearray import safearray_as_ndarray

    _HAS_COMTYPES = True
except ImportError:  # pragma: no cover — server is Windows-only
    CreateObject = None  # type: ignore[assignment]
    safearray_as_ndarray = None  # type: ignore[assignment]
    _HAS_COMTYPES = False

import zmq

from ..runlock import RunLock


# --- Instrument-state field set ------------------------------------------
#
# Duplicated from ``nimbus.metadata.fields.INSTRUMENT_STATE_FIELDS`` and it has
# to be: this server runs standalone on the microscope PC and deliberately
# imports nothing from the nimbus package, so it cannot share the constant.
#
# The duplication is made safe rather than tidy — ``test_themis.py`` asserts
# the two lists are identical, so they cannot drift apart silently. If you add
# a field in one place the test fails until you add it in the other.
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

# --- TIA enum constants --------------------------------------------------
# Names are documented in the auto-generated comtypes wrappers; integer
# values verified against `_A95A2BC4_..._0_1_0.py` in the FEI venv snapshot.
TIA_ACQUIRE_MODE_CONTINUOUS = 0
TIA_ACQUIRE_MODE_SINGLE = 1
TIA_SCAN_MODE_SPOT = 0
TIA_SCAN_MODE_LINE = 1
TIA_SCAN_MODE_FRAME = 2

def eds_map_band_rows(rows, row_start=None, row_end=None):
    """Normalise a row band of an ``rows``-row map grid to ``(start, end)``.

    ``None`` at either end means the edge of the grid, so an unbanded request
    is ``(0, rows)`` and older clients that send neither get the whole map.
    An out-of-order or out-of-range band is a raise, not a clamp: silently
    acquiring different rows than the client will stitch in is a map whose
    top half is somewhere else.
    """
    rows = int(rows)
    start = 0 if row_start is None else int(row_start)
    end = rows if row_end is None else int(row_end)
    if not (0 <= start < end <= rows):
        raise ValueError(
            f"row band ({start}, {end}) is not inside a {rows}-row map"
        )
    return start, end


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
    the Themis acquisition stack: TEMScripting.Instrument + ESVision.Application
    (XrayServer / AcquisitionManager / ScanningServer / CCDServer).

    Methods correspond 1:1 to ZMQ message ``type`` values dispatched by
    ``themis_server.main``. They return raw tuples / primitives suitable for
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

    def _camera_by_name(self, name: str):
        cameras = self._acq.Cameras
        for i in range(cameras.Count):
            c = cameras.Item(i)
            if c.Info.Name == name:
                return c
        names = [cameras.Item(i).Info.Name for i in range(cameras.Count)]
        raise KeyError(f"Camera {name!r} not found. Available: {names!r}")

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

    def get_stage_pos(self):
        p = self._stage.Position
        return p.X, p.Y, p.Z, p.A, p.B

    def move_stage_delta(
        self, dX=0.0, dY=0.0, dZ=0.0, dA=0.0, dB=0.0, axis=AXIS_XY, speed=None
    ):
        """Move stage by deltas. If ``speed`` is given, use
        ``Stage.GotoWithSpeed`` (m/s for linear, rad/s for tilt). ``speed``
        is per the TFS COM API: typical safe range is ~1e-6 to ~1e-4 m/s
        for linear axes; lower values reduce backlash."""
        p = self._stage.Position
        p.X += float(dX)
        p.Y += float(dY)
        p.Z += float(dZ)
        p.A += float(dA)
        p.B += float(dB)
        if speed is None:
            self._stage.GoTo(p, axis)
        else:
            self._stage.GotoWithSpeed(p, axis, float(speed))
        new = self._stage.Position
        return new.X, new.Y, new.Z, new.A, new.B

    def change_defocus(self, df: float) -> float:
        self._proj.Defocus = float(self._proj.Defocus) + float(df)
        return float(self._proj.Defocus)

    def set_defocus(self, df: float) -> float:
        """Absolute defocus setter — used by the client-side autofocus loop."""
        self._proj.Defocus = float(df)
        return float(self._proj.Defocus)

    def get_defocus(self) -> float:
        """Current defocus, metres.

        Same COM property the setters below already read to return their new
        value, so this read is proven; only the RPC surface is new.
        """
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
        have it" from "nobody looked" from "the property name is wrong".

        UNVERIFIED: the property names below other than Defocus and
        Magnification have not been exercised against the instrument. Run the
        on-scope check before trusting any value, and expect some to move.
        """
        state = {name: None for name in _INSTRUMENT_STATE_FIELDS}
        unavailable = {}

        def read(field, getter):
            try:
                state[field] = getter()
            except Exception as exc:  # COMError and friends
                unavailable[field] = "%s: %s" % (type(exc).__name__, exc)

        # Proven: already read by the existing setters.
        read("defocus", lambda: float(self._proj.Defocus))
        read("magnification", lambda: float(self._proj.Magnification))
        # UNVERIFIED from here down.
        read("camera_length", lambda: float(self._proj.CameraLength))
        read("semi_convergence_angle", lambda: float(self._ill.ConvergenceAngle))
        read("field_of_view", lambda: float(self._ill.StemFullScanFieldOfView))
        read("probe", lambda: int(self._ill.SpotsizeIndex))
        # TFS exposes a real beam current at the specimen, so probe_current
        # here means what the schema says it means. The JEOL side does not:
        # its only current reading is gun emission, which is a different
        # quantity by orders of magnitude and is recorded as emission_current.
        # The asymmetry is real — dose is derivable on Themis and not yet on
        # the F200 — and worth not papering over.
        read("probe_current", lambda: float(self._ill.BeamCurrent))
        read("high_tension", lambda: float(self._scope.Gun.HTValue))
        read("screen_current", lambda: float(self._cam.ScreenCurrent))
        read("rotation", lambda: float(self._scan.ScanRotation))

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
        # Dwell time and detector gain/offset are TIA scan/detector settings
        # rather than scope properties; the exact accessor is unconfirmed.
        # EDS counters live on the XrayServer and are only meaningful while an
        # acquisition is running. Left as explicit nulls rather than guessed.
        for field in (
            "dwell_time",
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
        get/set) — the same property the acquisition routines above toggle
        around every exposure. Not ``BlankerShutter``, which overrides the
        shutter interlocks.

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

        Until 2026-08-19 every acquisition here unblanked before and blanked
        **unconditionally** after, so a session that had the beam unblanked got
        it silently blanked by taking a picture. An acquisition should not
        change instrument state it was not asked to change, and the JEOL side
        restores, so both vendors now behave the same way.

        Restoration runs on the failure path too: that is when leaving the beam
        on matters most, because nobody is watching a run that already failed.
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
        for a follow-up", not "acquire HAADF with beam parked." See the
        former ``acquire_haadf_move_beam`` docstring confusion fixed here.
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

    def acquire_point_edx(
        self, beamposition, eds_dwell=0.1, dispersion_number=14, spotnumber=3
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
        # (The native acquire_eds_map already unlinks; mirror that here.)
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
        dispersion_number=14,
        spotnumber=3,
        row_start=None,
        row_end=None,
        with_haadf=True,
    ):
        """Native spectrum image: one ``AcquireSet`` over a grid of beam
        positions, plus a companion HAADF survey acquired over the same field.

        Returns ``(cube, dispersion, haadf_image, calX, unit, beam_positions)``
        where ``cube`` is ``(rows, cols, channels)`` and ``beam_positions`` is
        ``(rows, cols, 2)`` in TIA scan coordinates — both registered to the
        companion HAADF.

        The grid spans ``GetTotalScanRange`` (same range math as
        ``acquire_haadf``); each position's spectrum is read back from the
        linked EDX spectrum object after the set completes.

        ``row_start``/``row_end`` acquire a **row band** of the same
        ``scan_shape`` grid — the row coordinates are computed from the full
        ``scan_shape`` so bands stay registered to one another and to a
        companion HAADF taken with the first of them. ``cube`` and
        ``beam_positions`` then cover the band's rows only. ``with_haadf=False``
        skips the companion survey and returns ``None`` for
        ``haadf_image``/``calX``/``unit`` — a later band does not need a second
        picture of the same field. Every set clears its spectrum series and
        unlinks before returning (the wiki-documented ``.SER`` mitigation), so
        bands can be cycled. NOTE: band cycling has not run on hardware yet —
        first validation pending.
        """
        rows, cols = int(scan_shape[0]), int(scan_shape[1])
        band_start, band_end = eds_map_band_rows(rows, row_start, row_end)

        # Companion HAADF first (same field of view, normal frame raster).
        if with_haadf:
            haadf_image, calX, _calY, unit_name = self.acquire_haadf(
                haadf_dwell, haadf_shape, offset
            )
        else:
            haadf_image, calX, unit_name = None, None, None

        # Configure the X-ray (EDS) acquisition exactly as point EDS does.
        self._acq_manager.Reset()
        if self._acq_manager.IsAcquiring:
            self._acq_manager.Stop()
        prev_spotnumber = self._ill.SpotsizeIndex
        try:
            return self._acquire_eds_map_band(
                rows, cols, band_start, band_end, eds_dwell, dispersion_number,
                spotnumber, haadf_image, calX, unit_name,
            )
        finally:
            # On every exit, not only the good one: a band left linked with its
            # series open and the spot size still at the EDS value wedges the
            # *next* band, and a band sequence is the whole point of the row
            # bounds. Each step is separately guarded so a failing cleanup
            # cannot replace the error that got us here.
            self._release_eds_map(prev_spotnumber)

    def _acquire_eds_map_band(
        self, rows, cols, band_start, band_end, eds_dwell, dispersion_number,
        spotnumber, haadf_image, calX, unit_name,
    ):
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
        band_rows = band_end - band_start
        beam_positions = np.zeros((band_rows, cols, 2), dtype=float)
        for r in range(band_start, band_end):
            for c in range(cols):
                bx, by = float(xs[c]), float(ys[r])
                pos.AddPosition(bx, by)
                beam_positions[r - band_start, c] = (bx, by)

        # One acquisition over the whole grid.
        with self._beam_unblanked():
            self._acq_manager.AcquireSet(pos, eds_dwell)
            while self._acq_manager.IsAcquiring:
                pass

        # Read back per-position spectra into a cube. ``AcquireSet`` stores one
        # spectrum per position as a SERIES on the linked spectrum object — it
        # does NOT expose them through ``Data.Array``, which only ever returns
        # the *current* series frame. Walk the series via the ``NumberInSeries``
        # property (confirmed on-hardware: ``SeriesCount`` == n_positions, the
        # ``NumberInSeries`` setter selects a frame, and ``MoveSeries`` is not
        # available on this TIA build). Positions were added row-major
        # (index = r*cols + c), so frame i maps straight to (r, c).
        dispersion = self._pr1.Calibration.Delta
        n_positions = band_rows * cols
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
            cube = flat.reshape(band_rows, cols, channels)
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
            cube = np.zeros((band_rows, cols, channels), dtype=float)
            cube[:] = raw

        return cube, dispersion, haadf_image, calX, unit_name, beam_positions

    def _release_eds_map(self, prev_spotnumber):
        """Put the EDS setup back: spot size, series, signal link.

        Same release as the point path, and for the same reason — the series a
        set accumulated holds a temp .SER open, and a band sequence fires
        ``AcquireSet`` once per band into the same display.
        """
        for what, release in (
            ("spot size", lambda: setattr(
                self._ill, "SpotsizeIndex", prev_spotnumber
            )),
            ("EDX series", self._pr1.ClearSeries),
            ("signal links", self._acq_manager.unlinkAllSignals),
        ):
            try:
                release()
            except Exception as exc:  # noqa: BLE001 — never mask the real error
                print(f"[WARN] EDS map could not release the {what}: {exc!r}")

    # ----- drift compensation (option (b) scope experiment) ---------------

    def set_drift_rate(self, x, y):
        """``ScanningServer.SetDriftRate`` — units and effect UNVALIDATED.

        TIA lists the members and documents no semantics: whether the rate
        applies to spot-mode ``AcquireSet`` positions (which is what an EDS map
        is made of), and in what units, is exactly what the next scope session
        is meant to settle. This route exists so that experiment is a notebook
        one-liner; nothing in the map path calls it.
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
        if self._acq_manager.IsAcquiring:
            self._acq_manager.Stop()
        self._acq.RemoveAllAcqDevices()
        self._ill.SpotsizeIndex = int(spotnumber)
        ceta = self._camera_by_name(camera_name)
        self._acq.AddAcqDevice(ceta)

        params = ceta.AcqParams
        params.Binning = int(binning)
        params.ImageSize = int(ImageSize)
        params.ExposureTime = float(ExposureTime)
        ceta.AcqParams = params

        with self._beam_unblanked():
            acquired = self._acq.AcquireImages()

        with safearray_as_ndarray:
            ed_data = np.array(acquired(0).AsSafeArray)

        current_window = self._tia.ActiveDisplayWindow()
        ed_display = current_window.FindDisplay(current_window.DisplayNames[1])
        unit_name = ed_display.SpatialUnit.unitString
        pixel_to_inv_nm = ed_display.Image.Calibration.DeltaX
        self._acq_manager.unlinkAllSignals()
        return ed_data, pixel_to_inv_nm, unit_name

    # ----- probe ---------------------------------------------------------

    def probe_spec(self) -> dict:
        """One-time COM survey for client-side InstrumentSpec.

        Used by Phase 1.5 runtime probing. Returns dict of primitives only;
        the client wraps it into an ``InstrumentSpec`` dataclass.
        """
        detectors = self._acq.Detectors
        cameras = self._acq.Cameras
        return {
            "product_family": int(self._scope.Configuration.ProductFamily),
            "condenser_lens_system": int(
                self._scope.Configuration.CondenserLensSystem
            ),
            "stage_holder": int(self._stage.Holder),
            "detector_names": [
                detectors.Item(i).Info.Name for i in range(detectors.Count)
            ],
            "camera_names": [
                cameras.Item(i).Info.Name for i in range(cameras.Count)
            ],
            "eds_dispersions": [
                self._xray.DispersionNames[i]
                for i in range(self._xray.DispersionNames.count)
            ],
        }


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
            row_start=msg.get("row_start"),
            row_end=msg.get("row_end"),
            with_haadf=msg.get("with_haadf", True),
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
        # "ok" + the confirmed bool in reply_data. blank_beam raises on any
        # unverified state, so a normal reply here always means the requested
        # state was read back from the column.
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
    print(f"[INFO] Themis server online at {address}")

    def shutdown(_signum, _frame):
        print("\n[INFO] Shutting down Themis server.")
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
        description="TFS Themis microscope server (ZMQ + COM)."
    )
    parser.add_argument("--port", type=int, default=7001, help="ZMQ REP port")
    args = parser.parse_args()
    main(args.port)
