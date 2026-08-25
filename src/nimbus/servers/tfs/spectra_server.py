"""TFS Spectra server — runs on the microscope PC; talks COM, speaks ZMQ.

A SKELETON, pending the on-scope visit: this is themis_server.py's frame
with every instrument-touching body replaced by ``NotImplementedError``.
The Spectra's COM surface is unvalidated — detector and camera names, TIA
window behaviour, even whether TIA coexists with AutoScript on its support
PC are open questions (see the wiki's ``autoscript`` capture list and
ADR-0002). What IS live: the guarded comtypes import, the run lock and
client identity, ``ping``, the read-only route set, and the REP loop — so
the deployment/link-check story works before any instrument code does.
``probe_spec`` is the first thing to run on-scope; validated routes then
replace stubs one at a time, diverging from themis_server only where the
Spectra genuinely differs.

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


_UNVALIDATED = "needs on-scope validation on the Spectra"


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
    ``spectra_server.main``.

    Signature-only skeleton: every instrument-touching body below raises
    until validated on the Spectra. The signatures and dispatch arms are
    kept so the client↔server route-agreement tests hold from day one.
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
        # themis_server ends construction with RemoveAllAcqDevices(); that is
        # a write to the instrument, and this skeleton claims nothing until
        # validated — decide on-scope whether the Spectra needs it restored.

    # ----- internal helpers ----------------------------------------------

    def _detector_by_name(self, name: str):
        raise NotImplementedError(_UNVALIDATED)

    def _camera_by_name(self, name: str):
        raise NotImplementedError(_UNVALIDATED)

    def _ensure_window(self, sizeX: int, sizeY: int, window_name: str) -> None:
        raise NotImplementedError(_UNVALIDATED)

    def _ensure_edx_window(self, window_name: str) -> None:
        raise NotImplementedError(_UNVALIDATED)

    # ----- column / stage state ------------------------------------------

    def get_stage_pos(self):
        raise NotImplementedError(_UNVALIDATED)

    def move_stage_delta(
        self, dX=0.0, dY=0.0, dZ=0.0, dA=0.0, dB=0.0, axis=AXIS_XY, speed=None
    ):
        raise NotImplementedError(_UNVALIDATED)

    def change_defocus(self, df: float) -> float:
        raise NotImplementedError(_UNVALIDATED)

    def set_defocus(self, df: float) -> float:
        raise NotImplementedError(_UNVALIDATED)

    def get_defocus(self) -> float:
        raise NotImplementedError(_UNVALIDATED)

    def get_instrument_state(self) -> dict:
        raise NotImplementedError(_UNVALIDATED)

    def set_stem_magnification(self, mag: float) -> float:
        raise NotImplementedError(_UNVALIDATED)

    def get_stem_magnification(self) -> float:
        raise NotImplementedError(_UNVALIDATED)

    # ----- beam blanker ---------------------------------------------------

    def _force_blank(self) -> str:
        raise NotImplementedError(_UNVALIDATED)

    def blank_beam(self, on: bool) -> bool:
        raise NotImplementedError(_UNVALIDATED)

    def get_beam_blank(self) -> bool:
        raise NotImplementedError(_UNVALIDATED)

    def rotation_center(self, new_center=None) -> dict[str, float]:
        raise NotImplementedError(_UNVALIDATED)

    def beam_shift(self, new_shift=None) -> dict[str, float]:
        raise NotImplementedError(_UNVALIDATED)

    # ----- screen --------------------------------------------------------

    def screen_up(self) -> None:
        raise NotImplementedError(_UNVALIDATED)

    def screen_down(self) -> None:
        raise NotImplementedError(_UNVALIDATED)

    def get_screen_position(self) -> str:
        raise NotImplementedError(_UNVALIDATED)

    # ----- HAADF ---------------------------------------------------------

    def get_beam_blanked(self) -> bool:
        raise NotImplementedError(_UNVALIDATED)

    def set_beam_blanked(self, blanked) -> bool:
        raise NotImplementedError(_UNVALIDATED)

    @contextlib.contextmanager
    def _beam_unblanked(self):
        raise NotImplementedError(_UNVALIDATED)
        # Unreachable on purpose: @contextlib.contextmanager needs to see a
        # generator function.
        yield

    def acquire_haadf(self, dwell, shape, offset=(0, 0)):
        raise NotImplementedError(_UNVALIDATED)

    def acquire_haadf_move_beam(self, dwell, shape, offset=(0, 0), beam_posX=0, beam_posY=0):
        raise NotImplementedError(_UNVALIDATED)

    def acquire_haadf_live_scan(self, dwell, shape, offset=(0, 0)):
        raise NotImplementedError(_UNVALIDATED)

    def stop_haadf_live_scan(self) -> None:
        raise NotImplementedError(_UNVALIDATED)

    # ----- EDS -----------------------------------------------------------

    def acquire_point_edx(
        self, beamposition, eds_dwell=0.1, dispersion_number=14, spotnumber=3
    ):
        raise NotImplementedError(_UNVALIDATED)

    def acquire_eds_map(
        self,
        scan_shape,
        eds_dwell=0.1,
        haadf_dwell=3e-5,
        haadf_shape=(512, 512),
        offset=(0, 0),
        dispersion_number=14,
        spotnumber=3,
    ):
        raise NotImplementedError(_UNVALIDATED)

    # ----- ED (electron diffraction) -------------------------------------

    def acquire_point_ed_without_window(
        self,
        ExposureTime=0.1,
        ImageSize=2,
        binning=2,
        spotnumber=9,
        camera_name="BM-Ceta",
    ):
        raise NotImplementedError(_UNVALIDATED)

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
