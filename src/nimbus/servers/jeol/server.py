"""JEOL RPC shim. Runs on the TEM PC, next to PyJEM.

Model-agnostic: the instrument is declared once at startup with ``--model``,
because PyJEM exposes no instrument-model getter and the machine the microscope
is physically attached to is the only place that fact is unambiguous.

    python -m nimbus.servers.jeol.server --model f200 --port 7002

Deliberately thin, and deliberately importing **nothing** from nimbus — same
rule as ``servers/tfs/themis_server.py``, so it can run on whatever Python the
TEM PC has. Capability tables live on the client. This shim reads what it is
asked for, reports vendor units verbatim, and never converts: conversion in two
places is conversion that disagrees.

Two things it must never do, and does not: touch anything on the DO NOT TOUCH
list (see ``microscopes/jeol/models.py::EXCLUDED_CALLS``), or pretend a failed
read succeeded.

PyJEM is licensed software. It is not vendored here, not redistributed, and
this module only imports it — on the machine where it is installed.
"""

from __future__ import annotations

import argparse
import contextlib
import faulthandler
import os
import pickle
import signal
import sys

import zmq

from ..lutscan import point_lut
from ..watch import ALLOWED_WHILE_STOPPED, ServerWatch, start_watch_thread
from ..runlock import RunLock, dispatch_routes, server_build, wire_info


@contextlib.contextmanager
def _timed(calls, name):
    """Append ``[name, seconds]`` to ``calls`` for the block (nothing if None).

    The per-call timing of a 4D point (2026-11-27): the phase timings said
    where 2.2 s went in four lumps, and every speed-up estimate rested on how
    those lumps split. A list, not a dict, so a call made twice (the LUT
    position before and after) keeps both, in order. Times even when the
    block raises, so a failing call is still seen.

    ``perf_counter``, not ``monotonic`` (2026-11-30): on Windows ``monotonic``
    ticks every ~15.6 ms, and the F200 tables came back in steps of 15.6 ms
    with every short call reading 0 or 16. Durations here use
    ``perf_counter``; deadlines (the hold lease) stay on ``monotonic``.
    """
    import time as _time

    t = _time.perf_counter()
    try:
        yield
    finally:
        if calls is not None:
            calls.append([name, _time.perf_counter() - t])



class LutOffsetMismatch(RuntimeError):
    """The LUT offset read back is not the one just set: the beam may not be
    where the pattern would say. Ends the hold (the offset is restored)."""


class CameraNotActive(RuntimeError):
    """A camera answered ``snapshot_rawdata`` with a status, not a frame.

    ``{'status': 'Select Detector is not Active!'}``: the camera did not
    become active after ``livestart()``. Its own class so the screen camera
    can retry it once (2026-12-04: the alignment lost a whole run to one such
    refusal) while every other camera failure still raises at once.
    """

#: Seconds before a PyJEM HTTP call to TEM Center gives up.
#:
#: **PyJEM talks to TEM Center over HTTP and sets no socket timeout**, so a
#: request TEM Center never answers blocks the server forever. Measured
#: 2026-09-21 with a stack dump taken while hung::
#:
#:     socket.readinto
#:     http/client.py   read_status -> begin -> getresponse
#:     httplib2         _conn_request -> request
#:     PyJEM/connect.py request -> get
#:     PyJEM/detector   snapshot_rawdata
#:     server.py        acquire_haadf
#:
#: It blocks in ``read_status`` — the first line of the response — so **no
#: bytes arrive at all**. There is nothing to catch: the call neither succeeds
#: nor fails. A session was lost to it, and two TEM Center restarts, because
#: every other failure mode in this file reports *something* and this one
#: reports nothing.
#:
#: **This is the only defence.** Checking return values cannot catch a call
#: that never returns, so every vendor call has to be bounded in time by us —
#: the vendor API will not do it.
#:
#: Sized from the longest legitimate single frame, not the longest experiment:
#: a 512x512 at 30 us dwell rasters in about 8 s, so 120 is generous without
#: being indistinguishable from a hang. Override with
#: ``NIMBUS_PYJEM_HTTP_TIMEOUT_S`` when diagnosing — 30 makes each attempt
#: cheap.
PYJEM_HTTP_TIMEOUT_S = float(os.environ.get("NIMBUS_PYJEM_HTTP_TIMEOUT_S", 120))

#: Seconds of no progress before the server prints its own stack, or 0 for off.
#:
#: **The diagnostic that found the above, and it took a lost session to reach
#: it.** The client stack says only "blocked in recv" — that the server has
#: not replied, and nothing about why. Every hypothesis reasoned from the
#: client was wrong. Two lines here answered it in one run.
#:
#: Off by default because it repeats, and a long acquisition would print a
#: stack it does not need. Set ``NIMBUS_SERVER_STACK_DUMP_S=120`` when
#: something hangs, rather than editing this file on the microscope PC where
#: a re-stage silently reverts it.
_STACK_DUMP_S = float(os.environ.get("NIMBUS_SERVER_STACK_DUMP_S", 0))
if _STACK_DUMP_S > 0:  # pragma: no cover - a diagnostic, enabled by hand
    faulthandler.dump_traceback_later(_STACK_DUMP_S, exit=False, repeat=True)
    print(
        "[INFO] stack dump armed: every %.0fs while blocked" % _STACK_DUMP_S,
        flush=True,
    )


#: Whether PyJEM may reuse its HTTP connection to TEM Center between calls.
#:
#: **Default off, and this is the interesting one.** `httplib2` keeps a
#: connection per host and reuses it, so a server process holds one connection
#: to TEM Center for its entire lifetime while an interactive session holds a
#: connection minutes old. That is the one structural difference between the
#: two, and it is the only one that survives the evidence:
#:
#: * typed by hand in a REPL, every call sequence works — detector, TEM3 and
#:   detectorext interleaved, objects rebuilt per call, dozens of snapshots;
#: * from the server, acquisitions block, and **once blocked they stay
#:   blocked** — every later call fails the same way;
#: * restarting the server clears it, and so does restarting TEM Center. Both
#:   force a new connection;
#: * nothing in PyJEM itself fails, and the fault cannot be reproduced by
#:   issuing more calls — because the variable is the connection's age and
#:   reuse, not the sequence.
#:
#: Closing after every request costs one TCP handshake per call, which against
#: an eight-second raster does not measure. Set
#: ``NIMBUS_PYJEM_HTTP_REUSE=1`` to restore the old behaviour and A/B it.
PYJEM_HTTP_REUSE = os.environ.get("NIMBUS_PYJEM_HTTP_REUSE", "") == "1"


def _bound_pyjem_http(timeout_s: float) -> bool:  # pragma: no cover - needs PyJEM
    """Give ``httplib2`` a socket timeout before PyJEM builds its client.

    **Ordering is the whole trick.** PyJEM constructs its ``httplib2.Http`` at
    import time, so patching after ``import PyJEM`` changes nothing and looks
    like the fix not working. This runs first, and the import below inherits
    the bound.

    A monkeypatch is ugly. It is here because PyJEM exposes no timeout of its
    own, and an unbounded vendor call is worse — the alternative is an
    instrument that stops answering and gives no reason. If a released PyJEM
    ever takes a timeout, delete this and pass it properly.
    """
    try:
        import httplib2
    except ImportError:
        return False

    original = httplib2.Http.__init__

    def _with_timeout(self, *args, **kwargs):
        kwargs.setdefault("timeout", timeout_s)
        original(self, *args, **kwargs)

    httplib2.Http.__init__ = _with_timeout

    if not PYJEM_HTTP_REUSE:
        # Close the connection after every request, so no call inherits the
        # state left by the one before it. ``finally`` rather than after the
        # return, because the request that *fails* is the one whose connection
        # most needs discarding — leaving it in the pool is how one bad
        # exchange poisons every later call in the process.
        original_request = httplib2.Http.request

        def _request_without_reuse(self, uri, *args, **kwargs):
            try:
                return original_request(self, uri, *args, **kwargs)
            finally:
                for connection in list(self.connections.values()):
                    try:
                        connection.close()
                    except Exception:  # noqa: BLE001 - closing must not raise
                        pass
                self.connections.clear()

        httplib2.Http.request = _request_without_reuse

    return True


if _bound_pyjem_http(PYJEM_HTTP_TIMEOUT_S):
    print(
        "[INFO] PyJEM HTTP calls bounded at %.0fs; connection reuse %s"
        % (PYJEM_HTTP_TIMEOUT_S, "ON" if PYJEM_HTTP_REUSE else "OFF"),
        flush=True,
    )
else:
    # Not fatal: httplib2 is PyJEM's dependency, so its absence means PyJEM is
    # absent too and this is a development machine. Said out loud rather than
    # passed over, because on the TEM PC it would mean calls are unbounded and
    # a hang is indistinguishable from a slow acquisition.
    print("[WARN] httplib2 not importable; PyJEM HTTP calls are UNBOUNDED",
          flush=True)

# PyJEM imports are guarded so this module stays importable on a development
# machine, exactly as the TFS server guards comtypes. Constructing JEOLControl
# still fails without PyJEM, which is correct: only the TEM PC should.
try:  # pragma: no cover - depends on a licensed install
    from PyJEM import TEM3, detector

    _HAS_PYJEM = True
except ImportError:  # pragma: no cover
    TEM3 = None
    detector = None
    _HAS_PYJEM = False

# detectorext is the MDP-capable module: set_mdp_enable, set_LUTscansetting,
# get_selectdata. Imported separately because it is absent on some installs and
# the TEM raster path must keep working without it.
try:  # pragma: no cover
    from PyJEM import detectorext

    _HAS_DETECTOREXT = True
except ImportError:  # pragma: no cover
    detectorext = None
    _HAS_DETECTOREXT = False

# The cameras are on detectorext too, which is why there is no third detector
# module here. Measured on the F200, 2026-09-01: ``Detector('TVCAM_B')`` opens
# and ``livestart()`` runs the camera **with SightX closed**, through the same
# module already imported above for the MDP. An earlier version reached the
# camera through ``PyJEM.sightx``; that worked, but it needed a GUI running and
# a second module for a surface this one already exposes.

# Offline stubs, for development without an instrument. Same API surface,
# canned values. Selected with --offline.
try:  # pragma: no cover
    from PyJEM.offline import TEM3 as OFFLINE_TEM3
    from PyJEM.offline import detector as OFFLINE_DETECTOR

    _HAS_PYJEM_OFFLINE = True
except ImportError:  # pragma: no cover
    OFFLINE_TEM3 = None
    OFFLINE_DETECTOR = None
    _HAS_PYJEM_OFFLINE = False


#: Declared models. Kept in step with
#: ``nimbus/microscopes/jeol/models.py::MODELS`` by a test, because this
#: module cannot import it: same forced duplication as the TFS server's
#: instrument-state field list, made safe the same way.
_MODELS = ("f200", "arm200f")

#: Instrument-state fields, duplicated from
#: ``nimbus/metadata/fields.py::INSTRUMENT_STATE_FIELDS`` for the same reason
#: and held equal by the same test.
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
    "probe_mode",
    "high_tension",
    "screen_current",
    "dwell_time",
    "detector_gain",
    "detector_offset",
    "eds_dead_time",
    "eds_input_count_rate",
    "eds_output_count_rate",
)


def _is_stem_align(imaging_mode, function_index):
    """True in STEM ALIGN, False where another mode is established, None
    where the mode could not be read.

    By index, because the name varies (PyJEM documents ``Align``, the F200
    reports ``Alignment``) while index 0 in STEM is ALIGN in both. The index
    means ALIGN only in STEM -- 0 is ``MAG`` in TEM -- so an unknown imaging
    mode is unknown, not "not ALIGN".
    """
    if imaging_mode == "TEM":
        return False
    if imaging_mode != "STEM" or function_index is None:
        return None
    return int(function_index) == 0


def _read_stem_align(eos):
    """``_is_stem_align`` from a fresh read; None when either read fails."""
    try:
        imaging_mode = ("TEM", "STEM")[int(eos.GetTemStemMode())]
        index = int(eos.GetFunctionMode()[0])
    except Exception:
        return None
    return _is_stem_align(imaging_mode, index)


class JEOLControl:
    """Thin wrapper over PyJEM. One instance per server process."""

    def __init__(self, model, offline=False, ed_camera=None, beam_camera=None,
                 beam_camera_package="detector", sightx_camera=None):
        # Checked first: a typo in a startup flag should be the error the
        # operator sees, not whatever fails after it.
        if beam_camera_package not in ("detector", "detectorext", "sightx"):
            raise ValueError(
                "--beam-camera-package must be detector, detectorext or sightx, "
                "not %r" % (beam_camera_package,)
            )
        if offline:
            if not _HAS_PYJEM_OFFLINE:
                raise RuntimeError(
                    "PyJEM.offline is unavailable — a licensed PyJEM install is "
                    "required even for offline development."
                )
            tem3, det = OFFLINE_TEM3, OFFLINE_DETECTOR
        else:
            if not _HAS_PYJEM:
                raise RuntimeError(
                    "PyJEM is unavailable — this server can only run on the "
                    "TEM PC. Use --offline for development."
                )
            tem3, det = TEM3, detector

        self.model = model
        self.offline = offline
        #: The diffraction camera's name on THIS instrument, declared at
        #: startup with ``--ed-camera``. It is not a model constant: the
        #: Detector Service names its kinds per installation, so the machine
        #: the server runs on is the only place that knows. Reported in
        #: ``identify()`` so the client never holds one.
        self.ed_camera_name = ed_camera
        #: The **same** camera's name in ``PyJEM.sightx`` (``bottomCCD`` on the
        #: F200), declared with ``--sightx-camera``. Only for the live image
        #: cache (``camera_cache``), which ``detectorext`` does not have.
        #: Patterns are still filed under ``ed_camera_name``, which is what
        #: the ED calibrations are keyed by.
        self.sightx_camera_name = sightx_camera
        #: The camera that watches the fluorescent screen, used for **all** of
        #: the nanobeam alignment -- the probe in ALIGN and the disc in MAG
        #: (operator, 2026-11-11). The bottom camera (``ed_camera``, TVCAM_B)
        #: is for the final capture only. TEM Center calls it the **Large
        #: Screen Camera** ("lowers the large fluorescent screen and uses the
        #: large fluorescent screen observation camera", EMF200-15 p. 4-95).
        #: ``PyJEM.detector.get_attached_detector()`` listed **'Screen Camera'**
        #: in every session 2026-08-11..17, but it has never been opened, so it
        #: is the expected name, not a confirmed one: declared at startup with
        #: ``--beam-camera "Screen Camera" --beam-camera-package detector`` once
        #: a frame has shown the screen. Until then ``acquire_beam_image``
        #: refuses and the ``beam_camera`` capability is False, so the
        #: alignment falls back to the operator answering at the console.
        self.beam_camera_name = beam_camera
        self.beam_camera_package = beam_camera_package
        self._tem3 = tem3
        self._detector_mod = det
        self._detectorext_mod = None if offline else detectorext
        #: An open MDP hold (``mdp_hold_begin``), or None.
        self._mdp_hold = None

        self._stage = tem3.Stage3()
        self._eos = tem3.EOS3()
        self._lens = tem3.Lens3()
        self._ht = tem3.HT3()
        self._gun = tem3.GUN3()
        self._scan = tem3.Scan3()
        self._det3 = tem3.Detector3()
        self._def3 = tem3.Def3()

    # --- identity -------------------------------------------------------

    def identify(self):
        """What this server is attached to.

        The model is what the operator declared at startup; the gun type is
        read from the instrument. The client compares them and refuses to
        proceed if they disagree.
        """
        gun_type = None
        error = None
        try:
            gun_type = int(self._gun.GetGunTypeEx())
        except Exception as exc:
            error = "%s: %s" % (type(exc).__name__, exc)
        return {
            "model": self.model,
            "gun_type": gun_type,
            "gun_type_error": error,
            "offline": self.offline,
            # Declared here so the client never carries a camera name of its
            # own. The Detector Service names its kinds per installation, so a
            # constant in the client would be right on one microscope and
            # quietly wrong on the next.
            "ed_camera_name": self.ed_camera_name,
            "sightx_camera_name": getattr(self, "sightx_camera_name", None),
            "beam_camera_name": getattr(self, "beam_camera_name", None),
            "beam_camera_package": getattr(self, "beam_camera_package", None),
            # Which build this is, and what it can do, so a current client can
            # tell it is talking to a stale server (see servers/runlock.py).
            "server_build": server_build(),
            "routes": dispatch_routes(_dispatch),
            "capabilities": self.capabilities(),
            # The message shapes this server speaks (H-4, 2026-12-01).
            "wire": wire_info(),
        }

    #: Optional hardware whose presence the client cannot infer from its own
    #: class. Reported as ``True``, ``False`` or ``None`` — None meaning the
    #: question could not be answered, which is a different claim from "absent"
    #: and must not be collapsed into it.
    def capabilities(self):
        """What this instrument actually has, probed rather than assumed.

        **The gap this closes.** Capabilities are structural today: the client
        class defines ``acquire_eds``, so ``isinstance(mic, EDSSpectrometer)``
        is ``True`` on every F200 whether or not a spectrometer is fitted, let
        alone inserted. That is why "EDS detector is not ready" arrived in the
        middle of an acquisition, after a survey had been rastered, rather than
        at connect — the class could not have known and nothing asked.

        Each probe fails independently and records why. A capability that
        cannot be determined is reported as ``None``: refusing an acquisition
        because a *check* failed would be worse than the silence it replaces,
        and an operator can act on "unknown" in a way they cannot act on a
        wrong ``False``.
        """
        capabilities = {}
        reasons = {}

        def probe(name, fn):
            try:
                capabilities[name] = bool(fn())
            except Exception as exc:
                capabilities[name] = None
                reasons[name] = "%s: %s" % (type(exc).__name__, exc)

        # An external scan controller — the MDP on this instrument. Reachable
        # is not the same as present, so both are asked.
        probe(
            "external_scan_controller",
            lambda: self._detectorext_mod is not None
            and bool(self._detectorext_mod.check_connection()),
        )
        # The spectrometer service answering at all.
        probe("eds", self._probe_eds)
        # And whether its detector is in place, which is the one that stopped
        # an acquisition mid-flight.
        probe("eds_inserted", self._probe_eds_inserted)
        probe("detector_mechanics", self._probe_detector_mechanics)
        probe("aperture_control", self._probe_aperture_control)
        # A diffraction camera. **This one can only ever answer True or None**,
        # never False — see _probe_ed_camera. ``probe`` records a raising
        # callable as None with its reason, which is exactly the behaviour
        # wanted, so it is registered the same way as the rest.
        probe("ed_camera", self._probe_ed_camera)
        # The screen camera. False -- not None -- when no name was declared:
        # that is a fact about this server's configuration, not an unanswered
        # question, and the alignment must fall back to the operator rather
        # than try.
        if getattr(self, "beam_camera_name", None):
            probe("beam_camera", self._probe_beam_camera)
        else:
            capabilities["beam_camera"] = False
            reasons["beam_camera"] = (
                "no --beam-camera declared: the screen camera ('Flu Cam' in "
                "TEM Center) has not been identified on this instrument yet"
            )

        if reasons:
            print("[INFO] capabilities not determined: %r" % (reasons,))
        return {"present": capabilities, "undetermined": reasons}

    def _probe_eds(self):
        from PyJEM import eds

        return bool(eds.acquisition.check_communication())

    def _probe_ed_camera(self):
        """Whether the declared diffraction camera answers. **True or None.**

        There is nothing to enumerate: ``get_attached_detector()`` returns ADF1
        detectors and can never list a camera (see ``_ed_camera``). So the
        probe asks the camera itself for its settings — read-only, and unlike
        ``livestart()`` it does not start a camera at connect time on an
        instrument nobody is standing at.

        **It must not answer False.** A raise here could mean the name is
        wrong, the camera is off, or the service is unreachable, and those are
        indistinguishable from this side. Raising lets ``probe`` record it as
        ``None`` with the reason attached, which is the discipline
        ``capabilities`` already states: an operator can act on "unknown" in a
        way they cannot act on a wrong ``False``.

        A reply that is not camera-shaped is treated the same way. ``ADF1``
        would answer this call happily, and reporting a scan detector as a
        diffraction camera is the kind of plausible wrong answer that survives
        all the way into an archive.
        """
        det, name = self._ed_camera()
        settings = det.get_detectorsetting() or {}
        if "OutputImageInformation" not in settings:
            raise RuntimeError(
                "%r answered get_detectorsetting() without "
                "OutputImageInformation, so it is not a camera: %r"
                % (name, sorted(settings))
            )
        print("[INFO] ED camera %r answers as a camera" % (name,))
        return True

    #: ``get_detector_status()['Position']`` codes, from the PyJEM reference.
    #: Four elements, one per detector slot.
    #:
    #: **This decoding is vendor-specific and stays on this side of the
    #: protocol.** What crosses the wire is a plain true/false/unknown, so a
    #: TFS server can answer the same question from a completely different
    #: encoding without anything above the vendor layer learning that JEOL
    #: numbers its detector states.
    _EDS_POSITION_UNKNOWN = -1
    _EDS_POSITION_BAKE = 0
    _EDS_POSITION_SAMPLE_CHANGED = 1
    _EDS_POSITION_RETRACT = 2
    _EDS_POSITION_INSERT = 3

    #: ``MovingPosition``: -1 unknown, 0 stopped, 1 moving.
    _EDS_MOVING = 1

    def _probe_eds_inserted(self):
        """Whether an EDS detector is in the column and settled.

        **Only ``3`` (Insert) counts.** An earlier version of this asked
        whether the position was ``>= 0``, which is true for Bake, for
        SampleChanged and for **Retract** — so a retracted detector would have
        been declared present and the capability check would have waved through
        the acquisition it exists to stop. Wrong in the direction that costs a
        run.

        A detector mid-travel raises rather than answering, so the capability
        comes back undetermined: it is neither in nor out, and saying either
        would be a guess about where it will end up.
        """
        from PyJEM import eds

        status = eds.acquisition.get_detector_status() or {}
        positions = [int(p) for p in (status.get("Position") or [])]
        moving = [int(m) for m in (status.get("MovingPosition") or [])]
        errors = status.get("DetectorErrorCode") or []

        if not positions:
            raise RuntimeError("no Position in the detector status: %r" % (status,))

        if any(code for code in errors if code):
            raise RuntimeError(
                "the EDS detector reports error codes %r; not treating its "
                "position as meaningful" % (errors,)
            )

        if any(m == self._EDS_MOVING for m in moving):
            raise RuntimeError(
                "an EDS detector is moving (MovingPosition=%r); it is neither "
                "in nor out and saying either would be a guess" % (moving,)
            )

        if any(p == self._EDS_POSITION_INSERT for p in positions):
            return True

        # Every slot unknown means the question was not answered, not that the
        # detector is out. Raising sends it back as undetermined.
        if all(p == self._EDS_POSITION_UNKNOWN for p in positions):
            raise RuntimeError(
                "every EDS detector slot reports Unknown (%r)" % (positions,)
            )

        return False

    def _probe_detector_mechanics(self):
        det, _name = self._haadf()
        return hasattr(det, "insert") and hasattr(det, "retract")

    # --- stage ----------------------------------------------------------

    def get_stage_pos(self):
        """Raw PyJEM units: nanometres and degrees. The client converts."""
        return list(self._stage.GetPos())

    def move_stage_delta(self, dX=0.0, dY=0.0, dZ=0.0, dA=0.0, dB=0.0, speed=None):
        """Relative move in nanometres and degrees, then poll to rest.

        JEOL stage setters return immediately, so without polling the next
        acquisition happens mid-move. GetStatus reports per axis:
        0 = Rest, 1 = Moving, 2 = hardware limiter error. A limiter is raised
        rather than ignored — a stage stopped against a limit mid-series
        invalidates every step after it, and silence there is worse than a
        failed run.
        """
        if dX:
            self._stage.SetXRel(dX)
        if dY:
            self._stage.SetYRel(dY)
        if dZ:
            self._stage.SetZRel(dZ)
        if dA:
            self._stage.SetTXRel(dA)
        if dB:
            self._stage.SetTYRel(dB)

        self._wait_for_stage()
        return list(self._stage.GetPos())

    def _wait_for_stage(self, timeout_s=120.0, poll_s=0.05):
        import time

        deadline = time.time() + timeout_s
        axes = ("x", "y", "z", "tilt-x", "tilt-y")
        while time.time() < deadline:
            self._watch_check()
            status = list(self._stage.GetStatus())
            limited = [axes[i] for i, s in enumerate(status[:5]) if int(s) == 2]
            if limited:
                raise RuntimeError(
                    "stage hardware limiter on axis/axes: %s (GetStatus=%r). "
                    "The move did not complete." % (", ".join(limited), status)
                )
            if all(int(s) == 0 for s in status[:5]):
                return
            time.sleep(poll_s)
        raise RuntimeError(
            "stage did not come to rest within %.0fs (GetStatus=%r)"
            % (timeout_s, list(self._stage.GetStatus()))
        )

    # --- state ----------------------------------------------------------

    def get_instrument_state(self):
        """One sweep of every scalar, each field failing independently.

        Availability varies with model, gun and mode — camera length is
        meaningless outside STEM/diffraction, EDS counters only exist while an
        acquisition runs. A single try block would let one unsupported call
        null the whole snapshot, which is the failure the null list exists to
        prevent. Each field records why it is missing instead.

        Values are reported in **PyJEM's own units**, named accordingly
        (``_nm``, ``_us``, ``_deg``, ``_ua``, ``_raw``). The client converts.
        """
        state = dict((name, None) for name in _INSTRUMENT_STATE_FIELDS)
        unavailable = {}

        def read(field, getter):
            try:
                state[field] = getter()
            except Exception as exc:
                unavailable[field] = "%s: %s" % (type(exc).__name__, exc)

        read("probe", lambda: int(self._eos.GetSpotSize()))
        # CL1/CL2 FLC state, VERBATIM ([state, value] per lens): the spot size
        # is an index into the preset table for these two lenses, so while
        # either is under FLC the index no longer describes the illumination
        # (F200, 2026-11-16). The client decides what that means for ``probe``.
        read(
            "condenser_flc_raw",
            lambda: dict(
                (lens, [int(v) for v in list(self._lens.GetFLCInfo(lens_id))[:2]])
                for lens, lens_id in (("CL1", 0), ("CL2", 1))
            ),
        )
        read("high_tension", lambda: float(self._ht.GetHtValue()))

        # Mode, and why both halves are needed.
        #
        # **Use GetTemStemMode, never GetProbeMode.** On the F200 in STEM,
        # GetTemStemMode() returned 1 (STEM) while GetProbeMode() returned
        # [0, 'TEM'] at the same instant — they answer different questions and
        # only the former identifies the imaging mode. Observed 2026-08-11.
        #
        # GetFunctionMode() returns [index, name] and *neither half stands
        # alone*: it gave [0, 'MAG'] in TEM and [2, 'MAG'] in STEM, so the
        # index is mode-dependent and the name is not unique across modes. The
        # name is recorded because it is the readable half; it is only
        # interpretable next to imaging_mode, which is why both are read here
        # and why a failure of either is worth noticing.
        read(
            "imaging_mode",
            lambda: ("TEM", "STEM")[int(self._eos.GetTemStemMode())],
        )
        function_index = []

        def _function_mode():
            raw = self._eos.GetFunctionMode()
            function_index.append(int(raw[0]))
            return str(raw[1])

        read("function_mode", _function_mode)

        # Probe mode, VERBATIM and uninterpreted: [index, name] from one table
        # (0 TEM, 1 EDS, 2 NBD, 3 CBD). The client decides what may be archived
        # from it, because on the F200 in STEM it returned [0, 'TEM'] while
        # GetTemStemMode said STEM (2026-08-11), and whether that value
        # describes STEM illumination at all is unestablished.
        read(
            "probe_mode_raw",
            lambda: [int(v) if i == 0 else str(v)
                     for i, v in enumerate(self._eos.GetProbeMode()[:2])],
        )

        # **In STEM ALIGN, magnification and camera length read nonsense.** On
        # the F200 (2026-11-09) GetMagValue read x150M and GetStemCamValue
        # 'x20k' in ALIGN: the panel shows the probe, not an image, and these
        # readouts describe no image and no collection geometry. Recorded as
        # unavailable with what was read, never archived as values -- x150M
        # is a plausible-looking magnification, and the pixel size derived
        # from it (~2.6 pm) passes the plausibility bounds.
        in_align = _is_stem_align(
            state.get("imaging_mode"),
            function_index[0] if function_index else None,
        )
        if in_align:
            for field, getter in (
                ("magnification", lambda: self._eos.GetMagValue()),
                ("camera_length", lambda: self._eos.GetStemCamValue()),
            ):
                try:
                    shown = getter()
                except Exception as exc:
                    shown = "%s: %s" % (type(exc).__name__, exc)
                unavailable[field] = (
                    "column in STEM ALIGN, where the %s readout describes no "
                    "image (read %r); not archived as a value" % (field, shown)
                )
        else:
            read("magnification", lambda: float(self._eos.GetMagValue()[0]))
            # Vendor units, converted client-side.
            read("camera_length_nm", lambda: float(self._eos.GetStemCamValue()[0]) * 1e6)
        read("rotation_deg", lambda: float(self._scan.GetRotationAngleEx()))
        read("defocus_raw", lambda: int(self._eos.GetDefocus()))
        # EMISSION current, and named as such.
        #
        # This filled ``probe_current`` until 2026-08-19, which was wrong by
        # several orders of magnitude: GetEmissionCurrentValue reports what
        # leaves the gun, and the condenser apertures, spot-size selection and
        # objective aperture all sit between there and the specimen. ~120 uA
        # emitted against a probe current in the tens of picoamps.
        #
        # It is still worth recording - it tracks gun health and stability -
        # but it is not a beam current and cannot carry a dose calculation.
        # Caught by the microscopist, not by the code: 119.7 uA is a perfectly
        # plausible number for a current, which is exactly why nothing
        # downstream flagged it.
        read(
            "emission_current_ua",
            lambda: float(self._gun.GetEmissionCurrentValue()),
        )

        # Detector gain/offset are indices, not physical values; recorded
        # as-is rather than relabelled into units they do not have.
        #
        # Read from the DETECTOR SERVICE, not from Detector3.GetCont/GetBrt.
        # Those returned 0 in every on-scope run (2026-08-11 through -08-17)
        # while the HAADF's real gain was 49168 and later 64259, so this field
        # was being archived as zero on every acquisition. They appear to
        # address a different detector channel; whichever it is, it is not the
        # HAADF the frame came from.
        #
        # Confirmed against FEMTUS, which reports the same quantity as a
        # percentage: 49168/65535 = 75.0255588617%, and FEMTUS said
        # 75.0255588617. Two independent readings of one number, so the source
        # is settled rather than assumed.
        def _detector_setting(key, cast=int):
            det, _name = self._haadf()
            value = det.get_detectorsetting().get(key)
            if value is None:
                raise KeyError("%s absent from get_detectorsetting()" % (key,))
            return cast(value)

        read("detector_gain", lambda: _detector_setting("GainIndex"))
        read("detector_offset", lambda: _detector_setting("OffsetIndex"))

        # Dwell, read back rather than assumed from what was commanded.
        #
        # This was reported as "not yet mapped to a PyJEM accessor" while
        # sitting in the same settings dict as the gain, two keys away:
        # ``ExposureTimeValue`` in microseconds, with ``ExposureTimeString``
        # carrying the same number as text ('7.00 usec'). Observed at 5.0 and
        # 7.0 across sessions, each matching what had been set.
        #
        # It matters more than most fields because **dose_rate cannot be
        # computed without it**. Recording the commanded dwell instead would be
        # claiming a measurement nobody made; this is the instrument's own
        # answer, which is what an archive should carry.
        read("dwell_time_us", lambda: _detector_setting("ExposureTimeValue", float))

        # probe_current has no accessor: it is a measurement, not a readout.
        # The usual route is screen current with the beam in a hole, so the
        # screen acts as a Faraday cup. Whether PyJEM exposes that at all is
        # an open on-scope question (checklist 13).
        unavailable.setdefault(
            "probe_current",
            "no PyJEM accessor for beam current at the specimen. "
            "GetEmissionCurrentValue reports GUN EMISSION, which apertures and "
            "spot-size selection reduce by orders of magnitude, and is "
            "recorded separately as emission_current. Measure via screen "
            "current or a Faraday cup.",
        )

        for field in (
            "semi_convergence_angle",
            "field_of_view",
            "screen_current",
            "eds_dead_time",
            "eds_input_count_rate",
            "eds_output_count_rate",
        ):
            unavailable.setdefault(field, "not yet mapped to a PyJEM accessor")

        state["_unavailable"] = unavailable
        return state

    def get_screen_position(self):
        """Screen angle index: 0 = 0 deg, 1 = 7 deg, 2 = 90 deg."""
        return int(self._det3.GetScreen())

    # --- detector mechanics ---------------------------------------------
    #
    # Insert and retract were on the DO NOT TOUCH list until 2026-08-14. They
    # arrived by porting the TFS list, where the equivalent call drives an EDS
    # detector into the column beside the specimen; a HAADF sits below it and
    # moving it is routine STEM operation. The EDS detector is still excluded.
    #
    # Exposed as capability only. **When** to move is a workflow decision, not
    # this layer's: the camera cannot see past an inserted HAADF, so anything
    # acquiring diffraction has to retract it first, and that sequencing
    # belongs where the modalities are ordered.
    #
    # Every motion is logged. An uncommanded physical movement that leaves no
    # trace is the reason these were excluded in the first place, and exposing
    # them without a record would concede the point.

    @staticmethod
    def _require_ok(result, call):
        """Raise unless a detector setter actually applied.

        PyJEM's detector setters report refusal **in band**: they return
        ``{'status': 'FAILED'}`` and do not raise. Measured on the F200,
        2026-08-17 — ``set_imaging_area`` fails this way whenever the scan is
        in Ronchigram mode, and succeeds on the identical arguments once the
        scan is switched to full Scan.

        Discarding that return value is what turned a refused setting into an
        apparent hang: the imaging area was never applied, and the
        ``snapshot_rawdata()`` several lines later waited on a raster that was
        never configured. Two on-scope sessions went into that, first blamed on
        the scan shape and then on dwell time.

        The mode cannot be changed from here — PyJEM documents no setter for it
        — so the only useful thing this can do is fail immediately and name the
        likely cause, rather than continue and stall.
        """
        if isinstance(result, dict):
            status = str(result.get("status", "")).upper()
            if status and status != "OK":
                raise RuntimeError(
                    "%s was refused by the instrument: %r. The refusal carries "
                    "no reason. Known causes on the F200: the scan is in Spot "
                    "or Ronchigram mode (the imaging area can only be set in "
                    "Scan); the HAADF is retracted (its handle's scan setters "
                    "are refused); a mode change the instrument will not make "
                    "from its current state. Continuing would block on "
                    "snapshot_rawdata with no raster configured." % (call, result)
                )
        return result

    @staticmethod
    def _coerce_bool(value):
        """Interpret a PyJEM boolean-ish reply, whatever shape it arrives in.

        This API reports booleans as at least three different things:
        ``get_insert_state`` returns the **string** ``'True'``/``'False'``,
        and the blanker is documented as an int (0 = off, 1 = on). So neither
        ``bool(value)`` nor ``int(value)`` is safe on its own — ``bool('False')``
        is ``True`` and ``bool('0')`` is ``True``, both in the direction that
        makes a safety check report the reassuring answer.

        Strings are matched on content, not truthiness, which is the whole
        point: that was a real defect on this instrument.
        """
        if isinstance(value, dict):
            for key in ("Inserted", "inserted", "status", "Status"):
                if key in value:
                    value = value[key]
                    break
        if isinstance(value, str):
            return value.strip().lower() in {"true", "1", "yes", "on", "inserted", "in"}
        return bool(value)

    @staticmethod
    def _coerce_inserted(state):
        """Interpret ``get_insert_state()``, whatever shape it arrives in.

        **Measured on the F200, 2026-08-17: it returns the STRING ``'True'``
        or ``'False'``.** Not a bool, and not the ``{'Inserted': ...}`` dict
        this code originally assumed. Both values were captured back to back
        with the detector physically in and then physically out, so the shape
        is established rather than inferred.

        The obvious version — ``bool(state)`` — is wrong in the dangerous
        direction: ``bool('False')`` is ``True``, because a non-empty string is
        truthy. So a retracted detector read as inserted, confidently, and
        ``retract_detector()`` returned ``True`` immediately after retracting.
        Any caller trusting that would acquire a diffraction pattern through a
        detector it had been told was out of the way.

        Every shape is handled rather than only the observed one, since the
        cost of guessing wrong here is silent and physical.
        """
        return JEOLControl._coerce_bool(state)

    # --- beam blanker ----------------------------------------------------
    #
    # Def3.SetBeamBlank was on the DO NOT TOUCH list until 2026-08-19. See
    # microscopes/jeol/models.py for why removing it makes the instrument
    # safer rather than less safe: a HAADF cannot be acquired through a
    # blanked beam, and excluding the setter only stopped nimbus noticing.

    def get_beam_blanked(self):
        """Whether the beam is currently blanked."""
        blanked = self._coerce_bool(self._def3.GetBeamBlank())
        return blanked

    # --- MDP beam control -----------------------------------------------
    #
    # The MDP scan controller and the TEM raster CANNOT run at the same time.
    # EDS is scanned by the MDP, so anything that positions the beam for a
    # spectrum runs here and nothing in it may touch Detector3 — two
    # controllers driving one beam is the state that hung an acquisition on
    # 2026-08-19, mid-session, at a call that had worked all day.

    #: Mains-locked. 0 = Power, 1 = Inside, 4-7 = External. External means the
    #: scan waits on a trigger that nothing here sends, so it would hang.
    _MDP_SYNCMODE = 0

    #: 4 is free-form scanning, which is what a lookup table is. The documented
    #: values are 0 Scan, 1 Spot, 3 Area; 4 is undocumented and is what the
    #: vendor's own LUT example uses.
    _MDP_SCANMODE_LUT = 4

    #: Names the MDP might call its bright/annular-field detector, best first.
    #:
    #: **The two controllers have different namespaces.** ``detector`` reports
    #: ``['HAADF', 'Screen Camera', 'Scan External 1', 'Scan External 2']`` on
    #: the F200 while ``detectorext`` reports ``['ADF1', 'EXT1', 'EXT2']`` — so
    #: asking the MDP for "HAADF" names something it has never heard of.
    #: Measured 2026-08-20; before that this was hard-coded to the TEM's name.
    _MDP_DETECTOR_NAMES = ("ADF1", "HAADF", "ADF", "DF", "BF")

    def _mdp_detector_name(self, ext):
        """Pick the MDP's own name for the annular-field detector.

        By name from its own attached list, never by index: index 0 is whatever
        happens to be first and differs between installations — the same reason
        ``_haadf`` does this on the TEM side.

        **Trusting ``get_attached_detector()`` is correct here and wrong in
        ``_ed_camera``, and the difference is not obvious.** PyJEM documents
        that call as returning "the list of available *ADF1* detectors in
        TEMCenter". Annular-field detectors are exactly what it enumerates, so
        this is the right question to ask it. A camera is not, and can never
        appear in the answer — which is why the diffraction path does not check
        against it. Do not "fix" one of these to match the other.
        """
        attached = list(ext.get_attached_detector())
        for wanted in self._MDP_DETECTOR_NAMES:
            if wanted in attached:
                return wanted
        raise RuntimeError(
            "no annular-field detector among the MDP's attached detectors: %r. "
            "Tried %r. The MDP names its detectors differently from TEM Center, "
            "so a name that works there may not work here."
            % (attached, list(self._MDP_DETECTOR_NAMES))
        )

    @contextlib.contextmanager
    def _mdp_session(self, channel=1, detector_name=None):
        """Hand the beam to the MDP for the duration, then hand it back.

        **Restoring is not hygiene here.** ``set_mdp_enable(1)`` takes the scan
        away from TEM Center; a run that exits without clearing it leaves the
        next TEM-side ``snapshot_rawdata()`` blocking forever, on an instrument
        that looks fine. That is not a lost acquisition, it is a microscope
        somebody has to go and rescue. So the teardown runs on every path and
        each step is independent — a failure to stop the live scan must not
        prevent the MDP being released.

        Same shape as ``_beam_unblanked``: take control, do the work, put back
        what was there.
        """
        ext = self._detectorext()
        if detector_name is None:
            detector_name = self._mdp_detector_name(ext)
        ext.assign_channel(detector_name, channel)
        assigned = ext.get_assignChannels()
        name = assigned.get(str(channel)) or assigned.get(channel)
        if not name:
            raise RuntimeError(
                "no detector on MDP channel %r after assigning %r; "
                "get_assignChannels() returned %r"
                % (channel, detector_name, assigned)
            )

        ext.set_mdp_enable(1)
        try:
            det = ext.Detector(name)
            det.set_syncmode(self._MDP_SYNCMODE)
            det.set_scanmode(self._MDP_SCANMODE_LUT)
            yield det
        finally:
            # Independent, and in this order: stop the beam moving, put the
            # scan mode back, then release the controller. Each in its own
            # try so an early failure cannot strand the later ones.
            for label, action in (
                ("livestop", lambda: ext.Detector(name).livestop()),
                ("set_scanmode(0)", lambda: ext.Detector(name).set_scanmode(0)),
                ("set_mdp_enable(0)", lambda: ext.set_mdp_enable(0)),
            ):
                try:
                    action()
                except Exception as exc:
                    print(
                        "[ERROR] MDP teardown step %s failed: %s: %s — the TEM "
                        "raster may be unusable until the server is restarted"
                        % (label, type(exc).__name__, exc)
                    )

    def _reassert_unblanked(self, when):
        """Confirm the beam is still unblanked, and unblank it if not.

        Distinct from ``_beam_unblanked``, which reads once at the start and
        restores at the end. Anything that changes instrument state in between
        — handing the scan to another controller, most obviously — can move the
        blanker without that being visible to a check made beforehand.

        Reports what it found either way. "It was already unblanked" is a
        result: it rules out blanking as the cause of an empty spectrum, which
        is otherwise indistinguishable from a dozen other causes.
        """
        try:
            blanked = self.get_beam_blanked()
        except Exception as exc:
            print("[WARN] could not re-read the blanker %s: %s: %s"
                  % (when, type(exc).__name__, exc))
            return None

        print("[INFO] blanker %s: blanked=%r" % (when, blanked))
        if not blanked:
            return False

        print("[WARN] the beam was re-blanked after the unblank — unblanking "
              "again %s" % (when,))
        state = self.set_beam_blanked(False)
        if state is not False:
            raise RuntimeError(
                "the beam is blanked %s and will not unblank. Refusing rather "
                "than acquiring a spectrum of nothing." % (when,)
            )
        return True

    def _detectorext(self):
        """The MDP-capable detector module.

        Separate from ``PyJEM.detector``: ``detectorext`` is what carries
        ``set_mdp_enable``, ``set_LUTscansetting`` and ``get_selectdata``, and
        the two modules address different controllers.
        """
        if self._detectorext_mod is None:
            raise RuntimeError(
                "PyJEM.detectorext is unavailable, so neither the MDP scan "
                "controller nor the diffraction camera can be reached. EDS and "
                "any beam-positioned acquisition run through the MDP, not the "
                "TEM raster; diffraction opens its camera on this module too, "
                "though without an MDP session."
            )
        return self._detectorext_mod

    def release_mdp(self):
        """Give the scan back to TEM Center, whatever state it is in.

        The recovery an operator actually reaches for. Called at startup so
        restarting the server clears a stranded MDP, and exposed as an
        instruction so it can be done without a restart.
        """
        try:
            self._detectorext().set_mdp_enable(0)
            return True
        except Exception as exc:
            print("[WARN] could not release MDP: %s: %s" % (type(exc).__name__, exc))
            return False

    # --- discovery ------------------------------------------------------
    #
    # probe_current is the one field dose depends on and the one nimbus cannot
    # read. It is currently an operator-supplied 0.04 nA at a 40 um condenser
    # aperture, marked PROVISIONAL, and screen_current is declared "not yet
    # mapped to a PyJEM accessor" further down. Whether PyJEM exposes either is
    # an open question and guessing at method names would be the wrong way to
    # answer it.

    #: What a current-like reading might be called. Matched against names that
    #: actually exist on the live objects, never used to construct a call.
    _CURRENT_WORDS = ("current", "screen", "faraday", "dose", "density")

    def discover_currents(self):
        """Report which current-like readings this PyJEM actually exposes.

        **Discovery, not invention.** This enumerates ``dir()`` on the live
        TEM3 objects and calls what is genuinely there. No PyJEM method name is
        written down anywhere in nimbus on the strength of a guess — a name
        invented and then reported as fact is worse than an unanswered
        question, because it looks like evidence.

        Only zero-argument methods whose names begin with ``Get`` are called.
        That is JEOL's own convention for a readout, and it is what keeps this
        inside the no-touch rule: nothing named ``Set`` is ever reached, so
        discovery cannot move a lens, a stage or an aperture.

        A method that raises is recorded with its exception rather than
        skipped. "Present but refuses in this mode" is a different and more
        useful answer than "absent", and it is exactly the distinction that
        made ``set_imaging_area`` look like a hang.
        """
        objects = self._tem3_objects()
        findings = self._open_extra(objects, "Camera3")
        findings += self._sweep_getters(objects, self._CURRENT_WORDS)
        print("[INFO] discover_currents: %d candidate(s)" % len(findings))
        return {"findings": findings, "matched_on": list(self._CURRENT_WORDS)}

    #: What a vacuum or valve reading might be called (2026-12-01, the
    #: watchdog). Matched against names that exist, never used to build a call.
    _VACUUM_WORDS = ("vac", "valve", "pressure", "gauge", "pump", "penning")

    def discover_vacuum(self):
        """Which vacuum / valve readings this PyJEM exposes: the same read-only sweep.

        For the watchdog (H-5): ``VACUUM3`` is read-only on JEOL but its getters
        have never been listed here. Once one is confirmed on the column it is
        declared at start-up with ``--watch-read VACUUM3.<Name>`` and sampled
        between requests.
        """
        objects = self._tem3_objects()
        findings = self._open_extra(objects, "VACUUM3")
        findings += self._sweep_getters(objects, self._VACUUM_WORDS)
        print("[INFO] discover_vacuum: %d candidate(s)" % len(findings))
        return {"findings": findings, "matched_on": list(self._VACUUM_WORDS)}

    def _tem3_objects(self):
        return {
            "Stage3": self._stage,
            "EOS3": self._eos,
            "Lens3": self._lens,
            "HT3": self._ht,
            "GUN3": self._gun,
            "Scan3": self._scan,
            "Detector3": self._det3,
            "Def3": self._def3,
        }

    def _open_extra(self, objects, name):
        """Open TEM3.<name> on demand into ``objects``; a refusal is a finding.

        Camera3 holds GetCurrentDensity ("converted value to film plane",
        pA/cm2, PyJEM docs) -- missed until 2026-11-30 because the sweep never
        looked there. Opened only when asked, so an object that will not open
        costs the finding, not the server's start.
        """
        attr = "_extra_" + name.lower()
        obj = getattr(self, attr, None)
        if obj is None and name == "Camera3":
            obj = getattr(self, "_camera3", None)
        if obj is None:
            try:
                obj = getattr(self._tem3, name)()
                setattr(self, attr, obj)
            except Exception as exc:
                return [{"owner": name, "name": "(object)", "value": None,
                         "error": "could not open %s: %s: %s"
                                  % (name, type(exc).__name__, exc)}]
        objects[name] = obj
        return []

    @staticmethod
    def _sweep_getters(objects, words):
        """Call every zero-argument ``Get*`` whose name contains one of ``words``.

        **Discovery, not invention**: ``dir()`` on the live objects, never a
        name written down on a guess. Only ``Get*`` is called, so nothing named
        ``Set`` is ever reached. A method that raises is recorded, not dropped.
        """
        findings = []
        for owner, obj in objects.items():
            for name in sorted(dir(obj)):
                if not name.startswith("Get"):
                    continue
                lowered = name.lower()
                if not any(word in lowered for word in words):
                    continue
                entry = {"owner": owner, "name": name, "value": None, "error": None}
                try:
                    method = getattr(obj, name)
                    if not callable(method):
                        entry["error"] = "attribute is not callable"
                    else:
                        entry["value"] = repr(method())
                except TypeError as exc:
                    # Almost certainly needs arguments. Recorded rather than
                    # guessed at: calling it with invented arguments is how a
                    # read-only sweep stops being read-only.
                    entry["error"] = "needs arguments? %s: %s" % (type(exc).__name__, exc)
                except Exception as exc:
                    entry["error"] = "%s: %s" % (type(exc).__name__, exc)
                findings.append(entry)
        return findings

    # --- the watchdog's server half (H-5, 2026-12-01) -----------------------

    def _watch_stop_reason(self):
        watch = getattr(self, "_watch", None)
        return None if watch is None else watch.stop_reason()

    def _watch_check(self):
        """Between PyJEM calls in a long wait: raise when the watchdog said stop."""
        watch = getattr(self, "_watch", None)
        if watch is not None:
            watch.check()

    def watch_sample(self):
        """Read-only readings for the watch thread, taken on THIS (the COM) thread.

        The stage status and the blanker, which nimbus already reads, plus each
        ``Object.Method`` declared with ``--watch-read`` (a vacuum or valve
        getter confirmed by ``discover_vacuum``). A reading that fails is
        recorded as its error. Never writes anything.
        """
        sample = {}
        try:
            sample["stage_status"] = [int(v) for v in list(self._stage.GetStatus())[:5]]
        except Exception as exc:
            sample["stage_status"] = "error: %s: %s" % (type(exc).__name__, exc)
        try:
            sample["beam_blanked"] = self._coerce_bool(self._def3.GetBeamBlank())
        except Exception as exc:
            sample["beam_blanked"] = "error: %s: %s" % (type(exc).__name__, exc)
        for spec in getattr(self, "_watch_reads", ()) or ():
            owner, _, name = spec.partition(".")
            try:
                if not name.startswith("Get"):
                    raise ValueError("only Get* readers may be declared")
                objects = self._tem3_objects()
                if owner not in objects:
                    failed = self._open_extra(objects, owner)
                    if failed:
                        raise RuntimeError(failed[0]["error"])
                sample[spec] = repr(getattr(objects[owner], name)())
            except Exception as exc:
                sample[spec] = "error: %s: %s" % (type(exc).__name__, exc)
        return sample

    def watch_safe_state(self, reason):
        """The declared action on a watchdog stop: end the MDP hold, blank the beam."""
        try:
            self.mdp_hold_end(reason="watchdog stop: %s" % (reason,))
        except Exception as exc:
            print("[ERROR] watchdog stop: ending the MDP hold failed: %s" % (exc,))
        try:
            self.set_beam_blanked(True)
            print("[WARN] watchdog stop: beam blanked (%s)" % (reason,))
        except Exception as exc:
            print("[ERROR] watchdog stop: could not blank the beam: %s: %s -- blank it "
                  "at the console" % (type(exc).__name__, exc))

    def set_beam_blanked(self, blanked):
        """Blank or unblank, and report the state afterwards.

        The reply is the state **read back**, not the request's success. A
        service that answers "OK" to a request it merely received is not
        evidence the beam moved, and for the blanker that distinction is the
        difference between an irradiated specimen and a safe one.
        """
        self._def3.SetBeamBlank(1 if blanked else 0)
        state = self.get_beam_blanked()
        print("[INFO] beam blanked=%r (requested %r)" % (state, bool(blanked)))
        return state

    @contextlib.contextmanager
    def _beam_unblanked(self):
        """Unblank for the duration of an acquisition, then restore.

        Restores what was found rather than always blanking: an operator who
        left the beam unblanked gets it back unblanked, and one who blanked
        deliberately gets it blanked again. An acquisition that silently
        changes instrument state is the thing this avoids.

        Refuses rather than continuing if the blanker cannot be read or will
        not move. A frame taken through a blanked beam is noise that archives
        exactly like a real acquisition — the silent failure is worse than a
        stopped run.
        """
        try:
            was_blanked = self.get_beam_blanked()
        except Exception as exc:
            raise RuntimeError(
                "cannot read the beam blanker (%s: %s), so whether this frame "
                "would be exposed is unknown. Refusing: a HAADF acquired "
                "through a blanked beam is noise that archives like a real "
                "frame." % (type(exc).__name__, exc)
            ) from exc

        if was_blanked:
            if self.set_beam_blanked(False) is not False:
                raise RuntimeError(
                    "asked to unblank the beam and it is still blanked. "
                    "Refusing rather than acquiring a blank frame."
                )
        try:
            yield was_blanked
        finally:
            # Restoring must happen even if the acquisition raised — that is
            # the case where leaving the beam on matters most, because nobody
            # is watching a run that has already failed.
            if was_blanked:
                try:
                    self.set_beam_blanked(True)
                except Exception as exc:
                    print("[WARN] could not re-blank the beam: %r" % (exc,))

    def get_detector_inserted(self):
        """Whether the HAADF is in the beam path.

        A read, and it was never made before: two on-scope sessions failed with
        ``Select Detector is not Active!`` and the cause was assumed rather
        than established. This is the call that settles it.
        """
        det, name = self._haadf()
        state = det.get_insert_state()
        inserted = self._coerce_inserted(state)
        print("[INFO] detector %s inserted=%r (raw=%r)" % (name, inserted, state))
        return inserted

    def insert_detector(self):
        """Insert the HAADF. Returns the resulting state, not the call's status.

        Reports what is *true afterwards* rather than whether the request was
        accepted, so a caller cannot conclude the detector moved because the
        service said OK.
        """
        det, name = self._haadf()
        print("[INFO] inserting detector %s" % (name,))
        det.insert()
        return self.get_detector_inserted()

    def retract_detector(self):
        """Retract the HAADF. Returns the resulting state.

        Required before any camera acquisition: the detector is in the beam
        path and diffraction cannot be recorded through it.
        """
        det, name = self._haadf()
        print("[INFO] retracting detector %s" % (name,))
        det.retract()
        return self.get_detector_inserted()

    # --- apertures -------------------------------------------------------
    #
    # Apt3.SelectKind / SetSize were on the DO NOT TOUCH list until 2026-12-06.
    # The F200's apertures are motorised (operator, 2026-12-06) and the
    # nanobeam alignment needs the condenser aperture out (SOP 6.3), which the
    # operator had to do by hand at the right moment. Only the HOLE is set
    # (0 = open, 1-4 = a hole, PyJEM 1.4 ``Apt3``): Apt3.SetPosition (centring)
    # stays excluded. Every move is logged and read back.

    #: Apt3 aperture kinds nimbus may open or close (``SelectKind`` indices,
    #: PyJEM 1.4). Index 6 ("EDS") is not one of them.
    APERTURE_KINDS = {"CLA": 1, "OLA": 2, "HCA": 3, "SAA": 4}
    #: Longest wait for a motorised aperture to reach its hole, seconds.
    APERTURE_MOVE_TIMEOUT_S = 20.0

    def _apt(self):
        if getattr(self, "_apt3", None) is None:
            self._apt3 = self._tem3.Apt3()
        return self._apt3

    def _aperture_kind(self, name):
        kind = self.APERTURE_KINDS.get(str(name).upper())
        if kind is None:
            raise ValueError("unknown aperture %r: nimbus opens and closes only %s"
                             % (name, ", ".join(sorted(self.APERTURE_KINDS))))
        return kind

    def get_aperture(self, name):
        """The hole an aperture is on: ``{"aperture", "hole", "open"}`` (hole 0 = open)."""
        kind = self._aperture_kind(name)
        hole = int(self._apt().GetSize(kind))
        return {"aperture": str(name).upper(), "hole": hole, "open": hole == 0}

    def set_aperture_hole(self, name, hole):
        """Move an aperture to ``hole`` (0 = open, out of the beam) and wait for it.

        The panel's selected aperture is put back afterwards, so the operator's
        aperture knobs still act on what they acted on. Returns what is true
        afterwards (as ``get_aperture``) plus the hole before and the time it
        took; raises if the read-back never reaches ``hole``.
        """
        import time as _time

        kind = self._aperture_kind(name)
        hole = int(hole)
        if not 0 <= hole <= 4:
            raise ValueError("aperture hole %r is outside 0 (open) .. 4" % (hole,))
        apt = self._apt()
        before = int(apt.GetSize(kind))
        if before == hole:
            print("[INFO] aperture %s already on hole %d" % (name, hole))
            reply = self.get_aperture(name)
            reply.update({"hole_before": before, "seconds": 0.0})
            return reply
        selected = int(apt.GetKind())
        print("[INFO] aperture %s: hole %d -> %d" % (name, before, hole))
        start = _time.monotonic()
        try:
            apt.SelectKind(kind)
            apt.SetSize(hole)
            now = int(apt.GetSize(kind))
            while now != hole and _time.monotonic() - start < self.APERTURE_MOVE_TIMEOUT_S:
                _time.sleep(0.25)
                now = int(apt.GetSize(kind))
        finally:
            if selected not in (0, kind):
                try:
                    apt.SelectKind(selected)
                except Exception as exc:
                    print("[WARN] could not reselect aperture kind %d: %r" % (selected, exc))
        seconds = _time.monotonic() - start
        if now != hole:
            raise RuntimeError("aperture %s read hole %d %.1f s after being set to %d"
                               % (name, now, seconds, hole))
        print("[INFO] aperture %s on hole %d after %.1f s" % (name, now, seconds))
        reply = self.get_aperture(name)
        reply.update({"hole_before": before, "seconds": round(seconds, 2)})
        return reply

    def _probe_aperture_control(self):
        self._apt().GetSize(self.APERTURE_KINDS["CLA"])
        return True

    # --- imaging --------------------------------------------------------
    #
    # UNVERIFIED against an instrument. The call *names* below come from the
    # PyJEM API; the sequencing, the dtype and above all the array orientation
    # are this author's reading and must be checked on the scope before any of
    # it is trusted. See the reshape note in _decode_frame.

    def _haadf(self):
        """The HAADF detector handle.

        Chosen by name from the attached list rather than by index: index 0 is
        whatever happens to be first, which differs between installations.
        """
        names = list(self._detector_mod.get_attached_detector())
        for wanted in ("HAADF", "ADF", "DF"):
            if wanted in names:
                return self._detector_mod.Detector(wanted), wanted
        raise RuntimeError(
            "no HAADF-like detector among attached detectors: %r" % (names,)
        )

    #: Plausible bounds on a STEM scan pixel, in metres. Generous: 0.1 nm is
    #: finer than any real probe step, and 0.1 mm across 512 pixels would be a
    #: 5 cm field, i.e. a magnification below 5x. Anything outside this means
    #: the model below is being applied to the wrong quantity — most likely
    #: PixelsPerMeter read as a specimen scale rather than an image-plane one,
    #: which lands at ~4e-4 m and is caught here.
    _PIXEL_SIZE_BOUNDS_M = (1e-12, 1e-4)


    def _pixel_size_m(self, shape, det=None, samples_per_field=1):
        """Metres per scan pixel, or None if it cannot be established.

        Derived from ``OutputImageInformation.PixelsPerMeter`` and the
        magnification, both of which come from calls this server already makes:

            pixel_m = 1 / (PixelsPerMeter x magnification)

        **Agrees EXACTLY with the calibration FEMTUS reports** for the same
        acquisition (JEM-F200, 2026-08-17):

            HAADF  @  50 000x, ppm 5120    -> 3.90625 nm      FEMTUS: 3.90625
            camera @ 600 000x, ppm 188583  -> 0.008837839 nm  FEMTUS: 0.008837839

        Exact to every digit reported, at two magnifications an order of
        magnitude apart, on two different detectors. An earlier note here cited
        0.11% agreement against a **hand-measured** FEMTUS scale bar; that
        figure is superseded. The 0.11% was the error of measuring a bar by eye,
        not a property of the instrument, and quoting it gave a machine-reported
        constant the precision of a manual reading. Prefer the value the
        instrument reports.

        **But exact agreement here is weaker evidence than it appears**, and
        this is the thing to keep hold of. FEMTUS's ``Scale`` and PyJEM's
        ``PixelsPerMeter`` are not independent sources: both are
        ``1/(ppm x mag)``. Their agreement establishes that the two programs
        implement one convention consistently. It does not establish that the
        convention gives the distance on the **specimen**.

        The first physical test of that was a stage displacement (2026-08-17):
        a commanded 195.3 nm move at 120 000x produced 27 px of image shift
        where this formula predicts 60 — a factor of 2.2. Whether that is stage
        backlash at a small step or a genuine scale error is what check 7c in
        ``tests/test_instrument_discovery.py`` separates. **Until it is
        settled, treat this pixel size as the instrument's declared scale
        rather than as a verified specimen-plane distance.**

        **Compare fields of view, never pixel sizes.** A pixel size is
        meaningless without the pixel count it belongs to. At 50 000x PyJEM
        reports 2560 px/m at ``ImageSize`` 512 and FEMTUS 5120 px/m at 1024 —
        differing by exactly 1024/512 = 2, which is not a discrepancy but the
        same 4.000 um field cut into twice as many pixels. Reading that factor
        of two as physics, and inventing a 0.100 m reference plane to explain
        it, is a mistake that was actually made here; it survived because 1.998
        looks like a real constant. It is a sampling ratio.

        This is also why ``PixelsPerMeter`` must be **read live** rather than
        cached. It is reported alongside the ``ImageSize`` it describes, so the
        formula yields the pixel size for *that* image size. Change the imaging
        area and the reported value should change with it.

        **[verify] Confirmed at ONE magnification** (50 000x, 200 mm camera
        length). A second point would confirm the *form* — that pixel size
        really does scale as 1/magnification.

        Read live rather than cached, so it stays correct whether the driver
        holds PixelsPerMeter fixed when the imaging area changes (smaller scan
        = smaller field) or rescales it (same field, coarser pixels). Both
        call sites configure the imaging area before asking.

        Returns None rather than raising, on absent data or on a value outside
        _PIXEL_SIZE_BOUNDS_M. A plain HAADF frame is still valid data when its
        scale is unknown, so this records an honest null; it is
        _beam_m_to_scan_px that refuses, because parking the beam on a guess
        acquires from the wrong place while looking successful.
        """
        try:
            # ``det`` is passed when the frame came from a different scan
            # controller. The MDP reports its own PixelsPerMeter - 5120 at a
            # 1024 imaging area, which is the same 4 um field the TEM detector
            # reports as 2560 at 512 - so reading the TEM's value for an MDP
            # frame would give a pixel size off by the ratio of their rasters.
            if det is None:
                det, _name = self._haadf()
            settings = det.get_detectorsetting()
            info = settings.get("OutputImageInformation") or {}
            per_metre = info.get("PixelsPerMeter") or {}
            horizontal = float(per_metre.get("Horizontal"))
            vertical = float(per_metre.get("Vertical"))
            magnification = float(self._eos.GetMagValue()[0])
        except (TypeError, ValueError, KeyError, AttributeError, IndexError) as exc:
            print("[WARN] no pixel size: %s: %s" % (type(exc).__name__, exc))
            return None
        except Exception as exc:
            # A vendor transport error is a missing value here, not a crash.
            print("[WARN] no pixel size: %s: %s" % (type(exc).__name__, exc))
            return None

        # In STEM ALIGN, GetMagValue reads x150M on the F200 (2026-11-09) and
        # describes no image; 1/(2560 x 1.5e8) = 2.6 pm passes the bounds
        # below, so the refusal has to be explicit. Only an *established*
        # ALIGN refuses: an unreadable mode is logged and the derivation goes
        # on as before, because the mode reads have never failed on the F200
        # while refusing on them would stop every frame if one ever did.
        in_align = _read_stem_align(self._eos)
        if in_align:
            print(
                "[WARN] no pixel size: the column is in STEM ALIGN, where "
                "magnification %r describes no image" % (magnification,)
            )
            return None
        if in_align is None:
            print("[INFO] pixel size: function mode unreadable; ALIGN not excluded")

        if horizontal <= 0 or magnification <= 0:
            print(
                "[WARN] no pixel size: PixelsPerMeter=%r magnification=%r"
                % (horizontal, magnification)
            )
            return None

        # Non-square pixels cannot be expressed as one scalar, and quietly
        # using the horizontal would put the beam in the wrong place along one
        # axis only - the hardest kind of error to see in an image.
        # The MDP reported horizontal=81920.0 vertical=5.0 on the F200. Five
        # pixels per metre is 20 cm pixels; that is an unpopulated field, not a
        # real anisotropy, and refusing on it discards a calibration that is
        # otherwise fine. A vertical wildly below the horizontal is treated as
        # absent — but one that is merely *different* still refuses, because
        # genuine non-square pixels cannot be expressed as one scalar and
        # quietly using the horizontal would misplace the beam along one axis.
        if 0 < vertical < horizontal / 100.0:
            print(
                "[INFO] PixelsPerMeter vertical=%r is implausible beside "
                "horizontal=%r; treating it as unreported"
                % (vertical, horizontal)
            )
            vertical = 0.0

        if vertical > 0 and abs(horizontal - vertical) / horizontal > 1e-3:
            print(
                "[WARN] no pixel size: non-square pixels, PixelsPerMeter "
                "horizontal=%r vertical=%r" % (horizontal, vertical)
            )
            return None

        # ``samples_per_field`` is 1 where PixelsPerMeter counts raster pixels
        # — the TEM detector — and the raster width where it counts the field,
        # which is what the MDP reports. See _mdp_raster.
        pixel_size = float(samples_per_field) / (horizontal * magnification)
        low, high = self._PIXEL_SIZE_BOUNDS_M
        if not (low < pixel_size < high):
            print(
                "[WARN] no pixel size: 1/(%r x %r) = %r m is outside the "
                "plausible range (%r, %r)"
                % (horizontal, magnification, pixel_size, low, high)
            )
            return None
        return pixel_size

    def _beam_m_to_scan_px(self, beam_m, shape):
        """Metres from the image centre -> scan pixel (row, col).

        Inverts ``geometry.pixel_to_beam_position_m``: beam_x runs along rows,
        beam_y along columns, origin at the image centre. Done here rather than
        client-side because only this process knows the live imaging area and
        pixel calibration.

        Refuses when the pixel size is unknown. Parking the beam at a guessed
        position is worse than not parking it: the acquisition would look
        successful and the spectrum would come from the wrong place.
        """
        pixel_size = self._pixel_size_m(shape)
        if not pixel_size:
            raise RuntimeError(
                "cannot convert a beam position to scan pixels: pixel size is "
                "not established on this instrument yet (see _pixel_size_m). "
                "Parking the beam at a guessed position would silently "
                "acquire from the wrong place."
            )
        rows, cols = int(shape[0]), int(shape[1])
        beam_x_m, beam_y_m = beam_m
        row = int(round(beam_x_m / pixel_size + rows / 2.0))
        col = int(round(beam_y_m / pixel_size + cols / 2.0))
        return row, col

    def _current_scan_shape(self):
        """(rows, cols) of the live imaging area, for calls that carry none."""
        det, _name = self._haadf()
        area = det.get_detectorsetting().get("ImagingArea", {})
        return int(area.get("Height")), int(area.get("Width"))

    #: STEM detector samples (HAADF frames and MDP reads) are **unsigned**
    #: 16-bit. JEOL's example decodes them as ``<i2``, and so did this server
    #: until 2026-12-08, when a 4D-STEM survey on the F200 came back with
    #: values from -32619 to +32672: 10 of its 65536 pixels had passed 32767
    #: and wrapped negative (read unsigned, 32917-37779, ordinary bright
    #: pixels next to their neighbours). Across that day's four surveys the
    #: lowest value was 0 or 25, never a real negative. The same wrap turned
    #: the targeting check's per-point readings negative.
    _STEM_DTYPE = "<u2"

    def _decode_frame(self, raw, width, height):
        """Bytes -> 2D array.

        **The orientation hazard.** JEOL's own shipped detector code reshapes
        ``(width, height)`` — width first — which for a non-square scan is a
        transpose relative to the row-major ``(rows, cols)`` nimbus assumes
        everywhere else. Reproduced here deliberately so this server matches
        the vendor's own convention, and flagged loudly so the conventions
        test settles it on hardware rather than anyone guessing later.

        If the on-scope test shows this is wrong, fix it *here*, at the
        boundary, not in a workflow.

        **``snapshot_rawdata`` does not always return bytes.** On the F200 it
        returned ``{'status': 'Select Detector is not Active!'}`` when the
        HAADF was not active (observed 2026-08-11, TEM mode). It reports the
        failure in-band and does not raise, so without this check the caller
        sees ``TypeError: a bytes-like object is required, not 'dict'`` from
        somewhere inside numpy — which says nothing about the detector being
        off. The vendor's own documented example has the same blind spot.
        """
        import numpy as np

        if isinstance(raw, dict):
            raise RuntimeError(
                "detector returned a status instead of image data: "
                f"{raw.get('status', raw)!r}. The detector is most likely not "
                "active, or the instrument is in TEM rather than STEM mode."
            )
        if not isinstance(raw, (bytes, bytearray, memoryview)):
            raise RuntimeError(
                f"snapshot_rawdata returned {type(raw).__name__}, expected bytes: {raw!r}"
            )

        return np.frombuffer(raw, dtype=np.dtype(JEOLControl._STEM_DTYPE)).reshape(
            (width, height)
        )

    def acquire_haadf(self, dwell_us, shape, offset=(0.0, 0.0), beam_m=None):
        """One HAADF frame.

        ``beam_m`` parks the beam before acquiring, in metres from the image
        centre. JEOL addresses the beam in scan pixels; the conversion happens
        here because it needs the live pixel calibration.
        """
        det, _name = self._haadf()
        rows, cols = int(shape[0]), int(shape[1])

        # SQUARE ONLY, by operational decision (2026-08-17).
        #
        # **Correcting an earlier claim in this file:** the apparent freeze at
        # 256x128 was first attributed to the non-square shape. It was not.
        # ``set_imaging_area`` returns ``{'status': 'FAILED'}`` when the scan
        # is in **Ronchigram mode**, and that return value was being discarded
        # (see below) — so the area was never set, the following
        # ``snapshot_rawdata()`` had no raster, and it looked like a hang. The
        # same 256x128 call succeeds once the scan is in full Scan mode.
        #
        # The restriction stays anyway, for a reason that does not depend on
        # the freeze: JEOL's detector code reshapes width-first, which for an
        # unequal buffer is a transpose relative to the (rows, cols) nimbus
        # assumes everywhere else, and nothing has ever settled which is right.
        # While frames are square the two readings are the same array and the
        # ambiguity cannot bite. Square scans are what this instrument is used
        # for, so refusing costs nothing and retires the question.
        if rows != cols:
            raise ValueError(
                "non-square scans are not supported on JEOL: asked for "
                "%dx%d (rows x cols). The width-first reshape in _decode_frame "
                "has never been verified against a non-square buffer, so a "
                "frame that came back could be transposed with nothing to "
                "reveal it — and a transposed frame puts the beam on the wrong "
                "feature. Use a square shape." % (rows, cols)
            )

        det.set_exposuretime_value(float(dwell_us))

        # Detector setters report failure IN BAND, as {'status': 'FAILED'},
        # rather than raising — measured on the F200, 2026-08-17, with the
        # scan in Ronchigram mode. Dropping the return value turns a refused
        # setting into a hung acquisition several calls later, which is
        # precisely how two on-scope sessions were spent.
        #
        # Same defect class as snapshot_rawdata's error envelope, and the same
        # remedy: this API reports failure as data, so a return value that is
        # ignored is an error that is ignored.
        # **Scan mode first, then the imaging area** (F200, 2026-11-16). The
        # area is refused unless the scan is in Scan mode, and a previous
        # park_beam leaves it in Spot: every survey after a park failed here
        # with {'status': 'FAILED'} until the order was swapped. (The same
        # refusal in Ronchigram mode, 2026-08-17, is this rule too.)
        self._require_ok(det.set_scanmode(0), "set_scanmode(0)")  # 0 = Scan
        self._parked = False
        self._require_ok(
            det.set_imaging_area(Width=cols, Height=rows),
            "set_imaging_area(%d, %d)" % (cols, rows),
        )

        # Resolved BEFORE acquiring, so an unparkable request is refused in a
        # second rather than after a full frame. Applied afterwards — see below.
        spot = None if beam_m is None else self._beam_m_to_scan_px(beam_m, (rows, cols))

        # IMAGE FIRST, THEN PARK.
        #
        # **This was backwards until 2026-08-19**, and it meant point_eds never
        # worked on JEOL at all: the beam was parked first with
        # ``set_scanmode(1)`` (Spot), and ``snapshot_rawdata()`` was then asked
        # for a frame that a stationary beam cannot produce. The client saw
        # ``TypeError: cannot unpack non-iterable NoneType``, several layers
        # from the cause.
        #
        # The contract is the TFS server's, stated in its own acquire_haadf:
        # "the beam-park happens *after* acquisition (the survey is taken
        # normally) — the semantics are 'image, then park the beam for a
        # follow-up', not 'acquire HAADF with beam parked'." The two servers
        # must mean the same thing by the same argument, or an experiment that
        # works on one silently misbehaves on the other. (Scan mode was set
        # above, before the imaging area.)

        # Unblank only if blanked, and restore afterwards. A HAADF cannot be
        # acquired through a blanked beam, and a frame of noise archives
        # exactly like a real one.
        with self._beam_unblanked():
            raw = det.snapshot_rawdata()

        image = self._decode_frame(raw, cols, rows)

        if spot is not None:
            row, col = spot
            # Both returns checked. These are detector setters, so they report
            # failure in band like every other one — and a silently unparked
            # beam is the worst case there is: the spectrum that follows comes
            # from wherever the beam happened to be, and nothing in the archive
            # says so.
            self._require_ok(det.set_scanmode(1), "set_scanmode(1)")  # 1 = Spot
            self._parked = True
            self._require_ok(
                det.set_spotposition(X=col, Y=row),
                "set_spotposition(X=%d, Y=%d)" % (col, row),
            )

        # Remembered so park_beam can address this field without a new raster.
        self._last_survey_shape = (rows, cols)
        return image, self._pixel_size_m(shape)

    def park_beam(self, beam_m):
        """Move the parked beam within the last survey's field. No raster.

        Point-by-point 4D-STEM needs one survey and then a park per point;
        a full ``acquire_haadf`` per point would cost a frame of dwell and
        dose every time. This is the second half of ``acquire_haadf``'s
        image-then-park on its own: Spot mode, then ``set_spotposition``,
        both returns checked (a silently unparked beam puts every following
        pattern somewhere nobody recorded).

        Refused without a survey in this server process -- the position is in
        that field's coordinates -- and outside the field.
        """
        shape = getattr(self, "_last_survey_shape", None)
        if shape is None:
            raise RuntimeError(
                "park_beam needs a survey first: the position is in the field "
                "of the last acquire_haadf, and this server has taken none."
            )
        row, col = self._beam_m_to_scan_px(beam_m, shape)
        rows, cols = shape
        if not (0 <= row < rows and 0 <= col < cols):
            raise ValueError(
                "beam position %r m is outside the %dx%d survey field "
                "(pixel %d, %d)" % (tuple(beam_m), rows, cols, row, col)
            )
        det, _name = self._haadf()
        # **Spot -> Spot is refused** (F200, 2026-11-16): with the scan already
        # parked, set_scanmode(1) answered FAILED at +0, +2 and +5 s with the
        # HAADF in, while Scan -> Spot succeeded. And with the HAADF retracted
        # the mode change is refused too -- yet a parked beam STAYS parked
        # when the HAADF retracts (observed the same day).
        #
        # So when the mode change is refused and this server itself parked the
        # beam (``_parked``: set on a Scan -> Spot entry, cleared by every
        # survey), the beam is already in Spot and only the POSITION is sent.
        # That is the one-survey 4D scan: park, retract the HAADF once, then
        # move point to point. Without ``_parked`` a position-only move is
        # never tried -- a raster could be running, and an accepted position
        # would claim a park that never happened. Then Spot is re-entered
        # through Scan (a moment of raster, recorded); a refusal there is
        # final.
        via_scan = position_only = False
        result = det.set_scanmode(1)  # 1 = Spot
        if self._refused(result) and getattr(self, "_parked", False):
            moved = det.set_spotposition(X=col, Y=row)
            if not self._refused(moved):
                position_only = True
                print("[INFO] park_beam: already parked; position only "
                      "(Spot mode change refused, as from Spot)")
                return {"row": row, "col": col, "survey_shape": [rows, cols],
                        "reentered_through_scan": False, "position_only": True}
        if self._refused(result):
            via_scan = True
            print("[INFO] park_beam: Spot refused from the current mode; "
                  "re-entering through Scan")
            self._require_ok(det.set_scanmode(0), "set_scanmode(0)")  # 0 = Scan
            self._parked = False
            result = det.set_scanmode(1)
        self._require_ok(result, "set_scanmode(1)")
        self._parked = True
        self._require_ok(
            det.set_spotposition(X=col, Y=row),
            "set_spotposition(X=%d, Y=%d)" % (col, row),
        )
        return {"row": row, "col": col, "survey_shape": [rows, cols],
                "reentered_through_scan": via_scan, "position_only": position_only}

    @staticmethod
    def _refused(result):
        """True when a detector setter answered a non-OK status in band."""
        if isinstance(result, dict):
            status = str(result.get("status", "")).upper()
            return bool(status) and status != "OK"
        return False

    # --- EDS ------------------------------------------------------------

    #: How long past the requested dwell to wait before stopping the
    #: acquisition ourselves.
    #:
    #: **Short, because stopping is the normal ending.** The F200 does not
    #: self-terminate a point acquisition — it ran 65s past a 5s dwell — so this
    #: is not a timeout guarding an exceptional case, it is how long to let the
    #: spectrometer settle before ending a run that was always going to be
    #: ended deliberately. The old 60s made every point cost a minute of extra
    #: irradiation, which for a map of a few hundred points is the difference
    #: between a session and an overnight run.
    _EDS_POLL_GRACE_S = 5.0
    _EDS_POLL_INTERVAL_S = 0.2

    #: Consecutive idle readings before an acquisition is believed finished.
    #: One is not enough: the status goes transiently false during FEMTUS's
    #: setup, and a run that believed it returned ~10 counts where a complete
    #: one returns over a thousand.
    _EDS_QUIET_POLLS = 3

    #: What FEMTUS's Conditions.DwellTime is counted in.
    #:
    #: **Contested, and not answerable from the API.** The vendor page for
    #: femtus.acquisition.get_settings says microseconds; the operator says
    #: milliseconds. get_settings cannot settle it, because it reports the
    #: FEMTUS UI's conditions rather than what was sent. A 5 s dwell sent as
    #: 5_000_000 produced a spectrum with no counts in FEMTUS's own worksheet,
    #: which is what an out-of-range value clamped to nothing looks like.
    #:
    #: One named place, so testing the other reading is a one-line change
    #: rather than an archaeology exercise. ``dwell_time_raw`` bypasses it
    #: entirely for an experiment.
    #: **MILLISECONDS. Settled 2026-08-25 by measurement, against the vendor
    #: page.** Three 8x8 probe maps, each given the same ~11 s:
    #:
    #:   DwellTime 500            -> 13 of 64 pixels, 0.846 s/pixel
    #:   DwellTime 5000           ->  0 of 64 pixels
    #:   DwellTime 5000, RealTime ->  0 of 64 pixels
    #:
    #: Microseconds cannot produce that: 500 and 5000 us are 4.5 ms apart and
    #: a pixel costs 846 ms, so both would have reached thirteen. The operator
    #: read it as milliseconds from the beginning.
    _EDS_DWELL_PER_SECOND = 1e3

    #: What a **map's** DwellTime is counted in. MEASURED, not documented.
    #:
    #: Three 8x8 probe maps on 2026-08-25, each given the same ~11s:
    #:
    #:   DwellTime 500   -> 13 of 64 pixels, 0.846 s/pixel
    #:   DwellTime 5000  ->  0 of 64 pixels
    #:   DwellTime 5000, RealTime -> 0 of 64 pixels
    #:
    #: Microseconds is impossible: 500us and 5000us differ by 4.5ms per pixel,
    #: which is invisible beside 0.846s, so both would have reached 13. One
    #: reached none. Milliseconds fits directly — 500ms of dwell plus ~0.35s of
    #: positioning is the 0.846s measured. The operator read it as
    #: milliseconds from the start and the point path's timing is what argued
    #: otherwise; see the note on that contradiction below.
    _EDS_MAP_DWELL_PER_SECOND = 1e3   # the same unit; kept for the map's messages

    #: Stall-limit fallback for a map's per-pixel cost, used only until this
    #: instrument has been measured. Like the per-sweep seed it never decides
    #: how much is collected.
    #:
    #: **A bound, and revised down 2026-08-25.**
    #:
    #: First taken as 0.35 s, from a probe that reached "13 of 64 pixels" in
    #: 11 s. That probe counted pixels *carrying counts*, not pixels visited,
    #: and a completed map shows 63 of 256 pixels legitimately collecting
    #: nothing — so it undercounted the visited pixels and the per-pixel cost
    #: came out several times too high.
    #:
    #: A whole 16x16 map at a 0.09 s dwell then finished in 37.6 s including
    #: its survey and archive, which puts the real figure near 0.03 s. Kept at
    #: 0.05 because this sizes a stall limit: too generous only means waiting
    #: longer on a run that has genuinely hung, while too tight kills a good
    #: one.
    #:
    #: A map still pays this at every point rather than once per sweep, which
    #: is the part that was right.
    _EDS_MAP_SECONDS_PER_POINT = 0.05

    #: UNRESOLVED: point EDS contradicts the millisecond reading.
    #:
    #: A point spectrum at DwellTime 5000 costs ~0.44s per sweep (100 sweeps in
    #: 40s). Milliseconds would make that 5s per sweep. Either a 1-point region
    #: is governed differently, or the point path has been sitting at a ceiling
    #: value all along and collecting the 8 counts per sweep that were measured
    #: rather than what a correct dwell would give. Not guessed at here: the
    #: point path keeps its own measured behaviour until a probe settles it.

    #: ``CollectionMode`` for ``eds.acquisition.set_acquisition_settings``.
    #:
    #: **Not the same enum as the acquisition payload's
    #: ``Conditions.CollectionMode.Mode``**, which takes "Sweep". This one is
    #: typed ``EdsAcquisitionLibrary.Acquisitions.CollectionMode`` and rejected
    #: "Sweep" with an HTTP 400 on 2026-08-25.
    #:
    #: The vendor documents two members, **both per scan point**:
    #:
    #:   ``LiveTime``  — "Effective measurement time per scan point"
    #:   ``RealTime``  — "Fixed duration per operation point"
    #:
    #: ``LiveTime`` is dead-time corrected, so the wall-clock cost of reaching
    #: it is set by the specimen and the count rate rather than by anything
    #: sent from here. ``RealTime`` is a fixed duration and therefore the only
    #: one whose cost can be predicted before the run. That distinction is
    #: untested on this instrument, which is why the caller can choose.
    _EDS_SETTINGS_COLLECTION_MODE = "LiveTime"

    #: The members the vendor documents. Checked before sending, because the
    #: instrument answers a bad value with an HTTP 400 that aborts the whole
    #: acquisition after the survey has already been taken.
    _EDS_SETTINGS_COLLECTION_MODES = ("LiveTime", "RealTime")

    #: Per-point dwell, in microseconds, when a total time is asked for.
    #:
    #: **DwellTime is per point and has a ceiling.** Two runs settle it: 5000
    #: gave 8 counts, and 5000000 gave **zero** — a thousand times the dwell
    #: produced fewer counts, so the large value is out of range and clamped or
    #: refused. Total collection is ``Count x DwellTime``, so a long
    #: acquisition is many sweeps of a short dwell, not one enormous dwell.
    #:
    #: **Was 5000, which is 5 seconds and 55x over the 90 ms ceiling.** That
    #: is why a point spectrum returned in 0.44 s per sweep while appearing to
    #: ask for five: the value was out of range, so the sweep cost its overhead
    #: and never really dwelt, and 100 sweeps collected 613 counts where a
    #: dwell at the ceiling should collect far more. The "8 counts at 5000, one
    #: count in ten sweeps at 50000" measurement was two over-range values
    #: being compared with each other.
    #:
    #: Set at the ceiling: a point spectrum wants as much dwell per sweep as
    #: the instrument allows.
    _EDS_DWELL_PER_POINT_RAW = 90

    # --- diffraction ----------------------------------------------------
    #
    # ED does NOT go through FEMTUS. Established on the instrument 2026-08-31:
    # femtus.acquisition.get_detectors() answers ['EDS', 'Image'], and 'Image'
    # is a STEM channel — FEMTUS refused it with "Image: No STEM detectors
    # assigned." The cameras are on the detectorext surface instead, reached
    # with no MDP session: the camera runs without set_mdp_enable(1), and
    # opening one would hijack the scan from TEM Center for no reason.

    #: Camera names to try when none was declared. **A convenience, not a
    #: portability claim.**
    #:
    #: ``TVCAM_B`` and ``DFI_U`` are what the Detector Service GUI calls the
    #: kinds on the F200, and the operator confirms they are configured
    #: **per instrument** — exactly as ``bottomCCD`` was on the SightX surface.
    #: So this is a starting guess for a machine nobody has declared one for,
    #: and ``--ed-camera`` is the real answer. Do not read this list as
    #: evidence that another JEOL will work unchanged; no second JEOL has been
    #: tried.
    _ED_CAMERA_CANDIDATES = ("TVCAM_B", "DFI_U")

    def _ed_camera(self, camera_name=None):
        """The diffraction camera handle and the name it was opened under.

        **This deliberately does not consult ``get_attached_detector()``**, and
        that is the whole correction. PyJEM documents that call as returning
        "the list of available *ADF1* detectors in TEMCenter" — scan detectors
        — and on the F200 it answers ``['ADF1', 'EXT1', 'EXT2']`` while the
        Detector Service GUI lists ``TVCAM_B`` and ``DFI_U``. **A camera cannot
        appear in it.** ``Detector('TVCAM_B')`` nevertheless opens and
        ``livestart()`` runs the camera, with SightX closed.

        An earlier version checked the name against that list and refused when
        it was missing, which would have rejected every camera on every JEOL
        while confidently naming the wrong cause. The method name promises a
        general enumeration and delivers a category-specific one, with nothing
        in the return value to say so.

        So there is nothing to verify a name against, and the acquisition is
        the test: an unusable name surfaces as FEMTUS's own error rather than
        as a guess made here. See ``_mdp_detector_name``, which reads the same
        call and is right to trust it — it wants ADF1 detectors, which is what
        it returns.
        """
        ext = self._detectorext()
        wanted = camera_name or self.ed_camera_name
        if wanted:
            return ext.Detector(wanted), wanted
        # Nothing declared. Open the first candidate rather than probing each:
        # opening is not a test — only using it is — so trying them in turn
        # would just move the same failure later while looking thorough.
        first = self._ED_CAMERA_CANDIDATES[0]
        print(
            "[WARN] no --ed-camera declared for this instrument; trying %r. "
            "The name is per-instrument (the Detector Service GUI lists the "
            "kinds), so declare it at startup rather than relying on this."
            % (first,)
        )
        return ext.Detector(first), first

    @staticmethod
    def _import_sightx():
        from PyJEM import sightx

        return sightx

    def _sightx_for_cache(self):
        """``(module, camera name)`` for the live image cache, or raise with why not."""
        if getattr(self, "offline", False):
            raise RuntimeError("the server runs --offline, which has no SightX")
        name = getattr(self, "sightx_camera_name", None)
        if not name:
            raise RuntimeError(
                "no SightX camera is declared. Start the server with --sightx-camera "
                "<name> (bottomCCD on the F200)")
        try:
            module = self._import_sightx()
        except ImportError as exc:
            raise RuntimeError("PyJEM.sightx is not importable: %s" % (exc,)) from exc
        missing = [f for f in ("start_accumulate_image_cache", "stop_accumulate_image_cache")
                   if not hasattr(module, f)]
        if missing:
            raise RuntimeError("this PyJEM's sightx has no live image cache (%s)"
                               % ", ".join(missing))
        if not module.check_connection():
            raise RuntimeError("SightX does not answer. Open SightX on the microscope PC "
                               "and leave it open during the scan")
        return module, name

    def check_camera_cache(self):
        """Whether ``camera_cache`` can be used now. Starts and changes nothing.

        Asked before a scan moves anything, because SightX is a program
        somebody opens and closes: an answer from connect time would be stale.
        """
        try:
            _, name = self._sightx_for_cache()
        except Exception as exc:
            return {"available": False, "reason": str(exc),
                    "camera_name": getattr(self, "sightx_camera_name", None)}
        return {"available": True, "reason": None, "camera_name": name}

    def _beam_camera(self):
        """The screen camera's handle, from the package it was declared in."""
        if not getattr(self, "beam_camera_name", None):
            raise RuntimeError(
                "no screen camera is configured. Start the server with "
                "--beam-camera <name> (and --beam-camera-package sightx if it is "
                "a SightX camera) once the 'Flu Cam' has been identified."
            )
        package = getattr(self, "beam_camera_package", "detector")
        if package == "sightx":
            from PyJEM import sightx

            module = sightx
        elif package == "detector":
            module = self._detector_mod
        else:
            module = self._detectorext()
        return module.Detector(self.beam_camera_name), self.beam_camera_name

    def _screen_or_none(self):
        try:
            return self.get_screen_position()
        except Exception as exc:
            print("[WARN] screen position unreadable: %s: %s" % (type(exc).__name__, exc))
            return None

    def _probe_beam_camera(self):
        """Whether the declared screen camera answers as a camera. True or raise.

        Read-only, like ``_probe_ed_camera``: settings are asked for, the
        camera is not started.
        """
        det, name = self._beam_camera()
        settings = det.get_detectorsetting() or {}
        if "OutputImageInformation" not in settings:
            raise RuntimeError(
                "%r answered get_detectorsetting() without "
                "OutputImageInformation, so it is not a camera: %r"
                % (name, sorted(settings))
            )
        return True

    def get_beam_camera_settings(self):
        """The screen camera's settings, read WITHOUT starting it.

        For the first session with an unconfirmed camera: what it reports
        (frame size, data bits, exposure ladder, gain, insertion) before
        anything is switched on -- starting it may lower the screen.
        """
        det, name = self._beam_camera()
        settings = det.get_detectorsetting() or {}
        try:
            inserted = det.get_insert_state()
        except Exception as exc:  # noqa: BLE001 - recorded, not fatal
            inserted = "unreadable: %s: %s" % (type(exc).__name__, exc)
        return {"camera_name": name, "package": getattr(self, "beam_camera_package", None),
                "settings": settings, "insert_state_raw": repr(inserted)}

    def acquire_beam_image(self, exposure_s):
        """One frame from the screen camera: the probe in ALIGN, the disc in MAG.

        Same camera discipline as diffraction (``_read_camera_frame``): the
        camera is stopped on every path, the archived exposure is the read-back,
        and the frame's shape comes from the camera, not the STEM raster.

        **Nothing moves here.** The screen is not lowered and no detector is
        inserted or retracted; the screen position is read and returned so a
        frame of a raised screen is recognisable afterwards.
        """
        det, name = self._beam_camera()
        print("[INFO] screen camera %r" % (name,))
        # Read before and after: in TEM Center, selecting the Large Screen
        # Camera LOWERS the screen. If starting it through PyJEM does too, that
        # is a physical motion nimbus otherwise never makes (SetScreen is
        # excluded), and it must be visible rather than silent.
        before = self._screen_or_none()
        image, settings, actual_us, refusals = self._beam_frame_with_retry(
            det, name, exposure_s
        )
        screen = self._screen_or_none()
        if before is not None and screen is not None and before != screen:
            print(
                "[WARN] the screen moved while the screen camera ran: %r -> %r. "
                "Starting the camera moves the screen on this instrument."
                % (before, screen)
            )
        mode = None
        try:
            mode = self.get_function_mode()
        except Exception as exc:
            print("[WARN] function mode unreadable: %s: %s" % (type(exc).__name__, exc))
        return {
            "image": image,
            "exposure_s": float(actual_us) / 1e6,
            "camera_name": name,
            "screen_position": screen,
            "screen_position_before": before,
            "function_mode": mode,
            "binning": self._binning_of(settings),
            # Extra field (the schema allows them); one entry per refusal
            # before this frame, so the client can record that it happened.
            "camera_refusals": refusals,
        }

    #: Screen-camera frames tried in total when the camera refuses: one retry.
    BEAM_CAMERA_ATTEMPTS = 2
    #: Seconds between the camera's stop and the retry's start.
    BEAM_CAMERA_RETRY_WAIT_S = 1.0

    def _beam_frame_with_retry(self, det, name, exposure_s):
        """One screen-camera frame, retried once if the camera says "not Active".

        **Why (F200, 2026-12-04):** the camera-judged alignment failed twice
        at the same step, the first frame at CM 4000, with ``Select Detector
        is not Active!``, after dozens of good frames; the operator could
        start the camera by hand straight afterwards. Only that refusal is
        retried: nothing moves, the camera is stopped between attempts (the
        ``_camera_live`` discipline), and the probe is on the screen anyway,
        so a second 1 ms frame costs nothing. Any other failure raises at once.

        Every refusal is printed with what is needed to find its cause: the
        frame's number since the server started, the time since the last good
        frame, what ``livestart()`` answered, and each camera call's duration.
        Returns ``(image, settings, actual_us, refusals)``.
        """
        import time as _time

        self._beam_frames = getattr(self, "_beam_frames", 0) + 1
        frame_no = self._beam_frames
        refusals = []
        for attempt in range(1, self.BEAM_CAMERA_ATTEMPTS + 1):
            calls = []
            self._last_livestart_reply = None
            try:
                image, settings, actual_us, _output = self._read_camera_frame(
                    det, name, exposure_s, calls=calls
                )
            except CameraNotActive as exc:
                last_good = getattr(self, "_beam_last_good", None)
                since = None if last_good is None else _time.monotonic() - last_good
                refusal = {
                    "frame": frame_no,
                    "attempt": attempt,
                    "good_frames_before": getattr(self, "_beam_good_frames", 0),
                    "seconds_since_last_good": since,
                    "livestart_reply": repr(self._last_livestart_reply),
                    "calls_s": [[n, round(float(t), 4)] for n, t in calls],
                    "error": str(exc),
                }
                refusals.append(refusal)
                print(
                    "[WARN] screen camera %r refused frame %d (attempt %d of %d; "
                    "%d good frames since the server started; %s since the last "
                    "good one; livestart() answered %s; calls %s): %s"
                    % (name, frame_no, attempt, self.BEAM_CAMERA_ATTEMPTS,
                       refusal["good_frames_before"],
                       "n/a" if since is None else "%.1f s" % since,
                       refusal["livestart_reply"], refusal["calls_s"], exc)
                )
                if attempt == self.BEAM_CAMERA_ATTEMPTS:
                    raise
                _time.sleep(self.BEAM_CAMERA_RETRY_WAIT_S)
                continue
            self._beam_good_frames = getattr(self, "_beam_good_frames", 0) + 1
            self._beam_last_good = _time.monotonic()
            if refusals:
                print("[INFO] screen camera %r: frame %d taken on attempt %d"
                      % (name, frame_no, attempt))
            return image, settings, actual_us, refusals

    @contextlib.contextmanager
    def _camera_live(self, det, name, calls=None):
        """Activate the camera for the duration, and stop it on every path.

        **``livestart()`` is the activation gate, not a convenience.** Without
        it ``snapshot_rawdata()`` answers ``{'status': 'Select Detector is not
        Active!'}`` **in band**, without raising — the same envelope that made
        a HAADF acquisition look like a numpy TypeError on 2026-08-11.

        ``livestart()`` also starts the camera in FEMTUS, so the two subsystems
        share this state and leaving it on is not a private mistake. A camera
        left live is left exposed and held against the next user, so the stop
        runs on every path including the failure one — same discipline as
        ``_mdp_session``.
        """
        with _timed(calls, "camera.livestart"):
            # Kept for the refusal log: what livestart() answered is the first
            # thing to look at when the next snapshot says "not Active".
            self._last_livestart_reply = det.livestart()
        try:
            yield det
        finally:
            try:
                with _timed(calls, "camera.livestop"):
                    det.livestop()
            except Exception as exc:
                print(
                    "[ERROR] livestop() failed for %r: %s: %s — the camera may "
                    "still be live and exposed" % (name, type(exc).__name__, exc)
                )

    @staticmethod
    def _decode_camera_frame(raw, width, height):
        """Camera bytes -> array. **Not ``_decode_frame``**, deliberately.

        That one is ``<i2`` and takes its shape from the STEM imaging area.
        Both are wrong here, and both fail quietly:

        * **dtype.** Measured 2026-08-31: ``DataBits: 16`` and counts cannot be
          negative, so the camera is **unsigned**. A beam-off frame cannot tell
          ``<i2`` from ``<u2`` — its max was 598 — but a saturating direct beam
          exceeds 32767 and wraps *negative* under ``<i2``. The dark frame that
          would pass this test is exactly the one that proves nothing.
        * **shape.** The camera has its own sensor (5688x3336 on the F200) and
          its own binning, and reports the read-out size in
          ``OutputImageInformation.ImageSize`` — 2048x2048, a centred crop. The
          STEM imaging area describes a different detector entirely.
        """
        import numpy as np

        # Reported in band rather than raised, so it is caught before numpy
        # sees it — a dict reaching frombuffer raises a TypeError naming
        # nothing relevant. Same trap as _decode_frame's.
        if isinstance(raw, dict):
            raise CameraNotActive(
                "the camera returned a status instead of image data: %r. The "
                "most likely cause is that livestart() did not take, or the "
                "camera is not inserted." % (raw.get("status", raw),)
            )
        if not isinstance(raw, (bytes, bytearray, memoryview)):
            raise RuntimeError(
                "snapshot_rawdata returned %s, expected bytes: %r"
                % (type(raw).__name__, raw)
            )

        expected = int(width) * int(height) * 2
        if len(raw) != expected:
            raise RuntimeError(
                "camera returned %d bytes; %dx%d at 16 bits is %d. Refusing to "
                "reshape rather than archive a frame whose geometry is not the "
                "one the detector reported."
                % (len(raw), width, height, expected)
            )
        return np.frombuffer(raw, dtype=np.dtype("<u2")).reshape(
            (int(height), int(width))
        )

    #: ``CalibrationCoefficients`` units that describe a reciprocal axis, and
    #: their factor to 1/nm. Sits beside ``_EDS_ENERGY_UNITS``, which does the
    #: same job for the energy axis.
    #:
    #: Whether FEMTUS carries a calibration for a frame acquired through
    #: SightX is **unverified** — the worksheet demonstrably carries one for
    #: EDS. So this is tried and allowed to find nothing; it never invents.
    _RECIPROCAL_UNITS = {
        "1/nanometer": 1.0,
        "1/nm": 1.0,
        "per nanometer": 1.0,
        "1/angstrom": 10.0,
        "1/a": 10.0,
        "1/micrometer": 1e-3,
    }

    def _reciprocal_calibration(self, payload):
        """A 1/nm-per-pixel scale from a FEMTUS entity, or ``None``.

        Reuses ``_find_calibration``, which already walks structurally for
        ``CalibrationCoefficients`` — written for the EDS energy axis and not
        specific to it. Returns ``None`` rather than guessing: a reciprocal
        axis nobody measured is worse than no axis, because it looks usable.
        """
        for path, coefficients in self._find_calibration(payload):
            for entry in coefficients or ():
                if not isinstance(entry, dict):
                    continue
                unit = str(entry.get("Unit", "")).strip().lower()
                factor = self._RECIPROCAL_UNITS.get(unit)
                if factor is None:
                    continue
                scale = entry.get("Scale")
                if scale is None or float(scale) <= 0:
                    continue
                print("[INFO] ED reciprocal axis from %s: %r" % (path, entry))
                return float(scale) * factor
        return None

    def acquire_ed(self, exposure_s, image_size=None, binning=None,
                   camera_name=None):
        """One diffraction pattern off the camera."""
        return self._capture_camera(
            exposure_s,
            image_size=image_size,
            binning=binning,
            camera_name=camera_name,
        )

    def _capture_camera(self, exposure_s, image_size=None, binning=None,
                        camera_name=None):
        """Read one frame from the shared TEM camera.

        **Nothing is inserted or retracted here.** Detector positioning is a
        workflow concern; the client refuses while the HAADF is inserted.

        Returns the frame plus camera settings, including the **read-back**
        exposure rather than the requested one — see below.
        """
        det, name = self._ed_camera(camera_name)
        print("[INFO] camera %r" % (name,))
        image, settings, actual_us, output = self._read_camera_frame(
            det, name, exposure_s, image_size=image_size, binning=binning
        )
        return self._diffraction_reply(name, image, settings, actual_us, output)

    def _read_camera_frame(self, det, name, exposure_s, image_size=None,
                           binning=None, calls=None):
        """Live, set, read back, snapshot, stop. Shared by every camera.

        Returns ``(image, settings, actual_exposure_us, output_info)``.
        """
        with self._camera_live(det, name, calls):
            if binning is not None:
                with _timed(calls, "camera.binning"):
                    self._set_binning_or_refuse(det, name, int(binning))
            if image_size is not None:
                with _timed(calls, "camera.set_imaging_area"):
                    det.set_imaging_area(Width=int(image_size), Height=int(image_size))

            # **THE SETTER'S REPLY IS NOT THE VALUE.** Measured 2026-08-31:
            # set_exposuretime_value(200000.0) returns {'ExposureTimeValue': 12}
            # where 12 is the *index*. Under the same key name, the getter's
            # ExposureTimeValue is microseconds. Believing the reply would
            # archive 12 us for a 206,656 us exposure — a 17,000x error in a
            # field that is present, correctly typed and plausible.
            #
            # And exposure is quantised: 1740 rungs of ~17.221 ms, so 200 ms
            # became 206.656 ms and 100 ms became 103.328 ms, both +3.3%. The
            # request is not a record of the experiment. Only the read-back is.
            requested_us = float(exposure_s) * 1e6
            with _timed(calls, "camera.set_exposure"):
                det.set_exposuretime_value(requested_us)

            with _timed(calls, "camera.get_settings"):
                settings = det.get_detectorsetting() or {}
            actual_us = self._exposure_readback_us(settings, name)
            if abs(float(actual_us) - requested_us) > 0.01 * requested_us:
                print(
                    "[INFO] exposure quantised: asked %.0f us, got %.0f us "
                    "(index %r). The read-back is what is archived."
                    % (requested_us, float(actual_us),
                       settings.get("ExposureTimeIndex"))
                )

            output = settings.get("OutputImageInformation") or {}
            with _timed(calls, "camera.snapshot"):
                raw = det.snapshot_rawdata()

        width, height, source = self._camera_frame_geometry(raw, settings)
        if source != "ImageSize":
            print(
                "[INFO] %r frame shaped %dx%d from %s: ImageSize reports %r"
                % (name, width, height, source, output.get("ImageSize"))
            )
        with _timed(calls, "camera.decode"):
            image = self._decode_camera_frame(raw, width, height)
        return image, settings, actual_us, {**output, "frame_geometry_source": source}

    @staticmethod
    def _camera_frame_geometry(raw, settings):
        """``(width, height, source)`` for a camera frame, from what it reported.

        **Which field is the read-out differs per camera.** TVCAM_B reports its
        read-out (a 2048x2048 centred crop) in
        ``OutputImageInformation.ImageSize``. The Screen Camera does not: on the
        F200 (2026-11-16) ``ImageSize`` read the full 1072x1072 sensor while
        the frame was the 512x512 ``ImagingArea`` -- 524,288 bytes.

        So ``ImageSize`` is tried first and ``ImagingArea`` (as reported, then
        divided by ``BinningSize``) second, and a candidate is taken **only when
        the byte count matches it exactly**. Nothing is guessed: a frame that
        matches neither still reaches ``_decode_camera_frame`` and is refused.
        The STEM imaging area is never consulted -- that is another detector.
        """
        settings = settings or {}
        output = settings.get("OutputImageInformation") or {}
        size = output.get("ImageSize") or {}
        candidates = []
        if size.get("Width") and size.get("Height"):
            candidates.append((int(size["Width"]), int(size["Height"]), "ImageSize"))
        area = settings.get("ImagingArea") or {}
        if area.get("Width") and area.get("Height"):
            w, h = int(area["Width"]), int(area["Height"])
            candidates.append((w, h, "ImagingArea"))
            binning = (settings.get("BinningSize") or {})
            bw, bh = binning.get("Width"), binning.get("Height")
            if bw and bh and (int(bw), int(bh)) != (1, 1):
                candidates.append((w // int(bw), h // int(bh), "ImagingArea/BinningSize"))
        if not candidates:
            raise RuntimeError(
                "neither OutputImageInformation.ImageSize nor ImagingArea in "
                "get_detectorsetting(): %r. The frame cannot be reshaped from "
                "the STEM imaging area -- that is a different detector."
                % (settings,)
            )
        if isinstance(raw, (bytes, bytearray, memoryview)):
            for width, height, source in candidates:
                if width * height * 2 == len(raw):
                    return width, height, source
        # No exact match (or not bytes): hand back the primary geometry so the
        # decoder raises its specific refusal.
        return candidates[0]

    #: ``ExposureTimeString`` units -> microseconds.
    _EXPOSURE_UNITS_US = {"usec": 1.0, "us": 1.0, "µsec": 1.0, "msec": 1e3,
                          "ms": 1e3, "sec": 1e6, "s": 1e6}

    @classmethod
    def _exposure_readback_us(cls, settings, name="camera"):
        """The exposure the camera reports it used, in microseconds.

        **``ExposureTimeValue`` has no fixed unit across JEOL cameras.**
        TVCAM_B reports microseconds (103327.9 beside ``"103.328 msec"``); the
        Screen Camera reports milliseconds (20.0 beside ``"20 msec"``, F200
        2026-11-16). Read as microseconds, a 10 ms Screen Camera frame was
        archived as 10 us -- 1000x short, present, typed and plausible.

        ``ExposureTimeString`` carries its unit but is rounded, so it decides
        the **unit** and the value keeps its **precision**: the value is
        scaled by whichever of 1 (us) or 1000 (ms) agrees with the string.
        If neither agrees, or there is no value, the string is archived. With
        no parseable string the value is taken as microseconds, as before,
        and that is said out loud.
        """
        import re

        value = settings.get("ExposureTimeValue")
        text = str(settings.get("ExposureTimeString") or "").strip()
        match = re.match(r"^\s*([0-9]*\.?[0-9]+)\s*([A-Za-zµ]+)\s*$", text)
        unit = cls._EXPOSURE_UNITS_US.get(match.group(2).lower()) if match else None
        if unit is not None:
            from_text = float(match.group(1)) * unit
            if value is None:
                return from_text
            v = float(value)
            # Tolerance: the string's own rounding (half its last digit) + 1%.
            decimals = len(match.group(1).partition(".")[2])
            slack = 0.5 * 10 ** -decimals * unit + 0.01 * from_text
            for factor in (1.0, 1e3):
                if abs(v * factor - from_text) <= slack:
                    return v * factor
            print(
                "[WARN] %r: ExposureTimeValue %r matches ExposureTimeString %r "
                "neither in us nor in ms; archiving the string" % (name, value, text)
            )
            return from_text
        if value is None:
            raise RuntimeError(
                "ExposureTimeValue absent from get_detectorsetting(), and no "
                "parseable ExposureTimeString: %r. Without the read-back the "
                "archive could only claim the requested exposure, which this "
                "camera does not honour." % (settings,)
            )
        print(
            "[WARN] %r: ExposureTimeString %r unparseable; taking "
            "ExposureTimeValue %r as microseconds (true for TVCAM_B, NOT for "
            "the Screen Camera)" % (name, text, value)
        )
        return float(value)

    def _diffraction_reply(self, name, image, settings, actual_us, output, calls=None,
                           reads=None):
        """What a diffraction pattern is archived with.

        ``reads`` (from ``_reply_reads``) is passed by a hold that caches them;
        None reads them now.
        """
        # Sensor pixel pitch, real space on the detector. NOT a reciprocal
        # quantity, and recorded as an input to a calibration rather than as
        # one. PixelsPerMeter is the same field name that read as a specimen
        # scale on the MDP and was wrong by the raster width, so it is reported
        # under its own name and never silently promoted.
        ppm = (output.get("PixelsPerMeter") or {}).get("Horizontal")
        sensor_pitch_m = 1.0 / float(ppm) if ppm else None

        # **Read back, not the request.** Binning doubles the effective pixel
        # pitch and therefore doubles the reciprocal scale, so a calibration
        # measured at one binning is wrong at another. The request cannot stand
        # in for it: a pattern taken with binning=None inherits whatever the
        # camera was left on, which is exactly the case an operator changing it
        # in the GUI produces.
        #
        # It was here all along -- `get_detectorsetting()` returns BinningSize
        # and BinningIndex, and this function already fetched the whole dict for
        # ExposureTimeValue. Same lesson as the exposure ladder, where the
        # setter's reply was the index and only the read-back was the value.
        binning = self._binning_of(settings)

        if reads is None:
            reads = self._reply_reads(calls)
        camera_length_m = reads["camera_length_m"]
        high_tension_v = reads["high_tension_v"]
        illumination = reads["illumination"]
        return {
            "image": image,
            "exposure_s": float(actual_us) / 1e6,
            "sensor_pitch_m": sensor_pitch_m,
            "binning": binning,
            "camera_length_m": camera_length_m,
            "high_tension_v": high_tension_v,
            "pixel_to_inv_nm": None,
            "calibration_source": None,
            "camera_name": name,
            "detector_settings": settings,
            # The illumination the pattern was formed under, VERBATIM: the
            # client turns it into the ED calibration key (2026-11-22). Read
            # per pattern because an operator can change mode between them.
            **illumination,
        }

    def _reply_reads(self, calls=None):
        """The reads a pattern's reply carries that are not about the frame."""
        with _timed(calls, "reply.camera_length"):
            camera_length_m = self._nominal_camera_length_m()
        with _timed(calls, "reply.high_tension"):
            high_tension_v = self._read_or_none(self._ht.GetHtValue)
        with _timed(calls, "reply.illumination"):
            illumination = self._illumination_reads()
        return {"camera_length_m": camera_length_m, "high_tension_v": high_tension_v,
                "illumination": illumination}

    def _illumination_reads(self):
        """``imaging_mode``, ``function_mode_raw``, ``probe_mode_raw`` or None each.

        Same reads as the instrument state (GetTemStemMode identifies TEM vs
        STEM; GetProbeMode is passed through uninterpreted because in STEM it
        read [0, 'TEM'] on the F200). A failed read is None, never a guess.
        """
        out = {}
        try:
            out["imaging_mode"] = ("TEM", "STEM")[int(self._eos.GetTemStemMode())]
        except Exception:
            out["imaging_mode"] = None
        for key, getter in (("function_mode_raw", "GetFunctionMode"),
                            ("probe_mode_raw", "GetProbeMode")):
            try:
                raw = getattr(self._eos, getter)()
                out[key] = [int(v) if i == 0 else str(v) for i, v in enumerate(raw[:2])]
            except Exception:
                out[key] = None
        return out

    def _set_binning_or_refuse(self, det, name, wanted):
        """Set the camera binning, and verify it took.

        **The setter is ``set_detectorsetting(body)``, not a method per field.**
        There is no ``set_binningindex`` and no ``set_binningsize``; PyJEM takes
        a settings dict, and binning appears in it two ways -- ``BinningSize``
        as ``{Width, Height}`` *factors*, and ``BinningIndex`` as an index into
        a list this code cannot see. The factors are used, because a factor is a
        physical quantity and an index is not.

        Set square, because nimbus's ``binning`` argument is one number. The API
        allows Width and Height to differ; nothing here needs that yet, and
        inventing an interface for it before anything asks would be guessing at
        a shape.

        **Read back rather than trusting the reply.** The setter is documented
        to return the applied settings, and on this vendor that is not enough to
        rely on: ``set_exposuretime_value(200000.0)`` returns
        ``{'ExposureTimeValue': 12}`` where 12 is an *index*, under the same key
        the getter uses for microseconds. So the reply is ignored and the
        camera is asked again.
        """
        current = self._read_binning(det)
        if current is not None and int(current[0]) == wanted \
                and int(current[1]) == wanted:
            return

        try:
            det.set_detectorsetting(
                {"BinningSize": {"Width": wanted, "Height": wanted}}
            )
        except Exception as exc:
            raise RuntimeError(
                "setting binning %d on camera %r failed: %s: %s"
                % (wanted, name, type(exc).__name__, exc)
            ) from exc

        applied = self._read_binning(det)
        if applied is None:
            raise RuntimeError(
                "binning %d was sent to camera %r, but the camera does not "
                "report its binning back, so there is no way to confirm it "
                "took. Refusing rather than archiving an unverified setting."
                % (wanted, name)
            )
        if int(applied[0]) != wanted or int(applied[1]) != wanted:
            raise RuntimeError(
                "asked camera %r for binning %d and it reports %dx%d. The "
                "setting did not take, and a frame archived as %d would be "
                "wrong in a way nothing downstream could detect."
                % (name, wanted, applied[0], applied[1], wanted)
            )

    def _read_binning(self, det):
        """``(width, height)`` as the camera currently reports it, or ``None``.

        Not through ``_read_or_none``: that coerces to float, so a settings
        dict comes back as ``None`` and every camera looks unreadable.
        """
        try:
            return self._binning_of(det.get_detectorsetting())
        except Exception:
            return None

    @staticmethod
    def _binning_of(settings):
        """``(width, height)`` from a detector setting, or ``None``.

        ``BinningSize`` is the pair; ``BinningIndex`` is an index into a list
        this cannot see, so it is not a substitute. ``None`` when the camera
        reports neither, and that is carried through as "unknown" rather than
        defaulted to 1x1 -- a calibration silently matched against an assumed
        binning is the failure this whole field exists to prevent.
        """
        size = (settings or {}).get("BinningSize") or {}
        width, height = size.get("Width"), size.get("Height")
        if not width or not height:
            return None
        return (int(width), int(height))

    # --- function mode ---------------------------------------------------
    #
    # The second optics setter in this server, admitted for the same reason as
    # the first: a workflow that takes a survey image and then a diffraction
    # pattern of the same place cannot ask an operator to turn a knob in
    # between. ``EOS3.SelectFunctionMode`` is on neither ``EXCLUDED_CALLS``
    # (``microscopes/jeol/models.py``) nor ``SAFETY.md``.
    #
    # **TEM/STEM is deliberately not exposed.** ``EOS3.SelectTemStem`` exists
    # and is not excluded either, but crossing between TEM and STEM changes
    # which lens system forms the image and which detectors mean anything, and
    # nothing here has measured what that does to the stored camera-length
    # table or to the pixel-size calibration. Switching *within* the imaging
    # mode the column is already in is a narrower claim, and it is the one
    # this makes.

    #: Function-mode names by imaging mode, from the PyJEM 1.4.0 ``EOS3``
    #: reference (``SelectFunctionMode`` / ``GetFunctionMode``).
    #:
    #: **The index means different things in TEM and STEM.** 0 is ``MAG`` in
    #: TEM and ``Align`` in STEM -- not an imaging mode at all -- and 4 is
    #: ``DIFF`` in TEM but ``uuDIFF`` in STEM. So no caller passes an index: it
    #: passes a name, and the index is resolved here against
    #: ``GetTemStemMode()`` read at the moment of the call. A table held in the
    #: client would be right on one column and quietly wrong the moment
    #: somebody left another one in STEM.
    _FUNCTION_MODES = {
        "TEM": ("MAG", "MAG2", "LowMAG", "SAMAG", "DIFF"),
        "STEM": ("Align", "SM-LMAG", "SM-MAG", "AMAG", "uuDIFF", "Rocking"),
    }

    #: What the F200 itself calls some of those modes, measured 2026-11-09.
    #: In STEM, ``GetFunctionMode()`` returned ``[0, 'Alignment']`` and
    #: ``[2, 'MAG']`` -- not the reference's ``Align`` and ``SM-MAG``. Without
    #: these, asking for a mode by the name the instrument displays was refused,
    #: and every switch into ALIGN warned that the name did not match. Keyed by
    #: imaging mode for the same reason as the table: ``MAG`` is index 0 in TEM
    #: and index 2 in STEM.
    _FUNCTION_MODE_ALIASES = {
        "TEM": {},
        "STEM": {"ALIGNMENT": 0, "MAG": 2},
    }
    _TEM_REAL_SPACE_MODES = frozenset(("MAG", "MAG2", "LOWMAG", "SAMAG"))

    @staticmethod
    def _normalise_mode_name(name):
        """Fold a function-mode name to something comparable.

        Case, spaces, hyphens and underscores all go, so ``"low mag"``,
        ``"LowMAG"`` and ``"LOW_MAG"`` are one name. The vendor's own spelling
        is inconsistent -- ``LowMAG``, ``SM-LMAG``, ``uuDIFF`` -- so a caller
        cannot be expected to reproduce it exactly, and an exact-match API
        would refuse a correct request over its capitalisation.
        """
        return "".join(ch for ch in str(name).upper() if ch not in " -_")

    def get_function_mode(self):
        """The function mode, with the imaging mode that interprets it.

        Both, because **neither stands alone**: the index is mode-dependent and
        the vendor's names are not unique across modes. Measured on the F200 --
        ``GetFunctionMode()`` returned ``[0, 'MAG']`` in TEM and ``[2, 'MAG']``
        in STEM (see ``metadata/fields.py``).

        ``imaging_mode`` comes from ``GetTemStemMode``, never
        ``GetProbeMode``: on the F200 in STEM the former returned 1 while the
        latter returned 0, so only the former answers this question.
        """
        raw_imaging = self._eos_call("GetTemStemMode")
        try:
            imaging_mode = ("TEM", "STEM")[int(raw_imaging)]
        except (TypeError, ValueError, IndexError):
            imaging_mode = None
        if imaging_mode is None:
            raise RuntimeError(
                "GetTemStemMode() returned %r, which is neither 0 (TEM) nor 1 "
                "(STEM). A function-mode index cannot be interpreted without "
                "it." % (raw_imaging,)
            )

        raw = self._eos_call("GetFunctionMode")
        if not isinstance(raw, (list, tuple)) or not raw:
            raise RuntimeError(
                "GetFunctionMode() returned %r, which carries no index. The "
                "function mode cannot be established." % (raw,)
            )
        return {
            "imaging_mode": imaging_mode,
            "index": int(raw[0]),
            # Verbatim. The instrument's name is the evidence, so this does not
            # substitute the table's spelling for what the column said.
            "name": str(raw[1]) if len(raw) > 1 else None,
        }

    def acquire_tem_image(self, exposure_s, image_size=None, binning=None):
        """Capture a real-space frame, refusing non-TEM imaging modes."""
        mode = self.get_function_mode()
        name = self._normalise_mode_name(mode.get("name") or "")
        if (
            mode["imaging_mode"] != "TEM"
            or name not in self._TEM_REAL_SPACE_MODES
        ):
            raise RuntimeError(
                "TEM camera imaging requires a TEM real-space function mode "
                "(MAG, MAG2, LowMAG or SAMAG); the column reports %s %r."
                % (mode["imaging_mode"], mode.get("name"))
            )

        # The camera transport and settings are shared with diffraction. Keep
        # only real-space camera metadata here; camera length and reciprocal
        # calibration have no meaning for this image.
        data = self._capture_camera(
            exposure_s, image_size=image_size, binning=binning
        )
        return {
            key: data.get(key)
            for key in (
                "image",
                "sensor_pitch_m",
                "binning",
                "exposure_s",
                "camera_name",
            )
        }

    def select_function_mode(self, name, settle_s=0.0):
        """Switch function mode by name, confirm it took, and report what it is.

        **The read-back is the verification, because there is nothing else.**
        ``SelectFunctionMode`` returns ``None`` -- no status dict to inspect,
        unlike the detector setters -- and PyJEM flattens every EOS fault into
        the one string ``[EOS] An error was returned from the equipment.``, so
        neither the return value nor the exception text can say whether the
        optics moved. ``GetFunctionMode()`` afterwards can.

        **A mismatch raises rather than warning.** ``set_camera_length_index``
        prints a warning and returns, which is right for a sweep an operator is
        watching step by step. This is not: a frame acquired in the wrong
        function mode writes a file that archives exactly like a correct one,
        and nothing downstream can tell.

        Entering a diffraction mode with the HAADF in the beam path is refused
        -- the camera cannot see past it and the pattern would be blank. It
        refuses rather than retracting, because moving a detector is a workflow
        decision and burying a physical motion inside a mode change is how it
        stops being visible. ``retract_detector`` is exposed for the caller.
        """
        import time

        current = self.get_function_mode()
        imaging_mode = current["imaging_mode"]
        index = self._function_mode_index(name, imaging_mode)
        target_name = self._FUNCTION_MODES[imaging_mode][index]

        # Checked on both paths below, including the one that moves nothing:
        # the postcondition this call offers is "the column is in that mode and
        # a pattern taken now would be of the specimen", and a column already
        # in DIFF behind an inserted detector satisfies neither.
        if "DIFF" in self._normalise_mode_name(target_name):
            self._refuse_diffraction_through_the_haadf(target_name)

        if index == current["index"]:
            # Already there, so the command is not sent. A mode change is a
            # lens excursion, and a workflow that asserts its mode before every
            # acquisition should not cycle the optics in order to do it.
            print(
                "[INFO] already in %s function mode %d (%r)"
                % (imaging_mode, index, current["name"])
            )
            return {
                "imaging_mode": imaging_mode,
                "index": current["index"],
                "name": current["name"],
                "requested": str(name),
                "requested_index": index,
                "previous": current,
                "changed": False,
                "settle_s": 0.0,
            }

        print(
            "[INFO] function mode %s: %d (%r) -> %d (%s)"
            % (imaging_mode, current["index"], current["name"], index, target_name)
        )
        self._eos.SelectFunctionMode(int(index))

        # Waited before the read-back, so the mode reported is the one an
        # acquisition will see. **It confirms the mode, not the optics**: EOS3
        # has no readiness flag, ``GetFunctionMode`` answers as soon as the
        # command is accepted, and how long a lens takes to settle is a
        # property of the column rather than of this package -- a constant
        # chosen on the F200 would be a guess elsewhere that read like a
        # measurement. So it is the caller's to set, and it is recorded in the
        # reply so a frame taken too soon is identifiable afterwards.
        if settle_s:
            time.sleep(float(settle_s))

        reached = self.get_function_mode()
        if reached["imaging_mode"] != imaging_mode:
            raise RuntimeError(
                "the column changed imaging mode during the switch: was %s, "
                "now %s. The function-mode index means something different in "
                "each, so %r cannot be confirmed."
                % (imaging_mode, reached["imaging_mode"], name)
            )
        if reached["index"] != int(index):
            raise RuntimeError(
                "SelectFunctionMode(%d) did not take: asked for %r (%s index "
                "%d), GetFunctionMode() reports index %d (%r). Refused rather "
                "than returned, because a frame acquired in an unconfirmed mode "
                "archives exactly like a correct one."
                % (index, name, imaging_mode, index, reached["index"], reached["name"])
            )
        reached_name = self._normalise_mode_name(reached["name"] or "")
        known_alias = (
            self._FUNCTION_MODE_ALIASES.get(imaging_mode, {}).get(reached_name)
            == int(index)
        )
        if not known_alias and reached_name != (
            self._normalise_mode_name(target_name)
        ):
            # Warned, not raised. The index is what was sent and it matches, and
            # the vendor's names are neither unique across modes nor spelled
            # consistently, so a disagreement here is more likely a name this
            # table does not know than a column in the wrong state. The
            # instrument's own name goes into the reply either way.
            print(
                "[WARN] reached %s index %d but the instrument calls it %r, "
                "not %r" % (imaging_mode, index, reached["name"], target_name)
            )

        return {
            "imaging_mode": reached["imaging_mode"],
            "index": reached["index"],
            "name": reached["name"],
            "requested": str(name),
            "requested_index": int(index),
            "previous": current,
            "changed": True,
            "settle_s": float(settle_s),
        }

    def _function_mode_index(self, name, imaging_mode):
        """Resolve a function-mode name to its index in ``imaging_mode``.

        A name belonging to the *other* imaging mode is refused by saying so,
        because that is the mistake a caller actually makes: asking for
        ``DIFF`` on a column somebody left in STEM, where index 4 is ``uuDIFF``
        and index 0 is ``Align``.
        """
        wanted = self._normalise_mode_name(name)
        if not wanted:
            raise ValueError("%r names no function mode." % (name,))

        here = self._FUNCTION_MODES[imaging_mode]
        for index, candidate in enumerate(here):
            if self._normalise_mode_name(candidate) == wanted:
                return index
        alias = self._FUNCTION_MODE_ALIASES.get(imaging_mode, {}).get(wanted)
        if alias is not None:
            return alias

        other = "STEM" if imaging_mode == "TEM" else "TEM"
        for candidate in self._FUNCTION_MODES[other]:
            if self._normalise_mode_name(candidate) == wanted:
                raise ValueError(
                    "%r is a %s function mode and the column is in %s, where "
                    "that index means something else entirely. %s offers: %s. "
                    "Switching between TEM and STEM is deliberately not "
                    "exposed."
                    % (name, other, imaging_mode, imaging_mode, ", ".join(here))
                )
        raise ValueError(
            "%r is not a function mode this instrument offers in %s. "
            "Available: %s." % (name, imaging_mode, ", ".join(here))
        )

    def _refuse_diffraction_through_the_haadf(self, target_name):
        """Refuse to enter diffraction with the HAADF in the beam path.

        The detector sits below the specimen and the camera cannot see past it,
        so the pattern would be blank -- and a blank pattern archives exactly
        like a real one. An unreadable detector state is refused too: "it could
        not be established" is not "it is out", and collapsing those two is how
        the ``Select Detector is not Active!`` sessions happened.
        """
        try:
            inserted = self.get_detector_inserted()
        except Exception as exc:
            raise RuntimeError(
                "cannot enter %s: whether the HAADF is in the beam path could "
                "not be established (%s: %s). The camera cannot see past an "
                "inserted detector and a blank pattern archives like a real "
                "one, so this is refused rather than attempted. Retract it "
                "explicitly with retract_detector and try again."
                % (target_name, type(exc).__name__, exc)
            ) from exc
        if inserted:
            raise RuntimeError(
                "cannot enter %s with the HAADF inserted: it is in the beam "
                "path and the camera cannot record a pattern through it. "
                "Retract it with retract_detector first -- this refuses rather "
                "than moving a detector on its own, because when to move one is "
                "a workflow decision." % (target_name,)
            )

    # --- condenser optics: lenses through FLC, and the alignment deflectors --
    #
    # The quasi-parallel (nanobeam) alignment is done with these, and every
    # name below was identified on the F200 on 2026-11-09 by perturbation: one
    # panel knob turned by one notch, the getter that moved, the move reversed
    # on undo, and the value equal to the panel's hex. Nothing here is taken
    # from a docstring alone.
    #
    # **Only what was identified that way is writable.** OLf is read but never
    # written: in quasi-parallel mode the probe is focused with CL3, and chasing
    # it with OLf on 2026-11-05 dragged the objective far from its reference.
    # ``SetScan1/2`` and ``SetStemIS`` are never called: their getters read the
    # same as CLA1/2 even with the scan running, so what writing them does is
    # unknown. Probe size is not written at all, because it overwrites CL1 and
    # CL2. ``SetFLCSwAllLens``, ``SetStdFocus`` and ``SetNtrl`` move many lenses
    # at once and are not exposed.
    #
    # **Every setter here returns ``None`` on the F200** -- measured, all four
    # calls of the first write test. There is no status to inspect, so the
    # read-back is the only evidence a write landed, and a mismatch raises.
    #
    # Step limits are not enforced here; they are workflow policy and live in
    # ``alignments/optics_session.py``. This layer refuses what is never right
    # (an unknown name, a value outside the 16-bit DAC range) and proves what
    # it did.

    #: ``Lens3`` lens ids, from PyJEM's ``GetFLCInfo`` docstring.
    _LENS_IDS = {
        "CL1": 0, "CL2": 1, "CL3": 2, "CM": 3,
        "OLc": 6, "OLf": 7, "OM1": 8, "OM2": 9,
        "IL1": 10, "IL2": 11, "IL3": 12, "IL4": 13,
        "PL1": 14, "PL2": 15, "PL3": 16,
    }

    #: Lenses a workflow may set through FLC. ``SetFLCAbs`` is the only setter
    #: PyJEM offers for CL1, CL2 and CM, and it puts the lens under free control
    #: exactly as typing a value into the FLC dialogue does (measured on CM).
    #:
    #: **OLf is here only to rock focus** (approved 2026-11-09): SOP 6.2 tells a
    #: tilt error from an off-centre aperture by rocking OLf, which the operator
    #: did through FLC on 2026-11-05. The window it may move in (a few hundred
    #: counts around the session's starting value) is enforced by
    #: ``OpticsSession``; releasing FLC returns it to its non-FLC value. The
    #: direct ``SetOLf``/``SetOLc`` stay on ``EXCLUDED_CALLS``, and OLc is never
    #: written.
    _WRITABLE_LENSES = ("CL1", "CL2", "CL3", "CM", "OLf")

    #: Deflectors by the operator's name: (getter, setter or None).
    _DEFLECTORS = {
        "BA1": ("GetCLA1", "SetCLA1"),        # Beam Align 1, shift
        "BA2": ("GetCLA2", "SetCLA2"),        # Beam Align 2, tilt
        "CL_STIG": ("GetCLs", "SetCLs"),      # condenser stigmator, per mode
        "PLA": ("GetPLA", "SetPLA"),          # projector alignment, per mode
        # Read only: its getter changed with spot size, but it was never
        # perturbed, so a write would be the first test of what it does.
        "SPOT_A": ("GetSpotA", None),
    }

    _DAC_MAX = 0xFFFF

    def get_optics_state(self):
        """Every lens with its FLC state, every alignment deflector, the mode.

        Raw 16-bit DAC integers, never the panel's decimal display: that rounds
        to 0.01 and hid a 0x0FF8 difference in OLf on 2026-11-05. Each field is
        read on its own and a failure is recorded with its reason, as in
        ``get_instrument_state``.

        ``lenses[name]`` is ``{"value": int, "flc": bool}``. **The FLC state is
        only visible here**: ``GetCL3`` and friends report the value whether or
        not the lens is under free control, and the panel has no FLC switch.
        """
        state = {
            "function_mode": None,
            "spot_size_index": None,
            "spot_size_index_base": None,
            "lenses": {},
            "deflectors": {},
            "unavailable": {},
        }

        def read(key, getter):
            try:
                return getter()
            except Exception as exc:
                state["unavailable"][key] = "%s: %s" % (type(exc).__name__, exc)
                return None

        state["function_mode"] = read("function_mode", self.get_function_mode)
        # 0-indexed: the panel's spot 10 reads 9 (2026-11-09). The base travels
        # with the value, because a bare index is read as the panel number.
        state["spot_size_index"] = read(
            "spot_size_index", lambda: int(self._eos.GetSpotSize())
        )
        state["spot_size_index_base"] = 0
        for name, lens_id in self._LENS_IDS.items():
            info = read(
                "lens:" + name, lambda i=lens_id: list(self._lens.GetFLCInfo(i))
            )
            if info is not None:
                state["lenses"][name] = {
                    "value": int(info[1]),
                    "flc": bool(int(info[0])),
                }
        for name, (getter, _setter) in self._DEFLECTORS.items():
            pair = read(
                "deflector:" + name, lambda g=getter: list(getattr(self._def3, g)())
            )
            if pair is not None:
                state["deflectors"][name] = [int(pair[0]), int(pair[1])]
        return state

    def _dac(self, value, what):
        if isinstance(value, bool) or int(value) != value:
            raise ValueError("%s must be an integer DAC value, got %r" % (what, value))
        value = int(value)
        if not 0 <= value <= self._DAC_MAX:
            raise ValueError(
                "%s=%d is outside the 16-bit DAC range 0..0xFFFF" % (what, value)
            )
        return value

    def set_deflector(self, name, x, y):
        """Write one alignment deflector and prove it by read-back."""
        entry = self._DEFLECTORS.get(name)
        if entry is None or entry[1] is None:
            writable = sorted(k for k, v in self._DEFLECTORS.items() if v[1])
            raise ValueError(
                "%r is not a writable deflector. Writable: %s." % (name, ", ".join(writable))
            )
        getter, setter = entry
        target = [self._dac(x, name + " x"), self._dac(y, name + " y")]
        before = [int(v) for v in getattr(self._def3, getter)()]
        getattr(self._def3, setter)(target[0], target[1])
        after = [int(v) for v in getattr(self._def3, getter)()]
        if after != target:
            raise RuntimeError(
                "%s(%#06x, %#06x) did not take: %s() reads %s. The setter "
                "returns nothing, so the read-back is the only evidence."
                % (setter, target[0], target[1], getter, [hex(v) for v in after])
            )
        return {"name": name, "before": before, "after": after}

    def _lens_id(self, name, writable_only):
        allowed = self._WRITABLE_LENSES if writable_only else tuple(self._LENS_IDS)
        if name not in allowed:
            raise ValueError(
                "%r is not a lens this server %s. Allowed: %s."
                % (name, "writes" if writable_only else "knows", ", ".join(allowed))
            )
        return self._LENS_IDS[name]

    def _flc_info(self, lens_id):
        info = list(self._lens.GetFLCInfo(lens_id))
        return {"value": int(info[1]), "flc": bool(int(info[0]))}

    def set_lens_flc(self, name, value):
        """Set a condenser lens through FLC, like typing it into the dialogue.

        The write puts the lens under free control; the read-back must show
        both the value and the FLC state ON.
        """
        lens_id = self._lens_id(name, writable_only=True)
        value = self._dac(value, name)
        before = self._flc_info(lens_id)
        self._lens.SetFLCAbs(lens_id, value)
        after = self._flc_info(lens_id)
        if after != {"value": value, "flc": True}:
            raise RuntimeError(
                "SetFLCAbs(%d, %#06x) for %s did not take: GetFLCInfo reads %s."
                % (lens_id, value, name, after)
            )
        return {"name": name, "before": before, "after": after}

    def release_lens_flc(self, name):
        """Release a lens from free control: the FLC dialogue's Reset button.

        The lens returns to its preset for the current mode and spot size, so
        restoring it needs no remembered value. Measured on CM, 2026-11-09:
        ``SetFLCSw(3, 0)`` took it from ``[1, 0x0010]`` to ``[0, 0x0000]``.
        """
        lens_id = self._lens_id(name, writable_only=True)
        before = self._flc_info(lens_id)
        self._lens.SetFLCSw(lens_id, 0)
        after = self._flc_info(lens_id)
        if after["flc"]:
            raise RuntimeError(
                "SetFLCSw(%d, 0) for %s did not release it: GetFLCInfo still "
                "reports free control, %s." % (lens_id, name, after)
            )
        return {"name": name, "before": before, "after": after}

    @staticmethod
    def _read_or_none(getter):
        try:
            return float(getter())
        except Exception:
            return None

    #: How far the walk will step before giving up. A selector range is a
    #: couple of dozen entries; this only bounds a runaway, and the walk stops
    #: itself when the index stops changing.
    _SELECTOR_WALK_LIMIT = 200

    #: What the selector said at each end, verbatim. Reported with the table,
    #: because a short table has to be distinguishable from a working one and
    #: the exception text is all the evidence there is.
    _selector_notes = ()

    def _diffraction_mode_or_raise(self, what):
        """The mode guard for every camera-length call.

        **``SetSelector`` sets a different quantity depending on function
        mode** — PyJEM documents it as "Mag or camera length or rocking angle
        number value". In DIFF it is the camera length; in MAG it is the
        magnification. So a sweep run in the wrong mode would step the
        magnification and archive images that are not diffraction patterns.

        Matched on the name the way ``_nominal_camera_length_m`` already does,
        which is measured on this instrument: ``GetFunctionMode()`` returns
        ``[4, 'DIFF']``.
        """
        mode = self._eos_call("GetFunctionMode")
        name = ""
        if isinstance(mode, (list, tuple)) and len(mode) > 1:
            name = str(mode[1]).upper()
        if "DIFF" not in name:
            raise RuntimeError(
                "%s requires a diffraction mode: GetFunctionMode() reports %r. "
                "SetSelector would change the magnification instead. Put the "
                "microscope in DIFF first." % (what, mode)
            )
        return mode

    #: How the end of the selector range announces itself.
    #:
    #: **Not by a message.** Measured on the F200, 2026-09-03: TEM Center's GUI
    #: shows ``Kind=65538, MethodName=SetMagCamLenghtRel, Message=Limit and
    #: Rounded``, but the exception PyJEM raises into Python is only
    #:
    #:     TEMError: [EOS] An error was returned from the equipment.
    #:
    #: -- the same string for every EOS fault there is. Matching on the text was
    #: tried and could never have worked; the detail does not cross the PyJEM
    #: boundary.
    #:
    #: So the evidence is the INDEX. A step that raises and leaves the index
    #: where it was could not move. That is a fact about the instrument rather
    #: than a string, and it is what the walk now uses.
    #:
    #: "Rounded" also means a step may move AND raise, so raising alone cannot
    #: end the walk either.

    def _eos_call(self, name):
        """Call an EOS3 method by name, or raise saying which one failed.

        The walk makes five different EOS3 calls, and PyJEM gives every EOS
        fault the same message -- ``[EOS] An error was returned from the
        equipment.`` -- so without the name there is nothing to go on.
        """
        try:
            return getattr(self._eos, name)()
        except Exception as exc:
            raise RuntimeError(
                "%s() failed on the instrument: %s: %s"
                % (name, type(exc).__name__, exc)
            ) from exc

    def _step_selector(self, step, direction):
        """One selector step. ``True`` if it moved, ``False`` if it could not.

        Reads the index before and after, because that is the only reliable
        signal available (see above).
        """
        before, _ = self._selector_now()
        try:
            step()
        except Exception as exc:
            after, _ = self._selector_now()
            if after != before:
                # Raised but moved -- "Limit and Rounded" rounds to a real
                # setting. Keep going; the next step decides the end.
                self._selector_notes.append(
                    "%s step %d->%d raised but moved: %s"
                    % (direction, before, after, exc)
                )
                return True
            self._selector_notes.append(
                "%s stopped at index %d: %s" % (direction, before, exc)
            )
            print("[INFO] selector cannot go %s past index %d" % (direction, before))
            return False
        return True

    def _selector_now(self):
        """``(index, value)`` for the current selector position."""
        got = self._eos_call("GetCurrentMagSelectorID")
        if not isinstance(got, (list, tuple)) or len(got) < 1:
            raise RuntimeError(
                "GetCurrentMagSelectorID() returned %r, which carries no index. "
                "The walk cannot tell where it is." % (got,)
            )
        return int(got[0]), (got[1] if len(got) > 1 else None)

    def discover_camera_lengths(self):
        """Walk the selector and report every (index, camera length) it offers.

        **Stepped rather than indexed.** ``UpSelector``/``DownSelector`` move
        within whatever range the instrument has, so no out-of-range index is
        ever sent and the instrument defines its own limits. ``SetSelector(i)``
        for increasing ``i`` would need a range nothing reports.

        Walks down to the bottom, then up one stop at a time, reading the index
        and the value at each. Stops when the index stops changing, which is
        how the end announces itself.

        **This drives the lens through every setting**, which is why it is a
        one-time discovery whose result is stored, not something a script does
        each run.
        """
        import time

        self._diffraction_mode_or_raise("discovering camera lengths")
        self._selector_notes = []
        started, _ = self._selector_now()

        # Down to the bottom. The floor is a step that raises without moving;
        # on the F200 that happened on the very first step, because the
        # instrument was already at index 0.
        previous = None
        for _ in range(self._SELECTOR_WALK_LIMIT):
            index, _value = self._selector_now()
            if index == previous:
                break
            previous = index
            if not self._step_selector(self._eos.DownSelector, "down"):
                break
            time.sleep(0.05)

        # Up, recording each stop.
        table = []
        previous = None
        for _ in range(self._SELECTOR_WALK_LIMIT):
            index, _value = self._selector_now()
            if index == previous:
                break
            previous = index
            raw = self._eos_call("GetMagValue")
            value = unit = None
            if isinstance(raw, (list, tuple)) and raw:
                value = raw[0]
                unit = str(raw[1]) if len(raw) > 1 else None
            table.append({"index": index, "value": value, "unit": unit,
                          "label": str(raw[2]) if isinstance(raw, (list, tuple))
                          and len(raw) > 2 else None})
            # The entry is recorded BEFORE stepping, so the top of the range is
            # in the table even though the step off it fails.
            if not self._step_selector(self._eos.UpSelector, "up"):
                break
            time.sleep(0.05)

        print("[INFO] camera length table: %d entries, started at index %d"
              % (len(table), started))
        return {"table": table, "started_at_index": started,
                "selector_notes": list(self._selector_notes)}

    def set_camera_length_index(self, index, settle_s=0.0):
        """Select a camera length by index, wait, and report what was reached.

        **The read-back is the record, not the request.** ``SetSelector`` takes
        an index and the archive wants millimetres, so the value is read from
        the instrument afterwards -- the same discipline the exposure ladder
        forced, where the setter's reply was an index and only the read-back
        was the value.

        **Not restored.** Unlike spot size and dispersion, which nimbus changes
        incidentally and hands back, the camera length here IS the experiment.
        A sweep that reset it after every step would fight its own purpose.
        """
        import time

        self._diffraction_mode_or_raise("setting the camera length")
        self._eos.SetSelector(int(index))

        # Waited before reading, so the value reported is the one that will be
        # acquired at. Whether the lens needs this at all is unmeasured, which
        # is why it is a parameter rather than a constant.
        if settle_s:
            time.sleep(float(settle_s))

        reached, _ = self._selector_now()
        raw = self._eos.GetMagValue()
        value = unit = None
        if isinstance(raw, (list, tuple)) and raw:
            value = raw[0]
            unit = str(raw[1]) if len(raw) > 1 else None
        if reached != int(index):
            print("[WARN] asked for selector index %d, instrument reports %d"
                  % (int(index), reached))
        return {"index": reached, "requested_index": int(index),
                "value": value, "unit": unit, "settle_s": float(settle_s)}

    def _nominal_camera_length_m(self):
        """Camera length in metres, **nominal**, or ``None``.

        In DIFF mode ``GetMagValue`` returns the camera length rather than a
        magnification — measured 2026-08-31: mode ``[4, 'DIFF']`` with
        ``[1500, 'mm', '1500 mm']``. In STEM it is ``GetStemCamValue``. The
        mode is what makes the number interpretable, so it is what selects the
        accessor rather than trying both and taking whichever answers.

        **Nominal, and labelled so.** The true camera length differs from the
        displayed one until somebody calibrates against a standard, which is
        why nothing here derives a reciprocal axis from it.
        """
        try:
            mode = self._eos_call("GetFunctionMode")
        except Exception:
            return None
        name = str(mode[1]).upper() if isinstance(mode, (list, tuple)) and len(mode) > 1 else ""
        getter = self._eos.GetMagValue if "DIFF" in name else self._eos.GetStemCamValue
        try:
            value = getter()
        except Exception:
            return None
        if not isinstance(value, (list, tuple)) or not value:
            return None
        unit = str(value[1]).strip().lower() if len(value) > 1 else ""
        if unit != "mm":
            # Not a length, so this is a magnification and the mode was read
            # wrong. Better absent than a magnification archived as metres.
            return None
        return float(value[0]) / 1000.0

    def acquire_eds(self, beam_fraction, dwell_s, dispersion_index=None,
                    spot_size=None, survey_shape=(512, 512), survey_dwell_us=7.0,
                    collection_mode="Sweep", sweep_count=1, dwell_time_raw=None):
        """Point EDS through the MDP, with its own HAADF survey first.

        **The sequence, established on the instrument on 2026-08-20:**

        1. take the beam with the MDP
        2. raster a HAADF through the MDP — *this is the survey*
        3. hand the position to FEMTUS as a ``Point`` region and let it acquire
        4. give the beam back

        The survey is the part four earlier attempts were missing. FEMTUS
        refused ``Scan/Start`` with ``{'Except': 'Survey live image is not
        available.'}``, and it does not mean the TEM's live view — starting one
        of those changed nothing. It means the MDP's own HAADF, and FEMTUS's
        ``Region`` is a region *in that image*. The survey does not have to keep
        scanning afterwards; it only has to exist.

        That also retires the coordinate mystery. ``Region`` is in **MDP
        imaging-area pixels**, and this sets the imaging area itself, so the
        space is known rather than inferred. The live instrument's
        ``Left: 863, Top: 676`` was simply an MDP raster larger than the 512 TEM
        scan it was being compared against.

        ``beam_fraction`` is ``(x, y)`` in ``[-1, 1]`` — a fraction of the scan
        field, not metres and not pixels. Metres would need a pixel calibration
        that is still open on this instrument, and pixels would tie the caller
        to a raster size it does not choose. A fraction is the one thing every
        scan engine has, and it survives a change of survey size.

        Nothing here touches ``Detector3``. EDS is scanned by the MDP, and two
        controllers driving one beam is the state that hung an acquisition
        mid-session on 2026-08-19.
        """
        from PyJEM import eds, femtus  # local: only needed on the EDS path

        rows, cols = int(survey_shape[0]), int(survey_shape[1])
        left, top = self._fraction_to_pixel(beam_fraction, (rows, cols))

        # Spectrum, not DataCube: this is a single point. The live instrument
        # was found configured for DataCube at 2048 channels, which is the
        # mapping path's setting and would return a cube for one position.
        settings = eds.acquisition.set_acquisition_settings(
            {
                "CollectionMode": "LiveTime",
                "EDSOutput": "Spectrum",
                "SpectrumEnergyRange": 2048,
                "EnableCubeExport": False,
            }
        )
        print("[INFO] eds settings applied: %r" % (settings,))

        # Read BEFORE the beam is taken and a survey rastered. FEMTUS refuses a
        # start with "EDS detector is not ready" when the spectrometer is not
        # in place, and finding that out afterwards costs a scan and the
        # specimen exposure that bought it.
        #
        # Reported rather than interpreted: the Position encoding is not
        # documented and guessing which integer means inserted would turn a
        # clear vendor message into a wrong nimbus one. Inserting is on the
        # no-touch list either way, so the operator is the one who acts on it.
        try:
            detector_status = eds.acquisition.get_detector_status()
            print("[INFO] eds detector status before acquiring: %r"
                  % (detector_status,))
        except Exception as exc:
            detector_status = "unreadable: %s: %s" % (type(exc).__name__, exc)
            print("[WARN] could not read the EDS detector status: %s" % (exc,))

        region = {
            "Left": left,
            "Top": top,
            "Width": 1,
            "Height": 1,
            "Points": None,
            "Shape": "Point",
        }

        with self._beam_unblanked(), self._mdp_session() as det:
            self._eds_detector_status = detector_status
            # The survey. Its imaging area defines the pixel space `region` is
            # expressed in, which is why it is set here and not assumed.
            # RE-CHECK THE BLANKER BEFORE THE SURVEY.
            #
            # This used to run after it, which left the survey itself exposed to
            # exactly the condition it guards against — and the first survey the
            # MDP returned came back completely black.
            self._reassert_unblanked("before the MDP survey")

            survey, survey_pixel_size = self._mdp_raster(
                det, rows, cols, survey_dwell_us
            )

            # RE-CHECK THE BLANKER, INSIDE THE SESSION.
            #
            # The unblank above happens before set_mdp_enable(1) hands the scan
            # to the MDP, and the first spectra came back empty while FEMTUS's
            # own worksheet showed no counts. A beam blanked by the handover
            # would produce exactly that: an acquisition that runs, ends, and
            # collects nothing, with the state we read beforehand still saying
            # "unblanked".
            #
            # Reading is free and the answer is worth having either way — if it
            # reports unblanked, the empty spectra are not a blanking problem
            # and that rules out a whole line of enquiry.
            self._reassert_unblanked("before the EDS acquisition")

            counts, ending, dispersion_ev, offset_ev = self._femtus_acquire(
                femtus, eds, region=region, dwell_s=dwell_s,
                detectors=["EDS"], label="point",
                collection_mode=collection_mode, sweep_count=sweep_count,
                dwell_time_raw=dwell_time_raw,
            )

        # ``ending`` travels with the data. A spectrum cut short by a timeout
        # is a different measurement from one that ran to term, and the counts
        # alone cannot say which it was.
        return (counts, dispersion_ev, offset_ev, survey, survey_pixel_size,
                ending)

    @staticmethod
    def _fraction_to_pixel(fraction, shape):
        """(x, y) in [-1, 1] -> (Left, Top) in imaging-area pixels.

        Refuses outside the field rather than clipping: a clipped position
        acquires from somewhere the caller did not ask for, and the archive
        would still record what was requested.
        """
        x, y = float(fraction[0]), float(fraction[1])
        if not (-1.0 <= x <= 1.0) or not (-1.0 <= y <= 1.0):
            raise ValueError(
                "beam fraction (%r, %r) is outside the scan field [-1, 1]. "
                "Refusing rather than clipping." % (x, y)
            )
        rows, cols = int(shape[0]), int(shape[1])
        left = int(round((x + 1.0) / 2.0 * (cols - 1)))
        top = int(round((y + 1.0) / 2.0 * (rows - 1)))
        return left, top

    def acquire_haadf_mdp(self, dwell_us, shape):
        """A HAADF rastered by the MDP rather than by TEM Center.

        The same raster ``acquire_eds`` takes as its survey, exposed on its own
        so the two controllers can be compared at one field. They have
        different detectors, different gain, different imaging areas and
        different PixelsPerMeter, and nothing has ever put their output side by
        side — which bears on both the beam↔image mapping and the unexplained
        2.5x scale discrepancy.

        Takes the beam and gives it back, like every MDP path here.
        """
        rows, cols = int(shape[0]), int(shape[1])
        with self._beam_unblanked(), self._mdp_session() as det:
            self._reassert_unblanked("before the MDP raster")
            image, pixel_size = self._mdp_raster(det, rows, cols, dwell_us)
        return image, pixel_size

    def acquire_signal_at(self, positions, dwell_us=30.0, samples_per_point=8):
        """Detector signal at each of ``positions``, in normalised coordinates.

        The primitive the beam↔image check needs, and the reason the lookup
        table is worth having: the MDP visits exactly the points it is given,
        in the order given, and ``get_selectdata`` returns one value per point.
        Position and reading line up by construction — no image to register, no
        pixel calibration in the way.

        **This tests the mapping the beam actually uses.** An EDS verdict tests
        FEMTUS's ``Region`` space instead, which is a different coordinate
        system on a different controller and cannot answer the question.

        ``samples_per_point`` repeats each position, because one sample of a
        noisy detector is not a measurement. The mean of each run is returned.
        """
        table = []
        for x, y in positions:
            table.extend(point_lut(float(x), float(y), samples_per_point))

        with self._beam_unblanked(), self._mdp_session() as det:
            self._reassert_unblanked("before the signal probe")
            values = self._mdp_lut_scan(det, table, dwell_us)

        import numpy as np

        per_point = np.asarray(values, dtype=float).reshape(
            len(positions), samples_per_point
        )
        means = per_point.mean(axis=1)
        print(
            "[INFO] signal at %d position(s): %s"
            % (len(positions), ", ".join("%.1f" % v for v in means))
        )
        return [float(v) for v in means]

    def acquire_ed_at(self, x, y, exposure_s, image_size=None, binning=None,
                      camera_name=None, dwell_us=30.0, samples=8):
        """One diffraction pattern with the beam held at ``(x, y)`` by the MDP.

        The 4D-STEM primitive (user decision 2026-11-16: the beam is placed by
        the MDP lookup table, not ``park_beam``, whose handle refuses every
        setter once the HAADF is out). ``(x, y)`` is normalised ``[-1, 1]``,
        the space an MDP survey's pixels map to through
        ``pixel_to_normalised``.

        **One call, one MDP session, the exposure inside it.** Closing the
        session hands the scan back to TEM Center, so the camera frame is read
        after the point table has run and *before* ``livestop`` -- the beam is
        still held by the controller that put it there. The operator confirmed
        on the F200 that the beam stays at the LUT position through a TVCAM_B
        exposure (2026-11-18); the reply carries what this call can see of
        that, so every pattern says where the beam was asked to be:

        - ``signal``: the detector mean over the ``samples`` repeats at the
          point, read just before the exposure (a baseline with the HAADF out);
        - ``lut_position_before`` / ``lut_position_after``: the controller's
          own ``Position`` read-back either side of the exposure. A change is
          a beam that moved during the pattern.

        Nothing is inserted or retracted; the client refuses while the HAADF
        is in.
        """
        import time as _time

        t_handler = _time.perf_counter()
        calls = []
        table = point_lut(float(x), float(y), int(samples))  # also checks the range
        ext = self._detectorext()
        hold = getattr(self, "_mdp_hold", None)
        offset = None
        if hold is not None and hold.get("lut_offset") is not None:
            # The table sits at the centre; the point is the offset.
            offset = (float(x), float(y))
            table = point_lut(0.0, 0.0, int(samples))
        cam, cam_name = self._held_camera_handle(hold, camera_name, calls)
        timings = {}
        readback = {}
        if hold is not None:
            # Inside an open hold: no enable/assign/release, only the point.
            hold["deadline"] = _time.monotonic() + hold["lease_s"]
            with _timed(calls, "blanker.read"):
                self._reassert_unblanked("before the held-beam pattern")
            try:
                point = self._lut_point(hold["det"], ext, cam, cam_name, table, exposure_s,
                                        image_size, binning, dwell_us, timings, hold=hold,
                                        calls=calls, offset=offset, readback=readback)
            except LutOffsetMismatch as exc:
                self.mdp_hold_end(reason="the LUT offset read back wrong")
                raise RuntimeError("%s. The hold is released and the offset restored; "
                                   "run without LUT offset stepping." % exc) from exc
            hold["points"] += 1
            hold["deadline"] = _time.monotonic() + hold["lease_s"]
        else:
            t_open = _time.perf_counter()
            with self._beam_unblanked(), self._mdp_session() as det:
                timings["session_open_s"] = _time.perf_counter() - t_open
                with _timed(calls, "blanker.read"):
                    self._reassert_unblanked("before the held-beam pattern")
                point = self._lut_point(det, ext, cam, cam_name, table, exposure_s,
                                        image_size, binning, dwell_us, timings, calls=calls)
                t_close = _time.perf_counter()
            timings["session_close_s"] = _time.perf_counter() - t_close
        raw, det, before, after, image, settings, actual_us, output = point
        print("[INFO] pattern at LUT (%.4f, %.4f)%s: %s" % (
            x, y, " [held]" if hold is not None else "",
            ", ".join("%s %.2f" % (k[:-2], v) for k, v in timings.items())))

        import numpy as np

        with _timed(calls, "mdp.decode"):
            values = self._decode_mdp_samples(raw, len(table), det)
        reads, reads_cached = self._held_reply_reads(hold, calls)
        extra = {} if reads is None else {"reads": reads}
        reply = self._diffraction_reply(cam_name, image, settings, actual_us, output,
                                        calls=calls, **extra)
        reply["beam"] = {
            "requested": [float(x), float(y)],
            "signal": float(np.mean(np.asarray(values, dtype=float))),
            "samples": int(samples),
            "dwell_us": float(dwell_us),
            "lut_position_before": before,
            "lut_position_after": after,
            # How the beam was placed: a table per point, or one centre table
            # and an offset (2026-12-14). With an offset, the Position above is
            # the centre table's, and the offset read-back says where it went.
            "positioning": "lut_offset" if offset is not None else "lut_table",
            "lut_offset_before": readback.get("offset_before"),
            "lut_offset_after": readback.get("offset_after"),
            "camera_call_s": float(timings.get("camera_s", float("nan"))),
            "held_session": hold is not None,
            "timings_s": {k: float(v) for k, v in timings.items()},
            # Every PyJEM call of the point on its own, in order (2026-11-27),
            # and the server's whole time for the point, up to the reply being
            # built. What the client measures beyond that is serialising, the
            # network and its own decode.
            "calls_s": [[str(n), float(t)] for n, t in calls],
            # The hold's 2026-11-29 options, as this point ran them.
            "reads_cached": bool(reads_cached),
            "camera_live": bool(hold is not None and hold.get("camera_live")),
            "frames_discarded": int(hold.get("discard_frames", 0))
            if hold is not None and hold.get("camera_live") else 0,
            # Which call the frame came from (2026-12-16).
            "camera_route": "sightx_cache" if hold is not None and hold.get("camera_cache")
            else "sightx_snapshot" if hold is not None and hold.get("snapshot_sightx")
            else "snapshot",
            "handler_s": float(_time.perf_counter() - t_handler),
        }
        if hold is not None and hold.get("camera_cache"):
            reply["beam"]["sightx_camera_name"] = hold["cache_camera"]["name"]
        elif hold is not None and hold.get("snapshot_sightx"):
            reply["beam"]["sightx_camera_name"] = hold["snapshot_sightx"]["name"]
        if hold is not None:
            # What this point did, so a run's archive can say which way it ran.
            reply["beam"]["point_setup"] = hold.get("last_setup")
            reply["beam"]["point_settle_s"] = (
                self._MDP_SCAN_SETTLE_S if hold.get("point_settle_s") is None
                else hold["point_settle_s"])
        return reply

    def _lut_point(self, det, ext, cam, cam_name, table, exposure_s, image_size,
                   binning, dwell_us, timings, hold=None, calls=None, offset=None,
                   readback=None):
        """One point inside an MDP session: LUT, run it, the frame, livestop.

        Shared by the one-off and the held path, so they cannot differ in what
        happens at the point -- only in who opens and closes the session.
        Each phase is timed into ``timings`` (2026-11-20: 3.2 s per point
        against a 0.8 s camera call, split unmeasured).

        **Two options of a hold, both off unless the client asked**
        (2026-11-26: a held point still took ~2.2 s, of which the 8-sample
        table itself is ~0.24 ms):

        - ``point_settle_s`` replaces the fixed 0.5 s settle after
          ``livestart`` that full surveys need. The pass-length estimate and
          its margin are kept, so a table that takes long still gets its time.
        - ``setup_once`` sets the MDP dwell and scan mode 4 on the first point
          of the hold only; every point still loads its own LUT. The dwell
          read-back that the scan wait already fetches is compared each point,
          and a mismatch puts the per-point setters back for the rest of the
          hold. The scan mode has no read-back: the LUT ``Position`` read and
          the run's hold correlation are what would show a raster.

        With ``offset`` (a hold with LUT offset stepping), ``table`` is the
        centre table, loaded on the hold's first point only, and the point is
        ``set_LUT_offset``. The offset is read back with the Position, into
        ``readback``; one that is not the offset set raises
        ``LutOffsetMismatch`` before the frame is read.
        """
        import time as _time

        from ..lutscan import lut_scan_settings

        reuse = (hold is not None and bool(hold.get("setup_once"))
                 and hold.get("setup_dwell_us") == float(dwell_us))
        settle_s = None if hold is None else hold.get("point_settle_s")

        t = _time.perf_counter()
        if not reuse:
            with _timed(calls, "mdp.set_dwell"):
                self._require_ok(
                    det.set_exposuretime_value(float(dwell_us)),
                    "set_exposuretime_value(%r)" % (dwell_us,),
                )
        if offset is None:
            with _timed(calls, "mdp.set_lut"):
                self._require_ok(
                    ext.set_LUTscansetting(lut_scan_settings(table)),
                    "set_LUTscansetting(%d points)" % (len(table),),
                )
        else:
            state = hold["lut_offset"]
            if state["table_samples"] != len(table):
                with _timed(calls, "mdp.set_lut"):
                    self._require_ok(
                        ext.set_LUTscansetting(lut_scan_settings(table)),
                        "set_LUTscansetting(%d points, centre)" % (len(table),),
                    )
                state["table_samples"] = len(table)
            with _timed(calls, "mdp.set_lut_offset"):
                self._require_ok(ext.set_LUT_offset(*offset),
                                 "set_LUT_offset(%r, %r)" % offset)
        if not reuse:
            with _timed(calls, "mdp.set_scanmode"):
                self._require_ok(det.set_scanmode(4), "set_scanmode(4)")  # 4 = free/LUT
            if hold is not None and hold.get("setup_once"):
                hold["setup_dwell_us"] = float(dwell_us)
        if hold is not None:
            hold["last_setup"] = "reused" if reuse else "set"
        timings["lut_s"] = _time.perf_counter() - t
        t = _time.perf_counter()
        with _timed(calls, "mdp.livestart"):
            det.livestart()
        try:
            waited = self._wait_for_mdp_scan(det, len(table), dwell_us, settle_s=settle_s,
                                             calls=calls)
            if reuse:
                self._check_held_dwell(hold, (waited or (None,))[0], dwell_us)
            with _timed(calls, "mdp.get_selectdata"):
                raw = det.get_selectdata(0, len(table) - 1)
            timings["scan_s"] = _time.perf_counter() - t
            with _timed(calls, "mdp.get_lut_position"):
                before, offset_before = self._lut_readback(ext)
            if readback is not None:
                readback["offset_before"] = None if offset_before is None else list(offset_before)
            if offset is not None:
                self._check_lut_offset(offset, offset_before)
            t = _time.perf_counter()
            if hold is not None and hold.get("camera_cache"):
                image, settings, actual_us, output = self._read_cached_camera_frame(
                    hold, exposure_s, image_size=image_size, binning=binning, calls=calls)
            elif hold is not None and hold.get("camera_live"):
                image, settings, actual_us, output = self._read_live_camera_frame(
                    hold, cam, cam_name, exposure_s, image_size=image_size,
                    binning=binning, calls=calls)
            elif hold is not None and hold.get("snapshot_sightx"):
                image, settings, actual_us, output = self._read_sightx_snapshot(
                    hold, exposure_s, image_size=image_size, binning=binning, calls=calls)
            else:
                image, settings, actual_us, output = self._read_camera_frame(
                    cam, cam_name, exposure_s, image_size=image_size, binning=binning,
                    calls=calls)
            timings["camera_s"] = _time.perf_counter() - t
            with _timed(calls, "mdp.get_lut_position"):
                after, offset_after = self._lut_readback(ext)
            if readback is not None:
                readback["offset_after"] = None if offset_after is None else list(offset_after)
        finally:
            t = _time.perf_counter()
            try:
                with _timed(calls, "mdp.livestop"):
                    det.livestop()
            except Exception as exc:
                print("[WARN] livestop after the held-beam pattern failed: "
                      "%s: %s" % (type(exc).__name__, exc))
            timings["livestop_s"] = _time.perf_counter() - t
        return raw, det, before, after, image, settings, actual_us, output

    #: With ``cache_reads``, the reply reads are taken again after this many
    #: points, so a camera length or mode changed on the panel mid-scan shows
    #: within this many patterns rather than never.
    MDP_CACHE_REFRESH_POINTS = 25

    #: The most frames a live-camera hold may discard per point.
    MDP_DISCARD_FRAMES_MAX = 5

    #: Where a held point's per-point picture comes from (``mdp_hold_begin``).
    SNAPSHOT_CAMERAS = ("detectorext", "sightx")

    #: Per-point SightX pictures tried in total when the camera says "not Active",
    #: and the wait between the stop and the next start (2026-12-22).
    SIGHTX_SNAPSHOT_ATTEMPTS = 3
    SIGHTX_SNAPSHOT_RETRY_WAIT_S = 0.3

    def _read_sightx_snapshot(self, hold, exposure_s, image_size=None, binning=None,
                              calls=None):
        """A per-point picture through SightX's ``snapshot_rawdata()`` (2026-12-22).

        The same sequence as the detectorext snapshot (``_read_camera_frame``:
        live, set, read back, snapshot, stop), on SightX's handle for the same
        sensor, opened once per hold. The reply still names the ED camera, so
        the calibration key is unchanged; the route is in the hold's reply.

        **Retried on "not Active"** (F200, 2026-12-22: ``Select Detector is not
        Active!`` after 23 and after 40 good points, two runs in a row; the same
        refusal the screen camera gave on 2026-12-04, see
        ``_beam_frame_with_retry``). Only that refusal is retried: the camera has
        been stopped by ``_camera_live`` and is started afresh, and the beam
        stays on the point, so the new frame still begins after the beam is in
        place. Any other failure raises at once.
        """
        import time as _time

        state = hold["snapshot_sightx"]
        if state["det"] is None:
            with _timed(calls, "camera.open_handle"):
                state["det"] = state["module"].Detector(state["name"])
        for attempt in range(1, self.SIGHTX_SNAPSHOT_ATTEMPTS + 1):
            self._last_livestart_reply = None
            try:
                return self._read_camera_frame(state["det"], state["name"], exposure_s,
                                               image_size=image_size, binning=binning,
                                               calls=calls)
            except CameraNotActive as exc:
                state["refusals"] = state.get("refusals", 0) + 1
                print("[WARN] SightX %r refused a per-point picture (attempt %d of %d; "
                      "point %d of the hold; %d refusal(s) in this hold; livestart() "
                      "answered %r): %s"
                      % (state["name"], attempt, self.SIGHTX_SNAPSHOT_ATTEMPTS,
                         hold.get("points", 0) + 1, state["refusals"],
                         self._last_livestart_reply, exc))
                if attempt == self.SIGHTX_SNAPSHOT_ATTEMPTS:
                    raise
                with _timed(calls, "camera.retry_wait"):
                    _time.sleep(self.SIGHTX_SNAPSHOT_RETRY_WAIT_S)

    def _held_camera_handle(self, hold, camera_name, calls):
        """The camera handle: opened per point, or once per hold when cached.

        A live camera is one handle for the whole hold by necessity (it is the
        handle that is live), so ``camera_live`` caches it too.
        """
        if hold is None or not (hold.get("cache_reads") or hold.get("camera_live")):
            with _timed(calls, "camera.open_handle"):
                return self._ed_camera(camera_name)
        handles = hold.setdefault("camera_handles", {})
        key = camera_name or getattr(self, "ed_camera_name", None) or ""
        if key not in handles:
            with _timed(calls, "camera.open_handle"):
                handles[key] = self._ed_camera(camera_name)
        return handles[key]

    def _held_reply_reads(self, hold, calls):
        """``(reads, cached)``: camera length, HT, illumination, maybe from the hold.

        ``reads`` is None when the reply should read them itself.

        Without ``cache_reads`` they are read for every pattern, as before. With
        it, once per hold and again every ``MDP_CACHE_REFRESH_POINTS`` points.
        """
        if hold is None or not hold.get("cache_reads"):
            return None, False  # the reply reads them, as for every pattern
        cached = hold.get("reads")
        if cached is not None and hold["points"] - cached["at_point"] < self.MDP_CACHE_REFRESH_POINTS:
            return cached["reads"], True
        reads = self._reply_reads(calls)
        hold["reads"] = {"reads": reads, "at_point": hold["points"]}
        return reads, False

    def _read_live_camera_frame(self, hold, det, name, exposure_s, image_size=None,
                                binning=None, calls=None):
        """A frame from a camera kept live across the hold (2026-11-29, opt-in).

        The camera is started and set up (binning, area, exposure) at the hold's
        first point, or again when a point asks for other settings, and stopped
        when the hold is released, on every path (the hold's exit stack). Each
        point then throws away ``discard_frames`` snapshots before keeping one:
        a live camera may hand back a frame exposed before the beam moved, and
        whether one discard is enough is what the carry-over check measures.
        Run on the F200 since 2026-12-10; the per-point start/stop stays the default.
        """
        key = (name, float(exposure_s), image_size, binning)
        live = hold.get("live_camera")
        if live is not None and live["name"] != name:
            raise ValueError("a live-camera hold uses one camera: it runs %r, this point "
                             "asks for %r. End the hold first." % (live["name"], name))
        if live is None:
            with _timed(calls, "camera.livestart"):
                det.livestart()

            def stop(det=det, name=name):
                try:
                    det.livestop()
                except Exception as exc:
                    print("[ERROR] livestop() failed for the live %r: %s: %s -- the camera "
                          "may still be running" % (name, type(exc).__name__, exc))

            hold["stack"].callback(stop)
            live = hold["live_camera"] = {"name": name, "key": None}
        if live["key"] != key:
            if binning is not None:
                with _timed(calls, "camera.binning"):
                    self._set_binning_or_refuse(det, name, int(binning))
            if image_size is not None:
                with _timed(calls, "camera.set_imaging_area"):
                    det.set_imaging_area(Width=int(image_size), Height=int(image_size))
            requested_us = float(exposure_s) * 1e6
            with _timed(calls, "camera.set_exposure"):
                det.set_exposuretime_value(requested_us)
            with _timed(calls, "camera.get_settings"):
                settings = det.get_detectorsetting() or {}
            actual_us = self._exposure_readback_us(settings, name)
            live.update(key=key, settings=settings, actual_us=actual_us,
                        output=settings.get("OutputImageInformation") or {})
        for _ in range(int(hold.get("discard_frames", 0))):
            with _timed(calls, "camera.discard"):
                det.snapshot_rawdata()
        with _timed(calls, "camera.snapshot"):
            raw = det.snapshot_rawdata()
        settings, output = live["settings"], live["output"]
        width, height, source = self._camera_frame_geometry(raw, settings)
        with _timed(calls, "camera.decode"):
            image = self._decode_camera_frame(raw, width, height)
        return image, settings, live["actual_us"], {**output, "frame_geometry_source": source}

    #: How long a frame may fail to appear in SightX's cache before the scan is
    #: ended, on top of ten exposures. The longest wait in 6003 frames was 0.15 s
    #: (F200, 2026-12-16); the snapshot route's stall, which this must not
    #: imitate, is 30 s.
    CAMERA_CACHE_WAIT_S = 3.0

    #: Pause between two looks at the cache. One look transfers the whole frame
    #: (~30 ms at 1024x1024), so this only keeps the loop from spinning.
    CAMERA_CACHE_POLL_S = 0.005

    def _read_cached_camera_frame(self, hold, exposure_s, image_size=None, binning=None,
                                  calls=None):
        """A frame from SightX's raw live image cache (2026-12-16, opt-in).

        **Why:** ``snapshot_rawdata()`` takes four exposures and stalls for 30 s
        about once in 200 calls; the cache gives every frame the camera takes
        and did not stall in 6003 (F200, standalone test, no MDP held).
        **Run with the MDP held on 2026-12-17:** at 51.7 ms, 0.45 s/pt and no
        stall in 64 points. At 17.2 and 103.4 ms the frames had 0.32x and 6.2x
        a snapshot's counts (cause unknown); the client's counts check refused
        the cache, as designed.

        The cache holds the *latest* frame, with no number or timestamp, so a
        frame is new when its bytes differ from the one before. At each point
        the frame cached on arrival is only a reference; ``discard_frames`` new
        ones are then thrown away and the next is kept. The first new frame
        may have begun before the request, the second cannot have, which is
        why ``mdp_hold_begin`` refuses 0.

        Camera started and cache switched on at the hold's first point; both
        undone when the hold is released, on every path.
        """
        state = hold["cache_camera"]
        module, name = state["module"], state["name"]
        if state["det"] is None:
            with _timed(calls, "camera.open_handle"):
                det = module.Detector(name)

            # Registered before each call, not after: one that started the
            # camera and then raised must be undone too.
            def stop(det=det):
                try:
                    det.livestop()
                except Exception as exc:
                    print("[ERROR] livestop() failed for SightX %r: %s: %s -- the camera "
                          "may still be running" % (name, type(exc).__name__, exc))

            def cache_off(module=module):
                try:
                    module.stop_accumulate_image_cache()
                except Exception as exc:
                    print("[ERROR] switching SightX's image cache off failed: %s: %s"
                          % (type(exc).__name__, exc))

            hold["stack"].callback(stop)
            with _timed(calls, "camera.livestart"):
                self._require_ok(det.livestart(), "SightX livestart() for %r" % (name,))
            hold["stack"].callback(cache_off)
            with _timed(calls, "camera.cache_on"):
                self._require_ok(module.start_accumulate_image_cache(),
                                 "start_accumulate_image_cache()")
            state["det"] = det
        det = state["det"]
        skip = int(hold["discard_frames"])
        key = (float(exposure_s), image_size, binning)
        if state["key"] != key:
            if binning is not None:
                with _timed(calls, "camera.binning"):
                    self._set_binning_or_refuse(det, name, int(binning))
            if image_size is not None:
                with _timed(calls, "camera.set_imaging_area"):
                    self._require_ok(
                        det.set_imaging_area(Width=int(image_size), Height=int(image_size)),
                        "set_imaging_area(%d) for %r" % (int(image_size), name))
            with _timed(calls, "camera.set_exposure"):
                det.set_exposuretime_value(float(exposure_s) * 1e6)
            with _timed(calls, "camera.get_settings"):
                settings = det.get_detectorsetting() or {}
            state.update(key=key, settings=settings,
                         actual_us=self._exposure_readback_us(settings, name),
                         output=settings.get("OutputImageInformation") or {})
            # Frames taken with the old settings may still be on their way.
            skip += 2
        limit = self.CAMERA_CACHE_WAIT_S + 10.0 * float(state["actual_us"]) / 1e6
        with _timed(calls, "camera.cache_wait"):
            last = self._cached_bytes(det, name, limit)
            for _ in range(skip + 1):
                last = self._next_cached_frame(det, name, last, limit)
        settings = state["settings"]
        width, height, source = self._camera_frame_geometry(last, settings)
        with _timed(calls, "camera.decode"):
            image = self._decode_camera_frame(last, width, height)
        return image, settings, state["actual_us"], {
            **state["output"], "frame_geometry_source": source}

    def _cached_bytes(self, det, name, limit_s):
        """The frame in the cache now; waits for a first one, up to ``limit_s``."""
        return self._next_cached_frame(det, name, None, limit_s)

    def _next_cached_frame(self, det, name, last, limit_s):
        """The first cached frame whose bytes are not ``last``'s, or raise."""
        import time as _time

        deadline = _time.monotonic() + limit_s
        while True:
            raw = det.get_image_cache()
            good = isinstance(raw, (bytes, bytearray, memoryview)) and len(raw) > 0
            if good and (last is None or raw != last):
                return raw
            if _time.monotonic() > deadline:
                raise RuntimeError(
                    "no new frame from SightX's live image of %r in %.1f s%s. Is SightX "
                    "still open, with its live image running? The scan stops here; the "
                    "patterns already taken are kept."
                    % (name, limit_s, "" if good else " (it answered %r)" % (raw,)))
            _time.sleep(self.CAMERA_CACHE_POLL_S)

    def _check_held_dwell(self, hold, settings, dwell_us):
        """With ``setup_once``: is the MDP dwell still the one set at the start?

        A mismatch -- or a read-back in some other unit, which looks the same --
        switches the per-point setters back on for the rest of the hold, said
        once. Never raises: the dwell only sets how long the signal samples
        are, not where the beam is.
        """
        value = (settings or {}).get("ExposureTimeValue")
        if value is None:
            return
        try:
            read_us = float(value)
        except (TypeError, ValueError):
            read_us = None
        if read_us is not None and abs(read_us - float(dwell_us)) <= 0.01 * float(dwell_us):
            return
        hold["setup_once"] = False
        hold["setup_dwell_us"] = None
        print("[WARN] held MDP: dwell reads %r, %r us was set; dwell and scan mode are "
              "set at every point for the rest of this hold" % (value, dwell_us))

    # --- a held MDP session (one session across the points of a scan) -------

    #: Release a hold nobody has used for this long. The client's lease is
    #: renewed by every point; a client that died stops renewing it.
    MDP_HOLD_LEASE_S = 30.0

    #: The longest ``point_settle_s`` a hold accepts. The option exists to
    #: shorten the 0.5 s settle; a value this long is a typo, not a choice.
    MDP_POINT_SETTLE_MAX_S = 2.0

    def mdp_hold_begin(self, lease_s=None, point_settle_s=None, setup_once=False,
                       cache_reads=False, camera_live=False, discard_frames=1,
                       lut_offset_stepping=False, camera_cache=False,
                       snapshot_camera="detectorext"):
        """Open ONE MDP session for the points that follow, with a lease.

        ``point_settle_s`` and ``setup_once`` speed up each held point (see
        ``_lut_point``); both default to the 2026-11-22 behaviour. The reply
        echoes them, so a client can tell this server applied them -- an older
        one ignores the message fields and its reply lacks them.

        2026-11-20: a session opened and released per point cost ~2.4 s of a
        3.2 s point. Held, each point does only the LUT, the scan and the
        frame. **Released on every path**: ``mdp_hold_end``; the lease
        expiring while the server is idle (checked by the serve loop, on this
        thread -- no second thread touches PyJEM); any other instruction
        arriving (``_dispatch`` ends the hold first, so a TEM-side
        acquisition never meets an enabled MDP); lock release; shutdown.

        ``lut_offset_stepping`` (2026-12-14, opt-in, run on the F200 2026-12-15):
        see ``_begin_lut_offset_stepping``.

        ``camera_cache`` (2026-12-16, opt-in, run with the MDP held 2026-12-17):
        with ``camera_live``, frames come from SightX's live image cache, see
        ``_read_cached_camera_frame``. Refused before the session opens when
        SightX cannot provide it; never swapped for the snapshot route here.

        ``snapshot_camera`` (2026-12-22): the per-point camera, used when the
        camera is not live across the hold. ``"detectorext"`` (the default, as
        before) is ``TVCAM_B.snapshot_rawdata()``, which stalls for 30 s about
        once in 70 points on the F200. ``"sightx"`` is the same sensor through
        SightX's own ``snapshot_rawdata()`` (12-17 arm D: stalls of 5.2 s at
        about the same rate). Both start the camera after the beam is on the
        point, so no frame can belong to another point. Refused before the
        session opens when SightX cannot provide it; never swapped here.
        """
        import contextlib as _contextlib
        import time as _time

        self.mdp_hold_end(reason="a new hold replaces it")
        lease = float(lease_s if lease_s is not None else self.MDP_HOLD_LEASE_S)
        if lease <= 0:
            raise ValueError("lease_s must be positive")
        settle = None if point_settle_s is None else float(point_settle_s)
        if settle is not None and not (0.0 <= settle <= self.MDP_POINT_SETTLE_MAX_S):
            raise ValueError("point_settle_s must be between 0 and %g s, got %r"
                             % (self.MDP_POINT_SETTLE_MAX_S, point_settle_s))
        discard = int(discard_frames)
        if camera_live and not (0 <= discard <= self.MDP_DISCARD_FRAMES_MAX):
            raise ValueError("discard_frames must be between 0 and %d, got %r"
                             % (self.MDP_DISCARD_FRAMES_MAX, discard_frames))
        if snapshot_camera not in self.SNAPSHOT_CAMERAS:
            raise ValueError("snapshot_camera must be one of %s, got %r"
                             % (", ".join(self.SNAPSHOT_CAMERAS), snapshot_camera))
        snapshot_sightx = None
        if snapshot_camera == "sightx" and not camera_live:
            module, sightx_name = self._sightx_for_cache()
            snapshot_sightx = {"module": module, "name": sightx_name, "det": None}
        cache_camera = None
        if camera_cache:
            if not camera_live:
                raise ValueError("camera_cache needs camera_live: the cache is of the live image")
            if discard < 1:
                raise ValueError("camera_cache needs discard_frames of at least 1: the first new "
                                 "frame may have begun before the beam was in place")
            module, sightx_name = self._sightx_for_cache()
            cache_camera = {"module": module, "name": sightx_name, "det": None, "key": None}
        stack = _contextlib.ExitStack()
        t = _time.perf_counter()
        try:
            stack.enter_context(self._beam_unblanked())
            det = stack.enter_context(self._mdp_session())
        except Exception:
            stack.close()
            raise
        opened_s = _time.perf_counter() - t
        self._mdp_hold = {"stack": stack, "det": det, "lease_s": lease,
                          "deadline": _time.monotonic() + lease, "points": 0,
                          "opened_at": _time.time(), "point_settle_s": settle,
                          "setup_once": bool(setup_once), "setup_dwell_us": None,
                          "last_setup": None, "cache_reads": bool(cache_reads),
                          "camera_live": bool(camera_live),
                          "camera_cache": bool(camera_cache), "cache_camera": cache_camera,
                          "snapshot_sightx": snapshot_sightx,
                          "discard_frames": discard if camera_live else 0,
                          "lut_offset": None}
        offset_reply = (self._begin_lut_offset_stepping(self._mdp_hold, stack)
                        if lut_offset_stepping else
                        {"lut_offset_stepping": False, "lut_offset_refused": None,
                         "lut_offset_original": None})
        applied_settle = self._MDP_SCAN_SETTLE_S if settle is None else settle
        print("[INFO] MDP held (lease %.0f s; opened in %.2f s; point settle %.2f s; "
              "dwell/scan mode %s)" % (lease, opened_s, applied_settle,
                                       "set once" if setup_once else "set every point"))
        if cache_reads or camera_live:
            print("[INFO]   reads %s; camera %s" % (
                "cached (refreshed every %d points)" % self.MDP_CACHE_REFRESH_POINTS
                if cache_reads else "every point",
                "%s across the hold, %d frame(s) discarded per point"
                % ("SightX live cache" if camera_cache else "live", discard)
                if camera_live else "started per point"))
        return {"held": True, "lease_s": lease, "session_open_s": opened_s,
                "point_settle_s": applied_settle, "setup_once": bool(setup_once),
                "cache_reads": bool(cache_reads),
                "cache_refresh_points": self.MDP_CACHE_REFRESH_POINTS,
                "camera_live": bool(camera_live),
                "discard_frames": discard if camera_live else 0,
                "camera_cache": bool(camera_cache),
                "sightx_camera_name": (cache_camera or snapshot_sightx or {}).get("name"),
                "snapshot_camera": None if camera_live else snapshot_camera,
                **offset_reply}

    #: How far the LUT offset read back may sit from the one set, in the
    #: normalised [-1, 1] field: 0.05 % of it, below a pixel of any grid up to
    #: 1000 points a side. A read-back in other units fails this at once.
    MDP_LUT_OFFSET_TOL = 1e-3

    @staticmethod
    def _parse_lut_offset(setting):
        """``(x, y)`` from a ``get_LUTscansetting`` reply, or None.

        PyJEM documents ``LUTOffset`` as a key and nothing more, so the shapes
        a pair is likely to take are read; anything else is None, never a guess.
        """
        if not isinstance(setting, dict):
            return None
        value = setting.get("LUTOffset")
        if value is None and isinstance(setting.get("LUTScanSetting"), dict):
            value = setting["LUTScanSetting"].get("LUTOffset")
        try:
            if isinstance(value, dict):
                keys = ("X", "Y") if "X" in value else ("x", "y")
                return float(value[keys[0]]), float(value[keys[1]])
            if isinstance(value, (list, tuple)) and len(value) == 2:
                return float(value[0]), float(value[1])
        except (KeyError, TypeError, ValueError):
            return None
        return None

    def _begin_lut_offset_stepping(self, hold, stack):
        """Move the beam per point with ``set_LUT_offset``, not a new table.

        2026-11-30: loading each point's table (``set_LUTscansetting``) is
        ~300 ms of a ~0.8 s point. PyJEM documents ``set_LUT_offset(x, y)``,
        "an offset to LUTScan image positions (e.g. for drift correction)":
        with it, the one-point table is loaded at the centre once and each
        point is an offset. On the F200 (2026-12-15) the offset is in the
        table's normalised units and sign, and setting it takes ~23 ms.

        **Refused, not guessed:** without an ``LUTOffset`` in the controller's
        read-back a point could not be checked, so the hold keeps loading a
        table per point and says why. When applied, the offset found here is
        put back on every exit path of the hold (the hold's exit stack), so a
        later survey or EDS map is not shifted.
        """
        refused = {"lut_offset_stepping": False, "lut_offset_original": None}
        ext = self._detectorext()
        try:
            original = self._parse_lut_offset(ext.get_LUTscansetting() or {})
        except Exception as exc:
            original = None
            why = "the LUT settings could not be read (%s: %s)" % (type(exc).__name__, exc)
        else:
            why = ("the controller's LUT read-back has no LUTOffset, so a point's offset "
                   "could not be checked")
        if original is None or not hasattr(ext, "set_LUT_offset"):
            if original is not None:
                why = "this PyJEM has no set_LUT_offset"
            print("[WARN] LUT offset stepping refused: %s; a table is loaded per point" % why)
            return {**refused, "lut_offset_refused": why}

        def restore(ext=ext, original=original):
            try:
                self._require_ok(ext.set_LUT_offset(*original),
                                 "set_LUT_offset(%r, %r)" % original)
            except Exception as exc:
                print("[ERROR] restoring the LUT offset to %r failed: %s: %s -- MDP scans "
                      "may be shifted until it is reset" % (original, type(exc).__name__, exc))

        stack.callback(restore)
        hold["lut_offset"] = {"original": original, "table_samples": None}
        print("[INFO]   beam stepped by LUT offset (table loaded once; offset %r restored "
              "at the end)" % (original,))
        return {"lut_offset_stepping": True, "lut_offset_refused": None,
                "lut_offset_original": list(original)}

    def mdp_hold_end(self, reason="closed by the client"):
        """Release the held MDP session, if there is one. Never raises."""
        import time as _time

        hold, self._mdp_hold = getattr(self, "_mdp_hold", None), None
        if hold is None:
            return {"held": False}
        t = _time.perf_counter()
        try:
            hold["stack"].close()
        except Exception as exc:
            print("[ERROR] releasing the held MDP failed: %s: %s -- run release_mdp "
                  "or restart the server" % (type(exc).__name__, exc))
        closed_s = _time.perf_counter() - t
        print("[INFO] MDP hold released (%s) after %d point(s)" % (reason, hold["points"]))
        return {"held": False, "released": True, "points": hold["points"],
                "reason": reason, "session_close_s": closed_s}

    def expire_mdp_hold(self, now=None):
        """Release a hold whose lease ran out. Called by the serve loop when idle."""
        import time as _time

        hold = getattr(self, "_mdp_hold", None)
        if hold is not None and (now if now is not None else _time.monotonic()) > hold["deadline"]:
            print("[WARN] the MDP hold's lease expired (client gone?); releasing")
            return self.mdp_hold_end(reason="lease expired")
        return None

    def _lut_readback(self, ext):
        """``(Position, LUTOffset)`` from one ``get_LUTscansetting``; None each if unread."""
        try:
            setting = ext.get_LUTscansetting() or {}
        except Exception as exc:
            print("[WARN] could not read the LUT position: %s: %s"
                  % (type(exc).__name__, exc))
            return None, None
        inner = setting.get("LUTScanSetting", setting)
        try:
            position = inner.get("Position")
            position = None if position is None else [[float(v) for v in p] for p in position]
        except Exception:
            position = None
        return position, self._parse_lut_offset(setting)

    def _check_lut_offset(self, asked, read):
        """Raise ``LutOffsetMismatch`` unless the offset read back is the one set."""
        if read is None:
            raise LutOffsetMismatch("the LUT offset could not be read back after setting "
                                    "(%.4f, %.4f)" % asked)
        if max(abs(a - r) for a, r in zip(asked, read)) > self.MDP_LUT_OFFSET_TOL:
            raise LutOffsetMismatch("the LUT offset reads (%.4f, %.4f) after (%.4f, %.4f) "
                                    "was set -- other units, or the call did not take"
                                    % (read[0], read[1], asked[0], asked[1]))

    def _mdp_lut_scan(self, det, table, dwell_us):
        """Run one pass of ``table`` and return a value per entry.

        Shared by the raster and the point probe: the only difference between
        imaging and sampling is which table is sent, which is the property that
        makes the lookup table worth using for both.
        """
        from ..lutscan import lut_scan_settings

        self._require_ok(
            det.set_exposuretime_value(float(dwell_us)),
            "set_exposuretime_value(%r)" % (dwell_us,),
        )
        ext = self._detectorext()
        self._require_ok(
            ext.set_LUTscansetting(lut_scan_settings(table)),
            "set_LUTscansetting(%d points)" % (len(table),),
        )
        self._require_ok(det.set_scanmode(4), "set_scanmode(4)")  # 4 = free/LUT

        det.livestart()
        try:
            self._wait_for_mdp_scan(det, len(table), dwell_us)
            raw = det.get_selectdata(0, len(table) - 1)
        finally:
            try:
                det.livestop()
            except Exception as exc:
                print("[WARN] livestop after the LUT scan failed: %s: %s"
                      % (type(exc).__name__, exc))

        return self._decode_mdp_samples(raw, len(table), det)

    def _mdp_raster(self, det, rows, cols, dwell_us):
        """A HAADF through the MDP coils, by lookup table.

        **Not ``snapshot_rawdata``.** That is the TEM-side one-shot, and under
        the MDP it returned a single line: a 512x512 imaging area whose
        ``OutputImageInformation.ImageSize`` came back ``{Width: 200, Height:
        1}``, which is what the operator saw in FEMTUS as "about two lines".
        The imaging area was applied correctly; the readout was the wrong one.

        The MDP's own readout is ``get_selectdata(start, end)`` — documented
        "MDP only" — and it pairs with a lookup table and ``livestart``, which
        is what the vendor's own MDP example does. An earlier version of this
        function reasoned that a plain raster does not need a table; that was
        wrong, because the table is not there to describe the raster, it is
        what makes the positions readable back one-for-one.
        """
        from ..lutscan import lut_scan_settings, raster_lut, reconstruct

        table = raster_lut(rows, cols)

        # A HAADF at zero gain is black, and the MDP keeps its own gain and
        # offset: the instrument reported GainIndex 0 and OffsetIndex 0 on the
        # MDP side while the TEM detector was running at 49168 of 65535.
        # Reported rather than set — what the right value is depends on the
        # specimen and the operator's eye, and picking one here would be nimbus
        # deciding how an image should look.
        try:
            current = det.get_detectorsetting() or {}
            gain, offset = current.get("GainIndex"), current.get("OffsetIndex")
            print("[INFO] MDP detector gain=%r offset=%r" % (gain, offset))
            if not gain:
                print(
                    "[WARN] the MDP detector gain is %r. A HAADF acquired at "
                    "zero gain is black regardless of what the beam is doing — "
                    "set it in TEM Center or pass gain_index." % (gain,)
                )
        except Exception as exc:
            print("[WARN] could not read the MDP detector gain: %s" % (exc,))

        self._require_ok(
            det.set_exposuretime_value(float(dwell_us)),
            "set_exposuretime_value(%r)" % (dwell_us,),
        )
        self._require_ok(
            det.set_imaging_area(Width=cols, Height=rows),
            "set_imaging_area(%d, %d)" % (cols, rows),
        )
        ext = self._detectorext()
        self._require_ok(
            ext.set_LUTscansetting(lut_scan_settings(table)),
            "set_LUTscansetting(%d points)" % (len(table),),
        )
        self._require_ok(det.set_scanmode(4), "set_scanmode(4)")  # 4 = free/LUT

        det.livestart()
        try:
            self._wait_for_mdp_scan(det, len(table), dwell_us)
            raw = det.get_selectdata(0, len(table) - 1)
        finally:
            try:
                det.livestop()
            except Exception as exc:
                print("[WARN] livestop after the MDP raster failed: %s: %s"
                      % (type(exc).__name__, exc))

        values = self._decode_mdp_samples(raw, len(table), det)
        image = reconstruct(values, rows, cols)

        # Read after the area is set, and from the MDP's own detector:
        # PixelsPerMeter is reported alongside the ImageSize it describes, and
        # the two controllers raster at different sizes.
        # THE MDP REPORTS PixelsPerMeter PER FIELD, NOT PER RASTER PIXEL.
        #
        # Measured 2026-08-24 by acquiring one field through both controllers.
        # They showed the same field; the scale bars differed by exactly the
        # raster width:
        #
        #     TEM  512 px, mag 30000  ->  ppm    2560,  1.302e-08 m/px
        #     MDP  512 px, mag 30000  ->  ppm 1310720,  2.543e-11 m/px
        #     1310720 / 2560 = 512 = N
        #
        # So the MDP's value has to be multiplied by the number of samples
        # across the field. That is a reason rather than a fudge: it makes the
        # field of view independent of how finely it is sampled, which is what
        # a field of view has to be.
        #
        # Cross-checked against an independent earlier reading — N=128,
        # mag=300000, ppm=81920 — which yields a 0.667 um field, exactly the
        # TEM's field at that magnification. Two (N, mag) pairs, both landing
        # on the calibration that reproduces FEMTUS's own numbers.
        pixel_size = self._pixel_size_m(
            (rows, cols), det=det, samples_per_field=cols
        )
        if pixel_size:
            print(
                "[INFO] MDP raster: %.4g m/px over %d samples = %.4g m field"
                % (pixel_size, cols, pixel_size * cols)
            )
        return image, pixel_size

    def _wait_for_mdp_scan(self, det, points, dwell_us, settle_s=None, calls=None):
        """Wait one pass of the lookup table, then let the caller read.

        Returns ``(settings, wait_s)``: the detector settings read for the
        estimate (a held point compares its dwell against them, for free) and
        the time slept. ``settle_s`` replaces ``_MDP_SCAN_SETTLE_S`` -- a held
        point's option (2026-11-26); the pass estimate and margin still apply.

        **There is no completion signal, and LiveStatus is not one.**
        ``livestart()`` begins *continuous* live imaging — the table is rastered
        over and over — so LiveStatus reports "LiveStarted" until something
        stops it. An earlier version here polled for "LiveStopped" and waited
        for a state that could not arrive; the vendor's own MDP example says
        what to do instead, in as many words: "grab the data after the scan has
        been done (maybe you have to use time.sleep())".

        The duration is not guessed. Two independent figures agree on the F200:

            262144 points x 30 us          = 7.86 s
            ScanFrameTime.FrameTime50Hz    = 7864.85 ms = 7.86 s

        so ScanFrameTime is in milliseconds and describes one pass of the table.
        Taking the larger of the two covers a dwell the instrument has not
        applied yet, and the margin covers the start of the raster.

        Polling was also the wrong shape for another reason: it asked
        get_detectorsetting every 50 ms for the whole scan, which is several
        hundred calls into a service that is busy driving the beam.
        """
        import time

        with _timed(calls, "mdp.get_settings"):
            settings = det.get_detectorsetting() or {}
        frame = settings.get("ScanFrameTime") or {}
        by_frame_time = float(frame.get("FrameTime50Hz") or 0.0) / 1000.0
        by_points = points * float(dwell_us) / 1e6
        expected_s = max(by_frame_time, by_points)

        if expected_s <= 0:
            raise RuntimeError(
                "cannot tell how long the MDP raster will take: %d points at "
                "%r us and ScanFrameTime=%r. Refusing rather than reading at an "
                "arbitrary moment, which would return part of the field as if "
                "it were the whole of it." % (points, dwell_us, frame)
            )

        settle = self._MDP_SCAN_SETTLE_S if settle_s is None else float(settle_s)
        wait_s = expected_s * self._MDP_SCAN_MARGIN + settle
        print(
            "[INFO] MDP raster: %d points, expecting %.2fs "
            "(frame time %.2fs, points x dwell %.2fs); waiting %.2fs"
            % (points, expected_s, by_frame_time, by_points, wait_s)
        )
        with _timed(calls, "mdp.wait_sleep"):
            time.sleep(wait_s)
        return settings, wait_s

    #: Fraction over the expected pass to allow before reading. The raster does
    #: not start the instant livestart returns.
    _MDP_SCAN_MARGIN = 1.25
    _MDP_SCAN_SETTLE_S = 0.5

    def _decode_mdp_samples(self, raw, expected, det):
        """``get_selectdata`` bytes -> one value per lookup-table point."""
        import numpy as np

        if isinstance(raw, dict):
            raise RuntimeError(
                "MDP get_selectdata returned a status instead of data: %r" % (raw,)
            )
        if not isinstance(raw, (bytes, bytearray, memoryview)):
            raise RuntimeError(
                "MDP get_selectdata returned %s, expected bytes: %.200r"
                % (type(raw).__name__, raw)
            )

        samples = np.frombuffer(raw, dtype=JEOLControl._STEM_DTYPE)
        if samples.size != expected:
            settings = det.get_detectorsetting() or {}
            info = settings.get("OutputImageInformation") or {}
            raise RuntimeError(
                "MDP returned %d samples for a %d-point lookup table. "
                "LiveStatus=%r, ImagingArea=%r, ImageSize=%r, DataBits=%r"
                % (
                    samples.size, expected,
                    settings.get("LiveStatus"),
                    settings.get("ImagingArea"),
                    info.get("ImageSize"),
                    info.get("DataBits"),
                )
            )
        return samples

    def _decode_mdp_frame(self, det, raw, cols, rows, settings):
        """Bytes from an MDP raster -> a 2-D array, or a useful refusal.

        Kept apart from ``_decode_frame`` because the failure it has to explain
        is different. On the TEM side a wrong length means the detector was not
        active; here it means the MDP rastered something other than what was
        asked for, or the read happened before the scan finished — and which of
        those it was is worth saying, because they have different fixes.
        """
        import numpy as np

        if isinstance(raw, dict):
            raise RuntimeError(
                "MDP returned a status instead of image data: %r"
                % (raw.get("status", raw),)
            )
        if not isinstance(raw, (bytes, bytearray, memoryview)):
            raise RuntimeError(
                "MDP snapshot_rawdata returned %s, expected bytes: %r"
                % (type(raw).__name__, raw)
            )

        samples = np.frombuffer(raw, dtype=JEOLControl._STEM_DTYPE)
        expected = rows * cols
        if samples.size == expected:
            return samples.reshape((cols, rows))

        # Everything known about the mismatch, in one place. The alternative is
        # another round trip to the instrument to find out which of these it
        # was, and those have been expensive.
        info = settings.get("OutputImageInformation") or {}
        raise RuntimeError(
            "MDP raster returned %d samples (%d bytes) for a %dx%d imaging "
            "area, which needs %d. LiveStatus=%r, scanMode=%r, MdpEnable=%r, "
            "ImagingArea=%r, OutputImageInformation.ImageSize=%r, "
            "DataBits=%r. Either the scan had not finished when the buffer was "
            "read, or the MDP rastered a different area than it reports."
            % (
                samples.size,
                len(bytes(raw)),
                cols,
                rows,
                expected,
                settings.get("LiveStatus"),
                settings.get("scanMode"),
                settings.get("MdpEnable"),
                settings.get("ImagingArea"),
                info.get("ImageSize"),
                info.get("DataBits"),
            )
        )

    def _femtus_acquire(self, femtus, eds, *, region, dwell_s, detectors, label,
                        collection_mode="Sweep", sweep_count=1,
                        dwell_time_raw=None, want_descriptor=False,
                        points_per_sweep=1, timeout_s=None,
                        dwell_per_point_s_actual=None):
        """Start a FEMTUS acquisition over ``region`` and return its data.

        ``collection_mode`` is FEMTUS's own ``Mode``, passed through. "Sweep"
        and "Endless" have both been seen on this instrument; anything else is
        sent verbatim rather than refused here, because rejecting a mode the
        vendor supports and this file has not heard of would be nimbus
        inventing a limit. A mode FEMTUS will not take comes back as a 400
        carrying the payload, which beats a guess.

        **Which mode to use is the caller's decision.** A point spectrum wants a
        total duration; a map wants a per-pixel dwell repeated across a field.
        No default is right for both, and choosing one silently is how a map
        ends up with a point's timing.
        """
        # A requested total is split into a per-point dwell and a sweep count.
        # Sending the whole total as DwellTime asks for a single point dwell of
        # several seconds, which the hardware will not do - it returned zero
        # counts for 5000000 us having returned 8 for 5000.
        if dwell_time_raw is not None:
            dwell_time = int(dwell_time_raw)
            sweeps = int(sweep_count)
        else:
            # A requested time is a WALL-CLOCK budget, converted through the
            # measured cost of a sweep. It is not a live time and it is not a
            # dwell: a sweep costs about 0.45 s regardless of a 5 ms dwell, so
            # dividing the request by the dwell asked for a thousand sweeps and
            # six minutes when five seconds was meant.
            dwell_time = int(self._EDS_DWELL_PER_POINT_RAW)
            points = max(int(points_per_sweep), 1)
            if points == 1 and int(sweep_count) <= 1:
                # A DURATION IS SENT AS A DURATION. No estimate involved.
                #
                # Only when no sweep count was asked for. A caller who names
                # one is saying how the acquisition should be composed, and
                # that has been a floor since it was added — overriding it
                # with a duration would answer a different question.
                #
                # FEMTUS has a time-limited mode, established on the
                # instrument 2026-08-26: Mode="Time" is a member, it
                # self-terminates, and Count is SECONDS — three requests of
                # 2, 5 and 10 ran for 16.38, 19.34 and 24.27 s, a slope of
                # 0.986 s per unit on a fixed 14.4 s of setup.
                #
                # Everything below this used to divide the budget by an
                # estimate of what one sweep costs. That estimate was wrong by
                # up to two orders of magnitude on this instrument alone —
                # seeded at 2.0 s and 0.65 s and 0.15 s against a measured
                # 0.027 s — and a 30 s request collected for 3.4 s. Asking the
                # instrument to keep time removes the estimate rather than
                # improving it, and does so on any machine that has this mode.
                collection_mode = "Time"
                sweeps = max(int(round(float(dwell_s))), 1)
                print(
                    "[INFO] eds %s: %.1fs budget -> Mode='Time' Count=%d "
                    "(seconds, measured). The instrument keeps the time; "
                    "nothing here estimates what a sweep costs."
                    % (label, float(dwell_s), sweeps)
                )
            else:
                # A MAP still goes by sweeps. Whether Time means a total across
                # the grid or a duration at every pixel is untested, and the
                # difference is 256x — so the mode that is understood is used
                # until the other one has been measured too.
                dwell_s_per_point = dwell_time / self._EDS_DWELL_PER_SECOND
                cost_per_sweep = points * (
                    self._seconds_per_point() + dwell_s_per_point
                )
                if self._observed_seconds_per_point is None:
                    print(
                        "[WARN] eds %s: this instrument has not been timed in "
                        "this geometry, so %d sweeps is a GUESS and may collect "
                        "less than the %.1fs asked for. Pass an explicit sweep "
                        "count for a deterministic map."
                        % (label, max(int(round(float(dwell_s) / cost_per_sweep)), 1),
                           float(dwell_s))
                    )
                sweeps = max(
                    int(sweep_count),
                    int(round(float(dwell_s) / cost_per_sweep)),
                    1,
                )
                # No count prediction. Counts per sweep depend on the
                # specimen and the beam, not the instrument — the 6.3 this
                # used to quote came from Au on carbon, and printing it for
                # any other sample would be inventing an expectation.
                print(
                    "[INFO] eds %s: %.1fs budget -> %d sweeps x %d over %d "
                    "point(s) (at up to %.2fs per sweep)"
                    % (label, float(dwell_s), sweeps, dwell_time,
                       points, cost_per_sweep)
                )

        if dwell_time > self._EDS_DWELL_CEILING:
            # WARNED HERE, REFUSED AT THE SECONDS BOUNDARY.
            #
            # ``dwell_time_raw`` exists so an operator can drive the instrument
            # past what is known about it, and one instrument's ceiling must
            # not become every instrument's limit — the F200's 90 ms need not
            # bind an ARM200F. So a verbatim value is sent verbatim.
            #
            # The refusal lives where a dwell arrives in *seconds*, which is
            # the ordinary path: see acquire_eds_map. That is where an
            # over-range value would otherwise be taken silently and collect
            # nothing at all.
            print(
                "[WARN] DwellTime %d is above the %d ms ceiling this "
                "instrument's GUI enforces, and over-range values are taken "
                "and then collect nothing: 5000 reached 0 of 64 map pixels "
                "twice. Sending it because it was given verbatim. Expect an "
                "empty spectrum."
                % (dwell_time, self._EDS_DWELL_CEILING)
            )
        payload = {
            "Detectors": list(detectors),
            "Region": region,
            "Conditions": {
                "CollectionMode": {
                    "Mode": collection_mode,
                    "Count": int(sweeps),
                },
                "DwellTime": dwell_time,
                "IsPlayback": False,
                "PixelResolution": 1,
            },
            "DriftCorrection": {"Type": "None", "Interval": 1,
                                "CorrectionRegion": None},
        }

        # Cleared here, so a calibration can only ever describe THIS
        # acquisition. Carried over from a previous one it would be
        # plausible, wrong, and undetectable downstream.
        self._last_energy_calibration = None
        try:
            started = femtus.acquisition.start(payload)
        except Exception as exc:
            # The payload, in the failure. FEMTUS answers a bad request with a
            # 400 and a one-line Except that does not say what it objected to,
            # and each round trip to find out costs a walk to the instrument.
            raise RuntimeError(
                "FEMTUS refused Scan/Start for the %s acquisition (%s: %s). "
                "Sent: %r. EDS detector status before the attempt: %r — if "
                "FEMTUS says the detector is not ready, insert it from the "
                "vendor software; EDS insertion is on the no-touch list and "
                "this will not do it."
                % (label, type(exc).__name__, exc, payload,
                   getattr(self, "_eds_detector_status", "not read"))
            ) from exc

        acquisition_id = (started or {}).get("AcquisitionID")
        if not acquisition_id:
            raise RuntimeError(
                "FEMTUS did not return an AcquisitionID from Scan/Start: %r. "
                "Nothing was acquired." % (started,)
            )

        # NOT a read-back of what was just sent. get_settings() reports the
        # conditions configured in the FEMTUS UI — the vendor documents it as
        # "you cannot retrieve the conditions unless they are configured in the
        # FEMTUS UI" — and it answered {'Settings': []} while an acquisition
        # started from here was running. So there is no way to confirm from the
        # API that FEMTUS honoured Mode or DwellTime as sent.
        #
        # Logged anyway, labelled for what it is: when the UI *has* conditions
        # configured, knowing they differ from ours is worth having.
        print("[INFO] eds %s: sent region=%r dwell_s=%r" % (label, region, dwell_s))
        try:
            configured = femtus.acquisition.get_settings()
            if (configured or {}).get("Settings"):
                print("[INFO] FEMTUS UI conditions (not ours): %r" % (configured,))
        except Exception as exc:  # never fail an acquisition over a log line
            print("[WARN] could not read the FEMTUS UI conditions: %s" % (exc,))

        ending = self._wait_for_eds(
            femtus, eds, dwell_s, sweeps=sweeps,
            points=max(int(points_per_sweep), 1),
            dwell_per_point_s=(
                dwell_per_point_s_actual
                if dwell_per_point_s_actual is not None
                else dwell_time / self._EDS_DWELL_PER_SECOND
            ),
            mode=collection_mode, timeout_s=timeout_s,
        )
        result = eds.acquisition.get_acquisition_result(acquisition_id)
        counts, descriptor = self._spectrum_from_result(
            femtus, result, want_cube=want_descriptor
        )
        dispersion_ev, offset_ev = self._last_energy_calibration or (None, None)
        if want_descriptor:
            return counts, ending, descriptor, dispersion_ev, offset_ev
        return counts, ending, dispersion_ev, offset_ev

    #: Starting guess at the wall-clock cost of one sweep, **as an upper
    #: bound rather than an estimate**.
    #:
    #: **NEVER used to decide how much to collect.** Only to size the limit
    #: after which a *stalled* acquisition is abandoned.
    #:
    #: That distinction is the whole point. This number was fitted to the F200
    #: three times in one session — 2.0, then 0.65, then 0.15 — each time to
    #: one instrument on one day, and each time it silently decided how many
    #: sweeps a time budget bought. A constant cannot do that job: the cost of
    #: a sweep is a property of the machine in front of you, so it is
    #: **measured** on it (see ``_calibrate_sweep_cost``) rather than assumed.
    #:
    #: As a stall limit it is deliberately generous, which is safe on any
    #: instrument: being too large only means waiting longer on an acquisition
    #: that has genuinely hung, while being too tight truncates a good one.
    #:
    #: This was 2.0, "deliberately several times larger than what was
    #: measured", on the reasoning that it only sized a stall limit where
    #: being generous costs nothing. **That stopped being true when the same
    #: number began sizing the sweep count.** There the asymmetry runs the
    #: other way: overstating what a sweep costs understates how many fit in a
    #: budget, and a 30 s point spectrum ran for 9.1 s because 2.0 s bought
    #: fourteen sweeps where the instrument had time for forty.
    #:
    #: One number cannot be conservative in two directions at once, so the
    #: safety factor is applied where a bound is wanted (``bound=True``,
    #: used by the wait) and not where an estimate is (the sweep count).
    _EDS_SECONDS_PER_SWEEP_SEED = 2.0

    #: Refined from this instrument as it runs. The seed is only ever used
    #: until a real acquisition has been timed, after which the machine speaks
    #: for itself — which is the only way this can be right on hardware nobody
    #: here has seen.
    _observed_seconds_per_sweep = None

    #: Per-point cost of a MAP, learned separately from the
    #: per-sweep startup of a point spectrum. See _note_sweep_cost.
    _observed_seconds_per_point = None

    #: Energy axis of the acquisition currently being read, as
    #: ``(dispersion_ev, offset_ev)``. Reset at the start of every
    #: acquisition; see _capture_energy_calibration.
    _last_energy_calibration = None

    def _seconds_per_sweep(self, bound=False):
        """Cost of one single-point sweep.

        ``bound=True`` allows for a slower sweep than any seen and is what a
        stall limit wants. The sweep *count* wants the estimate: inflating the
        cost there silently shortens the acquisition.
        """
        observed = self._observed_seconds_per_sweep
        value = (
            self._EDS_SECONDS_PER_SWEEP_SEED if observed is None else observed
        )
        return max(value * (2.0 if bound else 1.0), 0.05)

    def _note_sweep_cost(self, sweeps, wall_s, points=1):
        """Record what this instrument actually cost, per GEOMETRY.

        **A map sweep and a point sweep are not the same quantity, and mixing
        them starves the point spectrum.** Measured 2026-08-25 in one session:

            map    1 sweep of 256 points   9.2 s   -> 0.036 s per point
            point  2 sweeps of 1 point     3.1 s   -> 1.5 s per sweep

        The map's 9.2 s was recorded as "a sweep costs 9.2 s", the bound
        doubled to 18.4 s, and the next point spectrum divided its 30 s budget
        by that to get **2 sweeps** — 180 ms of dwell and 8 counts, from a
        request for thirty seconds.

        So a multi-point run teaches the per-point cost and a single-point run
        teaches the per-sweep startup, and neither is allowed to answer for the
        other. Both stay bounds rather than predictions.
        """
        if sweeps <= 0 or wall_s <= 0:
            return
        points = max(int(points), 1)
        if points > 1:
            per_point = wall_s / (sweeps * points)
            previous = self._observed_seconds_per_point
            self._observed_seconds_per_point = (
                per_point if previous is None else max(previous, per_point)
            )
            print(
                "[INFO] EDS: %.4fs per point this run (%d sweeps x %d points "
                "in %.1fs); using %.3fs per point from here"
                % (per_point, sweeps, points, wall_s,
                   self._seconds_per_point(bound=True))
            )
            return
        per_sweep = wall_s / sweeps
        previous = self._observed_seconds_per_sweep
        self._observed_seconds_per_sweep = (
            per_sweep if previous is None else max(previous, per_sweep)
        )
        print(
            "[INFO] EDS: %.3fs per sweep this run (%d single-point sweeps in "
            "%.1fs); using %.2fs as the bound from here"
            % (per_sweep, sweeps, wall_s, self._seconds_per_sweep(bound=True))
        )

    def _seconds_per_point(self, bound=False):
        """Per-pixel cost of a map, measured where possible.

        Same split as ``_seconds_per_sweep``: a bound for the stall limit, the
        estimate for the arithmetic that decides how much gets collected.
        """
        observed = self._observed_seconds_per_point
        value = (
            self._EDS_MAP_SECONDS_PER_POINT if observed is None else observed
        )
        return max(value * (2.0 if bound else 1.0), 0.005)

    #: Above this the F200's spectrometer stopped collecting: DwellTime 5000
    #: gave 6.3 counts per sweep, 50000 gave one count in ten sweeps. The
    #: ceiling is somewhere between and has not been narrowed.
    #:
    #: **A warning, never a limit.** It is one instrument's measurement and
    #: another may differ, so refusing on it would impose the F200's ceiling on
    #: hardware that does not share it. Saying what was seen here, and letting
    #: the operator proceed, is the honest use of a single data point.
    _EDS_DWELL_CEILING = 90

    def _wait_for_eds(self, femtus, eds, dwell_s, sweeps=1, points=1,
                      dwell_per_point_s=0.0, mode="Sweep", timeout_s=None):
        """Wait for the acquisition to finish its sweeps.

        Returns ``"completed"`` or ``"stopped"``.

        **It does self-terminate**, which two earlier versions of this function
        assumed it did not. 10 sweeps finished in 4.4 s and 100 in 40 s, both
        well inside their limits. The reason it looked otherwise is that we
        never waited long enough: the wait was sized from the requested dwell,
        and the cost of an acquisition is its *sweeps*.

        **``ElapsedLiveTime`` is unusable here.** It reads 0 for the whole
        acquisition — the vendor documents the time fields as reflecting the
        *previous* result when one is not running, so they are only populated
        after the end. The version before this waited on it and it never once
        moved.

        So: poll ``AcquisitionRunning``, and size the limit from the sweeps.
        """
        import time

        started_at = time.monotonic()
        if str(mode) == "Time":
            # In Time mode ``sweeps`` is a DURATION IN SECONDS, not a count,
            # so costing it per sweep would be nonsense. The instrument keeps
            # the time; this only has to outlast it.
            per_sweep = 1.0
            expected_s = float(sweeps) + self._EDS_SETUP_BOUND_S
        elif points > 1:
            # A MAP PAYS ITS OVERHEAD AT EVERY POINT, NOT ONCE PER SWEEP.
            #
            # Measured 2026-08-25: ~0.02 s a pixel goes on placing and settling
            # the beam, so 256 pixels cost several seconds of positioning per
            # sweep whatever the dwell. The one-overhead-per-sweep model came
            # from point spectra, where there is a single point and the
            # distinction cannot show up.
            per_sweep = points * (
                self._seconds_per_point(bound=True) + dwell_per_point_s
            )
            expected_s = max(sweeps, 1) * per_sweep
        else:
            # A single point: the overhead is paid once per sweep.
            per_sweep = self._seconds_per_sweep(bound=True) + dwell_per_point_s
            expected_s = max(sweeps, 1) * per_sweep
        hard_limit = expected_s * self._EDS_REALTIME_FACTOR + self._EDS_POLL_GRACE_S
        if timeout_s is not None:
            # AN EXPLICIT BUDGET OVERRIDES THE MODEL.
            #
            # Otherwise a run cannot be used to check the model, because the
            # model decides when to stop watching: two probe maps on
            # 2026-08-25 were cut off after ~12s by an estimate derived from
            # the per-point cost they existed to measure, and both returned an
            # entirely empty cube. A measurement whose duration is set by the
            # hypothesis cannot test the hypothesis.
            print(
                "[INFO] EDS: explicit budget %.0fs overrides the %.0fs the "
                "sweep model would have allowed."
                % (float(timeout_s), hard_limit)
            )
            hard_limit = float(timeout_s)
        if str(mode) == "Time":
            print(
                "[INFO] EDS: %ds of collection over %d point(s), kept by the "
                "instrument; abandoning as stalled after %.0fs. Completion is "
                "the instrument saying so, not this clock."
                % (sweeps, points, hard_limit)
            )
        else:
            print(
                "[INFO] EDS: %d sweeps over %d point(s), up to %.2fs each; "
                "abandoning as stalled after %.0fs. Completion is the "
                "instrument saying so, not this clock."
                % (sweeps, points, per_sweep, hard_limit)
            )

        last = {}
        # **A single "not running" is not completion.** Measured 2026-09-09:
        # three point spectra in one run finished in 2.8-3.0 s of the 30 s
        # asked for, with ~10 counts against 1000+ in the good ones. That is
        # inside FEMTUS's documented 14.4 s of fixed setup, so the status goes
        # transiently false while the acquisition is still being set up, and
        # the loop believed the first reading it saw.
        #
        # It has to be seen twice, a poll apart, and in Time mode it is not
        # believed at all before the instrument has had the time it was asked
        # for. The instrument keeps that time; a completion well inside it is
        # a status artefact, not an answer.
        quiet_polls = 0
        min_credible_s = 0.0
        if str(mode) == "Time":
            min_credible_s = 0.6 * float(sweeps)

        while time.monotonic() - started_at < hard_limit:
            if self._watch_stop_reason():
                # Leave by the same door as the hard limit: the acquisition
                # is stopped below and what it collected is kept.
                print("[WARN] EDS: %s" % (self._watch_stop_reason(),))
                break
            status = (femtus.acquisition.get_status() or {}).get("Status", {})
            last = status or last

            if status.get("AcquisitionRunning"):
                quiet_polls = 0
            elif time.monotonic() - started_at < min_credible_s:
                # Reported idle far too early to be true. Keep waiting rather
                # than returning a spectrum with nothing in it.
                quiet_polls = 0
                time.sleep(self._EDS_POLL_INTERVAL_S)
                continue
            else:
                quiet_polls += 1
                if quiet_polls < self._EDS_QUIET_POLLS:
                    time.sleep(self._EDS_POLL_INTERVAL_S)
                    continue

            if not status.get("AcquisitionRunning"):
                # NOT IN TIME MODE. ``sweeps`` is a duration in seconds
                # there, and dividing the wall clock by it recorded "2.362s
                # per sweep" from a ten-second acquisition — a number with no
                # sweep behind it, which then bounded every later sweep-mode
                # run on that server.
                if str(mode) != "Time":
                    self._note_sweep_cost(
                        sweeps,
                        time.monotonic() - started_at
                        - sweeps * max(points, 1) * dwell_per_point_s,
                        points=points,
                    )
                elapsed = time.monotonic() - started_at
                # A BUDGET THAT WAS NOT SPENT IS A RESULT, NOT A SUCCESS.
                #
                # The sweep count is derived from an estimate of what a sweep
                # costs, and when that estimate is high the acquisition simply
                # ends early with fewer counts. It completed, nothing warned,
                # and only the wall clock showed it: 30 s asked, 9.1 s taken.
                if dwell_s and elapsed < 0.6 * float(dwell_s):
                    print(
                        "[WARN] EDS finished in %.1fs of the %.1fs asked for. "
                        "%d sweeps were scheduled from an estimated %.3fs "
                        "each; the real cost was %.3fs, so the budget bought "
                        "fewer sweeps than it could have. Pass an explicit "
                        "sweep count for a deterministic acquisition."
                        % (elapsed, float(dwell_s), sweeps,
                           self._seconds_per_sweep() if points <= 1
                           else self._seconds_per_point(),
                           elapsed / max(sweeps, 1))
                    )
                self._report_eds_timing(femtus, eds, "completed", started_at,
                                        dwell_s)
                return "completed"
            time.sleep(self._EDS_POLL_INTERVAL_S)

        # SweepCount is the diagnostic, so say it rather than leaving it to be
        # picked out of the status dump. A run that asked for many sweeps and
        # reports one has not been sweeping at all, which is a different fault
        # from a run that swept and ran out of time.
        done = last.get("SweepCount")
        print(
            "[WARN] EDS still running after %.0fs for %d requested sweeps "
            "(instrument reports SweepCount=%r; last status %r); stopping it "
            "and keeping what it collected"
            % (hard_limit, sweeps, done, last)
        )
        if str(mode) == "Sweep" and isinstance(done, int) and 0 < done < sweeps:
            print(
                "[WARN] %d of %d sweeps in %.0fs. If SweepCount is stuck at 1 "
                "the instrument is not in Sweep mode, whatever was asked for, "
                "and the sweep arithmetic above describes nothing."
                % (done, sweeps, hard_limit)
            )
            # AT LEAST TWO SWEEPS, or this is not a measurement of a sweep.
            #
            # SweepCount 1 means the first sweep has *started*, not that it
            # finished, so dividing the whole wait by 1 measures how long we
            # were willing to wait — not what a sweep costs. It did exactly
            # that on 2026-08-25: 200.5s recorded from a single unfinished
            # sweep, and the bound went to 401s for every later acquisition on
            # that server, point spectra included. Two boundaries are the
            # minimum that bracket one complete sweep.
            if done >= 2:
                self._note_sweep_cost(
                    done,
                    hard_limit - done * max(points, 1) * dwell_per_point_s,
                    points=points,
                )
            else:
                print(
                    "[INFO] not recording a sweep cost from %d sweep(s): the "
                    "first has started but not been seen to finish, so this "
                    "run says nothing about what a sweep costs." % (done,)
                )
        femtus.acquisition.stop()
        self._settle_after_stop(femtus)
        self._report_eds_timing(femtus, eds, "stopped", started_at, dwell_s)
        return "stopped"

    #: Multiple of the expected sweep time to allow before calling it stalled.
    _EDS_REALTIME_FACTOR = 3.0

    #: Allowance for FEMTUS to set an acquisition up and tear it down, on top
    #: of the collection itself. **A stall bound only**, never a term in how
    #: much is collected, so being far too generous costs nothing on a healthy
    #: instrument while being tight would truncate a good acquisition.
    #:
    #: The F200 showed a remarkably constant 14.4 s (14.38, 14.34, 14.27 for
    #: requests of 2, 5 and 10 s). This is deliberately several times that,
    #: because it is a bound and another instrument's setup is its own.
    _EDS_SETUP_BOUND_S = 60.0

    def _settle_after_stop(self, femtus):
        """Let the service finalise before the result is asked for.

        Reading immediately after a stop is how a partial spectrum, or none at
        all, gets archived as a complete one.
        """
        import time

        for _ in range(int(5.0 / max(self._EDS_POLL_INTERVAL_S, 0.05)) + 1):
            status = (femtus.acquisition.get_status() or {}).get("Status", {})
            if not status.get("AcquisitionRunning"):
                return
            time.sleep(max(self._EDS_POLL_INTERVAL_S, 0.05))

    @staticmethod
    def _report_eds_timing(femtus, eds, ending, started_at, requested):
        """What the two statuses say once it is over.

        The EDS time fields are only meaningful *after* an acquisition — they
        read 0 throughout — so this is the one moment they are worth printing.
        """
        import time

        try:
            scan = (femtus.acquisition.get_status() or {}).get("Status", {})
        except Exception:
            scan = {}
        try:
            spectro = eds.acquisition.get_acquisition_status() or {}
        except Exception:
            spectro = {}
        print(
            "[INFO] EDS %s in %.1fs wall clock; EDS reports live=%r real=%r; "
            "scan reports sweeps=%r elapsed=%r"
            % (
                ending, time.monotonic() - started_at,
                spectro.get("ElapsedLiveTime"), spectro.get("ElapsedRealTime"),
                scan.get("SweepCount"), scan.get("ElapsedSeconds"),
            )
        )

    #: Entity accessors to resolve a result Id through, best first.
    #:
    #: ``get_acquisition_result`` returns ``{Id, DataType}`` where the Id is a
    #: **result entity**, not a clump — calling ``get_clump_num_array`` on it
    #: answers 404 "The entity of ID is not found." The numbers live one hop
    #: further in, behind whichever accessor owns that entity: a spectrum is a
    #: graph, so ``get_graph_content`` is tried first.
    _CLUMP_RESOLVERS = ("get_graph_content", "get_data_set", "get_clump")

    @staticmethod
    def _find_clump_ids(payload):
        """Every clump Id anywhere in a FEMTUS entity, outermost first.

        Walked structurally rather than by a fixed path. FEMTUS nests a Clump
        under ``Children`` for a graph and directly for a data set, and a path
        written for one shape silently finds nothing in the other — which is
        indistinguishable from an empty result.
        """
        found = []

        def walk(node):
            if isinstance(node, dict):
                clump = node.get("Clump")
                if isinstance(clump, dict) and clump.get("Id"):
                    found.append(clump["Id"])
                if node.get("ClumpType") and node.get("Id"):
                    found.append(node["Id"])
                for value in node.values():
                    walk(value)
            elif isinstance(node, (list, tuple)):
                for item in node:
                    walk(item)

        walk(payload)
        # De-duplicate, keeping order.
        return list(dict.fromkeys(found))

    #: Energy units FEMTUS has been seen to report, and their eV value. The
    #: spatial axes come back as "Nanometer" in the same list, so the energy
    #: axis is chosen BY UNIT and never by position: a spectrum has one
    #: coefficient and a cube has three, energy last, and indexing would work
    #: on one and quietly mis-scale the other.
    _EDS_ENERGY_UNITS = {"ev": 1.0, "kev": 1000.0, "mev": 1e6}

    @staticmethod
    def _find_calibration(node, path=""):
        """Every ``CalibrationCoefficients`` in a nested structure, with path.

        Searched rather than indexed. On 2026-08-25 the key sat at
        ``Clump.Information.MeasurementInformation.CalibrationCoefficients``
        in a worksheet document, and the acquisition result is a different
        shape; guessing one would find nothing in the other.
        """
        out = []
        if isinstance(node, dict):
            for key, value in node.items():
                here = "%s.%s" % (path, key) if path else key
                if key == "CalibrationCoefficients":
                    out.append((here, value))
                else:
                    out.extend(JEOLControl._find_calibration(value, here))
        elif isinstance(node, (list, tuple)):
            for i, value in enumerate(node[:8]):
                out.extend(JEOLControl._find_calibration(value, "%s[%d]" % (path, i)))
        return out

    @classmethod
    def _energy_calibration_ev(cls, coefficients):
        """``[{Scale, Offset, Unit}, ...]`` -> ``(dispersion_ev, offset_ev)``.

        Measured on the F200, 2026-08-25: every EDS graph reports
        ``{'Scale': 0.01, 'Offset': 0, 'Unit': 'keV'}`` — **10 eV per
        channel**. An EDS map cube reports three coefficients, two
        ``Nanometer`` and one ``keV``, matching (rows, cols, channels).

        This overturns the note in ``nxem/build.py`` that PyJEM exposes no
        eV-per-channel anywhere. It does; it is just not on the acquisition
        API, and the earlier search stopped before the worksheet.
        """
        for entry in coefficients or ():
            if not isinstance(entry, dict):
                continue
            unit = str(entry.get("Unit", "")).strip().lower()
            factor = cls._EDS_ENERGY_UNITS.get(unit)
            if factor is None:
                continue
            scale = entry.get("Scale")
            if scale is None or float(scale) <= 0:
                continue
            return float(scale) * factor, float(entry.get("Offset", 0.0)) * factor
        return None, None

    def _capture_energy_calibration(self, payload):
        """Record an energy axis if this payload carries one.

        Set during the clump walk and read after, because the calibration
        arrives inside a structure fetched for a different reason and
        threading it back through four call sites would change a return
        contract for the sake of one optional value.

        **Reset before every acquisition.** A stale calibration carried into
        the next spectrum would be worse than none: it is plausible, it is
        wrong, and nothing downstream could detect it.
        """
        for path, coefficients in self._find_calibration(payload):
            dispersion, offset = self._energy_calibration_ev(coefficients)
            if dispersion is not None:
                self._last_energy_calibration = (dispersion, offset)
                print(
                    "[INFO] EDS energy axis: %.4g eV/channel, offset %.4g eV "
                    "(from %s)" % (dispersion, offset, path)
                )
                return

    def _counts_for_entity(self, femtus, entity_id):
        """Result entity Id -> the array of counts behind it.

        Every accessor tried is reported on failure. The alternative is another
        round trip to the instrument to find out which hop was missing, and
        those have cost most of two sessions.
        """
        attempts = []
        for name in self._CLUMP_RESOLVERS:
            resolver = getattr(femtus, name, None)
            if resolver is None:
                attempts.append("%s: absent" % name)
                continue
            try:
                payload = resolver(entity_id)
            except Exception as exc:
                attempts.append("%s: %s: %s" % (name, type(exc).__name__, exc))
                continue

            # The energy axis rides along in this payload; take it before
            # descending to the numbers.
            self._capture_energy_calibration(payload)

            clump_ids = self._find_clump_ids(payload)
            if not clump_ids:
                attempts.append("%s: no Clump in %r" % (name, payload))
                continue

            for clump_id in clump_ids:
                try:
                    return self._counts_for_clump(femtus, clump_id)
                except Exception as exc:  # noqa: PERF203 - each is reported
                    attempts.append(
                        "%s -> clump %s: %s: %s"
                        % (name, clump_id, type(exc).__name__, exc)
                    )

        raise RuntimeError(
            "could not turn result entity %s into counts. Tried: %s"
            % (entity_id, "; ".join(attempts))
        )

    #: Keys that mark a clump reply as a DESCRIPTION of an array rather than
    #: the array. ``get_clump_num_array`` returns these — Dimensions,
    #: ElementCount, ElementSize, ElementType, WholeSize — and the values come
    #: from the separate accessor.
    _CLUMP_DESCRIPTOR_KEYS = frozenset({"ElementCount", "ElementType", "Dimensions"})

    def _counts_for_clump(self, femtus, clump_id):
        """Clump Id -> counts, through the descriptor and then the accessor.

        ``get_clump_num_array`` does not return an array despite its name. It
        returns a description of one: ElementCount, ElementSize, ElementType,
        Dimensions, WholeSize. The values are behind
        ``get_clump_num_array_accessor``, which is a third hop after the result
        entity and the clump.

        The accessor's arguments are read from its own signature rather than
        assumed. Guessing an offset-and-count convention wrong would return a
        slice of the spectrum and nothing would say so.
        """
        reply = femtus.get_clump_num_array(clump_id)

        if not (isinstance(reply, dict)
                and self._CLUMP_DESCRIPTOR_KEYS & set(reply)):
            # Some other shape: let the normaliser judge it.
            return self._as_counts(reply), {}

        accessor = getattr(femtus, "get_clump_num_array_accessor", None)
        if accessor is None:
            raise RuntimeError(
                "get_clump_num_array described an array rather than returning "
                "one (%r) and PyJEM.femtus has no "
                "get_clump_num_array_accessor to read it with. Available: %r"
                % (reply, sorted(n for n in dir(femtus) if "clump" in n.lower()))
            )

        count = int(reply.get("ElementCount") or 0)
        attempts = []
        for args in self._accessor_arguments(accessor, clump_id, count):
            try:
                values = accessor(*args)
            except Exception as exc:
                attempts.append("%r: %s: %s" % (args, type(exc).__name__, exc))
                continue
            counts = self._as_counts(values, descriptor=reply)
            self._last_descriptor = reply
            # The descriptor and what came of it, together. A spectrum summing
            # to something near 2**32 is a dtype misread rather than a
            # measurement, and only these two lines side by side show that.
            print(
                "[INFO] clump %s: descriptor=%r -> %d channels, dtype=%s, "
                "min=%r max=%r sum=%r"
                % (clump_id, reply, counts.size, counts.dtype,
                   counts.min(), counts.max(), counts.sum())
            )
            return counts, reply

        raise RuntimeError(
            "could not read clump %s through get_clump_num_array_accessor. "
            "Descriptor: %r. Tried: %s"
            % (clump_id, reply, "; ".join(attempts))
        )

    @staticmethod
    def _accessor_arguments(accessor, clump_id, count):
        """Argument tuples to try, narrowest plausible set first.

        Derived from the accessor's own signature where one is available —
        PyJEM is Python, so it usually is — rather than from a guess about the
        vendor's calling convention.
        """
        import inspect

        try:
            parameters = [
                name
                for name, p in inspect.signature(accessor).parameters.items()
                if p.kind
                in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
                and p.default is p.empty
            ]
        except (TypeError, ValueError):
            parameters = []

        required = len(parameters)
        if required == 1:
            return [(clump_id,)]
        if required == 2:
            return [(clump_id, count)]
        if required >= 3:
            return [(clump_id, 0, max(count - 1, 0)), (clump_id, 0, count)]
        # Unknown: try the shapes the rest of this API uses.
        return [(clump_id,), (clump_id, 0, max(count - 1, 0)), (clump_id, count)]

    #: FEMTUS ElementType -> numpy dtype. **Named, not inferred.**
    #:
    #: The F200 returns ``'Single'`` for a spectrum: .NET's name for a 32-bit
    #: float. An earlier version tested for "float" or "double" as substrings,
    #: which "Single" matches neither, so a float32 buffer was read as int32
    #: and a 2048-channel spectrum summed to 2097152000 — with a maximum of
    #: 1065353216, which is the int32 bit pattern of 1.0f and the giveaway.
    #:
    #: A table of names the vendor actually uses, because the failure mode of
    #: guessing is a spectrum full of plausible numbers that mean nothing.
    _ELEMENT_DTYPES = {
        "single": "f4",
        "float": "f4",
        "double": "f8",
        "byte": "u1",
        "sbyte": "i1",
        "int16": "i2", "short": "i2",
        "uint16": "u2", "ushort": "u2",
        "int32": "i4", "int": "i4",
        "uint32": "u4", "uint": "u4",
        "int64": "i8", "long": "i8",
        "uint64": "u8", "ulong": "u8",
    }

    @staticmethod
    def _numpy_dtype_for(descriptor):
        """The dtype a clump descriptor calls for, or a refusal naming it.

        Both the name and the size have to agree. A name this table knows but
        whose ElementSize contradicts it means the mapping has drifted from the
        vendor's, and reading on regardless is how a spectrum of noise gets
        archived as a measurement.
        """
        raw_name = str(descriptor.get("ElementType") or "").strip()
        size = descriptor.get("ElementSize")
        code = JEOLControl._ELEMENT_DTYPES.get(raw_name.lower())

        if code is None:
            raise RuntimeError(
                "cannot read the clump buffer: ElementType=%r ElementSize=%r "
                "is not a type this server knows. Refusing rather than "
                "guessing a dtype, which would produce a spectrum of plausible "
                "numbers that mean nothing. Known: %r"
                % (raw_name, size, sorted(JEOLControl._ELEMENT_DTYPES))
            )

        expected_size = int(code[1:])
        if size is not None and int(size) != expected_size:
            raise RuntimeError(
                "the clump descriptor disagrees with itself: ElementType=%r "
                "implies %d bytes but ElementSize=%r. Refusing: one of the two "
                "is wrong and reading either way produces nonsense."
                % (raw_name, expected_size, size)
            )
        return "<" + code

    @staticmethod
    def _as_counts(value, descriptor=None):
        """Whatever the clump accessor returns -> a 1-D array of counts.

        The first spectrum this path retrieved arrived as something numpy
        wrapped into a **0-dimensional** array, which then raised
        ``IndexError: tuple index out of range`` deep inside the NXem writer
        asking for ``shape[-1]``. The name says "num_array" but the accessor
        does not guarantee one, and a scalar dressed as a spectrum is worse
        than a refusal: it reaches the archive before anything notices.

        Refuses with the type and a truncated repr rather than coercing. If
        this is a dict or a byte buffer the shape of it decides how to read it,
        and guessing a dtype would produce a plausible spectrum of noise.
        """
        import numpy as np

        # Raw bytes, with the descriptor saying how to read them.
        if isinstance(value, (bytes, bytearray, memoryview)) and descriptor:
            dtype = JEOLControl._numpy_dtype_for(descriptor)
            return np.frombuffer(bytes(value), dtype=dtype)

        # A container that plainly holds the numbers.
        if isinstance(value, dict):
            for key in ("Data", "data", "Values", "values", "Counts", "counts"):
                if key in value:
                    return JEOLControl._as_counts(value[key])
            raise RuntimeError(
                "the clump accessor returned a dict with no recognised data "
                "key. Keys: %r" % (sorted(value),)
            )

        array = np.asarray(value)
        if array.ndim == 0:
            raise RuntimeError(
                "the clump accessor returned a scalar, not a spectrum: "
                "type=%s repr=%.200r" % (type(value).__name__, value)
            )
        array = array.ravel()
        if array.size < 2:
            raise RuntimeError(
                "the clump accessor returned %d value(s); a spectrum needs "
                "channels. type=%s repr=%.200r"
                % (array.size, type(value).__name__, value)
            )
        if not np.issubdtype(array.dtype, np.number):
            raise RuntimeError(
                "the clump accessor returned a non-numeric array of dtype %s. "
                "repr=%.200r" % (array.dtype, value)
            )
        return array

    def _spectrum_from_result(self, femtus, result, want_cube=False):
        """Pull the counts out of a Scan/Acquisition result.

        ``get_acquisition_result`` returns only ``{Id, DataType}`` pairs and the
        Id is a result entity rather than a clump, so the numbers are two hops
        away. A spectrum silently replaced by metadata archives successfully and
        means nothing, which is why every step here refuses loudly instead.
        """
        entries = (result or {}).get("Results") or []
        kinds = [str(e.get("DataType", "")).upper() for e in entries]
        print("[INFO] eds result DataTypes: %r"
              % ([e.get("DataType") for e in entries],))

        # A DataCube acquisition returns several products — the cube itself
        # plus images integrated along the energy axis. Preference is TIERED
        # rather than a set: "EDS_Map_Image" contains "MAP" but is a picture,
        # so a flat match on ("CUBE", "MAP") picks exactly the thing a spectrum
        # image was meant to replace. Each tier is exhausted before the next.
        tiers = (
            (("CUBE",), ("SPECTRUM",), ("MAP",))
            if want_cube
            else (("SPECTRUM",),)
        )
        chosen = []
        for tier in tiers:
            chosen = [
                entry
                for entry, kind in zip(entries, kinds)
                if any(word in kind for word in tier)
            ]
            if chosen:
                break
        if not chosen:
            raise RuntimeError(
                "no %s in the EDS result: %r. DataTypes present: %r"
                % ("cube" if want_cube else "spectrum", result,
                   [e.get("DataType") for e in entries])
            )

        return self._counts_for_entity(femtus, chosen[0].get("Id"))

    def acquire_eds_map(self, scan_shape, eds_dwell_s, haadf_dwell_us,
                        haadf_shape, collection_mode="Sweep", sweep_count=1,
                        dwell_time_raw=None, region=None,
                        dwell_per_pixel_s=None, settings_mode=None,
                        timeout_s=None):
        """A spectrum image, rastered by FEMTUS rather than point by point.

        **Rewritten 2026-08-21.** The previous version had the same defects as
        point EDS did: it never started an acquisition and passed a status dict
        where a UUID belongs. It had never run.

        Why this path matters. Point-by-point mapping costs about 0.45 s per
        sweep and needs many sweeps for usable counts, which puts a 32x32 map
        over five hours. Handing FEMTUS a **Rectangle** region and letting it
        raster the grid itself is a different mechanism entirely, and the only
        one likely to make mapping practical.

        ``EnableCubeExport`` is **True**: the vendor documents ``False`` as
        returning "a 2D image integrated along the energy axis", which is a
        picture rather than a spectrum image. The whole point of a map is the
        per-pixel spectra.

        The cube's shape is taken from the clump descriptor and **checked**
        against the region asked for, not assumed. This is the first time this
        path has run, so a plausible reshape of the wrong data is the failure
        to guard against.
        """
        rows, cols = int(scan_shape[0]), int(scan_shape[1])
        survey_rows, survey_cols = int(haadf_shape[0]), int(haadf_shape[1])

        # BEFORE THE INSTRUMENT IS TOUCHED. A dwell that cannot be expressed
        # should be refused here, not after a survey has been acquired and the
        # beam moved — that is how the bad CollectionMode cost a whole run.
        #
        # The seconds arrive from the client and are converted here, through
        # the one constant that records what a map's DwellTime is counted in.
        if dwell_per_pixel_s is not None and dwell_time_raw is None:
            dwell_time_raw = int(
                round(float(dwell_per_pixel_s) * self._EDS_MAP_DWELL_PER_SECOND)
            )
            if dwell_time_raw > self._EDS_DWELL_CEILING:
                raise ValueError(
                    "dwell_per_pixel=%rs is %d ms, above this instrument's "
                    "%d ms ceiling. The FEMTUS GUI will not accept more, and "
                    "over-range values do not error: they are taken and then "
                    "collect nothing. 5 s reached 0 of 64 pixels twice, while "
                    "0.5 s reached 13. Ask for %.3f s or less. (dwell_time_raw "
                    "still sends a value verbatim, for probing an instrument "
                    "whose ceiling differs.)"
                    % (dwell_per_pixel_s, dwell_time_raw,
                       self._EDS_DWELL_CEILING,
                       self._EDS_DWELL_CEILING / self._EDS_MAP_DWELL_PER_SECOND)
                )
            if dwell_time_raw < 1:
                raise ValueError(
                    "dwell_per_pixel=%rs rounds to DwellTime 0, which asks for "
                    "no dwell at all. The unit here is milliseconds (measured, "
                    "not documented), so the smallest expressible dwell is "
                    "%gs." % (dwell_per_pixel_s, 1 / self._EDS_MAP_DWELL_PER_SECOND)
                )
            # Positioning, not dwell, is what a map mostly costs.
            per_point = self._EDS_MAP_SECONDS_PER_POINT + float(dwell_per_pixel_s)
            print(
                "[INFO] eds map: %.4gs per pixel -> DwellTime %d (milliseconds, "
                "measured). %d sweep(s) x %d pixels x (%.2fs move + %.4gs dwell) "
                "= %.0fs expected"
                % (float(dwell_per_pixel_s), dwell_time_raw, int(sweep_count),
                   rows * cols, self._EDS_MAP_SECONDS_PER_POINT,
                   float(dwell_per_pixel_s),
                   int(sweep_count) * rows * cols * per_point)
            )

        from PyJEM import eds, femtus

        # THE TWO CollectionMode FIELDS ARE DIFFERENT ENUMS. Do not unify them.
        #
        # This one belongs to eds.acquisition.set_acquisition_settings and is
        # typed EdsAcquisitionLibrary.Acquisitions.CollectionMode. The other
        # lives at Conditions.CollectionMode.Mode in the femtus.acquisition
        # payload and takes "Sweep". Driving this one from ``collection_mode``
        # was an error: the instrument answered HTTP 400,
        #
        #   JSON parsing error: The JSON value could not be converted to
        #   JEOL.FEMTUS...Acquisitions.CollectionMode. Path: $.CollectionMode
        #
        # so "Sweep" is not even a member here. That refusal is the first hard
        # evidence about this enum, and it disproves the reason the two were
        # unified: they were never in conflict, because they are not the same
        # setting. Why the earlier map reported ``SweepCount: 1`` after 152 s
        # is therefore still open — see _wait_for_eds, which now prints it.
        #
        # "LiveTime" is kept because it is the only value observed to be
        # accepted here, not because it is understood.
        settings_mode = settings_mode or self._EDS_SETTINGS_COLLECTION_MODE
        if settings_mode not in self._EDS_SETTINGS_COLLECTION_MODES:
            raise ValueError(
                "settings_mode must be one of %r, got %r. A value outside the "
                "enum is refused by the instrument with an HTTP 400, and it "
                "does so *after* the survey has been acquired."
                % (list(self._EDS_SETTINGS_COLLECTION_MODES), settings_mode)
            )
        settings = eds.acquisition.set_acquisition_settings(
            {
                "CollectionMode": settings_mode,
                "EDSOutput": "DataCube",
                "SpectrumEnergyRange": 2048,
                "EnableCubeExport": True,
            }
        )
        print("[INFO] eds map settings applied: %r" % (settings,))

        # Say both, because they are different settings and confusing them has
        # already cost a session. The payload mode is what governs sweeps.
        print(
            "[INFO] eds map modes: settings CollectionMode=%r (EDS subsystem, "
            "reports %r), payload Mode=%r x %d — different enums, not a "
            "conflict"
            % (settings_mode, (settings or {}).get("CollectionMode"),
               collection_mode, int(sweep_count))
        )
        if settings_mode == "LiveTime":
            print(
                "[INFO] LiveTime is 'effective measurement time per scan "
                "point' and is corrected for dead time, so how long it takes "
                "to reach is set by the specimen and the count rate, not by "
                "anything sent from here. RealTime is a fixed duration per "
                "point and is the predictable one."
            )

        try:
            print("[INFO] eds detector status: %r"
                  % (eds.acquisition.get_detector_status(),))
        except Exception as exc:
            print("[WARN] could not read the EDS detector status: %s" % (exc,))

        # THE REGION IS THE MAP. It is expressed in the MDP survey's pixel
        # space, and FEMTUS maps one spectrum per pixel of it — so the region's
        # size *is* the grid, and asking for a 16x16 map means sending a 16x16
        # region.
        #
        # This defaulted to the whole survey, which meant a caller asking for
        # 16x16 got a 128x128 map: 33 million spectra, a 95-second timeout, and
        # a cube reshaped into a grid it did not have.
        #
        # Centred, because a map of the middle of the field is the least
        # surprising thing to get when no region was given.
        if region is None:
            left = max((survey_cols - cols) // 2, 0)
            top = max((survey_rows - rows) // 2, 0)
            region = {
                "Left": left, "Top": top,
                "Width": cols, "Height": rows,
                "Points": None, "Shape": "Rectangle",
            }
            print(
                "[INFO] eds map: %dx%d region at (%d, %d) in a %dx%d survey — "
                "one spectrum per region pixel"
                % (cols, rows, left, top, survey_cols, survey_rows)
            )

        with self._beam_unblanked(), self._mdp_session() as det:
            self._reassert_unblanked("before the EDS map")
            survey, survey_pixel_size = self._mdp_raster(
                det, survey_rows, survey_cols, haadf_dwell_us
            )

            # A map sweep traverses the whole region, so it costs roughly the
            # point cost times the number of points. Sizing a map's wait from
            # the point measurement is how a 128x128 map was called stalled
            # after 95 seconds when it had barely started.
            (counts, ending, descriptor, dispersion_ev,
             offset_ev) = self._femtus_acquire(
                femtus, eds, region=region, dwell_s=eds_dwell_s,
                detectors=["EDS"], label="map",
                collection_mode=collection_mode, sweep_count=sweep_count,
                dwell_time_raw=dwell_time_raw, want_descriptor=True,
                points_per_sweep=rows * cols, timeout_s=timeout_s,
                dwell_per_point_s_actual=dwell_per_pixel_s,
            )


        cube = self._reshape_cube(counts, descriptor, rows, cols)
        # The region goes back with the data. It is the only record of
        # WHERE the map was taken, and it exists nowhere else once this
        # call returns: FEMTUS was told it, the log printed it, and both
        # are gone by the time anyone reads the archive.
        region_px = (
            int(region["Left"]), int(region["Top"]),
            int(region["Width"]), int(region["Height"]),
        )
        return (cube, dispersion_ev, offset_ev, survey, survey_pixel_size,
                ending, region_px)

    @staticmethod
    def _reshape_cube(values, descriptor, rows, cols):
        """Flat samples -> ``(rows, cols, channels)``, **from the descriptor**.

        The first real map returned ``Dimensions: [1, 128, 128, 2048]`` while
        the caller had asked for a 16x16 grid — because the region sent was the
        whole survey, so FEMTUS mapped all of it. An earlier version warned
        about the mismatch and then reshaped to the *requested* grid anyway,
        producing ``(16, 16, 131072)``: arithmetically valid, and nonsense.

        The descriptor is what the instrument actually returned, so it wins.
        The requested grid is checked against it and a disagreement is an
        error, not a warning — a cube reshaped to a shape the data does not
        have is indistinguishable from a real one.
        """
        import numpy as np

        flat = np.asarray(values).ravel()
        dimensions = [int(d) for d in (descriptor or {}).get("Dimensions") or []]
        print(
            "[INFO] eds cube: %d samples, descriptor Dimensions=%r, "
            "requested grid %dx%d" % (flat.size, dimensions, rows, cols)
        )

        # Leading and trailing singleton axes carry no information; FEMTUS
        # prefixes one.
        shape = [d for d in dimensions if d != 1]
        if len(shape) == 3:
            if shape[0] * shape[1] * shape[2] != flat.size:
                raise RuntimeError(
                    "the descriptor says %r (%d values) but %d arrived"
                    % (dimensions, shape[0] * shape[1] * shape[2], flat.size)
                )
            if (shape[0], shape[1]) != (rows, cols):
                raise RuntimeError(
                    "asked for a %dx%d map and the instrument returned %dx%d "
                    "with %d channels (Dimensions=%r). The region sent does not "
                    "match the grid requested — reshaping to the grid that was "
                    "asked for would produce a cube the data does not have."
                    % (rows, cols, shape[0], shape[1], shape[2], dimensions)
                )
            return flat.reshape(tuple(shape))

        # No usable Dimensions: fall back to dividing, and say so.
        if rows * cols == 0:
            raise RuntimeError("a map needs a non-empty grid")
        if flat.size % (rows * cols):
            raise RuntimeError(
                "%d samples do not divide into a %dx%d grid, and the descriptor "
                "gave no usable Dimensions (%r)"
                % (flat.size, rows, cols, dimensions)
            )
        print(
            "[WARN] no 3-D Dimensions in the descriptor; dividing %d samples "
            "into %dx%d" % (flat.size, rows, cols)
        )
        return flat.reshape((rows, cols, flat.size // (rows * cols)))

    def start_live_scan(self, dwell_us, shape, offset=(0.0, 0.0)):
        det, _name = self._haadf()
        det.set_exposuretime_value(float(dwell_us))
        det.set_imaging_area(Width=int(shape[1]), Height=int(shape[0]))
        det.livestart()

    def stop_live_scan(self):
        det, _name = self._haadf()
        det.livestop()


#: Instructions that only read state. Everything else drives the instrument —
#: including acquisitions, which move the beam and occupy the detector — and so
#: requires ownership.
_READ_ONLY = frozenset(
    {
        "ping",
        "identify",
        "get_stage_pos",
        "get_instrument_state",
        "get_screen_position",
        "get_beam_blanked",
        # A read; missing until 2026-12-18, so a watchdog stop refused it and the
        # client could not even ask where the HAADF was.
        "get_detector_inserted",
        "get_function_mode",
        "get_optics_state",
        "get_beam_camera_settings",
        "get_aperture",
        "check_camera_cache",
        "discover_currents",
        "discover_vacuum",
        "lock_status",
    }
)


#: Instructions that leave an open MDP hold alone: reads, lock bookkeeping, the
#: hold's own calls, and the held pattern itself. Anything else ends the hold
#: FIRST -- a TEM-side acquisition must never meet an enabled MDP (2026-08-19:
#: that hung snapshot_rawdata on an instrument that looked fine).
_KEEPS_MDP_HOLD = _READ_ONLY | frozenset({
    "acquire_ed_at", "mdp_hold_begin", "mdp_hold_end", "acquire_lock",
})


def _dispatch(microscope, msg, lock=None):
    instruction = msg.get("type")
    client_id = msg.get("client_id")

    if (instruction not in _KEEPS_MDP_HOLD
            and getattr(microscope, "_mdp_hold", None) is not None):
        microscope.mdp_hold_end(reason="%r arrived" % (instruction,))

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
    elif instruction == "identify":
        return {"reply_message": "ok", "reply_data": microscope.identify()}
    elif instruction == "discover_currents":
        return {"reply_message": "ok", "reply_data": microscope.discover_currents()}
    elif instruction == "discover_vacuum":
        return {"reply_message": "ok", "reply_data": microscope.discover_vacuum()}
    elif instruction == "acquire_eds_map":
        data = microscope.acquire_eds_map(
            msg["scan_shape"],
            msg["eds_dwell_s"],
            msg["haadf_dwell_us"],
            msg["haadf_shape"],
            msg.get("collection_mode", "Sweep"),
            msg.get("sweep_count", 1),
            msg.get("dwell_time_raw"),
            dwell_per_pixel_s=msg.get("dwell_per_pixel_s"),
            settings_mode=msg.get("settings_mode"),
            timeout_s=msg.get("timeout_s"),
        )
        return {"reply_message": "ok", "reply_data": data}
    elif instruction == "acquire_haadf_mdp":
        data = microscope.acquire_haadf_mdp(msg["dwell_us"], msg["shape"])
        return {"reply_message": "ok", "reply_data": data}
    elif instruction == "acquire_signal_at":
        data = microscope.acquire_signal_at(
            msg["positions"],
            msg.get("dwell_us", 30.0),
            msg.get("samples_per_point", 8),
        )
        return {"reply_message": "ok", "reply_data": data}
    elif instruction == "acquire_ed_at":
        data = microscope.acquire_ed_at(
            msg["x"],
            msg["y"],
            msg["exposure_s"],
            image_size=msg.get("image_size"),
            binning=msg.get("binning"),
            camera_name=msg.get("camera_name"),
            dwell_us=msg.get("dwell_us", 30.0),
            samples=msg.get("samples", 8),
        )
        return {"reply_message": "ok", "reply_data": data}
    elif instruction == "mdp_hold_begin":
        return {"reply_message": "ok",
                "reply_data": microscope.mdp_hold_begin(
                    msg.get("lease_s"), point_settle_s=msg.get("point_settle_s"),
                    setup_once=bool(msg.get("setup_once", False)),
                    cache_reads=bool(msg.get("cache_reads", False)),
                    camera_live=bool(msg.get("camera_live", False)),
                    discard_frames=int(msg.get("discard_frames", 1)),
                    lut_offset_stepping=bool(msg.get("lut_offset_stepping", False)),
                    camera_cache=bool(msg.get("camera_cache", False)),
                    snapshot_camera=str(msg.get("snapshot_camera", "detectorext")))}
    elif instruction == "check_camera_cache":
        return {"reply_message": "ok", "reply_data": microscope.check_camera_cache()}
    elif instruction == "mdp_hold_end":
        return {"reply_message": "ok", "reply_data": microscope.mdp_hold_end()}
    elif instruction == "release_mdp":
        return {"reply_message": "ok", "reply_data": microscope.release_mdp()}
    elif instruction == "get_stage_pos":
        return {"reply_message": "ok", "reply_data": microscope.get_stage_pos()}
    elif instruction == "move_stage_delta":
        data = microscope.move_stage_delta(
            msg.get("dX", 0.0),
            msg.get("dY", 0.0),
            msg.get("dZ", 0.0),
            msg.get("dA", 0.0),
            msg.get("dB", 0.0),
            msg.get("speed"),
        )
        return {"reply_message": "ok", "reply_data": data}
    elif instruction == "get_instrument_state":
        return {
            "reply_message": "ok",
            "reply_data": microscope.get_instrument_state(),
        }
    elif instruction == "get_screen_position":
        return {
            "reply_message": "ok",
            "reply_data": microscope.get_screen_position(),
        }
    elif instruction == "get_beam_blanked":
        return {
            "reply_message": "ok",
            "reply_data": microscope.get_beam_blanked(),
        }
    elif instruction == "set_beam_blanked":
        return {
            "reply_message": "ok",
            "reply_data": microscope.set_beam_blanked(msg["blanked"]),
        }
    elif instruction == "get_detector_inserted":
        return {
            "reply_message": "ok",
            "reply_data": microscope.get_detector_inserted(),
        }
    elif instruction == "insert_detector":
        return {
            "reply_message": "ok",
            "reply_data": microscope.insert_detector(),
        }
    elif instruction == "retract_detector":
        return {
            "reply_message": "ok",
            "reply_data": microscope.retract_detector(),
        }
    elif instruction == "get_aperture":
        return {"reply_message": "ok",
                "reply_data": microscope.get_aperture(msg["aperture"])}
    elif instruction == "set_aperture_hole":
        return {"reply_message": "ok",
                "reply_data": microscope.set_aperture_hole(msg["aperture"], msg["hole"])}
    elif instruction == "acquire_haadf":
        data = microscope.acquire_haadf(
            msg["dwell_us"],
            msg["shape"],
            msg.get("offset", (0.0, 0.0)),
            msg.get("beam_m"),
        )
        return {"reply_message": "ok", "reply_data": data}
    elif instruction == "acquire_eds":
        # beam_fraction, not beam_m: the position is a fraction of the scan
        # field. Metres would need a pixel calibration that is still open on
        # this instrument, and the MDP survey's size is chosen here rather than
        # by the caller.
        data = microscope.acquire_eds(
            msg["beam_fraction"],
            msg["dwell_s"],
            msg.get("dispersion_index"),
            msg.get("spot_size"),
            msg.get("survey_shape", (512, 512)),
            msg.get("survey_dwell_us", 7.0),
            msg.get("collection_mode", "Sweep"),
            msg.get("sweep_count", 1),
            msg.get("dwell_time_raw"),
        )
        return {"reply_message": "ok", "reply_data": data}
    elif instruction == "acquire_ed":
        # A dict rather than a tuple, unlike the other acquisitions. ED carries
        # the inputs a later calibration needs — sensor pitch, nominal camera
        # length, high tension — and a positional tuple that has to grow every
        # time one is added is how a client and a server start disagreeing
        # about which slot means what.
        data = microscope.acquire_ed(
            msg["exposure_s"],
            msg.get("image_size"),
            msg.get("binning"),
            msg.get("camera_name"),
        )
        return {"reply_message": "ok", "reply_data": data}
    elif instruction == "acquire_tem_image":
        data = microscope.acquire_tem_image(
            msg["exposure_s"],
            msg.get("image_size"),
            msg.get("binning"),
        )
        return {"reply_message": "ok", "reply_data": data}
    # Both drive the optics, so neither is in _READ_ONLY and both require the
    # run lock. discover_camera_lengths steps the lens through its whole range.
    elif instruction == "discover_camera_lengths":
        return {
            "reply_message": "ok",
            "reply_data": microscope.discover_camera_lengths(),
        }
    elif instruction == "set_camera_length_index":
        return {
            "reply_message": "ok",
            "reply_data": microscope.set_camera_length_index(
                msg["index"], msg.get("settle_s", 0.0)
            ),
        }
    elif instruction == "get_function_mode":
        return {
            "reply_message": "ok",
            "reply_data": microscope.get_function_mode(),
        }
    # Drives the optics, so not in _READ_ONLY: it needs the run lock. The name
    # is resolved server-side against the imaging mode, which is why this
    # forwards a name and never an index.
    elif instruction == "park_beam":
        return {
            "reply_message": "ok",
            "reply_data": microscope.park_beam(tuple(msg["beam_m"])),
        }
    elif instruction == "get_beam_camera_settings":
        return {"reply_message": "ok", "reply_data": microscope.get_beam_camera_settings()}
    elif instruction == "acquire_beam_image":
        return {
            "reply_message": "ok",
            "reply_data": microscope.acquire_beam_image(msg["exposure_s"]),
        }
    elif instruction == "get_optics_state":
        return {"reply_message": "ok", "reply_data": microscope.get_optics_state()}
    elif instruction == "set_deflector":
        return {
            "reply_message": "ok",
            "reply_data": microscope.set_deflector(msg["name"], msg["x"], msg["y"]),
        }
    elif instruction == "set_lens_flc":
        return {
            "reply_message": "ok",
            "reply_data": microscope.set_lens_flc(msg["name"], msg["value"]),
        }
    elif instruction == "release_lens_flc":
        return {
            "reply_message": "ok",
            "reply_data": microscope.release_lens_flc(msg["name"]),
        }
    elif instruction == "select_function_mode":
        return {
            "reply_message": "ok",
            "reply_data": microscope.select_function_mode(
                msg["name"], msg.get("settle_s", 0.0)
            ),
        }
    elif instruction == "start_live_scan":
        microscope.start_live_scan(
            msg["dwell_us"], msg["shape"], msg.get("offset", (0.0, 0.0))
        )
        return {"reply_message": "ok", "reply_data": None}
    elif instruction == "stop_live_scan":
        microscope.stop_live_scan()
        return {"reply_message": "ok", "reply_data": None}
    else:
        return {
            "reply_message": "Unknown instruction: %s" % (instruction,),
            "reply_data": None,
        }


#: Seconds between the read-only samples the watch port reports, taken on the
#: main thread when it is idle.
WATCH_SAMPLE_S = 5.0


def serve_one(microscope, message, lock, watch=None):
    """Dispatch one request, under the watchdog's stop when one is in force.

    A stop (from the watch port) is acted on once -- MDP hold ended, beam
    blanked -- and then every instruction that is not a read, the lock, the
    hold's release or the blanker is refused, naming the stop, until the
    watchdog's ``clear_stop``. Reads stay open so the state can be inspected.
    """
    instruction = message.get("type") if isinstance(message, dict) else None
    if watch is not None:
        reason = watch.stop_reason()
        if reason is not None:
            if watch.take_action():
                microscope.watch_safe_state(reason)
            if instruction not in _READ_ONLY and instruction not in ALLOWED_WHILE_STOPPED:
                return {"reply_message": "error: WatchdogStop: %r refused: stopped by the "
                                         "%s. Clear it with `nimbus watchdog --clear-server-"
                                         "stop` once the instrument is safe." % (instruction,
                                                                                reason),
                        "reply_data": None}
        watch.begin(instruction, message.get("client_id"))
    try:
        return _dispatch(microscope, message, lock)
    except Exception as exc:
        return {
            "reply_message": "error: %s: %s" % (type(exc).__name__, exc),
            "reply_data": None,
        }
    finally:
        if watch is not None:
            watch.end()


def idle_tick(microscope, watch, last_sample):
    """Between requests, on the main thread: the lease, the stop, the sample."""
    import time as _time

    microscope.expire_mdp_hold()
    if watch is None:
        return last_sample
    reason = watch.stop_reason()
    if reason is not None and watch.take_action():
        microscope.watch_safe_state(reason)
    now = _time.monotonic()
    if now - last_sample >= WATCH_SAMPLE_S:
        try:
            watch.record_sample(microscope.watch_sample())
        except Exception as exc:
            watch.record_sample({"error": "%s: %s" % (type(exc).__name__, exc)})
        return now
    return last_sample


def main(model, port=7002, offline=False, bind="*", ed_camera=None,
         beam_camera=None, beam_camera_package="detector", watch_port=None,
         watch_reads=(), sightx_camera=None):
    """Serve one instrument.

    ``bind`` is the interface to listen on. It defaults to ``*`` (every
    interface) for compatibility, but on a real microscope PC that is rarely
    what you want: the JEM-F200's FEMTUS machine sits on four networks at once
    — a VME bus, a camera fibre link, a control leg and the general switch —
    and binding to all of them exposes the server on buses that have no reason
    to reach it. Passing the switch-facing address makes the exposure a
    decision rather than a default.
    """
    if model not in _MODELS:
        raise SystemExit(
            "unknown --model %r; declared models: %s" % (model, ", ".join(_MODELS))
        )

    microscope = JEOLControl(
        model, offline=offline, ed_camera=ed_camera,
        beam_camera=beam_camera, beam_camera_package=beam_camera_package,
        sightx_camera=sightx_camera,
    )

    # Clear a stranded MDP before serving anything. If a previous run exited
    # without releasing it, the scan still belongs to the MDP and the first
    # TEM-side acquisition blocks forever on an instrument that looks fine.
    # Restarting the server is what an operator does when something hangs, so
    # it is the right place for the recovery to live.
    if not offline:
        microscope.release_mdp()
    lock = RunLock()
    info = microscope.identify()
    ctx = zmq.Context()
    socket = ctx.socket(zmq.REP)
    socket.setsockopt(zmq.LINGER, 0)
    address = "tcp://%s:%d" % (bind, port)
    try:
        socket.bind(address)
    except zmq.ZMQError as exc:
        if getattr(exc, "errno", None) in (zmq.EADDRNOTAVAIL, 99, 10049):
            print(
                "[ERROR] Cannot bind %s — this machine has no interface with "
                "that address. Check ipconfig; --bind takes an address this "
                "PC holds, not the address of the client." % (address,)
            )
            socket.close(0)
            ctx.term()
            sys.exit(1)
        if getattr(exc, "errno", None) in (zmq.EADDRINUSE, 98, 10048):
            print("[ERROR] Port %d is still in use." % (port,))
            socket.close(0)
            ctx.term()
            sys.exit(1)
        raise

    # The watchdog's port (H-5, 2026-12-01): a second thread in this process
    # that answers status and takes a stop flag; it never calls PyJEM.
    watch = None
    if watch_port != 0:
        watch = ServerWatch(build=server_build())
        microscope._watch = watch
        microscope._watch_reads = tuple(watch_reads or ())
        watch_address = "tcp://%s:%d" % (bind, watch_port or port + 1)
        try:
            start_watch_thread(ctx, watch_address, watch)
            print("[INFO] watchdog port at %s (status / stop; never touches PyJEM)"
                  % (watch_address,))
        except zmq.ZMQError as exc:
            print("[WARN] watchdog port %s not opened (%s); serving without it"
                  % (watch_address, exc))
            watch = microscope._watch = None

    print("[INFO] JEOL server online at %s" % (address,))
    print("[INFO] declared model: %s%s" % (model, " (offline)" if offline else ""))
    print("[INFO] reported gun type: %r" % (info.get("gun_type"),))
    if info.get("gun_type_error"):
        print("[WARN] gun type unreadable: %s" % (info["gun_type_error"],))

    def shutdown(_signum, _frame):
        print("\n[INFO] Shutting down JEOL server.")
        microscope.mdp_hold_end(reason="server shutting down")
        socket.close(0)
        ctx.term()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    last_sample = float("-inf")
    while True:
        # Poll rather than block, so a held MDP whose client vanished is
        # released within a second of its lease expiring -- on this thread,
        # between requests, never concurrently with a PyJEM call. The same
        # tick acts on a watchdog stop and takes the watch port's sample.
        if not socket.poll(1000):
            last_sample = idle_tick(microscope, watch, last_sample)
            continue
        message = pickle.loads(socket.recv())
        reply = serve_one(microscope, message, lock, watch)
        # Protocol 4 is the newest every supported Python can read; PyJEM
        # documents 3.5-3.12, and an unpinned default would emit protocol 5
        # from a modern client that an older server cannot load.
        socket.send(pickle.dumps(reply, protocol=4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="nimbus JEOL RPC server")
    parser.add_argument(
        "--model",
        required=True,
        choices=_MODELS,
        help="which instrument this server is attached to",
    )
    parser.add_argument("--port", type=int, default=7002, help="ZMQ REP port")
    parser.add_argument(
        "--watch-port", type=int, default=None,
        help="the watchdog's status/stop port (default: --port + 1; 0 turns it off)",
    )
    parser.add_argument(
        "--watch-read", action="append", default=[],
        help=(
            "a read-only getter to sample for the watchdog, as Object.GetName "
            "(e.g. a VACUUM3 reading confirmed with `nimbus probe-currents "
            "--vacuum`). Repeatable. Only Get* names are accepted."
        ),
    )
    parser.add_argument(
        "--bind",
        default="*",
        help=(
            "interface address to listen on. Default '*' is every interface; "
            "on a multi-homed microscope PC give the address facing the "
            "control network so the server is not offered on instrument buses."
        ),
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="use PyJEM.offline stubs instead of the instrument",
    )
    parser.add_argument(
        "--ed-camera",
        default=None,
        help=(
            "the diffraction camera's name on THIS instrument, as the Detector "
            "Service GUI lists its kinds (e.g. TVCAM_B). Per-installation, not "
            "per model, which is why it is declared here rather than held as a "
            "constant in the client. get_attached_detector() cannot be used to "
            "discover it: that call returns ADF1 scan detectors and never "
            "lists a camera."
        ),
    )
    parser.add_argument(
        "--sightx-camera",
        default=None,
        help=(
            "the same diffraction camera's name in SightX (bottomCCD on the F200, "
            "where --ed-camera is TVCAM_B). Only needed for lut-4dstem "
            "--camera-cache, which also needs SightX open."
        ),
    )
    parser.add_argument(
        "--beam-camera",
        default=None,
        help=(
            "the camera that watches the fluorescent screen (TEM Center's "
            "'Large Screen Camera'), by the name its package lists -- expected "
            "'Screen Camera' in PyJEM.detector on the F200, not yet confirmed. "
            "Used by the nanobeam alignment to see the probe; without it the "
            "alignment falls back to the operator."
        ),
    )
    parser.add_argument(
        "--beam-camera-package",
        default="detector",
        choices=("detector", "detectorext", "sightx"),
        help=(
            "which PyJEM package opens --beam-camera. On the F200 the Large "
            "Screen Camera is expected as 'Screen Camera' in 'detector' "
            "(listed, never yet opened). Default: detector"
        ),
    )
    args = parser.parse_args()
    main(
        args.model,
        port=args.port,
        offline=args.offline,
        bind=args.bind,
        ed_camera=args.ed_camera,
        beam_camera=args.beam_camera,
        beam_camera_package=args.beam_camera_package,
        watch_port=args.watch_port,
        watch_reads=args.watch_read,
        sightx_camera=args.sightx_camera,
    )
