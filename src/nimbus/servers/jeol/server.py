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
import pickle
import signal
import sys

import zmq

from ..lutscan import point_lut
from ..runlock import RunLock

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
    "high_tension",
    "screen_current",
    "dwell_time",
    "detector_gain",
    "detector_offset",
    "eds_dead_time",
    "eds_input_count_rate",
    "eds_output_count_rate",
)


class JEOLControl:
    """Thin wrapper over PyJEM. One instance per server process."""

    def __init__(self, model, offline=False):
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
        self._tem3 = tem3
        self._detector_mod = det
        self._detectorext_mod = None if offline else detectorext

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
            "capabilities": self.capabilities(),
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

        if reasons:
            print("[INFO] capabilities not determined: %r" % (reasons,))
        return {"present": capabilities, "undetermined": reasons}

    def _probe_eds(self):
        from PyJEM import eds

        return bool(eds.acquisition.check_communication())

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

        read("magnification", lambda: float(self._eos.GetMagValue()[0]))
        read("probe", lambda: int(self._eos.GetSpotSize()))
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
        read("function_mode", lambda: str(self._eos.GetFunctionMode()[1]))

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
                    "%s was refused by the instrument: %r. The scan is most "
                    "likely in Ronchigram mode, where the imaging area cannot "
                    "be set; switch it to Scan. Continuing would block on "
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
                "PyJEM.detectorext is unavailable, so the MDP scan controller "
                "cannot be reached. EDS and any beam-positioned acquisition "
                "run through the MDP, not the TEM raster."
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
    _CURRENT_WORDS = ("current", "screen", "faraday", "dose")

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
        objects = {
            "Stage3": self._stage,
            "EOS3": self._eos,
            "Lens3": self._lens,
            "HT3": self._ht,
            "GUN3": self._gun,
            "Scan3": self._scan,
            "Detector3": self._det3,
            "Def3": self._def3,
        }

        findings = []
        for owner, obj in objects.items():
            for name in sorted(dir(obj)):
                if not name.startswith("Get"):
                    continue
                lowered = name.lower()
                if not any(word in lowered for word in self._CURRENT_WORDS):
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
                    entry["error"] = "needs arguments? %s: %s" % (
                        type(exc).__name__,
                        exc,
                    )
                except Exception as exc:
                    entry["error"] = "%s: %s" % (type(exc).__name__, exc)
                findings.append(entry)

        print("[INFO] discover_currents: %d candidate(s)" % len(findings))
        return {"findings": findings, "matched_on": list(self._CURRENT_WORDS)}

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

        return np.frombuffer(raw, dtype=np.dtype("<i2")).reshape((width, height))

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
        # works on one silently misbehaves on the other.
        self._require_ok(det.set_scanmode(0), "set_scanmode(0)")  # 0 = Scan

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
            self._require_ok(
                det.set_spotposition(X=col, Y=row),
                "set_spotposition(X=%d, Y=%d)" % (col, row),
            )

        return image, self._pixel_size_m(shape)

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

    def _wait_for_mdp_scan(self, det, points, dwell_us):
        """Wait one pass of the lookup table, then let the caller read.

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

        wait_s = expected_s * self._MDP_SCAN_MARGIN + self._MDP_SCAN_SETTLE_S
        print(
            "[INFO] MDP raster: %d points, expecting %.2fs "
            "(frame time %.2fs, points x dwell %.2fs); waiting %.2fs"
            % (points, expected_s, by_frame_time, by_points, wait_s)
        )
        time.sleep(wait_s)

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

        samples = np.frombuffer(raw, dtype="<i2")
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

        samples = np.frombuffer(raw, dtype="<i2")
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
        while time.monotonic() - started_at < hard_limit:
            status = (femtus.acquisition.get_status() or {}).get("Status", {})
            last = status or last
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
        "discover_currents",
        "lock_status",
    }
)


def _dispatch(microscope, msg, lock=None):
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
    elif instruction == "identify":
        return {"reply_message": "ok", "reply_data": microscope.identify()}
    elif instruction == "discover_currents":
        return {"reply_message": "ok", "reply_data": microscope.discover_currents()}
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


def main(model, port=7002, offline=False, bind="*"):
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

    microscope = JEOLControl(model, offline=offline)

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

    print("[INFO] JEOL server online at %s" % (address,))
    print("[INFO] declared model: %s%s" % (model, " (offline)" if offline else ""))
    print("[INFO] reported gun type: %r" % (info.get("gun_type"),))
    if info.get("gun_type_error"):
        print("[WARN] gun type unreadable: %s" % (info["gun_type_error"],))

    def shutdown(_signum, _frame):
        print("\n[INFO] Shutting down JEOL server.")
        socket.close(0)
        ctx.term()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    while True:
        message = pickle.loads(socket.recv())
        try:
            reply = _dispatch(microscope, message, lock)
        except Exception as exc:
            reply = {
                "reply_message": "error: %s: %s" % (type(exc).__name__, exc),
                "reply_data": None,
            }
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
    args = parser.parse_args()
    main(args.model, port=args.port, offline=args.offline, bind=args.bind)
