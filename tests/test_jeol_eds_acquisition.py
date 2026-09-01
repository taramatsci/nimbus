"""Point EDS through the MDP.

The sequence, established on the instrument over several failed attempts:

1. take the beam with the MDP
2. raster a HAADF through it — **this is the survey**
3. hand the position to FEMTUS as a Point region and let it acquire
4. give the beam back

Step 2 is what four earlier attempts were missing. FEMTUS refused Scan/Start
with ``{'Except': 'Survey live image is not available.'}``, and it does not mean
the TEM's live view — starting one of those changed nothing. It means the MDP's
own HAADF, and Region is a region *in that image*.

The failure mode throughout has been silence: a spectrum from the wrong place,
of the wrong duration, or of nothing at all archives exactly like a real one. So
these pin the order and the units rather than the return value.
"""

from __future__ import annotations

import contextlib

import numpy as np
import pytest

zmq = pytest.importorskip("zmq", reason="the server module imports pyzmq")

from nimbus.servers.jeol.server import JEOLControl  # noqa: E402


class _FakeEDS:
    def __init__(self, results=None):
        #: Successive ElapsedLiveTime readings, so a test can let an
        #: acquisition accumulate live time with no wall clock passing.
        self.live_times = []
        self.elapsed_live = 0.0
        self.status_read = False
        self.settings: dict | None = None
        self.result_id: str | None = None
        self._results = results if results is not None else {
            "Results": [{"Id": "clump-1", "DataType": "EDS_Line_WholeSpectrum"}],
            "Version": "2.0.0",
        }

    class _Acq:
        def __init__(self, outer):
            self._outer = outer

        def set_acquisition_settings(self, param):
            self._outer.settings = param
            return param

        def get_acquisition_result(self, id):
            self._outer.result_id = id
            return self._outer._results

        def get_acquisition_status(self):
            """The EDS status — where ElapsedLiveTime actually lives.

            Distinct from femtus.acquisition.get_status(), which reports
            SweepCount and ElapsedSeconds and has no live time at all. Reading
            live time off the scan status returned None on every poll.
            """
            outer = self._outer
            if outer.live_times:
                outer.elapsed_live = outer.live_times.pop(0)
            return {
                "AcquisitionRunning": True,
                "ElapsedLiveTime": outer.elapsed_live,
                "ElapsedRealTime": outer.elapsed_live * 12,
            }

        def get_detector_status(self):
            self._outer.status_read = True
            return {"Position": [3, -1, -1, -1], "MovingPosition": [0, -1, -1, -1]}

    @property
    def acquisition(self):
        return self._Acq(self)


class _FakeFemtus:
    def __init__(self, counts=(1, 2, 3, 4), start_reply=None, always_running=False,
                 raise_on_start=None):
        self.started: dict | None = None
        self.stopped = False
        self._always_running = always_running
        self._counts = counts
        self._raise_on_start = raise_on_start
        self.observer = None
        self.observed_at_start = None
        self.resolved_via = None
        self.clump_asked = None
        self.accessor_args = None
        self.start_reply = start_reply if start_reply is not None else {
            "AcquisitionID": "acq-uuid", "Version": "1.0.0"
        }

    class _Acq:
        def __init__(self, outer):
            self._outer = outer

        def start(self, param):
            self._outer.started = param
            if self._outer.observer is not None:
                self._outer.observed_at_start = self._outer.observer()
            if self._outer._raise_on_start:
                raise self._outer._raise_on_start
            return self._outer.start_reply

        def stop(self):
            self._outer.stopped = True
            # A stopped acquisition is not running. Leaving it "running" made
            # the settle-after-stop loop wait out its full timeout in every
            # test that stopped one.
            self._outer._always_running = False
            return {"Result": "OK"}

        def get_status(self):
            """The SCAN status: sweeps and elapsed wall clock, no live time.

            Measured on the F200: {'AcquisitionID', 'AcquisitionRunning',
            'SweepCount', 'ElapsedSeconds'}.
            """
            return {
                "Status": {
                    "AcquisitionRunning": self._outer._always_running,
                    "SweepCount": 1,
                    "ElapsedSeconds": 104.89,
                }
            }

        def get_settings(self):
            return {"Settings": [{"Region": {"Left": 863, "Top": 676}}]}

    @property
    def acquisition(self):
        return self._Acq(self)

    def get_graph_content(self, entity_id):
        """A spectrum is a graph. FEMTUS nests the Clump under Children, and
        the Clump has its own Id — the result Id is not it."""
        self.resolved_via = "get_graph_content"
        if entity_id != "clump-1":
            raise ConnectionError("404 The entity of ID is not found.")
        return {"Id": entity_id, "Children": [{"Clump": {"Id": "real-clump"}}]}

    def get_clump_num_array(self, clump_id):
        """Despite the name, a DESCRIPTION of the array, not the array.

        Measured on the F200: keys Dimensions, ElementCount, ElementSize,
        ElementType, IsEdited, MemoryLoadableSize, WholeSize.
        """
        self.clump_asked = clump_id
        if clump_id != "real-clump":
            raise ConnectionError("404 The entity of ID is not found.")
        return {
            "Dimensions": [len(self._counts)],
            "ElementCount": len(self._counts),
            "ElementSize": 4,
            "ElementType": "Int",
            "WholeSize": len(self._counts) * 4,
        }

    def get_clump_num_array_accessor(self, clump_id, start, end):
        self.accessor_args = (clump_id, start, end)
        import numpy as _np
        return _np.asarray(self._counts, dtype="<i4").tobytes()


class _MDP:
    """Records session entry and exit, and the calls made inside."""

    def __init__(self, granted=None):
        self.calls: list[str] = []
        self.enabled = False
        self.area = (512, 512)
        self.lut = []
        #: What the instrument reports back after a set_imaging_area request,
        #: when that differs from what was asked for.
        self.granted = granted


class _Ext:
    """The detectorext module: the LUT scan settings live here."""

    def __init__(self, owner):
        self.owner = owner

    def set_LUTscansetting(self, body):
        self.owner.calls.append("lut(%d)" % len(body["LUTScanSetting"]["LookUpTable"]))
        self.owner.lut = body["LUTScanSetting"]["LookUpTable"]
        return {"status": "OK"}


class _MDPDetector:
    """The detector handed out inside an MDP session."""

    def __init__(self, owner):
        self.owner = owner

    def set_exposuretime_value(self, value):
        self.owner.calls.append("exposure")
        return {"status": "OK"}

    def set_imaging_area(self, Width, Height):
        self.owner.calls.append(f"imaging_area({Width},{Height})")
        # The instrument may not take the request verbatim; ``granted`` is what
        # it then reports, which is what the decode must use.
        self.owner.area = self.owner.granted or (Width, Height)
        return {"status": "OK"}

    def get_detectorsetting(self):
        cols, rows = self.owner.area
        return {
            "ImagingArea": {"Width": cols, "Height": rows, "X": 0, "Y": 0},
            "LiveStatus": "LiveStopped",
            "scanMode": 0,
            "MdpEnable": True,
            "OutputImageInformation": {
                "ImageSize": {"Width": cols, "Height": rows},
                "DataBits": 16,
                "PixelsPerMeter": {"Horizontal": 5120.0, "Vertical": 5120.0},
            },
        }

    def set_scanmode(self, value):
        self.owner.calls.append(f"scanmode({value})")
        return {"status": "OK"}

    def livestart(self):
        self.owner.calls.append("livestart")

    def livestop(self):
        self.owner.calls.append("livestop")

    def get_detectorsetting(self):
        cols, rows = self.owner.area
        return {
            "ImagingArea": {"Width": cols, "Height": rows, "X": 0, "Y": 0},
            "LiveStatus": "LiveStopped",
            "ScanFrameTime": {"FrameTime50Hz": 1.0},
            "scanMode": 4,
            "MdpEnable": True,
            "OutputImageInformation": {
                "ImageSize": {"Width": cols, "Height": rows},
                "DataBits": 16,
                "PixelsPerMeter": {"Horizontal": 5120.0, "Vertical": 5120.0},
            },
        }

    def get_selectdata(self, start, end):
        """The MDP's own readout, one value per lookup-table point."""
        self.owner.calls.append("survey")
        return np.arange(end - start + 1, dtype="<i2").tobytes()


def _control(eds, femtus, mdp=None):
    control = JEOLControl.__new__(JEOLControl)
    control.model = "f200"
    control.offline = False
    control._EDS_POLL_INTERVAL_S = 0.0
    control._EDS_POLL_GRACE_S = 0.5
    control.mdp = mdp or _MDP()
    control._detectorext_mod = _Ext(control.mdp)
    # The raster wait is a real sleep sized from the instrument's own frame
    # time. Zeroed here: a unit suite that sleeps through a simulated 512x512
    # scan is a suite people stop running.
    control._MDP_SCAN_MARGIN = 0.0
    control._MDP_SCAN_SETTLE_S = 0.0
    control._pixel_size_m = (
        lambda shape, det=None, samples_per_field=1: 3.90625e-9
    )
    control.unblanked = False

    @contextlib.contextmanager
    def _session(channel=1, detector_name="HAADF"):
        control.mdp.enabled = True
        control.mdp.calls.append("mdp_on")
        try:
            yield _MDPDetector(control.mdp)
        finally:
            control.mdp.enabled = False
            control.mdp.calls.append("mdp_off")

    @contextlib.contextmanager
    def _unblanked():
        control.unblanked = True
        try:
            yield
        finally:
            control.unblanked = False

    control._mdp_session = _session
    control._beam_unblanked = _unblanked
    control.get_beam_blanked = lambda: control.reblanked_by_mdp
    control.set_beam_blanked = lambda blanked: (
        setattr(control, "reblanked_by_mdp", blanked) or blanked
    )
    #: Set by a test to simulate the MDP handover re-blanking the beam.
    control.reblanked_by_mdp = False
    return control


def _acquire(control, eds, femtus, fraction=(0.0, 0.0), dwell=5.0,
             monkeypatch=None, **kw):
    import sys
    import types

    module = types.ModuleType("PyJEM")
    module.eds, module.femtus = eds, femtus
    monkeypatch.setitem(sys.modules, "PyJEM", module)
    return control.acquire_eds(fraction, dwell, **kw)


# --- the sequence ---------------------------------------------------------


def test_the_survey_is_rastered_before_femtus_is_asked_to_acquire(monkeypatch):
    """The step four attempts were missing.

    FEMTUS's Region is a region in the MDP's own HAADF. Without one it refuses
    with 'Survey live image is not available' — which a TEM-side live scan does
    not satisfy, because that is a different controller's raster.
    """
    eds, femtus, mdp = _FakeEDS(), _FakeFemtus(), _MDP()
    femtus.observer = lambda: list(mdp.calls)

    _acquire(_control(eds, femtus, mdp), eds, femtus, monkeypatch=monkeypatch)

    assert "survey" in femtus.observed_at_start, "no survey before Scan/Start"


def test_the_survey_comes_back_with_the_spectrum(monkeypatch):
    """It is the image the spectrum's position refers to, so it belongs in the
    same result. An archive holding one without the other cannot say where the
    spectrum came from."""
    eds, femtus = _FakeEDS(), _FakeFemtus()
    counts, _d, _o, survey, pixel_size, _end = _acquire(
        _control(eds, femtus), eds, femtus, monkeypatch=monkeypatch
    )

    # Normalised to a real 1-D array by the server. The first spectrum this
    # path retrieved arrived as something numpy made 0-dimensional, which then
    # raised IndexError deep inside the NXem writer asking for shape[-1].
    assert list(counts) == [1, 2, 3, 4]
    assert counts.ndim == 1
    assert survey.shape == (512, 512)
    # The MDP survey now carries a real scale: its PixelsPerMeter is per
    # field, so the value is multiplied by the raster width. Measured against
    # the TEM raster at one field on 2026-08-24.
    assert pixel_size == 3.90625e-9


def test_the_mdp_is_held_during_the_acquisition_and_released_after(monkeypatch):
    eds, femtus, mdp = _FakeEDS(), _FakeFemtus(), _MDP()
    femtus.observer = lambda: mdp.enabled

    _acquire(_control(eds, femtus, mdp), eds, femtus, monkeypatch=monkeypatch)

    assert femtus.observed_at_start is True, "MDP not held during the acquisition"
    assert mdp.enabled is False, "MDP was left holding the scan"


def test_the_mdp_is_released_when_the_acquisition_fails(monkeypatch):
    """A stranded MDP hangs the next TEM-side acquisition on an instrument that
    looks healthy — a trip to the microscope rather than a re-run."""
    eds, mdp = _FakeEDS(), _MDP()
    femtus = _FakeFemtus(start_reply={"Version": "1.0.0"})   # no AcquisitionID

    with pytest.raises(RuntimeError, match="AcquisitionID"):
        _acquire(_control(eds, femtus, mdp), eds, femtus, monkeypatch=monkeypatch)

    assert mdp.enabled is False


def test_the_beam_is_unblanked_for_the_acquisition(monkeypatch):
    """A blanked beam gives an empty spectrum that archives like a real one."""
    eds, femtus = _FakeEDS(), _FakeFemtus()
    control = _control(eds, femtus)
    femtus.observer = lambda: control.unblanked

    _acquire(control, eds, femtus, monkeypatch=monkeypatch)

    assert femtus.observed_at_start is True
    assert control.unblanked is False


# --- position -------------------------------------------------------------


def test_the_position_is_a_fraction_of_the_field_not_metres(monkeypatch):
    """Metres would need a pixel calibration still open on this instrument, and
    pixels would tie the caller to a raster size it does not choose."""
    eds, femtus = _FakeEDS(), _FakeFemtus()
    _acquire(_control(eds, femtus), eds, femtus, fraction=(-1.0, -1.0),
             monkeypatch=monkeypatch, survey_shape=(512, 512))

    region = femtus.started["Region"]
    assert (region["Left"], region["Top"]) == (0, 0)


def test_the_centre_of_the_field_is_the_centre_of_the_survey(monkeypatch):
    eds, femtus = _FakeEDS(), _FakeFemtus()
    _acquire(_control(eds, femtus), eds, femtus, fraction=(0.0, 0.0),
             monkeypatch=monkeypatch, survey_shape=(101, 101))

    region = femtus.started["Region"]
    assert (region["Left"], region["Top"]) == (50, 50)


def test_the_region_is_a_single_point(monkeypatch):
    eds, femtus = _FakeEDS(), _FakeFemtus()
    _acquire(_control(eds, femtus), eds, femtus, monkeypatch=monkeypatch)

    region = femtus.started["Region"]
    assert region["Shape"] == "Point"
    assert region["Width"] == 1 and region["Height"] == 1


@pytest.mark.parametrize("bad", [(1.5, 0.0), (0.0, -2.0)])
def test_a_position_outside_the_field_is_refused_not_clipped(bad, monkeypatch):
    """A clipped position acquires from somewhere the caller did not ask for,
    and the archive still records what was requested."""
    eds, femtus = _FakeEDS(), _FakeFemtus()

    with pytest.raises(ValueError, match="outside"):
        _acquire(_control(eds, femtus), eds, femtus, fraction=bad,
                 monkeypatch=monkeypatch)


def test_the_imaging_area_is_set_so_the_region_space_is_known(monkeypatch):
    """Region is in MDP imaging-area pixels. Setting the area here is what makes
    that space known rather than inferred — the instrument's Left 863, Top 676
    was an MDP raster larger than the TEM scan it was compared against.
    """
    eds, femtus, mdp = _FakeEDS(), _FakeFemtus(), _MDP()
    _acquire(_control(eds, femtus, mdp), eds, femtus, monkeypatch=monkeypatch,
             survey_shape=(256, 256))

    assert "imaging_area(256,256)" in mdp.calls


# --- what is asked of FEMTUS ---------------------------------------------


def test_the_result_is_fetched_by_the_acquisition_id(monkeypatch):
    """A UUID string, not the status dict the original code passed."""
    eds, femtus = _FakeEDS(), _FakeFemtus()
    _acquire(_control(eds, femtus), eds, femtus, monkeypatch=monkeypatch)

    assert eds.result_id == "acq-uuid"


def test_a_requested_time_is_sent_as_a_duration(monkeypatch):
    """Measured on the F200, by parameter scan:

        dwell 5000, 10 sweeps  ->  66 counts in  4.4 s of acquisition
        dwell 5000, 100 sweeps -> 613 counts in 40   s

    So a sweep costs about 0.45 s regardless of a 5 ms dwell, and counts scale
    with sweeps at roughly 6.3 each. Dividing a requested time by the dwell —
    what this did before — asked for a thousand sweeps and six minutes when
    five seconds was meant.

    A sweep costs its overhead **plus the dwell at every point it visits**, so
    over one point 45 s buys 45/(0.45 + 0.09) = 83 sweeps, not 45/0.45. The
    dwell is 90 ms because that is the instrument's ceiling; it was 5000,
    which is 5 s and 55x over it, and so was never really dwelt at all.
    """
    eds, femtus = _FakeEDS(), _FakeFemtus()
    control = _control(eds, femtus)
    control._EDS_SECONDS_PER_SWEEP_SEED = 0.45   # as if already measured here

    _acquire(control, eds, femtus, dwell=45.0, monkeypatch=monkeypatch)

    conditions = femtus.started["Conditions"]
    assert conditions["DwellTime"] == 90, "the ceiling, not the old 5000"
    # A duration is now sent AS a duration: Count is seconds and the
    # instrument keeps the time, so no estimate of sweep cost is involved.
    assert conditions["CollectionMode"]["Mode"] == "Time"
    assert conditions["CollectionMode"]["Count"] == 45, "45 s, verbatim"


def test_a_map_budget_counts_the_dwell_at_every_point(monkeypatch):
    """The overhead-vs-per-point confusion, in the asking rather than the wait.

    A 256-point sweep at 5 ms costs 0.45 + 1.28 = 1.73 s, not 0.45 s. Dividing
    a 30-second budget by the bare overhead asked for 67 sweeps — nearly two
    minutes of work — and the map was stopped part-way with 236 counts. The
    wait function had been taught this; the sweep count had not.
    """
    eds, femtus = _FakeEDS(), _FakeFemtus()
    control = _control(eds, femtus)
    control._EDS_SECONDS_PER_SWEEP_SEED = 0.45

    import sys
    import types

    module = types.ModuleType("PyJEM")
    module.eds, module.femtus = eds, femtus
    monkeypatch.setitem(sys.modules, "PyJEM", module)
    control._femtus_acquire(
        femtus, eds,
        region={"Left": 0, "Top": 0, "Width": 16, "Height": 16,
                "Points": None, "Shape": "Rectangle"},
        dwell_s=300.0, detectors=["EDS"], label="map",
        points_per_sweep=256,
    )

    # 300 / (256 * (0.05 move + 0.09 dwell)) = 8.4. A map's cost is per POINT
    # throughout — placement as well as dwell — so the per-sweep startup that
    # governs a point spectrum does not appear here at all.
    assert femtus.started["Conditions"]["CollectionMode"]["Count"] == 8


def test_a_dwell_above_the_ceiling_is_warned_about(capsys, monkeypatch):
    """The ceiling is 90 ms, which the FEMTUS GUI itself enforces.

    Over-range values are the dangerous case: they are accepted and then
    collect nothing, so the run completes and the cube is the right shape and
    every pixel is zero.
    """
    eds, femtus = _FakeEDS(), _FakeFemtus()
    _acquire(_control(eds, femtus), eds, femtus, monkeypatch=monkeypatch,
             dwell_time_raw=50000, sweep_count=10)

    assert "collect nothing" in capsys.readouterr().out


def test_a_raw_dwell_is_sent_verbatim_with_the_given_sweeps(monkeypatch):
    """The experimentation knob stays exact: no arithmetic behind the
    operator's back while they are establishing what the instrument does."""
    eds, femtus = _FakeEDS(), _FakeFemtus()
    _acquire(_control(eds, femtus), eds, femtus, dwell=5.0, monkeypatch=monkeypatch,
             dwell_time_raw=5000, sweep_count=3)

    conditions = femtus.started["Conditions"]
    assert conditions["DwellTime"] == 5000
    assert conditions["CollectionMode"]["Count"] == 3


def test_an_explicit_sweep_count_is_a_floor_not_a_cap(monkeypatch):
    """Asking for more sweeps than the total implies must not be reduced."""
    eds, femtus = _FakeEDS(), _FakeFemtus()
    _acquire(_control(eds, femtus), eds, femtus, dwell=0.005,
             sweep_count=250, monkeypatch=monkeypatch)

    assert femtus.started["Conditions"]["CollectionMode"]["Count"] == 250


def test_not_endless(monkeypatch):
    """The vendor's own stop() says an Endless acquisition does not complete
    until stopped, which for an unattended run means never.

    A duration now goes as Mode="Time", which self-terminates — established on
    the instrument: requests of 2, 5 and 10 ran 16.38, 19.34 and 24.27 s, a
    slope of 0.986 s per unit. Either mode is fine; Endless is not.
    """
    eds, femtus = _FakeEDS(), _FakeFemtus()
    _acquire(_control(eds, femtus), eds, femtus, monkeypatch=monkeypatch)

    assert femtus.started["Conditions"]["CollectionMode"]["Mode"] in ("Sweep", "Time")


def test_spectrum_output_not_datacube(monkeypatch):
    """The instrument was found set to DataCube, which for one point returns a
    cube."""
    eds, femtus = _FakeEDS(), _FakeFemtus()
    _acquire(_control(eds, femtus), eds, femtus, monkeypatch=monkeypatch)

    assert eds.settings["EDSOutput"] == "Spectrum"
    assert eds.settings["EnableCubeExport"] is False


def test_only_the_spectrometer_is_asked_of_femtus(monkeypatch):
    """The survey is ours now, so FEMTUS is not asked to produce one."""
    eds, femtus = _FakeEDS(), _FakeFemtus()
    _acquire(_control(eds, femtus), eds, femtus, monkeypatch=monkeypatch)

    assert femtus.started["Detectors"] == ["EDS"]


# --- failures -------------------------------------------------------------


def test_a_refused_start_reports_what_was_sent(monkeypatch):
    """FEMTUS answers a bad request with a 400 and a one-line Except that does
    not say what it objected to. Each round trip to find out has cost a walk to
    the instrument."""
    eds = _FakeEDS()
    femtus = _FakeFemtus(raise_on_start=ConnectionError(
        "Http status= 400 content={'Except': 'Survey live image is not available.'}"
    ))

    with pytest.raises(RuntimeError) as excinfo:
        _acquire(_control(eds, femtus), eds, femtus, monkeypatch=monkeypatch)

    text = str(excinfo.value)
    assert "Survey live image" in text, "lost the instrument's own reason"
    assert "'Shape': 'Point'" in text, "did not report the region"


def test_an_acquisition_that_will_not_stop_is_stopped_and_its_data_kept():
    """Stopping is a normal ending, not a failure.

    The F200 kept AcquisitionRunning true 65 seconds after a 5 second dwell,
    and the vendor's own stop() says an Endless acquisition never completes
    until stopped. Raising discarded a real measurement and the specimen
    exposure that bought it.
    """
    eds = _FakeEDS()
    femtus = _FakeFemtus(always_running=True)
    control = _control(eds, femtus)
    # No wall clock to spare: the backstop fires immediately.
    control._EDS_REALTIME_FACTOR = 0.0
    control._EDS_POLL_GRACE_S = 0.0

    with pytest.MonkeyPatch.context() as mp:
        counts, _d, _o, _survey, _size, ending = _acquire(
            control, eds, femtus, dwell=0.0, monkeypatch=mp
        )

    assert femtus.stopped, "left the spectrometer running"
    assert list(counts) == [1, 2, 3, 4], "discarded the spectrum it had collected"
    assert ending == "stopped"


def test_an_acquisition_that_ends_on_its_own_says_so(monkeypatch):
    """The two endings are different measurements and the counts cannot say
    which is which."""
    eds, femtus = _FakeEDS(), _FakeFemtus()
    *_rest, ending = _acquire(_control(eds, femtus), eds, femtus,
                              monkeypatch=monkeypatch)

    assert ending == "completed"
    assert femtus.stopped is False


def test_a_result_with_no_spectrum_names_what_it_did_contain(monkeypatch):
    """Silence here would archive metadata as if it were a measurement."""
    eds = _FakeEDS(results={"Results": [{"Id": "x", "DataType": "EDS_CountLine"}]})
    femtus = _FakeFemtus()

    with pytest.raises(RuntimeError, match="EDS_CountLine"):
        _acquire(_control(eds, femtus), eds, femtus, monkeypatch=monkeypatch)


def test_the_energy_axis_is_still_reported_absent(monkeypatch):
    """Clump metadata carries CalibrationCoefficients, but its unit is
    unconfirmed. Reading it as eV would fabricate the axis this omits."""
    eds, femtus = _FakeEDS(), _FakeFemtus()
    _counts, dispersion, offset, _survey, _size, _end = _acquire(
        _control(eds, femtus), eds, femtus, monkeypatch=monkeypatch
    )

    assert dispersion is None and offset is None


# --- the area the instrument grants, not the one requested ---------------


def test_the_survey_is_rastered_by_lookup_table(monkeypatch):
    """Not snapshot_rawdata, which is the TEM-side one-shot.

    Under the MDP it returned a single line: a 512x512 imaging area whose
    OutputImageInformation.ImageSize came back {Width: 200, Height: 1}, which
    the operator saw in FEMTUS as "about two lines". The area was applied
    correctly; the readout was the wrong one.
    """
    eds, femtus, mdp = _FakeEDS(), _FakeFemtus(), _MDP()

    _c, _d, _o, survey, _size, _end = _acquire(
        _control(eds, femtus, mdp), eds, femtus, monkeypatch=monkeypatch,
        survey_shape=(64, 64),
    )

    assert survey.shape == (64, 64)
    assert "lut(4096)" in mdp.calls, "no lookup table was set"
    assert mdp.calls.index("livestart") < mdp.calls.index("survey")
    assert "livestop" in mdp.calls, "left the MDP rastering"


def test_the_table_and_the_readout_agree_on_length(monkeypatch):
    """get_selectdata is asked for exactly the points the table defines.

    Asking for a different range is how an image comes back reshaped from
    somebody else's raster.
    """
    eds, femtus, mdp = _FakeEDS(), _FakeFemtus(), _MDP()
    _acquire(_control(eds, femtus, mdp), eds, femtus, monkeypatch=monkeypatch,
             survey_shape=(32, 32))

    assert len(mdp.lut) == 1024


def test_a_short_read_reports_everything_known_about_it(monkeypatch):
    """Another round trip to the instrument to find out which cause it was has
    been expensive several times over, so the refusal carries all of it."""
    eds, femtus = _FakeEDS(), _FakeFemtus()
    mdp = _MDP()
    control = _control(eds, femtus, mdp)

    class _Short(_MDPDetector):
        def get_selectdata(self, start, end):
            return np.zeros(10, dtype="<i2").tobytes()

    import contextlib as _ctx

    @_ctx.contextmanager
    def _session(channel=1, detector_name="ADF1"):
        mdp.enabled = True
        try:
            yield _Short(mdp)
        finally:
            mdp.enabled = False

    control._mdp_session = _session

    with pytest.raises(RuntimeError) as excinfo:
        _acquire(control, eds, femtus, monkeypatch=monkeypatch,
                 survey_shape=(512, 512))

    text = str(excinfo.value)
    assert "10 samples" in text
    assert "LiveStatus" in text, "must say whether the scan had finished"
    assert "ImageSize" in text, "must say what shape the instrument reported"
    assert mdp.enabled is False, "stranded the MDP on a decode failure"


# --- the EDS detector's own readiness ------------------------------------


def test_the_detector_status_is_read_before_the_beam_is_taken(monkeypatch):
    """FEMTUS refuses a start with "EDS detector is not ready" when the
    spectrometer is not in place.

    Finding that out after the survey costs a scan and the specimen exposure
    that bought it, so the state is captured before the MDP session opens.
    """
    eds, femtus, mdp = _FakeEDS(), _FakeFemtus(), _MDP()
    femtus.observer = lambda: eds.status_read

    _acquire(_control(eds, femtus, mdp), eds, femtus, monkeypatch=monkeypatch)

    assert femtus.observed_at_start is True, "status not read before acquiring"


def test_a_refused_start_reports_the_detector_status(monkeypatch):
    """The status is reported, never interpreted.

    The Position encoding is undocumented, and guessing which integer means
    inserted would turn a clear vendor message into a wrong nimbus one.
    Inserting is on the no-touch list, so the operator acts on it either way.
    """
    eds = _FakeEDS()
    femtus = _FakeFemtus(raise_on_start=ConnectionError(
        "400 content={'Except': 'EDS: EDS detector is not ready.'}"
    ))

    with pytest.raises(RuntimeError) as excinfo:
        _acquire(_control(eds, femtus), eds, femtus, monkeypatch=monkeypatch)

    text = str(excinfo.value)
    assert "EDS detector is not ready" in text, "lost the vendor's own reason"
    assert "'Position': [3, -1, -1, -1]" in text, "did not report the status"
    assert "no-touch list" in text, "did not say who has to act"


# --- getting the numbers out ---------------------------------------------


def test_the_result_id_is_resolved_to_a_clump_before_reading_counts(monkeypatch):
    """get_acquisition_result returns a RESULT entity, not a clump.

    Calling get_clump_num_array on it answers 404 "The entity of ID is not
    found." on the real instrument. The numbers are one hop further in, behind
    whichever accessor owns that entity.
    """
    eds, femtus = _FakeEDS(), _FakeFemtus()
    _acquire(_control(eds, femtus), eds, femtus, monkeypatch=monkeypatch)

    assert femtus.resolved_via == "get_graph_content"
    assert femtus.clump_asked == "real-clump", "asked for the result id, not the clump"


def test_every_accessor_tried_is_reported_when_none_work(monkeypatch):
    """Another round trip to find out which hop was missing has cost most of
    two sessions."""
    class _Opaque(_FakeFemtus):
        def get_graph_content(self, entity_id):
            raise ConnectionError("404 The entity of ID is not found.")

    eds, femtus = _FakeEDS(), _Opaque()

    with pytest.raises(RuntimeError) as excinfo:
        _acquire(_control(eds, femtus), eds, femtus, monkeypatch=monkeypatch)

    text = str(excinfo.value)
    assert "get_graph_content" in text
    assert "404" in text, "lost the vendor's own reason"


def test_a_clump_is_found_however_it_is_nested():
    """FEMTUS nests a Clump under Children for a graph and directly for a data
    set. A path written for one shape finds nothing in the other, which is
    indistinguishable from an empty result."""
    from nimbus.servers.jeol.server import JEOLControl

    find = JEOLControl._find_clump_ids
    assert find({"Children": [{"Clump": {"Id": "a"}}]}) == ["a"]
    assert find({"Clump": {"Id": "b"}}) == ["b"]
    assert find({"Clump": {"Id": "c", "ClumpType": "Clump"}}) == ["c"]
    assert find({"nothing": 1}) == []


# --- the blanker across the MDP handover ---------------------------------


def test_the_blanker_is_rechecked_after_the_scan_is_handed_over(capsys, monkeypatch):
    """The unblank happens before set_mdp_enable(1).

    The first spectra came back empty with FEMTUS's own worksheet showing no
    counts, which is exactly what a beam blanked by the handover produces: an
    acquisition that runs, ends, and collects nothing, while the state read
    beforehand still says unblanked.
    """
    eds, femtus = _FakeEDS(), _FakeFemtus()
    _acquire(_control(eds, femtus), eds, femtus, monkeypatch=monkeypatch)

    out = capsys.readouterr().out
    assert "blanker before the EDS acquisition" in out, "never re-read the blanker"


def test_a_beam_reblanked_by_the_handover_is_unblanked_again(monkeypatch):
    eds, femtus = _FakeEDS(), _FakeFemtus()
    control = _control(eds, femtus)
    control.reblanked_by_mdp = True          # the handover blanked it

    femtus.observer = lambda: control.reblanked_by_mdp
    _acquire(control, eds, femtus, monkeypatch=monkeypatch)

    assert femtus.observed_at_start is False, "acquired through a blanked beam"


def test_a_blanker_that_will_not_unblank_refuses_rather_than_acquiring(monkeypatch):
    """A spectrum of nothing archives exactly like a real one."""
    eds, femtus = _FakeEDS(), _FakeFemtus()
    control = _control(eds, femtus)
    control.reblanked_by_mdp = True
    control.set_beam_blanked = lambda blanked: True    # refuses to unblank

    with pytest.raises(RuntimeError, match="will not unblank"):
        _acquire(control, eds, femtus, monkeypatch=monkeypatch)


# --- what the clump accessor actually returns ----------------------------


@pytest.mark.parametrize("returned", [7, 7.0, "spectrum"])
def test_a_scalar_from_the_clump_accessor_is_refused(returned):
    """It reached the NXem writer as a 0-d array and raised IndexError there.

    The accessor is named "num_array" but does not guarantee one, and a scalar
    dressed as a spectrum is worse than a refusal: it gets most of the way to
    an archive before anything notices.
    """
    from nimbus.servers.jeol.server import JEOLControl

    with pytest.raises(RuntimeError, match="scalar|non-numeric"):
        JEOLControl._as_counts(returned)


def test_a_dict_is_unwrapped_by_its_data_key():
    from nimbus.servers.jeol.server import JEOLControl

    assert list(JEOLControl._as_counts({"Data": [1, 2, 3]})) == [1, 2, 3]


def test_a_dict_with_no_data_key_reports_the_keys_it_had():
    """So the next run says how to read it instead of guessing a dtype."""
    from nimbus.servers.jeol.server import JEOLControl

    with pytest.raises(RuntimeError, match="Alpha"):
        JEOLControl._as_counts({"Alpha": 1, "Beta": 2})


def test_a_single_value_is_not_a_spectrum():
    from nimbus.servers.jeol.server import JEOLControl

    with pytest.raises(RuntimeError, match="channels"):
        JEOLControl._as_counts([42])


# --- the third hop: descriptor, then accessor ----------------------------


def test_the_descriptor_is_followed_to_the_accessor(monkeypatch):
    """get_clump_num_array does not return an array despite its name.

    On the F200 it returned {'Dimensions', 'ElementCount', 'ElementSize',
    'ElementType', 'IsEdited', 'MemoryLoadableSize', 'WholeSize'} — a
    description of an array. The values are behind
    get_clump_num_array_accessor, a third hop after the result entity and the
    clump.
    """
    eds, femtus = _FakeEDS(), _FakeFemtus()
    counts, *_ = _acquire(_control(eds, femtus), eds, femtus,
                          monkeypatch=monkeypatch)

    assert femtus.accessor_args is not None, "never reached the accessor"
    assert femtus.accessor_args[0] == "real-clump"
    assert list(counts) == [1, 2, 3, 4]


def test_a_single_is_a_float_not_an_int():
    """The bug that produced a 2048-channel spectrum summing to 2097152000.

    'Single' is .NET's name for a 32-bit float, and it is what the F200
    returns. An earlier version tested for "float" or "double" as substrings,
    which "Single" matches neither, so the buffer was read as int32. The
    giveaway was max=1065353216 — the int32 bit pattern of 1.0f.
    """
    from nimbus.servers.jeol.server import JEOLControl
    import numpy as _np

    descriptor = {"ElementSize": 4, "ElementType": "Single", "ElementCount": 3}
    assert JEOLControl._numpy_dtype_for(descriptor) == "<f4"

    raw = _np.asarray([1.0, 2.5, 0.0], dtype="<f4").tobytes()
    assert list(JEOLControl._as_counts(raw, descriptor=descriptor)) == [1.0, 2.5, 0.0]


@pytest.mark.parametrize(
    "name,size,expected",
    [("Single", 4, "<f4"), ("Double", 8, "<f8"), ("Int16", 2, "<i2"),
     ("UInt32", 4, "<u4"), ("Byte", 1, "<u1")],
)
def test_the_element_types_the_vendor_uses(name, size, expected):
    from nimbus.servers.jeol.server import JEOLControl

    assert JEOLControl._numpy_dtype_for(
        {"ElementType": name, "ElementSize": size}
    ) == expected


def test_an_unknown_element_type_refuses_rather_than_guessing():
    from nimbus.servers.jeol.server import JEOLControl

    with pytest.raises(RuntimeError, match="not a type this server knows"):
        JEOLControl._numpy_dtype_for({"ElementSize": 3, "ElementType": "Odd"})


def test_a_descriptor_that_contradicts_itself_is_refused():
    """A known name whose ElementSize disagrees means the mapping has drifted
    from the vendor's, and reading either way produces nonsense."""
    from nimbus.servers.jeol.server import JEOLControl

    with pytest.raises(RuntimeError, match="disagrees with itself"):
        JEOLControl._numpy_dtype_for({"ElementType": "Single", "ElementSize": 8})


def test_the_accessor_arguments_come_from_its_own_signature():
    """Guessing an offset-and-count convention wrong would return a slice of
    the spectrum with nothing saying so."""
    from nimbus.servers.jeol.server import JEOLControl

    one = JEOLControl._accessor_arguments(lambda clump_id: None, "c", 10)
    assert one == [("c",)]

    three = JEOLControl._accessor_arguments(
        lambda clump_id, start, end: None, "c", 10
    )
    assert three[0] == ("c", 0, 9)


# --- live time, not wall clock -------------------------------------------


def test_an_acquisition_that_finishes_is_not_treated_as_a_timeout(monkeypatch):
    """It DOES self-terminate, which two earlier versions assumed it did not.

    10 sweeps finished in 4.4 s and 100 in 40 s, both well inside their limits.
    It looked otherwise because the wait was sized from the requested dwell,
    and the cost of an acquisition is its sweeps.
    """
    eds, femtus = _FakeEDS(), _FakeFemtus()      # not always_running

    *_rest, ending = _acquire(_control(eds, femtus), eds, femtus, dwell=5.0,
                              monkeypatch=monkeypatch)

    assert ending == "completed"
    assert femtus.stopped is False, "stopped an acquisition that had finished"


def test_an_acquisition_that_never_accumulates_is_eventually_stopped(monkeypatch):
    """The wall-clock limit stays, as a backstop against a stall rather than
    as the normal ending."""
    eds = _FakeEDS()
    femtus = _FakeFemtus(always_running=True)
    control = _control(eds, femtus)
    control._EDS_REALTIME_FACTOR = 0.0
    control._EDS_POLL_GRACE_S = 0.0

    *_rest, ending = _acquire(control, eds, femtus, dwell=5.0,
                              monkeypatch=monkeypatch)

    assert ending == "stopped"
    assert femtus.stopped


def test_the_dead_time_ratio_is_reported(capsys, monkeypatch):
    """Live against real time is the one number that says whether a requested
    live time is achievable in a reasonable wall clock, and nothing else in
    this system reports it."""
    eds, femtus = _FakeEDS(), _FakeFemtus()
    _acquire(_control(eds, femtus), eds, femtus, monkeypatch=monkeypatch)

    out = capsys.readouterr().out
    assert "EDS reports live=" in out and "real=" in out
    assert "scan reports sweeps=" in out, "must report both statuses"


# --- the timing must not be one instrument's constant ---------------------


def test_the_seed_is_a_bound_and_is_replaced_by_measurement(monkeypatch):
    """0.45 s per sweep was one instrument, one magnification, one count rate.

    Nothing may depend on it being right elsewhere, so a measurement supersedes
    the seed as soon as one exists — and the safety factor is applied where a
    BOUND is wanted, not where an estimate is. One number cannot be
    conservative in both directions: inflating the cost of a sweep lengthens
    the stall limit (harmless) and shortens the acquisition (not).
    """
    eds, femtus = _FakeEDS(), _FakeFemtus()
    control = _control(eds, femtus)

    assert control._observed_seconds_per_sweep is None
    assert control._seconds_per_sweep() == control._EDS_SECONDS_PER_SWEEP_SEED

    control._note_sweep_cost(sweeps=100, wall_s=40.0)      # 0.4 s each

    assert control._observed_seconds_per_sweep == pytest.approx(0.4)
    assert control._seconds_per_sweep() == pytest.approx(0.4), (
        "the sweep count must use the estimate, or it under-collects"
    )
    assert control._seconds_per_sweep(bound=True) == pytest.approx(0.8), (
        "the stall limit must still allow for a slower sweep than any seen"
    )


def test_the_bound_only_ever_grows_within_a_session():
    """A single fast acquisition must not shrink the limit under a slower one.

    Sweep cost varies with magnification and count rate on the same
    instrument, so taking the fastest seen would truncate the next slow run.
    """
    from nimbus.servers.jeol.server import JEOLControl

    control = JEOLControl.__new__(JEOLControl)
    control._observed_seconds_per_sweep = None

    control._note_sweep_cost(sweeps=10, wall_s=10.0)     # 1.0 s each
    control._note_sweep_cost(sweeps=10, wall_s=1.0)      # 0.1 s each

    assert control._observed_seconds_per_sweep == pytest.approx(1.0)


def test_no_count_prediction_is_printed(capsys, monkeypatch):
    """Counts per sweep depend on the specimen, not the instrument. The 6.3
    this used to quote came from Au on carbon."""
    eds, femtus = _FakeEDS(), _FakeFemtus()
    _acquire(_control(eds, femtus), eds, femtus, dwell=5.0,
             monkeypatch=monkeypatch)

    assert "counts at the rate" not in capsys.readouterr().out


def test_a_dwell_above_the_ceiling_warns_but_does_not_refuse(monkeypatch):
    """One instrument's ceiling must not become every instrument's limit."""
    eds, femtus = _FakeEDS(), _FakeFemtus()
    counts, *_ = _acquire(_control(eds, femtus), eds, femtus,
                          monkeypatch=monkeypatch,
                          dwell_time_raw=50000, sweep_count=10)

    assert femtus.started["Conditions"]["DwellTime"] == 50000
    assert list(counts) == [1, 2, 3, 4], "refused instead of warning"


def test_a_point_budget_no_longer_guesses_at_all(capsys, monkeypatch):
    """The estimate is gone from the point path, not merely improved.

    It was seeded at 2.0 s, then 0.65, then 0.15, against a measured 0.027 s —
    wrong by up to two orders of magnitude, and a 30 s request collected for
    3.4 s. Asking the instrument to keep the time removes the question.
    """
    eds, femtus = _FakeEDS(), _FakeFemtus()
    control = _control(eds, femtus)
    assert control._observed_seconds_per_sweep is None

    _acquire(control, eds, femtus, dwell=45.0, monkeypatch=monkeypatch)

    out = capsys.readouterr().out
    assert "Mode='Time'" in out
    assert "nothing here estimates what a sweep costs" in out
    assert "GUESS" not in out, "a point budget must not guess"


def test_a_timed_instrument_does_not_warn(capsys, monkeypatch):
    """Once measured, the arithmetic means something and says nothing."""
    eds, femtus = _FakeEDS(), _FakeFemtus()
    control = _control(eds, femtus)
    control._observed_seconds_per_sweep = 0.25      # as if already measured

    _acquire(control, eds, femtus, dwell=45.0, monkeypatch=monkeypatch)

    assert "has not been timed yet" not in capsys.readouterr().out


def test_the_seed_never_decides_how_much_is_collected():
    """It sizes a stall limit, where being generous is safe on any vendor."""
    import inspect

    source = inspect.getsource(JEOLControl._wait_for_eds)
    assert "bound=True" in source, "the stall limit must use the bound"
    budget = inspect.getsource(JEOLControl._femtus_acquire).split("else:", 1)[1]
    assert "_EDS_SECONDS_PER_SWEEP_SEED" not in budget, (
        "a constant is deciding the sweep count again"
    )
