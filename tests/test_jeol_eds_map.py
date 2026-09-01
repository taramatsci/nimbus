"""The spectrum image, rastered by the external controller.

Point-by-point mapping on this instrument costs about 0.45 s per sweep and
needs many sweeps for usable counts — over five hours for a 32x32. Handing
FEMTUS a rectangle and letting it raster the grid is a different mechanism and
the only one likely to make mapping practical.

**This path has never run on hardware.** So the tests are about what happens
when the instrument does something unexpected, not about the happy case: a
plausible reshape of the wrong data is the failure that would reach an archive
looking like a map.
"""

from __future__ import annotations

import numpy as np
import pytest

zmq = pytest.importorskip("zmq", reason="the server module imports pyzmq")

from nimbus.servers.jeol.server import JEOLControl  # noqa: E402


# --- shaping the cube ----------------------------------------------------


def test_a_cube_is_shaped_rows_cols_channels():
    values = np.arange(4 * 5 * 8)
    cube = JEOLControl._reshape_cube(
        values, {"Dimensions": [4, 5, 8], "ElementCount": 160}, 4, 5
    )
    assert cube.shape == (4, 5, 8)


def test_the_channel_count_comes_from_the_data_not_the_request():
    """FEMTUS decides how many channels a spectrum has; the caller asks for a
    grid. Assuming 2048 and reshaping would fail loudly on a good day and
    silently on a bad one."""
    cube = JEOLControl._reshape_cube(np.arange(2 * 2 * 512), {}, 2, 2)
    assert cube.shape == (2, 2, 512)


def test_samples_that_do_not_divide_are_refused():
    """A cube built from the wrong layout looks like data and is not.

    The MDP survey already made this mistake once: a 512x512 request came back
    as 200 samples, and reshaping to what was asked for rather than what
    arrived is what the refusal exists to prevent.
    """
    # 97 into a 4x5 grid: 20 pixels, 4 channels each, 17 left over. 100 would
    # have divided cleanly into 5 channels and proved nothing.
    with pytest.raises(RuntimeError, match="do not divide"):
        JEOLControl._reshape_cube(np.arange(97), {"Dimensions": [97]}, 4, 5)


def test_an_empty_grid_is_refused():
    with pytest.raises(RuntimeError, match="non-empty grid"):
        JEOLControl._reshape_cube(np.arange(10), {}, 0, 5)


def test_the_descriptor_decides_the_shape_not_the_request():
    """The first real map returned Dimensions [1, 128, 128, 2048] while the
    caller had asked for 16x16 — because the region sent was the whole survey.

    An earlier version warned and then reshaped to the *requested* grid anyway,
    giving (16, 16, 131072): arithmetically valid and nonsense. The descriptor
    is what the instrument returned, so it wins.
    """
    cube = JEOLControl._reshape_cube(
        np.arange(128 * 128 * 4), {"Dimensions": [1, 128, 128, 4]}, 128, 128
    )
    assert cube.shape == (128, 128, 4)


def test_a_grid_the_instrument_did_not_map_is_an_error():
    """Not a warning. A cube reshaped to a shape the data does not have is
    indistinguishable from a real one."""
    with pytest.raises(RuntimeError, match="asked for a 16x16"):
        JEOLControl._reshape_cube(
            np.arange(128 * 128 * 4), {"Dimensions": [1, 128, 128, 4]}, 16, 16
        )


def test_a_leading_singleton_axis_is_dropped():
    """FEMTUS prefixes one; it carries no information."""
    cube = JEOLControl._reshape_cube(
        np.arange(2 * 3 * 4), {"Dimensions": [1, 2, 3, 4]}, 2, 3
    )
    assert cube.shape == (2, 3, 4)


def test_without_usable_dimensions_it_divides_and_says_so(capsys):
    cube = JEOLControl._reshape_cube(np.arange(36), {"Dimensions": [36]}, 3, 3)

    assert cube.shape == (3, 3, 4)
    assert "no 3-D Dimensions" in capsys.readouterr().out


# --- choosing the right product ------------------------------------------


class _Femtus:
    def __init__(self, counts):
        self._counts = counts
        self.asked = None

    def get_data_set(self, entity_id):
        self.asked = entity_id
        return {"Clump": {"Id": "clump-" + entity_id}}

    def get_clump_num_array(self, clump_id):
        return {"ElementType": "Single", "ElementSize": 4,
                "ElementCount": len(self._counts), "Dimensions": [2, 2, 3]}

    def get_clump_num_array_accessor(self, clump_id):
        return np.asarray(self._counts, dtype="<f4").tobytes()


def _control():
    control = JEOLControl.__new__(JEOLControl)
    return control


def test_a_cube_is_chosen_over_an_integrated_image():
    """A DataCube acquisition returns several products. Taking the first would
    return a picture where a spectrum image was asked for — and a 2D image
    integrated along energy is exactly what EnableCubeExport=False produces.
    """
    femtus = _Femtus(list(range(12)))
    result = {"Results": [
        {"Id": "image", "DataType": "EDS_Map_Image"},
        {"Id": "cube", "DataType": "EDS_DataCube"},
    ]}

    counts, _descriptor = _control()._spectrum_from_result(
        femtus, result, want_cube=True
    )
    assert femtus.asked == "cube", "took the integrated image"
    assert len(counts) == 12


def test_a_point_acquisition_still_takes_the_spectrum():
    femtus = _Femtus(list(range(12)))
    result = {"Results": [
        {"Id": "line", "DataType": "EDS_CountLine"},
        {"Id": "spec", "DataType": "EDS_Point_WholeSpectrum"},
    ]}

    _control()._spectrum_from_result(femtus, result, want_cube=False)
    assert femtus.asked == "spec"


def test_a_cube_request_falls_back_to_a_spectrum_product():
    """FEMTUS may name a cube something this does not anticipate. The
    descriptor will say what it really is, so a fallback beats refusing."""
    femtus = _Femtus(list(range(12)))
    result = {"Results": [{"Id": "x", "DataType": "EDS_Line_WholeSpectrum"}]}

    _control()._spectrum_from_result(femtus, result, want_cube=True)
    assert femtus.asked == "x"


def test_a_result_with_nothing_usable_names_what_it_had():
    femtus = _Femtus([])
    result = {"Results": [{"Id": "x", "DataType": "EDS_CountLine"}]}

    with pytest.raises(RuntimeError, match="EDS_CountLine"):
        _control()._spectrum_from_result(femtus, result, want_cube=True)


# --- what a map sweep costs ----------------------------------------------


def test_a_sweep_costs_its_overhead_once_not_once_per_point():
    """The bug that turned a 26-second map into a 6.4-hour wait.

    The measured 0.45 s is what a sweep costs to *start*. Multiplying it by the
    point count made a 16x16 map at 15 sweeps expect 7680 s, so the limit was
    23045 s — and the operator noticed only because it was visibly slower than
    the 128x128 run it replaced.
    """
    control = JEOLControl.__new__(JEOLControl)
    control._observed_seconds_per_sweep = None
    control._EDS_SECONDS_PER_SWEEP_SEED = 2.0

    overhead = control._seconds_per_sweep()
    points, dwell_per_point, sweeps = 16 * 16, 5000 / 1e6, 15

    per_sweep = overhead + points * dwell_per_point
    assert per_sweep < 4.0, "a sweep must not cost overhead x points"
    assert sweeps * per_sweep < 60.0, (
        "a 16x16 map at 15 sweeps is under a minute of work"
    )


def test_the_measured_cost_excludes_the_dwell():
    """Otherwise the bound inflates every run.

    _note_sweep_cost records what a sweep cost to start. Folding the dwell into
    it would make the next map's estimate grow with the last map's size.
    """
    control = JEOLControl.__new__(JEOLControl)
    control._observed_seconds_per_sweep = None

    # 10 sweeps, 100 points, 5 ms each = 5 s of dwell; 4 s of overhead.
    control._note_sweep_cost(10, 9.0 - 10 * 100 * 0.005)

    assert control._observed_seconds_per_sweep == pytest.approx(0.4)


def test_the_settings_mode_is_not_the_payload_mode():
    """Two fields named CollectionMode, two different enums.

    ``eds.acquisition.set_acquisition_settings`` takes
    ``EdsAcquisitionLibrary.Acquisitions.CollectionMode``; the acquisition
    payload's ``Conditions.CollectionMode.Mode`` takes "Sweep". Driving the
    first from the second earned an HTTP 400 on the instrument —

        JSON parsing error: The JSON value could not be converted to
        JEOL.FEMTUS...Acquisitions.CollectionMode. Path: $.CollectionMode

    — so "Sweep" is not a member there. Pinned because the mistake is one
    rename away from returning, and it only fails on hardware.
    """
    assert JEOLControl._EDS_SETTINGS_COLLECTION_MODE == "LiveTime"
    assert JEOLControl._EDS_SETTINGS_COLLECTION_MODE != "Sweep"


def test_a_single_started_sweep_is_not_a_sweep_measurement():
    """SweepCount 1 means the first sweep began, not that it finished.

    Dividing the whole wait by 1 measures how long we were willing to wait.
    It did: 200.5s recorded from one unfinished sweep on 2026-08-25, after
    which the bound was 401s for every acquisition on that server, point
    spectra included.
    """
    control = _control()
    control._observed_seconds_per_sweep = None
    control._note_sweep_cost(1, 200.5)
    # The guard lives in _wait_for_eds, so _note_sweep_cost itself still
    # records; what must hold is that one sweep never reaches it.
    import inspect

    source = inspect.getsource(control._wait_for_eds)
    assert "if done >= 2:" in source, "one started sweep must not be recorded"


def test_only_documented_collection_modes_are_sent():
    """A bad value is refused with an HTTP 400 *after* the survey is taken."""
    assert JEOLControl._EDS_SETTINGS_COLLECTION_MODES == ("LiveTime", "RealTime")
    assert (
        JEOLControl._EDS_SETTINGS_COLLECTION_MODE
        in JEOLControl._EDS_SETTINGS_COLLECTION_MODES
    )


def test_an_explicit_budget_overrides_the_sweep_model():
    """A run bounded by the model cannot be used to test the model.

    Two 8x8 probe maps on 2026-08-25 were stopped after ~12s by an estimate
    derived from the per-point cost they existed to measure, and both came
    back with an entirely empty cube. The override breaks that circularity.
    """
    import inspect

    source = inspect.getsource(JEOLControl._wait_for_eds)
    assert "if timeout_s is not None:" in source
    assert "hard_limit = float(timeout_s)" in source
    for fn in (JEOLControl._wait_for_eds, JEOLControl._femtus_acquire,
               JEOLControl.acquire_eds_map):
        assert "timeout_s" in inspect.signature(fn).parameters, fn.__name__


def test_a_map_dwell_is_milliseconds_and_cannot_round_to_zero():
    """Measured, not documented. See _EDS_MAP_DWELL_PER_SECOND.

    500 reached 13 of 64 pixels in 11s; 5000 reached none in the same window.
    Microseconds cannot produce that difference, because 500us and 5000us are
    4.5ms apart and each pixel costs 846ms.
    """
    assert JEOLControl._EDS_MAP_DWELL_PER_SECOND == 1e3
    # 0.5 ms would round to DwellTime 0 — no dwell at all.
    control = _control()
    with pytest.raises(ValueError, match="milliseconds"):
        control.acquire_eds_map(
            (8, 8), None, 7.0, (128, 128), dwell_per_pixel_s=5e-4
        )


def test_a_map_pays_its_overhead_at_every_point():
    """256 pixels cost ~90s of positioning however short the dwell.

    The one-overhead-per-sweep model came from point spectra, where there is
    only one point and the difference cannot appear.
    """
    import inspect

    source = inspect.getsource(JEOLControl._wait_for_eds)
    assert "if points > 1:" in source
    assert "_seconds_per_point(bound=True)" in source


def test_a_map_dwell_above_the_ceiling_is_refused():
    """Refused on the seconds path, where an operator is not experimenting.

    The verbatim dwell_time_raw knob still warns and sends, so one
    instrument's ceiling does not become every instrument's limit.
    """
    control = _control()
    with pytest.raises(ValueError, match="90 ms ceiling"):
        control.acquire_eds_map(
            (8, 8), None, 7.0, (128, 128), dwell_per_pixel_s=5.0
        )


def test_the_energy_axis_is_chosen_by_unit_not_by_position():
    """A cube reports three coefficients; only one is energy.

    Measured on the F200: a spectrum carries one keV coefficient, a cube
    carries [Nanometer, Nanometer, keV] for (rows, cols, channels). Taking
    index 0 works on the spectrum and silently scales a cube's energy axis in
    nanometres.
    """
    spectrum = [{"Scale": 0.01, "Offset": 0, "Unit": "keV"}]
    cube = [
        {"Scale": 39.0625, "Offset": 0, "Unit": "Nanometer"},
        {"Scale": 39.0625, "Offset": 0, "Unit": "Nanometer"},
        {"Scale": 0.01, "Offset": 0, "Unit": "keV"},
    ]
    for coeffs in (spectrum, cube):
        dispersion, offset = JEOLControl._energy_calibration_ev(coeffs)
        assert dispersion == pytest.approx(10.0), "10 eV per channel"
        assert offset == pytest.approx(0.0)

    # Nothing usable -> honest nulls, not a fabricated axis.
    assert JEOLControl._energy_calibration_ev(
        [{"Scale": 39.0625, "Offset": 0, "Unit": "Nanometer"}]
    ) == (None, None)
    assert JEOLControl._energy_calibration_ev([]) == (None, None)


def test_the_calibration_is_found_wherever_it_sits():
    """Searched, not indexed — the key is at a different depth per content."""
    payload = {"Clump": {"Information": {"MeasurementInformation": {
        "CalibrationCoefficients": [{"Scale": 0.01, "Offset": 0, "Unit": "keV"}]
    }}}}
    found = JEOLControl._find_calibration(payload)
    assert len(found) == 1
    path, coeffs = found[0]
    assert path.endswith("MeasurementInformation.CalibrationCoefficients")
    assert JEOLControl._energy_calibration_ev(coeffs)[0] == pytest.approx(10.0)


def test_a_stale_calibration_cannot_leak_into_the_next_acquisition():
    """Reset per acquisition: plausible, wrong and undetectable otherwise."""
    import inspect

    source = inspect.getsource(JEOLControl._femtus_acquire)
    assert "self._last_energy_calibration = None" in source


def test_a_map_does_not_teach_a_point_spectrum_what_a_sweep_costs():
    """Measured in one session, 2026-08-25, and it starved the spectrum.

        map    1 sweep of 256 points   9.2 s
        point  2 sweeps of 1 point     3.1 s

    The map's 9.2 s was recorded as "a sweep costs 9.2 s", the bound doubled
    to 18.4 s, and the next point spectrum divided its 30 s budget by that to
    get 2 sweeps: 180 ms of dwell and 8 counts, from a request for thirty
    seconds.
    """
    control = _control()
    control._observed_seconds_per_point = None
    control._observed_seconds_per_sweep = None

    # A map teaches the per-point cost and leaves the per-sweep bound alone.
    control._note_sweep_cost(1, 9.2, points=256)
    assert control._observed_seconds_per_point == pytest.approx(9.2 / 256)
    assert control._observed_seconds_per_sweep is None, "a map answered for a point"

    # A point spectrum teaches the startup and leaves the per-point figure be.
    control._note_sweep_cost(2, 3.1, points=1)
    assert control._observed_seconds_per_sweep == pytest.approx(1.55)
    assert control._observed_seconds_per_point == pytest.approx(9.2 / 256)


def test_a_map_budget_still_goes_by_sweeps():
    """Time mode is used for a point spectrum only, deliberately.

    Whether Mode="Time" means a total across the grid or a duration at every
    pixel is untested, and the difference on a 16x16 is 256x. The mode that is
    understood is used until the other one has been measured.
    """
    import inspect

    source = inspect.getsource(JEOLControl._femtus_acquire)
    assert 'if points == 1 and int(sweep_count) <= 1:' in source
    assert 'collection_mode = "Time"' in source


def test_time_mode_count_is_seconds():
    """Measured on the F200, 2026-08-26.

        Count  2 -> 16.38 s     Count  5 -> 19.34 s     Count 10 -> 24.27 s

    A least-squares fit gives 0.986 s per unit on a fixed 14.4 s of setup, so
    Count is seconds and the acquisition self-terminates. The setup allowance
    is a stall bound only and is deliberately several times the measurement.
    """
    assert JEOLControl._EDS_SETUP_BOUND_S >= 14.4 * 2


def test_time_mode_never_teaches_a_sweep_cost():
    """In Time mode ``sweeps`` is a duration, not a count.

    A ten-second acquisition recorded "2.362s per sweep" — 23.6 s divided by
    10 seconds misread as 10 sweeps — and that figure then bounded every later
    sweep-mode run on the same server.
    """
    import inspect

    source = inspect.getsource(JEOLControl._wait_for_eds)
    guard = source.index('if str(mode) != "Time":')
    record = source.index("self._note_sweep_cost(")
    assert guard < record, "a duration can still be recorded as a sweep count"
    # ...and the guard must be the thing immediately protecting it.
    assert record - guard < 400


def test_time_mode_reports_seconds_not_sweeps():
    """The log said "10 sweeps" for a ten-second acquisition."""
    import inspect

    source = inspect.getsource(JEOLControl._wait_for_eds)
    assert "s of collection over" in source
