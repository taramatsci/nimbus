"""Every long experiment stops between steps on request (H-5, 2026-12-01).

The watchdog's stop file, or a caller's own flag, ends the particle loop, the
tilt series, a rastered EDS map and both 4D-STEM scans after the step in hand:
the data so far kept, the run marked incomplete, and why it stopped -- plus the
watchdog's own events -- written into the archive.
"""

from __future__ import annotations

import json
import time
import warnings

import numpy as np
import pytest

from nimbus.microscopes.mock import DetectorMockMicroscope, MockMicroscope
from nimbus.microscopes.specimen_sim import SpecimenPhantom
from nimbus.runs import watchdog as wd

SAMPLE = "fkf-au-20261201-01"


def _archive(tmp_path):
    """(complete, events, number of measurement events) of the packaged run."""
    import h5py

    (nxs,) = list(tmp_path.rglob("*.nxs"))
    with h5py.File(nxs, "r") as h:
        complete = bool(h["entry/nimbus/complete"][()])
        raw = h["entry/nimbus_events"].attrs.get("events") if "entry/nimbus_events" in h \
            else None
        steps = len([k for k in h["entry/measurement"] if k.startswith("event_")])
    events = json.loads(raw.decode() if isinstance(raw, bytes) else raw) if raw else []
    return complete, events, steps


def _stop_after(scope, method, n, root, reason="the data root is not writable"):
    """The watchdog asks for a stop during the ``n``-th call of ``method``."""
    original = getattr(scope, method)
    count = {"n": 0}

    def wrapped(*args, **kwargs):
        count["n"] += 1
        if count["n"] == n:
            wd.request_stop(root, reason)
            wd.Watchdog(root, say=lambda s: None)._log(
                {"event": "stop_requested", "reason": reason})
        return original(*args, **kwargs)

    setattr(scope, method, wrapped)


# --- the particle loop --------------------------------------------------------------------


def _loop(scope, tmp_path, **kw):
    from nimbus.experiments.multi_modal_particle.particle_loop import (
        run_particle_loop, survey_for_particles)

    survey = survey_for_particles(scope, survey_dwell=1e-6, shape=(128, 128))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_particle_loop(scope, sample_id=SAMPLE, survey=survey, eds_dwell=1.0,
                                 settle_seconds=0.0, data_root=tmp_path, **kw)


def test_the_particle_loop_stops_on_the_watchdogs_request(tmp_path):
    scope = MockMicroscope()
    scope.specimen = SpecimenPhantom()
    _stop_after(scope, "acquire_eds", 2, tmp_path)
    result = _loop(scope, tmp_path)
    assert len(result.acquisitions) == 2 and "not writable" in result.stopped
    complete, events, steps = _archive(tmp_path)
    assert complete is False and steps == 2
    kinds = [e["kind"] for e in events]
    assert "stopped" in kinds and "watchdog" in kinds
    (stopped,) = [e for e in events if e["kind"] == "stopped"]
    assert stopped["after_steps"] == 2 and "watchdog" in stopped["reason"]


def test_a_stop_file_from_before_the_run_is_ignored(tmp_path):
    wd.request_stop(tmp_path, "yesterday")
    data = json.loads(wd.stop_file(tmp_path).read_text())
    data["time_unix"] = time.time() - 3600
    wd.stop_file(tmp_path).write_text(json.dumps(data))
    scope = MockMicroscope()
    scope.specimen = SpecimenPhantom()
    result = _loop(scope, tmp_path)
    assert result.stopped is None and _archive(tmp_path)[0] is True


def test_a_callers_flag_stops_the_loop_too(tmp_path):
    scope = MockMicroscope()
    scope.specimen = SpecimenPhantom()
    asked = iter([False, False, False, True])
    result = _loop(scope, tmp_path, stop_requested=lambda: next(asked, True))
    assert len(result.acquisitions) == 3 and result.stopped == "the operator"


# --- the tilt series ------------------------------------------------------------------------


def test_the_tilt_series_stops_between_steps(tmp_path):
    from nimbus.experiments.tomography import run_tilt_series

    scope = MockMicroscope(rng=np.random.default_rng(0))
    _stop_after(scope, "acquire_haadf", 2, tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_tilt_series(scope, sample_id=SAMPLE,
                                 tilt_steps_radians=np.deg2rad([0, 2, 4, 6]).tolist(),
                                 shape=(16, 16), use_live_scan=True, settle_seconds=0,
                                 align=False, data_root=tmp_path)
    assert len(result.acquisitions) == 2 and result.stopped
    names = [n for n, _ in scope.calls]
    # Every start has its stop (teardown adds one more, as a safety net).
    assert names.count("start_live_scan") <= names.count("stop_live_scan")
    complete, _events, steps = _archive(tmp_path)
    assert complete is False and steps == 2


# --- a rastered EDS map ----------------------------------------------------------------------


def _map(scope, tmp_path, **kw):
    from nimbus.experiments.eds_map import run_eds_map

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_eds_map(scope, sample_id=SAMPLE, method="rastered", scan_shape=(3, 4),
                           eds_dwell=1.0, haadf_dwell=1e-6, haadf_shape=(32, 32),
                           data_root=tmp_path, **kw)


def test_a_rastered_map_stops_between_pixels_and_keeps_its_spectra(tmp_path):
    scope = MockMicroscope()
    _stop_after(scope, "acquire_eds", 5, tmp_path)
    eds_map = _map(scope, tmp_path)
    acquired = ~np.isnan(eds_map.cube).all(axis=2)
    assert int(acquired.sum()) == 5
    complete, events, _steps = _archive(tmp_path)
    assert complete is False and any(e["kind"] == "stopped" for e in events)


def test_a_map_stopped_before_its_first_spectrum_returns_nothing(tmp_path):
    assert _map(MockMicroscope(), tmp_path, stop_requested=lambda: True) is None


# --- both 4D-STEM scans -------------------------------------------------------------------------


def _scope4d():
    scope = DetectorMockMicroscope()
    scope.specimen = SpecimenPhantom()
    return scope


def test_a_lut_scan_called_from_python_honours_the_watchdog(tmp_path):
    from nimbus.experiments.lut_4dstem import run_lut_4dstem

    scope = _scope4d()
    _stop_after(scope, "acquire_ed_at", 6, tmp_path)
    result = run_lut_4dstem(scope, sample_id=SAMPLE, scan_shape=(4, 4), ed_exposure=0.05,
                            survey_dwell=1e-6, survey_shape=(200, 200), ed_image_size=3,
                            ed_binning=2, data_root=tmp_path, detector_settle_s=0.0)
    assert result.stopped and int(result.done.sum()) == 6
    assert any("stopped by watchdog:" in n for n in result.notes)
    assert scope.haadf_inserted and not scope.mdp_held          # the ordinary way out


def test_a_pointwise_scan_honours_the_watchdog(tmp_path):
    from nimbus.experiments.pointwise_4dstem import run_pointwise_4dstem

    scope = _scope4d()
    _stop_after(scope, "acquire_ed", 6, tmp_path)
    result = run_pointwise_4dstem(scope, sample_id=SAMPLE, scan_shape=(4, 4), step_m=10e-9,
                                  ed_exposure=0.05, survey_dwell=1e-6,
                                  survey_shape=(200, 200), ed_image_size=3, ed_binning=2,
                                  data_root=tmp_path, detector_settle_s=0.0)
    assert result.stopped and int(result.done.sum()) == 6
    assert _archive(tmp_path)[0] is False


# --- run_context on its own ----------------------------------------------------------------------


def test_without_a_data_root_only_the_callers_flag_can_stop():
    from nimbus.runs import run_context

    with run_context("t") as run:
        assert run.should_stop() is None
        run.add_stop(lambda: True)
        assert run.should_stop() == "the operator"


def test_a_broken_flag_is_not_a_stop():
    from nimbus.runs import run_context

    def broken():
        raise RuntimeError("flag unreadable")

    with run_context("t") as run:
        run.add_stop(broken)
        assert run.should_stop() is None
