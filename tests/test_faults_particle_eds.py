"""H-5 fault injection: the particle loop and the EDS map (2026-11-30).

The two longest unattended runs. For each fault the real client raises:

- the original exception reaches the caller;
- the archive is packaged, says it is incomplete, and keeps what was taken;
- nothing is acquired again silently.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from nimbus.experiments.eds_map import run_eds_map
from nimbus.experiments.multi_modal_particle.particle_loop import (
    run_particle_loop, survey_for_particles)
from nimbus.microscopes import faults
from nimbus.microscopes.mock import MockMicroscope
from nimbus.microscopes.server_build import StaleServerError
from nimbus.microscopes.specimen_sim import SpecimenPhantom

SAMPLE = "fkf-au-20261130-01"
FAULTS = sorted(faults.MICROSCOPE_FAULTS)


def _expected(name: str):
    return {"stale_server": StaleServerError, "disconnect": ConnectionError,
            "operator_interrupt": KeyboardInterrupt}.get(name, RuntimeError)


def _scope() -> MockMicroscope:
    scope = MockMicroscope()
    scope.specimen = SpecimenPhantom()
    return scope


def _archive(tmp_path):
    """(complete, number of events) of the packaged archive."""
    import h5py

    (nxs,) = list(tmp_path.rglob("*.nxs"))
    with h5py.File(nxs, "r") as h:
        events = [k for k in h["entry/measurement"] if k.startswith("event_")]
        return bool(h["entry/nimbus/complete"][()]), len(events)


def _count(scope, name):
    return [n for n, _ in scope.calls].count(name)


def _raises(name, fn):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(_expected(name)):
            fn()


# --- the particle loop -------------------------------------------------------------------


def _survey(scope):
    return survey_for_particles(scope, survey_dwell=1e-6, shape=(128, 128))


def _loop(scope, tmp_path, survey, **kw):
    return run_particle_loop(scope, sample_id=SAMPLE, survey=survey, eds_dwell=1.0,
                             settle_seconds=0.0, data_root=tmp_path, **kw)


# A disconnect on the per-particle HAADF is retried (next test), so not here.
LOOP_CASES = [("acquire_eds", n) for n in FAULTS] + [
    ("acquire_haadf", n) for n in FAULTS if n != "disconnect"]


@pytest.mark.parametrize("method,name", LOOP_CASES)
def test_a_particle_loop_fault_keeps_the_particles_already_taken(tmp_path, name, method):
    scope = _scope()
    survey = _survey(scope)
    assert len(survey.particles_pixel) >= 4
    # 3 particles done; the 4th fails at its first attempt of ``method``.
    scope.inject(method, faults.MICROSCOPE_FAULTS[name](method), at=3)
    _raises(name, lambda: _loop(scope, tmp_path, survey))
    complete, events = _archive(tmp_path)
    assert complete is False and events == 3


def test_a_transient_haadf_fault_is_retried_and_logged_not_lost(tmp_path, caplog):
    """``with_retries`` covers the per-particle HAADF: a disconnect is transient."""
    scope = _scope()
    survey = _survey(scope)
    n = len(survey.particles_pixel)
    scope.inject("acquire_haadf", faults.disconnect(), at=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = _loop(scope, tmp_path, survey)
    assert len(result.acquisitions) == n
    assert _count(scope, "acquire_haadf") == 1 + n + 1      # survey, n, one retry
    assert _count(scope, "acquire_eds") == n                # the EDS was not repeated
    assert _archive(tmp_path) == (True, n)


def test_a_server_fault_is_not_retried(tmp_path):
    """An EOS fault is not transient: retrying it would re-expose the particle."""
    scope = _scope()
    survey = _survey(scope)
    scope.inject("acquire_haadf", faults.eos_error("acquire_haadf"), at=1)
    _raises("eos_error", lambda: _loop(scope, tmp_path, survey))
    assert _count(scope, "acquire_haadf") == 1 + 2           # survey, particle 0, the fault


@pytest.mark.parametrize("name", sorted(faults.DISK_FAULTS))
def test_a_particle_loop_disk_fault_raises_its_own_error(tmp_path, monkeypatch, name):
    from nimbus.nxem.sink import ZarrSink

    original, count = ZarrSink.append, {"n": 0}

    def append(self, step, payload):
        count["n"] += 1
        if count["n"] == 3:
            raise faults.DISK_FAULTS[name]()
        return original(self, step, payload)

    monkeypatch.setattr(ZarrSink, "append", append)
    scope = _scope()
    survey = _survey(scope)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(OSError) as raised:
            _loop(scope, tmp_path, survey)
    assert raised.value.strerror == faults.DISK_FAULTS[name]().strerror
    assert _count(scope, "acquire_eds") == 3                 # nothing after the failure
    assert _archive(tmp_path) == (False, 2)


# --- the EDS map -------------------------------------------------------------------------


def _map(scope, tmp_path, method, **kw):
    args = dict(sample_id=SAMPLE, scan_shape=(4, 5), haadf_dwell=1e-6, haadf_shape=(32, 32),
                data_root=tmp_path, method=method)
    if method == "native":
        args["eds_dwell_per_pixel"] = 5e-3
    else:
        args["eds_dwell"] = 1.0
    args.update(kw)
    return run_eds_map(scope, **args)


@pytest.mark.parametrize("name", FAULTS)
def test_a_native_map_fault_is_raised_and_archived_incomplete(tmp_path, name):
    scope = _scope()
    scope.inject("acquire_eds_map", faults.MICROSCOPE_FAULTS[name]("acquire_eds_map"))
    _raises(name, lambda: _map(scope, tmp_path, "native"))
    assert _archive(tmp_path) == (False, 0)
    assert _count(scope, "acquire_eds_map") == 1             # not retried


@pytest.mark.parametrize("name", FAULTS)
def test_a_rastered_map_fault_keeps_the_spectra_already_taken(tmp_path, name):
    scope = _scope()
    scope.inject("acquire_eds", faults.MICROSCOPE_FAULTS[name]("acquire_eds"), at=7)
    _raises(name, lambda: _map(scope, tmp_path, "rastered"))
    complete, events = _archive(tmp_path)
    assert complete is False and events == 1
    cube, done = _rastered_cube(tmp_path)
    assert int(done.sum()) == 7
    assert np.isnan(cube[~done]).all() and np.isfinite(cube[done]).all()


def _rastered_cube(tmp_path):
    import h5py

    (nxs,) = list(tmp_path.rglob("*.nxs"))
    with h5py.File(nxs, "r") as h:
        found = {}
        h.visititems(lambda name, obj: found.setdefault(name, obj[()])
                     if hasattr(obj, "shape") and getattr(obj, "ndim", 0) == 3 else None)
        cube = next(v for v in found.values() if v.shape[:2] == (4, 5))
    done = np.isfinite(cube).all(axis=2)
    return cube, done
