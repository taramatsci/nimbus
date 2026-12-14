"""A point run archives what it was asked to do, and a workflow's own decisions (2026-12-13).

Until then the snapshot's ``parameters`` reached no archive field outside the
4D-STEM datacube, so a point or particle run could not be replayed.
"""

from __future__ import annotations

import json

import h5py
import pytest

from nimbus.experiments.point_eds import run_point_eds
from nimbus.microscopes.mock import MockMicroscope


@pytest.fixture(autouse=True)
def _no_catalog(monkeypatch):
    monkeypatch.delenv("NIMBUS_CATALOG_HOST", raising=False)


def _parameters(tmp_path):
    (nxs,) = list(tmp_path.rglob("*.nxs"))
    with h5py.File(nxs) as f:
        return json.loads(f["entry/nimbus/run_parameters"][()])


def test_the_callers_decisions_and_the_settle_are_archived(tmp_path):
    run_point_eds(MockMicroscope(), sample_id="fkf-au-20261213-01",
                  beam_position_m=(1e-9, 2e-9), eds_dwell=0.01, shape=(32, 32),
                  data_root=str(tmp_path), settle_s=0.01,
                  extra_parameters={"particle": {"index": 3, "row": 12.5}, "order": (0, 1)})
    params = _parameters(tmp_path)
    assert params["caller"] == {"particle": {"index": 3, "row": 12.5}, "order": [0, 1]}
    assert params["settle_s"] == 0.01 and params["eds_dwell_s"] == 0.01
    assert params["beam_position_m"] == [1e-9, 2e-9]


def test_without_extra_parameters_caller_is_null(tmp_path):
    run_point_eds(MockMicroscope(), sample_id="fkf-au-20261213-01",
                  beam_position_m=(0.0, 0.0), eds_dwell=0.01, shape=(32, 32),
                  data_root=str(tmp_path))
    params = _parameters(tmp_path)
    assert params["caller"] is None and params["settle_s"] == 0.0


def test_parameters_that_are_not_json_are_refused_before_the_column(tmp_path):
    scope = MockMicroscope()
    with pytest.raises(TypeError):
        run_point_eds(scope, sample_id="fkf-au-20261213-01", beam_position_m=(0.0, 0.0),
                      eds_dwell=0.01, data_root=str(tmp_path),
                      extra_parameters={"bad": object()})
    assert not list(tmp_path.rglob("*.nxs"))


def test_a_negative_settle_is_refused():
    with pytest.raises(ValueError, match="settle_s"):
        run_point_eds(MockMicroscope(), sample_id="fkf-au-20261213-01",
                      beam_position_m=(0.0, 0.0), eds_dwell=0.01, settle_s=-1)
