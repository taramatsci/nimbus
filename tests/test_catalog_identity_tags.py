"""Catalog tags that say which instrument made a record and who ran it.

On a Kadi instance shared by several instruments and other labs, "every F200
run" and "every run of mine" must be searches, and Kadi filters on tags. Both
tags come from the archive, not the session, so a record rebuilt weeks later
by ``nimbus deposit`` gets the same ones.
"""

from __future__ import annotations

import numpy as np
import pytest

from nimbus.catalog import (
    CatalogConfig,
    KadiCatalog,
    identity_tags,
    record_from_tree,
)
from nimbus.metadata.operator import (
    OPERATOR_ENV_VAR,
    OPERATOR_ID_ENV_VAR,
    USERS_FILE_ENV_VAR,
    parse_walltime,
    reset_warning_state,
    start_session,
    write_user,
)
from nimbus.metadata.sample import StaticSampleSource
from nimbus.metadata.snapshot import acquisition_metadata
from nimbus.microscopes.mock import MockMicroscope
from nimbus.nxem import build_nxem_tree

from .fake_kadi import FakeKadiManager

SAMPLE = "fkf-tio2-20260808-01"
MODEL = "entry.measurement.instrument.fabrication.model"
SITE = "entry.nimbus.measured_at_institute"
USER = "entry.user1.facility_user_id"


@pytest.fixture(autouse=True)
def _site(tmp_path, monkeypatch):
    from nimbus.metadata import operator as module

    for name in (OPERATOR_ENV_VAR, OPERATOR_ID_ENV_VAR):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(USERS_FILE_ENV_VAR, str(tmp_path / "users.json"))
    monkeypatch.setattr(module, "SESSION_PATH", tmp_path / "session.json")
    reset_warning_state()


def _record():
    source = StaticSampleSource({SAMPLE: {"atom_types": "Ti,O"}})
    mic = MockMicroscope(rng=np.random.default_rng(0))
    snap = acquisition_metadata(mic, sample_id=SAMPLE, parameters={},
                                sample_source=source)
    return record_from_tree(build_nxem_tree(snap), sample_id=SAMPLE,
                            run_id="run-1")


def test_a_logged_in_run_is_tagged_with_instrument_and_operator():
    write_user("tpm", {"name": "Tara Matsci", "email": "t@fkf.mpg.de"})
    start_session("tpm", parse_walltime("4h"))

    record = _record()

    assert record.extras[USER]["value"] == "tpm", "username not in the archive"
    assert "instrument:fkf-mock" in record.tags
    assert "operator:tpm" in record.tags


def test_without_a_username_there_is_no_operator_tag():
    """A name alone is free text; it is not turned into a tag."""
    with pytest.warns(RuntimeWarning):
        record = _record()
    assert not any(t.startswith("operator:") for t in record.tags)
    assert "instrument:fkf-mock" in record.tags


def test_the_operator_id_variable_supplies_the_username(monkeypatch):
    monkeypatch.setenv(OPERATOR_ENV_VAR, "Tara Matsci")
    monkeypatch.setenv(OPERATOR_ID_ENV_VAR, "tpm")
    assert "operator:tpm" in _record().tags


def test_an_illegal_operator_id_is_not_written(monkeypatch):
    """operator_directory() refuses it where it names a folder; here it is
    simply left out, because attribution never stops a run."""
    monkeypatch.setenv(OPERATOR_ENV_VAR, "Tara Matsci")
    monkeypatch.setenv(OPERATOR_ID_ENV_VAR, "Tara Matsci")
    record = _record()
    assert USER not in record.extras
    assert not any(t.startswith("operator:") for t in record.tags)


@pytest.mark.parametrize("model", ["unknown", "", None])
def test_an_unknown_model_gets_no_instrument_tag(model):
    """It would tag unrelated instruments alike."""
    extras = {MODEL: {"value": model}, SITE: {"value": "fkf"}}
    assert identity_tags(extras) == []


def test_tags_are_lower_case_and_work_without_a_site():
    assert identity_tags({MODEL: {"value": "F200"}}) == ["instrument:f200"]
    assert identity_tags({MODEL: {"value": "F200"}, SITE: {"value": "FKF"},
                          USER: {"value": "TPM"}}) == [
        "instrument:fkf-f200", "operator:tpm"]


def test_the_tags_reach_kadi():
    write_user("tpm", {"name": "Tara Matsci", "email": "t@fkf.mpg.de"})
    start_session("tpm", parse_walltime("4h"))
    manager = FakeKadiManager()
    record = _record()

    KadiCatalog(CatalogConfig(host="https://kadi.invalid"),
                manager=manager).upsert(record)

    tags = manager.records[record.identifier].get_tags()
    assert {"instrument:fkf-mock", "operator:tpm"} <= set(tags)
