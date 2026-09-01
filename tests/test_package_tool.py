"""``nimbus package`` — rescue a working store left without an archive."""

from __future__ import annotations

import numpy as np
import pytest

from nimbus.microscopes.types import HAADFFrame
from nimbus.runs.storage import ARCHIVE_NAME, STORE_NAME
from nimbus.tools.package import main

SAMPLE = "fkf-au-20260828-01"


def _frame():
    return HAADFFrame(image=np.zeros((8, 8)), pixel_size_m=1e-10, unit="m")


def _store(tmp_path, *, sample=True, failed=False, steps=2):
    from nimbus.nxem.sink import ZarrSink

    run_dir = tmp_path / "run-20260828T000000-abcdef"
    run_dir.mkdir()
    snapshot = (
        {"sample": {"identifier_sample": SAMPLE}, "timestamp_utc": "2026-08-28T00:00:00Z"}
        if sample
        else {}
    )
    sink = ZarrSink(run_dir / STORE_NAME)
    sink.open("run-20260828T000000-abcdef", snapshot)
    for i in range(steps):
        sink.append(i, {"haadf": _frame()})
    if failed:
        sink.mark_incomplete()
    sink.close()
    return run_dir


def _nxem(path):
    import h5py

    with h5py.File(path, "r") as handle:
        group = handle["entry/nimbus"]
        return int(group["complete"][()]), int(group["steps"][()])


def test_packages_a_stranded_store(tmp_path, capsys):
    run_dir = _store(tmp_path)
    assert not (run_dir / ARCHIVE_NAME).exists()

    assert main([str(run_dir / STORE_NAME)]) == 0
    assert (run_dir / ARCHIVE_NAME).exists()
    assert _nxem(run_dir / ARCHIVE_NAME) == (1, 2)
    assert SAMPLE in capsys.readouterr().out


def test_accepts_the_run_directory_too(tmp_path):
    """The run directory is what an operator has in front of them; the store is
    what the error messages name. Both should work."""
    run_dir = _store(tmp_path)
    assert main([str(run_dir)]) == 0
    assert (run_dir / ARCHIVE_NAME).exists()


def test_reports_that_a_crashed_store_did_not_finish(tmp_path, capsys):
    run_dir = _store(tmp_path, failed=True)
    assert main([str(run_dir)]) == 0
    assert "did not finish" in capsys.readouterr().out
    assert _nxem(run_dir / ARCHIVE_NAME)[0] == 0


def test_refuses_rather_than_inventing_a_sample_id(tmp_path, capsys):
    """An archive that cannot be tied to what it measured is not much of an
    archive, and guessing would be worse than asking."""
    run_dir = _store(tmp_path, sample=False)

    assert main([str(run_dir)]) == 2
    assert not (run_dir / ARCHIVE_NAME).exists()
    assert "--sample-id" in capsys.readouterr().out


def test_sample_id_override_rescues_a_store_without_one(tmp_path):
    run_dir = _store(tmp_path, sample=False)
    assert main([str(run_dir), "--sample-id", SAMPLE]) == 0
    assert (run_dir / ARCHIVE_NAME).exists()


def test_does_not_deposit(tmp_path, monkeypatch, capsys):
    """Rescuing is something you do while working out what happened. Quietly
    publishing a record of a run under diagnosis is not part of that."""
    called = []
    import nimbus.runs.storage as storage

    monkeypatch.setattr(
        storage, "deposit_run", lambda *a, **k: called.append(a) or None
    )

    run_dir = _store(tmp_path)
    assert main([str(run_dir)]) == 0
    assert not called
    assert "nimbus deposit" in capsys.readouterr().out


def test_missing_store_is_a_usage_error(tmp_path, capsys):
    assert main([str(tmp_path / "nope")]) == 2
    assert "no working store" in capsys.readouterr().out


def test_unreadable_store_is_reported_not_raised(tmp_path, capsys):
    broken = tmp_path / "run" / STORE_NAME
    broken.mkdir(parents=True)
    (broken / "zarr.json").write_text("this is not json{{{")

    assert main([str(broken)]) == 1
    assert "cannot read" in capsys.readouterr().out
