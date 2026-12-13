"""Round-trip tests for the datasave save/load helpers.

The loader (``load_quantem``) is symmetric with the saver. Skipped if
quantem isn't installed.
"""

from __future__ import annotations

import numpy as np
import pytest

from nimbus.datasave import save as ds


def _synthetic():
    rng = np.random.default_rng(0)
    haadf = rng.random((16, 16))
    eds = rng.random(256)
    return haadf, eds


def test_quantem_round_trip(tmp_path):
    pytest.importorskip("quantem")
    haadf, eds = _synthetic()
    path = tmp_path / "acq.zip"

    ds.save_quantem(
        str(path),
        haadf_image=haadf,
        pixel_to_m=1e-9,
        eds_spectrum=eds,
        dispersion_ev=10.0,
        metadata={"note": "round-trip"},
        mode="w",
    )

    acq = ds.load_quantem(str(path))
    assert np.allclose(np.asarray(acq.haadf.array), haadf)
    assert np.allclose(np.asarray(acq.eds.array), eds)


# --- a failed write leaves nothing under the archive's name (H-5, 2026-11-30) -----------


class _Acq:
    """Stands in for quantem's container: writes a file, or fails partway."""

    fail = False

    def save(self, path, mode, store, compression_level):
        with open(path, "wb") as f:
            f.write(b"partial")
            if self.fail:
                raise OSError(28, "No space left on device")
            f.write(b" and complete")


def _save(monkeypatch, path, fail=False, mode="o"):
    monkeypatch.setattr(ds, "ThemisAcquisition", type("A", (_Acq,), {"fail": fail}))
    ds.save_quantem(str(path), metadata={}, mode=mode)


def test_a_complete_save_lands_under_its_name_and_leaves_no_temporary(tmp_path, monkeypatch):
    path = tmp_path / "acq.zip"
    _save(monkeypatch, path)
    assert path.read_bytes() == b"partial and complete"
    assert [p.name for p in tmp_path.iterdir()] == ["acq.zip"]


def test_a_failed_save_leaves_no_truncated_archive(tmp_path, monkeypatch):
    path = tmp_path / "acq.zip"
    with pytest.raises(OSError, match="No space"):
        _save(monkeypatch, path, fail=True)
    assert list(tmp_path.iterdir()) == []


def test_a_failed_overwrite_keeps_the_previous_archive(tmp_path, monkeypatch):
    path = tmp_path / "acq.zip"
    _save(monkeypatch, path)
    with pytest.raises(OSError):
        _save(monkeypatch, path, fail=True)
    assert path.read_bytes() == b"partial and complete"
    assert [p.name for p in tmp_path.iterdir()] == ["acq.zip"]


def test_mode_w_refuses_an_existing_archive(tmp_path, monkeypatch):
    path = tmp_path / "acq.zip"
    _save(monkeypatch, path)
    with pytest.raises(FileExistsError):
        _save(monkeypatch, path, mode="w")
