"""The smallest complete acquisition, end to end against the mock.

What is worth asserting here is not that it runs — that is easy — but the
three things that have actually gone wrong in this package: an archive that
contains metadata and no data, a failed run that reports itself as finished,
and a physical motion that leaves no trace.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from nimbus.experiments.single_frame import run_single_frame
from nimbus.microscopes.mock import MockMicroscope
from nimbus.runs.storage import ARCHIVE_NAME, MANIFEST_NAME, STORE_NAME

pytest.importorskip("zarr", reason="the working store needs zarr>=3")
pytest.importorskip("h5py")

SAMPLE = "fkf-au-20260819-01"


def _manifest(directory):
    return json.loads((directory / MANIFEST_NAME).read_text())


# --- the happy path -------------------------------------------------------


def test_a_run_produces_all_three_artifacts(tmp_path):
    result = run_single_frame(
        MockMicroscope(), sample_id=SAMPLE, shape=(64, 64), data_root=tmp_path
    )

    assert result.directory == tmp_path / SAMPLE / result.run_id
    assert (result.directory / STORE_NAME).is_dir()
    assert (result.directory / ARCHIVE_NAME).is_file()
    assert (result.directory / MANIFEST_NAME).is_file()
    assert result.archive == result.directory / ARCHIVE_NAME


def test_the_archive_contains_the_frame_that_was_acquired(tmp_path):
    """**The defect this package has actually shipped.**

    An experiment wrote one payload key and the sink read another, so every
    real run archived metadata and no data — and the ``.nxs`` still validated,
    because NXem requires no modality. Asserting the file exists would not
    have caught it. Asserting the pixels match does.
    """
    import h5py

    result = run_single_frame(
        MockMicroscope(rng=np.random.default_rng(0)),
        sample_id=SAMPLE,
        shape=(64, 64),
        data_root=tmp_path,
    )

    found = {}
    with h5py.File(result.archive, "r") as handle:
        handle.visititems(
            lambda name, obj: found.__setitem__(name, obj[...])
            if isinstance(obj, h5py.Dataset) and len(getattr(obj, "shape", ())) == 2
            else None
        )

    assert found, "no 2D dataset in the archive — the frame was lost"
    path, stored = next(iter(found.items()))
    assert "image" in path
    np.testing.assert_array_equal(stored, result.haadf.image)


def test_the_manifest_describes_the_run_without_opening_hdf5(tmp_path):
    """Its whole purpose: let a catalog sweep enumerate runs cheaply."""
    result = run_single_frame(
        MockMicroscope(), sample_id=SAMPLE, shape=(64, 64), data_root=tmp_path
    )
    manifest = _manifest(result.directory)

    assert manifest["run_id"] == result.run_id
    assert manifest["sample_id"] == SAMPLE
    assert manifest["experiment"] == "single_frame"
    assert manifest["complete"] is True
    assert manifest["files"]["store"] == STORE_NAME
    assert manifest["files"]["archive"] == ARCHIVE_NAME
    # The preview is listed only when one was actually written, so a sweep
    # never points at a file that is not there.
    assert manifest["files"].get("preview") == "preview.png"
    assert manifest["instrument_model"] == "mock"
    assert manifest["started_utc"]


def test_runs_on_one_sample_gather_under_it(tmp_path):
    """Sample-first layout, and two runs must not collide."""
    first = run_single_frame(
        MockMicroscope(), sample_id=SAMPLE, shape=(32, 32), data_root=tmp_path
    )
    second = run_single_frame(
        MockMicroscope(), sample_id=SAMPLE, shape=(32, 32), data_root=tmp_path
    )

    assert first.run_id != second.run_id
    assert first.directory.parent == second.directory.parent == tmp_path / SAMPLE
    assert len(list((tmp_path / SAMPLE).iterdir())) == 2


# --- what it refuses ------------------------------------------------------


def test_a_bad_sample_id_fails_before_the_instrument_is_touched(tmp_path):
    """An identifier found bad after an acquisition is an acquisition wasted."""
    mic = MockMicroscope()
    with pytest.raises(ValueError):
        run_single_frame(mic, sample_id="Not A Sample", data_root=tmp_path)
    assert mic.calls == [], "the instrument was touched before validating"


def test_a_non_square_shape_is_refused_for_every_vendor(tmp_path):
    """JEOL refuses non-square; this refuses it everywhere on purpose.

    A script written against the mock and then pointed at the F200 should not
    fail only on the instrument, where the cost of finding out is a session.
    """
    mic = MockMicroscope()
    with pytest.raises(ValueError, match="non-square"):
        run_single_frame(mic, sample_id=SAMPLE, shape=(256, 128), data_root=tmp_path)
    assert mic.calls == []


def test_an_unset_data_root_refuses(tmp_path, monkeypatch):
    from nimbus.runs.storage import DATA_ROOT_ENV_VAR

    monkeypatch.delenv(DATA_ROOT_ENV_VAR, raising=False)
    with pytest.raises(RuntimeError, match=DATA_ROOT_ENV_VAR):
        run_single_frame(MockMicroscope(), sample_id=SAMPLE, shape=(32, 32))


# --- the failure path -----------------------------------------------------


def test_a_failed_acquisition_still_closes_and_marks_the_store(tmp_path):
    """A crashed run must not be recorded as one that finished.

    ``run_context`` guarantees teardown; the ad-hoc script this experiment
    replaces did not, so a failure mid-acquisition left the sink open and the
    store unconsolidated — and a store that claims it completed is one nothing
    will offer to resume.

    It must also still *archive* what it acquired, marked incomplete: the
    working store is never deposited and cannot be validated, so a run that
    leaves only a store has effectively lost its data.
    """
    import h5py
    import zarr

    class _Failing(MockMicroscope):
        def acquire_haadf(self, *a, **kw):
            raise RuntimeError("detector not active")

    with pytest.raises(RuntimeError, match="detector not active"):
        run_single_frame(
            _Failing(), sample_id=SAMPLE, shape=(32, 32), data_root=tmp_path
        )

    runs = list((tmp_path / SAMPLE).iterdir())
    assert len(runs) == 1, "the run directory should still exist for diagnosis"

    root = zarr.open_group(str(runs[0] / STORE_NAME), mode="r")
    assert root.attrs.get("complete") is False, (
        "the store claims it completed after a failed acquisition"
    )

    # The archive IS written now, and says the run did not finish.
    #
    # This assertion used to be `not exists()`, on the reasoning that a failed
    # run should leave no .nxs "implying it succeeded". That was right only
    # while completeness did not survive packaging: read_store dropped the
    # store's `complete` attribute, so every archive looked finished and
    # withholding it was the only way to avoid a false claim. Now that the flag
    # travels into entry/nimbus, refusing to package costs the acquired data —
    # the working store is never deposited and is not NXem-validatable — and
    # buys nothing.
    archive = runs[0] / ARCHIVE_NAME
    assert archive.exists(), "a failed run must still archive what it acquired"

    with h5py.File(archive, "r") as handle:
        assert handle["entry/nimbus/complete"][()] == 0, (
            "the archive claims it completed after a failed acquisition"
        )


# --- the detector ---------------------------------------------------------


class _WithDetector(MockMicroscope):
    """A mock that can report and move its detector."""

    def __init__(self, inserted=False, **kw):
        super().__init__(**kw)
        self._inserted = inserted

    def get_detector_inserted(self) -> bool:
        self._record("get_detector_inserted")
        return self._inserted

    def insert_detector(self) -> bool:
        self._record("insert_detector")
        self._inserted = True
        return True

    def retract_detector(self) -> bool:
        self._record("retract_detector")
        self._inserted = False
        return True


def test_a_retracted_detector_is_inserted_and_the_archive_says_so(tmp_path):
    """The one experiment where inserting automatically is right.

    Elsewhere the workflow decides, because sequencing modalities is its
    concern. Here there is one modality and nothing after it, so the ambiguity
    that reasoning protects against does not arise — but the motion is still
    recorded, because an insertion that leaves no trace is what the exclusion
    list existed to prevent.
    """
    mic = _WithDetector(inserted=False)
    result = run_single_frame(
        mic, sample_id=SAMPLE, shape=(32, 32), data_root=tmp_path
    )

    assert "insert_detector" in [name for name, _ in mic.calls]
    assert result.metadata["parameters"]["detector_inserted_by_run"] is True
    assert result.metadata["parameters"]["detector_inserted"] is True


def test_an_already_inserted_detector_is_left_alone(tmp_path):
    mic = _WithDetector(inserted=True)
    result = run_single_frame(
        mic, sample_id=SAMPLE, shape=(32, 32), data_root=tmp_path
    )

    assert "insert_detector" not in [name for name, _ in mic.calls]
    assert result.metadata["parameters"]["detector_inserted_by_run"] is False
    assert result.metadata["parameters"]["detector_inserted"] is True


def test_insertion_can_be_declined(tmp_path):
    mic = _WithDetector(inserted=False)
    result = run_single_frame(
        mic,
        sample_id=SAMPLE,
        shape=(32, 32),
        data_root=tmp_path,
        insert_detector=False,
    )
    assert "insert_detector" not in [name for name, _ in mic.calls]
    assert result.metadata["parameters"]["detector_inserted"] is False


def test_an_instrument_without_the_capability_still_acquires(tmp_path):
    """No detector control is not an error — the acquisition may still work.

    TFS does not implement ``DetectorMechanics``; refusing there would make
    this experiment JEOL-only for no reason.
    """
    mic = MockMicroscope()
    result = run_single_frame(
        mic, sample_id=SAMPLE, shape=(32, 32), data_root=tmp_path
    )
    assert result.metadata["parameters"]["detector_inserted"] is None
    assert result.archive.exists()


# --- the caller's own sink -----------------------------------------------


def test_a_supplied_sink_takes_over_and_nothing_hits_the_data_root(tmp_path):
    """Passing a sink means the caller is archiving; do not also write."""
    from nimbus.nxem.sink import ZarrSink

    store = tmp_path / "elsewhere.zarr"
    result = run_single_frame(
        MockMicroscope(),
        sample_id=SAMPLE,
        shape=(32, 32),
        sink=ZarrSink(store),
        data_root=tmp_path / "unused",
    )

    assert result.directory is None
    assert result.archive is None
    assert store.is_dir()
    assert not (tmp_path / "unused").exists()



# --- the quick-look image -------------------------------------------------


def test_a_preview_is_written_with_the_frame(tmp_path):
    """For the next thirty seconds, not for the archive.

    Someone wants to see whether the frame is in focus and on the feature
    without opening HDF5 or starting Python.
    """
    from PIL import Image

    result = run_single_frame(
        MockMicroscope(), sample_id=SAMPLE, shape=(128, 128), data_root=tmp_path
    )

    assert result.preview == result.directory / "preview.png"
    with Image.open(result.preview) as img:
        assert img.size == (128, 128)


def test_the_preview_can_be_declined_or_asked_for_as_tiff(tmp_path):
    none_run = run_single_frame(
        MockMicroscope(), sample_id=SAMPLE, shape=(64, 64),
        data_root=tmp_path, preview=None,
    )
    assert none_run.preview is None
    assert not list(none_run.directory.glob("preview.*"))

    tiff_run = run_single_frame(
        MockMicroscope(), sample_id=SAMPLE, shape=(64, 64),
        data_root=tmp_path, preview="tiff",
    )
    assert tiff_run.preview.suffix == ".tiff"
    assert tiff_run.preview.exists()


def test_a_missing_pillow_does_not_fail_the_acquisition(tmp_path, monkeypatch):
    """A convenience file that cannot be drawn must not fail a real run.

    The frame is acquired, archived and safe by this point; refusing to return
    it because a preview library is absent would throw away the expensive part
    over the cheap one.

    Pillow is core since 2026-11-30, so its absence is a broken install and
    must be *said*: before, the preview was skipped without a word.
    """
    import builtins

    real_import = builtins.__import__

    def no_pillow(name, *args, **kwargs):
        if name.startswith("PIL"):
            raise ImportError("No module named 'PIL'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_pillow)

    with pytest.warns(RuntimeWarning, match="preview failed"):
        result = run_single_frame(
            MockMicroscope(), sample_id=SAMPLE, shape=(64, 64), data_root=tmp_path
        )

    assert result.preview is None
    assert result.archive.exists(), "the archive must still be written"
    assert _manifest(result.directory)["files"].get("preview") is None


# --- dose -----------------------------------------------------------------


def test_the_archive_carries_a_per_pixel_fluence(tmp_path):
    """Dose needs an area, and the area arrives with the frame.

    ``_dose_block`` runs at snapshot time and cannot fill this: it describes
    instrument state, and the scanned area is an acquisition parameter. The
    pixel size only exists once a frame comes back carrying its calibration,
    so the experiment completes the block before the payload is written.
    """
    result = run_single_frame(
        MockMicroscope(), sample_id=SAMPLE, shape=(64, 64), data_root=tmp_path
    )
    dose = result.metadata["dose"]

    assert dose["pixel_area_angstrom2"] > 0
    assert dose["dose_rate"] is not None
    assert dose["fluence_per_pixel_per_angstrom2"] > 0

    # The two are different quantities: a rate, and the rate times the dwell.
    expected = dose["dose_rate"] * dose["dwell_time"]
    assert dose["fluence_per_pixel_per_angstrom2"] == pytest.approx(expected)


def test_a_stated_probe_current_never_loses_its_provenance(tmp_path):
    """A plausible number with no indication of where it came from is the
    mistake this whole area exists to avoid.

    On JEOL the probe current is an operator-supplied constant, not a reading.
    Any dose derived from it must say so, in the archive, next to the number.
    """
    from nimbus.microscopes.jeol import F200Microscope
    from nimbus.microscopes.transport import InProcessTransport

    mic = F200Microscope(
        InProcessTransport(
            {
                "identify": lambda m: {"model": "f200", "gun_type": 3},
                "get_instrument_state": lambda m: {"dwell_time_us": 7.0},
                "get_stage_pos": lambda m: [0, 0, 0, 0, 0],
                "get_screen_position": lambda m: 0,
                # The JEOL client declares DetectorMechanics, so the experiment
                # correctly probes the detector before acquiring.
                "get_detector_inserted": lambda m: True,
                "acquire_haadf": lambda m: (
                    np.zeros((32, 32), dtype=np.int16),
                    9.765625e-11,
                ),
            }
        )
    )
    result = run_single_frame(
        mic, sample_id=SAMPLE, shape=(32, 32), data_root=tmp_path
    )
    dose = result.metadata["dose"]

    assert dose["probe_current"] == pytest.approx(0.04e-9)
    assert "PROVISIONAL" in dose["probe_current_provenance"]
    assert "PROVISIONAL" in dose["dose_management"], (
        "the provenance must survive into the human-readable summary too"
    )
    # And it is nowhere near the emission current it replaced.
    assert dose["probe_current"] < 1e-9


def test_decisions_need_a_sink_that_can_store_them():
    from nimbus.experiments.single_frame import run_single_frame
    from nimbus.microscopes.mock import MockMicroscope

    class Plain:
        def open(self, *a): ...
        def append(self, *a): ...
        def close(self): ...

    scope = MockMicroscope()
    with pytest.raises(TypeError, match="cannot store them"):
        run_single_frame(scope, sample_id="fkf-au-20261008-01", sink=Plain(),
                         decisions=[{"decision_id": "x"}])
    assert not any(c[0] == "acquire_haadf" for c in scope.calls)
