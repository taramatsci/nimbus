"""The operator's note.

A sample accumulates one run directory per acquisition, so "which of these
forty was the good one" is a question the archive cannot answer on its own.
The note is the answer, and it is a **third** category of metadata: not what we
asked the instrument for (``parameters``), not what the instrument was doing
(``instrument_state``), but what the person at the console asserts.

The property that matters is that it reaches the ``.nxs``. A note living only
in ``run.json`` would be the one field the authoritative record cannot tell
you, which inverts the relationship those two files are supposed to have.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from nimbus.metadata.snapshot import acquisition_metadata
from nimbus.microscopes.mock import MockMicroscope
from nimbus.runs.storage import ARCHIVE_NAME, MANIFEST_NAME

SAMPLE = "fkf-au-20260819-03"
NOTE = "focused, 4.0M, -116 nm"


def _mock():
    return MockMicroscope(rng=np.random.default_rng(0))


def _metadata(note):
    return acquisition_metadata(
        _mock(), sample_id=SAMPLE, parameters={"dwell": 7e-6}, note=note
    )


# --- normalisation -------------------------------------------------------


def test_a_note_is_carried_verbatim():
    """Stored as written. Nothing reformats an operator's own words."""
    assert _metadata(NOTE)["note"] == NOTE


@pytest.mark.parametrize("blank", [None, "", "   ", "\n\t "])
def test_a_blank_note_is_absent_rather_than_empty(blank):
    """``""`` would claim the operator wrote something down and it was nothing.

    Absence and emptiness are different claims, and the whole point of the
    field is to record a human judgement — a fabricated empty one is worse
    than no field at all.
    """
    assert "note" not in _metadata(blank)


def test_surrounding_whitespace_is_stripped():
    """``--note " focused "`` from a shell should not archive the spaces."""
    assert _metadata(f"  {NOTE}  ")["note"] == NOTE


def test_a_note_is_not_confused_with_parameters_or_state():
    """The three categories must stay separable in the archive.

    If a note ended up inside ``parameters`` a reader would take "4.0M" for a
    requested magnification, which is exactly the conflation that made early
    archives report a dwell time nobody could tie to a defocus.
    """
    snapshot = _metadata(NOTE)
    assert "note" not in snapshot["parameters"]
    assert "note" not in snapshot["instrument_state"]


# --- where it lands ------------------------------------------------------


def test_the_note_reaches_the_nxem_tree():
    """``entry/experiment_description`` — the slot NeXus already defines."""
    from nimbus.nxem.build import build_nxem_tree

    tree = build_nxem_tree(_metadata(NOTE))
    entry = tree.children["entry"]
    assert entry.children["experiment_description"].value == NOTE


def test_no_experiment_description_is_written_without_a_note():
    """An empty description reads as "the operator had nothing to say"."""
    from nimbus.nxem.build import build_nxem_tree

    entry = build_nxem_tree(_metadata(None)).children["entry"]
    assert "experiment_description" not in entry.children


# --- end to end ----------------------------------------------------------


@pytest.mark.parametrize(
    "runner",
    [
        pytest.param("single_frame", id="single_frame"),
        pytest.param("point_eds", id="point_eds"),
        pytest.param("eds_map", id="eds_map"),
        pytest.param("particle_loop", id="particle_loop"),
        pytest.param("tilt_series", id="tilt_series"),
    ],
)
def test_every_experiment_accepts_a_note_and_archives_it(runner, tmp_path):
    """All five, so a note is not a single_frame privilege.

    Adding the parameter to one experiment is how four of five came to archive
    nothing while the fifth worked: the asymmetry is invisible until somebody
    uses the other four.
    """
    import math

    h5py = pytest.importorskip("h5py")
    pytest.importorskip("zarr")

    from nimbus.experiments.eds_map import run_eds_map
    from nimbus.experiments.multi_modal_particle import run_particle_loop
    from nimbus.experiments.point_eds import run_point_eds
    from nimbus.experiments.single_frame import run_single_frame
    from nimbus.experiments.tomography import run_tilt_series

    calls = {
        "single_frame": lambda m, **k: run_single_frame(m, shape=(32, 32), **k),
        "point_eds": lambda m, **k: run_point_eds(
            m, beam_position_m=(0.0, 0.0), shape=(32, 32), **k, eds_dwell=1.0),
        "eds_map": lambda m, **k: run_eds_map(
            m, scan_shape=(2, 2), haadf_shape=(32, 32), **k, eds_dwell=1.0),
        "particle_loop": lambda m, **k: run_particle_loop(m, shape=(32, 32), **k, eds_dwell=1.0),
        "tilt_series": lambda m, **k: run_tilt_series(
            m,
            tilt_steps_radians=[math.radians(a) for a in (-2, 0, 2)],
            shape=(32, 32),
            **k,
        ),
    }

    calls[runner](_mock(), sample_id=SAMPLE, note=NOTE, data_root=tmp_path)
    run = next((tmp_path / SAMPLE).iterdir())

    # The authoritative copy.
    with h5py.File(run / ARCHIVE_NAME, "r") as handle:
        stored = handle["entry/experiment_description"][()]
    assert (stored.decode() if isinstance(stored, bytes) else stored) == NOTE

    # And the mirror a directory listing can reach.
    assert json.loads((run / MANIFEST_NAME).read_text())["note"] == NOTE


def test_the_manifest_note_is_null_when_none_was_given(tmp_path):
    """Present and null, not missing — a sweep should not need to guess."""
    pytest.importorskip("zarr")
    pytest.importorskip("h5py")

    from nimbus.experiments.single_frame import run_single_frame

    run_single_frame(_mock(), sample_id=SAMPLE, shape=(32, 32), data_root=tmp_path)
    run = next((tmp_path / SAMPLE).iterdir())

    manifest = json.loads((run / MANIFEST_NAME).read_text())
    assert "note" in manifest and manifest["note"] is None


def test_the_cli_passes_the_note_through(monkeypatch):
    """``--note`` must reach the experiment, not just parse."""
    from nimbus.tools import acquire

    seen = {}

    class _Stub:
        offline = False
        def close(self):
            pass

    monkeypatch.setattr(
        "nimbus.microscopes.jeol.F200Microscope.connect",
        classmethod(lambda cls, host, port=None: _Stub()),
    )

    def fake_run(microscope, **kwargs):
        seen.update(kwargs)
        raise RuntimeError("stop here; the argument is what is under test")

    monkeypatch.setattr("nimbus.experiments.single_frame.run_single_frame", fake_run)

    acquire.main(["--sample-id", SAMPLE, "--note", NOTE, "--host", "127.0.0.1"])
    assert seen["note"] == NOTE
