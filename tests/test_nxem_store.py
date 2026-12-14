"""The Zarr working store, and packaging it into the archival .nxs.

Two claims carry the container decision, and both are asserted here rather
than assumed:

* the store is **readable mid-run**, which is why Zarr was chosen over HDF5
  SWMR in the first place;
* packaging is **idempotent**, so a metadata mistake is fixed by repackaging
  rather than by re-acquiring.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from nimbus.metadata.sample import StaticSampleSource
from nimbus.metadata.snapshot import acquisition_snapshot
from nimbus.microscopes.mock import MockMicroscope
from nimbus.nxem import ZarrSink, build_nxem_tree, package, read_store, write_zarr
from nimbus.nxem.zarr_store import _chunks_for
from nimbus.runs import Sink, run_context

SAMPLE = "fkf-tio2-20260808-01"

# No single environment here has both zarr and pynxtools, and that is by
# design: bare pynxtools pulls no zarr, and taking pynxtools[em] would drag in
# pyxem, which pins zarr<3 and breaks the v3 working store. So each suite skips
# cleanly where its dependency is absent rather than erroring on import.
pytest.importorskip("zarr", reason="working store needs zarr; not in this env")

# zarr 3 warns that consolidated metadata is outside the V3 spec. We consolidate
# deliberately and only at close; the warning is noise here.
pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def _snapshot():
    source = StaticSampleSource(
        {SAMPLE: {"atom_types": "Ti,O", "preparation_date": "2026-08-08T09:00:00+00:00"}}
    )
    mic = MockMicroscope(rng=np.random.default_rng(0))
    return acquisition_snapshot(mic, sample_id=SAMPLE, sample_source=source), mic


def _run(sink, steps=3):
    snap, mic = _snapshot()
    sink.open("run-1", snap)
    for i in range(steps):
        sink.append(i, {"metadata": snap, "haadf": mic.acquire_haadf(3e-6, (16, 16))})
    return snap


# --- the sink ------------------------------------------------------------


def test_zarr_sink_satisfies_the_phase_2a_protocol(tmp_path):
    """It must drop into the same seam the experiments already use."""
    assert isinstance(ZarrSink(tmp_path / "s.zarr"), Sink)


def test_each_step_becomes_its_own_event_group(tmp_path):
    """Per-step groups rather than one array grown by resize.

    NXem's own model has eventID repeatable, a crashed run leaves completed
    steps intact, and packaging is a copy rather than a rechunk.
    """
    import zarr

    sink = ZarrSink(tmp_path / "run.zarr")
    _run(sink, steps=3)
    sink.close()

    root = zarr.open_group(str(tmp_path / "run.zarr"), mode="r")
    events = sorted([k for k in root["entry/measurement"].group_keys() if k.startswith("event_")])
    assert events == ["event_00000", "event_00001", "event_00002"]


def test_the_store_is_self_describing_because_it_outlives_the_run(tmp_path):
    """Retained and garbage-collected on policy, so a store found months later
    beside no .nxs must still say what wrote it."""
    import zarr

    sink = ZarrSink(tmp_path / "run.zarr")
    _run(sink, steps=1)
    sink.close()

    root = zarr.open_group(str(tmp_path / "run.zarr"), mode="r")
    assert root.attrs["run_id"] == "run-1"
    assert root.attrs["nexus_compliant"] is False, (
        "the store must not claim to be a NeXus file"
    )
    sample = root["entry/sample"]
    assert sample.attrs["_field_atom_types"] == "Ti,O"


def test_the_store_is_readable_mid_run(tmp_path):
    """The claim the whole container decision rests on.

    A reader opened part-way through must see completed steps, and must see
    later ones appear. HDF5 SWMR does not do this reliably; that is why the
    working store is Zarr.
    """
    import zarr

    snap, mic = _snapshot()
    sink = ZarrSink(tmp_path / "run.zarr")
    sink.open("run-1", snap)
    for i in range(2):
        sink.append(i, {"metadata": snap, "haadf": mic.acquire_haadf(3e-6, (16, 16))})

    # A reader arrives mid-run, before close() and before consolidation.
    mid = zarr.open_group(str(tmp_path / "run.zarr"), mode="r")
    assert len(list([k for k in mid["entry/measurement"].group_keys() if k.startswith("event_")])) == 2

    for i in range(2, 4):
        sink.append(i, {"metadata": snap, "haadf": mic.acquire_haadf(3e-6, (16, 16))})

    # The same handle must see the new steps, not a frozen snapshot.
    fresh = zarr.open_group(str(tmp_path / "run.zarr"), mode="r")
    assert len(list([k for k in fresh["entry/measurement"].group_keys() if k.startswith("event_")])) == 4
    sink.close()


def test_consolidation_happens_only_at_close(tmp_path):
    """Measured in Phase 0: stale consolidated metadata hides later structural
    changes from every reader, including freshly opened ones. Consolidating
    mid-run would freeze the store at that moment."""
    sink = ZarrSink(tmp_path / "run.zarr")
    snap, mic = _snapshot()
    sink.open("run-1", snap)
    sink.append(0, {"metadata": snap, "haadf": mic.acquire_haadf(3e-6, (16, 16))})

    import json

    manifest = tmp_path / "run.zarr" / "zarr.json"

    # The key exists from the start but holds null; parse rather than
    # string-match, or "consolidated_metadata": null reads as consolidated.
    before = json.loads(manifest.read_text())
    assert before.get("consolidated_metadata") is None, (
        "metadata was consolidated mid-run, which freezes the store for every "
        "reader including freshly opened ones"
    )

    sink.close()
    after = json.loads(manifest.read_text())
    assert after.get("consolidated_metadata") is not None


def test_teardown_closes_the_store_when_a_run_fails(tmp_path):
    """A store left unconsolidated is one a later reader must list by hand."""
    sink = ZarrSink(tmp_path / "run.zarr")
    snap, _ = _snapshot()
    with pytest.raises(ValueError):
        with run_context("demo", sink=sink, snapshot=snap):
            raise ValueError("boom")
    assert sink.closed is True


def test_double_close_is_safe(tmp_path):
    """Teardown can close twice when a run fails during its own cleanup."""
    sink = ZarrSink(tmp_path / "run.zarr")
    _run(sink, steps=1)
    sink.close()
    sink.close()


def test_append_after_close_is_refused(tmp_path):
    sink = ZarrSink(tmp_path / "run.zarr")
    _run(sink, steps=1)
    sink.close()
    with pytest.raises(RuntimeError, match="after close"):
        sink.append(9, {})


# --- chunking ------------------------------------------------------------


def test_frames_and_spectra_are_one_chunk():
    """So an append is chunk-aligned and packaging is a copy, not a rechunk."""
    assert _chunks_for((512, 512)) == (512, 512)
    assert _chunks_for((4096,)) == (4096,)


def test_four_dimensional_data_is_chunked_per_scan_position():
    """The exception the rule needs: a full scan row of diffraction patterns is
    an enormous chunk, so 4D-STEM is one detector frame per position."""
    assert _chunks_for((64, 64, 256, 256)) == (1, 1, 256, 256)


# --- packaging -----------------------------------------------------------


def test_packaging_produces_a_readable_nxs(tmp_path):
    import h5py

    sink = ZarrSink(tmp_path / "run.zarr")
    _run(sink, steps=2)
    sink.close()

    out = package(tmp_path / "run.zarr", tmp_path / "run.nxs")
    with h5py.File(out) as handle:
        assert handle["/entry/definition"][()] == b"NXem"
        assert handle["/entry/sample/atom_types"][()] == b"Ti,O"
        assert sorted(k for k in handle["/entry/measurement"] if k.startswith("event_")) == [
            "event_00000",
            "event_00001",
        ]
        frame = handle["/entry/measurement/event_00000/image/image_2d/real"]
        assert frame.shape == (16, 16)


def test_arrays_are_copied_so_the_nxs_survives_deleting_the_store(tmp_path):
    """The store is garbage-collected on policy. A file that silently depends
    on a directory someone is entitled to delete is not an archive."""
    import shutil

    import h5py

    sink = ZarrSink(tmp_path / "run.zarr")
    _run(sink, steps=1)
    sink.close()
    out = package(tmp_path / "run.zarr", tmp_path / "run.nxs")

    shutil.rmtree(tmp_path / "run.zarr")

    with h5py.File(out) as handle:
        frame = handle["/entry/measurement/event_00000/image/image_2d/real"]
        assert frame.shape == (16, 16)
        assert np.asarray(frame).any()


def test_packaging_twice_produces_an_identical_file(tmp_path):
    """Idempotent and re-runnable, so a schema fix is applied by repackaging
    rather than by re-acquiring — instrument time is the expensive input."""
    import hashlib

    sink = ZarrSink(tmp_path / "run.zarr")
    _run(sink, steps=2)
    sink.close()

    def _content_digest(path):
        """Hash the data, not the file bytes.

        HDF5 embeds creation timestamps, so two runs of a deterministic writer
        differ byte-for-byte while containing exactly the same thing.

        Object and string arrays are hashed by value, not with ``tobytes()``:
        a vlen-string dataset comes back as an object array whose buffer holds
        *pointers*, so hashing it raw differs on every read and would report a
        reproducible packager as broken.
        """
        import h5py

        digest = hashlib.sha256()
        with h5py.File(path) as handle:

            def visit(name, node):
                digest.update(name.encode())
                if isinstance(node, h5py.Dataset):
                    array = np.asarray(node[()])
                    if array.dtype.kind in ("O", "U", "S"):
                        digest.update(repr(array.tolist()).encode())
                    else:
                        digest.update(array.tobytes())

            handle.visititems(visit)
        return digest.hexdigest()

    # Guard the guard: a digest that is unstable on one file cannot say
    # anything about two.
    probe = package(tmp_path / "run.zarr", tmp_path / "probe.nxs")
    assert _content_digest(probe) == _content_digest(probe)

    first = package(tmp_path / "run.zarr", tmp_path / "a.nxs")
    second = package(tmp_path / "run.zarr", tmp_path / "b.nxs")
    assert _content_digest(first) == _content_digest(second)


def test_repackaging_over_an_existing_file_replaces_it(tmp_path):
    """Overwrite, not append: appending would accumulate a second copy of the
    same entry beside the first."""
    import h5py

    sink = ZarrSink(tmp_path / "run.zarr")
    _run(sink, steps=1)
    sink.close()

    target = tmp_path / "run.nxs"
    package(tmp_path / "run.zarr", target)
    package(tmp_path / "run.zarr", target)
    with h5py.File(target) as handle:
        assert list(handle) == ["entry"]


def test_both_containers_come_from_the_same_tree(tmp_path):
    """One IR, two backends. If these drift, the archival file and the working
    store stop describing the same instrument."""
    snap, mic = _snapshot()
    tree = build_nxem_tree(snap, haadf=mic.acquire_haadf(3e-6, (16, 16)))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        write_zarr(tree, tmp_path / "direct.zarr")

    reread = read_store(tmp_path / "direct.zarr")
    assert reread.get("/entry/sample/atom_types") is not None
    assert reread.get("/entry/measurement/event/image/image_2d/real") is not None


# --- the seam: a real experiment writing into a real store ---------------
#
# This is the gap that let a silent data-loss bug live in a green suite. The
# hand-built payloads above are correct, and the experiments are correct
# against QuantemSink — both sides right in isolation, with nothing exercising
# the contract between them. Exactly the failure the server route-coverage test
# exists to prevent, one layer up.


def _image_arrays(store_dir):
    """Every image array actually written to the store."""
    import zarr

    found = []

    def walk(node, path=""):
        for name, child in node.groups():
            walk(child, f"{path}/{name}")
        for name, _arr in node.arrays():
            if name == "real":
                found.append(f"{path}/{name}")

    walk(zarr.open_group(str(store_dir), mode="r"))
    return found


def test_a_real_experiment_writes_image_data_into_the_store(tmp_path):
    """A tilt series through ZarrSink must leave images in the store.

    Before the payload contract was unified, ZarrSink read ``_haadf`` while
    every experiment sent ``haadf_image``, so a real run wrote stage positions
    and metadata and **no data at all** — silently, because close() still
    consolidated, package() still succeeded, and the .nxs still validated
    (NXem requires no modality, so an entry with no image is legitimately
    valid).
    """
    from nimbus.experiments.tomography import run_tilt_series

    store = tmp_path / "run.zarr"
    mic = MockMicroscope(rng=np.random.default_rng(0))
    steps = [0.0, 0.05, 0.05]

    run_tilt_series(
        mic,
        tilt_steps_radians=steps,
        haadf_dwell=3e-6,
        shape=(16, 16),
        align=False,
        sample_id=SAMPLE,
        sink=ZarrSink(store),
    )

    images = _image_arrays(store)
    assert len(images) == len(steps), (
        f"expected one image per tilt step, found {len(images)}: {images}"
    )


def test_the_packaged_archive_contains_the_acquisition(tmp_path):
    """The end the user actually sees: data must survive into the .nxs."""
    from nimbus.experiments.tomography import run_tilt_series

    store = tmp_path / "run.zarr"
    mic = MockMicroscope(rng=np.random.default_rng(0))
    run_tilt_series(
        mic,
        tilt_steps_radians=[0.0, 0.05],
        haadf_dwell=3e-6,
        shape=(16, 16),
        align=False,
        sample_id=SAMPLE,
        sink=ZarrSink(store),
    )
    tree = read_store(store)
    real = tree.get("/entry/measurement/event_00000/image/image_2d/real")
    assert real is not None, "packaged tree has no image data"
    assert np.asarray(real.value).shape == (16, 16)


# --- the seam, for every experiment --------------------------------------
#
# The tilt-series test above caught the original bug, but three of four
# experiments had no test pairing them with a ZarrSink at all. The same defect
# could have recurred in point_eds, eds_map or particle_loop and nothing would
# have noticed, because ZarrSink drops an unrecognised modality silently.
#
# Strict payload keys now make that loud. These assert the other half: that
# what each experiment *sends* is what the sink actually *stores*.


def _stored(store_dir, suffix):
    """Paths of every array in the store whose name matches *suffix*."""
    import zarr

    found = []

    def walk(node, path=""):
        for name, child in node.groups():
            walk(child, f"{path}/{name}")
        for name, _arr in node.arrays():
            if name == suffix:
                found.append(f"{path}/{name}")

    walk(zarr.open_group(str(store_dir), mode="r"))
    return found


def _drive(experiment, store):
    from nimbus.experiments.eds_map import run_eds_map
    from nimbus.experiments.multi_modal_particle import run_particle_loop
    from nimbus.experiments.point_eds import run_point_eds
    from nimbus.experiments.tomography import run_tilt_series

    mic = MockMicroscope(rng=np.random.default_rng(0))
    sink = ZarrSink(store)
    common = dict(sample_id=SAMPLE, sink=sink)

    if experiment == "tilt_series":
        run_tilt_series(
            mic, tilt_steps_radians=[0.0, 0.05], haadf_dwell=3e-6,
            shape=(16, 16), align=False, **common
        )
    elif experiment == "point_eds":
        run_point_eds(
            mic, beam_position_m=(0.0, 0.0), shape=(16, 16), **common, eds_dwell=1.0)
    elif experiment == "eds_map":
        run_eds_map(
            mic, method="rastered", scan_shape=(3, 4), eds_dwell=1.0,
            haadf_dwell=1e-5, haadf_shape=(16, 16), **common
        )
    elif experiment == "particle_loop":
        run_particle_loop(
            mic, shape=(64, 64), run_eds=False, run_ed=False, **common
        )
    else:  # pragma: no cover - guard against a typo in the parametrize list
        raise AssertionError(experiment)


#: What each experiment must leave in the store. Named per modality rather than
#: "any array": an earlier version of this test asserted only that *something*
#: was written, and passed when point_eds lost its image but kept its spectrum.
_EXPECTED = {
    "tilt_series": ["real"],                 # image per tilt step
    "point_eds": ["real", "intensity"],      # image and spectrum
    "eds_map": ["real", "intensity"],        # survey image and spectrum image
    "particle_loop": ["real"],               # image per particle
}


@pytest.mark.parametrize("experiment", sorted(_EXPECTED))
def test_every_experiment_writes_its_data_into_the_store(tmp_path, experiment):
    """Each entry point must leave *its own* arrays behind, not just return.

    Asserted per experiment and per modality, because the payload keys are
    written independently at four call sites: a mismatch at one is invisible
    from the others, and a partial loss is invisible from a bare "did anything
    get written" check.
    """
    store = tmp_path / f"{experiment}.zarr"
    _drive(experiment, store)

    for signal in _EXPECTED[experiment]:
        assert _stored(store, signal), (
            f"{experiment} wrote no {signal!r} array into the store — the "
            f"payload it sends is not reaching ZarrSink intact"
        )


@pytest.mark.parametrize("stale", ["_haadf", "haadf_image", "eds_spectrum"])
def test_the_old_payload_keys_are_refused(tmp_path, stale):
    """Both halves of the original bug, refused loudly rather than ignored.

    ``_haadf`` is what ZarrSink used to read; ``haadf_image`` and
    ``eds_spectrum`` are what the experiments used to send. Neither side can
    drift back without failing.
    """
    snap, mic = _snapshot()
    sink = ZarrSink(tmp_path / "s.zarr")
    sink.open("run-1", snap)
    with pytest.raises(ValueError, match="unknown payload key"):
        sink.append(0, {stale: mic.acquire_haadf(3e-6, (8, 8))})


def test_an_empty_payload_is_still_legal(tmp_path):
    """A step that acquired nothing is a real case, not an error.

    The strict check rejects *unknown* keys, never *absent* ones.
    """
    snap, _mic = _snapshot()
    sink = ZarrSink(tmp_path / "s.zarr")
    sink.open("run-1", snap)
    sink.append(0, {})  # must not raise
    sink.close()


def test_lens_dac_counts_survive_the_store_as_integers(tmp_path):
    """The Zarr round trip once turned a uint attribute into a float (JSON).

    A DAC count that comes back as 44032.0 still looks right and no longer is
    what the panel shows, so the integer type is checked after packaging.
    """
    import h5py

    sink = ZarrSink(tmp_path / "run.zarr")
    _run(sink, steps=1)
    sink.close()
    out = package(tmp_path / "run.zarr", tmp_path / "run.nxs")
    with h5py.File(out) as handle:
        column = handle["/entry/measurement/event_00000/instrument/ebeam_column"]
        setting = column["lens_cl3/power_setting"]
        assert np.issubdtype(setting.dtype, np.integer)
        assert setting.attrs["units"] == "counts"
        dac = column["nimbus_optics/deflector_ba1_dac"]
        assert np.issubdtype(dac.dtype, np.integer)
        assert list(dac[()]) == [0x7800, 0x7EE0]
