"""A run that does not finish must still archive what it acquired.

Previously it did not: ``archived_run`` packaged the ``.nxs`` after the
``yield`` with no ``try``/``finally``, so a crash left only the working store —
never deposited, not NXem-validatable, unreadable by every NeXus tool. A crash
at particle 28 of 30 discarded all 28.

That was a deliberate decision (*"a run that raised leaves no .nxs implying it
succeeded"*) and it was right only because completeness did not survive
packaging. These tests pin both halves: the flag travels, and the archive is
written.
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pytest

from nimbus.microscopes.types import HAADFFrame
from nimbus.runs.storage import ARCHIVE_NAME, MANIFEST_NAME, STORE_NAME, archived_run
from nimbus.runs.teardown import run_context

SAMPLE = "fkf-au-20260828-01"


def _frame():
    return HAADFFrame(image=np.zeros((8, 8)), pixel_size_m=1e-10, unit="m")


def _run(root, *, steps=5, fail_at=None, exc=RuntimeError):
    with archived_run("single_frame", sample_id=SAMPLE, data_root=root) as archive:
        with run_context("single_frame", sink=archive.sink, run_id=archive.run_id):
            for i in range(steps):
                if i == fail_at:
                    raise exc(f"detector dropout at step {i}")
                archive.sink.append(i, {"haadf": _frame()})
    return archive


def _only_run(root):
    runs = list((root / SAMPLE).iterdir())
    assert len(runs) == 1
    return runs[0]


def _nxem(path):
    import h5py

    with h5py.File(path, "r") as handle:
        group = handle["entry/nimbus"]
        return int(group["complete"][()]), int(group["steps"][()])


def test_a_crashed_run_archives_what_it_acquired(tmp_path):
    with pytest.raises(RuntimeError, match="step 3"):
        _run(tmp_path, fail_at=3)

    run = _only_run(tmp_path)
    assert (run / ARCHIVE_NAME).exists(), "the acquired data was discarded"

    complete, steps = _nxem(run / ARCHIVE_NAME)
    assert complete == 0, "the archive claims a crashed run finished"
    assert steps == 3, "the archive must report the steps actually written"

    manifest = json.loads((run / MANIFEST_NAME).read_text())
    assert manifest["complete"] is False


def test_keyboard_interrupt_archives_too(tmp_path):
    """Ctrl-C is a normal way to end a run that is going badly, and the frames
    already taken are exactly as valuable as any other."""
    with pytest.raises(KeyboardInterrupt):
        _run(tmp_path, fail_at=2, exc=KeyboardInterrupt)

    run = _only_run(tmp_path)
    complete, steps = _nxem(run / ARCHIVE_NAME)
    assert (complete, steps) == (0, 2)


def test_a_successful_run_is_unchanged(tmp_path):
    _run(tmp_path, steps=4)
    run = _only_run(tmp_path)
    assert _nxem(run / ARCHIVE_NAME) == (1, 4)
    assert json.loads((run / MANIFEST_NAME).read_text())["complete"] is True


def test_a_teardown_failure_never_masks_the_acquisition_error(tmp_path, monkeypatch):
    """The exception the operator sees must be the one that explains the run.

    A teardown raising inside ``finally`` would *replace* it — reporting a disk
    error when what actually happened is that the detector dropped out an hour
    in.
    """
    # importlib, not `import nimbus.nxem.package as ...`: nimbus.nxem
    # re-exports the `package` *function*, which shadows the submodule of the
    # same name on attribute access.
    import importlib

    package_module = importlib.import_module("nimbus.nxem.package")

    def explode(*_a, **_k):
        raise OSError("disk full while packaging")

    monkeypatch.setattr(package_module, "package", explode)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(RuntimeError, match="step 1"):
            _run(tmp_path, fail_at=1)

    assert any("packaging the .nxs" in str(w.message) for w in caught)

    # The later steps still ran: one failure must not cascade.
    run = _only_run(tmp_path)
    assert (run / MANIFEST_NAME).exists(), "a failed package cost the manifest"


def test_teardown_steps_are_independent(tmp_path, monkeypatch):
    """A preview that fails must not cost the manifest."""
    import nimbus.nxem.preview as preview_module

    monkeypatch.setattr(
        preview_module,
        "write_preview",
        lambda *a, **k: (_ for _ in ()).throw(ValueError("bad image")),
    )

    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        _run(tmp_path, steps=2)

    run = _only_run(tmp_path)
    assert (run / ARCHIVE_NAME).exists()
    assert (run / MANIFEST_NAME).exists()


# --- the flag itself ------------------------------------------------------


def test_completeness_survives_packaging(tmp_path):
    """``read_store`` walks ``root.groups()``; ``complete`` is a root
    *attribute*, so it used to be dropped — for successful runs too."""
    _run(tmp_path, steps=2)
    assert _nxem(_only_run(tmp_path) / ARCHIVE_NAME) == (1, 2)


def test_a_store_that_records_nothing_is_not_defaulted(tmp_path):
    """Absent must stay absent. Guessing "complete" would turn "nobody recorded
    this" into a claim that the run finished."""
    import zarr

    from nimbus.nxem.package import read_store

    store = tmp_path / "s.zarr"
    root = zarr.open_group(str(store), mode="w")
    entry = root.require_group("entry")
    entry.attrs["NX_class"] = "NXentry"

    tree = read_store(store)
    assert "nimbus" not in tree.children["entry"].children


def test_close_marks_the_store_even_with_no_snapshot(tmp_path):
    """``close`` re-writes the static half with ``force=True``. When a run
    never got a snapshot, that hit groups the event writes had already made and
    raised ContainsGroupError from inside ``close`` — which the run context
    catches rather than raises, so the store was silently left unconsolidated
    and unmarked."""
    import zarr

    from nimbus.nxem.sink import ZarrSink

    store = tmp_path / "s.zarr"
    sink = ZarrSink(store)
    sink.open("run-x", {})
    sink.append(0, {"haadf": _frame()})
    sink.append(1, {"haadf": _frame()})
    sink.mark_incomplete()
    sink.close()

    attrs = dict(zarr.open_group(str(store), mode="r").attrs)
    assert attrs["complete"] is False
    assert attrs["steps"] == 2
    assert sink.closed


def test_duplicate_step_index_is_still_refused(tmp_path):
    """The ``create_group`` that guards this lives on the caller in
    ``append``, and must survive the ``require_group`` change inside
    ``_write_group``."""
    from nimbus.nxem.sink import ZarrSink

    sink = ZarrSink(tmp_path / "s.zarr")
    sink.open("run-x", {})
    sink.append(0, {"haadf": _frame()})
    with pytest.raises(Exception):
        sink.append(0, {"haadf": _frame()})


# --- the catalog ----------------------------------------------------------


def test_an_incomplete_run_is_tagged_for_the_catalog(tmp_path):
    """Extras are per-record detail; "show me the runs that did not finish" is
    a search, and Kadi searches tags."""
    from nimbus.catalog import record_from_tree
    from nimbus.nxem.package import read_store

    with pytest.raises(RuntimeError):
        _run(tmp_path, fail_at=1)

    tree = read_store(_only_run(tmp_path) / STORE_NAME)
    record = record_from_tree(tree, sample_id=SAMPLE, run_id="run-x")
    assert "incomplete" in record.tags
    assert record.extras["entry.nimbus.complete"]["value"] == 0


def test_a_complete_run_is_not_tagged_incomplete(tmp_path):
    from nimbus.catalog import record_from_tree
    from nimbus.nxem.package import read_store

    _run(tmp_path, steps=2)
    tree = read_store(_only_run(tmp_path) / STORE_NAME)
    assert "incomplete" not in record_from_tree(
        tree, sample_id=SAMPLE, run_id="run-x"
    ).tags


def test_a_tree_that_says_nothing_is_not_tagged_either_way(tmp_path):
    """Silence is not evidence the run finished, nor that it failed."""
    from nimbus.catalog import record_from_tree
    from nimbus.nxem.tree import Group

    record = record_from_tree(
        Group(nx_class="NXroot"), sample_id=SAMPLE, run_id="run-x"
    )
    assert "incomplete" not in record.tags


def test_an_empty_field_does_not_break_the_store(tmp_path):
    """A zero-length field must still be writable.

    ``_chunks_for`` used the shape directly as the chunking, and zarr >= 3.3
    rejects a chunk size of 0 — so ``sink.open`` raised ValueError on a
    zero-length field. Reachable in normal operation:
    ``unavailable_fields`` and ``unverified_conventions`` are empty lists
    exactly when nothing is missing and nothing is unverified, so acquisition
    would have started failing on the day the instrument reported everything
    nimbus asks for. Every real snapshot so far has had entries in both, which
    is the only reason nothing noticed.
    """
    import numpy as np

    from nimbus.nxem.package import read_store
    from nimbus.nxem.sink import ZarrSink

    store = tmp_path / "s.zarr"
    sink = ZarrSink(store)
    sink.open("run-x", {"sample": {"identifier_sample": SAMPLE}})
    sink.append(0, {"haadf": _frame()})
    sink.close()

    nimbus_group = read_store(store).children["entry"].children["nimbus"]
    for name in ("unavailable_fields", "unverified_conventions"):
        node = nimbus_group.children.get(name)
        assert node is not None, f"{name} was dropped"
        assert np.asarray(node.value).shape == (0,)


def test_chunks_are_never_zero():
    from nimbus.nxem.zarr_store import _chunks_for

    for shape in [(0,), (0, 4), (4, 0), (2, 3), (5, 0, 2, 2), (1, 1, 64, 64)]:
        assert all(c > 0 for c in _chunks_for(shape)), shape
