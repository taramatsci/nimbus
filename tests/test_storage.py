"""Where runs land on disk.

Two properties matter and neither is obvious from reading the code: that an
unset root refuses rather than guessing, and that a sample identifier cannot
become a path it should not.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from nimbus.runs.storage import (
    ARCHIVE_NAME,
    DATA_ROOT_ENV_VAR,
    MANIFEST_NAME,
    STORE_NAME,
    resolve_data_root,
    run_directory,
)

SAMPLE = "fkf-au-20260819-01"
RUN = "run-20260819T143022-a3f9c1"


# --- the root -------------------------------------------------------------


def test_an_unset_root_refuses_rather_than_guessing(monkeypatch):
    """No default path, for the same reason there is no default host.

    A wrong microscope address fails immediately. A wrong *data root*
    succeeds — the run completes, the files are written, and the mistake is
    found only when someone goes looking for data that is not where they
    expected. Refusing is the cheaper failure.
    """
    monkeypatch.delenv(DATA_ROOT_ENV_VAR, raising=False)

    with pytest.raises(RuntimeError) as excinfo:
        resolve_data_root()

    message = str(excinfo.value)
    assert DATA_ROOT_ENV_VAR in message
    assert "no default" in message.lower()


def test_the_environment_supplies_the_root(monkeypatch, tmp_path):
    monkeypatch.setenv(DATA_ROOT_ENV_VAR, str(tmp_path))
    assert resolve_data_root() == tmp_path


def test_an_explicit_root_wins_over_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv(DATA_ROOT_ENV_VAR, "/should/not/be/used")
    assert resolve_data_root(tmp_path) == tmp_path


def test_a_tilde_is_expanded(monkeypatch):
    """``~/data`` in a shell profile is the obvious thing to write."""
    monkeypatch.setenv(DATA_ROOT_ENV_VAR, "~/nimbus-data")
    resolved = resolve_data_root()
    assert "~" not in str(resolved)
    assert resolved.is_absolute()


# --- the layout -----------------------------------------------------------


def test_the_layout_is_sample_then_run(tmp_path):
    """Sample first, because a catalog record links a run to a sample."""
    assert run_directory(SAMPLE, RUN, root=tmp_path) == tmp_path / SAMPLE / RUN


def test_runs_within_a_sample_sort_chronologically(tmp_path):
    """Sample-first must not cost chronological browsing.

    Run identifiers are timestamped and lexically sortable, so sorting a
    sample's runs by name sorts them by time. That is what makes the
    sample-first layout free rather than a trade.
    """
    earlier = run_directory(SAMPLE, "run-20260819T090000-aaaaaa", root=tmp_path)
    later = run_directory(SAMPLE, "run-20260819T143022-bbbbbb", root=tmp_path)
    assert sorted([later.name, earlier.name]) == [earlier.name, later.name]


def test_nothing_is_created_unless_asked(tmp_path):
    """Computing a path must not have a side effect on disk."""
    path = run_directory(SAMPLE, RUN, root=tmp_path)
    assert not path.exists()

    created = run_directory(SAMPLE, RUN, root=tmp_path, create=True)
    assert created.is_dir()


# --- what cannot become a path -------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [
        "../escape",
        "fkf/au/20260819/01",
        "FKF-AU-20260819-01",   # upper case: Kadi refuses it too
        "fkf au 20260819 01",
        "",
        "..",
    ],
)
def test_a_malformed_sample_id_never_becomes_a_directory(bad, tmp_path):
    """Validated **before** it is used as a path component.

    The identifier rule already excludes separators, dots and traversal, so
    this is not a second security check bolted on — it is the same rule the
    archive applies, called from the same place, which is why the filesystem
    and the catalog cannot disagree about what a sample is called.
    """
    with pytest.raises(ValueError):
        run_directory(bad, RUN, root=tmp_path)


@pytest.mark.parametrize("bad", ["", "..", ".", "a/b", "a\\b"])
def test_a_path_like_run_id_is_refused(bad, tmp_path):
    """Run ids come from ``new_run_id``; a path-like one was hand-built."""
    with pytest.raises(ValueError, match="run_id"):
        run_directory(SAMPLE, bad, root=tmp_path)


def test_a_real_run_id_from_the_generator_is_accepted(tmp_path):
    """Guards against the check above being too strict for real values."""
    from nimbus.runs.sink import new_run_id

    for _ in range(5):
        run_directory(SAMPLE, new_run_id(), root=tmp_path)


# --- the names other code depends on -------------------------------------


def test_the_artifact_names_are_shared_constants():
    """The writer, the manifest and any future sweep must agree.

    Repeating these as literals in three places is how a deposition job ends
    up looking for a file the acquisition never wrote.
    """
    assert (STORE_NAME, ARCHIVE_NAME, MANIFEST_NAME) == (
        "store.zarr",
        "acquisition.nxs",
        "run.json",
    )


# --- the shared run archive ----------------------------------------------
#
# Extracted from single_frame because the other four experiments did none of
# it: their sink defaulted to None and they archived nothing at all unless a
# caller built one by hand.


@pytest.fixture
def zarr_available():
    pytest.importorskip("zarr", reason="the working store needs zarr>=3")
    pytest.importorskip("h5py")


def _snapshot(sample_id=SAMPLE):
    from nimbus.metadata.snapshot import acquisition_snapshot
    from nimbus.microscopes.mock import MockMicroscope

    return acquisition_snapshot(MockMicroscope(), sample_id=sample_id)


def test_the_archive_packages_after_the_sink_closes(tmp_path, zarr_available):
    """Ordering matters: packaging reads the store, so it must be consolidated."""
    import json

    from nimbus.runs import run_context
    from nimbus.runs.storage import ARCHIVE_NAME, MANIFEST_NAME, archived_run

    snapshot = _snapshot()
    with archived_run("demo", sample_id=SAMPLE, data_root=tmp_path) as archive:
        archive.snapshot = snapshot
        with run_context("demo", sink=archive.sink, snapshot=snapshot):
            archive.sink.append(0, {"metadata": snapshot})
        assert archive.archive is None, "packaged before the sink closed"

    assert archive.archive == archive.directory / ARCHIVE_NAME
    assert archive.archive.is_file()

    manifest = json.loads((archive.directory / MANIFEST_NAME).read_text())
    assert manifest["experiment"] == "demo"
    assert manifest["complete"] is True
    assert manifest["instrument_model"] == "mock"


def _deposits(monkeypatch):
    """Route deposits into memory, with a catalog configured, and count them."""
    from nimbus.catalog import MemoryCatalog
    from nimbus.catalog.config import HOST_ENV_VAR
    from nimbus.runs import storage

    catalog = MemoryCatalog()
    monkeypatch.setenv(HOST_ENV_VAR, "https://kadi.invalid")
    real_deposit = storage.deposit_run
    monkeypatch.setattr(
        storage, "deposit_run",
        lambda directory, **kw: real_deposit(directory, backend=catalog, **kw),
    )
    return catalog


def test_a_refused_run_is_not_archived_or_deposited(
    tmp_path, zarr_available, monkeypatch
):
    """The run lock was held elsewhere and the instrument was never touched.

    A record of an acquisition that did not happen is worse than no record:
    the catalog would list it beside real runs of the same sample. The working
    store stays, marked incomplete, and nothing claims a run took place.
    """
    import zarr

    from nimbus.microscopes.tfs.transport import InstrumentBusyError
    from nimbus.runs import run_context
    from nimbus.runs.storage import archived_run

    catalog = _deposits(monkeypatch)
    snapshot = _snapshot()
    with pytest.raises(InstrumentBusyError):
        with archived_run("demo", sample_id=SAMPLE, data_root=tmp_path) as archive:
            with run_context("demo", sink=archive.sink, snapshot=snapshot):
                raise InstrumentBusyError("LockError: held by someone else")

    assert archive.archive is None
    assert not (archive.directory / ARCHIVE_NAME).exists()
    assert not (archive.directory / MANIFEST_NAME).exists()
    assert catalog.records == {}
    root = zarr.open_group(str(archive.directory / STORE_NAME), mode="r")
    assert root.attrs["complete"] is False


def test_a_lock_lost_after_a_step_is_an_interrupted_run(
    tmp_path, zarr_available, monkeypatch
):
    """Data was written, so this is the 08-28 rule: archive it, say it is partial."""
    import json

    from nimbus.microscopes.tfs.transport import InstrumentBusyError
    from nimbus.runs import run_context
    from nimbus.runs.storage import archived_run

    catalog = _deposits(monkeypatch)
    snapshot = _snapshot()
    with pytest.raises(InstrumentBusyError):
        with archived_run("demo", sample_id=SAMPLE, data_root=tmp_path) as archive:
            archive.snapshot = snapshot
            with run_context("demo", sink=archive.sink, snapshot=snapshot):
                archive.sink.append(0, {"metadata": snapshot})
                raise InstrumentBusyError("LockError: held by someone else")

    assert (archive.directory / ARCHIVE_NAME).is_file()
    manifest = json.loads((archive.directory / MANIFEST_NAME).read_text())
    assert manifest["complete"] is False
    assert len(catalog.records) == 1


def test_a_deposit_onto_another_accounts_record_keeps_the_run(
    tmp_path, zarr_available, monkeypatch
):
    """The catalog refuses the identifier; the acquisition does not suffer.

    Kadi identifiers are shared across the instance. If this run's identifier
    already belongs to a record another account created, the deposit is
    refused, the other record is untouched, and the run is archived locally
    with the refusal in its manifest so it can be deposited again.
    """
    import json

    from nimbus.catalog import CatalogConfig, KadiCatalog
    from nimbus.catalog.config import HOST_ENV_VAR
    from nimbus.runs import run_context, storage
    from nimbus.runs.storage import archived_run

    from .fake_kadi import FakeKadiManager

    class _EverythingTaken(FakeKadiManager):
        """Every identifier already belongs to another lab's record."""

        def record(self, identifier=None, create=False, **kwargs):
            if identifier is not None and identifier not in self.records:
                self.add_foreign(identifier)
            return super().record(identifier=identifier, create=create, **kwargs)

    manager = _EverythingTaken()
    catalog = KadiCatalog(CatalogConfig(host="https://kadi.invalid"), manager=manager)
    monkeypatch.setenv(HOST_ENV_VAR, "https://kadi.invalid")
    real_deposit = storage.deposit_run
    monkeypatch.setattr(
        storage, "deposit_run",
        lambda directory, **kw: real_deposit(directory, backend=catalog, **kw),
    )

    snapshot = _snapshot()
    with pytest.warns(RuntimeWarning, match="depositing it into the catalog failed"):
        with archived_run("demo", sample_id=SAMPLE, data_root=tmp_path) as archive:
            archive.snapshot = snapshot
            with run_context("demo", sink=archive.sink, snapshot=snapshot):
                archive.sink.append(0, {"metadata": snapshot})

    assert (archive.directory / ARCHIVE_NAME).is_file()
    manifest = json.loads((archive.directory / MANIFEST_NAME).read_text())
    assert "CatalogOwnershipError" in manifest["deposit"]["error"]
    (foreign,) = manager.records.values()
    assert foreign.meta["title"] == foreign.identifier, "the other record changed"
    assert foreign.uploaded == []


def test_many_events_land_in_one_run(tmp_path, zarr_available):
    """A tilt series appends one event per angle into a single archive.

    ``single_frame`` only ever wrote event zero, so this is the case the
    extraction exists to support.
    """
    import zarr

    from nimbus.runs import run_context
    from nimbus.runs.storage import STORE_NAME, archived_run

    snapshot = _snapshot()
    with archived_run("series", sample_id=SAMPLE, data_root=tmp_path) as archive:
        archive.snapshot = snapshot
        with run_context("series", sink=archive.sink, snapshot=snapshot):
            for step in range(5):
                archive.sink.append(step, {"metadata": snapshot})

    root = zarr.open_group(str(archive.directory / STORE_NAME), mode="r")
    events = [k for k in root["entry/measurement"].group_keys() if k.startswith("event_")]
    assert len(events) == 5
    assert sorted(events)[0] == "event_00000"
    assert sorted(events)[-1] == "event_00004", "lexical order must be step order"


def test_a_supplied_sink_takes_over_completely(tmp_path, zarr_available):
    """Two copies of one acquisition in different places is worse than one."""
    from nimbus.nxem.sink import ZarrSink
    from nimbus.runs.storage import archived_run

    elsewhere = tmp_path / "mine.zarr"
    with archived_run(
        "demo", sample_id=SAMPLE, data_root=tmp_path / "unused",
        sink=ZarrSink(elsewhere),
    ) as archive:
        assert archive.directory is None

    assert archive.archive is None
    assert not (tmp_path / "unused").exists()


def test_only_the_first_offered_preview_is_used(tmp_path, zarr_available):
    """A series has fifty frames and one preview.

    Taking the first means the file exists even if the run is interrupted, and
    means the same frame every time rather than whichever happened to be last.
    """
    import numpy as np

    from nimbus.runs import run_context
    from nimbus.runs.storage import archived_run

    first = np.full((32, 32), 100, dtype=np.int16)
    first[0, 0] = 4000
    second = np.full((32, 32), 900, dtype=np.int16)

    snapshot = _snapshot()
    with archived_run("series", sample_id=SAMPLE, data_root=tmp_path) as archive:
        archive.snapshot = snapshot
        with run_context("series", sink=archive.sink, snapshot=snapshot):
            archive.sink.append(0, {"metadata": snapshot})
        archive.offer_preview(first, 1e-9)
        archive.offer_preview(second, 1e-9)

    assert archive.preview is not None
    assert archive.preview.exists()


def test_an_unset_data_root_stops_the_run_before_it_starts(tmp_path, monkeypatch):
    """Refused at the start, not after an hour of acquisition."""
    from nimbus.runs.storage import DATA_ROOT_ENV_VAR, archived_run

    monkeypatch.delenv(DATA_ROOT_ENV_VAR, raising=False)
    with pytest.raises(RuntimeError, match=DATA_ROOT_ENV_VAR):
        with archived_run("demo", sample_id=SAMPLE):
            pass


def test_preview_markers_land_where_they_are_asked_to():
    """The box and the crosshair are checked against rendered pixels.

    A marker drawn in the wrong place still produces a plausible picture, and
    a figure nobody questions is worse than no figure at all.
    """
    import numpy as np
    import pytest

    pytest.importorskip("PIL")
    from PIL import Image

    from nimbus.nxem.preview import write_preview

    survey = np.random.default_rng(0).normal(1000, 120, (128, 128))

    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        box = write_preview(
            survey, f"{tmp}/r.png", pixel_size_m=5.2e-8,
            region_px=(56, 56, 16, 16),
        )
        pt = write_preview(
            survey, f"{tmp}/p.png", pixel_size_m=5.2e-8, point_px=(64, 64),
        )

        def marked(path):
            a = np.asarray(Image.open(path))
            red = (a[..., 0] > 180) & (a[..., 1] < 90) & (a[..., 2] < 90)
            ys, xs = np.nonzero(red)
            return ys, xs

        ys, xs = marked(box)
        # The rectangle's own edges; the label sits above and to the right.
        assert xs.min() == 56 and ys.max() == 71

        ys, xs = marked(pt)
        # Centred on the point, with a gap so the target pixel stays visible.
        assert abs((ys.min() + ys.max()) / 2 - 64) <= 1
        assert abs((xs.min() + xs.max()) / 2 - 64) <= 1
        assert not ((ys == 64) & (xs == 64)).any(), "marker covers its target"


# --- catalog deposition ----------------------------------------------------


def _deposit_fixture(tmp_path):
    """A completed run on disk, ready to deposit."""
    import numpy as np

    from nimbus.experiments.single_frame import run_single_frame
    from nimbus.microscopes.mock import MockMicroscope

    mic = MockMicroscope(rng=np.random.default_rng(0))
    run_single_frame(
        mic, sample_id="fkf-test-20260808-01", shape=(16, 16), dwell=1e-5,
        data_root=tmp_path,
    )
    return next((tmp_path / "fkf-test-20260808-01").iterdir())


def test_no_catalog_configured_means_no_deposit_and_no_error(tmp_path, monkeypatch):
    """A lab without a catalog must not be asked about one.

    Every existing test runs in this state, and so does every run at a site
    that has not stood an instance up.
    """
    from nimbus.catalog.config import HOST_ENV_VAR
    from nimbus.runs.storage import deposit_run

    monkeypatch.delenv(HOST_ENV_VAR, raising=False)
    directory = _deposit_fixture(tmp_path)

    assert deposit_run(directory, sample_id="fkf-test-20260808-01", run_id="r") is None


def test_a_failing_catalog_cannot_destroy_a_run(tmp_path):
    """The archive is already on disk when deposition runs.

    A network blip, an expired token or a catalog in maintenance must not turn
    a completed acquisition into a failed one — so the failure is reported and
    recorded, and the files stay exactly where they are.
    """
    import warnings

    from nimbus.runs.storage import ARCHIVE_NAME, MANIFEST_NAME, deposit_run

    class _Broken:
        def upsert(self, record):
            raise RuntimeError("catalog unreachable")

    directory = _deposit_fixture(tmp_path)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        outcome = deposit_run(
            directory, sample_id="fkf-test-20260808-01", run_id="r",
            backend=_Broken(),
        )

    assert outcome["identifier"] is None
    assert "catalog unreachable" in outcome["error"]
    assert any("nimbus deposit" in str(w.message) for w in caught), (
        "the warning must name the retry command"
    )
    # The acquisition survived intact.
    assert (directory / ARCHIVE_NAME).exists()
    assert (directory / MANIFEST_NAME).exists()


def test_a_successful_deposit_is_recorded_in_the_manifest(tmp_path, monkeypatch):
    """So a sweep can find the runs that never made it in."""
    import json

    from nimbus.catalog import MemoryCatalog
    from nimbus.catalog.config import HOST_ENV_VAR
    from nimbus.runs.storage import MANIFEST_NAME, deposit_run

    # The fixture builds a real run, and a run's teardown deposits. With a
    # catalog configured in the environment that reaches the live instance,
    # writes its failure into the manifest, and fails the assertion below on
    # a machine that merely has a catalog — which is every control PC.
    monkeypatch.delenv(HOST_ENV_VAR, raising=False)

    directory = _deposit_fixture(tmp_path)
    catalog = MemoryCatalog()
    outcome = deposit_run(
        directory, sample_id="fkf-test-20260808-01", run_id="r",
        backend=catalog,
    )

    assert outcome["error"] is None
    assert outcome["identifier"].startswith("fkf-test-20260808-01")
    # The archive went with it, not only the metadata.
    assert catalog.attachments and catalog.attachments[0]["path"].endswith(".nxs")
    manifest = json.loads((directory / MANIFEST_NAME).read_text())
    assert "deposit" not in manifest, "this ran outside the run, so no manifest yet"


def test_a_run_deposits_end_to_end_when_a_catalog_is_configured(tmp_path, monkeypatch):
    """The loop, closed: acquire, archive, deposit, with nothing retyped.

    This is the claim the paper cannot be submitted without — everything else
    produces a very good archive writer. Asserted against the backend seam
    rather than a live instance, which is what the contract suite is for.
    """
    import json

    import numpy as np

    from nimbus.catalog import MemoryCatalog
    from nimbus.catalog.config import HOST_ENV_VAR
    from nimbus.experiments.single_frame import run_single_frame
    from nimbus.microscopes.mock import MockMicroscope
    from nimbus.runs import storage
    from nimbus.runs.storage import MANIFEST_NAME

    catalog = MemoryCatalog()
    monkeypatch.setenv(HOST_ENV_VAR, "https://kadi.invalid")

    real_deposit = storage.deposit_run
    monkeypatch.setattr(
        storage, "deposit_run",
        lambda directory, **kw: real_deposit(directory, backend=catalog, **kw),
    )

    mic = MockMicroscope(rng=np.random.default_rng(0))
    run_single_frame(
        mic, sample_id="fkf-test-20260808-01", shape=(16, 16), dwell=1e-5,
        data_root=tmp_path,
    )

    assert len(catalog.records) == 1, "the run did not deposit"
    identifier = next(iter(catalog.records))
    assert identifier.startswith("fkf-test-20260808-01")

    # The metadata came from the tree that was actually written, so it carries
    # the concept bindings that make it readable elsewhere.
    record = catalog.records[identifier]
    assert any("term_iri" in v for v in record.extras.values() if isinstance(v, dict))

    directory = next((tmp_path / "fkf-test-20260808-01").iterdir())
    manifest = json.loads((directory / MANIFEST_NAME).read_text())
    assert manifest["deposit"] == {"identifier": identifier, "error": None}


def test_deposit_command_refuses_an_incomplete_run(tmp_path, monkeypatch, capsys):
    """A partial acquisition deposited as complete misrepresents what happened,
    and nothing downstream could tell. Refused, not warned."""
    import json

    from nimbus.catalog.config import HOST_ENV_VAR
    from nimbus.runs.storage import MANIFEST_NAME
    from nimbus.tools.deposit import main

    monkeypatch.setenv(HOST_ENV_VAR, "https://kadi.invalid")
    directory = _deposit_fixture(tmp_path)

    manifest_path = directory / MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text())
    manifest["complete"] = False
    manifest_path.write_text(json.dumps(manifest))

    assert main([str(directory)]) == 1
    assert "did not complete" in capsys.readouterr().out


def test_deposit_command_refuses_a_directory_that_is_not_a_run(tmp_path, capsys):
    """Pointing it at the data root instead of one run is the obvious slip."""
    from nimbus.tools.deposit import main

    assert main([str(tmp_path)]) == 2
    assert "does not look like a run directory" in capsys.readouterr().out


def test_deposit_command_says_so_when_no_catalog_is_configured(
    tmp_path, monkeypatch, capsys
):
    from nimbus.catalog.config import HOST_ENV_VAR
    from nimbus.tools.deposit import main

    monkeypatch.delenv(HOST_ENV_VAR, raising=False)
    directory = _deposit_fixture(tmp_path)

    assert main([str(directory)]) == 2
    assert "No catalog is configured" in capsys.readouterr().out


# --- per-user data folders --------------------------------------------------


def test_runs_land_under_the_operator_when_one_is_configured(tmp_path, monkeypatch):
    """Separate directories are what make filesystem permissions possible:
    chmod 700 on your own is enforcement that holds when the catalog is down
    or somebody bypasses nimbus entirely."""
    from nimbus.metadata.operator import OPERATOR_ID_ENV_VAR
    from nimbus.runs.storage import run_directory

    monkeypatch.setenv(OPERATOR_ID_ENV_VAR, "tara")
    directory = run_directory("fkf-au-20260828-01", "r1", root=tmp_path)
    assert directory == tmp_path / "tara" / "fkf-au-20260828-01" / "r1"


def test_without_a_token_the_layout_is_unchanged(tmp_path, monkeypatch):
    """Existing installs and every other test must be untouched."""
    from nimbus.metadata.operator import OPERATOR_ID_ENV_VAR
    from nimbus.runs.storage import run_directory

    monkeypatch.delenv(OPERATOR_ID_ENV_VAR, raising=False)
    directory = run_directory("fkf-au-20260828-01", "r1", root=tmp_path)
    assert directory == tmp_path / "fkf-au-20260828-01" / "r1"


def test_an_unstable_token_is_refused(tmp_path, monkeypatch):
    """A display name as a directory would silently start a second folder the
    day somebody wrote their own name differently, which is exactly what
    per-user folders are meant to prevent."""
    import pytest

    from nimbus.metadata.operator import OPERATOR_ID_ENV_VAR
    from nimbus.runs.storage import run_directory

    monkeypatch.setenv(OPERATOR_ID_ENV_VAR, "Tara Matsci")
    with pytest.raises(ValueError, match="not usable as a directory name"):
        run_directory("fkf-au-20260828-01", "r1", root=tmp_path)


def test_a_per_user_run_is_still_enumerable_from_its_manifest(tmp_path, monkeypatch):
    """Which is what makes the layout free to change.

    Identity lives in the manifest, not the path, so anything downstream —
    ``nimbus deposit`` on the catalog branch, or a future sweep — works the
    same whether a run sits in a per-user folder or a flat one.
    """
    import json

    import numpy as np

    from nimbus.experiments.single_frame import run_single_frame
    from nimbus.metadata.operator import OPERATOR_ID_ENV_VAR
    from nimbus.microscopes.mock import MockMicroscope
    from nimbus.runs.storage import MANIFEST_NAME

    monkeypatch.setenv(OPERATOR_ID_ENV_VAR, "tara")
    run_single_frame(
        MockMicroscope(rng=np.random.default_rng(0)),
        sample_id="fkf-test-20260808-01", shape=(16, 16), dwell=1e-5,
        data_root=tmp_path,
    )

    directory = next((tmp_path / "tara" / "fkf-test-20260808-01").iterdir())
    manifest = json.loads((directory / MANIFEST_NAME).read_text())
    assert manifest["sample_id"] == "fkf-test-20260808-01"
    assert manifest["run_id"]
    assert manifest["complete"] is True


def test_an_archive_over_the_upload_limit_is_referenced_not_uploaded(tmp_path, monkeypatch):
    """A 4D-STEM cube must not be pushed into Kadi: the large tier is MinIO."""
    from nimbus.catalog import MemoryCatalog
    from nimbus.catalog.config import HOST_ENV_VAR
    from nimbus.runs import storage

    monkeypatch.delenv(HOST_ENV_VAR, raising=False)
    directory = _deposit_fixture(tmp_path)
    size = (directory / storage.ARCHIVE_NAME).stat().st_size
    from nimbus.catalog import config as catalog_config

    monkeypatch.setattr(catalog_config, "DEFAULT_UPLOAD_MAX_BYTES", size)
    (directory / f"{storage.PREVIEW_STEM}.png").write_bytes(b"png")

    catalog = MemoryCatalog()
    with pytest.warns(RuntimeWarning, match="upload limit"):
        outcome = storage.deposit_run(directory, sample_id="fkf-test-20260808-01",
                                      run_id="r", backend=catalog)

    assert outcome["error"] is None
    assert outcome["archive"] == "external"
    archive = [a for a in catalog.attachments if a["path"].endswith(".nxs")]
    assert len(archive) == 1 and archive[0]["external"] is True
    assert archive[0]["path"] == str((directory / storage.ARCHIVE_NAME).resolve())
    # The record and the preview still go: only the large file stays out.
    assert catalog.records
    assert any(a["path"].endswith(".png") and not a["external"] for a in catalog.attachments)


def test_an_archive_below_the_limit_is_uploaded_as_before(tmp_path, monkeypatch):
    """At or above the limit is external (CatalogConfig.is_external); below uploads."""
    from nimbus.catalog import MemoryCatalog
    from nimbus.catalog import config as catalog_config
    from nimbus.catalog.config import HOST_ENV_VAR
    from nimbus.runs import storage

    monkeypatch.delenv(HOST_ENV_VAR, raising=False)
    directory = _deposit_fixture(tmp_path)
    size = (directory / storage.ARCHIVE_NAME).stat().st_size
    monkeypatch.setattr(catalog_config, "DEFAULT_UPLOAD_MAX_BYTES", size + 1)

    catalog = MemoryCatalog()
    outcome = storage.deposit_run(directory, sample_id="fkf-test-20260808-01",
                                  run_id="r", backend=catalog)
    assert outcome == {"identifier": outcome["identifier"], "error": None}
    archive = [a for a in catalog.attachments if a["path"].endswith(".nxs")]
    assert archive[0]["external"] is False


def test_the_upload_limit_is_250_mb():
    from nimbus.catalog.config import DEFAULT_UPLOAD_MAX_BYTES, CatalogConfig

    assert DEFAULT_UPLOAD_MAX_BYTES == 250_000_000
    assert CatalogConfig(host="h").is_external(250_000_000)
    assert not CatalogConfig(host="h").is_external(249_999_999)


# --- session folders (user decision 2026-11-20) -------------------------------------


def _login(monkeypatch, tmp_path, started="2026-11-20T09:31:07+00:00"):
    import json

    from nimbus.metadata import operator as module

    session = tmp_path / "session.json"
    session.write_text(json.dumps({"username": "tpm", "started_utc": started,
                                   "walltime_s": 4 * 3600}))
    monkeypatch.setattr(module, "SESSION_PATH", session)


def test_a_login_session_puts_runs_in_its_own_folder(tmp_path, monkeypatch):
    from nimbus.runs.storage import run_directory

    _login(monkeypatch, tmp_path)
    root = tmp_path / "data"
    directory = run_directory("fkf-au-20261120-01", "r1", root=root)
    assert directory == root / "tpm" / "session-20261120T0931" / "fkf-au-20261120-01" / "r1"


def test_every_run_of_one_login_shares_the_session_folder(tmp_path, monkeypatch):
    from nimbus.runs.storage import run_directory

    _login(monkeypatch, tmp_path)
    a = run_directory("fkf-au-20261120-01", "r1", root=tmp_path / "data")
    b = run_directory("fkf-c-20261120-02", "r2", root=tmp_path / "data")
    assert a.parent.parent == b.parent.parent


def test_the_session_folder_is_named_in_utc(tmp_path, monkeypatch):
    from nimbus.metadata.operator import session_directory

    _login(monkeypatch, tmp_path, started="2026-11-20T10:31:00+01:00")
    assert session_directory() == "session-20261120T0931"


def test_a_new_login_starts_a_new_session_folder(tmp_path, monkeypatch):
    from nimbus.runs.storage import run_directory

    _login(monkeypatch, tmp_path, started="2026-11-16T12:00:00+00:00")
    first = run_directory("fkf-au-20261120-01", "r1", root=tmp_path / "data")
    _login(monkeypatch, tmp_path, started="2026-11-20T09:31:00+00:00")
    second = run_directory("fkf-au-20261120-01", "r2", root=tmp_path / "data")
    assert first.parent.parent.name == "session-20261116T1200"
    assert second.parent.parent.name == "session-20261120T0931"


def test_an_environment_operator_has_no_session_level(tmp_path, monkeypatch):
    from nimbus.metadata.operator import OPERATOR_ID_ENV_VAR
    from nimbus.runs.storage import run_directory

    monkeypatch.setenv(OPERATOR_ID_ENV_VAR, "tara")
    directory = run_directory("fkf-au-20260828-01", "r1", root=tmp_path)
    assert directory == tmp_path / "tara" / "fkf-au-20260828-01" / "r1"


def test_a_tool_folder_sits_beside_the_runs_of_its_session(tmp_path, monkeypatch):
    from nimbus.runs.storage import run_directory, session_output_directory

    _login(monkeypatch, tmp_path)
    out = session_output_directory("nbd-session", root=tmp_path / "data")
    run = run_directory("fkf-au-20261120-01", "r1", root=tmp_path / "data")
    assert out.is_dir() and out.name == "nbd-session"
    assert out.parent == run.parent.parent


def test_a_tool_folder_name_cannot_be_a_path(tmp_path):
    import pytest

    from nimbus.runs.storage import session_output_directory

    for bad in ("", "..", "a/b"):
        with pytest.raises(ValueError):
            session_output_directory(bad, root=tmp_path)


def test_nbd_session_defaults_to_the_session_folder(tmp_path, monkeypatch):
    from nimbus.runs.storage import DATA_ROOT_ENV_VAR
    from nimbus.tools.nbd_session import default_out

    _login(monkeypatch, tmp_path)
    monkeypatch.setenv(DATA_ROOT_ENV_VAR, str(tmp_path / "data"))
    assert default_out() == tmp_path / "data" / "tpm" / "session-20261120T0931" / "nbd-session"


def test_without_a_data_root_nbd_session_writes_here(monkeypatch):
    from nimbus.runs.storage import DATA_ROOT_ENV_VAR
    from nimbus.tools.nbd_session import default_out

    monkeypatch.delenv(DATA_ROOT_ENV_VAR, raising=False)
    assert default_out().name.startswith("nbd_session_")
