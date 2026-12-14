"""Where a run's files go on disk.

Two things are decided here and nowhere else: the root, which is a site fact,
and the layout beneath it, which is a package convention.

**The root comes from the environment and has no default.** Same rule as
``microscopes/transport.py::resolve_host`` and
``catalog/config.py::PAT_ENV_VAR``: no path is correct at more than one
installation, and a wrong-but-plausible default is worse than a refusal —
data written somewhere nobody looks is the storage equivalent of connecting to
the wrong instrument, in that it looks like success until someone goes looking.

**The layout is session, then sample**::

    <root>/[<operator>/][<session>/]<sample_id>/<run_id>/
                       ├── store.zarr/        working store, resumable
                       ├── acquisition.nxs    the archive
                       └── run.json           enumerable without opening HDF5

``<session>`` is ``session-YYYYMMDDTHHMM``, from the ``nimbus login`` start
time (user decision 2026-11-20): one folder per booking, holding its runs and
the guided-session files (``session_output_directory``), instead of runs and
session files mixed in the operator's folder. Without a login session there
is no session level. Within a session the layout is sample first, because a
catalog record links an acquisition to a *sample*. Chronology is not lost: run
identifiers are timestamped and lexically sortable
(``runs/sink.py::new_run_id``), so sorting a sample's runs by name sorts them
by time.
"""

from __future__ import annotations

import contextlib
import json
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

from ..metadata.conventions import validate_sample_id
from ..metadata.operator import operator_directory

#: Environment variable holding the root directory for acquired data.
DATA_ROOT_ENV_VAR = "NIMBUS_DATA_ROOT"

#: Names of the artifacts inside a run directory. Referenced rather than
#: repeated so the manifest, the writer and any future sweep agree.
STORE_NAME = "store.zarr"
ARCHIVE_NAME = "acquisition.nxs"
MANIFEST_NAME = "run.json"

#: Stem of the quick-look image; the extension follows the chosen format.
PREVIEW_STEM = "preview"


def resolve_data_root(root: str | Path | None = None) -> Path:
    """The directory acquired data is written under, explicit or from the
    environment.

    Raises rather than falling back. A default here would put a run somewhere
    the operator did not choose — and unlike a wrong microscope address, which
    fails immediately, a wrong data root succeeds and is discovered only when
    someone cannot find the data.
    """
    if root:
        return Path(root).expanduser()

    value = os.environ.get(DATA_ROOT_ENV_VAR)
    if not value:
        raise RuntimeError(
            f"No data root given and {DATA_ROOT_ENV_VAR} is not set. Pass "
            f"root= explicitly, or set {DATA_ROOT_ENV_VAR} to the directory "
            "acquired data should be written under. There is no default: no "
            "path is correct at more than one installation, and writing to a "
            "guessed location succeeds silently."
        )
    return Path(value).expanduser()


def session_base(root: str | Path | None = None) -> Path:
    """``<root>/[<operator>/][<session>/]``: where this session's files go."""
    from ..metadata.operator import session_directory

    base = resolve_data_root(root)
    user = operator_directory()
    if user:
        base = base / user
        session = session_directory()
        if session:
            base = base / session
    return base


def session_output_directory(name: str, root: str | Path | None = None,
                             *, create: bool = True) -> Path:
    """A named folder for a tool's own files in this session (e.g. ``nbd-session``)."""
    if not name or "/" in name or "\\" in name or name in (".", ".."):
        raise ValueError(f"{name!r} is not usable as a directory name")
    directory = session_base(root) / name
    if create:
        directory.mkdir(parents=True, exist_ok=True)
    return directory


def run_directory(
    sample_id: str,
    run_id: str,
    *,
    root: str | Path | None = None,
    create: bool = False,
) -> Path:
    """``<root>/<sample_id>/<run_id>/`` for one acquisition.

    ``sample_id`` is validated **before** it becomes a path component. The
    identifier rule (``^[a-z0-9-_]+$``, enforced in ``metadata/conventions``)
    already excludes separators, dots and traversal, so validating here means
    the filesystem never sees a name the catalog would refuse — and the two
    cannot drift, because this calls the same function the archive does.

    ``run_id`` is not validated: it is minted by ``new_run_id`` rather than
    supplied by a user, so it is checked for shape instead — a caller passing
    something path-like is a programming error worth failing on loudly.
    """
    validate_sample_id(sample_id)

    if not run_id or "/" in run_id or "\\" in run_id or run_id in (".", ".."):
        raise ValueError(
            f"run_id {run_id!r} is not usable as a directory name. Run "
            "identifiers come from runs.sink.new_run_id(); a path-like value "
            "here means one was constructed by hand."
        )

    # Per-user when a token is configured, flat when it is not. Separate
    # directories are what make filesystem permissions possible — chmod 700 on
    # your own is enforcement that holds when the catalog is down or somebody
    # bypasses nimbus entirely — and they turn "delete my data" into removing
    # one folder rather than picking runs out of shared sample directories.
    #
    # Mixed layouts are expected and fine: runs from before this stay where
    # they are, nothing enumerates the root, and both `nimbus deposit` and
    # resume take explicit paths.
    directory = session_base(root) / sample_id / run_id
    if create:
        directory.mkdir(parents=True, exist_ok=True)
    return directory


# --- the run archive ------------------------------------------------------


@dataclass(slots=True)
class RunArchive:
    """What one archived run produced, and the sink it wrote through.

    ``directory`` and ``archive`` are ``None`` when the caller supplied its own
    sink: it has taken over archiving, and writing to the data root as well
    would produce two copies of one acquisition in different places.
    """

    sink: Any
    run_id: str
    directory: Path | None = None
    archive: Path | None = None
    preview: Path | None = None
    #: Outcome of catalog deposition: ``{"identifier": ..., "error": ...}``, or
    #: ``None`` when no catalog is configured. Recorded rather than raised so a
    #: failed deposit is visible without having cost the acquisition.
    deposit: dict[str, Any] | None = None
    #: The acquisition snapshot, attached by the experiment. Supplies the
    #: manifest's vendor, model and timestamp, so those come from the same
    #: place the archive does rather than being restated.
    snapshot: dict | None = None
    #: Set by ``offer_preview``; rendered on exit once the sink has closed.
    _preview_source: tuple[Any, float | None, Any, Any, Any] | None = None

    def offer_preview(
        self,
        image: Any,
        pixel_size_m: float | None = None,
        *,
        region_px: tuple[int, int, int, int] | None = None,
        point_px: tuple[int, int] | None = None,
        points_px: Any = None,
    ) -> None:
        """Nominate a frame for the quick-look image.

        Optional, and only the first offer is taken. A tilt series has fifty
        frames and one preview; taking the first means the file is written even
        if the run is interrupted, and means the same frame every time rather
        than whichever happened to be last.

        ``region_px`` and ``point_px`` mark where on this frame the measurement
        was taken — a box for a spectrum image, a crosshair for a point
        spectrum. A survey with no marker records the area but not the place,
        which is the thing an operator actually wants to know later.

        ``points_px`` is the many-places case: one marker per measurement, for
        a loop that visited several. They are numbered in the order given.
        """
        if self._preview_source is None:
            self._preview_source = (
                image, pixel_size_m, region_px, point_px, points_px,
            )


@contextlib.contextmanager
def archived_run(
    experiment: str,
    *,
    sample_id: str,
    run_id: str | None = None,
    data_root: str | Path | None = None,
    sink: Any = None,
    preview: str | None = "png",
    resume_from: str | Path | None = None,
    decisions: "Sequence[Mapping[str, Any]]" = (),
    deposit_incomplete: "bool | Callable[[RunArchive], bool]" = True,
) -> "Iterator[RunArchive]":
    """Open a run directory and a sink; package and describe it on exit.

    This is what ``single_frame`` did inline. Extracted because the other four
    experiments did **none** of it: their ``sink`` defaulted to ``None`` and
    they archived nothing at all unless a caller built one by hand, so running
    ``run_point_eds`` produced objects in memory and no NXem.

    Composes with ``run_context`` rather than replacing it — that owns the run
    identity, the logging and the guaranteed ``close()``. This owns *where the
    files go*. Nest them::

        with archived_run("point_eds", sample_id=..., ) as archive:
            with run_context("point_eds", sink=archive.sink, ...) as run:
                archive.sink.append(0, payload)      # any number of events
            # run_context has closed and consolidated the store by here
        # archived_run has packaged the .nxs and written run.json by here

    Packaging deliberately happens **after** the sink closes, so it reads a
    consolidated store. ``run_context`` closes and consolidates on the failure
    path too, so this holds for a run that raised.

    **A refused run is not a run.** When another client holds the run lock
    (``InstrumentBusyError``) before any step was written, nothing is packaged,
    previewed, deposited or described: the directory keeps only its working
    store, marked incomplete. The refusal itself is reported to whoever asked,
    which is where it belongs.

    **A run that raised is still archived, and says so.** This reverses an
    earlier decision — that a failed run should leave no ``.nxs`` "implying it
    succeeded" — which was right only because completeness did not survive
    packaging: ``read_store`` dropped the store's ``complete`` attribute, so
    every archive looked finished. Now that it travels into ``entry/nimbus``,
    refusing to package costs the data and buys nothing. An interrupted run
    previously left only the working store, which is not deposited, not
    NXem-validatable and unreadable by every NeXus tool — so a crash at
    particle 28 of 30 discarded all 28.

    ``deposit_incomplete`` decides whether a run that did not finish is
    deposited. ``True`` (the default) keeps the rule above: deposited and
    marked incomplete. A callable is asked at teardown -- only when a catalog
    is configured -- and an interactive tool uses it to let the operator
    choose (2026-11-26: a Ctrl-C at 80/900 put a 1.9 GB mostly-empty cube into
    Kadi unasked). A run not deposited says so in the manifest and can be
    deposited later with ``nimbus deposit``.

    Passing ``sink`` hands archiving to the caller entirely: nothing is written
    to the data root and ``directory`` comes back ``None``.

    ``resume_from`` is a path to an **existing store**. A resumed run must
    continue the directory it was interrupted in rather than open a second one
    beside it — two half-archives of one acquisition are worse than one
    complete record, and the run id has to stay the same or the resumed steps
    are attributed to a run that never happened.
    """
    from ..microscopes.tfs.transport import InstrumentBusyError
    from ..nxem.sink import ZarrSink
    from .sink import new_run_id

    decisions = tuple(dict(record) for record in decisions)
    if sink is not None:
        if decisions:
            # A caller-supplied sink is opened by someone else, so there is no
            # moment at which this function could write the records before the
            # acquisition. Refused rather than dropped: an agent-requested run
            # must not archive without the decision that produced it.
            raise TypeError(
                "decision records were passed with a caller-supplied sink, "
                "which cannot store them; an agent-requested run must not "
                "archive without its decision"
            )
        yield RunArchive(sink=sink, run_id=run_id or new_run_id())
        return

    if resume_from is not None:
        # The store, not the run directory — that is what read_resume_state
        # takes and what tilt_series already passes around.
        store = Path(resume_from)
        directory = store.parent
        archive = RunArchive(
            sink=ZarrSink(store, resume=True, decisions=decisions),
            run_id=run_id or "",
            directory=directory,
        )
    else:
        # Resolved before the instrument is touched: an unset data root should
        # stop a run at the start, not after an hour of acquisition.
        resolved_run_id = run_id or new_run_id()
        directory = run_directory(
            sample_id, resolved_run_id, root=data_root, create=True
        )
        archive = RunArchive(
            sink=ZarrSink(directory / STORE_NAME, decisions=decisions),
            run_id=resolved_run_id,
            directory=directory,
        )
    # Where the watchdog's stop file and event log are (runs.watchdog): the
    # data root this run writes under, when one is known.
    try:
        archive.sink.nimbus_data_root = resolve_data_root(data_root)
    except (RuntimeError, AttributeError):
        pass
    refused = False
    try:
        yield archive
    except InstrumentBusyError:
        # Another client holds the run lock and nothing was recorded: the
        # instrument was never touched, so there is no acquisition to archive.
        # Packaging and depositing it would put a record of a run that did not
        # happen into the catalog. A lock lost after steps were written is an
        # interrupted run, and takes the ordinary path below.
        refused = getattr(archive.sink, "steps_written", None) == 0
        raise
    finally:
        if not refused:
            _finish_run(
                archive,
                directory=directory,
                experiment=experiment,
                sample_id=sample_id,
                preview=preview,
                resume_from=resume_from,
                deposit_incomplete=deposit_incomplete,
            )


@contextlib.contextmanager
def _teardown_step(what: str) -> "Iterator[None]":
    """Run one teardown step; warn instead of raising if it fails.

    **Nothing here may raise.** The teardown runs in a ``finally``, so an
    exception from it would *replace* the acquisition's — the operator would be
    told the preview failed when what actually happened is that the detector
    dropped out an hour in. ``BaseException`` rather than ``Exception`` so a
    second Ctrl-C during teardown cannot do it either.

    Steps are guarded one at a time so they stay independent: a preview that
    fails must not cost the manifest, which is what records the run happened
    at all.
    """
    try:
        yield
    except BaseException as exc:  # noqa: BLE001 - teardown must not mask the run
        # Neutral about how the run ended: this fires on the failure path too,
        # where "the run finished" would be a second false statement on top of
        # whatever actually went wrong.
        warnings.warn(
            f"the run ended and {what} failed: {type(exc).__name__}: {exc}",
            RuntimeWarning,
            stacklevel=3,
        )


def _finish_run(
    archive: RunArchive,
    *,
    directory: Path,
    experiment: str,
    sample_id: str,
    preview: str | None,
    resume_from: str | Path | None,
    deposit_incomplete: "bool | Callable[[RunArchive], bool]" = True,
) -> None:
    """Package, preview, deposit and describe a run — finished or not."""
    from ..nxem.package import package

    store_path = directory / STORE_NAME
    if not store_path.exists() and resume_from is not None:
        store_path = Path(resume_from)

    with _teardown_step("packaging the .nxs"):
        package(store_path, directory / ARCHIVE_NAME)
        archive.archive = directory / ARCHIVE_NAME

    if preview and archive._preview_source is not None:
        with _teardown_step("writing the preview"):
            from ..nxem.preview import write_preview

            image, pixel_size_m, region_px, point_px, points_px = (
                archive._preview_source
            )
            archive.preview = write_preview(
                image,
                directory / f"{PREVIEW_STEM}.{preview}",
                pixel_size_m=pixel_size_m,
                fmt=preview,
                region_px=region_px,
                points_px=points_px,
                point_px=point_px,
            )

    # Deposited even when the run failed, and marked incomplete rather than
    # withheld. Data that exists but which the catalog has never heard of is
    # worse than a record that says plainly it is partial; ``upsert`` is
    # idempotent on run id, so resuming and re-depositing replaces this record
    # rather than adding a second one for the same acquisition.
    with _teardown_step("depositing into the catalog"):
        if _deposit_wanted(archive, deposit_incomplete):
            archive.deposit = deposit_run(
                directory, sample_id=sample_id, run_id=archive.run_id
            )
        else:
            archive.deposit = {
                "identifier": None, "error": None,
                "skipped": ("incomplete run, not deposited (operator's choice); "
                            f"`nimbus deposit {directory}` deposits it"),
            }

    # Last, and separately guarded: the manifest is how a run is found without
    # opening HDF5, so it is the one thing worth writing even if everything
    # above went wrong.
    with _teardown_step("writing the manifest"):
        write_manifest(
            archive,
            experiment=experiment,
            sample_id=sample_id,
            snapshot=archive.snapshot,
        )


def _is_simulated(store_path: Path) -> bool:
    """Whether a run's store says it came from the mock microscope."""
    try:
        from ..nxem.package import read_store

        model = read_store(store_path).get("/entry/measurement/instrument/fabrication/model")
    except Exception:  # noqa: BLE001 - unreadable is not evidence of a simulation
        return False
    return getattr(model, "value", None) == "mock"


def _deposit_wanted(archive: RunArchive,
                    policy: "bool | Callable[[RunArchive], bool]") -> bool:
    """Should this run be deposited? Finished runs always; the rest by ``policy``.

    The callable is consulted only when a catalog is configured, so nobody is
    asked about something their lab does not have.
    """
    if not bool(getattr(archive.sink, "_failed", False)) or policy is True:
        return True
    if policy is False:
        return False
    from ..catalog import CatalogConfig

    if CatalogConfig.from_env() is None:
        return True                     # deposit_run returns None: nothing happens
    return bool(policy(archive))


def _deposit_large(backend: Any, identifier: str, archive_path: Path, size: int, *,
                   sample_id: str, run_id: str, large_tier: Any, limit_bytes: int) -> str:
    """An archive over the upload limit: to the large tier, else referenced locally.

    Returns the note that goes into the deposit result.
    """
    from .large_tier import LargeTier, object_key

    limit = f"{limit_bytes / 1e6:.0f} MB"
    failure = None
    try:
        tier = large_tier if large_tier is not None else LargeTier.from_env()
    except ImportError as exc:
        tier, failure = None, str(exc)
    if tier is not None:
        try:
            uploaded = tier.upload(archive_path, object_key(sample_id, run_id, archive_path.name))
            backend.attach(identifier, uploaded.uri, external=True,
                           size_bytes=uploaded.size_bytes, sha256=uploaded.sha256)
            return (f"archive is {size / 1e6:.0f} MB, over the {limit} catalog upload "
                    f"limit; uploaded to the large tier as {uploaded.uri} "
                    f"({uploaded.parts} parts) and referenced with its size and SHA-256.")
        except Exception as exc:  # noqa: BLE001 - a failed upload must not cost the run
            failure = f"{type(exc).__name__}: {exc}"
    # Referenced, not uploaded: path, size and checksum go into the record, so
    # it still says what the data is and lets a copy be verified later.
    backend.attach(identifier, str(archive_path.resolve()), external=True)
    note = (f"archive is {size / 1e6:.0f} MB, over the {limit} catalog upload limit; "
            "recorded as an external reference (local path, size, SHA-256), not uploaded. ")
    note += (f"The large-tier upload failed ({failure}); retry with `nimbus deposit`."
             if failure else "No large tier (MinIO) is configured.")
    warnings.warn(f"deposited {identifier!r}, but {note}", RuntimeWarning, stacklevel=3)
    return note


def deposit_run(
    directory: Path,
    *,
    sample_id: str,
    run_id: str,
    backend: Any = None,
    large_tier: Any = None,
) -> dict[str, Any] | None:
    """Deposit a finished run into the catalog. ``None`` when none is configured.

    ``large_tier`` (``runs.large_tier.LargeTier``) is where an archive at or
    above the catalog's ``upload_max_bytes`` goes (``CatalogConfig.is_external``;
    250 MB by default); read from the environment when not given. Without one, or if its upload fails, the record references the
    local file instead, with a warning.

    **Off unless configured, and that is not a flag.** A lab with no catalog
    runs acquisitions, gets archives, and is never asked about something it
    does not have — the same shape as ``resolve_data_root``, which raises only
    when a path is actually needed.

    **A failed deposit never costs the acquisition.** The ``.nxs`` is already
    on disk by the time this runs; a network blip, an expired token or a
    catalog in maintenance must not turn a completed run into a failed one. So
    everything here is caught, reported in the return value, and written into
    the manifest — and ``nimbus deposit`` can redo it later, safely, because
    ``upsert`` is idempotent.

    The record is rebuilt from the store rather than held in memory, which is
    what makes that retry possible at all: the same function serves the run's
    own teardown and a deposit weeks afterwards.
    """
    from ..catalog import config as catalog_config

    config = None
    if backend is None:
        from ..catalog import CatalogConfig, KadiCatalog

        config = CatalogConfig.from_env()
        if config is None:
            return None
        # A simulated run never reaches a catalog configured from the
        # environment. Archives from MockMicroscope say so (fabrication/model
        # "mock"); without this, a simulator session -- the agent's, a demo, a
        # test -- on a machine with a catalog configured deposited mock data
        # into the real one. Checked before any client is built. An explicitly
        # passed backend still deposits: that is a deliberate choice, and how
        # the tests exercise this path.
        if _is_simulated(directory / STORE_NAME):
            return {"identifier": None, "error": None,
                    "skipped": "simulated run (instrument model 'mock'); not deposited"}
        backend = KadiCatalog(config)
    # One threshold, the catalog's own: a backend passed in directly (tests,
    # ``nimbus deposit`` with a built backend) uses the configured default.
    if config is None:
        config = catalog_config.CatalogConfig(
            host="", upload_max_bytes=catalog_config.DEFAULT_UPLOAD_MAX_BYTES)

    from ..catalog import record_from_tree
    from ..nxem.package import read_store

    store_path = directory / STORE_NAME
    try:
        record = record_from_tree(
            read_store(store_path), sample_id=sample_id, run_id=run_id
        )
        identifier = backend.upsert(record)

        archive_path = directory / ARCHIVE_NAME
        external_note = None
        if archive_path.exists():
            size = archive_path.stat().st_size
            if config.is_external(size):
                external_note = _deposit_large(backend, identifier, archive_path, size,
                                               sample_id=sample_id, run_id=run_id,
                                               large_tier=large_tier,
                                               limit_bytes=int(config.upload_max_bytes))
            else:
                backend.attach(identifier, str(archive_path))

        # **The preview goes too, and it is not decoration.** A record whose
        # only attachment is an opaque HDF5 is not findable in any sense a
        # colleague would recognise: browsing a collection would mean
        # downloading several megabytes and writing code to see whether the
        # acquisition is the one you wanted. The catalog renders an image
        # inline, so this is what makes the record answer "what is this?"
        # without leaving the page.
        #
        # Attached after the archive deliberately: the archive is the record
        # and must land first, and a preview that fails to upload must not
        # take a successful deposit with it.
        for preview_path in sorted(directory.glob(f"{PREVIEW_STEM}.*")):
            try:
                backend.attach(identifier, str(preview_path))
            except Exception as exc:  # noqa: BLE001 — a preview is not the record
                warnings.warn(
                    f"deposited {identifier!r} but could not attach "
                    f"{preview_path.name}: {type(exc).__name__}: {exc}. "
                    "The archive is deposited; only the preview is missing.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        outcome: dict[str, Any] = {"identifier": identifier, "error": None}
        if external_note:
            outcome["archive"] = "external"
            outcome["archive_note"] = external_note
        return outcome
    except Exception as exc:  # noqa: BLE001 - a deposit may not fail a run
        warnings.warn(
            # Neutral about how the run ended, as in _teardown_step: this also
            # fires for an interrupted run, where "completed" would be false.
            f"the run was archived, but depositing it into the "
            f"catalog failed: {type(exc).__name__}: {exc}. The archive is at "
            f"{directory}. Retry with: nimbus deposit {directory}",
            RuntimeWarning,
            stacklevel=2,
        )
        return {"identifier": None, "error": f"{type(exc).__name__}: {exc}"}


def write_manifest(archive: RunArchive, *, experiment: str, sample_id: str,
                   snapshot: dict | None = None) -> Path | None:
    """A small flat record beside the run, for enumeration without HDF5.

    Deliberately **not** authoritative — the ``.nxs`` holds the metadata, and
    anything here contradicting it is wrong by definition. Its job is to let a
    catalog sweep list runs, and see which completed, without opening every
    archive.
    """
    if archive.directory is None:
        return None

    # Falls back to what the sink actually wrote. An experiment may set
    # ``archive.snapshot`` explicitly, but historically only one ever did, and the
    # silent result was a manifest whose vendor, model and start time were all
    # null — readable as "an instrument nobody identified". Deriving it from
    # the store removes the step somebody has to remember.
    snapshot = snapshot or getattr(archive.sink, "first_snapshot", None) or {}
    files = {"store": STORE_NAME, "archive": ARCHIVE_NAME}
    if archive.preview is not None:
        files["preview"] = archive.preview.name

    payload = {
        "run_id": archive.run_id,
        # Present only when a catalog is configured. A sweep looking for runs
        # that never made it in wants the ones where this is non-null and
        # carries an error.
        **({"deposit": archive.deposit} if archive.deposit is not None else {}),
        "sample_id": sample_id,
        "experiment": experiment,
        "started_utc": snapshot.get("timestamp_utc"),
        "vendor": snapshot.get("vendor"),
        "instrument_model": snapshot.get("instrument_model"),
        # Mirrored from the snapshot, like vendor and model above — the
        # authoritative copy is entry/experiment_description in the .nxs. It is
        # here because "which of these forty runs was the good one" is a
        # question asked against a directory listing, not against HDF5.
        "note": snapshot.get("note"),
        "files": files,
        # Mirrors the store's own flag, so an interrupted run is visible from a
        # directory listing rather than only from inside the Zarr attributes.
        "complete": bool(getattr(archive.sink, "closed", False))
        and not bool(getattr(archive.sink, "_failed", False)),
    }
    path = archive.directory / MANIFEST_NAME
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return path


def warn_save_dir_deprecated(experiment: str) -> None:
    """Announce that ``save_dir`` is superseded, once per run.

    It writes a quantem ``.zip`` and predates the NXem work. Since 2026-08-19
    every experiment archives by default, so ``save_dir`` is a second and
    weaker output path: no instrument state beyond what quantem's metadata
    dictionary holds, no sample identity usable as a catalog key, no
    conventions block, and nothing a NeXus reader can open.

    Kept working rather than removed in the experiments that shipped with it
    — something outside this repository may depend on it, and the cost of
    keeping it is one warning. Experiments that adopted archiving later
    (``tracked_tilt_series``) never expose ``save_dir`` at all. Emitted from the
    experiment entry point rather than at each write, so a particle loop over
    two hundred particles says this once.
    """
    warnings.warn(
        f"save_dir is deprecated in {experiment} and will be removed. Every "
        "experiment now archives to NIMBUS_DATA_ROOT as NXem by default — a "
        "Zarr working store, a packaged .nxs, a preview and a manifest. The "
        "quantem .zip that save_dir writes carries no sample identity, no "
        "conventions block and no per-event instrument state, so it cannot be "
        "deposited in a catalog or read by a NeXus tool. Drop save_dir, or "
        "pass data_root= to choose where the archive goes.",
        DeprecationWarning,
        stacklevel=3,
    )
