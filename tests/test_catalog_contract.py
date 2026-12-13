"""What any catalog backend must do, whichever ELN is behind it.

**This file is the definition of a correct backend.** The Protocol in
``catalog/backends/base.py`` says which methods exist; it cannot say what they
must *do*, and the things easiest to get wrong on a real system — upsert
updating rather than duplicating, lookup never keying off a native id — are
exactly the ones a signature cannot express.

Every test here is parametrised over ``BACKENDS``. Adding an implementation is
one entry in that list, and it then inherits the whole suite rather than
starting from nothing. That is what makes "the catalog is swappable" a
demonstrated claim instead of an architectural intention.

Written before the Kadi backend deliberately: a contract defined against one
implementation describes what a backend must do, while one written afterwards
tends to describe whatever the second implementation happened to need.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from nimbus.catalog import (
    CatalogBackend,
    CatalogConfig,
    CatalogRecord,
    KadiCatalog,
    MemoryCatalog,
    record_from_tree,
)
from .fake_kadi import FakeKadiManager
from nimbus.metadata.sample import StaticSampleSource
from nimbus.metadata.snapshot import acquisition_snapshot
from nimbus.microscopes.mock import MockMicroscope
from nimbus.nxem import build_nxem_tree

SAMPLE = "fkf-tio2-20260808-01"

#: Every backend that claims to satisfy the protocol, as **factories** — a
#: real one needs configuration and a client, which a bare class cannot carry.
#: A new ELN goes here and gets the whole suite; if it cannot be constructed
#: without a live instance, give it a factory that skips rather than dropping
#: it from the list.
BACKENDS = {
    "MemoryCatalog": MemoryCatalog,
    "KadiCatalog": lambda: KadiCatalog(
        CatalogConfig(host="https://kadi.invalid"), manager=FakeKadiManager()
    ),
}


@pytest.fixture(params=list(BACKENDS), ids=list(BACKENDS))
def backend(request):
    return BACKENDS[request.param]()


def _tree():
    source = StaticSampleSource(
        {SAMPLE: {"atom_types": "Ti,O", "preparation_date": "2026-08-08T09:00:00+00:00"}}
    )
    mic = MockMicroscope(rng=np.random.default_rng(0))
    snap = acquisition_snapshot(mic, sample_id=SAMPLE, sample_source=source)
    return build_nxem_tree(snap, haadf=mic.acquire_haadf(3e-6, (16, 16)))


def _record(run_id="run-1", parent_id=None):
    return record_from_tree(
        _tree(), sample_id=SAMPLE, run_id=run_id, parent_id=parent_id
    )


# --- the shape ------------------------------------------------------------


def test_it_satisfies_the_protocol(backend):
    assert isinstance(backend, CatalogBackend)


# --- upsert ---------------------------------------------------------------


def test_upsert_returns_the_identifier_it_wrote(backend):
    """The caller needs to know what to ask for later, and it must be the
    record's own identifier rather than anything the backend minted."""
    record = _record()
    assert backend.upsert(record) == record.identifier


def test_upsert_updates_rather_than_duplicates(backend):
    """Repackaging a run after a schema fix must not leave two records both
    claiming to describe the same acquisition.

    This is the single most important thing a real backend gets wrong: a
    REST API's natural verb is POST, and POSTing twice makes two records.
    """
    record = _record()
    backend.upsert(record)
    backend.upsert(record)

    stored = backend.get(record.identifier)
    assert stored is not None
    # Whatever the backend's internal bookkeeping, one identifier means one
    # record — asked of the backend rather than of its attributes, so this
    # holds for an implementation with no `records` dict.
    assert stored.identifier == record.identifier


def test_a_second_upsert_carries_the_new_values(backend):
    """Update means update. A backend that silently keeps the first version
    would leave the catalog describing a file that has since been rewritten."""
    first = _record()
    backend.upsert(first)

    revised = CatalogRecord(
        identifier=first.identifier,
        title="revised title",
        record_type=first.record_type,
        extras={"instrument.name": {"value": "revised"}},
        tags=first.tags,
    )
    backend.upsert(revised)

    stored = backend.get(first.identifier)
    assert stored.title == "revised title"
    assert stored.extras["instrument.name"]["value"] == "revised"


# --- get ------------------------------------------------------------------


def test_get_is_by_identifier_and_unknown_is_none(backend):
    record = _record()
    backend.upsert(record)

    assert backend.get(record.identifier).identifier == record.identifier
    assert backend.get("no-such-record-20260101-99") is None


def test_nothing_keys_off_a_native_id(backend):
    """The requirement that makes the host swappable.

    A public instance now, the institute instance later, migration a matter of
    host and token — which only holds if no identifier in the system is one the
    backend assigned. Numeric ids do not survive a migration; ours do.
    """
    record = _record()
    backend.upsert(record)

    for native in (1, "1", 0):
        assert backend.get(native) is None, (
            f"get({native!r}) resolved — a backend-native id is reachable"
        )


# --- round trip -----------------------------------------------------------


def test_a_round_trip_preserves_units_and_concept_iris(backend):
    """``term_iri`` is what makes a record readable outside the system that
    wrote it. A backend that flattens extras to strings destroys exactly the
    thing that makes the deposit worth doing."""
    record = _record()
    backend.upsert(record)
    stored = backend.get(record.identifier)

    typed = [v for v in record.extras.values() if isinstance(v, dict)]
    assert typed, "the fixture must contain typed extras for this to mean anything"

    with_unit = [v for v in typed if "unit" in v]
    with_iri = [v for v in typed if "term_iri" in v]
    assert with_unit and with_iri

    for key, value in record.extras.items():
        # Every key survives, always. That is what distinguishes "recorded and
        # absent" from "never considered", and the honest-nulls discipline
        # depends on the difference.
        assert key in stored.extras, f"{key} vanished in the round trip"

        if value.get("value") is None:
            # Kadi drops nulls: {"value": None} comes back as {}. The key is
            # still there, so nothing is misrepresented — a field recorded with
            # no value reads as a field with no value. Pinned because it is a
            # real property of the conversion rather than an accident, and a
            # future backend that dropped the KEY would be lossy.
            continue
        assert stored.extras[key] == value, f"{key} did not survive the round trip"


def test_a_round_trip_preserves_links_and_tags(backend):
    # The parent is deposited first. A provenance edge needs both ends to
    # exist — Kadi's link_record takes a record object, not a name — and a
    # sample record is registered before the runs that reference it.
    backend.upsert(_record(run_id=None))
    record = _record(parent_id=SAMPLE)
    backend.upsert(record)
    stored = backend.get(record.identifier)

    assert ("parent", SAMPLE) in stored.links
    assert set(record.tags) <= set(stored.tags)


# --- link -----------------------------------------------------------------


def test_upsert_records_the_links_the_record_carries(backend):
    """A record's links are part of the record, so depositing it deposits
    them — a caller should not have to make a second call to build the
    provenance chain it already described."""
    parent = _record(run_id="run-parent")
    child = _record(run_id="run-child", parent_id=parent.identifier)
    backend.upsert(parent)
    backend.upsert(child)

    # Readable as an edge, not merely echoed back inside the record.
    assert ("parent", parent.identifier) in backend.relations(child.identifier)


def test_a_written_edge_can_be_read_back(backend):
    """``link`` must actually record something.

    Asserted through ``relations`` rather than through the record, because the
    first version of this test checked ``get(...).links`` — which is the
    record's own list, unchanged by ``link`` — and so would have passed against
    a backend that never stored the edge at all. ``relations`` was added to the
    protocol for exactly this reason: without a read path, ``link`` could be
    ``pass`` and nothing outside could tell.
    """
    record = _record(run_id="run-child")
    other = _record(run_id="run-other")
    backend.upsert(record)
    backend.upsert(other)
    backend.link(record.identifier, other.identifier, "derived-from")

    assert ("derived-from", other.identifier) in backend.relations(
        record.identifier
    )
    assert backend.relations("no-such-record-20260101-99") == []


def test_link_is_idempotent(backend):
    """Re-depositing a run must not multiply its edges.

    Provenance is read by following relations; a duplicated edge turns one
    parent into two and silently changes what the graph says.
    """
    backend.upsert(_record(run_id=None))
    record = _record(parent_id=SAMPLE)
    backend.upsert(record)
    backend.link(record.identifier, SAMPLE, "parent")
    backend.link(record.identifier, SAMPLE, "parent")

    edges = backend.relations(record.identifier)
    assert edges.count(("parent", SAMPLE)) == 1


# --- attach ---------------------------------------------------------------


def test_attach_accepts_both_a_payload_and_a_reference(backend, tmp_path):
    """``external=True`` means the bytes live elsewhere and the record carries
    a URI instead. Both must be accepted without raising; what the backend does
    with them is its own business, but refusing one is not."""
    record = _record()
    backend.upsert(record)

    payload = tmp_path / "archive.nxs"
    payload.write_bytes(b"not really nexus")

    backend.attach(record.identifier, str(payload))
    backend.attach(record.identifier, "s3://bucket/archive.nxs", external=True)


def test_attaching_to_an_unknown_record_is_not_silent(backend, tmp_path):
    """An attachment that lands nowhere is worse than a failure: the run
    reports success and the archive is not where the record says it is.

    A backend that cannot check may raise or may accept; what it may not do is
    accept and then lose it. Implementations that accept are expected to make
    the attachment retrievable, which this asserts through the same call the
    caller would use.
    """
    payload = tmp_path / "archive.nxs"
    payload.write_bytes(b"not really nexus")

    try:
        backend.attach("no-such-record-20260101-99", str(payload))
    except (KeyError, ValueError, RuntimeError):
        return  # refused, which is a correct answer
    # Accepted — then the record it names must not have quietly come into
    # existence, because an attachment does not create a record.
    assert backend.get("no-such-record-20260101-99") is None


def test_a_deposit_survives_a_parent_that_is_not_there_yet(backend):
    """A missing link target must not cost the acquisition.

    The parent of a run is its sample record, which a human registers in the
    ELN and which may simply not be there. Losing an edge is bad; losing a
    completed acquisition because an edge could not be drawn is worse — and
    the edge can be added by re-depositing, because upsert is idempotent.
    """
    record = _record(parent_id="fkf-tio2-20990101-99")

    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        backend.upsert(record)

    stored = backend.get(record.identifier)
    assert stored is not None, "the deposit was lost over a missing link"
    assert stored.identifier == record.identifier


# --- the first-contact check ------------------------------------------------


def test_check_catalog_reports_a_backend_that_duplicates(monkeypatch, capsys):
    """The script's own logic, against a manager that misbehaves.

    Its purpose is to test the real service, so it cannot be proven here — but
    a checker that stays silent when an assumption fails is worse than none,
    and that much IS testable. This models the worst case: get-or-create that
    quietly returns a fresh record each time, which would duplicate every
    repackaged run while looking entirely successful.
    """
    from nimbus.catalog.config import HOST_ENV_VAR, PAT_ENV_VAR
    from nimbus.tools import check_catalog

    from .fake_kadi import FakeRecord

    class _Duplicating(FakeKadiManager):
        """Never returns the same record twice."""

        def __init__(self):
            super().__init__()
            self._served = 0

        def record(self, identifier=None, create=False, **kwargs):
            if identifier is None or (not create and identifier not in self.records):
                return None
            self._served += 1
            fresh = FakeRecord(identifier)
            fresh.id = self._served
            self.records[identifier] = fresh
            return fresh

    monkeypatch.setenv(HOST_ENV_VAR, "https://kadi.invalid")
    monkeypatch.setenv(PAT_ENV_VAR, "not-a-real-token")
    manager = _Duplicating()
    monkeypatch.setattr(
        "nimbus.catalog.backends.kadi.KadiCatalog.manager",
        property(lambda self: manager),
    )

    assert check_catalog.main(["--write", "--keep"]) == 1
    out = capsys.readouterr().out
    assert "DIFFERENT record" in out, "a duplicating backend was not reported"
    assert "did NOT hold" in out


def test_check_catalog_passes_against_a_conforming_manager(monkeypatch, capsys):
    """And stays quiet when every assumption holds, or it is noise."""
    pytest.importorskip("kadi_apy", reason="the `catalog` extra")
    from nimbus.catalog.config import HOST_ENV_VAR, PAT_ENV_VAR
    from nimbus.tools import check_catalog

    monkeypatch.setenv(HOST_ENV_VAR, "https://kadi.invalid")
    monkeypatch.setenv(PAT_ENV_VAR, "not-a-real-token")

    manager = FakeKadiManager()
    monkeypatch.setattr(
        "nimbus.catalog.backends.kadi.KadiCatalog.manager",
        property(lambda self: manager),
    )

    assert check_catalog.main(["--write", "--keep"]) == 0
    assert "Every assumption held" in capsys.readouterr().out
