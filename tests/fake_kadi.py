"""A ``KadiManager`` double, modelling only what kadi-apy actually exposes.

**The discipline here is what makes the tests worth anything.** A double that
invents behaviour produces green tests and a broken deposit, and this package
has been bitten by exactly that: two components agreeing on a contract nothing
enforced, and every real archive stored no data.

**Corrected 2026-09-18 against a live instance.** Signatures alone were not
enough: four of the behaviours below were modelled wrongly and every test
passed regardless. ``link_record`` takes the target's integer **id**, not a
record; links are not on the record at all but come from a *paginated*
``get_record_links()``; and ``add_metadata(force=True)`` replaces a flat
metadatum but silently does **not** replace a nested one. That last is modelled
faithfully below, so a deposit path that relies on it fails here too.

So every method below was checked against the installed ``kadi-apy`` 0.51.0
rather than against its documentation summary:

    KadiManager.record(**kwargs)
    Record.edit(**kwargs)
    Record.add_metadata(metadata_new, force=False, callback=None)
    Record.add_metadatum(metadatum, force=False)
    Record.add_tag(tag) / get_tags()
    Record.link_record(record_to, name, term_iri=None)
    Record.upload_file(file_path, file_name=None, file_description=None,
                       force=False)
    Record.meta                     -> property, NO SETTER
    Record.created                  -> True only on the call that created it
    KadiManager.pat_user            -> User; ``.id`` from GET /users/me

That last one already caught a real bug: the first version of ``KadiCatalog``
assigned into ``record.meta``, which mutates a local dict and never reaches the
service, so a repackaged record would have kept its original title with nothing
reporting a problem.

**Conversion is NOT faked.** ``json_to_kadi`` and ``kadi_to_json`` are pure
functions with no network, so the real ones are used and are removed from the
invented surface entirely.

**``meta["creator"]`` is a service field, not a kadi-apy one**, so unlike the
methods above it could not be checked against the installed library. It is
modelled as ``{"id": ..., "displayname": ...}``, which is what the ownership
check in ``KadiCatalog`` relies on; probe 5 of ``check-catalog`` settles it.

What this cannot tell us is whether the *service* behaves as the client library
says. ``tools/check_catalog.py`` answers that on first contact.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

#: User id of the account the double's token belongs to.
OWN_USER_ID = 1


class _FakeResponse:
    """What kadi-apy hands back: a response whose payload is behind ``json()``."""

    def __init__(self, payload: dict[str, Any]):
        self._payload = payload

    def json(self) -> dict[str, Any]:
        return self._payload


class FakeRecord:
    """One record. Mutations land here the way they would land on the service."""

    def __init__(self, identifier: str, record_id: int = 0,
                 manager: "FakeKadiManager | None" = None,
                 creator_id: int = OWN_USER_ID,
                 creator_name: str = "stemf200"):
        self.identifier = identifier
        #: Integer id. ``link_record`` addresses targets by this, not by object.
        self.id = record_id
        self._manager = manager
        #: As on kadi-apy's Record: True only for the call that created it.
        self.created = False
        self._meta: dict[str, Any] = {
            "identifier": identifier,
            "title": identifier,
            "type": None,
            "extras": [],
            "tags": [],
            "creator": {"id": creator_id, "displayname": creator_name},
        }
        self._links: list[dict[str, Any]] = []
        self.uploaded: list[str] = []

    @property
    def meta(self) -> dict[str, Any]:
        """Read-only, as on the real class.

        A copy, so a caller that assigns into it — as ``KadiCatalog`` once did
        — silently changes nothing here either, and the test fails the way the
        instance would.
        """
        return dict(self._meta)

    def edit(self, **kwargs: Any) -> None:
        self._meta.update({k: v for k, v in kwargs.items() if v is not None})

    def add_metadatum(self, metadatum: dict[str, Any], force: bool = False) -> None:
        existing = {entry["key"]: i for i, entry in enumerate(self._meta["extras"])}
        key = metadatum["key"]
        if key in existing:
            if not force:
                return
            # **Nested values are not replaced, even with force=True.** The
            # real service leaves the first value in place; kadi-apy hints at
            # it ("Validation supports currently no nested metadata").
            # Measured 2026-09-18. Every nimbus extra is nested, which is why
            # the deposit path uses edit(extras=...) instead.
            if metadatum.get("type") == "dict":
                return
            self._meta["extras"][existing[key]] = metadatum
            return
        self._meta["extras"].append(metadatum)

    def add_metadata(
        self, metadata_new: list[dict[str, Any]], force: bool = False,
        callback: Any = None,
    ) -> None:
        for metadatum in metadata_new:
            self.add_metadatum(metadatum, force=force)

    def add_tag(self, tag: str) -> None:
        if tag not in self._meta["tags"]:
            self._meta["tags"].append(tag)

    def get_tags(self) -> list[str]:
        return list(self._meta["tags"])

    def link_record(self, record_to: int, name: str,
                    term_iri: str | None = None) -> None:
        """``record_to`` is the target's integer id, as kadi-apy types it."""
        target = None
        if self._manager is not None:
            target = self._manager.by_id(record_to)
        if target is None:
            raise ValueError(f"no record with id {record_to!r}")
        self._links.append(
            {
                "name": name,
                "record_to": {"identifier": target.identifier},
                "term_iri": term_iri,
            }
        )

    def get_record_links(self, page: int = 1, per_page: int = 10,
                         **params: Any) -> "_FakeResponse":
        """Paginated, as the service is — the default page is ten.

        Returned behind a ``.json()`` so a caller that forgets it fails here
        rather than against the instance.
        """
        start = (page - 1) * per_page
        window = self._links[start:start + per_page]
        total = len(self._links)
        pages = max(1, -(-total // per_page))
        return _FakeResponse({
            "_pagination": {"page": page, "per_page": per_page,
                            "total_items": total, "total_pages": pages},
            "items": window,
        })

    def upload_file(self, file_path: str, file_name: str | None = None,
                    file_description: str | None = None,
                    force: bool = False) -> None:
        self.uploaded.append(file_path)


class FakeKadiManager:
    """Records keyed by identifier, with Kadi's get-or-create semantics."""

    def __init__(self) -> None:
        self.records: dict[str, FakeRecord] = {}
        self._next_id = 1
        #: The user the token belongs to, as ``KadiManager.pat_user``.
        self.pat_user = SimpleNamespace(id=OWN_USER_ID)

    def add_foreign(self, identifier: str, creator_id: int = 99,
                    creator_name: str = "another-lab") -> FakeRecord:
        """A record that already exists and was created by another account.

        Editable by this token, which is the dangerous case: Kadi would
        refuse a record the token cannot access before nimbus saw it.
        """
        foreign = FakeRecord(identifier, record_id=self._next_id, manager=self,
                             creator_id=creator_id, creator_name=creator_name)
        self._next_id += 1
        self.records[identifier] = foreign
        return foreign

    def by_id(self, record_id: int) -> FakeRecord | None:
        """Resolve an integer id, which is how links address a target."""
        for record in self.records.values():
            if record.id == record_id:
                return record
        return None

    def record(self, identifier: str | None = None, create: bool = False,
               **kwargs: Any) -> FakeRecord | None:
        """``create=True`` is get-or-create; otherwise fetch or ``None``.

        The get-or-create half is the single most load-bearing assumption in
        the backend — it is what makes ``upsert`` idempotent rather than
        duplicating a record on every repackage — and it is first on the
        first-contact checklist for that reason.
        """
        if identifier is None:
            return None
        if identifier in self.records:
            existing = self.records[identifier]
            existing.created = False
            return existing
        if not create:
            return None
        fresh = FakeRecord(identifier, record_id=self._next_id, manager=self)
        fresh.created = True
        self._next_id += 1
        self.records[identifier] = fresh
        return fresh
