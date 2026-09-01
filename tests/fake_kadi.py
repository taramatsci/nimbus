"""A ``KadiManager`` double, modelling only what kadi-apy actually exposes.

**The discipline here is what makes the tests worth anything.** A double that
invents behaviour produces green tests and a broken deposit, and this package
has been bitten by exactly that: two components agreeing on a contract nothing
enforced, and every real archive stored no data.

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

That last one already caught a real bug: the first version of ``KadiCatalog``
assigned into ``record.meta``, which mutates a local dict and never reaches the
service, so a repackaged record would have kept its original title with nothing
reporting a problem.

**Conversion is NOT faked.** ``json_to_kadi`` and ``kadi_to_json`` are pure
functions with no network, so the real ones are used and are removed from the
invented surface entirely.

What this cannot tell us is whether the *service* behaves as the client library
says. ``tools/check_catalog.py`` answers that on first contact.
"""

from __future__ import annotations

from typing import Any


class FakeRecord:
    """One record. Mutations land here the way they would land on the service."""

    def __init__(self, identifier: str):
        self.identifier = identifier
        self._meta: dict[str, Any] = {
            "identifier": identifier,
            "title": identifier,
            "type": None,
            "extras": [],
            "tags": [],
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

    def link_record(self, record_to: "FakeRecord", name: str,
                    term_iri: str | None = None) -> None:
        self._links.append(
            {
                "name": name,
                "record_to": {"identifier": record_to.identifier},
                "term_iri": term_iri,
            }
        )

    @property
    def links(self) -> list[dict[str, Any]]:
        return list(self._links)

    def upload_file(self, file_path: str, file_name: str | None = None,
                    file_description: str | None = None,
                    force: bool = False) -> None:
        self.uploaded.append(file_path)


class FakeKadiManager:
    """Records keyed by identifier, with Kadi's get-or-create semantics."""

    def __init__(self) -> None:
        self.records: dict[str, FakeRecord] = {}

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
            return self.records[identifier]
        if not create:
            return None
        self.records[identifier] = FakeRecord(identifier)
        return self.records[identifier]
