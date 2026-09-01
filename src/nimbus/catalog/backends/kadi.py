"""The Kadi4Mat backend.

Kadi is the institute's catalog and the choice is settled; this is the
implementation of the protocol against it.

**The manager is injectable.** ``KadiCatalog(config, manager=...)`` takes a
``KadiManager``-shaped object rather than always building one, so tests supply
a double without patching imports. That is not a testing convenience bolted on
afterwards — it is the only way to exercise this code at all before the
institute instance exists.

**What is verified here, and what is not.** The contract suite in
``tests/test_catalog_contract.py`` runs against a fake that models what
``kadi-apy``'s documentation describes. It cannot prove the documentation is
right about the real service. Four things in particular are assumed and are
checked by ``tools/check_catalog.py`` on first contact:

1. ``record(identifier=..., create=True)`` returns the **existing** record on a
   second call rather than raising or duplicating.
2. ``add_metadatum(..., force=True)`` **replaces** a metadatum rather than
   appending a second one with the same key.
3. ``link_record`` accepts a record object and a name, and links read back the
   way ``relations`` assumes.
4. Nested extras survive ``json_to_kadi`` → upload → ``kadi_to_json``.

Green tests against a wrong double are worse than no tests, and this package
has been bitten by exactly that before — two components agreeing on a contract
nothing enforced. Hence the list, and hence the script.

**Known ``kadi-apy`` limitation:** ``check_metadatum`` and metadatum deletion do
not support nested types. Nothing here uses them; nested values are written
through ``json_to_kadi`` and read back through ``kadi_to_json``.
"""

from __future__ import annotations

import hashlib
import os
import warnings
from typing import Any

from ..._optional import missing
from ..config import CatalogConfig
from ..record import CatalogRecord

#: pyproject extra carrying ``kadi-apy``.
EXTRA = "catalog"


def _kadi():
    """The ``kadi_apy`` module, or an error naming the extra to install.

    Imported at the call rather than at module import: ``catalog/`` must stay
    importable on an instrument PC that will never deposit anything, and where
    installing dependencies may not be possible at all.
    """
    try:
        import kadi_apy
    except ImportError as exc:  # pragma: no cover - exercised by the message test
        raise missing("Depositing to Kadi4Mat", exc, extra=EXTRA) from exc
    return kadi_apy


class KadiCatalog:
    """Records in a Kadi4Mat instance.

    Satisfies ``CatalogBackend``; see that module for the invariants a backend
    must hold, and the contract suite for what they mean in practice.
    """

    #: Kadi's own name for the relation when nothing more specific applies.
    DEFAULT_LINK_NAME = "parent"

    def __init__(self, config: CatalogConfig, manager: Any | None = None):
        self._config = config
        self._manager = manager

    @property
    def manager(self) -> Any:
        """The ``KadiManager``, built once on first use.

        Lazy so that constructing a ``KadiCatalog`` never touches the network
        or demands a token — a run that ends up not depositing should not have
        required credentials to get that far.
        """
        if self._manager is None:
            kadi_apy = _kadi()
            self._manager = kadi_apy.KadiManager(
                host=self._config.host, token=self._config.token
            )
        return self._manager

    # --- writing ---------------------------------------------------------

    def upsert(self, record: CatalogRecord) -> str:
        """Create or update, keyed on the record's own identifier.

        ``create=True`` is Kadi's get-or-create: the second deposit of a
        repackaged run must update the record rather than leave two both
        claiming to describe one acquisition.
        """
        kadi_record = self.manager.record(
            identifier=record.identifier, create=True
        )

        # ``edit``, NOT ``meta[...] = ...``. ``Record.meta`` is a read-only
        # property: assigning into the dict it returns mutates a local copy and
        # never reaches the service, so the record would keep whatever title it
        # was created with and nothing would report a problem.
        kadi_record.edit(title=record.title, type=record.record_type)
        for tag in record.tags:
            kadi_record.add_tag(tag)

        if record.extras:
            # force=True because this is an upsert: without it a second deposit
            # would leave the first value in place and the record would go on
            # describing a file that has since been rewritten.
            kadi_record.add_metadata(
                self._to_kadi_extras(record.extras), force=True
            )

        # A record's links are part of the record, so depositing it deposits
        # them. A caller should not have to make a second call to build the
        # provenance chain it already described.
        #
        # **A missing target warns rather than raising.** The parent of a run
        # is its sample record, which a human registers in the ELN and which
        # may simply not be there yet. Losing an edge is bad; losing a
        # completed acquisition because an edge could not be drawn is worse,
        # and the edge can be added later because upsert is idempotent.
        for relation, target in record.links:
            try:
                self.link(record.identifier, target, relation)
            except ValueError as exc:
                warnings.warn(
                    f"deposited {record.identifier!r} but could not link it: "
                    f"{exc} Re-deposit once the target exists.",
                    RuntimeWarning,
                    stacklevel=2,
                )

        return record.identifier

    def link(self, source: str, target: str, relation: str) -> None:
        """Record a typed relation, idempotently.

        Checked first rather than relying on the service to deduplicate:
        provenance is read by following relations, and a doubled edge turns one
        parent into two and silently changes what the graph says.
        """
        if (relation, target) in self.relations(source):
            return
        record = self.manager.record(identifier=source, create=False)
        linked = self.manager.record(identifier=target, create=False)
        if record is None or linked is None:
            raise ValueError(
                f"cannot link {source!r} -> {target!r} ({relation!r}): "
                f"{'source' if record is None else 'target'} does not exist. "
                "Deposit both records before linking them."
            )
        # ``link_record(record_to, name, term_iri=None)``. The relation is
        # the name; term_iri is left for a later pass that has concept IRIs
        # for the relations themselves rather than only for the fields.
        record.link_record(linked, relation)

    def attach(self, identifier: str, path: str, *, external: bool = False) -> None:
        """Upload a payload, or record a reference to one held elsewhere.

        ``external=True`` writes URI, size and SHA-256 as a metadatum instead
        of uploading. Kadi cannot verify objects it did not write, so that
        checksum is the only integrity check in the system — which is why it
        is computed here rather than trusted from a caller.
        """
        record = self.manager.record(identifier=identifier, create=False)
        if record is None:
            raise ValueError(
                f"cannot attach to {identifier!r}: no such record. An "
                "attachment does not create the record it names."
            )

        if not external:
            record.upload_file(path)
            return

        # An external path is a URI and need not be readable here. Size and
        # checksum are recorded when the bytes ARE reachable — normally they
        # are, because nimbus wrote them moments earlier — and omitted rather
        # than faked when they are not.
        #
        # Omitted, not zeroed: Kadi cannot verify an object it did not write,
        # so this checksum is the only integrity check in the system, and a
        # fabricated one would be worse than an absent one.
        fields = [{"type": "str", "key": "uri", "value": path}]
        if os.path.isfile(path):
            fields.append({"type": "int", "key": "size_bytes",
                           "value": self._size_of(path)})
            fields.append({"type": "str", "key": "sha256",
                           "value": self._checksum_of(path)})
        else:
            warnings.warn(
                f"external payload {path!r} is not readable from here, so the "
                "record carries the URI without a size or checksum. Nothing "
                "will be able to verify that object later.",
                RuntimeWarning,
                stacklevel=2,
            )
        record.add_metadatum(
            {"type": "dict", "key": "external_payload", "value": fields},
            force=True,
        )

    # --- reading ---------------------------------------------------------

    def get(self, identifier: str) -> CatalogRecord | None:
        """Fetch by identifier. ``None`` when absent, never by numeric id.

        A non-string is rejected outright rather than passed through: a numeric
        id resolving here would be a way for something upstream to start
        depending on Kadi's own identity, which is what makes a host
        un-swappable.
        """
        if not isinstance(identifier, str):
            return None

        record = self.manager.record(identifier=identifier, create=False)
        if record is None:
            return None

        meta = getattr(record, "meta", {}) or {}
        return CatalogRecord(
            identifier=identifier,
            title=meta.get("title", ""),
            record_type=meta.get("type", "experiment"),
            extras=self._from_kadi_extras(meta.get("extras") or []),
            links=self.relations(identifier),
            tags=self._tags_of(record),
        )

    def relations(self, identifier: str) -> list[tuple[str, str]]:
        """Edges out of *identifier*, as ``(relation, target)``.

        The read path for ``link``. Without it ``link`` is write-only through
        the protocol and a backend could implement it as ``pass`` while the
        provenance chain silently did not exist.
        """
        if not isinstance(identifier, str):
            return []
        record = self.manager.record(identifier=identifier, create=False)
        if record is None:
            return []

        edges: list[tuple[str, str]] = []
        for link in self._raw_links(record):
            target = link.get("record_to") or link.get("record") or {}
            target_identifier = (
                target.get("identifier") if isinstance(target, dict) else target
            )
            if target_identifier:
                edges.append((link.get("name") or self.DEFAULT_LINK_NAME,
                              target_identifier))
        return edges

    # --- conversion ------------------------------------------------------

    def _to_kadi_extras(self, extras: dict[str, Any]) -> list[dict[str, Any]]:
        """Our nested extras -> Kadi's own structure.

        ``json_to_kadi`` is reused rather than hand-written: a second converter
        is a second thing to keep correct, and the round trip through
        ``kadi_to_json`` is what lets the contract assert nothing was lost.
        """
        conversion = _kadi().lib.conversion
        converted = conversion.json_to_kadi(extras)
        # json_to_kadi returns the list of metadata entries; a mapping would
        # mean the shape changed under us and is worth failing loudly on.
        if not isinstance(converted, list):
            raise TypeError(
                "json_to_kadi returned "
                f"{type(converted).__name__}, expected a list of metadata "
                "entries. The kadi-apy conversion API has changed shape."
            )
        return converted

    def _from_kadi_extras(self, extras: list[dict[str, Any]]) -> dict[str, Any]:
        if not extras:
            return {}
        return _kadi().lib.conversion.kadi_to_json(extras)

    @staticmethod
    def _tags_of(record: Any) -> list[str]:
        """Tags, through ``get_tags`` where it exists.

        ``meta`` is a read-only snapshot fetched from the service, so reading
        tags out of it would show whatever was there when the record was last
        loaded rather than what has since been added.
        """
        getter = getattr(record, "get_tags", None)
        if callable(getter):
            tags = getter()
            if isinstance(tags, list):
                return [str(t) for t in tags]
        meta = getattr(record, "meta", {}) or {}
        return [str(t) for t in (meta.get("tags") or [])]

    @staticmethod
    def _raw_links(record: Any) -> list[dict[str, Any]]:
        """Whatever the record exposes as its outgoing links.

        Tolerant of shape because this is one of the four things the double
        cannot settle — see the module docstring and
        ``tools/check_catalog.py``.
        """
        for attribute in ("links", "record_links"):
            value = getattr(record, attribute, None)
            if callable(value):
                value = value()
            if isinstance(value, dict):
                value = value.get("items", [])
            if isinstance(value, list):
                return value
        return []

    @staticmethod
    def _size_of(path: str) -> int:
        return os.path.getsize(path)

    @staticmethod
    def _checksum_of(path: str) -> str:
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()
