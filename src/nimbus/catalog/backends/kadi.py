"""The Kadi4Mat backend.

Kadi is the institute's catalog and the choice is settled; this is the
implementation of the protocol against it.

**The manager is injectable.** ``KadiCatalog(config, manager=...)`` takes a
``KadiManager``-shaped object rather than always building one, so tests supply
a double without patching imports. That is not a testing convenience bolted on
afterwards — it is the only way to exercise this code at all before the
institute instance exists.

**Settled against a live instance, 2026-09-18.** This file previously listed
four assumptions the double could not prove. ``tools/check_catalog.py`` was run
against a real Kadi and **most of them were wrong**, while every test went on
passing. What the service actually does:

1. ``record(identifier=..., create=True)`` **is** get-or-create — the one
   assumption that held, and the one everything rests on.
2. ``add_metadata(..., force=True)`` replaces a **flat** metadatum and silently
   does **not** replace a **nested** one. Every extra written here is nested,
   so ``upsert`` uses ``edit(extras=...)``, which replaces the block whole.
3. ``link_record`` takes the target's **integer id**, not a record object.
4. Links are **not part of the record**. They come from a paginated
   ``get_record_links()``; the old attribute lookup found nothing and reported
   a record with no provenance, without failing.
5. Nested extras do survive ``json_to_kadi`` → upload → ``kadi_to_json``, but
   ``json_to_kadi`` infers a leaf's type from the *shape of its value* — see
   ``_untype_false_dates``.

Green tests against a wrong double are worse than no tests, and this package
has been bitten by exactly that before — two components agreeing on a contract
nothing enforced. The double in ``tests/fake_kadi.py`` now models the
behaviour above, including the nested-metadata refusal, so code that relies on
what the service does not do fails in tests too.

**Known ``kadi-apy`` limitation:** ``check_metadatum`` and metadatum deletion do
not support nested types. Nothing here uses them; nested values are written
through ``json_to_kadi`` and read back through ``kadi_to_json``.
"""

from __future__ import annotations

import datetime
import hashlib
import os
import warnings
from typing import Any

from ..._optional import missing
from ..config import CatalogConfig
from ..record import CatalogRecord
from .base import CatalogOwnershipError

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
        #: Id of the user the token belongs to, fetched once on the first
        #: re-deposit. See ``_require_own``.
        self._own_user_id: Any = None

    @property
    def manager(self) -> Any:
        """The ``KadiManager``, built once on first use.

        Lazy so that constructing a ``KadiCatalog`` never touches the network
        or demands a token — a run that ends up not depositing should not have
        required credentials to get that far.
        """
        if self._manager is None:
            kadi_apy = _kadi()
            # ``pat``, not ``token``. The double modelled ``token`` and every
            # test passed against it; the real signature is
            # ``KadiManager(instance, host, pat, ...)``. Found on first contact
            # with a live instance, 2026-09-18.
            kwargs: dict[str, Any] = {
                "host": self._config.host,
                "pat": self._config.token,
            }
            if self._config.insecure:
                # Warned every time, never silent: an unauthenticated
                # connection cannot establish that a deposit reached the
                # catalog it names, so a record deposited this way is not
                # evidence of anything.
                warnings.warn(
                    "TLS verification is DISABLED for "
                    f"{self._config.host} because NIMBUS_CATALOG_INSECURE=1. "
                    "Demonstration only — do not cite records deposited over "
                    "an unverified connection.",
                    stacklevel=2,
                )
                kwargs["verify"] = False
            elif self._config.ca_bundle:
                kwargs["ca_bundle"] = self._config.ca_bundle
            self._manager = kadi_apy.KadiManager(**kwargs)
        return self._manager

    # --- writing ---------------------------------------------------------

    def upsert(self, record: CatalogRecord) -> str:
        """Create or update, keyed on the record's own identifier.

        ``create=True`` is Kadi's get-or-create: the second deposit of a
        repackaged run must update the record rather than leave two both
        claiming to describe one acquisition.

        **Only records this token's user created are updated.** An existing
        record created by anyone else raises ``CatalogOwnershipError`` before
        anything is written; see ``_require_own``.
        """
        kadi_record = self.manager.record(
            identifier=record.identifier, create=True
        )

        # Checked before the first write: a refusal must leave the other
        # record exactly as it was.
        if not getattr(kadi_record, "created", False):
            self._require_own(kadi_record, record.identifier)

        # ``edit``, NOT ``meta[...] = ...``. ``Record.meta`` is a read-only
        # property: assigning into the dict it returns mutates a local copy and
        # never reaches the service, so the record would keep whatever title it
        # was created with and nothing would report a problem.
        kadi_record.edit(title=record.title, type=record.record_type)
        for tag in record.tags:
            kadi_record.add_tag(tag)

        if record.extras:
            # **``edit(extras=...)``, not ``add_metadata(force=True)``.**
            # Measured against a live instance 2026-09-18: ``force=True``
            # overwrites a *flat* metadatum and silently does not overwrite a
            # *nested* one. Every extra nimbus writes is nested — each carries
            # value, unit and term_iri — so every one of them would have kept
            # its first value, and a repackaged archive would have deposited
            # into a record still describing the version it replaced.
            #
            # Replacing the whole block is also what an upsert means here: the
            # archive is the source of truth, so the record mirrors it rather
            # than accumulating entries across deposits.
            kadi_record.edit(extras=self._to_kadi_extras(record.extras))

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

    def _require_own(self, kadi_record: Any, identifier: str) -> None:
        """Refuse to update a record this token's user did not create.

        **Why.** Kadi identifiers are unique across the whole instance, and
        the instance is shared by other instruments, other labs and other
        users. ``record(identifier=..., create=True)`` returns whatever record
        already holds the identifier. If the token cannot access it, kadi-apy
        already refuses. If the token *can* edit it — someone shared it with
        the instrument account, or the token belongs to a person with wide
        access — upsert would overwrite its title, type and every extra with
        this run's. Nothing would report it.

        **Compared by user id**, from ``manager.pat_user`` (``/users/me``) and
        the record's ``creator`` (the service's own JSON). Names are display
        text and can change; ids do not.

        **Fails closed.** ``creator`` comes from the Kadi service, not from
        kadi-apy, so its presence is checked by ``nimbus check-catalog``
        (probe 5) rather than proven here. If it is missing, the deposit is
        refused: re-deposits are rare (repackaging), a fresh deposit never
        reaches this check, and a refused deposit leaves the archive on disk
        to deposit again, whereas an overwritten record is gone.
        """
        meta = getattr(kadi_record, "meta", None) or {}
        creator = meta.get("creator")
        creator_id = creator.get("id") if isinstance(creator, dict) else None
        if creator_id is None:
            raise CatalogOwnershipError(
                f"{identifier!r} already exists and the catalog did not say "
                "who created it, so nimbus cannot tell whether it is this "
                "instrument's record. Refusing to overwrite it. Run "
                "`nimbus check-catalog --write` and send the output back."
            )

        if self._own_user_id is None:
            self._own_user_id = self.manager.pat_user.id
        if creator_id != self._own_user_id:
            who = (
                creator.get("displayname")
                or creator.get("username")
                or f"user id {creator_id}"
            )
            raise CatalogOwnershipError(
                f"{identifier!r} already exists in the catalog and was "
                f"created by {who}, not by the account this token belongs to. "
                "Refusing to overwrite another account's record. The run is "
                "archived locally; deposit it under a different identifier."
            )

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
        # ``link_record(record_to, name, term_iri=None)`` where ``record_to``
        # is the target's **integer id**, not the record object — kadi-apy
        # types it ``int`` and serialising a ``Record`` raises. The relation is
        # the name; term_iri is left for a later pass that has concept IRIs
        # for the relations themselves rather than only for the fields.
        record.link_record(linked.id, relation)

    def attach(self, identifier: str, path: str, *, external: bool = False,
               size_bytes: int | None = None, sha256: str | None = None) -> None:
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
        if size_bytes is not None and sha256 is not None:
            # Computed by whoever moved the bytes (the large-tier uploader
            # hashes while it uploads), so a multi-GB file is read once.
            fields.append({"type": "int", "key": "size_bytes", "value": int(size_bytes)})
            fields.append({"type": "str", "key": "sha256", "value": str(sha256)})
        elif os.path.isfile(path):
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
        converted = self._untype_false_dates(converted, extras)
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
    def _untype_false_dates(
        converted: list[dict[str, Any]], extras: dict[str, Any]
    ) -> list[dict[str, Any]]:
        """Correct leaves ``json_to_kadi`` guessed were dates and are not.

        **Type inference on a value we already typed is the error.** The
        converter reads a leaf's *shape* to choose a Kadi type, so a string
        that merely looks numeric-and-dated becomes ``date``, the service
        rejects it, and — because ``edit(extras=...)`` is all-or-nothing —
        every other field in the record is lost with it.

        Measured 2026-09-18 on the first live deposit: the git short revision
        ``7054117`` was typed ``date``, and the whole 58-entry block came back
        ``400 Not a valid date``. A short SHA is seven hex characters, so it is
        all digits about four per cent of the time; the deposit would have
        failed for roughly one commit in twenty-five and worked for the rest,
        which is the hardest kind of failure to attribute.

        Only leaves that do not parse are corrected, so a genuine timestamp
        keeps its date type and stays filterable in the catalog.
        """
        for entry in converted:
            source = extras.get(entry.get("key", ""))
            if not isinstance(source, dict) or not isinstance(entry.get("value"), list):
                continue
            for leaf in entry["value"]:
                if not isinstance(leaf, dict) or leaf.get("type") != "date":
                    continue
                original = source.get(leaf.get("key"))
                if not isinstance(original, str):
                    continue
                try:
                    datetime.datetime.fromisoformat(original)
                except ValueError:
                    leaf["type"] = "str"
                    leaf["value"] = original
        return converted

    @staticmethod
    def _raw_links(record: Any) -> list[dict[str, Any]]:
        """The record's outgoing links, across every page.

        **Links are not part of the record.** Settled against a live instance
        2026-09-18: ``record.meta`` has no links key and neither ``links`` nor
        ``record_links`` exists as an attribute, so the earlier shape-tolerant
        lookup found nothing and reported a record with no provenance —
        without failing. Links come from ``get_record_links()``, which returns
        ``{"_pagination": {...}, "items": [...]}``.

        Each item carries ``name`` and a nested ``record_to``, which is what
        ``relations`` already expected; only the source was wrong.

        **Paged deliberately rather than asking for a large page.** The
        default is ten per page, and an acquisition with more than ten
        relations is exactly the case where a silently truncated provenance
        chain would be worst.
        """
        getter = getattr(record, "get_record_links", None)
        if not callable(getter):
            return []

        items: list[dict[str, Any]] = []
        page = 1
        while True:
            response = getter(page=page, per_page=100)
            payload = response.json() if hasattr(response, "json") else response
            if not isinstance(payload, dict):
                return items
            items.extend(payload.get("items") or [])
            pagination = payload.get("_pagination") or {}
            if page >= (pagination.get("total_pages") or 1):
                return items
            page += 1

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
