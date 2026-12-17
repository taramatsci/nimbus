"""The catalog backend seam.

Only one real implementation is planned, and the protocol is still worth
having. It is what makes ``catalog/`` testable with no instance and no network,
and it is the thirty lines that buy optionality if a funder ever mandates an
external deposit — at which point that is a new backend rather than a redesign.

It also serves a requirement stated up front: the host must be swappable. A
public instance now, the institute instance later, migration a matter of host
and token. **Nothing may key off a backend's numeric id**, which is why
``CatalogRecord.identifier`` is derived from the sample and run instead.


Porting nimbus to a different electronic lab notebook
-----------------------------------------------------

Implement the five methods below and add the class to ``BACKENDS`` in
``tests/test_catalog_contract.py``. **That suite is the definition of a correct
backend** — the Protocol says which methods exist and cannot say what they must
do, and the things easiest to get wrong on a real system are exactly the ones a
signature does not express:

* ``upsert`` is **idempotent on identifier**. A REST API's natural verb is POST,
  and POSTing twice makes two records both claiming to describe one acquisition.
* **Nothing may key off a native id.** ``get(1)`` must not resolve. Numeric ids
  do not survive a migration between hosts; ours do, which is the whole reason
  the identifier is derived rather than assigned.
* ``relations`` exists so ``link`` can be verified. Without it ``link`` is
  write-only through this protocol and a backend could implement it as ``pass``
  while the provenance chain silently did not exist.

Two things are inherited whatever the backend, and neither is negotiable per
site:

* **The identifier policy** in ``metadata/conventions.py``
  (``_CATALOG_IDENTIFIER_RE``, ``CATALOG_IDENTIFIER_MAX_LEN``). Deliberately
  conservative — roughly the intersection of what ELNs accept — because a
  sample id names directories and is written into every archive, and ids
  already minted cannot be retrofitted. Loosening it to suit one system is how
  a later migration becomes impossible.
* **``term_iri`` bindings** on the extras. With no schema-aware catalog in the
  stack, those bindings to NXem concept paths are the only thing that makes a
  deposited record interpretable outside the system that wrote it. A backend
  that flattens extras to plain strings destroys the reason for depositing.

``catalog/record.py`` builds records and imports no backend; a test enforces
that. So porting touches this package only — no experiment, workflow or
instrument code refers to a catalog at all.


Choosing an electronic lab notebook: what it must be able to do
---------------------------------------------------------------

The seam makes the *code* swappable. It cannot make an unsuitable system
suitable, so check the target against this before writing a backend for it.

**The one-line test.** *Can I create a record at an identifier I chose, with
nested typed metadata, and fetch it back by that same identifier?* If yes, the
rest is detail. Kadi4Mat can. openBIS can. An ELN that assigns its own id and
treats yours as a title cannot, without a mapping layer — and that layer is
precisely the coupling this seam exists to avoid.

**Required — a system lacking any of these needs more than a new backend:**

1. **Client-supplied identifiers, and lookup by them.** The sharpest
   constraint, and the one most often missing. ``CatalogRecord.identifier`` is
   derived from sample and run so it survives a migration; if the ELN insists
   on owning identity, every deposit needs a local id→native-id table, that
   table becomes a second source of truth, and losing it orphans the archive.
2. **Idempotent update at that identifier.** Repackaging a run after a schema
   fix must update in place. A create-only API yields two records describing
   one acquisition, every time.
3. **Nested metadata with per-value units and a URI-valued property.** Each
   extra carries ``value``, optionally ``unit``, and ``term_iri``. A system
   offering only flat string pairs would flatten the IRI bindings away — and
   with no schema-aware catalog in the stack those bindings are the only thing
   making the record readable elsewhere. Depositing without them produces a
   record only the originating lab can interpret.

**Preferred — workable if absent, at a stated cost:**

4. **Typed record-to-record relations.** Without them the provenance chain
   (material → preparation → experiment) has to live inside extras, and
   ``relations`` becomes a convention this package maintains rather than a
   query the ELN can answer. Following provenance stops being something the
   catalog does for you.
5. **Attachments, ideally including references to external objects.** Large
   payloads are referenced by URI, size and SHA-256 rather than uploaded. An
   ELN that only accepts uploads forces everything inline; one with no
   attachment concept at all leaves the record as pure metadata pointing at
   object storage, which works but means the catalog can account for none of
   the bytes.
6. **Token authentication from an environment variable.**
   ``CatalogConfig.token`` assumes a bearer-style personal access token.
   Session or interactive OAuth flows need more than configuration — an
   unattended overnight run cannot complete a browser redirect.
7. **A record-type concept and free tags.** Both are used; neither is
   load-bearing, and both can be folded into extras.

**Not required, and deliberately not relied on: schema awareness.** Kadi
accepts any ``extras`` structure without validating it, which is why
``record.py`` derives records by walking the written NXem tree rather than from
a hand-maintained field list. A backend whose ELN *does* validate schemas is
welcome to check more; nothing here may depend on it doing so.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..record import CatalogRecord


class CatalogOwnershipError(PermissionError):
    """An upsert reached a record this deposit did not create, and refused it.

    Identifiers are unique across a whole catalog instance, which other
    instruments and other labs share. get-or-create with an identifier that
    already belongs to someone else's record would update *their* record. The
    deposit stops before writing anything instead.
    """


@runtime_checkable
class CatalogBackend(Protocol):
    """Somewhere records can be written and read back.

    ``upsert`` rather than ``create`` on purpose: repackaging a run after a
    schema fix must update the existing record, not leave two records claiming
    to describe the same acquisition.
    """

    def upsert(self, record: CatalogRecord) -> str:
        """Create or update, returning the identifier that was written.

        A backend that knows who created a record must refuse to update one
        created by somebody else, with ``CatalogOwnershipError``, before
        changing anything.
        """
        ...

    def get(self, identifier: str) -> CatalogRecord | None:
        """Fetch by identifier, or ``None``. Never by numeric id."""
        ...

    def link(self, source: str, target: str, relation: str) -> None:
        """Record a typed relation between two records."""
        ...

    def relations(self, identifier: str) -> list[tuple[str, str]]:
        """Edges out of *identifier*, as ``(relation, target)`` pairs.

        **A read path for ``link``, and the reason it exists.** Without one,
        ``link`` is write-only through this protocol: a backend could implement
        it as ``pass`` and satisfy every other method, while the provenance
        chain the catalog is partly there to record silently did not exist.
        Nothing could detect that from the outside.

        Found by writing the contract suite against the one implementation
        there was — which is what a contract is for.
        """
        ...

    def attach(self, identifier: str, path: str, *, external: bool = False,
               size_bytes: int | None = None, sha256: str | None = None) -> None:
        """Attach a payload, or a reference to one held elsewhere.

        ``external=True`` means the bytes live outside the catalog and the
        record carries a URI, size and checksum instead. The catalog cannot
        verify objects it did not write, so integrity checking is ours.
        ``size_bytes``/``sha256`` are given when the checksum was computed
        elsewhere -- by the large-tier uploader, which hashes while it uploads,
        so a multi-GB file is not read a second time.
        """
        ...
