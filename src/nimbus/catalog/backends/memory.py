"""An in-memory catalog, so the module is testable with no instance.

Not a toy: it is the reference implementation of the protocol's semantics, and
in particular of the ones that are easy to get wrong on a real backend —
upsert-not-duplicate, and lookup by identifier rather than by a numeric id.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..record import CatalogRecord


@dataclass
class MemoryCatalog:
    """Records in a dict. Same semantics as a real backend, no network."""

    records: dict[str, CatalogRecord] = field(default_factory=dict)
    links: list[tuple[str, str, str]] = field(default_factory=list)
    attachments: list[dict[str, Any]] = field(default_factory=list)
    #: Every upsert, in order, so a test can tell an update from a duplicate.
    writes: list[str] = field(default_factory=list)

    def upsert(self, record: CatalogRecord) -> str:
        self.records[record.identifier] = record
        self.writes.append(record.identifier)
        for relation, target in record.links:
            self.link(record.identifier, target, relation)
        return record.identifier

    def get(self, identifier: str) -> CatalogRecord | None:
        return self.records.get(identifier)

    def link(self, source: str, target: str, relation: str) -> None:
        edge = (source, target, relation)
        if edge not in self.links:
            self.links.append(edge)

    def relations(self, identifier: str) -> list[tuple[str, str]]:
        return [
            (relation, target)
            for source, target, relation in self.links
            if source == identifier
        ]

    def attach(self, identifier: str, path: str, *, external: bool = False,
               size_bytes: int | None = None, sha256: str | None = None) -> None:
        entry = {"identifier": identifier, "path": path, "external": external}
        if size_bytes is not None:
            entry["size_bytes"] = size_bytes
        if sha256 is not None:
            entry["sha256"] = sha256
        self.attachments.append(entry)
