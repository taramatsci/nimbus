"""Catalog and ELN seam.

Records are built from the NXem tree and written through a backend protocol,
never by importing a catalog client at the call site.
"""

from .backends.base import CatalogBackend, CatalogOwnershipError
from .backends.kadi import KadiCatalog
from .backends.memory import MemoryCatalog
from .config import (
    EXTERNAL_BASE_URI_ENV_VAR,
    HOST_ENV_VAR,
    PAT_ENV_VAR,
    CatalogConfig,
)
from .record import (
    CatalogRecord,
    extras_from_tree,
    identity_tags,
    make_identifier,
    record_from_tree,
    term_iri_for,
)

__all__ = [
    "CatalogBackend",
    "CatalogConfig",
    "CatalogOwnershipError",
    "CatalogRecord",
    "KadiCatalog",
    "MemoryCatalog",
    "EXTERNAL_BASE_URI_ENV_VAR",
    "HOST_ENV_VAR",
    "PAT_ENV_VAR",
    "extras_from_tree",
    "identity_tags",
    "make_identifier",
    "record_from_tree",
    "term_iri_for",
]
