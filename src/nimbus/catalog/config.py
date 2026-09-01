"""Catalog configuration: host, credentials, size policy.

**The token is read from the environment and never written down here.** Not a
default, not a placeholder, not an example that someone edits and commits. A
personal access token in a repository is a credential leak whether or not the
repository is private today.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

#: Environment variable holding the personal access token.
PAT_ENV_VAR = "NIMBUS_CATALOG_PAT"

#: Environment variable naming the catalog instance.
#:
#: **Its absence is what turns deposition off**, rather than a flag. A lab
#: without a catalog should be able to run acquisitions and get archives
#: without configuring something it does not have, and every existing test
#: runs in exactly that state.
HOST_ENV_VAR = "NIMBUS_CATALOG_HOST"

#: Environment variable for the base URI of externally held payloads.
EXTERNAL_BASE_URI_ENV_VAR = "NIMBUS_CATALOG_EXTERNAL_BASE_URI"

#: Payloads at or above this size are left outside the catalog and referenced.
#: **Unset until MinIO exists** — Phase 0 item 4 left it open, and guessing a
#: threshold would mean either uploading something that should be external or
#: externalising something that could simply have been uploaded.
DEFAULT_UPLOAD_MAX_BYTES: int | None = None


@dataclass(frozen=True, slots=True)
class CatalogConfig:
    """Where records go and how large payloads are handled."""

    host: str
    #: Base URI for payloads held outside the catalog. Self-hosted MinIO, per
    #: Phase 0 item 4 — which means *we* are the guarantor that objects do not
    #: move, and the SHA-256 in each external reference is the only integrity
    #: check in the system.
    external_base_uri: str | None = None
    upload_max_bytes: int | None = DEFAULT_UPLOAD_MAX_BYTES

    @property
    def token(self) -> str:
        """The PAT, from the environment. Raises if absent.

        Read on access rather than stored on the instance so a config object
        can be logged, repr'd or pickled without carrying the credential.
        """
        token = os.environ.get(PAT_ENV_VAR)
        if not token:
            raise RuntimeError(
                f"{PAT_ENV_VAR} is not set. The catalog token is read from the "
                "environment and never stored in configuration or source."
            )
        return token

    @classmethod
    def from_env(cls) -> "CatalogConfig | None":
        """Configuration from the environment, or ``None`` if there is none.

        **``None`` is not an error.** It is how a lab with no catalog runs:
        acquisitions complete, archives are written, and nothing is deposited
        because nothing was asked for. Raising here would make a catalog
        mandatory, which it is not — it would also break every existing test,
        none of which has an instance.

        The token is deliberately *not* checked. It is read on access from
        ``token`` so a config object can be logged or pickled without carrying
        a credential, and a host set with no token should fail at the deposit
        with a message about the token rather than here with a message about
        the host.
        """
        host = os.environ.get(HOST_ENV_VAR)
        if not host:
            return None
        return cls(
            host=host,
            external_base_uri=os.environ.get(EXTERNAL_BASE_URI_ENV_VAR),
        )

    def is_external(self, size_bytes: int) -> bool:
        """Whether a payload of this size goes outside the catalog.

        With no threshold configured, nothing is externalised: uploading is the
        conservative default, because a payload inside the catalog is one the
        catalog can account for. Externalising by guess would put objects
        somewhere nothing yet guarantees.
        """
        if self.upload_max_bytes is None:
            return False
        return size_bytes >= self.upload_max_bytes
