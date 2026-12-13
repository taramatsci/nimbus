"""The client-server wire contract (H-4, 2026-12-01).

``servers/wire_schema.json`` gives, per route, the request parameters and the
reply's shape. The server reports the schema's version and hash in
``identify()``; this client checks every request it sends and every reply it
gets against its own copy, and names the field when they disagree -- the
ZarrSink ``haadf_image`` / ``_haadf`` bug was two halves agreeing on a contract
nothing checked.

- **Same major version:** checked. A minor bump is additive (optional fields,
  new routes), so a client one minor version apart still checks what both know.
- **A different major version:** refused at connect.
- **A server that predates the schema:** not checked, with one warning to
  re-stage it.

``NIMBUS_WIRE_CHECK``: ``refuse`` (default) raises ``WireError``; ``warn`` only
warns, for a first session against a server whose real replies have not been
seen yet; ``off`` turns it off.
"""

from .schema import (  # noqa: F401
    SCHEMA_PATH,
    WireContract,
    WireError,
    load_schema,
    schema_hash,
    validate,
)
