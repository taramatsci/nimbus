"""Is the instrument server the same build as this client?

**Nothing used to detect a stale server.** A fix that touches both halves
reached the control PC with ``git pull`` and never reached the microscope PC,
and a current client then talked to an old server with nothing saying so;
"re-stage every session" was the only defence. Now each server reports its
build and the instructions it handles (``servers/runlock.py``), and the
client checks both:

- **At connect** -- a server that predates build reporting, or whose revision
  differs from the client's, is named in a loud :class:`StaleServerWarning`
  with both revisions and the command that fixes it. A warning, not a
  refusal: most commits do not touch the server, and refusing every one would
  teach people to ignore the check.
- **Before every call** -- an instruction the server does not handle is refused
  *before* it is sent, with :class:`StaleServerError`. That is the case that
  matters: an old server without, say, ``get_optics_state`` would otherwise
  fail somewhere confusing, mid-session.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

#: Handled by every server without being routed through the instruction list
#: a client is checked against (ownership and liveness).
ALWAYS_ALLOWED = frozenset({"ping", "identify", "acquire_lock", "release_lock", "lock_status"})

RESTAGE = "re-stage it: `nimbus stage-server` on the control PC, then restart it"


#: A client with no git revision is not running a checkout. On 2026-11-26
#: pcstem44 imported a non-editable site-packages snapshot: ``git pull``
#: updated the checkout, never the running code, and every check that compares
#: revisions passed silently because one side was missing.
CLIENT_NO_REVISION = (
    "this client reports no git revision, so it is not running a checkout: likely a "
    "non-editable install that `git pull` never reaches. Check `python -c \"import "
    "nimbus; print(nimbus.__file__)\"` points into the checkout, and if not, "
    "`pip install -e <checkout>`")


class StaleServerWarning(UserWarning):
    """The server may be older than this client."""


class StaleServerError(RuntimeError):
    """The server does not handle an instruction this client needs."""


@dataclass(frozen=True)
class ServerBuild:
    #: What the server reported, or None when it predates build reporting.
    build: dict[str, Any] | None
    routes: frozenset[str] | None
    client_version: str
    client_revision: str | None

    @property
    def server_revision(self) -> str | None:
        return (self.build or {}).get("revision")

    @property
    def server_version(self) -> str | None:
        return (self.build or {}).get("version")

    def problems(self) -> list[str]:
        """What is worth saying about this pairing; empty when it matches."""
        if self.build is None:
            return ["the server predates build reporting, so it is older than this "
                    f"client (nimbus {self.client_version}, {self.client_revision}); "
                    + RESTAGE]
        out = []
        server_rev, client_rev = self.server_revision, self.client_revision
        if not client_rev:
            # 2026-11-26: the tell of a stale site-packages snapshot. The
            # comparison below needs both revisions, so it said nothing.
            out.append(CLIENT_NO_REVISION)
        if server_rev and client_rev and server_rev != client_rev:
            out.append(f"the server runs revision {server_rev}, this client {client_rev}; "
                       "if the server code changed in between, " + RESTAGE)
        elif not server_rev:
            out.append("the server reports no revision "
                       f"({self.build.get('reason') or self.build.get('source')}); "
                       "its age cannot be checked")
        if server_rev and server_rev.endswith("-dirty"):
            out.append(f"the server runs modified code ({server_rev}), which no "
                       "commit describes")
        return out

    def require(self, instruction: str) -> None:
        if self.routes is None or instruction in self.routes or instruction in ALWAYS_ALLOWED:
            return
        raise StaleServerError(
            f"the server does not handle {instruction!r}: it is older than this client "
            f"(server {self.server_revision or 'unknown revision'}, client "
            f"{self.client_revision or self.client_version}). Nothing was sent; "
            + RESTAGE + "."
        )


def read_server_build(info: dict[str, Any] | None) -> ServerBuild:
    """From an ``identify`` reply (None or a reply without the fields = old server)."""
    from ..metadata.provenance import program_version, source_revision

    info = info or {}
    build = info.get("server_build")
    routes = info.get("routes")
    return ServerBuild(
        build=dict(build) if isinstance(build, dict) else None,
        routes=frozenset(routes) if routes else None,
        client_version=program_version(),
        client_revision=source_revision(),
    )


def warn_if_stale(server: ServerBuild, *, where: str = "") -> list[str]:
    problems = server.problems()
    for problem in problems:
        warnings.warn(f"instrument server{(' at ' + where) if where else ''}: {problem}",
                      StaleServerWarning, stacklevel=3)
    return problems
