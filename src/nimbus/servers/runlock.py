"""Exclusive instrument ownership for an instrument server.

The gap: ``zmq.REP`` fair-queues requests from *every* connected peer. Two
clients pointed at the same server do not conflict at the socket level — they
interleave, message by message, into an acquisition each believes it owns. On a
shared instrument running unattended, that is a colleague's stage move landing
in the middle of someone's tilt series.

A lease, not a mutex. The holder's claim expires unless renewed, because the
failure that matters is a client that crashes or is killed mid-run: a lock with
no expiry would leave the instrument unusable until someone restarts the
server, which is a worse outage than the collision it prevents. Every
authorised request renews the lease, so an active run holds it indefinitely and
a dead one lets go on its own.

**Pure standard library, on purpose.** Both instrument servers import this, and
they run on whatever Python the microscope PC has. It is the one thing they
share from the nimbus package — justified because a lock duplicated in two
files is a lock that drifts, and this one has a safety edge. Importing it pulls
only two empty ``__init__`` modules; nothing heavy comes with it.

It also carries the two functions both servers use to say **which build they
are** (:func:`server_build`, :func:`dispatch_routes`), for the same reason: a
version check duplicated in two servers is one that drifts. See below.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time

#: A lease survives this long without a request before anyone else may take it.
#: Generous on purpose: a single long-dwell EDS acquisition or a slow stage
#: move can leave the socket quiet for minutes, and expiring under a legitimate
#: holder would be worse than holding a moment too long.
DEFAULT_TTL_S = 300.0


class LockError(RuntimeError):
    """A request was refused because someone else owns the instrument."""


class RunLock:
    """Tracks who owns the instrument, and until when."""

    def __init__(self, ttl_s: float = DEFAULT_TTL_S, clock=time.monotonic):
        self.ttl_s = float(ttl_s)
        self._clock = clock
        self._holder: str | None = None
        self._info: dict = {}
        self._expires_at: float = 0.0
        #: Kept after expiry purely so a takeover message can say who it was.
        self._previous_holder: str | None = None

    # --- state ----------------------------------------------------------

    def _is_expired(self) -> bool:
        return self._holder is not None and self._clock() >= self._expires_at

    @property
    def holder(self) -> str | None:
        """Current owner, or ``None`` if free or expired."""
        return None if self._is_expired() else self._holder

    def status(self) -> dict:
        held = self.holder
        return {
            "holder": held,
            "info": dict(self._info) if held else {},
            "seconds_remaining": (
                max(0.0, self._expires_at - self._clock()) if held else 0.0
            ),
            "previous_holder": self._previous_holder,
            "ttl_s": self.ttl_s,
        }

    # --- transitions ----------------------------------------------------

    def acquire(self, client_id: str, info: dict | None = None) -> dict:
        """Claim the instrument, or raise naming who holds it.

        Re-acquiring as the current holder renews rather than failing: a client
        that reconnects after a transport blip should not be locked out of its
        own run.
        """
        if not client_id:
            raise LockError("a client_id is required to claim the instrument")

        current = self.holder
        if current is not None and current != client_id:
            remaining = max(0.0, self._expires_at - self._clock())
            raise LockError(
                "instrument is in use by %r (%s), lease expires in %.0fs. "
                "Wait, or ask them to release it. Do not restart the server "
                "to force this: it will not stop their run, only blind it."
                % (current, self._info.get("owner", "unknown owner"), remaining)
            )

        if current is None and self._holder is not None:
            # Taking over an expired lease. Recorded, not silent.
            self._previous_holder = self._holder

        self._holder = client_id
        self._info = dict(info or {})
        self._expires_at = self._clock() + self.ttl_s
        return self.status()

    def renew(self, client_id: str) -> None:
        """Extend the current holder's lease. Called on every authorised request."""
        if self.holder == client_id:
            self._expires_at = self._clock() + self.ttl_s

    def release(self, client_id: str) -> dict:
        """Give up ownership. Releasing what you do not hold is an error."""
        current = self.holder
        if current is not None and current != client_id:
            raise LockError(
                "cannot release: the instrument is held by %r, not %r"
                % (current, client_id)
            )
        self._previous_holder = self._holder
        self._holder = None
        self._info = {}
        self._expires_at = 0.0
        return self.status()

    def require(self, client_id: str) -> None:
        """Raise unless *client_id* may drive the instrument right now.

        Claims a free instrument implicitly. A client that connects and starts
        working is claiming it in every sense that matters, and requiring a
        separate handshake only creates a window where the first request is
        unprotected.
        """
        if not client_id:
            raise LockError(
                "this request would drive the instrument but carries no "
                "client_id, so ownership cannot be established. Upgrade the "
                "client, or connect with a nimbus transport that sends one."
            )
        current = self.holder
        if current is None:
            self.acquire(client_id)
            return
        if current != client_id:
            raise LockError(
                "instrument is in use by %r (%s). This request was refused so "
                "it cannot interleave with their run."
                % (current, self._info.get("owner", "unknown owner"))
            )
        self.renew(client_id)


# --- which build is this server? ------------------------------------------
#
# Nothing used to detect a stale server. A fix that touches both halves
# reached the control PC with a ``git pull`` and never reached the microscope
# PC, and a current client then talked to an old server with nothing saying
# so -- "re-stage every session" was the only defence. So each server now
# reports its build and the instructions it handles, and the client compares.

#: Written into the bundle by ``nimbus stage-server``, beside this file.
BUILD_FILE = "BUILD.json"

#: The client-server message shapes (H-4), staged beside this file.
WIRE_SCHEMA_FILE = "wire_schema.json"


def wire_info():
    """``{"version", "hash"}`` of the wire schema this server was staged with.

    Reported in ``identify()`` so the client checks replies against the same
    contract, and refuses a server a major version apart. The server does not
    validate anything itself: the Themis PC (Python 3.8, nothing installable)
    could not carry a validator, and the client is where a mismatch is acted on.
    A server staged without the file reports ``{"version": None, ...}``.
    """
    import hashlib

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), WIRE_SCHEMA_FILE)
    try:
        with open(path, "rb") as f:
            raw = f.read()
        version = json.loads(raw.decode("utf-8")).get("wire_version")
        return {"version": version, "hash": hashlib.sha256(raw).hexdigest()[:16]}
    except (OSError, ValueError) as exc:
        return {"version": None, "hash": None,
                "reason": "%s: %s" % (type(exc).__name__, exc)}


def server_build():
    """Version, revision and staging time of the code this server runs.

    From ``BUILD.json`` when the server was staged as a bundle; from git when
    it runs out of a checkout; otherwise every field is None with a reason --
    never a guess, because a wrong revision cannot be detected downstream.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, BUILD_FILE)
    if os.path.isfile(path):
        try:
            with open(path, encoding="utf-8") as handle:
                build = json.load(handle)
            build["source"] = "bundle"
            return build
        except (OSError, ValueError) as exc:
            return {"version": None, "revision": None, "source": "unreadable",
                    "reason": "%s: %s" % (type(exc).__name__, exc)}

    def git(*args):
        try:
            done = subprocess.run(("git", "-C", here) + args, capture_output=True,
                                  text=True, timeout=5)
        except (OSError, subprocess.SubprocessError):
            return None
        return done if done.returncode in (0, 1) else None

    head = git("rev-parse", "--short", "HEAD")
    if head is None or head.returncode != 0 or not head.stdout.strip():
        return {"version": None, "revision": None, "source": "unknown",
                "reason": "no %s and no git checkout" % BUILD_FILE}
    revision = head.stdout.strip()
    dirty = git("diff", "--quiet", "HEAD", "--", ".")
    if dirty is not None and dirty.returncode == 1:
        revision += "-dirty"
    return {"version": None, "revision": revision, "source": "git"}


#: How each server's dispatch names an instruction it handles.
_ROUTE = re.compile(r"""instruction\s*==\s*["']([A-Za-z0-9_]+)["']""")


def dispatch_routes(dispatch):
    """The instructions a server's ``_dispatch`` handles, read from its source.

    Read rather than listed by hand: a hand-kept list is one more thing to
    forget when a route is added, and then the check that exists to catch a
    stale server would itself be stale.
    """
    import inspect

    try:
        source = inspect.getsource(dispatch)
    except (OSError, TypeError):
        return None
    return sorted(set(_ROUTE.findall(source)))
