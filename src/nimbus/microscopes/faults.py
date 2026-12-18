"""The faults a real microscope client raises, for injecting into ``MockMicroscope``.

    scope.inject("acquire_ed_at", faults.eos_error("acquire_ed_at"), at=5)

Each function returns the exception the real client would raise, in the form
it would raise it, so a workflow's tests meet the failure it will meet on the
column -- not a generic ``RuntimeError("boom")`` that no real path produces.

How the JEOL client reports a failure (``JEOLMicroscopeBase._call``): the
server catches every exception and replies ``error: <Type>: <message>``, and
the client raises ``RuntimeError("<msg_type> failed on the microscope server:
<Type>: <message>")``. So a PyJEM fault and a PyJEM HTTP timeout on the
server both arrive as a ``RuntimeError`` naming the instruction. A server
older than the client refuses before sending (``StaleServerError``); a socket
that cannot reach the server raises ``ConnectionError``.

Not modelled, because the mock cannot show it: a server that dies mid-call.
``ZMQTransport`` is built with no receive timeout, so the real client then
waits for a reply forever (2026-11-30; the watchdog, H-5 item 1, is the fix).

Written 2026-11-30 for H-5 item 4, after the F200's ~30 s camera stall.
"""

from __future__ import annotations

import errno

#: PyJEM's one string for every EOS3 fault (TEM Center shows the real one).
EOS_MESSAGE = "[EOS] An error was returned from the equipment."

#: nimbus's bound on a PyJEM HTTP call on the server (``PYJEM_HTTP_TIMEOUT_S``).
PYJEM_TIMEOUT_S = 120


def _server_error(msg_type: str, type_name: str, message: str) -> RuntimeError:
    return RuntimeError(f"{msg_type} failed on the microscope server: {type_name}: {message}")


def eos_error(msg_type: str) -> RuntimeError:
    """A PyJEM EOS3 fault, as flattened by PyJEM and relayed by the server."""
    return _server_error(msg_type, "Exception", EOS_MESSAGE)


def pyjem_timeout(msg_type: str) -> RuntimeError:
    """A PyJEM HTTP call on the server that passed nimbus's 120 s bound."""
    return _server_error(
        msg_type, "ReadTimeout",
        f"HTTPConnectionPool(host='localhost', port=80): Read timed out. "
        f"(read timeout={PYJEM_TIMEOUT_S})")


def server_stopped(msg_type: str, reason: str = "operator: test") -> Exception:
    """The JEOL server refusing ``msg_type`` under a watchdog stop (2026-12-18 form)."""
    from ..runs.errors import ServerStopped

    return ServerStopped(
        f"the microscope server is stopped: {msg_type!r} refused: stopped by the {reason}. "
        "Clear it with `nimbus watchdog --clear-server-stop` once the instrument is safe.")


def stale_server(msg_type: str) -> Exception:
    """A server older than this client: refused before anything is sent."""
    from .server_build import StaleServerError

    return StaleServerError(f"the server does not handle {msg_type!r}")


def disconnect() -> ConnectionError:
    """The link to the microscope PC is gone."""
    return ConnectionError("No reply from the microscope server: the link is down")


def operator_interrupt() -> KeyboardInterrupt:
    """Ctrl-C landing inside a call."""
    return KeyboardInterrupt()


def disk_full(path: str = "acquisition.zarr") -> OSError:
    return OSError(errno.ENOSPC, "No space left on device", path)


def disk_read_only(path: str = "acquisition.zarr") -> OSError:
    """As ``/scratch`` on pcstem44 when it went ``emergency_ro`` (2026-11-26)."""
    return OSError(errno.EROFS, "Read-only file system", path)


#: Every fault a microscope call can raise, by name, built for one instruction.
MICROSCOPE_FAULTS = {
    "eos_error": eos_error,
    "pyjem_timeout": pyjem_timeout,
    "stale_server": stale_server,
    "disconnect": lambda msg_type: disconnect(),
    "operator_interrupt": lambda msg_type: operator_interrupt(),
}

#: Faults of the archive disk, by name.
DISK_FAULTS = {"disk_full": disk_full, "disk_read_only": disk_read_only}
