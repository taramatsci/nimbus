from __future__ import annotations

import getpass
import os
import socket
import uuid
from typing import Any

import zmq

from ...servers.wirecodec import WireFormatError, decode, encode


class InstrumentBusyError(RuntimeError):
    """Someone else owns the instrument.

    Its own type so a caller can distinguish "wait for a colleague" from a
    genuine fault — the first is a scheduling problem, the second is not.
    """


def _default_client_id() -> str:
    """Identify this process to the instrument server.

    Carries who and where as well as a unique token, because the useful part
    of a refusal message is not "client a3f9 holds it" but "tara on
    analysis-pc holds it".
    """
    try:
        user = getpass.getuser()
    except Exception:  # pragma: no cover - unusual environments
        user = "unknown"
    return f"{user}@{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:6]}"


class ServerReplyTimeout(TimeoutError):
    """No reply within the caller's bound: the server stopped, or is still busy."""


class ZMQTransport:
    """ZMQ REQ-socket transport, paired with a per-instrument TFS server
    (``themis_server.py`` etc.) on the microscope PC.

    A request is ``{"type": str, "client_id": str, ...kwargs}``, a reply
    ``{"reply_message": str, "reply_data": Any}``. Both travel as JSON plus raw
    array frames (``servers/wirecodec.py``, wire 2.0); never as pickle, which
    would let either side run code on the other. Tuples arrive as lists.
    """

    def __init__(
        self,
        host: str,
        port: int,
        connect_timeout_ms: int = 2_000,
        send_timeout_ms: int = -1,
        recover_timeout_ms: int = 1_000,
        client_id: str | None = None,
    ):
        self.host = host
        self.port = port
        # Identity travels with every message. ``zmq.REP`` fair-queues requests
        # from all peers, so without it the server cannot tell two clients
        # apart and their requests interleave into one another's runs.
        self.client_id = client_id or _default_client_id()
        self._context = zmq.Context.instance()
        self._socket = self._context.socket(zmq.REQ)
        self._socket.setsockopt(zmq.LINGER, 0)
        self._socket.connect(f"tcp://{host}:{port}")
        self._connect_timeout_ms = connect_timeout_ms
        self._send_timeout_ms = send_timeout_ms
        self._recover_timeout_ms = recover_timeout_ms
        self._awaiting_reply = False
        self._ping()
        self._socket.setsockopt(zmq.RCVTIMEO, send_timeout_ms)

    def _ping(self) -> None:
        """Verify the server is reachable. Raises ConnectionError on timeout."""
        self._socket.setsockopt(zmq.RCVTIMEO, self._connect_timeout_ms)
        self._socket.send_multipart(encode({"type": "ping"}))
        try:
            reply = decode(self._socket.recv_multipart())
        except zmq.error.Again as exc:
            raise ConnectionError(
                f"No reply from server at {self.host}:{self.port} within "
                f"{self._connect_timeout_ms} ms — is the server running?"
            ) from exc
        except WireFormatError as exc:
            raise ConnectionError(
                f"The server at {self.host}:{self.port} answered in a format this "
                f"client does not speak: {exc}"
            ) from exc
        if reply.get("reply_message") != "pinged":
            raise ConnectionError(
                f"Unexpected ping reply from {self.host}:{self.port}: {reply!r}"
            )

    #: ``send`` takes ``timeout_s``: a client may bound its wait for a reply.
    supports_reply_timeout = True

    def send(self, message: dict[str, Any], timeout_s: float | None = None) -> dict[str, Any]:
        """Send one message and wait for its reply.

        ``timeout_s`` bounds the wait for this reply (None: the transport's
        own ``send_timeout_ms``, which is unbounded by default). On expiry it
        raises ``ServerReplyTimeout``; the socket still owes that reply, so the
        next ``send`` recovers it first (``_recover``) -- drained if it has
        arrived, else the socket is rebuilt.

        Added 2026-11-30 (H-5): with no bound, a server process that died
        mid-call left the client waiting for ever, holding a run open with
        nothing to say so.
        """
        if self._awaiting_reply:
            self._recover()
        # Encoded first: a value that cannot be sent raises here, with nothing
        # sent and no reply owed.
        frames = encode({"client_id": self.client_id, **message})
        self._awaiting_reply = True
        self._socket.send_multipart(frames)
        if timeout_s is None:
            raw = self._socket.recv_multipart()
        else:
            self._socket.setsockopt(zmq.RCVTIMEO, max(1, int(float(timeout_s) * 1000)))
            try:
                raw = self._socket.recv_multipart()
            except zmq.error.Again as exc:
                raise ServerReplyTimeout(
                    f"no reply to {message.get('type')!r} from {self.host}:{self.port} "
                    f"within {float(timeout_s):g} s. The server may have stopped, or "
                    "may still be running it: check its console before retrying."
                ) from exc
            finally:
                self._socket.setsockopt(zmq.RCVTIMEO, self._send_timeout_ms)
        self._awaiting_reply = False
        reply = decode(raw)
        message_text = reply.get("reply_message", "")
        if isinstance(message_text, str) and message_text.startswith("error: LockError"):
            raise InstrumentBusyError(message_text[len("error: ") :])
        return reply

    def _recover(self) -> None:
        """Restore the strict REQ send→recv sequence after an aborted call.

        A KeyboardInterrupt landing inside the blocking ``recv()`` (the
        documented way to stop ``live_view``) leaves the REQ state machine
        owing a recv; without recovery every later call raises EFSM
        ("Operation cannot be accomplished in current state"). Drain the
        orphaned reply if it has already arrived; otherwise rebuild the
        socket — the REP server drops replies to vanished peers and keeps
        serving, so a fresh socket can simply send the next request.
        """
        self._socket.setsockopt(zmq.RCVTIMEO, self._recover_timeout_ms)
        try:
            self._socket.recv_multipart()  # discard the orphaned reply
        except zmq.error.ZMQError:
            # Again: reply not ready (server still processing) — or EFSM:
            # the abort landed before the request went out. Rebuild either way.
            self._reset_socket()
        else:
            self._socket.setsockopt(zmq.RCVTIMEO, self._send_timeout_ms)
        self._awaiting_reply = False

    def _reset_socket(self) -> None:
        self._socket.close(linger=0)
        self._socket = self._context.socket(zmq.REQ)
        self._socket.setsockopt(zmq.LINGER, 0)
        self._socket.setsockopt(zmq.RCVTIMEO, self._send_timeout_ms)
        self._socket.connect(f"tcp://{self.host}:{self.port}")

    def release(self) -> None:
        """Give up ownership of the instrument, if we hold it.

        Best-effort: a server that predates the lock answers "unknown
        instruction", and a socket already gone cannot be told anything. Either
        way the lease expires on its own, so failing here must not stop a
        client shutting down.
        """
        try:
            self.send({"type": "release_lock"})
        except Exception:
            pass

    def close(self) -> None:
        self.release()
        self._socket.close(linger=0)

    def __enter__(self) -> "ZMQTransport":
        return self

    def __exit__(self, *_exc_info) -> None:
        self.close()
