"""The run lock over a real socket, with the real dispatch and the real client.

Everything else about the lock is tested against fakes on one side or the
other. This is the path that failed on the instrument: a second acquisition in
the same session refused as an interleaving attempt, naming a holder that was
the same operator at the same machine from a process that had already exited.

The fix was `client.close()`, and I noted at the time that deleting the CLI's
`finally` broke no test — the release was verified one layer below where it is
actually used. That gap is what this file closes.
"""

from __future__ import annotations

import pickle
import threading
import time

import pytest

zmq = pytest.importorskip("zmq")

from nimbus.microscopes.jeol import F200Microscope
from nimbus.servers.jeol.server import _dispatch
from nimbus.servers.runlock import RunLock


class _FakeInstrument:
    """Enough surface for the routes this exercises. No PyJEM."""

    def identify(self):
        return {"model": "f200", "gun_type": 3, "offline": False}

    def get_instrument_state(self):
        return {}

    def get_detector_inserted(self):
        return True

    def insert_detector(self):
        return True


class _Server:
    """The real ``_dispatch`` and a real ``RunLock`` behind a real REP socket."""

    def __init__(self, lock=None):
        self.lock = lock or RunLock()
        self._stop = threading.Event()
        #: Set once the socket is bound and ``port`` is readable. Replaces a
        #: sleep, which was both slower and not a guarantee.
        self._ready = threading.Event()
        self.port: int | None = None
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def _serve(self):
        context = zmq.Context.instance()
        sock = context.socket(zmq.REP)
        sock.setsockopt(zmq.LINGER, 0)

        # Bind to an OS-assigned port and **keep** it. The obvious version —
        # bind to :*, read the port, close, then rebind later — leaves a window
        # in which another test's OS-assigned port lands on the same number.
        # That made this file fail roughly one run in four under the full
        # suite while passing every time in isolation, which is the worst
        # failure mode a test can have: it trains people to re-run rather than
        # to look.
        sock.bind("tcp://127.0.0.1:*")
        self.port = int(
            sock.getsockopt(zmq.LAST_ENDPOINT).decode().rsplit(":", 1)[-1]
        )
        self._ready.set()
        poller = zmq.Poller()
        poller.register(sock, zmq.POLLIN)
        try:
            while not self._stop.is_set():
                if sock in dict(poller.poll(timeout=25)):
                    message = pickle.loads(sock.recv())
                    try:
                        reply = _dispatch(_FakeInstrument(), message, self.lock)
                    except Exception as exc:  # the server's own error envelope
                        reply = {
                            "reply_message": "error: %s: %s"
                            % (type(exc).__name__, exc),
                            "reply_data": None,
                        }
                    sock.send(pickle.dumps(reply, protocol=4))
        finally:
            sock.close(0)

    def __enter__(self):
        self._thread.start()
        assert self._ready.wait(timeout=5), "the test server never bound"
        return self

    def __exit__(self, *_exc):
        self._stop.set()
        self._thread.join(timeout=2)


def test_closing_a_client_frees_the_instrument_for_the_next_one():
    """The failure seen on the JEM-F200, reproduced and fixed.

    ``RunLock.require`` claims a free instrument implicitly on the first write.
    Nothing released it, so each acquisition held the microscope for the full
    five-minute lease after finishing, and the operator's own next run was
    refused.
    """
    with _Server() as server:
        assert server.lock.holder is None

        first = F200Microscope.connect("127.0.0.1", port=server.port)
        first.insert_detector()  # a write: claims the lock (get_detector_inserted
        # was used until 2026-12-18, when it became a read)
        assert server.lock.holder is not None, "the write did not take the lock"

        first.close()
        assert server.lock.holder is None, "close() did not release"

        # The real assertion: somebody else can now work.
        second = F200Microscope.connect("127.0.0.1", port=server.port)
        try:
            assert second.insert_detector() is True
        finally:
            second.close()


def test_a_second_client_is_refused_while_the_first_still_holds_it():
    """The lock must still do its job — this is not a test that it is gone."""
    from nimbus.microscopes.tfs.transport import InstrumentBusyError

    with _Server() as server:
        first = F200Microscope.connect("127.0.0.1", port=server.port)
        first.insert_detector()

        second = F200Microscope.connect("127.0.0.1", port=server.port)
        try:
            with pytest.raises(InstrumentBusyError, match="in use by"):
                second.insert_detector()
        finally:
            second.close()
            first.close()


def test_reads_are_never_blocked_by_someone_elses_run():
    """``check_link`` must work while a colleague is acquiring.

    Diagnosing a link should never require waiting for an experiment to
    finish, which is why the read-only routes bypass the lock entirely.
    """
    with _Server() as server:
        owner = F200Microscope.connect("127.0.0.1", port=server.port)
        owner.insert_detector()  # owner holds it

        observer = F200Microscope.connect("127.0.0.1", port=server.port)
        try:
            assert observer.verify_model()["model"] == "f200"
            observer.get_instrument_state()
        finally:
            observer.close()
            owner.close()


def test_the_client_releases_when_used_as_a_context_manager():
    """So a script cannot forget, which is how this happened."""
    with _Server() as server:
        with F200Microscope.connect("127.0.0.1", port=server.port) as mic:
            mic.insert_detector()
            assert server.lock.holder is not None
        assert server.lock.holder is None


def test_an_expired_lease_is_taken_over_without_a_restart():
    """The backstop for a client that dies without releasing.

    A crashed process cannot release, and no other client may release on its
    behalf — so the lease expiring is the only thing that frees the instrument
    short of restarting the server. Worth asserting, because it is what an
    operator is relying on while they wait.
    """
    with _Server(lock=RunLock(ttl_s=0.4)) as server:
        crashed = F200Microscope.connect("127.0.0.1", port=server.port)
        crashed.insert_detector()
        held_by = server.lock.holder
        assert held_by is not None

        time.sleep(0.6)  # the lease lapses

        recovered = F200Microscope.connect("127.0.0.1", port=server.port)
        try:
            assert recovered.insert_detector() is True
            assert server.lock.holder != held_by
        finally:
            recovered.close()
