"""A dead server raises instead of hanging the client (H-5, 2026-11-30).

``ZMQTransport`` waited for a reply with no bound, so a server process that
died mid-call left ``lut-4dstem`` waiting for ever. The JEOL client now passes
a deadline with every call. These drive the real transport over a stand-in
socket (binding a port is not allowed everywhere the suite runs).
"""

from __future__ import annotations


import pytest

zmq = pytest.importorskip("zmq")

from nimbus.microscopes.tfs.transport import ServerReplyTimeout, ZMQTransport  # noqa: E402
from nimbus.servers.wirecodec import decode, encode  # noqa: E402


class _Socket:
    """A REQ socket whose server replies only when told to."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.sent = []
        self.timeouts = []
        self.closed = False

    def setsockopt(self, opt, value):
        if opt == zmq.RCVTIMEO:
            self.timeouts.append(value)

    def send_multipart(self, frames):
        self.sent.append(decode(frames))

    def recv_multipart(self):
        if not self.replies or self.replies[0] is None:
            if self.replies:
                self.replies.pop(0)
            raise zmq.error.Again()
        return encode(self.replies.pop(0))

    def close(self, linger=0):
        self.closed = True


def _transport(socket):
    t = ZMQTransport.__new__(ZMQTransport)
    t.host, t.port, t.client_id = "scope", 5555, "test"
    t._socket = socket
    t._context = None
    t._send_timeout_ms, t._recover_timeout_ms, t._connect_timeout_ms = -1, 1000, 2000
    t._awaiting_reply = False
    return t


def test_a_reply_within_the_deadline_is_returned_and_the_bound_restored():
    sock = _Socket([{"reply_message": "ok", "reply_data": 1}])
    reply = _transport(sock).send({"type": "get_mag"}, timeout_s=2.5)
    assert reply["reply_data"] == 1
    assert sock.timeouts == [2500, -1]


def test_no_reply_raises_a_timeout_naming_the_instruction():
    sock = _Socket([None])
    with pytest.raises(ServerReplyTimeout, match="'acquire_ed_at'.*within 3 s"):
        _transport(sock).send({"type": "acquire_ed_at"}, timeout_s=3)
    assert sock.timeouts[-1] == -1                       # unbounded again after


def test_the_call_after_a_timeout_recovers_the_socket_first(monkeypatch):
    sock = _Socket([None, None])
    t = _transport(sock)
    with pytest.raises(TimeoutError):
        t.send({"type": "acquire_ed_at"}, timeout_s=1)
    fresh = _Socket([{"reply_message": "ok", "reply_data": "pong"}])
    monkeypatch.setattr(t, "_reset_socket", lambda: setattr(t, "_socket", fresh))
    assert t.send({"type": "ping"}, timeout_s=1)["reply_data"] == "pong"
    assert sock.closed is False and fresh.sent[0]["type"] == "ping"


def test_without_a_deadline_the_transport_waits_as_before():
    sock = _Socket([{"reply_message": "ok", "reply_data": 2}])
    assert _transport(sock).send({"type": "get_mag"})["reply_data"] == 2
    assert sock.timeouts == []


# --- the JEOL client's deadline per instruction ------------------------------------------


def _client():
    from nimbus.microscopes.jeol.f200 import F200Microscope

    return F200Microscope.__new__(F200Microscope)


def test_the_default_deadline_is_ten_minutes_plus_what_the_call_asks_for(monkeypatch):
    monkeypatch.delenv("NIMBUS_REPLY_TIMEOUT_S", raising=False)
    c = _client()
    assert c.reply_deadline_s("get_mag", {}) == 600.0
    assert c.reply_deadline_s("acquire_eds", {"dwell_s": 30.0, "flag": True}) == 630.0


def test_an_eds_map_is_bounded_by_the_server_unless_given_a_timeout(monkeypatch):
    monkeypatch.delenv("NIMBUS_REPLY_TIMEOUT_S", raising=False)
    c = _client()
    assert c.reply_deadline_s("acquire_eds_map", {"eds_dwell_s": 9000.0}) is None
    assert c.reply_deadline_s("acquire_eds_map", {"timeout_s": 100.0}) == 700.0


def test_the_environment_sets_the_deadline_and_zero_removes_it(monkeypatch):
    c = _client()
    monkeypatch.setenv("NIMBUS_REPLY_TIMEOUT_S", "30")
    assert c.reply_deadline_s("get_mag", {}) == 30.0
    monkeypatch.setenv("NIMBUS_REPLY_TIMEOUT_S", "0")
    assert c.reply_deadline_s("get_mag", {}) is None


def test_the_client_passes_its_deadline_to_a_transport_that_takes_one(monkeypatch):
    monkeypatch.delenv("NIMBUS_REPLY_TIMEOUT_S", raising=False)
    seen = {}

    class _T:
        supports_reply_timeout = True

        def send(self, message, timeout_s=None):
            seen.update(message=message, timeout_s=timeout_s)
            return {"reply_message": "ok", "reply_data": 7}

    c = _client()
    c._transport = _T()
    assert c._call("get_thing", exposure_s=2.0) == 7
    assert seen["timeout_s"] == 602.0
