"""The wire format: data only, and nothing a peer sends can run or end the server (H-8)."""

from __future__ import annotations

import ast
import json
import os
import pickle
import threading
from pathlib import Path

import numpy as np
import pytest

zmq = pytest.importorskip("zmq")

import nimbus  # noqa: E402
from nimbus.microscopes.tfs.transport import ZMQTransport  # noqa: E402
from nimbus.servers import wirecodec  # noqa: E402
from nimbus.servers.watch import ServerWatch, start_watch_thread  # noqa: E402
from nimbus.servers.wirecodec import (  # noqa: E402
    MAGIC,
    WireFormatError,
    decode,
    encode,
    receive_request,
    send_reply,
)

PACKAGE = Path(nimbus.__file__).resolve().parent

# --- values --------------------------------------------------------------------


@pytest.mark.parametrize("array", [
    np.arange(2048 * 2048, dtype=np.uint16).reshape(2048, 2048),
    np.random.default_rng(0).random((64, 32)).astype(np.float32),
    np.arange(4 * 5 * 2048, dtype=np.int32).reshape(4, 5, 2048),
    np.array([1.5, np.nan, np.inf]),                # NaN is data inside an array
    np.array([[True, False]]),
    np.arange(12, dtype=">u2").reshape(3, 4),       # big-endian keeps its dtype
    np.arange(12).reshape(3, 4)[:, ::2],            # a view that is not contiguous
    np.asfortranarray(np.arange(12).reshape(3, 4)),
    np.array(7),
    np.zeros((0, 3), dtype=np.uint8),
], ids=["uint16", "float32", "int32-cube", "nan", "bool", "big-endian", "strided",
        "fortran", "0-d", "empty"])
def test_arrays_cross_byte_for_byte_and_arrive_writable(array):
    back = decode(encode({"reply_data": [array, "x"]}))["reply_data"][0]
    assert back.dtype == array.dtype and back.shape == array.shape
    assert back.tobytes() == array.tobytes()
    assert back.flags.writeable


def test_plain_values_cross_and_the_known_changes_are_these():
    sent = {"a": None, "b": True, "c": 2**40, "d": 0.1, "e": "µ ü", "f": [1, {"g": []}]}
    assert decode(encode(sent)) == sent
    got = decode(encode({"t": (1, 2.0), "n": np.float32(0.5), "i": np.int64(3),
                         "b": np.bool_(True)}))
    assert got == {"t": [1, 2.0], "n": 0.5, "i": 3, "b": True}
    assert [type(got[k]) for k in "tnib"] == [list, float, int, bool]


@pytest.mark.parametrize("value, named", [
    ({"a": [1.0, float("nan")]}, r"message\.a\[1\]"),
    ({"a": np.float64("inf")}, r"message\.a"),
    ({"a": {1: 2}}, "key 1 is not a string"),
    ({"a": b"raw"}, "a bytes cannot be sent"),
    ({"a": object()}, "a object cannot be sent"),
    ({"a": np.array([object()], dtype=object)}, "dtype object"),
    ({"a": {"__ndarray__": 0}}, "reserved"),
])
def test_what_cannot_be_sent_is_refused_and_named(value, named):
    with pytest.raises(WireFormatError, match=named):
        encode(value)


# --- hostile bytes -----------------------------------------------------------------


class _Exploit:
    """A pickle that creates a file when it is loaded."""

    def __init__(self, path):
        self.path = str(path)

    def __reduce__(self):
        return os.mkdir, (self.path,)


def _header(body, arrays):
    return MAGIC + json.dumps({"body": body, "arrays": arrays}).encode()


def _ref(spec, data):
    return [_header({"__ndarray__": 0}, [spec]), data]


HOSTILE = {
    "empty": [b""],
    "text": [b"GET / HTTP/1.1"],
    "pickle": [pickle.dumps({"type": "ping"})],
    "bad json": [MAGIC + b"{"],
    "bad utf-8": [MAGIC + b"\xff\xfe"],
    "nan": [MAGIC + b'{"body": NaN, "arrays": []}'],
    "no body": [MAGIC + b'{"arrays": []}'],
    "deep": [MAGIC + b"[" * 200_000],
    "missing frame": [_header({"__ndarray__": 0}, [{"dtype": "<u2", "shape": [2]}])],
    "extra frame": [_header({}, []), b"x"],
    "object dtype": _ref({"dtype": "|O", "shape": [1]}, b"\0" * 8),
    "struct dtype": _ref({"dtype": "i4,i4", "shape": [1]}, b"\0" * 8),
    "nonsense dtype": _ref({"dtype": "((", "shape": [1]}, b"\0" * 8),
    "short data": _ref({"dtype": "<u2", "shape": [1000, 1000]}, b"\0\0"),
    "negative shape": _ref({"dtype": "<u2", "shape": [-1]}, b"\0\0"),
    "huge shape": _ref({"dtype": "<u2", "shape": [2**62, 2**62]}, b"\0\0"),
    "spec not an object": _ref(3, b""),
    "bad reference": [_header({"__ndarray__": 5}, [])],
    "boolean reference": [_header({"__ndarray__": True}, [{"dtype": "|u1", "shape": [1]}]), b"\0"],
}


@pytest.mark.parametrize("frames", HOSTILE.values(), ids=HOSTILE.keys())
def test_bytes_that_are_no_message_raise_one_error_type(frames):
    with pytest.raises(WireFormatError):
        decode(frames)


def _ask(ctx, address, frames):
    req = ctx.socket(zmq.REQ)
    req.setsockopt(zmq.LINGER, 0)
    req.setsockopt(zmq.RCVTIMEO, 3000)
    req.connect(address)
    try:
        req.send_multipart(frames)
        return decode(req.recv_multipart())
    finally:
        req.close(0)


class _StopServing(Exception):
    pass


class _ServerSocket:
    """A real REP socket that ends the server's endless loop when told to."""

    def __init__(self, sock, stop):
        self._sock, self._stop = sock, stop

    def bind(self, _address):
        self._sock.bind("inproc://server-under-test")

    def poll(self, _timeout):
        if self._stop.is_set():
            raise _StopServing
        return self._sock.poll(20)

    def recv_multipart(self):
        while not self.poll(20):
            pass
        return self._sock.recv_multipart()

    def __getattr__(self, name):
        return getattr(self._sock, name)


@pytest.fixture(params=["jeol", "tfs"])
def real_main(request, monkeypatch):
    """Each server's own ``main`` loop, over inproc and a stand-in instrument."""
    ctx, stop, ready = zmq.Context(), threading.Event(), threading.Event()

    class _Context:
        def socket(self, kind):
            return _ServerSocket(ctx.socket(kind), stop)

        def term(self):
            pass

    if request.param == "jeol":
        from nimbus.servers.jeol import server as module

        class _Instrument:
            def __init__(self, *a, **k):
                pass

            def expire_mdp_hold(self):
                pass

            def __getattr__(self, name):
                return lambda *a, **k: {}

        monkeypatch.setattr(module, "JEOLControl", _Instrument)

        def run():
            module.main(next(iter(module._MODELS)), watch_port=0)
    else:
        from nimbus.servers.tfs import themis_server as module

        monkeypatch.setattr(module, "TIAControl", lambda: object())
        run = module.main
    monkeypatch.setattr(module.zmq, "Context", _Context)
    monkeypatch.setattr(module.signal, "signal", lambda *a: ready.set())

    def serve():
        try:
            run()
        except _StopServing:
            pass

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    assert ready.wait(5), "the server never came up"
    yield ctx, "inproc://server-under-test", thread
    stop.set()
    thread.join(5)


@pytest.mark.parametrize("protocol", [0, 2, 4])
def test_a_crafted_pickle_runs_nothing_and_the_server_goes_on(real_main, tmp_path, protocol):
    ctx, address, thread = real_main
    target = tmp_path / "owned"
    payload = pickle.dumps(_Exploit(target), protocol=protocol)
    pickle.loads(payload)                      # the exploit is real...
    assert target.exists()
    target.rmdir()
    reply = _ask(ctx, address, [payload])
    assert reply["reply_message"].startswith("error: WireFormatError")
    assert not target.exists()                 # ...and did not run
    for frames in HOSTILE.values():
        assert _ask(ctx, address, frames)["reply_message"].startswith("error")
    assert thread.is_alive()
    assert _ask(ctx, address, encode({"type": "ping"}))["reply_message"] == "pinged"


def test_the_watch_port_survives_the_same(tmp_path):
    ctx = zmq.Context()
    thread, halt = start_watch_thread(ctx, "inproc://watch-hostile", ServerWatch())
    try:
        target = tmp_path / "owned"
        for frames in [[pickle.dumps(_Exploit(target))], *HOSTILE.values()]:
            reply = _ask(ctx, "inproc://watch-hostile", frames)
            assert reply["reply_message"].startswith("error")
        assert not target.exists()
        assert _ask(ctx, "inproc://watch-hostile", encode({"type": "ping"}))[
            "reply_message"] == "pinged"
    finally:
        halt.set()
        thread.join(2)


# --- a reply that cannot be sent, and a request that cannot ----------------------------


class _Recorder:
    def __init__(self, incoming=None):
        self.sent, self.incoming = [], incoming

    def send_multipart(self, frames):
        self.sent.append(frames)

    def recv_multipart(self):
        return self.incoming

    def setsockopt(self, *_a):
        pass


def test_an_unsendable_reply_goes_out_as_an_error_naming_the_field():
    sock = _Recorder()
    send_reply(sock, {"reply_message": "ok", "reply_data": {"x": float("nan")}})
    reply = decode(sock.sent[0])
    assert "the instruction ran" in reply["reply_message"]
    assert "message.reply_data.x" in reply["reply_message"]


def test_a_request_must_be_an_object():
    message, reply = receive_request(_Recorder(encode([1, 2])))
    assert message is None and "must be an object" in reply["reply_message"]


def _transport(sock):
    t = ZMQTransport.__new__(ZMQTransport)
    t.host, t.port, t.client_id, t._socket = "scope", 1, "me", sock
    t._send_timeout_ms = t._recover_timeout_ms = t._connect_timeout_ms = 1
    t._awaiting_reply = False
    return t


def test_an_unsendable_request_sends_nothing_and_leaves_the_link_usable():
    sock = _Recorder(encode({"reply_message": "ok", "reply_data": 1}))
    t = _transport(sock)
    with pytest.raises(WireFormatError, match="df"):
        t.send({"type": "set_defocus", "df": float("nan")})
    assert sock.sent == [] and t._awaiting_reply is False
    assert t.send({"type": "get_defocus"})["reply_data"] == 1


# --- one side from before wire 2.0 ---------------------------------------------------


def test_an_old_server_reads_a_new_request_as_an_empty_one():
    """It must not raise: the old loops unpickled outside their ``try`` and died."""
    assert pickle.loads(encode({"type": "ping"})[0]) == {}


def test_a_new_client_refuses_an_old_server_and_says_to_restage():
    old = pickle.dumps({"reply_message": "Unknown instruction: None", "reply_data": None})
    with pytest.raises(ConnectionError, match="re-stage the server"):
        _transport(_Recorder([old]))._ping()


# --- pickle stays out ------------------------------------------------------------------


def test_nothing_on_the_wire_imports_pickle():
    banned = {"pickle", "cPickle", "_pickle", "dill", "cloudpickle", "marshal", "shelve"}
    files = [p for part in ("servers", "microscopes", "runs", "wire", "companion", "tools")
             for p in (PACKAGE / part).rglob("*.py")]
    assert Path(wirecodec.__file__).resolve() in files
    for path in files:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                     else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            assert not banned & {n.split(".")[0] for n in names}, f"{path}:{node.lineno}"
            if isinstance(node, ast.Attribute):
                assert node.attr not in ("recv_pyobj", "send_pyobj"), f"{path}:{node.lineno}"
