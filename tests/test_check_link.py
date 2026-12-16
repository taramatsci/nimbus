"""The bring-up check, exercised against a real socket.

These stand up an actual ZMQ REP server on loopback and point the checker at
it, rather than faking the transport. A tool whose whole job is to tell you
whether two machines can talk is not worth much if it has never opened a
socket — the failures it exists to diagnose all live at that layer.
"""

from __future__ import annotations

import threading

import pytest

from .portutils import closed_port

zmq = pytest.importorskip("zmq")

from nimbus.metadata.provenance import program_version
from nimbus.servers.wirecodec import decode, encode
from nimbus.tools.check_link import Check, format_report, run_checks

#: The client's revision, pinned. The real one carries ``-dirty`` whenever the
#: working tree is modified, and a dirty revision is itself a finding of the
#: "server is current" layer -- so the healthy-link tests passed or failed with
#: the state of the developer's checkout.
_CLIENT_REVISION = "abc1234"


@pytest.fixture(autouse=True)
def _clean_client_revision(monkeypatch):
    monkeypatch.setattr("nimbus.metadata.provenance.source_revision",
                        lambda *a, **k: _CLIENT_REVISION)


def _closed_port() -> int:
    """A port nothing is listening on, so a connection is refused.

    **Not for choosing a server's port**: binding, closing and rebinding later
    leaves a window in which another test's ``*`` bind can take the number.
    ``_Server`` binds its own and keeps it.

    Drawn from below the ephemeral range, so no other test in this session can
    be assigned it while a refusal is being asserted. Reading it from an
    ``*`` bind meant the "connection refused" case occasionally connected.
    """
    return closed_port()


class _Server:
    """A JEOL server's wire behaviour, without PyJEM."""

    def __init__(self, *, identify=None, state=None, lock=None):
        self.port = None
        self._ready = threading.Event()
        # A healthy server is a current one: same build as the client (pinned
        # clean by ``_clean_client_revision``), and a route list.
        self.identify = identify if identify is not None else {
            "model": "f200", "gun_type": 3, "offline": False,
            "server_build": {"version": program_version(), "revision": _CLIENT_REVISION},
            "routes": ["get_instrument_state"],
        }
        self.state = state if state is not None else {
            "magnification": 120000.0, "high_tension": 200000.0,
            "_unavailable": {"defocus": "undocumented units"},
        }
        self.lock = lock or {}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def _serve(self):
        context = zmq.Context.instance()
        sock = context.socket(zmq.REP)
        sock.setsockopt(zmq.LINGER, 0)
        sock.bind("tcp://127.0.0.1:*")   # bind and keep; see _closed_port
        self.port = int(
            sock.getsockopt(zmq.LAST_ENDPOINT).decode().rsplit(":", 1)[-1]
        )
        self._ready.set()
        poller = zmq.Poller()
        poller.register(sock, zmq.POLLIN)
        try:
            while not self._stop.is_set():
                if sock in dict(poller.poll(timeout=50)):
                    message = decode(sock.recv_multipart())
                    kind = message.get("type")
                    if kind == "ping":
                        reply = {"reply_message": "pinged", "reply_data": None}
                    elif kind == "identify":
                        reply = {"reply_message": "ok", "reply_data": self.identify}
                    elif kind == "lock_status":
                        reply = {"reply_message": "ok", "reply_data": self.lock}
                    elif kind == "get_instrument_state":
                        reply = {"reply_message": "ok", "reply_data": dict(self.state)}
                    else:
                        reply = {"reply_message": "unknown", "reply_data": None}
                    sock.send_multipart(encode(reply))
        finally:
            sock.close(0)

    def __enter__(self):
        self._thread.start()
        assert self._ready.wait(timeout=5), "the test server never bound"
        return self

    def __exit__(self, *_exc):
        self._stop.set()
        self._thread.join(timeout=2)


def _by_name(checks):
    return {c.name: c for c in checks}


def test_a_healthy_link_passes_every_layer():
    with _Server() as server:
        checks = run_checks("127.0.0.1", server.port, timeout_ms=2000)

    assert all(c.ok for c in checks), _by_name(checks)
    names = [c.name for c in checks]
    assert names == [
        "resolve host",
        "TCP reachable",
        "server responds",
        "instrument identifies",
        "server is current",
        "instrument free",
        "state readable",
    ]


def test_nothing_listening_stops_at_tcp_and_says_who_fixes_it():
    """The commonest bring-up failure, and the one with five possible causes.

    It must not be reported as "the instrument is broken": the layer that
    failed is the network, and the remedy names the things to check in order.
    """
    checks = run_checks("127.0.0.1", _closed_port(), timeout_ms=300)

    names = [c.name for c in checks]
    assert names == ["resolve host", "TCP reachable"], (
        "later layers were tried anyway; they would all fail for this one "
        "reason and bury it"
    )
    tcp = checks[-1]
    assert not tcp.ok
    assert "firewall" in tcp.remedy.lower()
    assert "cable" in tcp.remedy.lower()


def test_an_unresolvable_host_stops_immediately():
    checks = run_checks("no-such-host.invalid", 7002, timeout_ms=300)
    assert [c.name for c in checks] == ["resolve host"]
    assert not checks[0].ok
    assert "IP address" in checks[0].remedy


def test_a_held_instrument_is_reported_as_scheduling_not_as_a_fault():
    """Someone else running an experiment is not a broken link.

    Conflating the two sends a person to debug a network that is working.
    """
    with _Server(lock={"client_id": "tara@control-pc:4711"}) as server:
        checks = run_checks("127.0.0.1", server.port, timeout_ms=2000)

    held = _by_name(checks)["instrument free"]
    assert not held.ok
    assert "tara@control-pc" in held.detail
    assert "scheduling" in held.remedy

    # And it must not stop the sweep: the state read still ran, so the report
    # still says whether the instrument is otherwise healthy.
    assert "state readable" in _by_name(checks)


def test_offline_mode_is_called_out():
    """A server on --offline stubs answers everything and means nothing.

    Left unsaid, a full row of ticks would read as a working instrument.
    """
    with _Server(identify={"model": "f200", "gun_type": 3, "offline": True}) as server:
        checks = run_checks("127.0.0.1", server.port, timeout_ms=2000)

    identify = _by_name(checks)["instrument identifies"]
    assert identify.ok
    assert any("offline" in line for line in identify.extra)
    assert any("not this instrument" in line for line in identify.extra)


def test_a_failed_gun_read_is_a_failure_not_a_pass():
    """PyJEM answering while unable to read the gun is a real problem.

    The server replies, so the RPC layer is fine; what is broken is upstream of
    it, and the report has to distinguish those.
    """
    with _Server(
        identify={"model": "f200", "gun_type": None, "gun_type_error": "COMError"},
    ) as server:
        checks = run_checks("127.0.0.1", server.port, timeout_ms=2000)

    identify = _by_name(checks)["instrument identifies"]
    assert not identify.ok
    assert "TEM Center" in identify.remedy


def test_the_state_sweep_reports_both_halves():
    with _Server() as server:
        checks = run_checks("127.0.0.1", server.port, timeout_ms=2000)

    state = _by_name(checks)["state readable"]
    assert state.ok
    body = "\n".join(state.extra)
    assert "magnification" in body
    assert "defocus" in body and "undocumented units" in body, (
        "an unavailable field must appear with its reason, not just be absent"
    )


def test_the_report_names_where_it_stopped():
    checks = run_checks("127.0.0.1", _closed_port(), timeout_ms=300)
    text = format_report(checks, "127.0.0.1", 7002)

    assert "STOPPED at: TCP reachable" in text
    assert "[FAIL] TCP reachable" in text
    assert "[ok] resolve host" in text


def test_a_clean_report_says_so_plainly():
    with _Server() as server:
        text = format_report(
            run_checks("127.0.0.1", server.port), "127.0.0.1", server.port
        )
    assert "All layers passed" in text
    assert "FAIL" not in text


def test_the_checker_never_sends_a_setter():
    """Read-only, asserted rather than asserted-in-prose.

    It is a diagnostic, run on an instrument that may be mid-experiment. A
    check that moved something would be its own worst finding.
    """
    import ast
    import pathlib

    import nimbus.tools.check_link as module

    tree = ast.parse(pathlib.Path(module.__file__).read_text())
    sent = {
        node.value
        for call in ast.walk(tree)
        if isinstance(call, ast.Call)
        for kw in getattr(call, "keywords", [])
        for node in ast.walk(kw.value)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }
    # Every message type this module can send, gathered from dict literals.
    types = {
        node.values[i].value
        for node in ast.walk(tree)
        if isinstance(node, ast.Dict)
        for i, key in enumerate(node.keys)
        if isinstance(key, ast.Constant)
        and key.value == "type"
        and isinstance(node.values[i], ast.Constant)
    }
    assert types <= {"identify", "lock_status", "get_instrument_state"}, (
        f"the link checker sends {sorted(types)}; only reads are permitted"
    )
    forbidden = {"acquire_haadf", "move_stage_delta", "insert_detector",
                 "retract_detector", "acquire_lock", "set_defocus"}
    assert not (types & forbidden) and not (sent & forbidden)


def test_the_report_shows_what_the_instrument_says_it_has():
    """An operator checking the link before a long run wants to know the
    spectrometer is in *now*, not after a survey has been rastered."""
    from nimbus.tools.check_link import _identify

    class _T:
        def send(self, message):
            return {"reply_data": {
                "model": "f200", "gun_type": 3, "offline": False,
                "capabilities": {
                    "present": {"eds": True, "eds_inserted": False,
                                "external_scan_controller": None},
                    "undetermined": {"external_scan_controller": "no detectorext"},
                },
            }}

    detail = "\n".join(_identify(_T()).extra)
    assert "eds_inserted" in detail and "NO" in detail
    assert "unknown" in detail, "an undetermined capability must not read as absent"
    assert "no detectorext" in detail, "must say why it could not be determined"


def test_a_server_predating_capabilities_says_so():
    """Not 'no capabilities' — which would read as an instrument with no
    hardware rather than a server that was never asked."""
    from nimbus.tools.check_link import _identify

    class _T:
        def send(self, message):
            return {"reply_data": {"model": "f200", "gun_type": 3,
                                   "offline": False}}

    detail = "\n".join(_identify(_T()).extra)
    assert "not declared by this server" in detail
    assert "nothing is refused" in detail


# --- session configuration --------------------------------------------------


def test_session_report_names_everything_that_fails_silently(monkeypatch):
    """Each of these fails late and quietly when unset.

    An archive with no operator cannot be attributed afterwards, and a
    material list nobody loaded refuses a colleague's registered material with
    a message about the wrong thing. Bring-up is where that gets noticed.
    """
    from nimbus.metadata.conventions import MATERIALS_FILE_ENV_VAR
    from nimbus.metadata.operator import OPERATOR_ENV_VAR, OPERATOR_ID_ENV_VAR
    from nimbus.runs.storage import DATA_ROOT_ENV_VAR
    from nimbus.tools.check_link import session_report

    for var in (OPERATOR_ENV_VAR, OPERATOR_ID_ENV_VAR, MATERIALS_FILE_ENV_VAR,
                DATA_ROOT_ENV_VAR):
        monkeypatch.delenv(var, raising=False)

    report = session_report()
    assert "operator   NOT SET" in report
    assert "data       NOT SET" in report
    assert "the lab's list is NOT loaded" in report

    # Each says how to fix itself. The operator's fix is `nimbus login`, not
    # the environment variable: login is the path on a shared machine account,
    # and the variable is the fallback it falls back to.
    assert "nimbus login" in report
    for var in (MATERIALS_FILE_ENV_VAR, DATA_ROOT_ENV_VAR):
        assert var in report


def test_session_report_shows_where_runs_will_land(monkeypatch):
    from nimbus.metadata.operator import OPERATOR_ENV_VAR, OPERATOR_ID_ENV_VAR
    from nimbus.runs.storage import DATA_ROOT_ENV_VAR
    from nimbus.tools.check_link import session_report

    monkeypatch.setenv(OPERATOR_ENV_VAR, "Tara Matsci")
    monkeypatch.setenv(DATA_ROOT_ENV_VAR, "/scratch/nimbus_data")

    monkeypatch.setenv(OPERATOR_ID_ENV_VAR, "tara")
    assert "/scratch/nimbus_data/tara/" in session_report()

    monkeypatch.delenv(OPERATOR_ID_ENV_VAR)
    assert "[shared]" in session_report()


def test_an_unreadable_material_file_is_reported_not_raised(
    tmp_path, monkeypatch
):
    """Bring-up must survive a bad path and say so. Raising here would stop a
    session over configuration that no acquisition has needed yet."""
    from nimbus.metadata.conventions import MATERIALS_FILE_ENV_VAR, reload_materials
    from nimbus.tools.check_link import session_report

    monkeypatch.setenv(MATERIALS_FILE_ENV_VAR, str(tmp_path / "absent.txt"))
    reload_materials()
    try:
        assert "UNREADABLE" in session_report()
    finally:
        reload_materials()
