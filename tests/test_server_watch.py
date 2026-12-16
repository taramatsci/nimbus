"""The watchdog's server half: the watch port, the stop, the sample (H-5, 2026-12-01)."""

from __future__ import annotations

import time

import pytest

zmq = pytest.importorskip("zmq")

from nimbus.servers.watch import (  # noqa: E402
    ALLOWED_WHILE_STOPPED,
    ServerWatch,
    WatchdogStop,
    handle,
    start_watch_thread,
)

from nimbus.servers.wirecodec import decode, encode  # noqa: E402

# --- the shared state ------------------------------------------------------------------


def test_status_reports_the_instruction_in_hand_and_for_how_long():
    w = ServerWatch(build={"revision": "abc"})
    assert w.status()["busy"] is None
    w.begin("acquire_ed_at", "client-1")
    time.sleep(0.01)
    s = w.status()
    assert s["busy"] == "acquire_ed_at" and s["client_id"] == "client-1" and s["busy_s"] > 0
    w.end()
    assert w.status()["busy"] is None and w.status()["handled"] == 1


def test_a_stop_is_a_flag_acted_on_once_and_cleared_by_name():
    w = ServerWatch()
    w.check()                                               # no stop: nothing raised
    w.request_stop("disk full", by="watchdog")
    w.request_stop("second reason")                         # the first stop stands
    assert w.stop_reason() == "watchdog: disk full"
    assert w.take_action() is True and w.take_action() is False
    with pytest.raises(WatchdogStop, match="disk full"):
        w.check()
    assert w.clear_stop(by="operator") == {"cleared": True, "by": "operator"}
    assert w.stop_reason() is None


def test_handle_answers_status_stop_and_clear():
    w = ServerWatch()
    assert handle(w, {"type": "status"})["reply_data"]["alive"] is True
    assert handle(w, {"type": "stop", "reason": "r"})["reply_data"]["reason"] == "r"
    assert handle(w, {"type": "clear_stop"})["reply_data"]["cleared"] is True
    assert handle(w, {"type": "nonsense"})["reply_message"].startswith("error")


def test_the_watch_thread_answers_while_the_main_thread_is_busy():
    """The point of the second thread: a busy server still says it is alive."""
    ctx = zmq.Context()
    w = ServerWatch()
    thread, halt = start_watch_thread(ctx, "inproc://watch-test", w)
    w.begin("acquire_eds_map")                    # the main thread is "inside" a call
    req = ctx.socket(zmq.REQ)
    req.setsockopt(zmq.LINGER, 0)
    req.setsockopt(zmq.RCVTIMEO, 2000)
    req.connect("inproc://watch-test")
    try:
        req.send_multipart(encode({"type": "status"}))
        status = decode(req.recv_multipart())["reply_data"]
        assert status["busy"] == "acquire_eds_map"
        req.send_multipart(encode({"type": "stop", "reason": "over 30 min"}))
        decode(req.recv_multipart())
        assert w.stop_reason() == "watchdog: over 30 min"
    finally:
        req.close(0)
        halt.set()
        thread.join(2)
        ctx.term()


# --- the main loop's side ----------------------------------------------------------------


class _Scope:
    """The JEOLControl surface the loop uses, recording the safe-state calls."""

    def __init__(self):
        self.safe = []
        self._mdp_hold = None
        self.sampled = 0

    def watch_safe_state(self, reason):
        self.safe.append(reason)

    def get_beam_blanked(self):
        return True

    def expire_mdp_hold(self):
        return None

    def watch_sample(self):
        self.sampled += 1
        return {"stage_status": [0, 0, 0, 0, 0], "beam_blanked": True}


def _server():
    pytest.importorskip("zmq")
    from nimbus.servers.jeol import server

    return server


def test_a_stopped_server_reaches_the_safe_state_once_and_refuses_exposures():
    server = _server()
    scope, w = _Scope(), ServerWatch()
    w.request_stop("busy too long")
    refused = server.serve_one(scope, {"type": "acquire_ed_at"}, None, w)
    assert refused["reply_message"].startswith("error: WatchdogStop")
    assert "nimbus watchdog --clear-server-stop" in refused["reply_message"]
    assert scope.safe == ["watchdog: busy too long"]
    again = server.serve_one(scope, {"type": "move_stage_delta"}, None, w)
    assert again["reply_message"].startswith("error: WatchdogStop")
    assert scope.safe == ["watchdog: busy too long"]          # acted on once
    # Reads still answer, so the state can be inspected.
    assert server.serve_one(scope, {"type": "get_beam_blanked"}, None, w)["reply_data"] is True
    w.clear_stop()
    assert server.serve_one(scope, {"type": "ping"}, None, w)["reply_message"] == "pinged"


def test_the_hold_release_and_the_blanker_stay_allowed_while_stopped():
    assert {"mdp_hold_end", "set_beam_blanked", "release_lock"} <= ALLOWED_WHILE_STOPPED


def test_the_idle_tick_acts_on_a_stop_and_samples_on_schedule():
    server = _server()
    scope, w = _Scope(), ServerWatch()
    last = server.idle_tick(scope, w, float("-inf"))
    assert scope.sampled == 1 and w.status()["sample"]["beam_blanked"] is True
    assert server.idle_tick(scope, w, last) == last and scope.sampled == 1   # not yet due
    w.request_stop("disk")
    server.idle_tick(scope, w, last)
    assert scope.safe == ["watchdog: disk"]


def test_serve_one_marks_the_instruction_busy_while_it_runs():
    server = _server()
    w = ServerWatch()
    seen = {}

    class Probe(_Scope):
        def get_beam_blanked(self):
            seen["busy"] = w.status()["busy"]
            return False

    server.serve_one(Probe(), {"type": "get_beam_blanked"}, None, w)
    assert seen["busy"] == "get_beam_blanked" and w.status()["busy"] is None


# --- JEOLControl: the sample, the safe state, the checks in long waits --------------------


class _Stage:
    def __init__(self, status):
        self.status = status

    def GetStatus(self):
        return self.status


class _Def3:
    def __init__(self):
        self.blank = False

    def GetBeamBlank(self):
        return self.blank

    def SetBeamBlank(self, value):
        self.blank = bool(value)


class _Vacuum3:
    def GetVacuumValue(self):
        return 2.1e-5

    def GetValveState(self):
        return 1

    def SetValve(self, value):                      # never called by discovery
        raise AssertionError("discovery called a setter")


class _Tem3:
    def VACUUM3(self):
        return _Vacuum3()


def _control(stage_status=(0, 0, 0, 0, 0)):
    server = _server()
    c = server.JEOLControl.__new__(server.JEOLControl)
    for attr in ("_eos", "_lens", "_ht", "_gun", "_scan", "_det3"):
        setattr(c, attr, object())
    c._stage, c._def3, c._tem3 = _Stage(list(stage_status)), _Def3(), _Tem3()
    c._mdp_hold = None
    return c


def test_the_sample_reads_stage_blanker_and_the_declared_getters():
    c = _control([0, 1, 0, 0, 0])
    c._watch_reads = ("VACUUM3.GetVacuumValue", "VACUUM3.SetValve", "Nope3.GetX")
    sample = c.watch_sample()
    assert sample["stage_status"] == [0, 1, 0, 0, 0] and sample["beam_blanked"] is False
    assert sample["VACUUM3.GetVacuumValue"] == repr(2.1e-5)
    assert sample["VACUUM3.SetValve"].startswith("error: ValueError: only Get*")
    assert sample["Nope3.GetX"].startswith("error:")


def test_discover_vacuum_lists_only_vacuum_getters_and_calls_no_setter():
    findings = _control().discover_vacuum()["findings"]
    names = {(f["owner"], f["name"]) for f in findings}
    assert ("VACUUM3", "GetVacuumValue") in names and ("VACUUM3", "GetValveState") in names
    assert all(n.startswith("Get") for _, n in names)


def test_a_stage_wait_leaves_at_the_next_check_when_stopped():
    c = _control([1, 0, 0, 0, 0])                  # moving for ever
    c._watch = ServerWatch()
    c._watch.request_stop("stage moving too long")
    with pytest.raises(WatchdogStop, match="stage moving too long"):
        c._wait_for_stage(timeout_s=5.0, poll_s=0.01)


def test_the_safe_state_ends_the_hold_and_blanks():
    c = _control()
    calls = []
    c.mdp_hold_end = lambda reason: calls.append(reason)
    c.set_beam_blanked = lambda value: calls.append(("blank", value))
    c.watch_safe_state("watchdog: disk")
    assert calls == ["watchdog stop: watchdog: disk", ("blank", True)]
