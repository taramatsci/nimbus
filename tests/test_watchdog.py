"""The watchdog, version 1: the archive disk, stalled runs, and the stop file (H-5)."""

from __future__ import annotations

import json
import os
import time
from collections import namedtuple

import pytest

from nimbus.runs import watchdog as wd

SAMPLE = "fkf-au-20261130-01"


def _store(root, run="run-20261130T120000-aaaaaa", complete=False, age_s=0.0):
    store = root / SAMPLE / run / "store.zarr"
    store.mkdir(parents=True)
    (store / "zarr.json").write_text(json.dumps({"attributes": {"complete": complete}}))
    t = time.time() - age_s
    os.utime(store / "zarr.json", (t, t))
    return store


# --- the stop file ----------------------------------------------------------------------


def test_a_stop_request_newer_than_the_run_is_honoured_and_an_older_one_is_not(tmp_path):
    started = time.time()
    assert wd.stop_reason(tmp_path, since=started) is None
    wd.request_stop(tmp_path, "disk full")
    assert wd.stop_reason(tmp_path, since=started) == "watchdog: disk full"
    assert wd.stop_reason(tmp_path, since=time.time() + 60) is None   # yesterday's file
    wd.clear_stop(tmp_path)
    assert wd.stop_reason(tmp_path, since=0) is None


def test_no_data_root_means_no_stop_file(tmp_path):
    assert wd.stop_reason(None) is None


# --- the disk -------------------------------------------------------------------------------


def test_low_free_space_requests_a_stop(tmp_path, monkeypatch):
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(wd.shutil, "disk_usage", lambda p: usage(100e9, 98e9, 2e9))
    (alert,) = wd.check_disk(tmp_path, min_free_gb=5)
    assert alert.action == "stop" and "2.0 GB free" in alert.message


def test_a_read_only_data_root_requests_a_stop(tmp_path):
    wd.control_dir(tmp_path).mkdir()
    os.chmod(wd.control_dir(tmp_path), 0o500)
    try:
        alerts = wd.check_disk(tmp_path, min_free_gb=0)
    finally:
        os.chmod(wd.control_dir(tmp_path), 0o700)
    assert [a.action for a in alerts] == ["stop"] and "not writable" in alerts[0].message


def test_a_healthy_disk_is_quiet(tmp_path):
    assert wd.check_disk(tmp_path, min_free_gb=0) == []


# --- progress --------------------------------------------------------------------------------


def test_an_incomplete_run_unwritten_for_too_long_is_reported(tmp_path):
    _store(tmp_path, age_s=20 * 60)
    (alert,) = wd.check_progress(tmp_path, stall_min=15)
    assert alert.action == "alert" and "nothing written for 20 min" in alert.message


def test_complete_runs_fresh_runs_and_old_history_are_not_reported(tmp_path):
    _store(tmp_path, "run-a", complete=True, age_s=20 * 60)
    _store(tmp_path, "run-b", complete=False, age_s=60)
    _store(tmp_path, "run-c", complete=False, age_s=3 * 24 * 3600)
    assert wd.check_progress(tmp_path, stall_min=15) == []


# --- the loop ---------------------------------------------------------------------------------


def test_a_poll_acts_once_logs_and_reports_the_clearing(tmp_path, monkeypatch):
    usage = namedtuple("usage", "total used free")
    free = {"gb": 1.0}
    monkeypatch.setattr(wd.shutil, "disk_usage",
                        lambda p: usage(100e9, 0, free["gb"] * 1e9))
    said = []
    dog = wd.Watchdog(tmp_path, min_free_gb=5, say=said.append)
    dog.poll()
    dog.poll()                                       # the same alert: no second action
    assert wd.stop_reason(tmp_path) is not None
    free["gb"] = 50.0
    dog.poll()
    events = [json.loads(line)["event"] for line in
              (wd.control_dir(tmp_path) / "watchdog_events.jsonl").read_text().splitlines()]
    assert events == ["alert", "stop_requested", "cleared"]
    assert sum("stop requested" in s for s in said) == 1


def test_once_exits_nonzero_when_something_is_wrong(tmp_path):
    _store(tmp_path, age_s=30 * 60)
    assert wd.main(["--data-root", str(tmp_path), "--once", "--min-free-gb", "0"]) == 1
    assert wd.main(["--data-root", str(tmp_path), "--once", "--min-free-gb", "0",
                    "--stall-min", "60"]) == 0


def test_the_command_is_registered():
    from nimbus.tools.__main__ import COMMANDS

    assert COMMANDS["watchdog"][0] == "nimbus.runs.watchdog"


# --- a scan honours it -----------------------------------------------------------------------


def test_lut_4dstem_stops_on_the_watchdogs_request_and_says_who_asked(tmp_path):
    from nimbus.tools.lut_4dstem import OperatorStop

    said = []
    stop = OperatorStop(say=said.append, watch_root=tmp_path)
    assert stop() is False
    wd.request_stop(tmp_path, "the data root is not writable")
    assert stop() is True and stop() is True
    assert stop.watchdog_reason == "watchdog: the data root is not writable"
    assert len(said) == 1


def test_a_stale_request_from_before_the_scan_is_ignored(tmp_path):
    from nimbus.tools.lut_4dstem import OperatorStop

    wd.request_stop(tmp_path, "yesterday")
    path = wd.stop_file(tmp_path)
    data = json.loads(path.read_text())
    data["time_unix"] = time.time() - 3600
    path.write_text(json.dumps(data))
    assert OperatorStop(say=lambda s: None, watch_root=tmp_path)() is False


@pytest.mark.parametrize("root", [None])
def test_without_a_data_root_only_ctrl_c_stops(root):
    from nimbus.tools.lut_4dstem import OperatorStop

    assert OperatorStop(say=lambda s: None, watch_root=root)() is False


# --- the server half (2026-12-01) ---------------------------------------------------------


class _Ask:
    """Stands in for the watch port: canned status replies, records what was sent."""

    def __init__(self, statuses):
        self.statuses = list(statuses)
        self.sent = []

    def __call__(self, host, port, message):
        self.sent.append(message)
        if message["type"] == "status":
            status = self.statuses.pop(0) if self.statuses else None
            return None if status is None else {"reply_message": "ok", "reply_data": status}
        return {"reply_message": "ok", "reply_data": {}}


def _status(busy=None, busy_s=None, stage=(0, 0, 0, 0, 0), **sample):
    return {"alive": True, "busy": busy, "busy_s": busy_s,
            "sample": {"stage_status": list(stage), **sample}}


def test_a_server_that_does_not_answer_is_an_alert_not_a_stop(tmp_path):
    (alert,) = wd.check_server(None, where="scope:7003")
    assert alert.action == "alert" and "no answer" in alert.message


def test_a_call_running_too_long_gets_one_server_stop(tmp_path):
    ask = _Ask([_status("acquire_eds_map", 40 * 60)] * 3)
    dog = wd.Watchdog(tmp_path, min_free_gb=0, server=("scope", 7003), ask=ask,
                      say=lambda s: None)
    dog.poll()
    dog.poll()
    stops = [m for m in ask.sent if m["type"] == "stop"]
    assert len(stops) == 1 and "acquire_eds_map" in stops[0]["reason"]


def test_a_busy_server_within_the_limit_is_fine(tmp_path):
    assert wd.check_server(_status("acquire_ed_at", 30.0)) == []


def test_a_stage_on_its_limiter_is_reported():
    (alert,) = wd.check_server(_status(stage=(0, 0, 2, 0, 0)))
    assert alert.check == "stage" and "limiter" in alert.message


def test_server_readings_are_logged_when_they_change(tmp_path):
    ask = _Ask([_status(vac="1e-5"), _status(vac="1e-5"), _status(vac="3e-4")])
    dog = wd.Watchdog(tmp_path, min_free_gb=0, server=("scope", 7003), ask=ask,
                      say=lambda s: None)
    for _ in range(3):
        dog.poll()
    events = [json.loads(line) for line in
              (wd.control_dir(tmp_path) / "watchdog_events.jsonl").read_text().splitlines()]
    samples = [e["sample"]["vac"] for e in events if e["event"] == "server_sample"]
    assert samples == ["1e-5", "3e-4"]


def test_the_operator_can_stop_and_clear_the_server_by_hand(monkeypatch, capsys):
    sent = []

    def fake(host, port, message, timeout_s=wd.SERVER_REPLY_S):
        sent.append((host, port, message))
        return {"reply_message": "ok", "reply_data": {"ok": True}}

    monkeypatch.setattr(wd, "watch_request", fake)
    assert wd.main(["--server", "scope", "--stop-server", "vacuum alarm"]) == 0
    assert wd.main(["--server", "scope", "--clear-server-stop"]) == 0
    assert [m["type"] for _, _, m in sent] == ["stop", "clear_stop"]
    assert sent[0][:2] == ("scope", 7003) and sent[0][2]["by"] == "operator"
