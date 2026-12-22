"""Expected refusals and a server stop read as messages, not crashes (F200, 2026-12-18).

On the column a failed targeting check, a resume that could not register and a
watchdog server stop each ended in a raw traceback; the stop also warned twice
that the HAADF could not go back, and a refused resume said "Nothing was
acquired" of a run that kept 82 patterns.
"""

from __future__ import annotations

import warnings

import pytest

from nimbus.experiments.pointwise_4dstem.pointwise_4dstem import _HaadfPath
from nimbus.microscopes import faults
from nimbus.microscopes.jeol import F200Microscope
from nimbus.microscopes.mock import DetectorMockMicroscope
from nimbus.microscopes.specimen_sim import SpecimenPhantom
from nimbus.runs.errors import Disposition, ServerStopped, classify
from nimbus.tools import lut_4dstem as cli

ARGS = ["--sample-id", "fkf-au-20261119-01", "--scan-shape", "4x4", "--step-m", "10e-9",
        "--exposure", "3/58", "--survey-shape", "200x200", "--image-size", "3",
        "--binning", "2"]


def _scope():
    scope = DetectorMockMicroscope()
    scope.specimen = SpecimenPhantom()
    return scope


def _scan_then_no(prompt):
    """'scan' at the plan, no at the deposit question."""
    return "scan" if "'scan'" in prompt else "n"


# --- the client recognises its own server's stop -----------------------------------


class _Transport:
    def __init__(self, reply):
        self.reply = reply

    def send(self, message):
        return self.reply


def _client(reply):
    """Only ``_call`` is under test; the constructor would talk to a server first."""
    client = F200Microscope.__new__(F200Microscope)
    client._transport = _Transport(reply)
    return client


def test_a_server_stop_reply_raises_server_stopped_not_a_bare_runtime_error():
    client = _client({
        "reply_message": "error: WatchdogStop: 'acquire_ed_at' refused: stopped by the "
                         "operator: column test. Clear it with `nimbus watchdog "
                         "--clear-server-stop` once the instrument is safe.",
        "reply_data": None})
    with pytest.raises(ServerStopped, match="server is stopped: 'acquire_ed_at' refused"):
        client._call("acquire_ed_at")
    assert classify(ServerStopped("x")) is Disposition.NEEDS_HUMAN


def test_other_server_errors_stay_runtime_errors():
    client = _client({"reply_message": "error: Exception: [EOS] boom", "reply_data": None})
    with pytest.raises(RuntimeError) as info:
        client._call("acquire_ed_at")
    assert not isinstance(info.value, ServerStopped)


def test_the_server_answers_the_haadf_read_while_stopped():
    pytest.importorskip("zmq")
    from nimbus.servers.jeol import server
    from nimbus.servers.watch import ServerWatch

    class Scope:
        def get_detector_inserted(self):
            return False

        def watch_safe_state(self, reason):
            pass

    watch = ServerWatch()
    watch.request_stop("column test", by="operator")
    reply = server.serve_one(Scope(), {"type": "get_detector_inserted"}, None, watch)
    assert reply["reply_message"] == "ok" and reply["reply_data"] is False
    refused = server.serve_one(Scope(), {"type": "insert_detector"}, None, watch)
    assert refused["reply_message"].startswith("error: WatchdogStop:")


# --- the HAADF restore ----------------------------------------------------------------


def test_a_refused_haadf_restore_warns_once_and_says_it_was_left_out():
    scope = _scope()
    path = _HaadfPath(scope, enabled=True, settle_s=0)
    path.put(False, "patterns")
    scope.inject("insert_detector", faults.server_stopped("insert_detector"))
    with pytest.warns(RuntimeWarning, match="Insert it by hand") as caught:
        path.restore()
        path.restore()
    assert len(caught) == 1 and path.left_out


# --- the command line -------------------------------------------------------------------


def test_a_failed_targeting_check_is_one_refused_line(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("NIMBUS_DATA_ROOT", str(tmp_path))
    scope = _scope()
    scope.lut_targeting_offset_m = (500e-9, 500e-9)
    assert cli.main(ARGS, microscope=scope, ask=lambda p: "scan") == 2
    out = capsys.readouterr().out
    assert "refused: targeting check failed" in out and "targeting_failed.json" in out


def test_a_server_stop_mid_scan_says_stopped_and_how_to_go_on(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("NIMBUS_DATA_ROOT", str(tmp_path))
    scope = _scope()
    # The default camera is per point (2026-12-22), so no check comes first: the sixth pattern.
    scope.inject("acquire_ed_at", faults.server_stopped("acquire_ed_at"), at=5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        code = cli.main(ARGS, microscope=scope, ask=_scan_then_no)
    out = capsys.readouterr().out
    assert code == 3
    assert "stopped: the microscope server is stopped" in out
    assert "5/16 patterns kept" in out and "--resume-from" in out
    assert "insert it by hand" in out


def test_a_server_stop_before_anything_does_not_claim_saved_readings(tmp_path, monkeypatch,
                                                                     capsys):
    monkeypatch.setenv("NIMBUS_DATA_ROOT", str(tmp_path))
    scope = _scope()
    for n in range(10):   # the real server refuses every one, not only the first
        scope.inject("get_detector_inserted", faults.server_stopped("get_detector_inserted"),
                     at=n)
    assert cli.main(ARGS, microscope=scope, ask=_scan_then_no) == 3
    out = capsys.readouterr().out
    assert "no pattern taken" in out
    assert "readings are in" not in out


def test_a_refused_resume_keeps_the_earlier_patterns_and_says_so(tmp_path, monkeypatch,
                                                                 capsys):
    monkeypatch.setenv("NIMBUS_DATA_ROOT", str(tmp_path))
    scope = _scope()
    # The default camera is per point (2026-12-22), so no check comes first: the sixth pattern.
    scope.inject("acquire_ed_at", faults.server_stopped("acquire_ed_at"), at=5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        cli.main(ARGS, microscope=scope, ask=_scan_then_no)
    (store,) = list(tmp_path.glob("*/run-*/store.zarr"))
    capsys.readouterr()
    other_grid = [a if a != "4x4" else "3x3" for a in ARGS]
    assert cli.main(other_grid + ["--resume-from", str(store)], microscope=_scope(),
                    ask=lambda p: "scan") == 2
    assert "refused: the requested grid differs" in capsys.readouterr().out


class _Archive:
    def __init__(self, directory):
        self.directory = directory


def test_the_deposit_decision_of_a_resume_that_took_nothing_keeps_the_old_patterns(tmp_path,
                                                                                  capsys):
    # With a catalog configured, the deposit decision is what speaks after a refusal.
    decide = cli._ask_to_deposit(lambda p: "y", {}, resuming=True)
    assert decide(_Archive(tmp_path)) is False
    out = capsys.readouterr().out
    assert "keeps the patterns it already had" in out and "Nothing was acquired" not in out


def test_readings_are_claimed_only_when_they_were_saved(tmp_path, capsys):
    decide = cli._ask_to_deposit(lambda p: "y", {})
    decide(_Archive(tmp_path))
    assert "readings are in" not in capsys.readouterr().out
    (tmp_path / "targeting_failed.json").write_text("{}")
    decide(_Archive(tmp_path))
    assert "readings are in" in capsys.readouterr().out
