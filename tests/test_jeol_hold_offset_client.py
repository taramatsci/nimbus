"""The JEOL client's side of LUT offset stepping (2026-12-14).

It asks for the option only when told to, and never lets a run claim it
when the server ignored it (too old) or refused it (no offset read-back).
"""

from __future__ import annotations

import warnings

import pytest

from nimbus.microscopes.jeol.base import _NOT_HELD, JEOLMicroscopeBase


class _Client:
    def __init__(self, reply):
        self.reply = reply
        self.sent = []
        self._hold_cm = _NOT_HELD

    def _call(self, name, **fields):
        self.sent.append((name, fields))
        return dict(self.reply)

    def require_capability(self, *a, **k):
        pass

    def _read_cm(self):
        return None


def _client(reply):
    c = _Client(reply)
    c.mdp_hold_begin = JEOLMicroscopeBase.mdp_hold_begin.__get__(c)
    return c


def test_the_option_is_sent_only_when_asked():
    c = _client({"held": True, "lut_offset_stepping": False})
    c.mdp_hold_begin(30)
    assert "lut_offset_stepping" not in c.sent[-1][1]
    c = _client({"held": True, "lut_offset_stepping": True})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        reply = c.mdp_hold_begin(30, lut_offset_stepping=True)
    assert c.sent[-1][1]["lut_offset_stepping"] is True
    assert reply["lut_offset_stepping"] is True


def test_a_server_that_predates_the_option_warns_and_says_so_in_the_reply():
    c = _client({"held": True})
    with pytest.warns(RuntimeWarning, match="predates it"):
        reply = c.mdp_hold_begin(30, lut_offset_stepping=True)
    assert reply["lut_offset_stepping"] is False
    assert "predates" in reply["lut_offset_refused"]


def test_a_refusal_is_warned_with_the_servers_reason():
    c = _client({"held": True, "lut_offset_stepping": False,
                 "lut_offset_refused": "the controller's LUT read-back has no LUTOffset"})
    with pytest.warns(RuntimeWarning, match="no LUTOffset"):
        reply = c.mdp_hold_begin(30, lut_offset_stepping=True)
    assert reply["lut_offset_stepping"] is False


def test_an_old_server_reply_without_the_option_reads_as_not_applied():
    c = _client({"held": True})
    assert c.mdp_hold_begin(30)["lut_offset_stepping"] is False
