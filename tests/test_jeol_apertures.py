"""Motorised apertures on the JEOL server: the hole only, read back, logged.

PyJEM 1.4 ``Apt3``: ``SelectKind(kind)`` picks the aperture the hole setter
acts on (and the panel's knobs); ``SetSize(hole)`` moves it (0 = open);
``GetSize(kind)`` reads any aperture's hole; ``GetKind()`` the selection.
The fake motor takes a few reads to arrive, like a real one.
"""

from __future__ import annotations

import pytest


class _FakeApt:
    def __init__(self, holes=None, selected=2, reads_to_arrive=3, stuck=False):
        self.holes = dict(holes or {1: 2, 2: 1, 3: 0, 4: 0})
        self.selected = selected
        self.reads_to_arrive = reads_to_arrive
        self.stuck = stuck
        self.calls = []
        self._moving = None   # (kind, hole, reads left)

    def GetKind(self):  # noqa: N802 - vendor spelling
        return self.selected

    def SelectKind(self, kind):  # noqa: N802
        self.calls.append(("SelectKind", kind))
        self.selected = kind

    def SetSize(self, hole):  # noqa: N802
        self.calls.append(("SetSize", hole))
        if not self.stuck:
            self._moving = (self.selected, hole, self.reads_to_arrive)

    def GetSize(self, kind):  # noqa: N802
        if self._moving and self._moving[0] == kind:
            k, hole, left = self._moving
            if left <= 1:
                self.holes[k], self._moving = hole, None
            else:
                self._moving = (k, hole, left - 1)
        return self.holes[kind]


def _server(apt):
    from nimbus.servers.jeol.server import JEOLControl

    control = JEOLControl.__new__(JEOLControl)
    control._apt3 = apt
    return control


def test_the_condenser_aperture_is_opened_and_waited_for(monkeypatch):
    import time

    monkeypatch.setattr(time, "sleep", lambda s: None)
    apt = _FakeApt()
    reply = _server(apt).set_aperture_hole("cla", 0)
    assert reply == {"aperture": "CLA", "hole": 0, "open": True, "hole_before": 2,
                     "seconds": reply["seconds"]}
    # The panel had the OLA selected: it is selected again afterwards.
    assert apt.calls == [("SelectKind", 1), ("SetSize", 0), ("SelectKind", 2)]
    assert apt.selected == 2


def test_an_aperture_already_on_the_hole_is_not_moved():
    apt = _FakeApt()
    reply = _server(apt).set_aperture_hole("CLA", 2)
    assert reply["hole"] == 2 and reply["seconds"] == 0.0
    assert apt.calls == []


def test_an_aperture_that_never_arrives_raises_and_the_selection_is_still_put_back(monkeypatch):
    import time

    from nimbus.servers.jeol.server import JEOLControl

    monkeypatch.setattr(JEOLControl, "APERTURE_MOVE_TIMEOUT_S", 0.0)
    monkeypatch.setattr(time, "sleep", lambda s: None)
    apt = _FakeApt(stuck=True)
    with pytest.raises(RuntimeError, match="read hole 2"):
        _server(apt).set_aperture_hole("CLA", 0)
    assert apt.selected == 2


def test_only_the_named_apertures_and_holes_0_to_4_are_accepted():
    server = _server(_FakeApt())
    with pytest.raises(ValueError, match="unknown aperture"):
        server.set_aperture_hole("EDS", 0)
    with pytest.raises(ValueError, match="outside 0"):
        server.set_aperture_hole("CLA", 5)


def test_reading_an_aperture():
    assert _server(_FakeApt()).get_aperture("OLA") == {"aperture": "OLA", "hole": 1,
                                                       "open": False}


def test_hole_setters_are_allowed_and_centring_stays_excluded():
    """Removed from the DO NOT TOUCH list on purpose (2026-12-06), not lost in an edit."""
    from nimbus.microscopes.jeol.models import EXCLUDED_CALLS

    assert "Apt3.SelectKind" not in EXCLUDED_CALLS
    assert "Apt3.SetSize" not in EXCLUDED_CALLS
    assert "Apt3.SetPosition" in EXCLUDED_CALLS
    assert "Apt3.SetExpSize" in EXCLUDED_CALLS


def test_the_dispatch_routes_reach_the_apertures(monkeypatch):
    import time

    from nimbus.servers.jeol.server import _READ_ONLY, _dispatch

    monkeypatch.setattr(time, "sleep", lambda s: None)
    server = _server(_FakeApt())
    server._mdp_hold = None
    assert "get_aperture" in _READ_ONLY and "set_aperture_hole" not in _READ_ONLY
    read = _dispatch(server, {"type": "get_aperture", "aperture": "CLA"})
    assert read["reply_data"]["hole"] == 2
