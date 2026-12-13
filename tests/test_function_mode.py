"""Switching function mode — MAG, LowMAG, DIFF — on a JEOL column.

``EOS3.SelectFunctionMode`` takes an index whose meaning depends on whether the
column is in TEM or STEM: 0 is ``MAG`` in TEM and ``Align`` in STEM, 4 is
``DIFF`` in TEM and ``uuDIFF`` in STEM. So most of what is asserted here is
about never sending the wrong integer, and about never *believing* a mode that
was not read back — the call returns ``None``, and PyJEM reports every EOS fault
with one identical string, so the read-back is the only evidence there is.
"""

from __future__ import annotations

import pytest


class _FakeEOS:
    """An EOS3 that tracks TEM/STEM and the function mode within it.

    ``refuse`` makes ``SelectFunctionMode`` accept the call and change nothing,
    which is exactly how a real refusal presents: the method returns ``None``
    either way.
    """

    _NAMES = {
        0: ("MAG", "MAG2", "LowMAG", "SAMAG", "DIFF"),
        1: ("Align", "SM-LMAG", "SM-MAG", "AMAG", "uuDIFF", "Rocking"),
    }

    def __init__(self, imaging=0, index=0, refuse=False):
        self.imaging = imaging  # 0 = TEM, 1 = STEM
        self.index = index
        self.refuse = refuse
        self.selected = []
        #: Overrides the name the instrument reports, so a table that does not
        #: know a vendor spelling can be told apart from a column in the wrong
        #: state.
        self.name_override = None

    def GetTemStemMode(self):  # noqa: N802 - vendor spelling
        return self.imaging

    def GetFunctionMode(self):  # noqa: N802
        if self.name_override is not None:
            return [self.index, self.name_override]
        return [self.index, self._NAMES[self.imaging][self.index]]

    def SelectFunctionMode(self, index):  # noqa: N802
        self.selected.append(index)
        if not self.refuse:
            self.index = int(index)
        # Returns None, like the real one. There is no status to inspect.


def _server(eos, inserted=False):
    """A ``JEOLControl`` wired to a fake EOS3 and a stated detector position.

    ``inserted`` may be an exception instance, for the case where the detector
    state cannot be established at all — which is a different claim from "it is
    out" and must not be collapsed into it.
    """
    from nimbus.servers.jeol.server import JEOLControl

    control = JEOLControl.__new__(JEOLControl)
    control._eos = eos

    def get_detector_inserted():
        if isinstance(inserted, Exception):
            raise inserted
        return inserted

    control.get_detector_inserted = get_detector_inserted
    return control


# --- reading the mode -----------------------------------------------------


def test_the_mode_is_reported_with_the_imaging_mode_that_interprets_it():
    """The index alone is ambiguous, so it is never returned alone."""
    reply = _server(_FakeEOS(imaging=0, index=4)).get_function_mode()
    assert reply == {"imaging_mode": "TEM", "index": 4, "name": "DIFF"}


def test_the_same_index_reads_differently_in_stem():
    """Index 4 is DIFF in TEM and uuDIFF in STEM. This is the whole reason the
    client is not allowed to hold the table."""
    reply = _server(_FakeEOS(imaging=1, index=4)).get_function_mode()
    assert reply["imaging_mode"] == "STEM"
    assert reply["name"] == "uuDIFF"


def test_an_uninterpretable_imaging_mode_is_refused_not_assumed():
    """Defaulting to TEM would make every index mean the wrong thing."""
    eos = _FakeEOS()
    eos.GetTemStemMode = lambda: 7
    with pytest.raises(RuntimeError, match="neither 0 .TEM. nor 1"):
        _server(eos).get_function_mode()


def test_a_reply_carrying_no_index_is_refused():
    eos = _FakeEOS()
    eos.GetFunctionMode = lambda: []
    with pytest.raises(RuntimeError, match="carries no index"):
        _server(eos).get_function_mode()


# --- resolving the name ---------------------------------------------------


def test_a_name_resolves_to_the_index_for_the_current_imaging_mode():
    eos = _FakeEOS(imaging=0, index=0)
    reply = _server(eos).select_function_mode("DIFF")
    assert eos.selected == [4]
    assert reply["index"] == 4
    assert reply["name"] == "DIFF"


def test_the_same_name_resolves_to_a_different_index_in_stem():
    eos = _FakeEOS(imaging=1, index=0)
    _server(eos).select_function_mode("SM-MAG")
    assert eos.selected == [2]


@pytest.mark.parametrize("spelling", ["LowMAG", "lowmag", "LOW_MAG", "low mag"])
def test_capitalisation_and_separators_do_not_matter(spelling):
    """The vendor's own spelling is inconsistent — LowMAG, SM-LMAG, uuDIFF — so
    refusing a correct request over its capitalisation would be a defect."""
    eos = _FakeEOS(imaging=0, index=0)
    _server(eos).select_function_mode(spelling)
    assert eos.selected == [2]


def test_a_name_from_the_other_imaging_mode_says_so():
    """The mistake a caller actually makes: asking for DIFF on a column
    somebody left in STEM, where 4 is uuDIFF and 0 is Align."""
    eos = _FakeEOS(imaging=1, index=0)
    with pytest.raises(ValueError) as excinfo:
        _server(eos).select_function_mode("DIFF")
    message = str(excinfo.value)
    assert "TEM function mode" in message
    assert "column is in STEM" in message
    assert "uuDIFF" in message, "the message has to name the one that would work"
    assert eos.selected == [], "nothing may reach the optics after a refusal"


def test_an_unknown_name_is_refused_with_what_is_available():
    eos = _FakeEOS(imaging=0, index=0)
    with pytest.raises(ValueError) as excinfo:
        _server(eos).select_function_mode("ptychography")
    assert "Available:" in str(excinfo.value)
    assert "LowMAG" in str(excinfo.value)
    assert eos.selected == []


# --- confirming it took ---------------------------------------------------


def test_a_mode_that_did_not_take_raises_rather_than_returning():
    """``SelectFunctionMode`` returns None and every EOS fault is one identical
    string, so the read-back is the only evidence. A warning would not do: a
    frame acquired in the wrong mode archives exactly like a correct one."""
    eos = _FakeEOS(imaging=0, index=0, refuse=True)
    with pytest.raises(RuntimeError) as excinfo:
        _server(eos).select_function_mode("DIFF")
    assert eos.selected == [4], "the attempt was made"
    message = str(excinfo.value)
    assert "did not take" in message
    assert "reports index 0" in message, "the message says where the column is"


def test_an_imaging_mode_change_during_the_switch_raises():
    """If the column crossed TEM/STEM underneath, the index that was sent no
    longer means what it was resolved to mean."""
    eos = _FakeEOS(imaging=0, index=0)
    original = eos.SelectFunctionMode

    def switch_and_cross(index):
        original(index)
        eos.imaging = 1

    eos.SelectFunctionMode = switch_and_cross
    with pytest.raises(RuntimeError, match="changed imaging mode"):
        _server(eos).select_function_mode("DIFF")


def test_an_unexpected_name_at_the_right_index_warns_but_succeeds(capsys):
    """The index is what was sent and it matches. The vendor's names are not
    unique across modes and not spelled consistently, so a disagreement here is
    more likely a name this table does not know."""
    eos = _FakeEOS(imaging=0, index=0)
    eos.name_override = "SA-DIFF"
    reply = _server(eos).select_function_mode("DIFF")
    assert reply["index"] == 4
    assert reply["name"] == "SA-DIFF", "the instrument's own name, not the table's"
    assert "[WARN]" in capsys.readouterr().out


# --- not moving the optics without cause ----------------------------------


def test_a_mode_already_reached_does_not_touch_the_optics():
    """A mode change is a lens excursion. A workflow that asserts its mode
    before every acquisition must not cycle the optics to do it."""
    eos = _FakeEOS(imaging=0, index=4)
    reply = _server(eos).select_function_mode("DIFF")
    assert eos.selected == []
    assert reply["changed"] is False
    assert reply["index"] == 4


def test_the_previous_mode_is_reported_so_a_workflow_can_put_it_back():
    eos = _FakeEOS(imaging=0, index=2)
    reply = _server(eos).select_function_mode("DIFF")
    assert reply["previous"] == {
        "imaging_mode": "TEM",
        "index": 2,
        "name": "LowMAG",
    }
    assert reply["changed"] is True


def test_the_settle_time_is_recorded():
    """It confirms the mode, not that the optics stopped moving — EOS3 has no
    readiness flag — so a frame taken too soon has to be identifiable."""
    eos = _FakeEOS(imaging=0, index=0)
    reply = _server(eos).select_function_mode("DIFF", settle_s=0.01)
    assert reply["settle_s"] == 0.01


def test_the_request_is_reported_beside_what_was_reached():
    eos = _FakeEOS(imaging=0, index=0)
    reply = _server(eos).select_function_mode("diff")
    assert reply["requested"] == "diff"
    assert reply["requested_index"] == 4


# --- the HAADF in the beam path -------------------------------------------


def test_diffraction_is_refused_with_the_haadf_inserted():
    """The detector sits below the specimen and the camera cannot see past it.
    The pattern would be blank, and a blank pattern archives like a real one."""
    eos = _FakeEOS(imaging=0, index=0)
    with pytest.raises(RuntimeError) as excinfo:
        _server(eos, inserted=True).select_function_mode("DIFF")
    assert "retract_detector" in str(excinfo.value)
    assert eos.selected == [], "nothing may reach the optics after a refusal"


def test_it_refuses_rather_than_retracting_the_detector():
    """When to move a detector is a workflow decision. Burying a physical
    motion inside a mode change is how it stops being visible."""
    eos = _FakeEOS(imaging=0, index=0)
    control = _server(eos, inserted=True)
    control.retract_detector = lambda: pytest.fail(
        "a mode change must not move a detector on its own"
    )
    with pytest.raises(RuntimeError):
        control.select_function_mode("DIFF")


def test_an_unreadable_detector_state_is_refused_too():
    """"It could not be established" is not "it is out", and collapsing those
    two is how the `Select Detector is not Active!` sessions happened."""
    eos = _FakeEOS(imaging=0, index=0)
    broken = RuntimeError("Select Detector is not Active!")
    with pytest.raises(RuntimeError) as excinfo:
        _server(eos, inserted=broken).select_function_mode("DIFF")
    assert "could not be established" in str(excinfo.value)
    assert eos.selected == []


def test_the_check_also_applies_when_the_column_is_already_in_diffraction():
    """The postcondition offered is "in that mode, and a pattern taken now
    would be of the specimen". A column already in DIFF behind an inserted
    detector satisfies neither half."""
    eos = _FakeEOS(imaging=0, index=4)
    with pytest.raises(RuntimeError, match="HAADF inserted"):
        _server(eos, inserted=True).select_function_mode("DIFF")


def test_stem_diffraction_is_guarded_the_same_way():
    """uuDIFF uses the camera too, so the detector has to be out of the way."""
    eos = _FakeEOS(imaging=1, index=0)
    with pytest.raises(RuntimeError, match="HAADF inserted"):
        _server(eos, inserted=True).select_function_mode("uuDIFF")


def test_an_imaging_mode_does_not_consult_the_detector_at_all():
    """MAG and LowMAG are formed above the detector. Refusing to change
    magnification because a HAADF is inserted would be nonsense."""
    eos = _FakeEOS(imaging=0, index=0)
    control = _server(eos, inserted=RuntimeError("must not be asked"))
    reply = control.select_function_mode("LowMAG")
    assert reply["index"] == 2
    assert eos.selected == [2]


# --- the wiring -----------------------------------------------------------


def test_the_read_is_lock_free_and_the_switch_is_not():
    """Checking which mode a column is in should not require seizing it.
    Changing it drives the optics, so it must."""
    from nimbus.servers.jeol.server import _READ_ONLY

    assert "get_function_mode" in _READ_ONLY
    assert "select_function_mode" not in _READ_ONLY


def test_the_switch_is_dispatched_by_name_never_by_index():
    """An index crossing the wire would be interpreted against whichever
    imaging mode the far end happened to be in."""
    from nimbus.servers.jeol.server import _dispatch

    seen = {}

    class _Stub:
        def select_function_mode(self, name, settle_s=0.0):
            seen["name"] = name
            seen["settle_s"] = settle_s
            return {"index": 4, "name": "DIFF"}

    reply = _dispatch(_Stub(), {"type": "select_function_mode", "name": "DIFF"})
    assert reply["reply_data"]["name"] == "DIFF"
    assert seen == {"name": "DIFF", "settle_s": 0.0}


def test_the_read_is_dispatched():
    from nimbus.servers.jeol.server import _dispatch

    class _Stub:
        def get_function_mode(self):
            return {"imaging_mode": "TEM", "index": 0, "name": "MAG"}

    reply = _dispatch(_Stub(), {"type": "get_function_mode"})
    assert reply["reply_data"]["imaging_mode"] == "TEM"


def test_the_jeol_client_declares_the_capability():
    """Gated with ``isinstance`` like every other optional capability: TFS does
    not expose this, and the two vendors do not describe their optics with the
    same set of modes."""
    from nimbus.microscopes.capabilities import FunctionModeControl
    from nimbus.microscopes.jeol.base import JEOLMicroscopeBase

    assert isinstance(JEOLMicroscopeBase.__new__(JEOLMicroscopeBase),
                      FunctionModeControl)


def test_the_client_forwards_a_name_and_a_settle_time():
    """The client holds no index table: resolving the name is the server's job,
    because only the server knows which imaging mode the column is in."""
    from nimbus.microscopes.jeol.base import JEOLMicroscopeBase

    calls = []

    client = JEOLMicroscopeBase.__new__(JEOLMicroscopeBase)
    client._call = lambda instruction, **kw: (
        calls.append((instruction, kw)) or {"index": 4}
    )

    client.select_function_mode("diff", settle_s=2.0)
    assert calls == [("select_function_mode", {"name": "diff", "settle_s": 2.0})]
