"""Current discovery: what it calls, and what it must never call.

``probe_current`` is the field dose depends on and the one nimbus cannot read.
Answering that means asking the instrument what it exposes — and the way to get
that wrong is to write down a guessed PyJEM method name and report its absence
as evidence.

These drive the **real** ``JEOLControl.discover_currents``, with the TEM3
objects replaced by stubs. Re-implementing its selection rule here would be the
same mistake the sink and the experiments once made: two copies of a rule,
agreeing until one is edited.
"""

from __future__ import annotations

import pytest

from nimbus.tools.probe_currents import format_report


class _Obj:
    """Stands in for a TEM3 object: some getters, some setters, some noise."""

    def GetScreenCurrent(self):
        return 1.23e-9

    def GetEmissionCurrentValue(self):
        return 105.0

    def GetFaradayCurrent(self):
        # Present, but refuses in the current mode.
        raise RuntimeError("Detector is not Active!")

    def GetCurrentDensityWithArg(self, which):     # needs an argument
        return which

    def SetScreenCurrent(self, value):             # MUST NEVER BE CALLED
        raise AssertionError("discovery called a setter")

    def GetMagnification(self):                    # no current word in the name
        return 4.0e6

    def SetBeamCurrent(self, value):               # MUST NEVER BE CALLED
        raise AssertionError("discovery called a setter")


#: The TEM3 attribute names JEOLControl holds. Stubbed all at once so the
#: sweep sees the same object set it would on the instrument.
_TEM3_ATTRS = ("_stage", "_eos", "_lens", "_ht", "_gun", "_scan", "_det3", "_def3")


def _discover(objects):
    """Run the real server method with stub TEM3 objects.

    ``JEOLControl.__init__`` needs PyJEM, which no development machine has, so
    the instance is built without it and only the attributes the sweep reads
    are filled. Everything under test is the shipped code.
    """
    pytest.importorskip("zmq", reason="the server module imports pyzmq")
    from nimbus.servers.jeol.server import JEOLControl

    control = JEOLControl.__new__(JEOLControl)
    control._tem3 = objects.pop("_tem3", _Tem3(_Empty))
    for attr in _TEM3_ATTRS:
        setattr(control, attr, _Empty())
    for attr, obj in objects.items():
        setattr(control, attr, obj)
    return control.discover_currents()


class _Empty:
    """A TEM3 object exposing nothing of interest."""


class _Tem3:
    """The TEM3 module, as far as the sweep uses it: ``Camera3()``."""

    def __init__(self, camera3):
        self._camera3 = camera3

    def Camera3(self):
        return self._camera3()


class _Camera3:
    """PyJEM's Camera3, with the reading the sweep missed until 2026-11-30."""

    def GetCurrentDensity(self):
        return 12.5                               # pA/cm2 at the film plane

    def GetExposureTime(self):                    # no current word in the name
        return 1.0


def test_camera3_is_swept_and_its_current_density_found():
    """``Camera3().GetCurrentDensity()`` is on Camera3, which the sweep never opened."""
    findings = _discover({"_tem3": _Tem3(_Camera3)})["findings"]
    found = {(f["owner"], f["name"]): f for f in findings}
    assert found[("Camera3", "GetCurrentDensity")]["value"] == repr(12.5)
    assert ("Camera3", "GetExposureTime") not in found


def test_a_camera3_that_will_not_open_is_reported_not_fatal():
    def refuse():
        raise RuntimeError("Camera3 is not available")

    findings = _discover({"_tem3": _Tem3(refuse)})["findings"]
    (entry,) = [f for f in findings if f["owner"] == "Camera3"]
    assert "could not open Camera3" in entry["error"]


def test_no_setter_is_ever_called():
    """The property that keeps discovery inside the no-touch rule.

    The stub's setters raise AssertionError, so calling one fails this loudly
    rather than silently moving something on a real instrument.
    """
    payload = _discover({"_det3": _Obj()})
    assert all(f["name"].startswith("Get") for f in payload["findings"])


def test_getters_without_a_current_word_are_not_called():
    """Discovery is scoped. Calling every Get* on a live instrument is a much
    bigger action than the question warrants."""
    names = [f["name"] for f in _discover({"_eos": _Obj()})["findings"]]
    assert "GetMagnification" not in names


def test_a_refusing_getter_is_recorded_rather_than_dropped():
    """"Present but refuses in this mode" is not "absent".

    That distinction is exactly what made set_imaging_area look like a hang:
    the call existed, answered FAILED in Ronchigram mode, and the return was
    discarded.
    """
    findings = {f["name"]: f for f in _discover({"_det3": _Obj()})["findings"]}
    entry = findings["GetFaradayCurrent"]

    assert entry["value"] is None
    assert "not Active" in entry["error"]


def test_a_getter_needing_arguments_is_reported_not_guessed():
    """Calling it with invented arguments is how a read-only sweep stops being one."""
    findings = {f["name"]: f for f in _discover({"_det3": _Obj()})["findings"]}
    assert "needs arguments" in findings["GetCurrentDensityWithArg"]["error"]


def test_values_that_worked_are_reported():
    findings = {f["name"]: f for f in _discover({"_det3": _Obj()})["findings"]}
    assert findings["GetScreenCurrent"]["value"] == repr(1.23e-9)


# --- the report ----------------------------------------------------------


def test_an_empty_result_says_what_to_do_instead():
    """Finding nothing is a real answer and must come with the fallback.

    A tool that prints "NONE" and stops leaves the operator no further ahead
    than before they ran it.
    """
    text = format_report({"findings": [], "matched_on": ["current"]})

    assert "NONE" in text
    assert "Faraday cup" in text
    assert "ModelSpec" in text, "must name where the measured value goes"
    assert "conditions" in text, "a current without its aperture is not reusable"


def test_the_report_separates_what_answered_from_what_refused():
    text = format_report(_discover({"_det3": _Obj()}))

    assert "RETURNED A VALUE" in text
    assert "PRESENT BUT DID NOT RETURN" in text
    assert "GetScreenCurrent" in text and "GetFaradayCurrent" in text


def test_the_report_warns_against_repeating_the_emission_current_mistake():
    """A plausible-looking number was already wired to dose once and was wrong
    by orders of magnitude. The report should say so where it will be read."""
    text = format_report(_discover({"_gun": _Obj()}))
    assert "specimen-plane" in text
    assert "GetEmissionCurrentValue" in text


def test_the_matched_words_are_shown():
    """So a reader can tell whether an absent reading was simply not searched for."""
    assert "faraday" in format_report(_discover({"_gun": _Obj()}))


@pytest.mark.parametrize("name", ["probe-currents", "verify-targeting"])
def test_the_new_commands_are_registered(name):
    from nimbus.tools.__main__ import COMMANDS

    assert name in COMMANDS
