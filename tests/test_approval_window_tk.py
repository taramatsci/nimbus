"""The approval window itself, drawn by tkinter but never shown.

Needs a display; skipped without one (CI runners have none). The logic is
held by ``tests/test_agent_approval.py``, which needs no display.
"""

from __future__ import annotations

import threading

import pytest

tk = pytest.importorskip("tkinter")
pytest.importorskip("skimage")

from nimbus.agent.approval_window import run_approval_window, window_unavailable
from nimbus.agent.control import Principal, SimulatorCoordinator

SCIENTIST = Principal("scientist", frozenset({"read", "acquire"}))

# Asked in a child process: on macOS a missing display aborts, not raises.
_NO_WINDOW = window_unavailable()
pytestmark = pytest.mark.skipif(_NO_WINDOW is not None, reason=f"no window: {_NO_WINDOW}")


def _widgets(widget):
    yield widget
    for child in widget.winfo_children():
        yield from _widgets(child)


def test_a_request_window_arms_approves_and_shows_the_outcome(tmp_path, monkeypatch):
    monkeypatch.delenv("NIMBUS_CATALOG_HOST", raising=False)
    seen: dict[str, object] = {}
    with SimulatorCoordinator(tmp_path / "session", (SCIENTIST,)) as control:
        action_id = control.request_experiment(SCIENTIST, "particle_survey", {
            "sample_id": "fkf-au-20261213-01", "purpose": "eds"})["action_id"]
        stop = threading.Event()

        def drive(root):
            def window():
                return next((w for w in root.winfo_children()
                             if isinstance(w, tk.Toplevel)), None)

            def button(name):
                return next(w for w in _widgets(window())
                            if w.winfo_class() == "TButton" and w.cget("text") == name)

            def step(n=0):
                top = window()
                if top is None:                      # the poll has not opened it yet
                    return root.after(50, step, n)
                if "armed" not in seen:
                    seen["title"] = top.title()
                    seen["disabled_at_first"] = str(button("Approve").cget("state"))
                    seen["armed"] = True
                    return root.after(400, step, n)   # past arm_s
                if "approved" not in seen:
                    button("Approve").invoke()
                    seen["approved"] = True
                    return root.after(100, step, n)
                if top.title().endswith("completed") or n > 200:
                    text = next(w for w in _widgets(top) if isinstance(w, tk.Text))
                    seen["outcome"] = text.get("1.0", "end")
                    seen["image"] = any(str(w.cget("image")) for w in _widgets(top)
                                        if w.winfo_class() == "TLabel")
                    seen["final_title"] = top.title()
                    stop.set()
                    return None
                root.after(50, step, n + 1)

            root.after(0, step)

        run_approval_window(control, stop, poll_ms=50, arm_s=0.2, on_ready=drive,
                            visible=False)
        assert control.get_action(SCIENTIST, action_id)["status"] == "completed"
    assert seen["title"] == "Approve particle_survey?"
    assert seen["disabled_at_first"] == "disabled"
    assert seen["final_title"] == "particle_survey: completed"
    assert "1 archived run(s)" in seen["outcome"]
    assert " #    row    col" in seen["outcome"]           # the survey's particles
    try:
        import matplotlib.figure  # noqa: F401
    except ImportError:
        assert not seen["image"]
    else:
        assert seen["image"], "the survey image did not load"
