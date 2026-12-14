"""Remote software live view — headless (text) behaviour and loop control.

Under pytest there is no IPython kernel, so LiveView runs in its text-fallback
mode; these tests pin that path plus the frame-count / return-value contract."""
from __future__ import annotations

import numpy as np

import pytest

from nimbus.microscopes.mock import MockMicroscope
from nimbus.procedures.live_view import LiveView, live_view, remote_recenter


def test_liveview_headless_update_does_not_raise(capsys):
    lv = LiveView()
    assert lv._ok is False  # no live kernel under pytest -> text fallback
    lv.update(np.ones((16, 16)), title="hello", info="x")
    out = capsys.readouterr().out
    assert "hello" in out and "[live]" in out
    lv.close()
    lv.update(np.ones((8, 8)))  # update after close is a no-op, must not raise


def test_live_view_respects_max_frames():
    mic = MockMicroscope()
    frame = live_view(mic, dwell=1e-6, shape=(32, 32), max_frames=4)
    assert frame is not None and frame.image.shape == (32, 32)
    grabs = [c for c in mic.calls if c[0] == "acquire_haadf"]
    assert len(grabs) == 4


def test_live_view_reuses_supplied_display():
    mic = MockMicroscope()
    lv = LiveView()
    live_view(mic, dwell=1e-6, shape=(16, 16), max_frames=2, display=lv)
    # caller owns the display -> live_view must not close it
    assert lv._closed is False
    lv.close()
    assert lv._closed is True


def test_live_view_show_stage_annotates(capsys):
    mic = MockMicroscope()
    live_view(mic, dwell=1e-6, shape=(16, 16), max_frames=1, show_stage=True)
    out = capsys.readouterr().out
    assert "frame 1" in out


def test_remote_recenter_applies_nudges_then_accepts():
    mic = MockMicroscope()
    cmds = iter(["d", "w", "z", "10 -5", ""])  # +x, +y, focus-, explicit nm, accept
    frame = remote_recenter(mic, dwell=1e-6, shape=(16, 16), step_nm=100.0,
                            focus_step_nm=50.0, prompt=lambda _msg: next(cmds))
    assert frame is not None and frame.image.shape == (16, 16)
    moves = [c[1] for c in mic.calls if c[0] == "move_stage_by"]
    assert any(np.isclose(m["dx"], 1e-7) for m in moves)     # 'd' -> +100 nm x
    assert any(np.isclose(m["dy"], 1e-7) for m in moves)     # 'w' -> +100 nm y
    assert any(np.isclose(m["dx"], 1e-8) and np.isclose(m["dy"], -5e-9)
               for m in moves)                                # '10 -5' nm
    focus = [c[1] for c in mic.calls if c[0] == "change_defocus"]
    assert any(np.isclose(f["df_m"], -5e-8) for f in focus)  # 'z' -> -50 nm


def test_remote_recenter_step_resize():
    mic = MockMicroscope()
    cmds = iter(["+", "d", ""])  # double step -> 200 nm, then move +x, accept
    remote_recenter(mic, dwell=1e-6, shape=(8, 8), step_nm=100.0,
                    prompt=lambda _msg: next(cmds))
    moves = [c[1] for c in mic.calls if c[0] == "move_stage_by"]
    assert any(np.isclose(m["dx"], 2e-7) for m in moves)


def test_remote_recenter_abort_raises():
    mic = MockMicroscope()
    with pytest.raises(KeyboardInterrupt):
        remote_recenter(mic, dwell=1e-6, shape=(8, 8), prompt=lambda _msg: "q")
