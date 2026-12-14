"""Teach-and-track tilt series: model interpolation + full-loop convergence
against a synthetic scope that couples tilt/stage/beam-shift/focus to the image."""
from __future__ import annotations

import numpy as np
import pytest

ndshift = pytest.importorskip("scipy.ndimage", reason="the `analysis` extra").shift

from nimbus.experiments.tomography import (
    RecenterModel,
    RecenterSample,
    run_tracked_tilt_series,
)
from nimbus.microscopes.capabilities import (
    BeamShiftable,
    FocusControl,
    LiveScannable,
    STEMImager,
    Tiltable,
)
from nimbus.microscopes.types import HAADFFrame, StagePosition
from nimbus.procedures.beam_shift import calibrate_beam_shift

SAMPLE = "fkf-test-20260808-01"
PX = 1e-9
M_TRUE = np.eye(2) * 1.05
TRUE_FOCUS = -70e-9


def test_recenter_model_interpolates_and_clamps():
    m = RecenterModel(samples=[
        RecenterSample(alpha_rad=np.deg2rad(-60), x_m=-100e-9, y_m=0.0, defocus_m=-50e-9),
        RecenterSample(alpha_rad=np.deg2rad(0), x_m=0.0, y_m=10e-9, defocus_m=-70e-9),
        RecenterSample(alpha_rad=np.deg2rad(60), x_m=120e-9, y_m=0.0, defocus_m=-40e-9),
    ])
    # midpoint interpolation
    x, y = m.predict_xy(np.deg2rad(-30))
    assert np.isclose(x, -50e-9)
    # clamp beyond taught range
    x2, _ = m.predict_xy(np.deg2rad(90))
    assert np.isclose(x2, 120e-9)
    assert np.isclose(m.predict_defocus(np.deg2rad(0)), -70e-9)


class _SynthScope:
    def __init__(self):
        self.scene = np.random.default_rng(1).standard_normal((256, 256))
        self.x = 0.0; self.y = 0.0; self.z = 0.0
        self.alpha = np.deg2rad(-60); self.beta = 0.0
        self.bsx = 0.0; self.bsy = 0.0; self.df = -40e-9
        self.stage_gain = 0.6; self.h = 300e-9

    def _feat(self):
        swing = self.h * np.sin(self.alpha)
        bx, by = M_TRUE @ np.array([self.bsx, self.bsy])
        return (swing - self.x - bx, 0.2 * swing - self.y - by)

    def get_stage_position(self):
        return StagePosition(x=self.x, y=self.y, z=self.z, alpha=self.alpha, beta=self.beta)

    def move_stage_by(self, dx=0.0, dy=0.0, dz=0.0, da=0.0, db=0.0, speed=None):
        self.x += self.stage_gain * dx; self.y += self.stage_gain * dy; self.z += dz
        self.alpha += da; self.beta += db
        return self.get_stage_position()

    def get_beam_shift(self): return {"X": self.bsx, "Y": self.bsy}
    def set_beam_shift(self, x, y): self.bsx = float(x); self.bsy = float(y); return self.get_beam_shift()
    def add_beam_shift(self, dx, dy): return self.set_beam_shift(self.bsx + dx, self.bsy + dy)
    def set_defocus(self, d): self.df = float(d); return self.df
    def change_defocus(self, d): self.df += float(d); return self.df
    def get_defocus(self): return self.df
    def start_live_scan(self, dwell, shape, offset=(0, 0)): pass
    def stop_live_scan(self): pass

    def acquire_haadf(self, dwell, shape, offset=(0.0, 0.0), park_beam_at=None):
        fx, fy = self._feat()
        sharp = np.exp(-((self.df - TRUE_FOCUS) / 40e-9) ** 2)
        img = ndshift(self.scene, shift=(fy / PX, fx / PX), order=1, mode="nearest")
        return HAADFFrame(image=(10.0 + sharp * 40.0 * np.abs(img)).astype(float),
                          pixel_size_m=PX, unit="m")


def test_synth_scope_satisfies_capabilities():
    m = _SynthScope()
    for cap in (STEMImager, Tiltable, FocusControl, BeamShiftable, LiveScannable):
        assert isinstance(m, cap)


def test_tracked_loop_keeps_residual_and_focus_small():
    m = _SynthScope()
    m.x = m.h * np.sin(m.alpha)  # pre-center at start so calibration correlates
    cal = calibrate_beam_shift(m, dwell=1e-6, shape=(256, 256), x_step=1e-7, y_step=1e-7)

    teach = RecenterModel(samples=[
        RecenterSample(alpha_rad=np.deg2rad(a), x_m=m.h * np.sin(np.deg2rad(a)),
                       y_m=0.2 * m.h * np.sin(np.deg2rad(a)), defocus_m=TRUE_FOCUS)
        for a in (-60, -40, -20, 0, 20, 40, 60)
    ])
    steps = [0.0] + [np.deg2rad(10)] * 12
    res = run_tracked_tilt_series(
        m, sample_id=SAMPLE, tilt_steps_rad=steps, calibration=cal, model=teach,
        dwell=1e-6, shape=(256, 256), align_dwell=1e-6,
        residual_iters=3, residual_tol_m=2e-9, autofocus=True,
        af_kwargs=dict(coarse_half_range=120e-9, coarse_step=20e-9, fine_step=5e-9),
        use_live_scan=True, settle_seconds=0.0,
    )
    residuals = [np.hypot(*a.residual_m) for a in res.acquisitions if a.residual_m is not None]
    focus_err = [abs(a.defocus_m - TRUE_FOCUS) for a in res.acquisitions if a.defocus_m is not None]
    assert len(res.acquisitions) == 13
    assert max(residuals) < 5e-9
    assert max(focus_err) <= 5e-9
    assert all(a.beam_shift is not None for a in res.acquisitions)


def test_tracked_loop_streams_to_live_view():
    """The optional live= display gets one update per tilt and doesn't perturb
    the loop (headless LiveView under pytest -> counts updates via a spy)."""
    from nimbus.procedures.live_view import LiveView

    class _SpyView(LiveView):
        def __init__(self):
            super().__init__()
            self.updates = 0

        def update(self, image, *, title=None, info=None):
            self.updates += 1

    m = _SynthScope()
    m.x = m.h * np.sin(m.alpha)
    cal = calibrate_beam_shift(m, dwell=1e-6, shape=(256, 256), x_step=1e-7, y_step=1e-7)
    spy = _SpyView()
    steps = [0.0] + [np.deg2rad(20)] * 3
    res = run_tracked_tilt_series(
        m, sample_id=SAMPLE, tilt_steps_rad=steps, calibration=cal, model=None,
        dwell=1e-6, shape=(256, 256), align_dwell=1e-6, autofocus=False,
        use_live_scan=False, settle_seconds=0.0, live=spy,
    )
    assert spy.updates == len(res.acquisitions) == 4


def test_tracked_run_records_its_corrections_in_the_step_metadata():
    """The differentiators have to survive into the archive, not just the
    result object: beam shift and residual are what a reconstruction needs to
    undo, and nothing else in the store records them."""
    from nimbus.runs import MemorySink

    m = _SynthScope()
    m.x = m.h * np.sin(m.alpha)
    cal = calibrate_beam_shift(m, dwell=1e-6, shape=(256, 256), x_step=1e-7, y_step=1e-7)
    sink = MemorySink()
    steps = [0.0] + [np.deg2rad(20)] * 2
    run_tracked_tilt_series(
        m, sample_id=SAMPLE, tilt_steps_rad=steps, calibration=cal, model=None,
        dwell=1e-6, shape=(256, 256), align_dwell=1e-6, autofocus=False,
        use_live_scan=False, settle_seconds=0.0, sink=sink,
    )

    assert sink.closed
    assert sink.snapshot["sample"]["identifier_sample"] == SAMPLE
    assert [index for index, _ in sink.steps] == [0, 1, 2]

    params = [payload["metadata"]["parameters"] for _, payload in sink.steps]
    assert all(p["mode"] == "teach_and_track" for p in params)
    assert all("beam_shift_x" in p and "beam_shift_y" in p for p in params)
    assert params[0]["residual_m"] is None
    assert params[-1]["residual_m"] is not None
    assert all(payload["haadf"].image.shape == (256, 256) for _, payload in sink.steps)


def test_save_dir_is_gone():
    """Removed rather than deprecated: the archive supersedes it, and a shim
    would keep writing a second, weaker copy of every tracked series."""
    m = _SynthScope()
    with pytest.raises(TypeError, match="save_dir"):
        run_tracked_tilt_series(
            m, sample_id=SAMPLE, tilt_steps_rad=[0.0], shape=(32, 32),
            autofocus=False, use_live_scan=False, settle_seconds=0.0,
            save_dir="/tmp/nope",
        )
