"""Teach-and-track tilt series: model interpolation + full-loop convergence
against a synthetic scope that couples tilt/stage/beam-shift/focus to the image."""
from __future__ import annotations

import json

import numpy as np
import pytest
from scipy.ndimage import shift as ndshift

from nimbus.experiments.tomography import (
    RecenterModel,
    RecenterSample,
    run_teach_pass,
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
from nimbus.workflows.beam_shift import calibrate_beam_shift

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
    from nimbus.workflows.live_view import LiveView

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


def _plain_steps(n: int) -> list[float]:
    return [0.0] + [np.deg2rad(20)] * (n - 1)


def test_hooks_are_optional_and_absent_changes_nothing():
    m = _SynthScope()
    res = run_tracked_tilt_series(
        m, sample_id=SAMPLE, tilt_steps_rad=_plain_steps(3), model=None,
        dwell=1e-6, shape=(64, 64), autofocus=False, use_live_scan=False,
        settle_seconds=0.0,
    )
    assert len(res.acquisitions) == 3
    assert res.aborted is False


def test_on_tilt_reports_every_completed_tilt():
    m = _SynthScope()
    seen: list[tuple[int, float]] = []
    res = run_tracked_tilt_series(
        m, sample_id=SAMPLE, tilt_steps_rad=_plain_steps(3), model=None,
        dwell=1e-6, shape=(64, 64), autofocus=False, use_live_scan=False,
        settle_seconds=0.0, on_tilt=lambda i, a: seen.append((i, a)),
    )
    assert [i for i, _ in seen] == [1, 2, 3]
    assert [a for _, a in seen] == [a.alpha_rad for a in res.acquisitions]


def test_should_stop_breaks_at_the_tilt_boundary():
    from nimbus.runs import MemorySink

    m = _SynthScope()
    sink = MemorySink()
    calls = {"n": 0}

    def stop() -> bool:
        calls["n"] += 1
        return calls["n"] > 2

    res = run_tracked_tilt_series(
        m, sample_id=SAMPLE, tilt_steps_rad=_plain_steps(5), model=None,
        dwell=1e-6, shape=(64, 64), autofocus=False, use_live_scan=False,
        settle_seconds=0.0, sink=sink, should_stop=stop,
    )
    assert res.aborted is True
    assert len(res.acquisitions) == 2
    assert [index for index, _ in sink.steps] == [0, 1]
    assert sink.closed


def test_stopping_before_the_first_tilt_acquires_nothing():
    m = _SynthScope()
    res = run_tracked_tilt_series(
        m, sample_id=SAMPLE, tilt_steps_rad=_plain_steps(3), model=None,
        dwell=1e-6, shape=(64, 64), autofocus=False, use_live_scan=False,
        settle_seconds=0.0, should_stop=lambda: True,
    )
    assert res.aborted is True
    assert res.acquisitions == []


# --- taught start, operator hold, absolute targets ------------------------


class _OrderScope(_SynthScope):
    """Records the order of everything the loop does to the instrument."""

    def __init__(self):
        super().__init__()
        self.events: list[tuple] = []
        self.blanked = False

    def get_beam_blanked(self):
        return self.blanked

    def set_beam_blanked(self, blanked):
        self.blanked = bool(blanked)
        self.events.append(("blank",) if self.blanked else ("unblank",))
        return self.blanked

    def move_stage_by(self, dx=0.0, dy=0.0, dz=0.0, da=0.0, db=0.0, speed=None):
        if dx or dy:
            self.events.append(("move", float(dx), float(dy)))
        if da:
            self.events.append(("tilt", float(da)))
        return super().move_stage_by(dx=dx, dy=dy, dz=dz, da=da, db=db, speed=speed)

    def set_defocus(self, d):
        self.events.append(("defocus", float(d)))
        return super().set_defocus(d)

    def acquire_haadf(self, dwell, shape, offset=(0.0, 0.0), park_beam_at=None):
        self.events.append(("acquire",))
        return super().acquire_haadf(dwell, shape, offset, park_beam_at)


def _flat_model(x_m: float, y_m: float = 0.0, defocus_m=None) -> RecenterModel:
    return RecenterModel(samples=[
        RecenterSample(alpha_rad=np.deg2rad(a), x_m=x_m, y_m=y_m,
                       defocus_m=defocus_m)
        for a in (-60, 0, 60)
    ])


def _one_tilt(m, **kwargs):
    params = dict(sample_id=SAMPLE, tilt_steps_rad=[0.0], dwell=1e-6,
                  shape=(64, 64), autofocus=False, use_live_scan=False,
                  settle_seconds=0.0)
    params.update(kwargs)
    return run_tracked_tilt_series(m, **params)


def test_a_taught_series_drives_to_the_taught_pose_before_the_first_frame():
    m = _OrderScope()
    _one_tilt(m, model=_flat_model(200e-9, 40e-9, defocus_m=-90e-9))

    assert m.events[0] == ("move", 200e-9, 40e-9)
    assert ("defocus", -90e-9) in m.events
    assert m.events.index(("acquire",)) > m.events.index(("defocus", -90e-9))
    assert np.isclose(m.x, m.stage_gain * 200e-9)
    assert np.isclose(m.df, -90e-9)


def test_an_over_cap_taught_start_leaves_the_stage_alone():
    m = _OrderScope()
    _one_tilt(m, model=_flat_model(5e-6), feedforward_max_m=2e-6)

    assert [e for e in m.events if e[0] == "move"] == []
    assert m.x == 0.0


def test_start_at_taught_off_keeps_the_old_relative_feed_forward():
    m = _OrderScope()
    _one_tilt(m, model=_flat_model(200e-9), start_at_taught=False)

    assert [e for e in m.events if e[0] == "move"] == []
    assert m.x == 0.0


def test_start_at_taught_does_nothing_without_a_model():
    m = _OrderScope()
    _one_tilt(m, model=None, start_at_taught=True)
    assert [e for e in m.events if e[0] == "move"] == []


def test_on_ready_holds_once_before_the_first_frame_with_the_beam_blanked():
    m = _OrderScope()
    calls = {"n": 0}

    def ready() -> None:
        calls["n"] += 1
        m.events.append(("ready",))

    res = run_tracked_tilt_series(
        m, sample_id=SAMPLE, tilt_steps_rad=_plain_steps(3), model=None,
        dwell=1e-6, shape=(64, 64), autofocus=False, use_live_scan=False,
        settle_seconds=0.0, on_ready=ready,
    )

    assert calls["n"] == 1
    at = m.events.index(("ready",))
    assert m.events[at - 1] == ("blank",)
    assert m.events[at + 1] == ("unblank",)
    assert at < m.events.index(("acquire",))
    assert m.blanked is False
    assert len(res.acquisitions) == 3


def test_on_ready_puts_a_deliberately_blanked_beam_back():
    m = _OrderScope()
    m.blanked = True
    _one_tilt(m, on_ready=lambda: m.events.append(("ready",)))
    assert m.blanked is True


def test_on_ready_runs_after_the_taught_start():
    m = _OrderScope()
    _one_tilt(m, model=_flat_model(200e-9),
              on_ready=lambda: m.events.append(("ready",)))
    assert m.events.index(("move", 200e-9, 0.0)) < m.events.index(("ready",))


def test_without_on_ready_the_beam_is_never_touched():
    m = _OrderScope()
    _one_tilt(m)
    assert [e for e in m.events if e[0] in ("blank", "unblank")] == []


# --- taught defocus feed-forward -----------------------------------------


def _focus_model() -> RecenterModel:
    return RecenterModel(samples=[
        RecenterSample(alpha_rad=np.deg2rad(a), x_m=0.0, y_m=0.0, defocus_m=df)
        for a, df in ((-60, -100e-9), (-40, -60e-9), (-20, -20e-9))
    ])


def _three_tilts(m, **kwargs):
    params = dict(sample_id=SAMPLE, tilt_steps_rad=[0.0] + [np.deg2rad(10)] * 2,
                  dwell=1e-6, shape=(64, 64), autofocus=False,
                  use_live_scan=False, settle_seconds=0.0,
                  start_at_taught=False)
    params.update(kwargs)
    return run_tracked_tilt_series(m, **params)


def _af_centers(m, **kwargs):
    import nimbus.experiments.tomography.tracked_tilt_series as mod

    real = mod.autofocus_variance
    centers: list = []

    def spy(microscope, **kw):
        centers.append(kw.get("center_defocus"))
        return real(microscope, **kw)

    mod.autofocus_variance = spy
    try:
        res = _three_tilts(m, autofocus=True,
                           af_kwargs=dict(coarse_half_range=40e-9,
                                          coarse_step=20e-9, fine_step=None),
                           **kwargs)
    finally:
        mod.autofocus_variance = real
    return centers, res


def test_a_taught_series_sets_the_interpolated_defocus_at_every_tilt():
    """The taught anchors are sparse and the series is not: between them the
    focus is the straight line the teach pass drew."""
    m = _OrderScope()
    res = _three_tilts(m, model=_focus_model())

    assert [e[1] for e in m.events if e[0] == "defocus"] == pytest.approx(
        [-100e-9, -80e-9, -60e-9])
    assert [e[0] for e in m.events if e[0] in ("defocus", "acquire")] == [
        "defocus", "acquire"] * 3
    assert [a.defocus_m for a in res.acquisitions] == pytest.approx(
        [-100e-9, -80e-9, -60e-9])


def test_a_series_without_a_model_leaves_the_focus_alone():
    m = _OrderScope()
    res = _three_tilts(m, model=None)

    assert [e for e in m.events if e[0] == "defocus"] == []
    assert [a.defocus_m for a in res.acquisitions] == [None, None, None]


def test_a_model_taught_without_focus_leaves_the_focus_alone():
    """``record_focus`` off teaches positions only — the series must not
    invent a focus for them."""
    m = _OrderScope()
    res = _three_tilts(m, model=_flat_model(0.0))

    assert [e for e in m.events if e[0] == "defocus"] == []
    assert [a.defocus_m for a in res.acquisitions] == [None, None, None]


def test_autofocus_searches_from_the_taught_defocus():
    """The search is centred on the taught focus, not on wherever the lens
    drifted to — and the lens is put there before the first probe."""
    m = _OrderScope()
    m.df = 400e-9
    centers, _res = _af_centers(m, model=_focus_model())

    assert centers == pytest.approx([-100e-9, -80e-9, -60e-9])
    assert m.events[0] == ("defocus", -100e-9)


def test_autofocus_without_a_model_still_centres_on_the_running_focus():
    """No model, no change: the first search reads the lens (``None``) and
    every later one is centred on what the last search found."""
    m = _OrderScope()
    centers, res = _af_centers(m, model=None)

    assert centers[0] is None
    assert centers[1:] == pytest.approx(
        [a.defocus_m for a in res.acquisitions[:2]])


def test_absolute_targets_land_the_series_on_the_targets():
    m = _SynthScope()
    m.alpha = np.deg2rad(-13.7)
    targets = [float(np.deg2rad(a)) for a in (-60, -40, -20, 0)]
    res = run_tracked_tilt_series(
        m, sample_id=SAMPLE, tilt_targets_rad=targets, model=None,
        dwell=1e-6, shape=(64, 64), autofocus=False, use_live_scan=False,
        settle_seconds=0.0,
    )

    assert np.allclose([a.alpha_rad for a in res.acquisitions], targets)
    assert np.allclose(
        res.tilt_steps_rad,
        [targets[0] - np.deg2rad(-13.7)] + [np.deg2rad(20)] * 3,
    )


def test_a_schedule_given_both_ways_or_neither_is_refused_by_name():
    m = _SynthScope()
    with pytest.raises(ValueError) as both:
        run_tracked_tilt_series(
            m, sample_id=SAMPLE, tilt_steps_rad=[0.0], tilt_targets_rad=[0.0],
            shape=(32, 32), autofocus=False, use_live_scan=False,
        )
    with pytest.raises(ValueError) as neither:
        run_tracked_tilt_series(
            m, sample_id=SAMPLE, shape=(32, 32), autofocus=False,
            use_live_scan=False,
        )
    for exc in (both, neither):
        assert "tilt_steps_rad" in str(exc.value)
        assert "tilt_targets_rad" in str(exc.value)


# --- the unattended teach pass -------------------------------------------


class _RecordingScope(_SynthScope):
    def __init__(self):
        super().__init__()
        self.dwells: list[float] = []
        self.xy_moves: list[tuple[float, float]] = []

    def acquire_haadf(self, dwell, shape, offset=(0.0, 0.0), park_beam_at=None):
        self.dwells.append(float(dwell))
        return super().acquire_haadf(dwell, shape, offset, park_beam_at)

    def move_stage_by(self, dx=0.0, dy=0.0, dz=0.0, da=0.0, db=0.0, speed=None):
        if dx or dy:
            self.xy_moves.append((float(dx), float(dy)))
        return super().move_stage_by(dx=dx, dy=dy, dz=dz, da=da, db=db, speed=speed)


def _teach_alphas(*degrees: float) -> list[float]:
    return [np.deg2rad(d) for d in degrees]


def _centered_scope(cls=_SynthScope):
    m = cls()
    m.x = m.h * np.sin(m.alpha)
    m.y = 0.2 * m.h * np.sin(m.alpha)
    return m


def test_teach_pass_learns_the_synthetic_recentering_trajectory():
    """The point of the pass: the model it hands back predicts where the stage
    must sit at tilts it never visited."""
    m = _centered_scope()
    model, res = run_teach_pass(
        m, sample_id=SAMPLE,
        teach_alphas_rad=_teach_alphas(*range(-60, 61, 10)),
        dwell=1e-6, shape=(256, 256), settle_seconds=0.0, recenter_iters=4,
    )

    assert res.aborted is False
    assert len(model.samples) == 13
    assert all(a["correlated"] is True for a in res.anchors[1:])
    for deg in (-55, -35, -15, 5, 25, 45):
        a = np.deg2rad(deg)
        x, y = model.predict_xy(a)
        assert abs(x - m.h * np.sin(a)) < 20e-9
        assert abs(y - 0.2 * m.h * np.sin(a)) < 20e-9


def test_teach_pass_focuses_at_its_own_dwell_and_acquires_at_the_other():
    """The operator sets acquisition dwell and focusing dwell independently:
    autofocus burns a dozen frames per anchor and must not spend the long one."""
    m = _centered_scope(_RecordingScope)
    model, res = run_teach_pass(
        m, sample_id=SAMPLE, teach_alphas_rad=_teach_alphas(-60, -40),
        dwell=4e-6, shape=(64, 64), af_dwell=5e-7, settle_seconds=0.0,
        autofocus=True,
        autofocus_kwargs=dict(coarse_half_range=60e-9, coarse_step=30e-9,
                              fine_step=None),
    )

    assert 4e-6 in m.dwells and 5e-7 in m.dwells
    assert set(m.dwells) == {4e-6, 5e-7}
    assert all(s.defocus_m is not None for s in model.samples)
    assert all(a["defocus_m"] is not None for a in res.anchors)


def test_teach_pass_correlates_at_the_alignment_dwell():
    """Recentring frames use align_dwell, not the frame the operator keeps."""
    m = _centered_scope(_RecordingScope)
    run_teach_pass(
        m, sample_id=SAMPLE, teach_alphas_rad=_teach_alphas(-60, -40),
        dwell=4e-6, shape=(64, 64), align_dwell=5e-7, settle_seconds=0.0,
        autofocus=False,
    )

    assert set(m.dwells) == {4e-6, 5e-7}


def test_teach_pass_without_autofocus_records_the_focus_it_found():
    """Teach-time autofocus decides whether the pass *changes* the focus, not
    whether the model learns it: what the lens actually held at the anchor is
    what the series feeds forward."""
    m = _centered_scope(_RecordingScope)
    m.df = -123e-9
    model, res = run_teach_pass(
        m, sample_id=SAMPLE, teach_alphas_rad=_teach_alphas(-60, -40),
        dwell=1e-6, shape=(64, 64), settle_seconds=0.0, autofocus=False,
    )
    assert set(m.dwells) == {1e-6}
    assert all(s.defocus_m == -123e-9 for s in model.samples)
    assert all(a["defocus_m"] == -123e-9 for a in res.anchors)


def test_a_scope_without_focus_control_teaches_no_defocus():
    m = _NoFocusScope()
    assert not isinstance(m, FocusControl)
    model, res = run_teach_pass(
        m, sample_id=SAMPLE, teach_alphas_rad=_teach_alphas(-60, -40),
        dwell=1e-6, shape=(64, 64), settle_seconds=0.0, autofocus=False,
    )
    assert all(s.defocus_m is None for s in model.samples)
    assert all(a["defocus_m"] is None for a in res.anchors)


def test_the_first_anchor_needs_no_reference():
    """Nothing to correlate against at the first tilt: it settles, acquires and
    anchors where it stands."""
    m = _centered_scope(_RecordingScope)
    model, res = run_teach_pass(
        m, sample_id=SAMPLE, teach_alphas_rad=_teach_alphas(-60),
        dwell=1e-6, shape=(64, 64), settle_seconds=0.0,
    )
    assert len(model.samples) == 1
    assert res.anchors[0]["measured_shift_m"] is None
    assert res.anchors[0]["correlated"] is None
    assert m.xy_moves == []


def test_an_uncorrelatable_anchor_leaves_the_stage_alone_and_the_pass_running():
    """A shift beyond the gate means the frames do not overlap enough to trust
    the estimate, and driving on it is how a teach pass loses the feature."""
    m = _centered_scope(_RecordingScope)
    model, res = run_teach_pass(
        m, sample_id=SAMPLE, teach_alphas_rad=_teach_alphas(-60, -40, -20),
        dwell=1e-6, shape=(64, 64), settle_seconds=0.0,
        correlation_max_m=1e-12,
    )

    assert len(res.anchors) == len(model.samples) == 3
    assert [a["correlated"] for a in res.anchors] == [None, False, False]
    assert sum(1 for a in res.anchors if a["correlated"] is False) == 2
    assert all(a["measured_shift_m"] is not None for a in res.anchors[1:])
    assert m.xy_moves == []


def test_a_gate_tripped_on_a_later_iteration_still_reads_as_uncorrelated():
    """The warning and the flag have to agree. A first iteration that
    correlates and a second that has lost the feature is still a lost
    feature — counting it as correlated is how a bad anchor reaches the
    model unnoticed."""
    import nimbus.experiments.tomography.tracked_tilt_series as mod

    m = _centered_scope(_RecordingScope)
    real = mod.measure_actual_displacement
    calls = {"n": 0}

    def spy(microscope, *, reference, **kwargs):
        _dx, _dy, probe = real(microscope, reference=reference, **kwargs)
        calls["n"] += 1
        return (1e-6, 0.0, probe) if calls["n"] % 2 == 0 else (1e-12, 0.0, probe)

    mod.measure_actual_displacement = spy
    try:
        _model, res = run_teach_pass(
            m, sample_id=SAMPLE, teach_alphas_rad=_teach_alphas(-60, -40),
            dwell=1e-6, shape=(64, 64), settle_seconds=0.0,
            recenter_iters=2, correlation_max_m=10e-9,
        )
    finally:
        mod.measure_actual_displacement = real

    assert calls["n"] == 2
    assert res.anchors[1]["correlated"] is False
    assert sum(1 for a in res.anchors if a["correlated"] is False) == 1
    assert res.anchors[1]["measured_shift_m"] == [1e-12, 0.0]


def test_a_completed_teach_pass_tilts_back_to_its_first_anchor():
    m = _centered_scope(_RecordingScope)
    _model, res = run_teach_pass(
        m, sample_id=SAMPLE, teach_alphas_rad=_teach_alphas(-60, -40, -20),
        dwell=1e-6, shape=(64, 64), settle_seconds=0.0,
    )
    assert res.aborted is False
    assert np.isclose(m.alpha, res.anchors[0]["alpha_rad"])


def test_return_to_start_off_leaves_the_stage_at_the_last_anchor():
    m = _centered_scope(_RecordingScope)
    _model, res = run_teach_pass(
        m, sample_id=SAMPLE, teach_alphas_rad=_teach_alphas(-60, -40, -20),
        dwell=1e-6, shape=(64, 64), settle_seconds=0.0, return_to_start=False,
    )
    assert np.isclose(m.alpha, res.anchors[-1]["alpha_rad"])


def test_an_aborted_teach_pass_stays_where_it_stopped():
    """Coming home is a courtesy of a finished pass; an abort is a stop, and
    driving the stage after one is the last thing an operator wants."""
    m = _centered_scope(_RecordingScope)
    calls = {"n": 0}

    def stop() -> bool:
        calls["n"] += 1
        return calls["n"] > 2

    _model, res = run_teach_pass(
        m, sample_id=SAMPLE, teach_alphas_rad=_teach_alphas(-60, -40, -20, 0),
        dwell=1e-6, shape=(64, 64), settle_seconds=0.0, should_stop=stop,
    )
    assert res.aborted is True
    assert np.isclose(m.alpha, res.anchors[-1]["alpha_rad"])
    assert not np.isclose(m.alpha, res.anchors[0]["alpha_rad"])


def test_teach_pass_aborts_at_an_anchor_boundary_and_says_so_in_the_archive(tmp_path):
    m = _centered_scope()
    calls = {"n": 0}

    def stop() -> bool:
        calls["n"] += 1
        return calls["n"] > 2

    model, res = run_teach_pass(
        m, sample_id=SAMPLE, teach_alphas_rad=_teach_alphas(-60, -40, -20, 0, 20),
        dwell=1e-6, shape=(64, 64), settle_seconds=0.0, should_stop=stop,
        data_root=tmp_path,
    )

    assert res.aborted is True
    assert len(res.anchors) == len(model.samples) == 2
    assert calls["n"] == 3

    runs = list((tmp_path / SAMPLE).iterdir())
    assert len(runs) == 1
    manifest = json.loads((runs[0] / "run.json").read_text())
    assert manifest["experiment"] == "teach_pass"
    assert manifest["complete"] is False


def test_a_completed_teach_pass_archives_as_complete(tmp_path):
    m = _centered_scope()
    _model, res = run_teach_pass(
        m, sample_id=SAMPLE, teach_alphas_rad=_teach_alphas(-60, -40),
        dwell=1e-6, shape=(64, 64), settle_seconds=0.0, data_root=tmp_path,
    )
    assert res.aborted is False
    runs = list((tmp_path / SAMPLE).iterdir())
    manifest = json.loads((runs[0] / "run.json").read_text())
    assert manifest["complete"] is True


def test_on_anchor_reports_every_landed_anchor():
    m = _centered_scope()
    seen: list[tuple[int, int, float, float]] = []
    _model, res = run_teach_pass(
        m, sample_id=SAMPLE, teach_alphas_rad=_teach_alphas(-60, -40, -20),
        dwell=1e-6, shape=(64, 64), settle_seconds=0.0,
        on_anchor=lambda i, n, a, pos: seen.append((i, n, a, pos.x)),
    )
    assert [i for i, _, _, _ in seen] == [0, 1, 2]
    assert {n for _, n, _, _ in seen} == {3}
    assert [a for _, _, a, _ in seen] == [x["alpha_rad"] for x in res.anchors]
    assert [x for _, _, _, x in seen] == [a["stage_x_m"] for a in res.anchors]


def test_teach_pass_streams_each_anchor_to_the_live_view():
    from nimbus.workflows.live_view import LiveView

    class _SpyView(LiveView):
        def __init__(self):
            super().__init__()
            self.updates = 0

        def update(self, image, *, title=None, info=None):
            self.updates += 1

    m = _centered_scope()
    spy = _SpyView()
    _model, res = run_teach_pass(
        m, sample_id=SAMPLE, teach_alphas_rad=_teach_alphas(-60, -40, -20),
        dwell=1e-6, shape=(64, 64), settle_seconds=0.0, live=spy,
    )
    assert spy.updates == len(res.anchors) == 3


def test_teach_pass_writes_an_anchor_per_step_into_the_archive(tmp_path):
    m = _centered_scope()
    _model, res = run_teach_pass(
        m, sample_id=SAMPLE, teach_alphas_rad=_teach_alphas(-60, -50, -40),
        dwell=1e-6, shape=(64, 64), settle_seconds=0.0, data_root=tmp_path,
    )
    assert [a["anchor_index"] for a in res.anchors] == [0, 1, 2]
    assert all(a["correlated"] is True for a in res.anchors[1:])
    assert all(a["measured_shift_m"] is not None for a in res.anchors[1:])


# --- per-anchor operator review ------------------------------------------


class _BlankableScope(_RecordingScope):
    def __init__(self):
        super().__init__()
        self.blanked = False
        self.blank_calls: list[str] = []
        self.tick = 0

    def get_beam_blanked(self):
        self.blank_calls.append("get")
        return self.blanked

    def set_beam_blanked(self, blanked):
        self.blanked = bool(blanked)
        self.blank_calls.append("blank" if self.blanked else "unblank")
        return self.blanked

    def acquire_haadf(self, dwell, shape, offset=(0.0, 0.0), park_beam_at=None):
        self.tick += 1
        frame = super().acquire_haadf(dwell, shape, offset, park_beam_at)
        return HAADFFrame(image=frame.image + float(self.tick),
                          pixel_size_m=frame.pixel_size_m, unit=frame.unit)


class _NoFocusScope:
    """STEMImager + Tiltable only: the review has no focus to change."""

    def __init__(self):
        self.inner = _centered_scope(_BlankableScope)

    def get_stage_position(self):
        return self.inner.get_stage_position()

    def move_stage_by(self, dx=0.0, dy=0.0, dz=0.0, da=0.0, db=0.0, speed=None):
        return self.inner.move_stage_by(dx=dx, dy=dy, dz=dz, da=da, db=db, speed=speed)

    def acquire_haadf(self, dwell, shape, offset=(0.0, 0.0), park_beam_at=None):
        return self.inner.acquire_haadf(dwell, shape, offset, park_beam_at)


def _review_teach(m, review, **kwargs):
    params = dict(sample_id=SAMPLE, teach_alphas_rad=_teach_alphas(-60, -40),
                  dwell=1e-6, shape=(64, 64), settle_seconds=0.0, review=review)
    params.update(kwargs)
    return run_teach_pass(m, **params)


def test_a_review_that_accepts_every_anchor_changes_nothing_but_the_bookkeeping():
    m = _centered_scope(_BlankableScope)
    seen: list[tuple[int, int, int]] = []

    def review(ar):
        seen.append((ar.anchor_index, ar.n_anchors, ar.attempt))
        assert ar.focus_score > 0.0
        assert ar.defocus_m == m.df
        return ("accept",)

    model, res = _review_teach(m, review)

    assert [(0, 2, 1), (1, 2, 1)] == seen
    assert len(model.samples) == len(res.anchors) == 2
    assert res.aborted is False
    assert all(a["review_attempts"] == 1 for a in res.anchors)
    assert all(a["review_defocus_delta_m"] == 0.0 for a in res.anchors)
    assert m.blanked is False


def test_review_leaves_the_blanker_the_way_it_found_it():
    m = _centered_scope(_BlankableScope)
    m.blanked = True
    _model, _res = _review_teach(m, lambda ar: ("accept",),
                                 teach_alphas_rad=_teach_alphas(-60))
    assert m.blanked is True
    assert m.blank_calls == ["get", "blank", "blank"]


def test_review_blanks_while_looking_and_unblanks_only_to_reacquire():
    m = _centered_scope(_BlankableScope)

    def review(ar):
        return ("accept",) if ar.attempt == 2 else ("retake",)

    _model, _res = _review_teach(m, review, teach_alphas_rad=_teach_alphas(-60))
    assert m.blank_calls == ["get", "blank", "unblank", "blank", "unblank"]


def test_a_nudge_moves_the_focus_and_shows_the_operator_the_new_frame():
    m = _centered_scope(_BlankableScope)
    start_df = m.df
    attempts: list[tuple[int, float]] = []

    def review(ar):
        attempts.append((ar.attempt, ar.defocus_m))
        return ("accept",) if ar.attempt == 2 else ("nudge", 12e-9)

    _model, res = _review_teach(m, review, teach_alphas_rad=_teach_alphas(-60))

    assert [a for a, _ in attempts] == [1, 2]
    assert attempts[0][1] == start_df
    assert np.isclose(attempts[1][1], start_df + 12e-9)
    assert np.isclose(m.df, start_df + 12e-9)
    assert res.anchors[0]["review_attempts"] == 2
    assert np.isclose(res.anchors[0]["review_defocus_delta_m"], 12e-9)


def test_nudges_reach_the_model_with_teach_time_autofocus_off():
    """The operator's nudge is the taught focus. Without teach-time autofocus
    there is no running estimate to fold it into, so the anchor is recorded
    from the lens itself."""
    m = _centered_scope(_BlankableScope)
    m.df = -40e-9

    def review(ar):
        return ("accept",) if ar.attempt == 3 else ("nudge", -15e-9)

    model, res = _review_teach(m, review, teach_alphas_rad=_teach_alphas(-60, -40),
                               autofocus=False)

    assert np.isclose(m.df, -40e-9 - 4 * 15e-9)
    assert [s.defocus_m for s in model.samples] == pytest.approx(
        [-70e-9, -100e-9])
    assert [a["defocus_m"] for a in res.anchors] == pytest.approx(
        [-70e-9, -100e-9])


def test_a_nudge_on_a_scope_without_focus_control_names_what_is_missing():
    m = _NoFocusScope()
    assert not isinstance(m, FocusControl)
    with pytest.raises(ValueError, match="FocusControl"):
        _review_teach(m, lambda ar: ("nudge", 5e-9),
                      teach_alphas_rad=_teach_alphas(-60))


def test_an_unknown_decision_is_refused_by_name():
    m = _centered_scope(_BlankableScope)
    with pytest.raises(ValueError, match="polish"):
        _review_teach(m, lambda ar: ("polish",),
                      teach_alphas_rad=_teach_alphas(-60))


def test_a_refocus_runs_autofocus_even_when_the_pass_was_started_without_it():
    m = _centered_scope(_BlankableScope)
    m.df = -200e-9
    frames: list[float] = []

    def review(ar):
        frames.append(float(np.mean(ar.frame.image)))
        return ("accept",) if ar.attempt == 2 else ("refocus",)

    model, res = _review_teach(
        m, review, teach_alphas_rad=_teach_alphas(-60), autofocus=False,
        af_dwell=5e-7,
        autofocus_kwargs=dict(coarse_half_range=200e-9, coarse_step=40e-9,
                              fine_step=None),
    )

    assert len(frames) == 2 and frames[0] != frames[1]
    assert abs(m.df - TRUE_FOCUS) < 60e-9
    assert 5e-7 in m.dwells
    assert res.anchors[0]["review_attempts"] == 2
    assert model.samples[0].defocus_m is not None


def test_a_retake_buys_one_more_frame_at_the_anchor_dwell_and_no_focus_change():
    m = _centered_scope(_BlankableScope)
    start_df = m.df

    def review(ar):
        return ("accept",) if ar.attempt == 3 else ("retake",)

    _model, res = _review_teach(m, review, teach_alphas_rad=_teach_alphas(-60),
                                dwell=4e-6)

    assert m.dwells == [4e-6, 4e-6, 4e-6]
    assert m.df == start_df
    assert res.anchors[0]["review_attempts"] == 3
    assert res.anchors[0]["review_defocus_delta_m"] == 0.0


def test_an_aborting_review_stops_the_pass_without_recording_that_anchor(tmp_path):
    m = _centered_scope(_BlankableScope)

    def review(ar):
        return ("abort",) if ar.anchor_index == 1 else ("accept",)

    model, res = _review_teach(
        m, review, teach_alphas_rad=_teach_alphas(-60, -40, -20),
        data_root=tmp_path,
    )

    assert res.aborted is True
    assert [a["anchor_index"] for a in res.anchors] == [0]
    assert len(model.samples) == 1
    assert m.blanked is False

    runs = list((tmp_path / SAMPLE).iterdir())
    manifest = json.loads((runs[0] / "run.json").read_text())
    assert manifest["complete"] is False


def test_the_next_anchor_correlates_against_the_accepted_frame():
    """The frame the operator kept is the tracking reference; the rejected
    first attempt must not be what the next anchor aligns to."""
    m = _centered_scope(_BlankableScope)
    references: list[float] = []

    real_measure = None

    import nimbus.experiments.tomography.tracked_tilt_series as mod

    def spy(microscope, *, reference, **kwargs):
        references.append(float(np.mean(reference.image)))
        return real_measure(microscope, reference=reference, **kwargs)

    real_measure = mod.measure_actual_displacement
    mod.measure_actual_displacement = spy
    accepted: list[float] = []
    try:
        def review(ar):
            if ar.attempt == 2 or ar.anchor_index > 0:
                accepted.append(float(np.mean(ar.frame.image)))
                return ("accept",)
            return ("retake",)

        _model, _res = _review_teach(m, review,
                                     teach_alphas_rad=_teach_alphas(-60, -40))
    finally:
        mod.measure_actual_displacement = real_measure

    assert references and all(r == accepted[0] for r in references)


def test_a_review_that_interrupts_propagates_and_archives_the_partial_pass(tmp_path):
    m = _centered_scope(_BlankableScope)

    def review(ar):
        if ar.anchor_index == 1:
            raise KeyboardInterrupt
        return ("accept",)

    with pytest.raises(KeyboardInterrupt):
        _review_teach(m, review, teach_alphas_rad=_teach_alphas(-60, -40, -20),
                      data_root=tmp_path)

    assert m.blanked is False
    runs = list((tmp_path / SAMPLE).iterdir())
    manifest = json.loads((runs[0] / "run.json").read_text())
    assert manifest["complete"] is False
