"""The multi-ROI EDS map study: a two-pass state machine on the attend loop.

Setup pass: an ``roi_study`` centres the stage on each picked region at the
reference magnification and *waits* — the loop keeps acquiring, driving and
counting dose while the operator magnifies in and frames the region by hand;
``continue`` records the pose. Acquire pass: after the last confirm the loop
restores each pose unattended — mag out, move, mag in — and takes the maps.
Each region's map is archived as a run of its own, and only its run id is
kept afterwards.
"""

from __future__ import annotations

import functools
import json
from contextlib import contextmanager

import numpy as np
import pytest

from nimbus.companion.attend import probe_capabilities
from nimbus.companion.control import (
    ROI_MAG_MODE_UNIMPLEMENTED_REASON,
    STALE_AFTER,
    ControlPlane,
    validate_params,
)
from nimbus.microscopes.types import EDSSpectrum, HAADFFrame, StagePosition

ARCHIVE_SAMPLE = "fkf-au-20260823-01"

PEN = {"holder": "Cedric", "kind": "web", "reason": "aligning"}

POINTS = {"x_px": [20.0, 4.0, 12.0], "y_px": [4.0, 20.0, 8.0]}


@pytest.fixture()
def module(monkeypatch):
    import importlib

    attend_module = importlib.import_module("nimbus.companion.attend")
    monkeypatch.setattr(attend_module, "PAUSED_PERIOD", 0.01)
    return attend_module


class RoiScope:
    """A microscope that can image, map and remember where its stage is."""

    MAG_SERIES = (1000.0, 5000.0, 20000.0, 50000.0, 100000.0, 160000.0)

    def __init__(self, *, raises_on: str | None = None,
                 pixel_size_m: float = 1e-9) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.raises_on = raises_on
        self.pixel_size_m = pixel_size_m
        self.position = StagePosition(0.0, 0.0, 0.0, 0.0, 0.0)
        self.mag = 5000.0
        self.defocus = 1e-6

    def _record(self, name: str, **kw) -> None:
        self.calls.append((name, kw))
        if self.raises_on == name:
            raise RuntimeError("themis_server rejected the call")

    def acquire_haadf(self, dwell, shape, offset=(0.0, 0.0), park_beam_at=None):
        self._record("acquire_haadf", dwell=dwell, shape=shape, offset=offset)
        return HAADFFrame(
            image=np.zeros(shape, dtype=np.float32),
            pixel_size_m=self.pixel_size_m,
            unit="m",
        )

    def acquire_eds(self, beam_position, dwell, dispersion_index=None,
                    spot_size=None):
        self._record("acquire_eds", beam_position=beam_position, dwell=dwell)
        return EDSSpectrum(
            counts=np.arange(8, dtype=np.float32),
            dispersion_ev=10.0,
            offset_ev=-5.0,
        )

    def get_stage_position(self) -> StagePosition:
        return self.position

    def move_stage_by(self, dx=0.0, dy=0.0, dz=0.0, da=0.0, db=0.0, speed=None):
        self._record("move_stage_by", dx=dx, dy=dy, dz=dz)
        self.position = StagePosition(
            self.position.x + dx,
            self.position.y + dy,
            self.position.z + dz,
            self.position.alpha,
            self.position.beta,
        )
        return self.position

    def set_beam_blanked(self, blanked):
        self._record("set_beam_blanked", on=blanked)

    def get_stem_magnification(self):
        self._record("get_stem_magnification")
        return self.mag

    def set_stem_magnification(self, mag):
        self._record("set_stem_magnification", mag=mag)
        self.mag = min(self.MAG_SERIES, key=lambda m: abs(m - float(mag)))
        return self.mag

    def get_defocus(self):
        self._record("get_defocus")
        return self.defocus

    def change_defocus(self, df_m):
        self._record("change_defocus", df_m=df_m)
        self.defocus += float(df_m)
        return self.defocus


class _View:
    def __init__(self) -> None:
        self.dwell_us = None
        self.frames: list = []
        self.states: list[dict] = []
        self.provenance: list[tuple] = []
        self.origin = None
        self.client_ref = None

    def publish_frame(self, frame, *, title=None, info=None, origin=None,
                      client_ref=None) -> None:
        self.frames.append((frame, title))
        self.provenance.append((origin or self.origin,
                                client_ref or self.client_ref))

    def update(self, image, *, title=None, info=None, origin=None,
               client_ref=None) -> None:
        self.frames.append((image, title))
        self.provenance.append((origin or self.origin,
                                client_ref or self.client_ref))

    @contextmanager
    def publishing_as(self, origin, *, client_ref=None):
        previous = (self.origin, self.client_ref)
        self.origin, self.client_ref = origin, client_ref
        try:
            yield self
        finally:
            self.origin, self.client_ref = previous

    def publish_state(self, kind, **fields) -> None:
        self.states.append({"kind": kind, **fields})


class StubRelay:
    def __init__(self, batches: list[list[dict]] | None = None) -> None:
        self.batches = list(batches or [])
        self.results: list[tuple[str, str, str | None]] = []
        self.polls = 0

    def poll(self, wait: float = 0.0) -> list[dict]:
        self.polls += 1
        return self.batches.pop(0) if self.batches else []

    def report(self, cmd_id, status, ms=None, reason=None) -> None:
        self.results.append((cmd_id, status, reason))


def _free_address() -> str:
    from .portutils import reserved_port

    return f"tcp://127.0.0.1:{reserved_port()}"


def _cmd(n: int, kind: str, **params) -> dict:
    return {"id": f"cmd_{n}", "kind": kind, "params": params,
            "status": "executing"}


def _frame(pixel_size_m: float = 1e-9, rot90_k: int = 0) -> HAADFFrame:
    return HAADFFrame(
        image=np.zeros((32, 32), dtype=np.float32),
        pixel_size_m=pixel_size_m,
        unit="m",
        rot90_k=rot90_k,
    )


def _roi_states(view: _View) -> list[dict]:
    return [s for s in view.states if s["kind"] == "roi_study"]


def _statuses(view: _View) -> list[str]:
    return [s["status"] for s in _roi_states(view)]


def _runs(root, sample_id=ARCHIVE_SAMPLE):
    return sorted(p.name for p in (root / sample_id).iterdir())


def _zarr_arrays(group):
    for _name, array in group.arrays():
        yield array
    for _name, child in group.groups():
        yield from _zarr_arrays(child)


class _Session:
    """One attend loop's worth of state, commanded one row at a time."""

    def __init__(self, module, tmp_path, scope=None, sample_id=ARCHIVE_SAMPLE,
                 frame=None, calibration=None):
        self.module = module
        self.tmp_path = tmp_path
        self.scope = RoiScope() if scope is None else scope
        self.view = _View()
        self.link = StubRelay()
        self.state = module._LoopState(dwell=1e-6, shape=(32, 32))
        self.frame = _frame() if frame is None else frame
        self.sample_id = sample_id
        self.calibration = calibration
        self.n = 0

    def run(self, kind, pump=True, **params):
        self.n += 1
        self.module._run_one(
            self.scope, self.view, self.link,
            _cmd(self.n, kind, **params),
            dwell=1e-6, shape=(32, 32), offset=(0.0, 0.0),
            caps=probe_capabilities(self.scope), state=self.state,
            data_root=self.tmp_path, frame=self.frame,
            sample_id=self.sample_id, calibration=self.calibration,
        )
        if pump:
            self.drain()
        return self.link.results[-1]

    def pump(self):
        self.module._roi_study_pump(
            self.scope, self.view, offset=(0.0, 0.0),
            caps=probe_capabilities(self.scope), state=self.state,
            sample_id=self.sample_id, data_root=self.tmp_path,
        )

    def drain(self, limit: int = 60):
        for _ in range(limit):
            study = self.state.study
            if study is None or study["phase"] not in (
                "advancing", "acquiring", "confirming", "surveying"
            ):
                return
            self.pump()
        raise AssertionError("the study never came to rest")

    def calls(self, *names):
        return [n for n, _ in self.scope.calls if not names or n in names]

    def study_id(self):
        return None if self.state.study is None else self.state.study["id"]


# -- validation -------------------------------------------------------------


class TestRoiStudyParameters:
    def test_a_study_needs_matching_coordinate_lists(self):
        assert validate_params("roi_study", dict(POINTS)) is None
        assert validate_params("roi_study", {"y_px": [1.0]}) == "x_px is required"
        reason = validate_params("roi_study", {"x_px": [1.0, 2.0], "y_px": [1.0]})
        assert reason is not None and "same length" in reason
        reason = validate_params("roi_study", {"x_px": 1.0, "y_px": 2.0})
        assert reason is not None and "must be a list" in reason

    def test_an_empty_list_of_regions_is_refused(self):
        reason = validate_params("roi_study", {"x_px": [], "y_px": []})
        assert reason is not None and "at least one point" in reason

    def test_a_coordinate_must_be_a_finite_number(self):
        reason = validate_params(
            "roi_study", {"x_px": [1.0, float("nan")], "y_px": [1.0, 2.0]})
        assert reason is not None and "finite numbers" in reason

    def test_the_scan_shape_is_bounded_like_a_map(self):
        assert validate_params(
            "roi_study", dict(POINTS, scan_w=4, scan_h=256)) is None
        reason = validate_params("roi_study", dict(POINTS, scan_w=2))
        assert reason is not None and "scan_w must be between 4 and 256" in reason
        reason = validate_params("roi_study", dict(POINTS, scan_h=8.5))
        assert reason is not None and "scan_h must be an integer" in reason

    def test_the_dwell_is_bounded_like_a_map(self):
        assert validate_params(
            "roi_study", dict(POINTS, eds_dwell_s=60.0)) is None
        reason = validate_params("roi_study", dict(POINTS, eds_dwell_s=61.0))
        assert reason is not None and "eds_dwell_s must be between" in reason

    def test_the_per_region_overrides_are_bounded_the_same_way(self):
        assert validate_params("roi_study_continue", {}) is None
        assert validate_params(
            "roi_study_continue", {"scan_w": 16, "eds_dwell_s": 0.5}) is None
        reason = validate_params("roi_study_continue", {"scan_h": 1000})
        assert reason is not None and "scan_h must be between" in reason
        reason = validate_params("roi_study_continue", {"eds_dwell_s": 61.0})
        assert reason is not None and "eds_dwell_s must be between" in reason

    def test_a_skip_takes_only_the_index_it_saw(self):
        assert validate_params("roi_study_skip", {}) is None
        assert validate_params("roi_study_skip", {"i": 3}) is None
        assert validate_params("roi_study_continue", {"i": 1}) is None
        reason = validate_params("roi_study_skip", {"i": 0})
        assert reason == "i must be 1 or greater, got 0"
        reason = validate_params("roi_study_continue", {"i": 2.5})
        assert reason == "i must be an integer, got 2.5"
        reason = validate_params("roi_study_continue", {"i": float("nan")})
        assert reason is not None and "finite number" in reason

    def test_a_step_may_name_the_pass_it_was_pressed_in(self):
        for kind in ("roi_study_continue", "roi_study_skip"):
            assert validate_params(kind, {"pass": "setup"}) is None
            assert validate_params(kind, {"pass": "acquire", "i": 2}) is None
            reason = validate_params(kind, {"pass": "mapping"})
            assert reason == "pass must be one of setup, acquire, got 'mapping'"
            reason = validate_params(kind, {"pass": 1})
            assert reason == "pass must be one of setup, acquire, got 1"

    def test_the_control_plane_refuses_what_the_kernel_cannot_do(self):
        plane = ControlPlane(lambda message: None)
        plane.kernel_attached = True
        plane.claim(**PEN)
        plane.set_capabilities({"roi_study": False})
        status, body = plane.submit(
            "roi_study", dict(POINTS), 7, latest_frame_id=7,
            latest_frame_age=1.0)
        assert status == 409 and "roi_study" in body["reason"]

        plane.set_capabilities({"roi_study": True})
        assert plane.submit(
            "roi_study", dict(POINTS), 7, latest_frame_id=7,
            latest_frame_age=1.0)[0] == 200

    def test_continue_and_skip_survive_a_stale_view(self):
        plane = ControlPlane(lambda message: None)
        plane.kernel_attached = True
        plane.claim(**PEN)
        plane.set_capabilities({"roi_study": True})
        for kind in ("roi_study_continue", "roi_study_skip"):
            assert plane.submit(
                kind, {}, 7, latest_frame_id=7,
                latest_frame_age=STALE_AFTER + 1)[0] == 200
        status, body = plane.submit(
            "roi_study", dict(POINTS), 7, latest_frame_id=7,
            latest_frame_age=STALE_AFTER + 1)
        assert status == 409 and "stale frame" in body["reason"]

    def test_a_map_capable_stage_is_what_a_study_needs(self):
        class NoStage(RoiScope):
            move_stage_by = None

        assert probe_capabilities(RoiScope())["roi_study"] is True
        assert probe_capabilities(NoStage())["roi_study"] is False

    def test_a_client_that_cannot_work_the_magnification_gets_no_study(self):
        class NoMagRead(RoiScope):
            get_stem_magnification = None

        class NoMagSet(RoiScope):
            set_stem_magnification = None

        assert probe_capabilities(NoMagRead())["mag_read"] is False
        assert probe_capabilities(NoMagRead())["roi_study"] is False
        assert probe_capabilities(NoMagSet())["mag_read"] is True
        assert probe_capabilities(NoMagSet())["roi_study"] is False

    def test_a_study_is_refused_on_a_client_without_the_magnification(
        self, module, tmp_path
    ):
        class NoMagSet(RoiScope):
            set_stem_magnification = None

        session = _Session(module, tmp_path, scope=NoMagSet())
        _cmd_id, status, reason = session.run("roi_study", **POINTS)
        assert (status, reason) == (
            "rejected", module.ROI_STUDY_UNSUPPORTED_REASON)
        assert session.state.study is None

    def test_a_mapper_that_cannot_image_never_advertises_a_study(self):
        class BlindMapper(RoiScope):
            acquire_haadf = None

            def acquire_eds_map(self, *_args, **_kw):
                raise NotImplementedError

        scope = BlindMapper()
        assert probe_capabilities(scope)["eds_map"] is True
        assert probe_capabilities(scope)["roi_study"] is False

    def test_a_long_map_declares_its_setup_and_read_back(self, module):
        params = {"scan_w": 64, "scan_h": 64, "eds_dwell_s": 1.0}
        expected = module.EDS_MAP_SETUP_S + 64 * 64 * (
            1.0 + module.EDS_MAP_OVERHEAD_S_PER_PX)
        assert module._expected_seconds("eds_map", params) == expected
        assert module._expected_seconds("roi_study_continue", params) is None

    def test_a_declared_map_outlives_the_fifteen_minute_ceiling(self):
        from nimbus.companion.control import (
            BUSY_EXPECTED_SLACK,
            BUSY_GRACE_MARGIN,
            MAX_BUSY_GRACE,
            MAX_BUSY_GRACE_ESTIMATED,
        )

        plane = ControlPlane(lambda message: None)
        plane.note_kernel(now=0.0)
        expected = 40 * 60.0
        plane.set_busy(
            {"kind": "busy", "busy": True, "command": "roi_study_continue",
             "cmd_id": "cmd_1", "expected_s": expected},
            now=0.0,
        )
        leash = expected * BUSY_EXPECTED_SLACK + BUSY_GRACE_MARGIN
        assert leash > MAX_BUSY_GRACE
        plane.expire_kernel(15.0, now=MAX_BUSY_GRACE + 1.0)
        assert plane.kernel_attached
        plane.expire_kernel(15.0, now=leash + 1.0)
        assert not plane.kernel_attached
        assert leash < MAX_BUSY_GRACE_ESTIMATED


class TestRoiStudyRejections:
    def test_without_a_sample_id_no_region_is_visited(self, module, tmp_path):
        session = _Session(module, tmp_path, sample_id=None)
        cmd_id, status, reason = session.run("roi_study", **POINTS)
        assert (cmd_id, status) == ("cmd_1", "rejected")
        assert reason == module.EDS_NEEDS_SAMPLE_ID_REASON
        assert session.scope.calls == [] and session.state.study is None

    def test_without_a_frame_there_is_nothing_to_aim_at(self, module, tmp_path):
        session = _Session(module, tmp_path)
        session.frame = None
        _cmd_id, status, reason = session.run("roi_study", **POINTS)
        assert (status, reason) == ("rejected", module.NO_FRAME_REASON)
        assert session.state.study is None

    def test_a_second_study_is_refused_while_one_is_awaiting(
        self, module, tmp_path
    ):
        session = _Session(module, tmp_path)
        session.run("roi_study", **POINTS)
        _cmd_id, status, reason = session.run("roi_study", **POINTS)
        assert (status, reason) == ("rejected", module.ROI_STUDY_RUNNING_REASON)

    def test_continue_and_skip_need_a_study(self, module, tmp_path):
        session = _Session(module, tmp_path)
        for kind in ("roi_study_continue", "roi_study_skip"):
            _cmd_id, status, reason = session.run(kind)
            assert (status, reason) == ("rejected", module.NO_ROI_STUDY_REASON)

    def test_a_study_that_cannot_centre_is_held_for_the_abort(
        self, module, tmp_path
    ):
        session = _Session(module, tmp_path, scope=RoiScope(
            raises_on="move_stage_by"))
        _cmd_id, status, reason = session.run("roi_study", **POINTS)
        assert status == "error" and "themis_server rejected" in reason
        assert _statuses(session.view) == ["centering", "error"]
        assert session.state.study is not None
        assert session.state.study["phase"] == "stalled"
        assert session.state.study["centred"] is False

    def test_a_stalled_study_refuses_to_map_and_is_abortable(
        self, module, tmp_path
    ):
        session = _Session(module, tmp_path, scope=RoiScope(
            raises_on="move_stage_by"))
        session.run("roi_study", **POINTS)
        _cmd_id, status, reason = session.run("roi_study_continue")
        assert (status, reason) == (
            "rejected", module.ROI_STUDY_STALLED_REASON)
        assert "acquire_eds" not in [name for name, _ in session.scope.calls]
        assert session.state.study is not None

    def test_a_region_outside_the_frame_is_never_aimed_at(
        self, module, tmp_path
    ):
        session = _Session(module, tmp_path)
        _cmd_id, status, reason = session.run(
            "roi_study", x_px=[8.0, 1e12], y_px=[8.0, 4.0])
        assert status == "rejected"
        assert "outside the 32x32 frame" in reason and "roi 2" in reason
        assert session.state.study is None and session.scope.calls == []

    def test_a_negative_region_is_refused_the_same_way(self, module, tmp_path):
        session = _Session(module, tmp_path)
        _cmd_id, status, reason = session.run(
            "roi_study", x_px=[-1.0], y_px=[8.0])
        assert status == "rejected" and "outside" in reason
        assert session.state.study is None

    def test_a_centring_move_past_the_frame_limit_is_refused(
        self, module, tmp_path
    ):
        session = _Session(module, tmp_path)
        session.run("roi_study", **POINTS, scan_w=4, scan_h=4,
                    eds_dwell_s=0.001)
        session.scope.position = StagePosition(1e-3, 0.0, 0.0, 0.0, 0.0)
        moves_before = len(
            [n for n, _ in session.scope.calls if n == "move_stage_by"])
        session.run("roi_study_skip")

        assert session.state.study["phase"] == "stalled"
        error = _roi_states(session.view)[-1]
        assert error["status"] == "error" and "centring move is" in error["reason"]
        assert len(
            [n for n, _ in session.scope.calls if n == "move_stage_by"]
        ) == moves_before

    def test_an_abort_with_nothing_running_is_still_refused(
        self, module, tmp_path
    ):
        session = _Session(module, tmp_path)
        _cmd_id, status, reason = session.run("abort_workflow")
        assert (status, reason) == ("rejected", module.NO_WORKFLOW_REASON)


# -- the state machine ------------------------------------------------------


class TestRoiStudyWalk:
    @pytest.fixture(autouse=True)
    def _archive_stack(self):
        pytest.importorskip("zarr", reason="the working store needs zarr>=3")
        pytest.importorskip("h5py")

    def test_every_frame_the_study_publishes_is_a_workflow_frame(
        self, module, tmp_path
    ):
        """No click owns a study frame — the pump takes them between commands
        as well as inside one — so they carry ``origin: workflow`` and no ref.
        A browser waiting on its own acquire must not adopt one of these."""
        session = _Session(module, tmp_path)
        session.run("roi_study", **POINTS, scan_w=4, scan_h=4,
                    eds_dwell_s=0.001)
        session.run("roi_study_continue", scan_w=4, scan_h=4)

        assert session.view.provenance
        assert set(session.view.provenance) == {("workflow", None)}
        # The titles stay the operator-facing prose they always were.
        assert [title for _frame, title in session.view.frames][:2] == [
            "attend · roi 1/3", "attend · roi 1/3 confirmed"]

    def test_one_run_per_region_labelled_and_dropped(self, module, tmp_path):
        from nimbus.runs.storage import ARCHIVE_NAME, MANIFEST_NAME

        session = _Session(module, tmp_path)
        started = session.run(
            "roi_study", **POINTS, scan_w=4, scan_h=4, eds_dwell_s=0.001,
            note="grain boundaries")
        assert started[1] == "done"
        assert _statuses(session.view) == ["centering", "awaiting"]
        study_id = session.study_id()
        awaiting = _roi_states(session.view)[-1]
        assert awaiting == {
            "kind": "roi_study", "study": study_id, "status": "awaiting",
            "i": 1, "n": 3, "scan_w": 4, "scan_h": 4, "eds_dwell_s": 0.001,
            "x_px": 20.0, "y_px": 4.0, "pass": "setup",
            "ask": "magnify_in", "mag_mode": "ask_every",
            "mag_modes": ["ask_every", "ask_once"], "reference_mag": 5000.0,
            "mag": None, "mag_restores": True,
        }
        assert session.state.live is True
        assert all(s["study"] == study_id for s in _roi_states(session.view))

        first = session.run("roi_study_continue", scan_w=5, scan_h=6)
        assert first[1] == "done"
        assert _statuses(session.view)[2:] == [
            "confirmed", "centering", "awaiting"]
        confirmed = _roi_states(session.view)[2]
        assert (confirmed["i"], confirmed["n"]) == (1, 3)
        assert confirmed["mag"] == 5000.0
        assert _roi_states(session.view)[-1]["i"] == 2
        assert _roi_states(session.view)[-1]["scan_w"] == 4
        assert not [s for s in session.view.states if s["kind"] == "eds_map"]
        assert not (tmp_path / ARCHIVE_SAMPLE).exists()

        second = session.run("roi_study_continue")
        assert second[1] == "done"
        skipped = session.run("roi_study_skip")
        assert skipped[1] == "done"
        assert _statuses(session.view)[-7:] == [
            "restoring", "mapping", "mapped",
            "restoring", "mapping", "mapped", "done"]
        mapping = _roi_states(session.view)[-6]
        mapped = _roi_states(session.view)[-5]
        assert mapping["run_id"] == mapped["run_id"]
        assert (mapping["i"], mapping["n"]) == (1, 3)
        assert session.state.study is None

        # The overrides reach the acquisition, and only for this region.
        eds_map_states = [
            s for s in session.view.states if s["kind"] == "eds_map"]
        assert (eds_map_states[0]["scan_w"], eds_map_states[0]["scan_h"]) == (5, 6)

        done = _roi_states(session.view)[-1]
        run_ids = done["run_ids"]
        assert done["n"] == 3 and done["skipped"] == 1
        assert run_ids[2] is None
        assert run_ids[0] != run_ids[1] and None not in run_ids[:2]
        assert all(s["study"] == study_id for s in _roi_states(session.view))

        # Two map runs plus the study manifest, each its own directory.
        runs = _runs(tmp_path)
        assert len(runs) == 3
        assert set(run_ids[:2]) < set(runs)

        notes = {}
        for name in runs:
            manifest = json.loads(
                (tmp_path / ARCHIVE_SAMPLE / name / MANIFEST_NAME).read_text())
            notes[name] = (manifest["experiment"], manifest["note"])
            assert (tmp_path / ARCHIVE_SAMPLE / name / ARCHIVE_NAME).is_file()
        assert notes[run_ids[0]] == ("eds_map", "grain boundaries roi_01/03")
        assert notes[run_ids[1]] == ("eds_map", "grain boundaries roi_02/03")
        study = [name for name in runs if name not in run_ids[:2]][0]
        assert notes[study] == ("roi_study", "grain boundaries")

    def test_the_label_stands_alone_without_a_study_note(self, module, tmp_path):
        from nimbus.runs.storage import MANIFEST_NAME

        session = _Session(module, tmp_path)
        session.run("roi_study", x_px=[8.0], y_px=[8.0], scan_w=4, scan_h=4,
                    eds_dwell_s=0.001)
        session.run("roi_study_continue")
        done = _roi_states(session.view)[-1]
        run_id = done["run_ids"][0]
        manifest = json.loads(
            (tmp_path / ARCHIVE_SAMPLE / run_id / MANIFEST_NAME).read_text())
        assert manifest["note"] == "roi_01/01"

    def test_the_study_manifest_records_where_it_aimed(self, module, tmp_path):
        import zarr

        session = _Session(module, tmp_path)
        session.run("roi_study", **POINTS, scan_w=4, scan_h=4,
                    eds_dwell_s=0.001)
        targets = list(session.state.study["targets"])
        assert targets[0] == (pytest.approx(4e-9), pytest.approx(-1.2e-8))
        session.run("roi_study_skip")
        session.run("roi_study_skip")
        session.run("roi_study_skip")

        done = _roi_states(session.view)[-1]
        assert done["run_ids"] == [None, None, None] and done["skipped"] == 3
        study = _runs(tmp_path)[0]
        store = zarr.open_group(
            str(tmp_path / ARCHIVE_SAMPLE / study / "store.zarr"), mode="r")
        events = sorted(
            name for name in store["entry/measurement"].group_keys()
            if name.startswith("event_")
        )
        assert len(events) == 4

        records = [
            dict(store[f"entry/measurement/{name}/nimbus_point"].attrs)
            for name in events[1:]
        ]
        assert [r["_field_roi_index"] for r in records] == [1, 2, 3]
        assert [r["_field_x_px"] for r in records] == POINTS["x_px"]
        assert [r["_field_y_px"] for r in records] == POINTS["y_px"]
        assert [r["_field_skipped"] for r in records] == [1, 1, 1]
        assert [r["_field_run_id"] for r in records] == ["", "", ""]
        assert [r["_field_stage_target_x_m"] for r in records] == [
            pytest.approx(t[0]) for t in targets
        ]
        assert [r["_field_stage_target_y_m"] for r in records] == [
            pytest.approx(t[1]) for t in targets
        ]

    def test_the_stage_lands_on_every_region_in_turn(self, module, tmp_path):
        session = _Session(module, tmp_path)
        session.run("roi_study", **POINTS, scan_w=4, scan_h=4,
                    eds_dwell_s=0.001)
        targets = list(session.state.study["targets"])
        assert session.scope.position.x == pytest.approx(targets[0][0])
        assert session.scope.position.y == pytest.approx(targets[0][1])

        session.run("roi_study_skip")
        assert session.scope.position.x == pytest.approx(targets[1][0])
        assert session.scope.position.y == pytest.approx(targets[1][1])

        # A stage nudged by the operator is still driven to the absolute
        # target of the next region.
        session.scope.move_stage_by(dx=4e-8, dy=-4e-8)
        session.run("roi_study_skip")
        assert session.scope.position.x == pytest.approx(targets[2][0])
        assert session.scope.position.y == pytest.approx(targets[2][1])

    def test_an_abort_between_regions_still_archives_the_study(
        self, module, tmp_path
    ):
        from nimbus.runs.storage import MANIFEST_NAME

        session = _Session(module, tmp_path)
        session.run("roi_study", **POINTS, scan_w=4, scan_h=4,
                    eds_dwell_s=0.001)
        session.run("roi_study_continue")
        _cmd_id, status, reason = session.run("abort_workflow")

        assert status == "done" and "aborted at roi 2/3" in reason
        aborted = _roi_states(session.view)[-1]
        assert aborted["status"] == "aborted" and aborted["i"] == 2
        assert session.state.study is None

        runs = _runs(tmp_path)
        assert len(runs) == 1
        experiments = {
            json.loads(
                (tmp_path / ARCHIVE_SAMPLE / name / MANIFEST_NAME).read_text()
            )["experiment"]
            for name in runs
        }
        assert experiments == {"roi_study"}

    def test_an_abort_during_the_automatic_pass_lands_between_steps(
        self, module, tmp_path
    ):
        from nimbus.runs.storage import MANIFEST_NAME

        session = _Session(module, tmp_path)
        session.run("roi_study", x_px=[8.0, 16.0], y_px=[8.0, 16.0],
                    scan_w=4, scan_h=4, eds_dwell_s=0.001)
        session.run("roi_study_continue")
        session.run("roi_study_continue", pump=False)
        session.pump()
        session.pump()
        assert session.state.study["phase"] == "acquiring"
        assert _statuses(session.view)[-1] == "restoring"
        maps_before = session.calls("acquire_eds")

        _cmd_id, status, reason = session.run("abort_workflow", pump=False)
        assert status == "done" and "aborted at roi 1/2" in reason
        assert session.state.study is None
        assert session.calls("acquire_eds") == maps_before
        assert _statuses(session.view)[-1] == "aborted"

        runs = _runs(tmp_path)
        assert len(runs) == 1
        manifest = json.loads(
            (tmp_path / ARCHIVE_SAMPLE / runs[0] / MANIFEST_NAME).read_text())
        assert manifest["experiment"] == "roi_study"

    def test_a_failed_map_stalls_the_automatic_pass_and_a_skip_resumes_it(
        self, module, tmp_path
    ):
        session = _Session(module, tmp_path)
        session.run("roi_study", x_px=[8.0, 16.0], y_px=[8.0, 16.0],
                    scan_w=4, scan_h=4, eds_dwell_s=0.001)
        session.run("roi_study_continue")
        session.scope.raises_on = "acquire_eds"
        session.run("roi_study_continue")

        assert session.state.study is not None
        assert session.state.study["phase"] == "stalled_acquire"
        assert session.state.study["i"] == 0
        error = _roi_states(session.view)[-1]
        assert error["status"] == "error" and error["i"] == 1
        assert "themis_server rejected" in error["reason"]
        assert session.state.study["run_ids"] == [None, None]

        _cmd_id, status, reason = session.run("roi_study_continue", pump=False)
        assert (status, reason) == (
            "rejected", module.ROI_STUDY_ACQUIRING_REASON)

        session.scope.raises_on = None
        _cmd_id, status, _reason = session.run("roi_study_skip", i=1)
        assert status == "done"
        assert session.state.study is None
        done = _roi_states(session.view)[-1]
        assert done["status"] == "done"
        assert done["skipped"] == 1 and done["run_ids"][0] is None
        assert done["run_ids"][1] is not None

    def test_a_stalled_automatic_pass_can_be_aborted(self, module, tmp_path):
        from nimbus.runs.storage import MANIFEST_NAME

        session = _Session(module, tmp_path, scope=RoiScope(
            raises_on="acquire_eds"))
        session.run("roi_study", x_px=[8.0], y_px=[8.0], scan_w=4, scan_h=4,
                    eds_dwell_s=0.001)
        session.run("roi_study_continue")
        assert session.state.study["phase"] == "stalled_acquire"

        _cmd_id, status, reason = session.run("abort_workflow")
        assert status == "done" and "aborted at roi 1/1" in reason
        assert session.state.study is None
        experiments = [
            json.loads(
                (tmp_path / ARCHIVE_SAMPLE / name / MANIFEST_NAME).read_text()
            )["experiment"]
            for name in _runs(tmp_path)
        ]
        assert "roi_study" in experiments

    def test_a_failed_centring_stalls_the_study_without_losing_it(
        self, module, tmp_path
    ):
        session = _Session(module, tmp_path)
        session.run("roi_study", **POINTS, scan_w=4, scan_h=4,
                    eds_dwell_s=0.001)
        session.scope.raises_on = "move_stage_by"
        _cmd_id, status, _reason = session.run("roi_study_skip")

        assert status == "done"
        assert _statuses(session.view)[-2:] == ["centering", "error"]
        assert _roi_states(session.view)[-1]["i"] == 2
        assert session.state.study is not None
        assert session.state.study["i"] == 1
        assert session.state.study["phase"] == "stalled"
        assert session.state.study["centred"] is False

    def test_a_stalled_region_can_be_skipped_past(self, module, tmp_path):
        import zarr

        session = _Session(module, tmp_path)
        session.run("roi_study", **POINTS, scan_w=4, scan_h=4,
                    eds_dwell_s=0.001)
        session.scope.raises_on = "move_stage_by"
        session.run("roi_study_skip", i=1)
        assert session.state.study["phase"] == "stalled"
        assert session.state.study["i"] == 1

        session.scope.raises_on = None
        _cmd_id, status, _reason = session.run("roi_study_skip", i=2)
        assert status == "done"
        assert session.state.study["phase"] == "awaiting"
        assert session.state.study["i"] == 2
        assert session.state.study["skipped"] == [True, True, False]
        assert _statuses(session.view)[-1] == "awaiting"
        assert _roi_states(session.view)[-1]["i"] == 3

        session.run("roi_study_skip", i=3)
        assert session.state.study is None
        done = _roi_states(session.view)[-1]
        assert done["status"] == "done" and done["skipped"] == 3

        study = _runs(tmp_path)[0]
        store = zarr.open_group(
            str(tmp_path / ARCHIVE_SAMPLE / study / "store.zarr"), mode="r")
        events = sorted(
            name for name in store["entry/measurement"].group_keys()
            if name.startswith("event_")
        )
        records = [
            dict(store[f"entry/measurement/{name}/nimbus_point"].attrs)
            for name in events[1:]
        ]
        assert [r["_field_skipped"] for r in records] == [1, 1, 1]
        assert [r["_field_roi_index"] for r in records] == [1, 2, 3]

    def test_a_skip_from_a_stall_still_checks_the_index_it_saw(
        self, module, tmp_path
    ):
        session = _Session(module, tmp_path)
        session.run("roi_study", **POINTS, scan_w=4, scan_h=4,
                    eds_dwell_s=0.001)
        session.scope.raises_on = "move_stage_by"
        session.run("roi_study_skip", i=1)

        _cmd_id, status, reason = session.run("roi_study_skip", i=1)
        assert status == "rejected"
        assert reason == "study is on roi_02, not roi_01 — look, then act"
        assert session.state.study["skipped"] == [True, False, False]

    def test_a_continue_after_a_failed_centring_is_refused(
        self, module, tmp_path
    ):
        session = _Session(module, tmp_path)
        session.run("roi_study", **POINTS, scan_w=4, scan_h=4,
                    eds_dwell_s=0.001)
        session.scope.raises_on = "move_stage_by"
        session.run("roi_study_skip")
        session.scope.raises_on = None

        _cmd_id, status, reason = session.run("roi_study_continue")
        assert (status, reason) == (
            "rejected", module.ROI_STUDY_STALLED_REASON)
        assert "acquire_eds" not in [n for n, _ in session.scope.calls]

    def test_a_haadf_failure_after_the_move_never_reaches_awaiting(
        self, module, tmp_path
    ):
        session = _Session(module, tmp_path, scope=RoiScope(
            raises_on="acquire_haadf"))
        _cmd_id, status, reason = session.run("roi_study", **POINTS)

        assert status == "error" and "themis_server rejected" in reason
        assert _statuses(session.view) == ["centering", "error"]
        assert session.state.study["centred"] is False
        assert [n for n, _ in session.scope.calls].count("move_stage_by") == 1

    def test_a_second_continue_cannot_map_the_next_region(
        self, module, tmp_path
    ):
        session = _Session(module, tmp_path)
        session.run("roi_study", **POINTS, scan_w=4, scan_h=4,
                    eds_dwell_s=0.001)
        first = session.run("roi_study_continue", pump=False)
        assert first[1] == "done"

        _cmd_id, status, reason = session.run("roi_study_continue", pump=False)
        assert (status, reason) == (
            "rejected", module.ROI_STUDY_STEP_BUSY_REASON)
        assert session.state.study["run_ids"][1] is None

    def test_a_second_skip_cannot_skip_two_regions(self, module, tmp_path):
        session = _Session(module, tmp_path)
        session.run("roi_study", **POINTS, scan_w=4, scan_h=4,
                    eds_dwell_s=0.001)
        assert session.run("roi_study_skip", pump=False)[1] == "done"

        _cmd_id, status, reason = session.run("roi_study_skip", pump=False)
        assert (status, reason) == (
            "rejected", module.ROI_STUDY_STEP_BUSY_REASON)
        assert session.state.study["skipped"] == [True, False, False]

    def test_the_index_the_operator_saw_must_match_the_study(
        self, module, tmp_path
    ):
        session = _Session(module, tmp_path)
        session.run("roi_study", **POINTS, scan_w=4, scan_h=4,
                    eds_dwell_s=0.001)
        session.run("roi_study_skip", i=1)

        _cmd_id, status, reason = session.run("roi_study_continue", i=1)
        assert status == "rejected"
        assert reason == "study is on roi_02, not roi_01 — look, then act"
        assert session.run("roi_study_continue", i=2)[1] == "done"

    def test_an_abort_queued_behind_a_map_wins_the_next_move(
        self, module, tmp_path
    ):
        session = _Session(module, tmp_path)
        session.run("roi_study", **POINTS, scan_w=4, scan_h=4,
                    eds_dwell_s=0.001)
        moves = [n for n, _ in session.scope.calls].count("move_stage_by")
        session.run("roi_study_continue", pump=False)
        _cmd_id, status, reason = session.run("abort_workflow", pump=False)

        assert status == "done" and "aborted at roi 1/3" in reason
        assert session.state.study is None
        assert [n for n, _ in session.scope.calls].count("move_stage_by") == moves
        assert _statuses(session.view)[-1] == "aborted"

    def test_a_manifest_that_will_not_archive_holds_the_study(
        self, module, tmp_path, monkeypatch
    ):
        from nimbus.experiments import roi_study as roi_study_module

        def explode(*_args, **_kw):
            raise OSError("no space left on device")

        session = _Session(module, tmp_path)
        session.run("roi_study", x_px=[8.0], y_px=[8.0], scan_w=4, scan_h=4,
                    eds_dwell_s=0.001)
        monkeypatch.setattr(roi_study_module, "archive_roi_study", explode)
        _cmd_id, status, reason = session.run("roi_study_skip")

        assert status == "done"
        assert session.state.study is not None
        assert session.state.study["phase"] == "finalizing"
        assert _statuses(session.view)[-1] == "error"
        assert "no space left" in _roi_states(session.view)[-1]["reason"]
        assert "done" not in _statuses(session.view)

        monkeypatch.undo()
        _cmd_id, status, reason = session.run("abort_workflow")
        assert status == "done" and "study archived as run" in reason
        assert session.state.study is None
        assert _statuses(session.view)[-1] == "done"

    def test_a_failed_map_leaves_the_beam_blanked(self, module, tmp_path):
        session = _Session(module, tmp_path, scope=RoiScope(
            raises_on="acquire_eds"))
        session.run("roi_study", x_px=[8.0], y_px=[8.0], scan_w=4, scan_h=4,
                    eds_dwell_s=0.001)
        blanks_before = [
            kw["on"] for n, kw in session.scope.calls
            if n == "set_beam_blanked"
        ]
        session.run("roi_study_continue")

        blanks = [
            kw["on"] for n, kw in session.scope.calls
            if n == "set_beam_blanked"
        ][len(blanks_before):]
        assert blanks[-1] is True
        assert session.state.live is False
        assert session.state.blanked is True
        assert _statuses(session.view)[-1] == "error"

    def test_each_region_records_the_shape_it_was_actually_mapped_at(
        self, module, tmp_path
    ):
        import zarr

        session = _Session(module, tmp_path)
        session.run("roi_study", x_px=[8.0, 16.0], y_px=[8.0, 16.0],
                    scan_w=4, scan_h=4, eds_dwell_s=0.001)
        session.run("roi_study_continue", scan_w=5, scan_h=6, eds_dwell_s=0.002)
        session.run("roi_study_skip")

        done = _roi_states(session.view)[-1]
        study = [
            name for name in _runs(tmp_path)
            if name not in done["run_ids"]
        ][0]
        store = zarr.open_group(
            str(tmp_path / ARCHIVE_SAMPLE / study / "store.zarr"), mode="r")
        events = sorted(
            name for name in store["entry/measurement"].group_keys()
            if name.startswith("event_")
        )
        records = [
            dict(store[f"entry/measurement/{name}/nimbus_point"].attrs)
            for name in events[1:]
        ]
        assert [r["_field_scan_w"] for r in records] == [5, 4]
        assert [r["_field_scan_h"] for r in records] == [6, 4]
        assert [r["_field_eds_dwell_s"] for r in records] == [
            pytest.approx(0.002), pytest.approx(0.001)]
        assert [r["_field_frame_rows"] for r in records] == [32, 32]
        assert [r["_field_frame_cols"] for r in records] == [32, 32]


    def test_the_setup_pass_mags_out_before_each_centring(
        self, module, tmp_path
    ):
        session = _Session(module, tmp_path)
        session.run("roi_study", **POINTS, scan_w=4, scan_h=4,
                    eds_dwell_s=0.001)
        assert session.calls(
            "set_stem_magnification", "move_stage_by") == ["move_stage_by"]

        session.scope.set_stem_magnification(50000.0)
        mark = len(session.scope.calls)
        session.run("roi_study_continue")

        names = [n for n, _ in session.scope.calls[mark:]]
        assert names.index("set_stem_magnification") < names.index(
            "move_stage_by")
        assert [
            kw["mag"] for n, kw in session.scope.calls[mark:]
            if n == "set_stem_magnification"
        ] == [5000.0]
        assert session.scope.mag == 5000.0

    def test_a_confirm_records_the_magnification_the_scope_landed_on(
        self, module, tmp_path
    ):
        session = _Session(module, tmp_path)
        session.run("roi_study", x_px=[8.0, 16.0], y_px=[8.0, 16.0],
                    scan_w=4, scan_h=4, eds_dwell_s=0.001)
        session.scope.set_stem_magnification(52000.0)
        assert session.scope.mag == 50000.0
        position = session.scope.position

        _cmd_id, status, reason = session.run("roi_study_continue",
                                              pump=False)
        assert status == "done" and "50 kx" in reason
        confirmed = _roi_states(session.view)[-1]
        assert confirmed["status"] == "confirmed"
        assert (confirmed["i"], confirmed["n"], confirmed["mag"]) == (
            1, 2, 50000.0)

        pose = session.state.study["poses"][0]
        assert pose["mag"] == 50000.0
        assert (pose["x"], pose["y"]) == (position.x, position.y)
        assert pose["defocus"] == pytest.approx(1e-6)

    def test_the_automatic_pass_restores_mag_out_position_and_mag_in(
        self, module, tmp_path
    ):
        session = _Session(module, tmp_path)
        session.run("roi_study", x_px=[8.0], y_px=[8.0], scan_w=4, scan_h=4,
                    eds_dwell_s=0.001)
        session.scope.set_stem_magnification(50000.0)
        session.run("roi_study_continue", pump=False)
        pose = dict(session.state.study["poses"][0])
        session.scope.position = StagePosition(
            pose["x"] + 3e-8, pose["y"] - 3e-8, 0.0, 0.0, 0.0)
        session.scope.defocus = 2e-6

        session.pump()
        assert session.state.study["phase"] == "acquiring"
        mark = len(session.scope.calls)
        session.pump()

        step = session.scope.calls[mark:]
        names = [n for n, _ in step]
        mags = [kw["mag"] for n, kw in step if n == "set_stem_magnification"]
        assert mags == [5000.0, 50000.0]
        assert (
            names.index("set_stem_magnification")
            < names.index("move_stage_by")
            < len(names) - 1 - names[::-1].index("set_stem_magnification")
        )
        assert _statuses(session.view)[-1] == "restoring"
        assert session.scope.mag == 50000.0
        assert session.scope.position.x == pytest.approx(pose["x"])
        assert session.scope.position.y == pytest.approx(pose["y"])
        assert session.scope.defocus == pytest.approx(1e-6)
        assert "acquire_eds" not in names

        session.drain()
        assert _statuses(session.view)[-3:] == ["mapping", "mapped", "done"]

    def test_the_automatic_map_declares_its_own_busy_hold(
        self, module, tmp_path
    ):
        session = _Session(module, tmp_path)
        session.run("roi_study", x_px=[8.0], y_px=[8.0], scan_w=4, scan_h=6,
                    eds_dwell_s=0.001)
        session.run("roi_study_continue")

        busy = [s for s in session.view.states if s["kind"] == "busy"]
        declared = [s for s in busy if s["busy"]]
        assert len(declared) == 1
        assert declared[0]["command"] == "roi_study_map"
        assert declared[0]["expected_s"] == module._expected_seconds(
            "eds_map", {"scan_w": 4, "scan_h": 6, "eds_dwell_s": 0.001})
        assert busy[-1]["busy"] is False

    def test_the_manifest_records_the_pose_each_region_was_confirmed_at(
        self, module, tmp_path
    ):
        import zarr

        session = _Session(module, tmp_path)
        session.run("roi_study", x_px=[8.0, 16.0], y_px=[8.0, 16.0],
                    scan_w=4, scan_h=4, eds_dwell_s=0.001)
        session.scope.set_stem_magnification(50000.0)
        session.run("roi_study_continue")
        confirmed = dict(session.state.study["poses"][0])
        reference_mag = session.state.study["reference_mag"]
        session.run("roi_study_skip")

        done = _roi_states(session.view)[-1]
        study = [
            name for name in _runs(tmp_path) if name not in done["run_ids"]
        ][0]
        store = zarr.open_group(
            str(tmp_path / ARCHIVE_SAMPLE / study / "store.zarr"), mode="r")
        events = sorted(
            name for name in store["entry/measurement"].group_keys()
            if name.startswith("event_")
        )
        records = [
            dict(store[f"entry/measurement/{name}/nimbus_point"].attrs)
            for name in events[1:]
        ]
        assert [r["_field_confirmed"] for r in records] == [1, 0]
        assert [r["_field_confirmed_mag"] for r in records] == [50000.0, 0.0]
        assert records[0]["_field_stage_confirmed_x_m"] == pytest.approx(
            confirmed["x"])
        assert records[0]["_field_stage_confirmed_y_m"] == pytest.approx(
            confirmed["y"])
        assert [r["_field_defocus_read"] for r in records] == [1, 0]
        assert records[0]["_field_confirmed_defocus_m"] == pytest.approx(1e-6)
        assert reference_mag == 5000.0

    def test_the_manifest_carries_the_study_wide_settings(
        self, module, tmp_path
    ):
        import zarr

        session = _Session(module, tmp_path)
        session.run("roi_study", x_px=[8.0, 16.0], y_px=[8.0, 16.0],
                    scan_w=5, scan_h=6, eds_dwell_s=0.002)
        session.run("roi_study_skip")
        session.run("roi_study_skip")

        study = _runs(tmp_path)[0]
        store = zarr.open_group(
            str(tmp_path / ARCHIVE_SAMPLE / study / "store.zarr"), mode="r")
        events = sorted(
            name for name in store["entry/measurement"].group_keys()
            if name.startswith("event_")
        )
        record = dict(
            store[f"entry/measurement/{events[0]}/nimbus_point"].attrs)
        assert record["_field_n_rois"] == 2
        assert record["_field_default_scan_h"] == 6
        assert record["_field_default_scan_w"] == 5
        assert record["_field_default_eds_dwell_s"] == pytest.approx(0.002)
        assert record["_field_reference_mag_read"] == 1
        assert record["_field_reference_mag"] == 5000.0
        assert record["_field_aborted"] == 0
        assert len(events) == 3


class TestRoiStudyPassBoundary:
    @pytest.fixture(autouse=True)
    def _archive_stack(self):
        pytest.importorskip("zarr", reason="the working store needs zarr>=3")
        pytest.importorskip("h5py")

    def _one_confirmed_region(self, module, tmp_path, scope=None):
        session = _Session(module, tmp_path, scope=scope)
        session.run("roi_study", x_px=[8.0], y_px=[8.0], scan_w=4, scan_h=4,
                    eds_dwell_s=0.001)
        session.run("roi_study_continue", pump=False)
        return session

    def test_a_blanker_that_refuses_never_enters_the_acquire_pass(
        self, module, tmp_path
    ):
        session = self._one_confirmed_region(module, tmp_path)
        session.scope.raises_on = "set_beam_blanked"
        mark = len(session.scope.calls)
        session.pump()

        assert session.calls()[mark:] == ["set_beam_blanked"]
        assert session.state.study["phase"] == "stalled_acquire"
        assert session.state.study["pass"] == "acquire"
        error = _roi_states(session.view)[-1]
        assert (error["status"], error["pass"], error["i"]) == (
            "error", "acquire", 1)
        assert "restoring" not in _statuses(session.view)

        session.pump()
        assert session.calls()[mark:] == ["set_beam_blanked"]

    def test_every_restore_closes_the_blanker_first(self, module, tmp_path):
        session = self._one_confirmed_region(module, tmp_path)
        session.pump()
        assert session.state.study["phase"] == "acquiring"
        mark = len(session.scope.calls)
        session.pump()

        names = session.calls()[mark:]
        assert names[0] == "set_beam_blanked"
        assert names.index("set_beam_blanked") < names.index(
            "set_stem_magnification")
        assert names.index("set_beam_blanked") < names.index("move_stage_by")
        assert session.state.blanked is True

    def test_a_blanker_that_refuses_mid_pass_stops_before_the_stage(
        self, module, tmp_path
    ):
        session = self._one_confirmed_region(module, tmp_path)
        session.pump()
        session.scope.raises_on = "set_beam_blanked"
        mark = len(session.scope.calls)
        session.pump()

        assert session.calls()[mark:] == ["set_beam_blanked"]
        assert session.state.study["phase"] == "stalled_acquire"
        assert _statuses(session.view)[-2:] == ["restoring", "error"]
        assert _roi_states(session.view)[-1]["pass"] == "acquire"

    def test_a_late_setup_skip_cannot_drop_an_acquiring_region(
        self, module, tmp_path
    ):
        session = self._one_confirmed_region(module, tmp_path)
        session.pump()
        session.scope.raises_on = "move_stage_by"
        session.pump()
        assert session.state.study["phase"] == "stalled_acquire"

        _cmd_id, status, reason = session.run(
            "roi_study_skip", pump=False, **{"i": 1, "pass": "setup"})
        assert status == "rejected"
        assert "setup-pass command" in reason
        assert "taking its maps unattended" in reason
        assert session.state.study["skipped"] == [False]

        _cmd_id, status, _reason = session.run(
            "roi_study_skip", pump=False, **{"i": 1, "pass": "acquire"})
        assert status == "done"
        assert session.state.study["skipped"] == [True]

    def test_an_acquire_step_pressed_against_the_setup_pass_is_refused(
        self, module, tmp_path
    ):
        session = _Session(module, tmp_path)
        session.run("roi_study", **POINTS, scan_w=4, scan_h=4,
                    eds_dwell_s=0.001)

        _cmd_id, status, reason = session.run(
            "roi_study_continue", pump=False, **{"pass": "acquire"})
        assert status == "rejected"
        assert "still centring regions" in reason
        assert session.state.study["poses"] == [None, None, None]
        assert session.run(
            "roi_study_continue", pump=False, **{"pass": "setup"})[1] == "done"

    def test_every_message_names_the_pass_it_was_published_in(
        self, module, tmp_path
    ):
        session = _Session(module, tmp_path)
        session.run("roi_study", x_px=[8.0, 16.0], y_px=[8.0, 16.0],
                    scan_w=4, scan_h=4, eds_dwell_s=0.001)
        session.run("roi_study_continue")
        session.run("roi_study_continue")

        walk = [(s["status"], s["pass"]) for s in _roi_states(session.view)]
        assert walk == [
            ("centering", "setup"), ("awaiting", "setup"),
            ("confirmed", "setup"),
            ("centering", "setup"), ("awaiting", "setup"),
            ("confirmed", "setup"),
            ("restoring", "acquire"), ("mapping", "acquire"),
            ("mapped", "acquire"),
            ("restoring", "acquire"), ("mapping", "acquire"),
            ("mapped", "acquire"),
            ("done", "acquire"),
        ]

    def test_an_abort_in_the_setup_pass_says_so(self, module, tmp_path):
        session = _Session(module, tmp_path)
        session.run("roi_study", **POINTS, scan_w=4, scan_h=4,
                    eds_dwell_s=0.001)
        session.run("abort_workflow", pump=False)

        aborted = _roi_states(session.view)[-1]
        assert (aborted["status"], aborted["pass"]) == ("aborted", "setup")


class TestRoiStudyRestoreReadback:
    @pytest.fixture(autouse=True)
    def _archive_stack(self):
        pytest.importorskip("zarr", reason="the working store needs zarr>=3")
        pytest.importorskip("h5py")

    def _drifting_scope(self):
        class DriftingMag(RoiScope):
            def set_stem_magnification(self, mag):
                self._record("set_stem_magnification", mag=mag)
                self.mag = float(mag) * 0.995
                return self.mag

        return DriftingMag()

    def test_the_landed_magnification_never_overwrites_the_confirmed_one(
        self, module, tmp_path
    ):
        session = _Session(module, tmp_path, scope=self._drifting_scope())
        session.run("roi_study", x_px=[8.0], y_px=[8.0], scan_w=4, scan_h=4,
                    eds_dwell_s=0.001)
        session.scope.mag = 100000.0
        session.run("roi_study_continue", pump=False)
        assert _roi_states(session.view)[-1]["mag"] == 100000.0
        session.pump()
        session.pump()

        study = session.state.study
        assert study["poses"][0]["mag"] == 100000.0
        assert study["effective"][0]["restored_mag"] == pytest.approx(99500.0)
        assert [
            kw["mag"] for n, kw in session.scope.calls
            if n == "set_stem_magnification"
        ][-1] == 100000.0

    def test_a_second_restore_targets_the_confirmed_magnification_again(
        self, module, tmp_path
    ):
        session = _Session(module, tmp_path, scope=self._drifting_scope())
        session.run("roi_study", x_px=[8.0], y_px=[8.0], scan_w=4, scan_h=4,
                    eds_dwell_s=0.001)
        session.scope.mag = 100000.0
        session.run("roi_study_continue", pump=False)
        study = session.state.study
        mark = len(session.scope.calls)
        module._roi_restore_pose(
            session.scope, study, 0,
            caps=probe_capabilities(session.scope), state=session.state,
        )
        module._roi_restore_pose(
            session.scope, study, 0,
            caps=probe_capabilities(session.scope), state=session.state,
        )

        assert [
            kw["mag"] for n, kw in session.scope.calls[mark:]
            if n == "set_stem_magnification"
        ] == [5000.0, 100000.0, 5000.0, 100000.0]
        assert study["poses"][0]["mag"] == 100000.0
        assert study["effective"][0]["restored_mag"] == pytest.approx(99500.0)

    def test_the_manifest_keeps_the_confirmed_and_the_landed_side_by_side(
        self, module, tmp_path
    ):
        import zarr

        session = _Session(module, tmp_path, scope=self._drifting_scope())
        session.run("roi_study", x_px=[8.0], y_px=[8.0], scan_w=4, scan_h=4,
                    eds_dwell_s=0.001)
        session.scope.mag = 100000.0
        session.run("roi_study_continue")

        done = _roi_states(session.view)[-1]
        study = [
            name for name in _runs(tmp_path) if name not in done["run_ids"]
        ][0]
        store = zarr.open_group(
            str(tmp_path / ARCHIVE_SAMPLE / study / "store.zarr"), mode="r")
        events = sorted(
            name for name in store["entry/measurement"].group_keys()
            if name.startswith("event_")
        )
        record = dict(
            store[f"entry/measurement/{events[1]}/nimbus_point"].attrs)
        assert record["_field_confirmed_mag"] == 100000.0
        assert record["_field_restored"] == 1
        assert record["_field_restored_mag"] == pytest.approx(99500.0)

    def test_a_region_that_was_never_restored_records_a_zero(
        self, module, tmp_path
    ):
        import zarr

        session = _Session(module, tmp_path)
        session.run("roi_study", x_px=[8.0], y_px=[8.0], scan_w=4, scan_h=4,
                    eds_dwell_s=0.001)
        session.run("roi_study_skip")

        study = _runs(tmp_path)[0]
        store = zarr.open_group(
            str(tmp_path / ARCHIVE_SAMPLE / study / "store.zarr"), mode="r")
        events = sorted(
            name for name in store["entry/measurement"].group_keys()
            if name.startswith("event_")
        )
        record = dict(
            store[f"entry/measurement/{events[1]}/nimbus_point"].attrs)
        assert record["_field_restored"] == 0
        assert record["_field_restored_mag"] == 0.0


class TestRoiStudyAgainstTheDoseBudget:
    @pytest.fixture(autouse=True)
    def _archive_stack(self):
        pytest.importorskip("zarr", reason="the working store needs zarr>=3")
        pytest.importorskip("h5py")
        pytest.importorskip("zmq", reason="the publisher needs pyzmq")

    def test_a_budget_that_runs_out_mid_study_aborts_and_archives_it(
        self, module, tmp_path
    ):
        scope = RoiScope()
        link = StubRelay([[_cmd(1, "roi_study", **POINTS, scan_w=4, scan_h=4,
                                eds_dwell_s=0.001)]])
        module.attend(
            scope, address=_free_address(), relay=link, shape=(32, 32),
            dwell=1e-6, max_seconds=0.4, poll_wait=0.0, publish_stage=False,
            sample_id=ARCHIVE_SAMPLE, data_root=tmp_path,
        )

        assert [r[1] for r in link.results] == ["done"]
        runs = _runs(tmp_path)
        assert len(runs) == 1

        from nimbus.runs.storage import MANIFEST_NAME

        manifest = json.loads(
            (tmp_path / ARCHIVE_SAMPLE / runs[0] / MANIFEST_NAME).read_text())
        assert manifest["experiment"] == "roi_study"


# -- beam-shift fine alignment ----------------------------------------------

ALIGN_PIXEL_M = 1e-7

ALIGN_FEATURES = ((0.30, 0.35), (0.65, 0.70), (0.45, 0.78), (0.75, 0.30))

ALIGN_BEAM_MATRIX = np.array([[0.9, -0.15], [0.2, 1.1]], dtype=float)

ALIGN_BEAM_STEP = 5e-7


class ShiftingScope(RoiScope):
    def __init__(self, *, hysteresis_m=(0.0, 0.0)) -> None:
        super().__init__(pixel_size_m=ALIGN_PIXEL_M)
        self.beam = {"X": 0.0, "Y": 0.0}
        self.drift = [0.0, 0.0]
        self.hysteresis_m = tuple(float(v) for v in hysteresis_m)

    def field_m(self) -> tuple[float, float]:
        moved = ALIGN_BEAM_MATRIX @ np.array(
            [self.beam["X"], self.beam["Y"]], dtype=float)
        return (
            float(self.position.x) + float(moved[0]) + self.drift[0],
            float(self.position.y) + float(moved[1]) + self.drift[1],
        )

    def render(self, shape=(32, 32)):
        rows, cols = (int(n) for n in shape)
        field_x, field_y = self.field_m()
        grid_r, grid_c = np.ogrid[:rows, :cols]
        image = np.zeros((rows, cols), dtype=np.float64)
        for frow, fcol in ALIGN_FEATURES:
            row = frow * rows - field_y / ALIGN_PIXEL_M
            col = fcol * cols - field_x / ALIGN_PIXEL_M
            d_row = (grid_r - row + rows / 2.0) % rows - rows / 2.0
            d_col = (grid_c - col + cols / 2.0) % cols - cols / 2.0
            image += np.exp(-((d_row ** 2 + d_col ** 2) / (2.0 * 2.0 ** 2)))
        return HAADFFrame(
            image=image.astype(np.float32),
            pixel_size_m=ALIGN_PIXEL_M,
            unit="m",
        )

    def acquire_haadf(self, dwell, shape, offset=(0.0, 0.0), park_beam_at=None):
        self._record("acquire_haadf", dwell=dwell, shape=shape, offset=offset)
        return self.render(shape)

    def move_stage_by(self, dx=0.0, dy=0.0, dz=0.0, da=0.0, db=0.0, speed=None):
        position = super().move_stage_by(
            dx=dx, dy=dy, dz=dz, da=da, db=db, speed=speed)
        self.drift[0] += self.hysteresis_m[0]
        self.drift[1] += self.hysteresis_m[1]
        return position

    def get_beam_shift(self) -> dict[str, float]:
        self._record("get_beam_shift")
        return dict(self.beam)

    def set_beam_shift(self, x, y) -> dict[str, float]:
        self._record("set_beam_shift", x=x, y=y)
        self.beam = {"X": float(x), "Y": float(y)}
        return dict(self.beam)

    def add_beam_shift(self, dx, dy) -> dict[str, float]:
        self._record("add_beam_shift", dx=dx, dy=dy)
        self.beam["X"] += float(dx)
        self.beam["Y"] += float(dy)
        return dict(self.beam)


@functools.lru_cache(maxsize=1)
def _measured_calibration():
    from nimbus.workflows.beam_shift import calibrate_beam_shift

    return calibrate_beam_shift(
        ShiftingScope(),
        dwell=1e-6,
        shape=(32, 32),
        x_step=ALIGN_BEAM_STEP,
        y_step=ALIGN_BEAM_STEP,
    )


def _wrong_calibration():
    import dataclasses

    calibration = _measured_calibration()
    matrix = np.asarray(calibration.matrix_m_per_unit)[::-1, :].copy()
    return dataclasses.replace(
        calibration,
        matrix_m_per_unit=matrix,
        inv_unit_per_m=np.linalg.inv(matrix),
    )


def _measured_m(module, reference, target) -> tuple[float, float]:
    return module._roi_measure_shift_m(reference, target)


class TestRoiStudyFineCentring:
    @pytest.fixture(autouse=True)
    def _needs_skimage(self):
        pytest.importorskip("skimage", reason="the alignment needs skimage")

    def _session(self, module, tmp_path, *, hysteresis_m, calibrated=True):
        scope = ShiftingScope(hysteresis_m=hysteresis_m)
        return _Session(
            module, tmp_path, scope=scope, frame=scope.render(),
            calibration=_measured_calibration() if calibrated else None,
        )

    def test_the_mock_field_moves_the_way_the_stage_alignment_expects(self):
        from nimbus.workflows.stage_alignment import align_to_reference

        scope = ShiftingScope()
        reference = scope.render()
        scope.move_stage_by(dx=5e-7, dy=-3e-7)
        result = align_to_reference(
            scope, reference=reference, dwell=1e-6, shape=(32, 32),
            tolerance_m=ALIGN_PIXEL_M / 10.0, max_corrections=2,
        )

        assert np.hypot(*result.residual_shift_m) < ALIGN_PIXEL_M / 10.0
        assert scope.position.x == pytest.approx(0.0, abs=ALIGN_PIXEL_M / 10.0)
        assert scope.position.y == pytest.approx(0.0, abs=ALIGN_PIXEL_M / 10.0)

    def test_the_beam_shift_finishes_what_the_stage_started(
        self, module, tmp_path
    ):
        session = self._session(module, tmp_path, hysteresis_m=(3e-7, -3e-7))
        session.run("roi_study", x_px=[18.0], y_px=[14.0], scan_w=4, scan_h=4,
                    eds_dwell_s=0.001, pump=False)

        assert _statuses(session.view)[-1] == "awaiting"
        assert session.calls("add_beam_shift")
        wanted = module._roi_requested_offset_m(session.state.study, 0)
        measured = session.scope.field_m()
        assert measured[0] == pytest.approx(wanted[0], abs=ALIGN_PIXEL_M)
        assert measured[1] == pytest.approx(wanted[1], abs=ALIGN_PIXEL_M)

    def test_the_awaiting_frame_is_the_corrected_one(self, module, tmp_path):
        session = self._session(module, tmp_path, hysteresis_m=(3e-7, -3e-7))
        session.run("roi_study", x_px=[18.0], y_px=[14.0], scan_w=4, scan_h=4,
                    eds_dwell_s=0.001, pump=False)

        published = session.view.frames[-1][0]
        wanted = module._roi_requested_offset_m(session.state.study, 0)
        measured = _measured_m(module, session.frame, published)
        assert measured[0] == pytest.approx(wanted[0], abs=ALIGN_PIXEL_M)
        assert measured[1] == pytest.approx(wanted[1], abs=ALIGN_PIXEL_M)
        assert published is session.state.frame

    def test_without_a_calibration_the_stage_is_all_there_is(
        self, module, tmp_path
    ):
        session = self._session(
            module, tmp_path, hysteresis_m=(3e-7, -3e-7), calibrated=False)
        session.run("roi_study", x_px=[18.0], y_px=[14.0], scan_w=4, scan_h=4,
                    eds_dwell_s=0.001, pump=False)

        assert _statuses(session.view)[-1] == "awaiting"
        assert session.calls("add_beam_shift") == []
        assert session.scope.field_m()[0] == pytest.approx(
            module._roi_requested_offset_m(session.state.study, 0)[0] + 3e-7)

    def test_a_residual_past_the_guard_leaves_the_operator_to_it(
        self, module, tmp_path
    ):
        session = self._session(module, tmp_path, hysteresis_m=(6e-7, 0.0))
        session.run("roi_study", x_px=[18.0], y_px=[14.0], scan_w=4, scan_h=4,
                    eds_dwell_s=0.001, pump=False)

        assert _statuses(session.view)[-1] == "awaiting"
        assert session.calls("add_beam_shift") == []

    def test_a_correction_that_grows_the_residual_leaves_the_setup_alone(
        self, module, tmp_path, caplog
    ):
        scope = ShiftingScope(hysteresis_m=(3e-7, 0.0))
        session = _Session(
            module, tmp_path, scope=scope, frame=scope.render(),
            calibration=_wrong_calibration(),
        )
        with caplog.at_level("WARNING"):
            session.run("roi_study", x_px=[18.0], y_px=[14.0], scan_w=4,
                        scan_h=4, eds_dwell_s=0.001, pump=False)

        assert _statuses(session.view)[-1] == "awaiting"
        assert len(session.calls("add_beam_shift")) == 1
        assert "300 nm to 424 nm" in caplog.text

    def test_a_survey_of_another_shape_is_not_correlated_against(
        self, module, tmp_path
    ):
        scope = ShiftingScope(hysteresis_m=(3e-7, 0.0))
        session = _Session(
            module, tmp_path, scope=scope, frame=scope.render((64, 64)),
            calibration=_measured_calibration(),
        )
        session.run("roi_study", x_px=[40.0], y_px=[8.0], scan_w=4, scan_h=4,
                    eds_dwell_s=0.001, pump=False)

        assert _statuses(session.view)[-1] == "awaiting"
        assert session.calls("add_beam_shift") == []


class TestRoiStudyConfirmedView:
    @pytest.fixture(autouse=True)
    def _needs_skimage(self):
        pytest.importorskip("skimage", reason="the alignment needs skimage")

    def test_a_confirm_keeps_the_beam_shift_and_the_framed_view(
        self, module, tmp_path
    ):
        scope = ShiftingScope()
        session = _Session(module, tmp_path, scope=scope, frame=scope.render(),
                           calibration=_measured_calibration())
        session.run("roi_study", x_px=[18.0], y_px=[14.0], scan_w=4, scan_h=4,
                    eds_dwell_s=0.001, pump=False)
        scope.set_beam_shift(2e-7, -1e-7)
        session.run("roi_study_continue", pump=False)

        pose = session.state.study["poses"][0]
        assert pose["beam_shift"] == (
            pytest.approx(2e-7), pytest.approx(-1e-7))
        assert pose["shape"] == (32, 32)
        assert pose["dwell"] == pytest.approx(1e-6)
        reference = pose["reference"]
        assert reference.image.shape == (32, 32)
        assert _measured_m(module, reference, scope.render()) == (
            pytest.approx(0.0, abs=ALIGN_PIXEL_M / 10),
            pytest.approx(0.0, abs=ALIGN_PIXEL_M / 10),
        )
        assert session.view.frames[-1][0] is reference
        assert session.state.frame is reference

    def test_a_frame_that_will_not_come_leaves_the_region_awaiting(
        self, module, tmp_path
    ):
        session = _Session(module, tmp_path)
        session.run("roi_study", x_px=[8.0], y_px=[8.0], scan_w=4, scan_h=4,
                    eds_dwell_s=0.001, pump=False)
        session.scope.raises_on = "acquire_haadf"

        _cmd_id, status, reason = session.run("roi_study_continue", pump=False)
        assert status == "error" and "themis_server rejected" in reason
        assert session.state.study["poses"][0] is None
        assert _statuses(session.view)[-1] == "awaiting"
        assert session.state.study["phase"] == "awaiting"

    def test_the_reference_images_never_leave_the_study(self, module, tmp_path):
        pytest.importorskip("zarr", reason="the working store needs zarr>=3")
        pytest.importorskip("h5py")

        import dataclasses

        import zarr

        scope = ShiftingScope()
        session = _Session(module, tmp_path, scope=scope, frame=scope.render(),
                           calibration=_measured_calibration())
        session.run("roi_study", x_px=[18.0], y_px=[14.0], scan_w=4, scan_h=4,
                    eds_dwell_s=0.001, pump=False)
        session.run("roi_study_continue", pump=False)

        records = module._roi_records(session.state.study)
        assert not [
            getattr(record, field.name)
            for record in records
            for field in dataclasses.fields(record)
            if isinstance(getattr(record, field.name), HAADFFrame)
        ]
        reference = np.asarray(
            session.state.study["poses"][0]["reference"].image).copy()
        session.drain()
        assert session.state.study is None

        done = _roi_states(session.view)[-1]
        manifest = [
            name for name in _runs(tmp_path) if name not in done["run_ids"]
        ][0]
        store = zarr.open_group(
            str(tmp_path / ARCHIVE_SAMPLE / manifest / "store.zarr"),
            mode="r")
        same_shape = 0
        for array in _zarr_arrays(store):
            values = np.asarray(array[...])
            if values.shape != reference.shape:
                continue
            same_shape += 1
            assert not np.array_equal(values, reference)
        assert same_shape


class TestRoiStudyRestoreAlignment:
    @pytest.fixture(autouse=True)
    def _archive_stack(self):
        pytest.importorskip("zarr", reason="the working store needs zarr>=3")
        pytest.importorskip("h5py")
        pytest.importorskip("skimage", reason="the alignment needs skimage")

    def _confirmed(self, module, tmp_path, *, hysteresis_m, calibrated=True):
        scope = ShiftingScope()
        session = _Session(
            module, tmp_path, scope=scope, frame=scope.render(),
            calibration=_measured_calibration() if calibrated else None,
        )
        session.run("roi_study", x_px=[18.0], y_px=[14.0], scan_w=4, scan_h=4,
                    eds_dwell_s=0.001, pump=False)
        session.run("roi_study_continue", pump=False)
        scope.hysteresis_m = tuple(float(v) for v in hysteresis_m)
        return session

    def test_the_restore_replays_the_beam_shift_and_nulls_the_hysteresis(
        self, module, tmp_path
    ):
        session = self._confirmed(module, tmp_path, hysteresis_m=(3e-7, -3e-7))
        confirmed = session.state.study["poses"][0]["beam_shift"]
        session.scope.set_beam_shift(9e-7, 9e-7)
        session.pump()
        session.pump()

        effective = session.state.study["effective"][0]
        before = np.hypot(*effective["residual_before_m"])
        after = np.hypot(*effective["residual_after_m"])
        assert before == pytest.approx(np.hypot(3e-7, 3e-7), rel=0.05)
        assert after < before
        assert after < module.ROI_BEAM_SHIFT_WARN_M
        assert after < module.ROI_ALIGN_TOL_PX * ALIGN_PIXEL_M
        assert effective["aligned"] is True
        assert effective["align_status"] == "converged"
        assert effective["align_iters"] == 1
        assert effective["align_frames"] == 2
        assert session.scope.beam["X"] != confirmed[0]

        session.drain()
        assert _statuses(session.view)[-3:] == ["mapping", "mapped", "done"]

    def test_a_landing_that_is_already_right_costs_one_measurement(
        self, module, tmp_path
    ):
        session = self._confirmed(module, tmp_path, hysteresis_m=(0.0, 0.0))
        session.pump()
        session.pump()

        effective = session.state.study["effective"][0]
        assert effective["align_iters"] == 0
        assert effective["align_frames"] == 1
        assert effective["align_status"] == "converged"
        assert effective["residual_before_m"] == effective["residual_after_m"]
        assert np.hypot(*effective["residual_after_m"]) < ALIGN_PIXEL_M

    def test_a_residual_past_the_guard_parks_the_study_instead_of_mapping(
        self, module, tmp_path
    ):
        session = self._confirmed(module, tmp_path, hysteresis_m=(6e-7, 0.0))
        session.pump()
        session.pump()

        study = session.state.study
        assert study["phase"] == "stalled_acquire"
        assert study["run_ids"] == [None]
        assert "acquire_eds" not in session.calls()
        error = _roi_states(session.view)[-1]
        assert error["status"] == "error" and error["pass"] == "acquire"
        assert "confirmed at" in error["reason"] and "nm" in error["reason"]
        assert not error["reason"].startswith("_Roi")
        assert np.hypot(*study["effective"][0]["residual_before_m"]) > 5e-7

    def test_a_field_beyond_half_the_frame_is_never_mapped(
        self, module, tmp_path, monkeypatch
    ):
        session = _Session(module, tmp_path,
                           calibration=_measured_calibration())
        session.run("roi_study", x_px=[8.0], y_px=[8.0], scan_w=4, scan_h=4,
                    eds_dwell_s=0.001, pump=False)
        session.run("roi_study_continue", pump=False)
        monkeypatch.setattr(
            module, "_roi_measure_shift_m", lambda *_a, **_kw: (2e-8, 0.0))
        session.pump()
        session.pump()

        assert session.state.study["phase"] == "stalled_acquire"
        assert "acquire_eds" not in session.calls()
        reason = _roi_states(session.view)[-1]["reason"]
        assert "20 nm" in reason

    def test_without_a_calibration_the_restore_is_what_it_always_was(
        self, module, tmp_path
    ):
        session = self._confirmed(
            module, tmp_path, hysteresis_m=(3e-7, 0.0), calibrated=False)
        session.pump()
        mark = len(session.scope.calls)
        session.pump()

        step = [n for n, _ in session.scope.calls[mark:]]
        assert "set_beam_shift" in step
        effective = session.state.study["effective"][0]
        assert effective["aligned"] is False
        assert effective["align_status"] == "skipped"
        assert effective.get("align_frames") is None
        session.drain()
        assert _statuses(session.view)[-1] == "done"

    def test_a_pose_without_a_reference_image_maps_as_before(
        self, module, tmp_path
    ):
        session = self._confirmed(module, tmp_path, hysteresis_m=(3e-7, 0.0))
        session.state.study["poses"][0]["reference"] = None
        session.pump()
        session.pump()

        effective = session.state.study["effective"][0]
        assert effective["aligned"] is False
        assert effective["align_status"] == "skipped"
        session.drain()
        assert _statuses(session.view)[-1] == "done"

    def test_the_manifest_carries_the_shift_and_both_residuals(
        self, module, tmp_path
    ):
        import zarr

        session = self._confirmed(module, tmp_path, hysteresis_m=(3e-7, -3e-7))
        confirmed = session.state.study["poses"][0]["beam_shift"]
        session.drain()

        done = _roi_states(session.view)[-1]
        study = [
            name for name in _runs(tmp_path) if name not in done["run_ids"]
        ][0]
        store = zarr.open_group(
            str(tmp_path / ARCHIVE_SAMPLE / study / "store.zarr"), mode="r")
        events = sorted(
            name for name in store["entry/measurement"].group_keys()
            if name.startswith("event_")
        )
        survey = dict(
            store[f"entry/measurement/{events[0]}/nimbus_point"].attrs)
        record = dict(
            store[f"entry/measurement/{events[1]}/nimbus_point"].attrs)

        assert survey["_field_beam_calibrated"] == 1
        assert record["_field_roi_index"] == 1
        assert record["_field_beam_shift_read"] == 1
        assert record["_field_beam_shift_x"] == pytest.approx(confirmed[0])
        assert record["_field_beam_shift_y"] == pytest.approx(confirmed[1])
        assert record["_field_aligned"] == 1
        assert record["_field_align_status"] == "converged"
        assert record["_field_align_iters"] == 1
        assert record["_field_align_frames"] == 2
        assert survey["_field_calib_m_xy"] != 0.0
        before = np.hypot(record["_field_residual_before_x_m"],
                          record["_field_residual_before_y_m"])
        after = np.hypot(record["_field_residual_after_x_m"],
                         record["_field_residual_after_y_m"])
        assert before == pytest.approx(np.hypot(3e-7, 3e-7), rel=0.05)
        assert after < before

    def test_an_uncalibrated_study_records_zeros_beside_the_flags(
        self, module, tmp_path
    ):
        import zarr

        session = _Session(module, tmp_path)
        session.run("roi_study", x_px=[8.0], y_px=[8.0], scan_w=4, scan_h=4,
                    eds_dwell_s=0.001)
        session.run("roi_study_skip")

        study = _runs(tmp_path)[0]
        store = zarr.open_group(
            str(tmp_path / ARCHIVE_SAMPLE / study / "store.zarr"), mode="r")
        events = sorted(
            name for name in store["entry/measurement"].group_keys()
            if name.startswith("event_")
        )
        survey = dict(
            store[f"entry/measurement/{events[0]}/nimbus_point"].attrs)
        record = dict(
            store[f"entry/measurement/{events[1]}/nimbus_point"].attrs)
        assert survey["_field_beam_calibrated"] == 0
        assert record["_field_beam_shift_read"] == 0
        assert record["_field_beam_shift_x"] == 0.0
        assert record["_field_aligned"] == 0
        assert record["_field_align_status"] == "skipped"
        assert record["_field_align_iters"] == 0
        assert record["_field_align_frames"] == 0
        assert "_field_calib_m_xy" not in survey
        assert record["_field_residual_before_x_m"] == 0.0
        assert record["_field_residual_after_y_m"] == 0.0


ALIGN_CANVAS = np.random.default_rng(4).normal(size=(256, 256)).astype(
    np.float32)

ALIGN_CANVAS_ORIGIN = 96


class DarkWhenBlankedScope(ShiftingScope):
    def __init__(self, *, hysteresis_m=(0.0, 0.0), refuse_unblank=False):
        super().__init__(hysteresis_m=hysteresis_m)
        self.blanked = False
        self.refuse_unblank = bool(refuse_unblank)

    def set_beam_blanked(self, blanked):
        self._record("set_beam_blanked", on=blanked)
        if not blanked and self.refuse_unblank:
            raise RuntimeError("the blanker will not open")
        self.blanked = bool(blanked)

    def acquire_haadf(self, dwell, shape, offset=(0.0, 0.0),
                      park_beam_at=None):
        if not self.blanked:
            return super().acquire_haadf(dwell, shape, offset, park_beam_at)
        self._record("acquire_haadf", dwell=dwell, shape=shape, offset=offset)
        rows, cols = (int(n) for n in shape)
        return HAADFFrame(
            image=np.zeros((rows, cols), dtype=np.float32),
            pixel_size_m=ALIGN_PIXEL_M,
            unit="m",
        )


class TexturedScope(ShiftingScope):
    def render(self, shape=(32, 32)):
        rows, cols = (int(n) for n in shape)
        field_x, field_y = self.field_m()
        row0 = ALIGN_CANVAS_ORIGIN + int(round(field_y / ALIGN_PIXEL_M))
        col0 = ALIGN_CANVAS_ORIGIN + int(round(field_x / ALIGN_PIXEL_M))
        return HAADFFrame(
            image=ALIGN_CANVAS[row0:row0 + rows, col0:col0 + cols].copy(),
            pixel_size_m=ALIGN_PIXEL_M,
            unit="m",
        )


class LazyShiftScope(ShiftingScope):
    def __init__(self, *, hysteresis_m=(0.0, 0.0), response=1.0):
        super().__init__(hysteresis_m=hysteresis_m)
        self.response = float(response)

    def field_m(self) -> tuple[float, float]:
        moved = self.response * (
            ALIGN_BEAM_MATRIX
            @ np.array([self.beam["X"], self.beam["Y"]], dtype=float)
        )
        return (
            float(self.position.x) + float(moved[0]) + self.drift[0],
            float(self.position.y) + float(moved[1]) + self.drift[1],
        )


class SlippingShiftScope(ShiftingScope):
    def __init__(self, *, hysteresis_m=(0.0, 0.0)):
        super().__init__(hysteresis_m=hysteresis_m)
        self.slip = 0.0

    def set_beam_shift(self, x, y) -> dict[str, float]:
        return super().set_beam_shift(float(x) + self.slip, y)


class DeafShiftScope(ShiftingScope):
    def __init__(self, *, hysteresis_m=(0.0, 0.0)):
        super().__init__(hysteresis_m=hysteresis_m)
        self.readback_dead = False

    def get_beam_shift(self) -> dict[str, float]:
        self._record("get_beam_shift")
        if self.readback_dead:
            raise RuntimeError("themis_server lost the shift read-back")
        return dict(self.beam)


def _confirmed_session(module, tmp_path, scope, *, hysteresis_m=(0.0, 0.0),
                       calibration=None, points=None):
    calibration = _measured_calibration() if calibration is None \
        else calibration
    session = _Session(
        module, tmp_path, scope=scope, frame=scope.render(),
        calibration=calibration,
    )
    points = {"x_px": [18.0], "y_px": [14.0]} if points is None else points
    session.run("roi_study", scan_w=4, scan_h=4, eds_dwell_s=0.001,
                pump=False, **points)
    for _ in range(len(points["x_px"])):
        session.run("roi_study_continue", pump=False)
        if session.state.study["phase"] == "advancing" and (
            int(session.state.study["i"]) + 1 < len(points["x_px"])
        ):
            session.pump()
    scope.hysteresis_m = tuple(float(v) for v in hysteresis_m)
    return session


class TestRoiAlignmentBeamBracket:
    @pytest.fixture(autouse=True)
    def _archive_stack(self):
        pytest.importorskip("zarr", reason="the working store needs zarr>=3")
        pytest.importorskip("h5py")
        pytest.importorskip("skimage", reason="the alignment needs skimage")

    def test_a_blanked_frame_can_never_pass_for_a_verified_landing(
        self, module
    ):
        scope = ShiftingScope()
        reference = scope.render()
        dark = HAADFFrame(
            image=np.zeros((32, 32), dtype=np.float32),
            pixel_size_m=ALIGN_PIXEL_M, unit="m",
        )

        with pytest.raises(module._RoiAlignRefused, match="scores"):
            module._roi_measure_shift_m(reference, dark)

    def test_the_verification_opens_the_blanker_and_closes_it_again(
        self, module, tmp_path
    ):
        scope = DarkWhenBlankedScope()
        session = _confirmed_session(
            module, tmp_path, scope, hysteresis_m=(3e-7, -3e-7))
        session.pump()
        mark = len(scope.calls)
        session.pump()

        step = [(n, kw) for n, kw in scope.calls[mark:]]
        names = [n for n, _ in step]
        assert names.count("acquire_haadf") == 2
        for index, (name, _kw) in enumerate(step):
            if name != "acquire_haadf":
                continue
            assert step[index - 1] == ("set_beam_blanked", {"on": False})
            assert step[index + 1] == ("set_beam_blanked", {"on": True})
        assert scope.blanked is True
        assert session.state.study["effective"][0]["align_status"] == (
            "converged")

    def test_a_blanker_that_will_not_open_parks_before_the_map(
        self, module, tmp_path
    ):
        scope = DarkWhenBlankedScope()
        session = _confirmed_session(module, tmp_path, scope)
        scope.refuse_unblank = True
        session.pump()
        session.pump()

        study = session.state.study
        assert study["phase"] == "stalled_acquire"
        assert study["effective"][0]["align_status"] == "refused"
        assert "acquire_eds" not in session.calls()
        assert scope.blanked is True


class TestRoiAlignmentAcceptance:
    @pytest.fixture(autouse=True)
    def _archive_stack(self):
        pytest.importorskip("zarr", reason="the working store needs zarr>=3")
        pytest.importorskip("h5py")
        pytest.importorskip("skimage", reason="the alignment needs skimage")

    def test_the_calibration_is_the_one_the_mock_actually_answers_to(self):
        calibration = _measured_calibration()
        matrix = np.asarray(calibration.matrix_m_per_unit)

        assert matrix[0, 1] != 0.0 and matrix[1, 0] != 0.0
        assert matrix[0, 1] != pytest.approx(matrix[1, 0])
        assert np.sign(matrix[0, 1]) != np.sign(matrix[1, 0])
        assert matrix == pytest.approx(ALIGN_BEAM_MATRIX, rel=0.02)
        assert matrix @ np.asarray(calibration.inv_unit_per_m) == (
            pytest.approx(np.eye(2), abs=1e-9))

    def test_a_field_a_whole_frame_away_reads_as_a_good_landing_and_is_refused(
        self, module, tmp_path
    ):
        scope = TexturedScope()
        session = _confirmed_session(module, tmp_path, scope)
        reference = session.state.study["poses"][0]["reference"]
        scope.drift[0] += 33 * ALIGN_PIXEL_M
        wrapped = module._roi_overlap_ncc(
            np.asarray(reference.image), np.asarray(scope.render().image),
            1.0, 0.0,
        )
        session.pump()
        session.pump()

        study = session.state.study
        assert wrapped < module.ROI_ALIGN_MIN_NCC
        assert study["phase"] == "stalled_acquire"
        assert study["effective"][0]["align_status"] == "refused"
        assert "scores" in _roi_states(session.view)[-1]["reason"]
        assert "acquire_eds" not in session.calls()

    def test_a_pixel_size_that_cannot_be_used_is_refused(self, module):
        scope = ShiftingScope()
        reference = scope.render()
        unusable = HAADFFrame(
            image=np.asarray(reference.image).copy(),
            pixel_size_m=0.0, unit="m",
        )

        with pytest.raises(module._RoiAlignRefused, match="pixel size"):
            module._roi_measure_shift_m(reference, unusable)

    def test_a_shift_that_is_not_a_number_is_refused(self, module, monkeypatch):
        from nimbus.workflows import stage_alignment

        scope = ShiftingScope()
        reference = scope.render()
        monkeypatch.setattr(
            stage_alignment, "displacement_between",
            lambda *_a, **_kw: (float("nan"), 0.0),
        )

        with pytest.raises(module._RoiAlignRefused, match="finite"):
            module._roi_measure_shift_m(reference, scope.render())


class TestRoiAlignmentIteration:
    @pytest.fixture(autouse=True)
    def _archive_stack(self):
        pytest.importorskip("zarr", reason="the working store needs zarr>=3")
        pytest.importorskip("h5py")
        pytest.importorskip("skimage", reason="the alignment needs skimage")

    def test_a_correction_that_grows_the_residual_parks_at_once(
        self, module, tmp_path
    ):
        scope = ShiftingScope()
        session = _confirmed_session(
            module, tmp_path, scope, hysteresis_m=(3e-7, 0.0),
            calibration=_wrong_calibration(),
        )
        session.pump()
        session.pump()

        study = session.state.study
        effective = study["effective"][0]
        assert study["phase"] == "stalled_acquire"
        assert effective["align_status"] == "refused"
        assert effective["aligned"] is False
        assert effective["align_frames"] == 2
        reason = _roi_states(session.view)[-1]["reason"]
        assert "300 nm to 424 nm" in reason
        assert "acquire_eds" not in session.calls()

    def test_a_landing_the_beam_shift_only_narrows_maps_as_exhausted(
        self, module, tmp_path
    ):
        scope = LazyShiftScope(response=0.25)
        session = _confirmed_session(
            module, tmp_path, scope, hysteresis_m=(4.8e-7, 0.0))
        session.pump()
        session.pump()

        effective = session.state.study["effective"][0]
        assert effective["align_status"] == "exhausted"
        assert effective["aligned"] is False
        assert effective["align_iters"] == module.ROI_ALIGN_ITERS
        assert effective["align_frames"] == module.ROI_ALIGN_ITERS + 1
        assert np.hypot(*effective["residual_after_m"]) == pytest.approx(
            2.7e-7, rel=0.05)
        session.drain()
        assert _statuses(session.view)[-3:] == ["mapping", "mapped", "done"]

    def test_the_exhausted_region_is_not_recorded_as_aligned(
        self, module, tmp_path
    ):
        import zarr

        scope = LazyShiftScope(response=0.25)
        session = _confirmed_session(
            module, tmp_path, scope, hysteresis_m=(4.8e-7, 0.0))
        session.drain()

        done = _roi_states(session.view)[-1]
        study = [
            name for name in _runs(tmp_path) if name not in done["run_ids"]
        ][0]
        store = zarr.open_group(
            str(tmp_path / ARCHIVE_SAMPLE / study / "store.zarr"), mode="r")
        events = sorted(
            name for name in store["entry/measurement"].group_keys()
            if name.startswith("event_")
        )
        record = dict(
            store[f"entry/measurement/{events[1]}/nimbus_point"].attrs)
        assert record["_field_align_status"] == "exhausted"
        assert record["_field_aligned"] == 0
        assert record["_field_align_iters"] == 2
        assert record["_field_align_frames"] == 3

    def test_a_replayed_shift_that_reads_back_wrong_parks(
        self, module, tmp_path
    ):
        scope = SlippingShiftScope()
        session = _confirmed_session(module, tmp_path, scope)
        scope.slip = 1e-7
        session.pump()
        session.pump()

        study = session.state.study
        assert study["phase"] == "stalled_acquire"
        assert study["effective"][0]["align_status"] == "refused"
        assert "replayed to" in _roi_states(session.view)[-1]["reason"]
        assert "acquire_eds" not in session.calls()


class TestRoiStudyBeamShiftBaseline:
    @pytest.fixture(autouse=True)
    def _archive_stack(self):
        pytest.importorskip("zarr", reason="the working store needs zarr>=3")
        pytest.importorskip("h5py")
        pytest.importorskip("skimage", reason="the alignment needs skimage")

    def test_every_centring_starts_from_the_shift_the_study_found(
        self, module, tmp_path
    ):
        scope = ShiftingScope(hysteresis_m=(1e-7, -1e-7))
        session = _Session(
            module, tmp_path, scope=scope, frame=scope.render(),
            calibration=_measured_calibration(),
        )
        session.run("roi_study", x_px=[18.0, 4.0, 12.0],
                    y_px=[14.0, 20.0, 8.0], scan_w=4, scan_h=4,
                    eds_dwell_s=0.001, pump=False)

        starts = []
        for _ in range(3):
            assert _statuses(session.view)[-1] == "awaiting"
            starts.append(dict(scope.beam))
            session.run("roi_study_continue", pump=False)
            if session.state.study["i"] < 2:
                session.pump()

        moves = [n for n, _ in scope.calls]
        for index, name in enumerate(moves):
            if name == "move_stage_by":
                assert "set_beam_shift" in moves[max(0, index - 4):index]
        assert all(abs(v) > 0.0 for start in starts[1:]
                   for v in start.values())
        baselines = [
            kw for n, kw in scope.calls
            if n == "set_beam_shift" and kw["x"] == 0.0 and kw["y"] == 0.0
        ]
        assert len(baselines) >= 3

        session.drain()
        assert session.state.study is None
        assert scope.beam == {"X": 0.0, "Y": 0.0}


class TestRoiStudyConfirmAfterFineNull:
    @pytest.fixture(autouse=True)
    def _needs_skimage(self):
        pytest.importorskip("skimage", reason="the alignment needs skimage")

    def _session(self, module, tmp_path, *, hysteresis_m):
        scope = DeafShiftScope(hysteresis_m=hysteresis_m)
        session = _Session(
            module, tmp_path, scope=scope, frame=scope.render(),
            calibration=_measured_calibration(),
        )
        session.run("roi_study", x_px=[18.0], y_px=[14.0], scan_w=4, scan_h=4,
                    eds_dwell_s=0.001, pump=False)
        return session

    def test_a_fine_nulled_region_will_not_confirm_a_shift_it_cannot_read(
        self, module, tmp_path
    ):
        session = self._session(module, tmp_path, hysteresis_m=(3e-7, -3e-7))
        assert session.state.study["fine_nulled"][0] is True
        session.scope.readback_dead = True

        _cmd_id, status, reason = session.run("roi_study_continue", pump=False)

        assert status == "error"
        assert "fine-centred" in reason
        assert session.state.study["poses"][0] is None
        assert session.state.study["phase"] == "awaiting"
        assert _statuses(session.view)[-1] == "awaiting"

    def test_a_region_the_beam_never_moved_confirms_without_a_read_back(
        self, module, tmp_path
    ):
        session = self._session(module, tmp_path, hysteresis_m=(0.0, 0.0))
        assert session.state.study["fine_nulled"][0] is False
        session.scope.readback_dead = True

        _cmd_id, status, _reason = session.run(
            "roi_study_continue", pump=False)

        assert status == "done"
        assert session.state.study["poses"][0]["beam_shift"] is None


class TestRoiStudyReferenceResidency:
    @pytest.fixture(autouse=True)
    def _archive_stack(self):
        pytest.importorskip("zarr", reason="the working store needs zarr>=3")
        pytest.importorskip("h5py")
        pytest.importorskip("skimage", reason="the alignment needs skimage")

    def test_a_mapped_region_lets_go_of_its_reference(self, module, tmp_path):
        scope = ShiftingScope()
        session = _confirmed_session(
            module, tmp_path, scope,
            points={"x_px": [18.0, 4.0], "y_px": [14.0, 20.0]},
        )
        poses = session.state.study["poses"]
        assert all(pose["reference"] is not None for pose in poses)

        while session.state.study["run_ids"][0] is None:
            session.pump()

        assert poses[0]["reference"] is None
        assert poses[1]["reference"] is not None
        session.drain()
        assert all(pose["reference"] is None for pose in poses)

    def test_a_skipped_region_lets_go_of_its_reference(self, module, tmp_path):
        scope = ShiftingScope()
        session = _confirmed_session(module, tmp_path, scope)
        poses = session.state.study["poses"]
        session.state.study["skipped"][0] = True
        session.pump()
        session.pump()

        assert poses[0]["reference"] is None


# -- the sign of the centring move ------------------------------------------


class TestCentringSign:
    """The one place a sign error would drive the stage away from the region.

    ``align_to_reference`` is the hardware-proven pixel-shift-to-stage-move
    path: it correlates a fresh frame against a reference and issues the
    corrective move that brings the field of view back. Centring on a clicked
    point is the same problem — the point is displaced from the centre and has
    to come back — so the two must command the same move for the same
    displacement, and this test fails if either sign is flipped.
    """

    @pytest.fixture(autouse=True)
    def _needs_skimage(self):
        pytest.importorskip("skimage", reason="stage alignment needs skimage")

    @staticmethod
    def _blob(shape, row, col, sigma=2.0):
        rows, cols = np.ogrid[: shape[0], : shape[1]]
        return np.exp(
            -(((rows - row) ** 2 + (cols - col) ** 2) / (2.0 * sigma ** 2))
        ).astype(np.float32)

    @pytest.mark.parametrize(
        "drow, dcol", [(6, 4), (-6, 4), (6, -4), (-6, -4), (0, 5), (5, 0)]
    )
    def test_centring_commands_the_corrective_move(self, module, drow, dcol):
        from nimbus.workflows.stage_alignment import align_to_reference

        shape = (64, 64)
        pixel_size_m = 2e-9
        centre_row, centre_col = shape[0] // 2, shape[1] // 2
        reference = HAADFFrame(
            image=self._blob(shape, centre_row, centre_col),
            pixel_size_m=pixel_size_m,
            unit="m",
        )
        displaced = HAADFFrame(
            image=self._blob(shape, centre_row + drow, centre_col + dcol),
            pixel_size_m=pixel_size_m,
            unit="m",
        )

        class AlignScope(RoiScope):
            def __init__(self, frames):
                super().__init__(pixel_size_m=pixel_size_m)
                self.queue = list(frames)

            def acquire_haadf(self, dwell, shape, offset=(0.0, 0.0),
                              park_beam_at=None):
                return self.queue.pop(0)

        scope = AlignScope([displaced, reference])
        align_to_reference(
            scope,
            reference=reference,
            dwell=1e-6,
            shape=shape,
            tolerance_m=0.0,
            max_corrections=1,
        )
        moves = [kw for name, kw in scope.calls if name == "move_stage_by"]
        assert len(moves) == 1

        origin = StagePosition(0.0, 0.0, 0.0, 0.0, 0.0)
        target_x, target_y = module._roi_stage_target(
            displaced, float(centre_col + dcol), float(centre_row + drow),
            origin,
        )
        assert target_x == pytest.approx(moves[0]["dx"], abs=pixel_size_m / 2)
        assert target_y == pytest.approx(moves[0]["dy"], abs=pixel_size_m / 2)


# -- the companion relay ----------------------------------------------------


class TestRoiStudyRelay:
    @pytest.fixture(autouse=True)
    def _needs_fastapi(self):
        pytest.importorskip("fastapi", reason="companion extra not installed")

    @pytest.fixture()
    def client(self):
        from fastapi.testclient import TestClient

        from nimbus.companion.server import create_app

        from .portutils import reserved_port

        app = create_app(
            frames_address=f"tcp://127.0.0.1:{reserved_port()}",
            static_dir="/nonexistent-dir",
            publisher_timeout=15.0,
        )
        with TestClient(app) as client:
            client.app_ref = app  # type: ignore[attr-defined]
            yield client

    @staticmethod
    def _park_frame(app, frame_id: int = 1) -> None:
        import time

        header = {
            "type": "frame", "frame_id": frame_id, "ts": time.time(),
            "dtype": "float32", "shape": [2, 2], "pixel_size_m": 1e-9,
            "unit": "m", "dwell_us": None, "mag_kx": None, "title": None,
            "info": None, "source": "test", "received_at": time.time(),
        }
        app.state.hub.last_frame = (
            header, np.zeros((2, 2), np.float32).tobytes()
        )

    def test_the_three_kinds_queue_and_reach_the_kernel(self, client):
        app = client.app_ref
        client.post("/api/pen/claim", json=PEN)
        client.get("/api/kernel/commands")
        self._park_frame(app, frame_id=3)
        app.state.hub.control.set_capabilities({"roi_study": True})

        rows = [
            {"kind": "roi_study",
             "params": dict(POINTS, scan_w=8, scan_h=8, eds_dwell_s=0.5),
             "frame_id": 3},
            {"kind": "roi_study_continue", "params": {"scan_w": 16},
             "frame_id": 3},
            {"kind": "roi_study_skip", "params": {}, "frame_id": 3},
        ]
        ids = []
        for row in rows:
            posted = client.post("/api/command", json=row)
            assert posted.status_code == 200, posted.json()
            ids.append(posted.json()["id"])

        handed = [
            r
            for _ in ids
            for r in client.get("/api/kernel/commands?wait=0.2").json()["commands"]
        ]
        assert [r["id"] for r in handed] == ids
        assert [r["kind"] for r in handed] == [
            "roi_study", "roi_study_continue", "roi_study_skip"]
        assert handed[0]["params"]["x_px"] == POINTS["x_px"]
        assert handed[1]["params"] == {"scan_w": 16}

    def test_a_reloaded_page_is_told_which_region_is_awaiting(self, client):
        from nimbus.companion.server import _handle

        app = client.app_ref
        hub = app.state.hub
        for i in (1, 2):
            _handle(hub, [b"state", json.dumps({
                "kind": "roi_study", "study": "abc123", "status": "awaiting",
                "i": i, "n": 3, "scan_w": 32, "scan_h": 32,
                "eds_dwell_s": 1.0, "x_px": 4.0, "y_px": 20.0,
            }).encode("utf-8")])

        with client.websocket_connect("/ws") as ws:
            replayed = None
            for _ in range(40):
                message = ws.receive()
                if message.get("bytes"):
                    continue
                payload = json.loads(message["text"])
                if payload.get("kind") == "roi_study":
                    replayed = payload
                    break
        assert replayed is not None, "the study state was never replayed"
        assert (replayed["study"], replayed["status"], replayed["i"]) == (
            "abc123", "awaiting", 2)

    def test_a_re_attached_kernel_re_states_the_awaiting_region(self, client):
        import time

        from nimbus.companion.server import _handle

        app = client.app_ref
        hub = app.state.hub
        self._park_frame(app, frame_id=7)
        client.get("/api/kernel/commands?kernel_id=k1")
        _handle(hub, [b"state", json.dumps({
            "kind": "roi_study", "study": "abc123", "status": "awaiting",
            "i": 2, "n": 3, "scan_w": 32, "scan_h": 32, "eds_dwell_s": 1.0,
            "x_px": 4.0, "y_px": 20.0,
        }).encode("utf-8")])

        with client.websocket_connect("/ws") as ws:
            self._drain(ws)
            hub.control.expire_kernel(15.0, now=time.monotonic() + 1e6)
            assert hub.control.kernel_attached is False
            client.get("/api/kernel/commands?kernel_id=k1")

            attached, replayed = None, None
            for _ in range(40):
                message = ws.receive()
                if message.get("bytes"):
                    continue
                payload = json.loads(message["text"])
                if payload.get("type") == "kernel":
                    attached = payload["attached"]
                if payload.get("kind") == "roi_study":
                    replayed = payload
                    break

        assert attached is True, "the kernel badge never came back attached"
        assert replayed is not None, "the awaiting was never re-stated"
        assert (replayed["study"], replayed["status"], replayed["i"]) == (
            "abc123", "awaiting", 2)

    def test_another_kernel_is_never_handed_this_ones_study(self, client):
        import time

        from nimbus.companion.server import _handle

        app = client.app_ref
        hub = app.state.hub
        self._park_frame(app, frame_id=7)
        client.get("/api/kernel/commands?kernel_id=k1")
        _handle(hub, [b"state", json.dumps({
            "kind": "roi_study", "study": "abc123", "status": "awaiting",
            "i": 2, "n": 3, "scan_w": 32, "scan_h": 32, "eds_dwell_s": 1.0,
            "x_px": 4.0, "y_px": 20.0,
        }).encode("utf-8")])
        assert hub.last_study_kernel == "k1"

        hub.control.expire_kernel(15.0, now=time.monotonic() + 1e6)
        sent: list[dict] = []
        hub.broadcast_text = sent.append  # type: ignore[method-assign]
        hub.control.broadcast = sent.append
        client.get("/api/kernel/commands?kernel_id=k2")

        assert [m["type"] for m in sent] == ["kernel"]
        assert hub.last_study is None
        # And a browser connecting afterwards is not offered it either.
        assert hub.last_study_kernel is None

    def test_a_displacing_kernel_drops_the_cached_study(self, client):
        from nimbus.companion.server import _handle

        app = client.app_ref
        hub = app.state.hub
        client.get("/api/kernel/commands?kernel_id=k1")
        _handle(hub, [b"state", json.dumps({
            "kind": "roi_study", "study": "abc123", "status": "awaiting",
            "i": 1, "n": 2, "scan_w": 32, "scan_h": 32, "eds_dwell_s": 1.0,
            "x_px": 4.0, "y_px": 20.0,
        }).encode("utf-8")])

        # A second notebook takes the relay without the first ever detaching.
        client.get("/api/kernel/commands?kernel_id=k2")
        assert hub.last_study is None

    def test_a_re_attach_with_nothing_cached_says_nothing(self, client):
        app = client.app_ref
        hub = app.state.hub
        sent: list[dict] = []
        hub.broadcast_text = sent.append  # type: ignore[method-assign]
        hub.control.broadcast = sent.append

        hub.control.note_kernel("k1")
        assert [m["type"] for m in sent] == ["kernel"]

    @staticmethod
    def _drain(ws) -> None:
        # The initial burst, which replays the cache on its own; the re-attach
        # has to be visible *after* it to prove it is not that replay.
        while True:
            message = ws.receive()
            if message.get("bytes"):
                return

    def test_a_study_state_reaches_the_browser_uncached(self, client):
        from nimbus.companion.server import _handle

        app = client.app_ref
        hub = app.state.hub
        hub.last_state = {"type": "state", "kind": "stage", "x": 1.0}
        sent: list[dict] = []
        hub.broadcast_text = sent.append  # type: ignore[method-assign]

        state = {
            "kind": "roi_study", "status": "awaiting", "i": 2, "n": 3,
            "scan_w": 32, "scan_h": 32, "eds_dwell_s": 1.0,
            "x_px": 4.0, "y_px": 20.0,
        }
        _handle(hub, [b"state", json.dumps(state).encode("utf-8")])

        assert sent[-1] == {**state, "type": "state"}
        assert hub.last_state["kind"] == "stage"


# -- magnification modes ----------------------------------------------------


class TestRoiStudyMagModeParameters:
    def test_the_two_implemented_modes_are_accepted(self):
        for mode in ("ask_every", "ask_once"):
            assert validate_params(
                "roi_study", dict(POINTS, mag_mode=mode)) is None

    def test_the_automatic_mode_is_refused_with_its_reason(self):
        reason = validate_params(
            "roi_study", dict(POINTS, mag_mode="target_auto"))
        assert reason == ROI_MAG_MODE_UNIMPLEMENTED_REASON
        assert "not implemented" in reason

    def test_an_unknown_mode_names_the_ones_there_are(self):
        reason = validate_params("roi_study", dict(POINTS, mag_mode="zoom"))
        assert reason == (
            "mag_mode must be one of ask_every, ask_once, target_auto, got "
            "'zoom'"
        )
        reason = validate_params("roi_study", dict(POINTS, mag_mode=3))
        assert reason is not None and "mag_mode must be one of" in reason

    def test_a_remembered_magnification_is_one_per_region(self):
        assert validate_params(
            "roi_study", dict(POINTS, point_mag=[5e4, None, 2e4])) is None
        reason = validate_params("roi_study", dict(POINTS, point_mag=[5e4]))
        assert reason == (
            "point_mag holds 1 magnifications for 3 regions — one per region, "
            "null where none is remembered"
        )
        reason = validate_params("roi_study", dict(POINTS, point_mag=5e4))
        assert reason is not None and "must be a list" in reason

    def test_a_remembered_magnification_must_be_a_magnification(self):
        for bad in (0.0, float("nan"), 1e9, "50kx"):
            reason = validate_params(
                "roi_study", dict(POINTS, point_mag=[bad, None, None]))
            assert reason is not None and "point_mag must hold null" in reason


class TestRoiStudyMagModeIntake:
    def test_the_kernel_refuses_the_automatic_mode_too(self, module, tmp_path):
        session = _Session(module, tmp_path)
        _cmd_id, status, reason = session.run(
            "roi_study", **POINTS, mag_mode="target_auto")
        assert status == "rejected"
        assert reason.endswith(ROI_MAG_MODE_UNIMPLEMENTED_REASON)
        assert session.state.study is None and session.scope.calls == []

    def test_the_kernel_counts_the_remembered_magnifications(
        self, module, tmp_path
    ):
        session = _Session(module, tmp_path)
        _cmd_id, status, reason = session.run(
            "roi_study", **POINTS, point_mag=[5e4, None])
        assert status == "rejected"
        assert "one per region" in reason
        assert session.state.study is None and session.scope.calls == []

    def _intake(self, module, session, tmp_path, **params):
        return module._roi_study_on_request(
            session.scope, session.view, dict(POINTS, **params),
            offset=(0.0, 0.0), caps=probe_capabilities(session.scope),
            state=session.state, frame=session.frame,
            sample_id=ARCHIVE_SAMPLE, data_root=tmp_path,
        )

    def test_the_kernel_refuses_in_the_browsers_words(self, module, tmp_path):
        session = _Session(module, tmp_path)
        for params, expected in (
            ({"mag_mode": "target_auto"}, {"mag_mode": "target_auto"}),
            ({"mag_mode": "zoom"}, {"mag_mode": "zoom"}),
            ({"point_mag": [5e4, None]}, {"point_mag": [5e4, None]}),
            ({"point_mag": 5e4}, {"point_mag": 5e4}),
        ):
            status, reason = self._intake(module, session, tmp_path, **params)
            assert (status, session.state.study) == ("rejected", None)
            assert reason == validate_params(
                "roi_study", dict(POINTS, **expected))

    def test_the_kernel_lets_no_unusable_number_reach_the_scope(
        self, module, tmp_path
    ):
        session = _Session(module, tmp_path)
        for bad in (float("nan"), float("inf"), 0.0, "50kx"):
            status, reason = self._intake(
                module, session, tmp_path, point_mag=[bad, None, None])
            assert status == "rejected"
            assert reason is not None and "point_mag must hold null" in reason
            assert session.state.study is None and session.scope.calls == []


class TestRoiStudyAskEvery:
    def test_the_awaiting_names_the_ask_and_what_the_loop_restores(
        self, module, tmp_path
    ):
        session = _Session(module, tmp_path)
        session.run("roi_study", **POINTS, scan_w=4, scan_h=4,
                    eds_dwell_s=0.001)
        awaiting = _roi_states(session.view)[-1]
        assert awaiting["ask"] == module.ROI_ASK_MAGNIFY_IN
        assert awaiting["mag_restores"] is True
        assert awaiting["mag_mode"] == "ask_every"
        assert awaiting["mag_modes"] == ["ask_every", "ask_once"]
        assert awaiting["reference_mag"] == 5000.0
        assert awaiting["mag"] is None

    def test_a_remembered_magnification_is_set_before_the_operator_looks(
        self, module, tmp_path
    ):
        session = _Session(module, tmp_path)
        session.run("roi_study", **POINTS, scan_w=4, scan_h=4,
                    eds_dwell_s=0.001, point_mag=[50000.0, None, None])
        assert session.scope.mag == 50000.0
        awaiting = _roi_states(session.view)[-1]
        assert (awaiting["status"], awaiting["mag"]) == ("awaiting", 50000.0)
        assert session.state.study["phase"] == "awaiting"

    def test_every_region_still_stops_when_every_one_is_remembered(
        self, module, tmp_path
    ):
        session = _Session(module, tmp_path)
        session.run("roi_study", **POINTS, scan_w=4, scan_h=4,
                    eds_dwell_s=0.001, point_mag=[50000.0] * 3)
        assert _statuses(session.view) == ["centering", "awaiting"]
        session.run("roi_study_continue")
        assert _statuses(session.view)[-2:] == ["centering", "awaiting"]
        assert session.state.study["i"] == 1


class TestRoiStudyAskOnce:
    @pytest.fixture(autouse=True)
    def _archive_stack(self):
        pytest.importorskip("zarr", reason="the working store needs zarr>=3")
        pytest.importorskip("h5py")

    def test_only_the_first_region_stops_and_the_rest_reuse_the_answer(
        self, module, tmp_path
    ):
        session = _Session(module, tmp_path)
        started = session.run(
            "roi_study", **POINTS, scan_w=4, scan_h=4, eds_dwell_s=0.001,
            mag_mode="ask_once")
        assert "awaiting — magnify in, then continue" in started[2]
        assert _statuses(session.view) == ["centering", "awaiting"]

        session.scope.set_stem_magnification(50000.0)
        mark = len(session.scope.calls)
        session.run("roi_study_continue")

        assert _statuses(session.view)[2:] == [
            "confirmed",
            "centering", "confirming", "confirmed",
            "centering", "confirming", "confirmed",
            "restoring", "mapping", "mapped",
            "restoring", "mapping", "mapped",
            "restoring", "mapping", "mapped",
            "done",
        ]
        assert [
            s["mag"] for s in _roi_states(session.view)
            if s["status"] == "confirmed"
        ] == [50000.0, 50000.0, 50000.0]
        assert [
            s["asked"] for s in _roi_states(session.view)
            if s["status"] == "confirmed"
        ] == [True, False, False]
        commanded = [
            kw["mag"] for n, kw in session.scope.calls[mark:]
            if n == "set_stem_magnification"
        ]
        assert 5000.0 in commanded and 50000.0 in commanded

    def test_a_remembered_magnification_beats_the_reused_one(
        self, module, tmp_path
    ):
        session = _Session(module, tmp_path)
        session.run(
            "roi_study", **POINTS, scan_w=4, scan_h=4, eds_dwell_s=0.001,
            mag_mode="ask_once", point_mag=[None, 20000.0, None])
        session.scope.set_stem_magnification(50000.0)
        session.run("roi_study_continue")
        assert [
            s["mag"] for s in _roi_states(session.view)
            if s["status"] == "confirmed"
        ] == [50000.0, 20000.0, 50000.0]

    def test_a_region_the_loop_answers_itself_refuses_a_confirm(
        self, module, tmp_path
    ):
        session = _Session(module, tmp_path)
        session.run("roi_study", **POINTS, scan_w=4, scan_h=4,
                    eds_dwell_s=0.001, mag_mode="ask_once",
                    point_mag=[20000.0, None, None], pump=False)
        assert session.state.study["phase"] == "confirming"

        for kind in ("roi_study_continue", "roi_study_skip"):
            _cmd_id, status, reason = session.run(kind, pump=False)
            assert (status, reason) == (
                "rejected", module.ROI_STUDY_AUTO_REASON)

    def test_an_automatic_confirm_that_fails_hands_the_region_back(
        self, module, tmp_path
    ):
        session = _Session(module, tmp_path)
        session.run("roi_study", **POINTS, scan_w=4, scan_h=4,
                    eds_dwell_s=0.001, mag_mode="ask_once",
                    point_mag=[20000.0, None, None], pump=False)
        session.scope.raises_on = "acquire_haadf"
        session.pump()

        assert session.state.study["phase"] == "awaiting"
        assert session.state.study["mag_asked"][0] is True
        assert _statuses(session.view)[-2:] == ["error", "awaiting"]


class TestRoiStudyRememberedMagnificationInTheManifest:
    @pytest.fixture(autouse=True)
    def _archive_stack(self):
        pytest.importorskip("zarr", reason="the working store needs zarr>=3")
        pytest.importorskip("h5py")

    def test_the_manifest_carries_the_mode_and_a_magnification_per_region(
        self, module, tmp_path
    ):
        import zarr

        session = _Session(module, tmp_path)
        session.run("roi_study", **POINTS, scan_w=4, scan_h=4,
                    eds_dwell_s=0.001, mag_mode="ask_once",
                    point_mag=[None, 20000.0, None])
        session.scope.set_stem_magnification(100000.0)
        session.run("roi_study_continue")

        from nimbus.runs.storage import MANIFEST_NAME

        names = [
            name for name in _runs(tmp_path)
            if json.loads(
                (tmp_path / ARCHIVE_SAMPLE / name / MANIFEST_NAME).read_text()
            )["experiment"] == "roi_study"
        ]
        assert len(names) == 1
        store = zarr.open_group(
            str(tmp_path / ARCHIVE_SAMPLE / names[0] / "store.zarr"), mode="r")
        survey = dict(
            store["entry/measurement/event_00000/nimbus_point"].attrs)
        assert survey["_field_mag_mode"] == "ask_once"

        events = sorted(
            key for key in store["entry/measurement"].group_keys()
            if key.startswith("event_")
        )
        records = [
            dict(store[f"entry/measurement/{name}/nimbus_point"].attrs)
            for name in events[1:]
        ]
        assert [r["_field_confirmed_mag"] for r in records] == [
            100000.0, 20000.0, 100000.0]
        assert [r["_field_requested_mag"] for r in records] == [
            0.0, 20000.0, 100000.0]
        assert [r["_field_requested_mag_read"] for r in records] == [0, 1, 1]
        assert [r["_field_mag_asked"] for r in records] == [1, 0, 0]


class TestRoiStudyAutomaticConfirmNeverSpins:
    def _confirming(self, module, tmp_path):
        session = _Session(module, tmp_path)
        session.run("roi_study", **POINTS, scan_w=4, scan_h=4,
                    eds_dwell_s=0.001, mag_mode="ask_once",
                    point_mag=[20000.0, None, None], pump=False)
        assert session.state.study["phase"] == "confirming"
        return session

    def test_a_refused_automatic_confirm_hands_the_region_back(
        self, module, tmp_path, monkeypatch
    ):
        session = self._confirming(module, tmp_path)
        monkeypatch.setattr(
            module, "_roi_study_continue_on_request",
            lambda *a, **kw: ("rejected", module.EDS_NEEDS_SAMPLE_ID_REASON),
        )
        session.pump()

        assert session.state.study["phase"] == "awaiting"
        assert session.state.study["mag_asked"][0] is True
        assert _statuses(session.view)[-2:] == ["error", "awaiting"]
        assert _roi_states(session.view)[-2]["reason"] == (
            module.EDS_NEEDS_SAMPLE_ID_REASON)

        monkeypatch.undo()
        _cmd_id, status, _reason = session.run(
            "roi_study_continue", pump=False)
        assert status == "done"

    def test_a_region_handed_back_is_never_pumped_again(
        self, module, tmp_path, monkeypatch
    ):
        session = self._confirming(module, tmp_path)
        calls = []

        def refuse(*a, **kw):
            calls.append(1)
            return "rejected", "no"

        monkeypatch.setattr(
            module, "_roi_study_continue_on_request", refuse)
        for _ in range(6):
            session.pump()

        assert len(calls) == 1
        assert session.state.study["phase"] == "awaiting"
        assert session.state.study["i"] == 0


class TestRoiStudyUnreadableMagnification:
    def test_a_magnification_that_cannot_be_replayed_is_never_reused(
        self, module, tmp_path
    ):
        class BadMagScope(RoiScope):
            def get_stem_magnification(self):
                self._record("get_stem_magnification")
                return self.mag

        session = _Session(module, tmp_path, scope=BadMagScope())
        session.run("roi_study", **POINTS, scan_w=4, scan_h=4,
                    eds_dwell_s=0.001, mag_mode="ask_once", pump=False)
        session.scope.mag = float("nan")
        _cmd_id, status, _reason = session.run(
            "roi_study_continue", pump=False)

        assert status == "done"
        assert session.state.study["answered_mag"] is None
        assert session.state.study["point_mag"][0] is None
        reasons = [
            s["reason"] for s in _roi_states(session.view)
            if s["status"] == "error"
        ]
        assert reasons and "not a magnification this study will replay" in (
            reasons[-1])

        session.scope.mag = 0.0
        session.pump()
        assert session.state.study["phase"] == "awaiting"
        assert session.state.study["i"] == 1

    def test_a_zero_reading_never_reaches_set_stem_magnification(
        self, module, tmp_path
    ):
        session = _Session(module, tmp_path)
        session.run("roi_study", x_px=[8.0, 16.0], y_px=[8.0, 16.0],
                    scan_w=4, scan_h=4, eds_dwell_s=0.001,
                    mag_mode="ask_once", pump=False)
        session.scope.mag = 0.0
        session.run("roi_study_continue", pump=False)
        session.scope.mag = 5000.0
        mark = len(session.scope.calls)
        session.pump()

        commanded = [
            kw["mag"] for n, kw in session.scope.calls[mark:]
            if n == "set_stem_magnification"
        ]
        assert 0.0 not in commanded
        assert session.state.study["phase"] == "awaiting"


class TestRoiStudyRemembersWhatItWasHanded:
    @pytest.fixture(autouse=True)
    def _archive_stack(self):
        pytest.importorskip("zarr", reason="the working store needs zarr>=3")
        pytest.importorskip("h5py")

    def _study_store(self, tmp_path):
        import zarr

        from nimbus.runs.storage import MANIFEST_NAME

        names = [
            name for name in _runs(tmp_path)
            if json.loads(
                (tmp_path / ARCHIVE_SAMPLE / name / MANIFEST_NAME).read_text()
            )["experiment"] == "roi_study"
        ]
        assert len(names) == 1
        return zarr.open_group(
            str(tmp_path / ARCHIVE_SAMPLE / names[0] / "store.zarr"), mode="r")

    def _records(self, store):
        events = sorted(
            key for key in store["entry/measurement"].group_keys()
            if key.startswith("event_")
        )
        return [
            dict(store[f"entry/measurement/{name}/nimbus_point"].attrs)
            for name in events[1:]
        ]

    def test_an_abort_keeps_the_magnifications_it_never_reached(
        self, module, tmp_path
    ):
        session = _Session(module, tmp_path)
        session.run("roi_study", **POINTS, scan_w=4, scan_h=4,
                    eds_dwell_s=0.001, point_mag=[None, 20000.0, 100000.0])
        session.scope.set_stem_magnification(50000.0)
        session.run("roi_study_continue")
        session.run("abort_workflow")

        records = self._records(self._study_store(tmp_path))
        assert [r["_field_remembered_mag"] for r in records] == [
            50000.0, 20000.0, 100000.0]
        assert [r["_field_remembered_mag_read"] for r in records] == [1, 1, 1]
        assert [r["_field_confirmed_mag"] for r in records] == [
            50000.0, 0.0, 0.0]
        assert [r["_field_mag_asked"] for r in records] == [1, 1, 0]

    def test_a_skipped_region_keeps_the_magnification_it_came_in_with(
        self, module, tmp_path
    ):
        session = _Session(module, tmp_path)
        session.run("roi_study", **POINTS, scan_w=4, scan_h=4,
                    eds_dwell_s=0.001, point_mag=[20000.0, None, 100000.0])
        session.run("roi_study_skip")
        session.run("roi_study_skip")
        session.run("roi_study_skip")

        records = self._records(self._study_store(tmp_path))
        assert [r["_field_remembered_mag"] for r in records] == [
            20000.0, 0.0, 100000.0]
        assert [r["_field_remembered_mag_read"] for r in records] == [1, 0, 1]
        assert [r["_field_skipped"] for r in records] == [1, 1, 1]

    def test_a_region_never_visited_never_claims_it_was_asked(
        self, module, tmp_path
    ):
        session = _Session(module, tmp_path)
        session.run("roi_study", **POINTS, scan_w=4, scan_h=4,
                    eds_dwell_s=0.001)
        assert session.state.study["mag_asked"] == [True, False, False]
        session.run("abort_workflow")

        records = self._records(self._study_store(tmp_path))
        assert [r["_field_mag_asked"] for r in records] == [1, 0, 0]
        assert [r["_field_confirmed"] for r in records] == [0, 0, 0]


# -- the optional dwell survey ----------------------------------------------


TWO = {"x_px": [8.0, 16.0], "y_px": [8.0, 16.0]}

SURVEY = dict(TWO, scan_w=4, scan_h=4, eds_dwell_s=0.005,
              dwell_survey=True, survey_dwell_s=0.001)


def _eds_dwells(session) -> list[float]:
    """The per-pixel dwell of every map the scope was actually asked for."""
    return sorted({
        kw["dwell"] for name, kw in session.scope.calls if name == "acquire_eds"
    })


def _map_notes(tmp_path) -> dict[str, str]:
    from nimbus.runs.storage import MANIFEST_NAME

    notes = {}
    for name in _runs(tmp_path):
        manifest = json.loads(
            (tmp_path / ARCHIVE_SAMPLE / name / MANIFEST_NAME).read_text())
        notes[name] = f"{manifest['experiment']}|{manifest['note']}"
    return notes


class TestDwellSurveyParameters:
    def test_the_toggle_is_a_strict_bool(self):
        assert validate_params("roi_study", dict(SURVEY)) is None
        reason = validate_params(
            "roi_study", dict(POINTS, dwell_survey="yes", survey_dwell_s=0.001))
        assert reason is not None and "must be true or false" in reason

    def test_the_pass_dwell_is_held_to_the_map_range(self):
        from nimbus.companion.control import EDS_MAP_DWELL_RANGE

        low, high = EDS_MAP_DWELL_RANGE
        for bad in (low / 10.0, high * 2.0):
            reason = validate_params(
                "roi_study", dict(POINTS, dwell_survey=True,
                                  survey_dwell_s=bad))
            assert reason is not None and "survey_dwell_s must be between" in (
                reason)
        assert validate_params(
            "roi_study", dict(POINTS, dwell_survey=True,
                              survey_dwell_s=low)) is None

    def test_a_survey_without_a_pass_dwell_is_refused(self):
        from nimbus.companion.control import SURVEY_NEEDS_DWELL_REASON

        assert validate_params(
            "roi_study", dict(POINTS, dwell_survey=True)
        ) == SURVEY_NEEDS_DWELL_REASON
        # Off, and the field is simply not needed.
        assert validate_params("roi_study", dict(POINTS)) is None

    def test_a_verdict_is_one_of_two_words(self):
        for verdict in ("pass", "accept"):
            assert validate_params(
                "roi_study_continue",
                {"survey_verdict": verdict, "passes": 1}) is None
        reason = validate_params(
            "roi_study_continue", {"survey_verdict": "yes", "passes": 1})
        assert reason is not None and "survey_verdict must be one of" in reason


class TestDwellSurveyPhase:
    @pytest.fixture(autouse=True)
    def _archive_stack(self):
        pytest.importorskip("zarr", reason="the working store needs zarr>=3")
        pytest.importorskip("h5py")

    def test_the_run_parks_on_the_first_region_with_what_is_on_offer(
        self, module, tmp_path
    ):
        session = _Session(module, tmp_path)
        session.run("roi_study", **SURVEY)
        _cmd_id, status, reason = session.run("roi_study_continue")

        assert status == "done" and "surveying the dwell" in reason
        assert _statuses(session.view)[-3:] == [
            "confirmed", "surveying", "dwell_survey"]
        parked = _roi_states(session.view)[-1]
        assert parked == {
            "kind": "roi_study", "study": session.study_id(),
            "pass": "setup", "status": "dwell_survey", "i": 1, "n": 2,
            "survey_dwell_s": 0.001, "passes": 1,
            "effective_dwell_s": 0.001, "next_dwell_s": 0.002,
            "max_passes": 60000,
            "run_ids": [session.state.study["survey_runs"][0]],
            "ask": "survey_verdict", "verdicts": ["pass", "accept"],
        }
        assert session.state.study["phase"] == "dwell_survey"

    def test_every_pass_is_an_ordinary_archived_map_run(self, module, tmp_path):
        session = _Session(module, tmp_path)
        session.run("roi_study", **SURVEY)
        session.run("roi_study_continue")
        _cmd_id, status, reason = session.run(
            "roi_study_continue", survey_verdict="pass", passes=1)

        assert status == "done" and "survey pass 2" in reason
        runs = list(session.state.study["survey_runs"])
        assert len(runs) == 2 and runs[0] != runs[1]
        parked = _roi_states(session.view)[-1]
        assert (parked["passes"], parked["effective_dwell_s"]) == (2, 0.002)
        assert parked["run_ids"] == runs

        notes = _map_notes(tmp_path)
        assert set(runs) <= set(notes)
        assert notes[runs[0]] == "eds_map|roi_01/02 survey pass 01"
        assert notes[runs[1]] == "eds_map|roi_01/02 survey pass 02"
        # Nothing is mapped at the batch dwell yet; both passes were cheap.
        assert _eds_dwells(session) == [0.001]

    def test_accept_locks_the_accumulated_dwell_on_every_region(
        self, module, tmp_path
    ):
        session = _Session(module, tmp_path)
        session.run("roi_study", **SURVEY)
        session.run("roi_study_continue")
        session.run("roi_study_continue", survey_verdict="pass", passes=1)
        _cmd_id, status, reason = session.run(
            "roi_study_continue", survey_verdict="accept", passes=2)

        assert status == "done" and "the batch maps at 0.002 s/px" in reason
        surveyed = [
            s for s in _roi_states(session.view) if s["status"] == "surveyed"]
        assert len(surveyed) == 1
        assert (surveyed[0]["locked"], surveyed[0]["passes"]) == (True, 2)
        assert surveyed[0]["eds_dwell_s"] == 0.002
        # The reference loop resumes at region 2.
        assert _statuses(session.view)[-1] == "awaiting"
        assert session.state.study["i"] == 1

        session.run("roi_study_continue")
        done = _roi_states(session.view)[-1]
        assert done["status"] == "done"
        assert done["locked_dwell_s"] == 0.002
        assert done["survey_dwell_s"] == 0.001
        assert done["eds_dwell_s"] == 0.002
        assert len(done["survey_run_ids"]) == 2
        # Two survey passes at the cheap dwell, then both regions' maps at the
        # locked one — region 1's map is a fresh single pass like every other.
        assert _eds_dwells(session) == [0.001, 0.002]
        assert len(done["run_ids"]) == 2 and None not in done["run_ids"]
        assert not set(done["run_ids"]) & set(done["survey_run_ids"])
        assert len(_runs(tmp_path)) == 5  # 2 passes + 2 maps + the manifest

    def test_the_locked_dwell_and_its_passes_reach_the_manifest(
        self, module, tmp_path
    ):
        import zarr

        from nimbus.runs.storage import MANIFEST_NAME

        session = _Session(module, tmp_path)
        session.run("roi_study", **SURVEY)
        session.run("roi_study_continue")
        session.run("roi_study_continue", survey_verdict="accept", passes=1)
        session.run("roi_study_continue")

        done = _roi_states(session.view)[-1]
        name = [
            n for n in _runs(tmp_path)
            if json.loads(
                (tmp_path / ARCHIVE_SAMPLE / n / MANIFEST_NAME).read_text()
            )["experiment"] == "roi_study"
        ][0]
        store = zarr.open_group(
            str(tmp_path / ARCHIVE_SAMPLE / name / "store.zarr"), mode="r")
        events = sorted(
            key for key in store["entry/measurement"].group_keys()
            if key.startswith("event_")
        )
        study = dict(store[f"entry/measurement/{events[0]}/nimbus_point"].attrs)
        assert study["_field_dwell_survey"] == 1
        assert study["_field_survey_dwell_s"] == 0.001
        assert study["_field_survey_passes"] == 1
        assert study["_field_dwell_locked"] == 1
        assert study["_field_locked_eds_dwell_s"] == 0.001
        assert study["_field_survey_run_ids"] == " ".join(
            done["survey_run_ids"])
        assert study["_field_default_eds_dwell_s"] == 0.001

        records = [
            dict(store[f"entry/measurement/{key}/nimbus_point"].attrs)
            for key in events[1:]
        ]
        assert [r["_field_eds_dwell_s"] for r in records] == [0.001, 0.001]

    def test_skipping_the_survey_leaves_the_wizard_dwell_alone(
        self, module, tmp_path
    ):
        session = _Session(module, tmp_path)
        session.run("roi_study", **SURVEY)
        session.run("roi_study_continue")
        _cmd_id, status, reason = session.run("roi_study_skip")

        assert status == "done" and "maps at 0.005 s/px" in reason
        surveyed = [
            s for s in _roi_states(session.view) if s["status"] == "surveyed"]
        assert len(surveyed) == 1 and surveyed[0]["locked"] is False
        assert session.state.study["locked_dwell_s"] is None
        # The region itself is not skipped — it was confirmed, and it keeps
        # its pose.
        assert session.state.study["skipped"] == [False, False]
        assert session.state.study["i"] == 1

        session.run("roi_study_continue")
        done = _roi_states(session.view)[-1]
        assert done["locked_dwell_s"] is None
        assert done["eds_dwell_s"] == 0.005
        assert len(done["survey_run_ids"]) == 1
        assert _eds_dwells(session) == [0.001, 0.005]
        assert None not in done["run_ids"]

    def test_an_abort_during_the_survey_still_archives_the_passes(
        self, module, tmp_path
    ):
        from nimbus.runs.storage import MANIFEST_NAME

        session = _Session(module, tmp_path)
        session.run("roi_study", **SURVEY)
        session.run("roi_study_continue")
        passes = list(session.state.study["survey_runs"])
        _cmd_id, status, reason = session.run("abort_workflow")

        assert status == "done" and "aborted at roi 1/2" in reason
        assert session.state.study is None
        runs = _runs(tmp_path)
        assert set(passes) < set(runs) and len(runs) == 2
        study = [n for n in runs if n not in passes][0]
        assert json.loads(
            (tmp_path / ARCHIVE_SAMPLE / study / MANIFEST_NAME).read_text()
        )["experiment"] == "roi_study"

    def test_a_failed_pass_hands_the_survey_back_rather_than_the_study(
        self, module, tmp_path
    ):
        session = _Session(module, tmp_path, scope=RoiScope())
        session.run("roi_study", **SURVEY)
        session.scope.raises_on = "acquire_eds"
        session.run("roi_study_continue")

        assert session.state.study["phase"] == "dwell_survey"
        assert session.state.study["survey_runs"] == []
        errors = [
            s for s in _roi_states(session.view) if s["status"] == "error"]
        assert errors and "themis_server rejected" in errors[-1]["reason"]

        session.scope.raises_on = None
        _cmd_id, status, _reason = session.run(
            "roi_study_continue", survey_verdict="pass", passes=0)
        assert status == "done"
        assert len(session.state.study["survey_runs"]) == 1
        assert session.state.study["phase"] == "dwell_survey"


class TestDwellSurveyRefusals:
    @pytest.fixture(autouse=True)
    def _archive_stack(self):
        pytest.importorskip("zarr", reason="the working store needs zarr>=3")
        pytest.importorskip("h5py")

    def _parked(self, module, tmp_path):
        session = _Session(module, tmp_path)
        session.run("roi_study", **SURVEY)
        session.run("roi_study_continue")
        assert session.state.study["phase"] == "dwell_survey"
        return session

    def test_a_bare_continue_is_told_the_survey_wants_a_verdict(
        self, module, tmp_path
    ):
        from nimbus.companion.attend import ROI_SURVEY_NEEDS_VERDICT_REASON

        session = self._parked(module, tmp_path)
        _cmd_id, status, reason = session.run("roi_study_continue")
        assert (status, reason) == (
            "rejected", ROI_SURVEY_NEEDS_VERDICT_REASON)
        assert session.state.study["phase"] == "dwell_survey"

    def test_accepting_before_any_pass_would_lock_a_dwell_of_zero(
        self, module, tmp_path
    ):
        from nimbus.companion.attend import ROI_SURVEY_NEEDS_A_PASS_REASON

        session = _Session(module, tmp_path)
        session.run("roi_study", **SURVEY)
        session.scope.raises_on = "acquire_eds"
        session.run("roi_study_continue")
        _cmd_id, status, reason = session.run(
            "roi_study_continue", survey_verdict="accept", passes=0)

        assert (status, reason) == ("rejected", ROI_SURVEY_NEEDS_A_PASS_REASON)
        assert session.state.study["locked_dwell_s"] is None

    def test_a_verdict_outside_the_phase_has_nothing_to_answer(
        self, module, tmp_path
    ):
        from nimbus.companion.attend import ROI_SURVEY_NOT_AWAITING_REASON

        session = _Session(module, tmp_path)
        session.run("roi_study", **TWO, scan_w=4, scan_h=4, eds_dwell_s=0.005)
        _cmd_id, status, reason = session.run(
            "roi_study_continue", survey_verdict="accept", passes=0)

        assert (status, reason) == ("rejected", ROI_SURVEY_NOT_AWAITING_REASON)
        assert session.state.study["i"] == 0

    def test_a_verdict_names_the_region_it_is_looking_at(
        self, module, tmp_path
    ):
        session = self._parked(module, tmp_path)
        _cmd_id, status, reason = session.run(
            "roi_study_continue", survey_verdict="pass", passes=1, i=2)

        assert status == "rejected" and "look, then act" in reason
        assert session.state.study["survey_runs"] != []
        assert len(session.state.study["survey_runs"]) == 1

    def test_a_per_region_dwell_is_refused_once_the_batch_is_locked(
        self, module, tmp_path
    ):
        from nimbus.companion.attend import ROI_SURVEY_LOCKED_REASON

        session = self._parked(module, tmp_path)
        session.run("roi_study_continue", survey_verdict="accept", passes=1)
        _cmd_id, status, reason = session.run(
            "roi_study_continue", eds_dwell_s=0.05)

        assert (status, reason) == ("rejected", ROI_SURVEY_LOCKED_REASON)
        assert session.state.study["eds_dwell_s"] == 0.001


class TestDwellSurveyDefaultOff:
    @pytest.fixture(autouse=True)
    def _archive_stack(self):
        pytest.importorskip("zarr", reason="the working store needs zarr>=3")
        pytest.importorskip("h5py")

    def _walk(self, module, tmp_path, **extra):
        session = _Session(module, tmp_path)
        session.run("roi_study", **TWO, scan_w=4, scan_h=4, eds_dwell_s=0.005,
                    **extra)
        session.run("roi_study_continue")
        session.run("roi_study_continue")
        return session

    def test_a_run_without_the_toggle_publishes_what_it_always_did(
        self, module, tmp_path
    ):
        session = self._walk(module, tmp_path)
        states = _roi_states(session.view)
        assert "dwell_survey" not in _statuses(session.view)
        assert not [
            key for state in states for key in state if key.startswith("survey")
        ]
        assert "locked_dwell_s" not in states[-1]
        assert _eds_dwells(session) == [0.005]

    def test_the_toggle_off_is_the_same_run_as_no_toggle_at_all(
        self, module, tmp_path
    ):
        plain = _roi_states(self._walk(module, tmp_path).view)
        off = _roi_states(
            self._walk(module, tmp_path / "off", dwell_survey=False).view)
        for one, other in zip(plain, off):
            assert {k: v for k, v in one.items() if k not in
                    ("study", "run_id", "run_ids")} == {
                k: v for k, v in other.items() if k not in
                ("study", "run_id", "run_ids")}


class TestDwellSurveyMidPass:
    @pytest.fixture(autouse=True)
    def _archive_stack(self):
        pytest.importorskip("zarr", reason="the working store needs zarr>=3")
        pytest.importorskip("h5py")

    def test_a_verdict_sent_while_a_pass_is_running_waits_for_it(
        self, module, tmp_path
    ):
        from nimbus.companion.attend import ROI_SURVEY_RUNNING_REASON

        session = _Session(module, tmp_path)
        session.run("roi_study", **SURVEY)
        session.run("roi_study_continue", pump=False)
        assert session.state.study["phase"] == "surveying"

        for kind in ("roi_study_continue", "roi_study_skip"):
            _cmd_id, status, reason = session.run(kind, pump=False)
            assert (status, reason) == ("rejected", ROI_SURVEY_RUNNING_REASON)
        assert session.state.study["survey_runs"] == []

        session.drain()
        assert session.state.study["phase"] == "dwell_survey"
        assert len(session.state.study["survey_runs"]) == 1


class TestDwellSurveyLookThenAct:
    @pytest.fixture(autouse=True)
    def _archive_stack(self):
        pytest.importorskip("zarr", reason="the working store needs zarr>=3")
        pytest.importorskip("h5py")

    def test_a_verdict_must_name_the_pass_count_it_was_formed_on(self):
        from nimbus.companion.control import SURVEY_NEEDS_PASSES_REASON

        assert validate_params(
            "roi_study_continue", {"survey_verdict": "accept"}
        ) == SURVEY_NEEDS_PASSES_REASON
        reason = validate_params(
            "roi_study_continue", {"survey_verdict": "accept", "passes": 1.5})
        assert reason is not None and "passes must be an integer" in reason
        reason = validate_params(
            "roi_study_continue", {"survey_verdict": "accept", "passes": -1})
        assert reason is not None and "passes must be 0 or greater" in reason

    def test_a_verdict_formed_on_a_stale_count_is_refused(
        self, module, tmp_path
    ):
        session = _Session(module, tmp_path)
        session.run("roi_study", **SURVEY)
        session.run("roi_study_continue")
        session.run("roi_study_continue", survey_verdict="pass", passes=1)
        assert len(session.state.study["survey_runs"]) == 2

        # The card the operator was looking at said one pass.
        _cmd_id, status, reason = session.run(
            "roi_study_continue", survey_verdict="accept", passes=1)
        assert (status, reason) == (
            "rejected", "the survey is at pass 2, not pass 1 — look, then act")
        assert session.state.study["locked_dwell_s"] is None

        _cmd_id, status, _reason = session.run(
            "roi_study_continue", survey_verdict="accept", passes=2)
        assert status == "done"
        assert session.state.study["locked_dwell_s"] == 0.002

    def test_a_pass_queued_behind_a_pass_cannot_double_map(
        self, module, tmp_path
    ):
        session = _Session(module, tmp_path)
        session.run("roi_study", **SURVEY)
        session.run("roi_study_continue")
        maps = len(session.calls("acquire_eds"))

        # Both were formed on the same card; only the first is answerable.
        first = session.run("roi_study_continue", survey_verdict="pass",
                            passes=1)
        second = session.run("roi_study_continue", survey_verdict="pass",
                             passes=1)
        assert first[1] == "done" and second[1] == "rejected"
        assert "look, then act" in second[2]
        assert len(session.state.study["survey_runs"]) == 2
        assert len(session.calls("acquire_eds")) == maps + 16

    def test_a_displaced_region_is_recentred_before_another_pass(
        self, module, tmp_path
    ):
        from nimbus.companion.attend import ROI_STUDY_STALLED_REASON

        session = _Session(module, tmp_path)
        session.run("roi_study", **SURVEY)
        session.run("roi_study_continue")
        session.state.study["centred"] = False
        maps = len(session.calls("acquire_eds"))

        for verdict in ("pass", "accept"):
            _cmd_id, status, reason = session.run(
                "roi_study_continue", survey_verdict=verdict, passes=1)
            assert (status, reason) == ("rejected", ROI_STUDY_STALLED_REASON)
        assert len(session.calls("acquire_eds")) == maps
        assert session.state.study["locked_dwell_s"] is None


class TestDwellSurveyDwellCeiling:
    @pytest.fixture(autouse=True)
    def _archive_stack(self):
        pytest.importorskip("zarr", reason="the working store needs zarr>=3")
        pytest.importorskip("h5py")

    def test_the_card_says_how_many_passes_can_still_be_locked(
        self, module, tmp_path
    ):
        session = _Session(module, tmp_path)
        session.run("roi_study", **dict(SURVEY, survey_dwell_s=25.0))
        session.run("roi_study_continue")

        parked = _roi_states(session.view)[-1]
        assert parked["max_passes"] == 2
        assert parked["next_dwell_s"] == 50.0

    def test_accepting_past_the_map_ceiling_is_refused(self, module, tmp_path):
        from nimbus.companion.control import EDS_MAP_DWELL_RANGE

        _low, high = EDS_MAP_DWELL_RANGE
        session = _Session(module, tmp_path)
        session.run("roi_study", **dict(SURVEY, survey_dwell_s=25.0))
        session.run("roi_study_continue")
        session.run("roi_study_continue", survey_verdict="pass", passes=1)
        # Two passes still lock; the third puts 75 s/px past the ceiling.
        session.run("roi_study_continue", survey_verdict="pass", passes=2)
        assert len(session.state.study["survey_runs"]) == 3

        _cmd_id, status, reason = session.run(
            "roi_study_continue", survey_verdict="accept", passes=3)
        assert status == "rejected"
        assert f"{float(high):g} s/px a map may be asked for" in reason
        assert "at most 2 passes" in reason
        assert session.state.study["locked_dwell_s"] is None
        assert session.state.study["phase"] == "dwell_survey"

    def test_a_locked_dwell_is_one_a_map_would_accept(self, module, tmp_path):
        session = _Session(module, tmp_path)
        session.run("roi_study", **dict(SURVEY, survey_dwell_s=25.0))
        session.run("roi_study_continue")
        session.run("roi_study_continue", survey_verdict="pass", passes=1)
        session.run("roi_study_continue", survey_verdict="accept", passes=2)

        locked = session.state.study["eds_dwell_s"]
        assert locked == 50.0
        assert validate_params(
            "eds_map",
            {"x0_px": 0.0, "y0_px": 0.0, "x1_px": 8.0, "y1_px": 8.0,
             "eds_dwell_s": locked},
        ) is None


class TestDwellSurveyLiveViewAndSkip:
    @pytest.fixture(autouse=True)
    def _archive_stack(self):
        pytest.importorskip("zarr", reason="the working store needs zarr>=3")
        pytest.importorskip("h5py")

    def test_a_failed_pass_hands_back_a_live_screen(self, module, tmp_path):
        session = _Session(module, tmp_path)
        session.run("roi_study", **SURVEY)
        session.scope.raises_on = "acquire_eds"
        session.run("roi_study_continue")

        assert session.state.study["phase"] == "dwell_survey"
        assert session.state.live is True
        assert session.state.blanked is False

    def test_a_good_pass_hands_back_a_live_screen(self, module, tmp_path):
        session = _Session(module, tmp_path)
        session.run("roi_study", **SURVEY)
        session.run("roi_study_continue")

        assert session.state.live is True
        assert session.state.blanked is False

    def test_skipping_drops_region_ones_survey_era_dwell(
        self, module, tmp_path
    ):
        session = _Session(module, tmp_path)
        session.run("roi_study", **SURVEY)
        # The confirm that opened the survey carried a dwell of its own.
        session.run("roi_study_continue", eds_dwell_s=0.05)
        assert session.state.study["effective"][0]["eds_dwell_s"] == 0.05

        session.run("roi_study_skip")
        assert session.state.study["effective"][0]["eds_dwell_s"] == 0.005

        session.run("roi_study_continue")
        done = _roi_states(session.view)[-1]
        assert done["eds_dwell_s"] == 0.005
        # One cheap survey pass, then both regions at the wizard dwell.
        assert _eds_dwells(session) == [0.001, 0.005]

    def test_a_per_region_dwell_after_the_skip_is_still_honoured(
        self, module, tmp_path
    ):
        session = _Session(module, tmp_path)
        session.run("roi_study", **SURVEY)
        session.run("roi_study_continue")
        session.run("roi_study_skip")
        session.run("roi_study_continue", eds_dwell_s=0.05)

        done = _roi_states(session.view)[-1]
        assert done["status"] == "done" and done["eds_dwell_s"] == 0.005
        # The survey pass, region 1 at the wizard dwell, region 2 at its own.
        assert _eds_dwells(session) == [0.001, 0.005, 0.05]
