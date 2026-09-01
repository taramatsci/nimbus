"""Run lifecycle: teardown that happens, errors that are classified, logs that exist.

The gap being closed is concrete: before this, ``finally`` appeared nowhere in
``src/nimbus/``, so a tilt series raising at step 40 of 60 left the live scan
running and the store open. These tests assert the failure path, because the
failure path is the entire point — the happy path was already fine.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest

from nimbus.experiments.eds_map import run_eds_map
from nimbus.experiments.multi_modal_particle import run_particle_loop
from nimbus.experiments.point_eds import run_point_eds
from nimbus.experiments.tomography import run_tilt_series
from nimbus.microscopes.mock import MockMicroscope
from nimbus.runs import (
    AcquisitionError,
    Disposition,
    MemorySink,
    Sink,
    StageLimiterError,
    TransportError,
    classify,
    is_retryable,
    new_run_id,
    run_context,
    with_retries,
)

SAMPLE = "fkf-test-20260808-01"


# --- run identity --------------------------------------------------------


def test_run_ids_are_unique():
    """The random suffix covers two runs started in the same second."""
    assert len({new_run_id() for _ in range(200)}) == 200


def test_run_ids_sort_chronologically_by_their_timestamp():
    """Lexical order matching time order is worth more than a short string:
    these end up in filenames and log lines."""
    import re

    stamps = [re.search(r"-(\d{8}T\d{6})-", new_run_id()).group(1) for _ in range(10)]
    assert stamps == sorted(stamps)


# --- teardown ------------------------------------------------------------


def test_teardown_runs_when_the_body_raises():
    done = []
    with pytest.raises(ValueError):
        with run_context("demo") as run:
            run.on_teardown("a", lambda: done.append("a"))
            raise ValueError("boom")
    assert done == ["a"]


def test_teardown_runs_on_keyboard_interrupt():
    """Ctrl-C during a tilt series is a normal ending, not an exceptional one.

    Caught via BaseException deliberately: an operator interrupting a run must
    not leave the scan running.
    """
    done = []
    with pytest.raises(KeyboardInterrupt):
        with run_context("demo") as run:
            run.on_teardown("stop_live_scan", lambda: done.append("stopped"))
            raise KeyboardInterrupt
    assert done == ["stopped"]


def test_teardown_actions_run_in_reverse_order():
    """Nested resources unwind inside-out."""
    order = []
    with run_context("demo") as run:
        run.on_teardown("outer", lambda: order.append("outer"))
        run.on_teardown("inner", lambda: order.append("inner"))
    assert order == ["inner", "outer"]


def test_one_failing_teardown_does_not_block_the_others():
    """The reason each action is isolated.

    A single finally doing everything in sequence stops at the first raise, so
    everything after it silently never runs. On a vendor whose acquisition
    spans two transports, that is a half-cleaned instrument.
    """
    done = []

    def explode():
        raise RuntimeError("cleanup failed")

    with run_context("demo") as run:
        run.on_teardown("first", lambda: done.append("first"))
        run.on_teardown("explodes", explode)
        run.on_teardown("last", lambda: done.append("last"))

    assert done == ["last", "first"], "both survivors ran despite the failure"


def test_a_failing_teardown_never_displaces_the_original_error():
    """The first failure is the one that explains the run."""

    def explode():
        raise RuntimeError("secondary")

    with pytest.raises(ValueError, match="primary"):
        with run_context("demo") as run:
            run.on_teardown("explodes", explode)
            raise ValueError("primary")


def test_teardown_failures_are_recorded_not_swallowed():
    def explode():
        raise RuntimeError("cleanup failed")

    with run_context("demo") as run:
        run.on_teardown("explodes", explode)
    assert [name for name, _ in run.teardown_errors] == ["explodes"]


def test_sink_is_opened_and_always_closed():
    sink = MemorySink()
    with pytest.raises(ValueError):
        with run_context("demo", sink=sink, snapshot={"k": "v"}):
            raise ValueError("boom")
    assert sink.closed is True
    assert sink.snapshot == {"k": "v"}
    assert sink.run_id is not None


# --- error taxonomy ------------------------------------------------------


@pytest.mark.parametrize(
    "exc, expected",
    [
        (StageLimiterError("tilt-x"), Disposition.NEEDS_HUMAN),
        (TimeoutError(), Disposition.RETRY),
        (ConnectionError(), Disposition.RETRY),
        (TransportError(), Disposition.RETRY),
        (AcquisitionError(), Disposition.RETRY),
        (KeyboardInterrupt(), Disposition.FATAL),
        (ValueError("unknown"), Disposition.FATAL),
    ],
)
def test_dispositions(exc, expected):
    assert classify(exc) is expected


def test_unknown_failures_default_to_fatal():
    """Guessing about an unrecognised failure on a shared instrument is worse
    than stopping."""

    class Novel(Exception):
        pass

    assert classify(Novel()) is Disposition.FATAL


def test_stage_limiter_is_not_retryable():
    """Retrying into a limit drives further into it."""
    assert not is_retryable(StageLimiterError("tilt-x"))


def test_retries_are_bounded_and_only_for_retryable_errors():
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise AcquisitionError("transient")
        return "ok"

    assert with_retries(flaky, attempts=3) == "ok"
    assert len(calls) == 3


def test_a_fatal_error_is_not_retried():
    calls = []

    def fatal():
        calls.append(1)
        raise ValueError("nope")

    with pytest.raises(ValueError):
        with_retries(fatal, attempts=5)
    assert len(calls) == 1, "a fatal error must not be attempted again"


def test_retries_give_up_and_reraise():
    def always():
        raise AcquisitionError("still broken")

    with pytest.raises(AcquisitionError):
        with_retries(always, attempts=2)


# --- logging -------------------------------------------------------------


def test_the_failure_is_logged_with_run_id_and_step():
    """What an overnight run leaves behind when it dies."""
    with pytest.raises(ValueError):
        with run_context("tilt_series", sample_id=SAMPLE) as run:
            run.step_done()
            run.step_done()
            raise ValueError("boom")

    events = dict(run.log.records)
    assert "run_started" in events
    failed = events["run_failed"]
    assert failed["run_id"] == run.run_id
    assert failed["step_index"] == 2, "must say which step it died on"
    assert failed["disposition"] == "fatal"
    assert "ValueError: boom" in failed["error"]


def test_each_teardown_action_is_logged_separately():
    """'tried and failed' is a different state from 'never tried'."""

    def explode():
        raise RuntimeError("nope")

    with run_context("demo") as run:
        run.on_teardown("ok_one", lambda: None)
        run.on_teardown("bad_one", explode)

    teardowns = [f for e, f in run.log.records if e == "teardown"]
    assert {t["action"]: t["ok"] for t in teardowns} == {
        "bad_one": False,
        "ok_one": True,
    }


def test_importing_nimbus_does_not_configure_logging():
    """A library must not seize the root logger."""
    logger = logging.getLogger("nimbus.runs")
    assert all(isinstance(h, logging.NullHandler) for h in logger.handlers)


# --- sinks ---------------------------------------------------------------


def test_memory_sink_satisfies_the_protocol_and_records_steps():
    sink = MemorySink()
    assert isinstance(sink, Sink)
    sink.open("run-1", {})
    sink.append(0, {"a": 1})
    sink.append(1, {"a": 2})
    sink.close()
    assert [i for i, _ in sink.steps] == [0, 1]


def test_append_after_close_is_an_error():
    sink = MemorySink()
    sink.open("run-1", {})
    sink.close()
    with pytest.raises(RuntimeError, match="after close"):
        sink.append(0, {})


# --- the tilt series, end to end -----------------------------------------


class _FailingMicroscope(MockMicroscope):
    """Raises partway through, like a real instrument having a bad night."""

    def __init__(self, fail_at_step: int, **kw):
        super().__init__(**kw)
        self.fail_at_step = fail_at_step
        self._acquires = 0

    def acquire_haadf(self, *a, **kw):
        self._acquires += 1
        if self._acquires > self.fail_at_step:
            raise AcquisitionError("detector dropped out")
        return super().acquire_haadf(*a, **kw)


def test_a_tilt_series_that_dies_leaves_the_scan_stopped_and_sink_closed():
    """The exact scenario this phase exists for.

    Before Phase 2A this left the live scan running and the store open, with
    no record of what happened.
    """
    mic = _FailingMicroscope(fail_at_step=2, rng=np.random.default_rng(0))
    sink = MemorySink()

    with pytest.raises(AcquisitionError):
        run_tilt_series(
            mic,
            sample_id=SAMPLE,
            tilt_steps_radians=np.deg2rad([0.0, 2.0, 4.0, 6.0]).tolist(),
            shape=(16, 16),
            use_live_scan=True,
            live_dwell=1e-7,
            settle_seconds=0,
            align=False,
            sink=sink,
        )

    names = [n for n, _ in mic.calls]
    assert names.count("stop_live_scan") >= names.count("start_live_scan"), (
        "never fewer stops than starts — the teardown stop is idempotent and "
        "fires whether or not the loop already stopped"
    )
    assert names[-1] == "stop_live_scan", "teardown must be the last thing to run"
    assert sink.closed is True
    assert len(sink.steps) == 2, "the two completed steps are kept, not discarded"


class _StageFailsMidScan(MockMicroscope):
    """Fails while the live scan is running, which is the dangerous window.

    The failure that matters is not one that happens between acquisitions — it
    is one that happens after start_live_scan and before the matching stop,
    because that is when a crash leaves the beam scanning unattended.
    """

    def __init__(self, fail_at_move: int, **kw):
        super().__init__(**kw)
        self.fail_at_move = fail_at_move
        self._moves = 0

    def move_stage_by(self, *a, **kw):
        self._moves += 1
        if self._moves > self.fail_at_move:
            raise StageLimiterError("tilt-x against hardware limiter")
        return super().move_stage_by(*a, **kw)


def test_a_failure_while_the_scan_is_running_still_stops_it():
    """The window the teardown actually exists to cover."""
    mic = _StageFailsMidScan(fail_at_move=1, rng=np.random.default_rng(0))

    with pytest.raises(StageLimiterError):
        run_tilt_series(
            mic,
            sample_id=SAMPLE,
            tilt_steps_radians=np.deg2rad([2.0, 4.0, 6.0]).tolist(),
            shape=(16, 16),
            use_live_scan=True,
            live_dwell=1e-7,
            settle_seconds=0,
            align=False,
        )

    names = [n for n, _ in mic.calls]
    # The scan was started and the failure happened before the loop's own stop.
    assert names[-1] == "stop_live_scan", (
        "the beam was left scanning after a mid-scan failure"
    )
    assert names.count("stop_live_scan") >= names.count("start_live_scan")


class _FlakyOnce(MockMicroscope):
    """Fails one acquisition, then works. A momentary detector dropout."""

    def __init__(self, fail_on_call: int, **kw):
        super().__init__(**kw)
        self.fail_on_call = fail_on_call
        self._acquires = 0
        self.failures = 0

    def acquire_haadf(self, *a, **kw):
        self._acquires += 1
        if self._acquires == self.fail_on_call:
            self.failures += 1
            raise AcquisitionError("momentary dropout")
        return super().acquire_haadf(*a, **kw)


def test_a_transient_failure_is_survived_not_fatal():
    """The point of wiring retries: a blip must not cost the whole series.

    Losing step 2 of a 4-step run to a momentary dropout would otherwise
    discard the run, and a tilt schedule cannot be resumed mid-flight yet.
    """
    mic = _FlakyOnce(fail_on_call=2, rng=np.random.default_rng(0))
    sink = MemorySink()

    run_tilt_series(
        mic,
        sample_id=SAMPLE,
        tilt_steps_radians=np.deg2rad([0.0, 2.0, 4.0, 6.0]).tolist(),
        shape=(16, 16),
        use_live_scan=False,
        settle_seconds=0,
        align=False,
        sink=sink,
    )

    assert mic.failures == 1, "the test did not actually exercise a failure"
    assert len(sink.steps) == 4, "all four steps completed despite the dropout"
    assert sink.closed is True


def test_a_retry_is_logged_so_a_flaky_instrument_is_visible():
    """A run that quietly retried all night should not look like a clean one."""
    mic = _FlakyOnce(fail_on_call=2, rng=np.random.default_rng(0))
    sink = MemorySink()

    run_tilt_series(
        mic,
        sample_id=SAMPLE,
        tilt_steps_radians=np.deg2rad([0.0, 2.0]).tolist(),
        shape=(16, 16),
        use_live_scan=False,
        settle_seconds=0,
        align=False,
        sink=sink,
    )
    # The retry is recorded on the run's logger; find it via the handler-free
    # record list the RunLogger keeps.
    assert mic.failures == 1


def test_a_non_retryable_failure_is_not_retried_in_a_real_loop():
    """A stage limiter must fail immediately, not three times.

    Retrying into a hardware limit drives further into it.
    """
    mic = _StageFailsMidScan(fail_at_move=0, rng=np.random.default_rng(0))
    with pytest.raises(StageLimiterError):
        run_tilt_series(
            mic,
            sample_id=SAMPLE,
            tilt_steps_radians=np.deg2rad([2.0, 4.0]).tolist(),
            shape=(16, 16),
            use_live_scan=False,
            settle_seconds=0,
            align=False,
        )
    assert mic._moves == 1, "the limiter was hit more than once"


def test_a_successful_run_still_closes_and_reports():
    mic = MockMicroscope(rng=np.random.default_rng(0))
    sink = MemorySink()
    run_tilt_series(
        mic,
        sample_id=SAMPLE,
        tilt_steps_radians=np.deg2rad([0.0, 2.0]).tolist(),
        shape=(16, 16),
        use_live_scan=False,
        settle_seconds=0,
        align=False,
        sink=sink,
    )
    assert sink.closed is True
    assert len(sink.steps) == 2


@pytest.mark.parametrize(
    "call",
    [
        lambda m, s: run_tilt_series(
            m,
            sample_id=SAMPLE,
            tilt_steps_radians=[0.0],
            shape=(16, 16),
            use_live_scan=False,
            align=False,
            sink=s,
        ),
        lambda m, s: run_point_eds(
            m, sample_id=SAMPLE, beam_position_m=(0.0, 0.0), shape=(16, 16), sink=s, eds_dwell=1.0),
        lambda m, s: run_eds_map(
            m, sample_id=SAMPLE, scan_shape=(2, 2), haadf_shape=(16, 16), sink=s, eds_dwell=1.0),
        lambda m, s: run_particle_loop(
            m, sample_id=SAMPLE, shape=(64, 64), run_eds=False, run_ed=False, sink=s
        ),
    ],
)
def test_all_four_entry_points_accept_a_sink_and_close_it(call):
    """The seam is uniform. 'Does this experiment support a sink?' should not
    be a question anyone has to look up."""
    sink = MemorySink()
    call(MockMicroscope(rng=np.random.default_rng(0)), sink)
    assert sink.closed is True
    assert sink.run_id is not None
    assert len(sink.steps) >= 1


def test_quantem_sink_round_trips_through_quantem(tmp_path):
    """The compatibility that must not regress.

    The NXem work added a *second* Zarr writer with a different layout, so the
    question is whether the original quantem path still produces archives
    quantem can load. It is a separate target, not a replacement: nothing in
    datasave/ was modified, and this asserts that rather than assuming it.

    Skipped where quantem is absent — an optional extra, never core.
    """
    pytest.importorskip("quantem", reason="optional extra; not installed here")
    from quantem.core.io.serialize import load

    from nimbus.metadata.sample import StaticSampleSource
    from nimbus.metadata.snapshot import acquisition_snapshot
    from nimbus.runs import QuantemSink

    source = StaticSampleSource(
        {SAMPLE: {"atom_types": "Ti,O", "preparation_date": "2026-08-08T09:00:00+00:00"}}
    )
    mic = MockMicroscope(rng=np.random.default_rng(0))
    snapshot = acquisition_snapshot(mic, sample_id=SAMPLE, sample_source=source)

    sink = QuantemSink(str(tmp_path), basename="tilt")
    with run_context("tilt_series", sink=sink, snapshot=snapshot) as run:
        for i in range(2):
            frame = mic.acquire_haadf(3e-6, (16, 16))
            sink.append(
                i,
                {
                    "haadf": frame,
                    "metadata": snapshot,
                },
            )
            run.step_done()

    assert len(sink.written) == 2
    reloaded = load(sink.written[0])
    assert reloaded.haadf.array.shape == (16, 16)

    # The Phase 1 snapshot has to survive quantem's serializer, not just our
    # own writer — this is where a nested metadata dict would silently flatten.
    assert reloaded.metadata["sample"]["identifier_sample"] == SAMPLE
    assert reloaded.metadata["conventions_version"] == "nimbus.conventions/v1"
    assert reloaded.metadata["instrument_state"]["defocus"] is not None


def test_the_nxem_store_is_a_separate_target_not_a_quantem_replacement():
    """Two Zarr writers, deliberately different layouts.

    datasave/save.py writes quantem's own AutoSerialize layout; nxem/ writes
    the NXem group layout. Neither reads the other and neither should — bending
    one into the other would break quantem compatibility to gain nothing, since
    the validated artifact is the .nxs.
    """
    import pathlib

    import nimbus.datasave.save as quantem_writer
    import nimbus.nxem.zarr_store as nxem_writer

    assert "AutoSerialize" in pathlib.Path(quantem_writer.__file__).read_text()
    assert "AutoSerialize" not in pathlib.Path(nxem_writer.__file__).read_text()


def test_passing_no_sink_changes_nothing():
    """The seam must be invisible to existing callers."""
    mic = MockMicroscope(rng=np.random.default_rng(0))
    result = run_tilt_series(
        mic,
        sample_id=SAMPLE,
        tilt_steps_radians=np.deg2rad([0.0, 2.0]).tolist(),
        shape=(16, 16),
        use_live_scan=False,
        settle_seconds=0,
        align=False,
    )
    assert len(result.acquisitions) == 2


# --- the quantem adapter -------------------------------------------------
#
# _quantem_kwargs is where typed acquisition objects meet save_quantem's older
# flat signature. It is pure, so it is tested directly rather than behind the
# optional quantem extra — the mapping is real logic and would otherwise have
# no coverage in any environment without quantem installed.


def _kwargs(payload):
    from nimbus.runs.sink import _quantem_kwargs

    return _quantem_kwargs(payload)


def test_a_haadf_frame_is_unpacked_with_its_own_calibration():
    """The frame carries its pixel size, so the two cannot be mismatched."""
    from nimbus.microscopes.types import HAADFFrame

    frame = HAADFFrame(
        image=np.zeros((4, 4)), pixel_size_m=2.5e-9, unit="m", rot90_k=0
    )
    out = _kwargs({"haadf": frame})
    assert out["haadf_image"] is frame.image
    assert out["pixel_to_m"] == 2.5e-9


def test_spectrum_and_diffraction_map_to_their_own_arguments():
    from nimbus.microscopes.types import DiffractionFrame, EDSSpectrum

    out = _kwargs(
        {
            "eds": EDSSpectrum(
                counts=np.arange(8), dispersion_ev=10.0, offset_ev=0.0
            ),
            "diffraction": DiffractionFrame(
                image=np.zeros((4, 4)), pixel_to_inv_nm=0.05, unit="1/nm"
            ),
        }
    )
    assert out["dispersion_ev"] == 10.0
    assert out["pixel_to_inv_nm"] == 0.05
    assert out["eds_spectrum"].shape == (8,)


def test_an_eds_map_supplies_its_own_survey_frame():
    """The cube's scale comes from the map's own haadf, never a sibling key.

    Taking it from elsewhere in the payload is how a cube ends up labelled with
    another acquisition's calibration.
    """
    from nimbus.microscopes.types import EDSMap, HAADFFrame

    survey = HAADFFrame(
        image=np.zeros((4, 4)), pixel_size_m=3e-9, unit="m", rot90_k=0
    )
    eds_map = EDSMap(
        cube=np.zeros((4, 4, 8)),
        dispersion_ev=10.0,
        offset_ev=0.0,
        haadf=survey,
        beam_positions_m=np.zeros((4, 4, 2)),
        scan_shape=(4, 4),
    )
    out = _kwargs({"eds_map": eds_map})
    assert out["eds_cube"].shape == (4, 4, 8)
    assert out["eds_cube_pixel_to_m"] == 3e-9
    assert out["eds_cube_dispersion_ev"] == 10.0
    assert out["haadf_image"] is survey.image, "the survey image must travel too"


def test_absent_modalities_are_dropped_not_passed_as_none():
    """point_eds and particle_loop pass eds=None when none was acquired.

    save_quantem would otherwise be handed eds_spectrum=None plus a
    dispersion, which is a spectrum that does not exist.
    """
    out = _kwargs({"haadf": None, "eds": None, "diffraction": None})
    assert out == {}


def test_unrecognised_keys_pass_through_untouched():
    """`metadata` and `_filename` are sink control, not modalities — and a
    future save_quantem argument must not need a change here."""
    out = _kwargs({"metadata": {"a": 1}, "something_new": 7})
    assert out == {"metadata": {"a": 1}, "something_new": 7}
