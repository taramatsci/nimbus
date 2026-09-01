"""Inline drift correction: an EDS map acquired band by band, realigned between.

A native map is one blocking ``AcquireSet`` over the whole grid, so nothing can
be corrected while it runs. Splitting the grid into row bands puts a moment
between them, and that moment is the ROI acquire pass's own measure-and-null:
one bracketed HAADF, a gated correlation against the reference the map started
from, one beam-shift correction.

None of this has run on a microscope. What is tested here is the arithmetic,
the wire shaping, and the orchestration against fakes — the hardware questions
(band cycling, whether a beam shift moves the next band's TIA positions) are on
the next session's checklist and the feature ships default-off.
"""

from __future__ import annotations

import numpy as np
import pytest

from nimbus.companion.attend import probe_capabilities
from nimbus.companion.control import (
    DRIFT_NEEDS_BANDS_REASON,
    DRIFT_NEEDS_CALIBRATION_REASON,
    validate_params,
)
from nimbus.experiments.eds_map import run_eds_map
from nimbus.microscopes.capabilities import BandedEDSMapper
from nimbus.microscopes.mock import MockMicroscope
from nimbus.microscopes.tfs.base import TFSMicroscopeBase
from nimbus.microscopes.transport import InProcessTransport
from nimbus.microscopes.types import EDSMap, EDSMapBand
from nimbus.runs.sink import MemorySink
from nimbus.servers.tfs.themis_server import _dispatch, eds_map_band_rows
from nimbus.workflows.drift import DRIFT_BAND_TARGET_S, band_bounds

from .test_roi_study import (  # noqa: F401 — `module` is a fixture
    ARCHIVE_SAMPLE,
    ShiftingScope,
    _Session,
    module,
)


# --- band arithmetic -------------------------------------------------------


class TestBandBounds:
    def test_bands_cover_every_row_exactly_once(self):
        bands = band_bounds(9, 32, 1.0, band_rows=4)
        assert bands == [(0, 4), (4, 8), (8, 9)]
        assert [r for start, end in bands for r in range(start, end)] == list(
            range(9)
        )

    def test_the_height_comes_from_the_target_duration(self):
        # 32 columns at 1 s is 32 s a row, so one row is all that fits in 45 s.
        assert band_bounds(4, 32, 1.0) == [(0, 1), (1, 2), (2, 3), (3, 4)]
        # 8 columns at 1 s is 8 s a row: five fit, and the sixth does not.
        assert band_bounds(10, 8, 1.0)[0] == (0, 5)
        assert band_bounds(10, 8, 1.0) == [(0, 5), (5, 10)]

    def test_a_row_that_overruns_the_target_alone_is_still_one_band(self):
        assert band_bounds(3, 64, DRIFT_BAND_TARGET_S) == [(0, 1), (1, 2), (2, 3)]

    def test_a_map_too_short_to_split_is_one_band(self):
        assert band_bounds(4, 4, 0.001) == [(0, 4)]
        assert band_bounds(4, 4, 0.0) == [(0, 4)]

    def test_a_band_taller_than_the_map_is_the_map(self):
        assert band_bounds(3, 4, 1.0, band_rows=100) == [(0, 3)]

    def test_nonsense_is_refused_rather_than_clamped(self):
        with pytest.raises(ValueError):
            band_bounds(0, 4, 1.0)
        with pytest.raises(ValueError):
            band_bounds(4, 4, 1.0, band_rows=0)


# --- server-side band shaping ---------------------------------------------
#
# The COM body cannot run off-hardware (Windows + TIA only), so what is
# reachable is the row-band arithmetic and the dispatch that carries a band
# request to it — the same level the rest of themis_server.py is tested at.


class TestServerBandRequest:
    def test_absent_bounds_are_the_whole_map(self):
        assert eds_map_band_rows(8) == (0, 8)
        assert eds_map_band_rows(8, 2) == (2, 8)
        assert eds_map_band_rows(8, None, 3) == (0, 3)

    def test_a_band_outside_the_grid_raises(self):
        for bad in ((0, 9), (-1, 4), (4, 4), (5, 2)):
            with pytest.raises(ValueError):
                eds_map_band_rows(8, *bad)

    def test_the_route_forwards_the_band_and_defaults_to_the_whole_map(self):
        seen: list[dict] = []

        class _Stub:
            def acquire_eds_map(self, *args, **kwargs):
                seen.append({"args": args, "kwargs": kwargs})
                return ("cube",)

        base = {
            "type": "eds_map", "scan_shape": (4, 4), "eds_dwell": 1.0,
            "haadf_dwell": 1e-5, "haadf_shape": (32, 32), "offset": (0.0, 0.0),
            "dispersion_number": 14, "spotnumber": 3,
        }
        _dispatch(_Stub(), dict(base))
        assert seen[-1]["kwargs"] == {
            "row_start": None, "row_end": None, "with_haadf": True
        }
        _dispatch(
            _Stub(),
            {**base, "row_start": 2, "row_end": 4, "with_haadf": False},
        )
        assert seen[-1]["kwargs"] == {
            "row_start": 2, "row_end": 4, "with_haadf": False
        }

    def test_every_exit_releases_the_series_the_link_and_the_spot_size(self):
        """A band that raises must not leave the next one wedged: the EDS setup
        is released on the failure path exactly as on the good one."""
        from nimbus.servers.tfs.themis_server import TIAControl

        released: list[str] = []

        class _Spectrum:
            def ClearSeries(self):
                released.append("series")

        class _AcqManager:
            IsAcquiring = False

            def Reset(self):
                pass

            def Stop(self):
                pass

            def unlinkAllSignals(self):
                released.append("unlink")

        class _Illumination:
            def __init__(self):
                self.SpotsizeIndex = 3

        class _Scope:
            acquire_eds_map = TIAControl.acquire_eds_map
            _release_eds_map = TIAControl._release_eds_map

            def __init__(self):
                self._ill = _Illumination()
                self._pr1 = _Spectrum()
                self._acq_manager = _AcqManager()

            def acquire_haadf(self, dwell, shape, offset):
                return (np.zeros(shape), 1e-9, 1e-9, "m")

            def _acquire_eds_map_band(self, *args, **kwargs):
                self._ill.SpotsizeIndex = 9
                raise RuntimeError("AcquireSet: cannot start")

        scope = _Scope()
        with pytest.raises(RuntimeError, match="cannot start"):
            scope.acquire_eds_map((4, 4), row_start=0, row_end=2)

        assert released == ["series", "unlink"]
        assert scope._ill.SpotsizeIndex == 3

    def test_a_failing_release_is_reported_and_never_masks_the_error(
        self, capsys
    ):
        from nimbus.servers.tfs.themis_server import TIAControl

        class _Broken:
            SpotsizeIndex = 3

            def ClearSeries(self):
                raise RuntimeError("TIA is gone")

            def unlinkAllSignals(self):
                raise RuntimeError("TIA is still gone")

        scope = type(
            "_Scope",
            (),
            {"_release_eds_map": TIAControl._release_eds_map},
        )()
        scope._ill = _Broken()
        scope._pr1 = _Broken()
        scope._acq_manager = _Broken()
        scope._release_eds_map(3)

        printed = capsys.readouterr().out
        assert "could not release the EDX series" in printed
        assert "could not release the signal links" in printed

    def test_the_drift_rate_routes_reach_the_microscope(self):
        class _Stub:
            def __init__(self):
                self.rate = None

            def set_drift_rate(self, x, y):
                self.rate = (x, y)
                return self.rate

            def get_drift_rate(self):
                return self.rate

        scope = _Stub()
        reply = _dispatch(scope, {"type": "set_drift_rate", "x": 1.0, "y": -2.0})
        assert reply["reply_data"] == (1.0, -2.0)
        assert _dispatch(scope, {"type": "get_drift_rate"})["reply_data"] == (
            1.0, -2.0
        )

    def test_reading_the_drift_rate_does_not_need_the_run_lock(self):
        from nimbus.servers.tfs.themis_server import _READ_ONLY

        assert "get_drift_rate" in _READ_ONLY
        assert "set_drift_rate" not in _READ_ONLY


# --- client wire parse -----------------------------------------------------


class _ThemisLike(TFSMicroscopeBase):
    HAADF_ROT90_K = 1


def _band_reply(rows, cols=3, channels=4, haadf=True):
    return (
        np.zeros((rows, cols, channels), dtype=float),
        5.0,
        np.zeros((8, 8)) if haadf else None,
        1e-9 if haadf else None,
        "m" if haadf else None,
        np.zeros((rows, cols, 2)),
    )


class TestBandedClient:
    def test_the_band_request_carries_its_bounds(self):
        seen: dict = {}

        def handler(msg):
            seen.update(msg)
            return _band_reply(2)

        client = _ThemisLike(InProcessTransport({"eds_map": handler}))
        band = client.acquire_eds_map_band(
            scan_shape=(6, 3), eds_dwell=1.0, haadf_dwell=1e-5,
            haadf_shape=(8, 8), row_start=2, row_end=4,
        )
        assert (seen["row_start"], seen["row_end"]) == (2, 4)
        assert seen["with_haadf"] is True
        assert isinstance(band, EDSMapBand)
        assert band.cube.shape == (2, 3, 4)
        assert (band.row_start, band.row_end) == (2, 4)
        assert band.haadf is not None

    def test_a_band_without_a_survey_says_so_rather_than_inventing_one(self):
        client = _ThemisLike(
            InProcessTransport({"eds_map": lambda msg: _band_reply(2, haadf=False)})
        )
        band = client.acquire_eds_map_band(
            scan_shape=(6, 3), eds_dwell=1.0, haadf_dwell=1e-5,
            haadf_shape=(8, 8), row_start=2, row_end=4, with_haadf=False,
        )
        assert band.haadf is None

    def test_a_server_that_ignored_the_band_is_caught_by_the_row_count(self):
        """An older themis_server.py drops the unknown kwargs and acquires the
        whole grid, which would stitch the same rows into every band."""
        client = _ThemisLike(
            InProcessTransport({"eds_map": lambda msg: _band_reply(6)})
        )
        with pytest.raises(RuntimeError) as excinfo:
            client.acquire_eds_map_band(
                scan_shape=(6, 3), eds_dwell=1.0, haadf_dwell=1e-5,
                haadf_shape=(8, 8), row_start=2, row_end=4,
            )
        assert "does not honour row bands" in str(excinfo.value)

    def test_no_reply_names_the_server_to_deploy(self):
        client = _ThemisLike(InProcessTransport({"eds_map": lambda msg: None}))
        with pytest.raises(RuntimeError) as excinfo:
            client.acquire_eds_map_band(
                scan_shape=(6, 3), eds_dwell=1.0, haadf_dwell=1e-5,
                haadf_shape=(8, 8), row_start=0, row_end=2,
            )
        assert "themis_server.py" in str(excinfo.value)

    def test_a_band_outside_the_grid_never_reaches_the_wire(self):
        client = _ThemisLike(InProcessTransport({}))
        with pytest.raises(ValueError):
            client.acquire_eds_map_band(
                scan_shape=(6, 3), eds_dwell=1.0, haadf_dwell=1e-5,
                haadf_shape=(8, 8), row_start=4, row_end=2,
            )


# --- the experiment: one map, many bands ----------------------------------


def _parameters(sink: MemorySink) -> dict:
    return sink.steps[-1][1]["metadata"]["parameters"]


class TestBandedRun:
    def test_the_bands_stitch_into_one_map_with_one_survey(self, tmp_path):
        mic = MockMicroscope(rng=np.random.default_rng(0))
        sink = MemorySink()
        eds_map = run_eds_map(
            mic, sample_id=ARCHIVE_SAMPLE, method="native",
            scan_shape=(6, 3), eds_dwell=1.0, haadf_dwell=1e-5,
            haadf_shape=(8, 8), sink=sink, drift_correct=True, band_rows=2,
        )
        assert isinstance(eds_map, EDSMap)
        assert eds_map.cube.shape == (6, 3, 4000)
        assert eds_map.scan_shape == (6, 3)
        bands = [kw for name, kw in mic.calls if name == "acquire_eds_map_band"]
        assert [(b["row_start"], b["row_end"]) for b in bands] == [
            (0, 2), (2, 4), (4, 6)
        ]
        # One companion survey, asked for by the first band only.
        assert [b["with_haadf"] for b in bands] == [True, False, False]
        assert sum(1 for name, _ in mic.calls if name == "acquire_haadf") == 1
        assert eds_map.haadf is not None

    def test_the_correction_runs_between_bands_and_not_after_the_last(
        self, tmp_path
    ):
        mic = MockMicroscope(rng=np.random.default_rng(0))
        seen: list[tuple[int, int, int]] = []
        run_eds_map(
            mic, sample_id=ARCHIVE_SAMPLE, method="native",
            scan_shape=(6, 3), eds_dwell=1.0, haadf_dwell=1e-5,
            haadf_shape=(8, 8), sink=MemorySink(), drift_correct=True,
            band_rows=2,
            on_band=lambda i, start, end: (
                seen.append((i, start, end)) or {"status": "corrected"}
            ),
        )
        assert seen == [(0, 0, 2), (1, 2, 4)]

    def test_the_bands_and_their_shifts_are_in_the_run_metadata(self):
        mic = MockMicroscope(rng=np.random.default_rng(0))
        sink = MemorySink()
        summary = {"applied_total_m": 4e-9}
        run_eds_map(
            mic, sample_id=ARCHIVE_SAMPLE, method="native",
            scan_shape=(6, 3), eds_dwell=1.0, haadf_dwell=1e-5,
            haadf_shape=(8, 8), sink=sink, drift_correct=True, band_rows=3,
            on_band=lambda i, start, end: {"dx_m": 1e-9, "dy_m": -2e-9},
            drift_summary=summary,
        )
        parameters = _parameters(sink)
        assert parameters["drift_correct"] is True
        assert parameters["drift_bands_planned"] == 2
        assert parameters["drift_bands_acquired"] == 2
        assert parameters["drift_validation"] == "first hardware validation pending"
        # Whatever the caller was still filling in when the last band ended.
        assert parameters["drift_summary"] == {"applied_total_m": 4e-9}
        first, second = parameters["drift_bands"]
        assert (first["row_start"], first["row_end"]) == (0, 3)
        assert first["correction"] == {"dx_m": 1e-9, "dy_m": -2e-9}
        # Nothing follows the last band, so it carries no correction.
        assert "correction" not in second

    def test_a_band_that_fails_keeps_the_rows_already_acquired(self):
        mic = MockMicroscope(rng=np.random.default_rng(0))
        real = mic.acquire_eds_map_band

        def fails_on_the_second(**kwargs):
            if kwargs["row_start"] == 2:
                raise RuntimeError("TIA wedged")
            return real(**kwargs)

        mic.acquire_eds_map_band = fails_on_the_second
        sink = MemorySink()
        with pytest.raises(RuntimeError, match="TIA wedged"):
            run_eds_map(
                mic, sample_id=ARCHIVE_SAMPLE, method="native",
                scan_shape=(6, 3), eds_dwell=1.0, haadf_dwell=1e-5,
                haadf_shape=(8, 8), sink=sink, drift_correct=True, band_rows=2,
            )
        # Archived on the way out rather than thrown away: two rows of map.
        payload = sink.steps[-1][1]
        cube = payload["eds_map"].cube
        assert cube.shape == (6, 3, 4000)
        assert cube[:2].any() and not cube[2:].any()
        parameters = payload["metadata"]["parameters"]
        assert parameters["drift_bands_acquired"] == 1
        assert "TIA wedged" in parameters["drift_bands"][1]["error"]

    @pytest.mark.parametrize(
        "wrong, says",
        [
            ("width", "is shaped"),
            ("channels", "channels where the map's first band"),
            ("dtype", "where the map's first band was"),
            ("positions", "beam positions shaped"),
            ("labels", "came back labelled rows"),
        ],
    )
    def test_a_band_that_does_not_fit_the_cube_is_named_not_broadcast(
        self, wrong, says
    ):
        """A malformed band must take the deferred-failure path like any other
        failure — discovering it at the stitch throws away the bands before
        it."""
        mic = MockMicroscope(rng=np.random.default_rng(0))
        real = mic.acquire_eds_map_band

        def deform(**kwargs):
            band = real(**kwargs)
            if kwargs["row_start"] == 0:
                return band
            if wrong == "width":
                band.cube = band.cube[:, :1]
            elif wrong == "channels":
                band.cube = band.cube[:, :, :10]
            elif wrong == "dtype":
                band.cube = band.cube.astype(np.float64)
            elif wrong == "positions":
                band.beam_positions_m = band.beam_positions_m[:, :1]
            else:
                band.row_start, band.row_end = 99, 101
            return band

        mic.acquire_eds_map_band = deform
        sink = MemorySink()
        with pytest.raises(ValueError) as excinfo:
            run_eds_map(
                mic, sample_id=ARCHIVE_SAMPLE, method="native",
                scan_shape=(6, 3), eds_dwell=1.0, haadf_dwell=1e-5,
                haadf_shape=(8, 8), sink=sink, drift_correct=True, band_rows=2,
            )
        assert says in str(excinfo.value)
        assert "band 2 of 3" in str(excinfo.value)
        parameters = sink.steps[-1][1]["metadata"]["parameters"]
        assert parameters["drift_bands_acquired"] == 1
        assert says in parameters["drift_bands"][1]["error"]
        assert sink.steps[-1][1]["eds_map"].cube[:2].any()

    def test_an_interrupt_is_not_held_until_the_archive_is_written(
        self, tmp_path
    ):
        """Ctrl-C must reach the operator at once; the storage layer's own
        interrupted-run path is what keeps the partial."""
        from nimbus.runs.storage import MANIFEST_NAME
        import json

        mic = MockMicroscope(rng=np.random.default_rng(0))
        real = mic.acquire_eds_map_band

        def interrupted(**kwargs):
            if kwargs["row_start"] == 2:
                raise KeyboardInterrupt
            return real(**kwargs)

        mic.acquire_eds_map_band = interrupted
        with pytest.raises(KeyboardInterrupt):
            run_eds_map(
                mic, sample_id=ARCHIVE_SAMPLE, method="native",
                scan_shape=(6, 3), eds_dwell=1.0, haadf_dwell=1e-5,
                haadf_shape=(8, 8), data_root=tmp_path, drift_correct=True,
                band_rows=2,
            )
        runs = sorted((tmp_path / ARCHIVE_SAMPLE).iterdir())
        assert len(runs) == 1
        manifest = json.loads((runs[0] / MANIFEST_NAME).read_text())
        assert manifest["complete"] is False

    def test_a_correction_that_refuses_stops_the_map_and_keeps_the_bands(self):
        mic = MockMicroscope(rng=np.random.default_rng(0))
        sink = MemorySink()

        def refuse(i, start, end):
            raise ValueError("the stage, not the beam, is what is wrong")

        with pytest.raises(ValueError, match="the stage"):
            run_eds_map(
                mic, sample_id=ARCHIVE_SAMPLE, method="native",
                scan_shape=(6, 3), eds_dwell=1.0, haadf_dwell=1e-5,
                haadf_shape=(8, 8), sink=sink, drift_correct=True,
                band_rows=2, on_band=refuse,
            )
        parameters = sink.steps[-1][1]["metadata"]["parameters"]
        assert parameters["drift_bands_acquired"] == 1
        assert parameters["drift_bands"][0]["correction"]["status"] == "failed"

    def test_a_microscope_that_cannot_band_is_refused_before_the_beam_moves(
        self,
    ):
        class _WholeGridOnly(MockMicroscope):
            acquire_eds_map_band = None

        mic = _WholeGridOnly(rng=np.random.default_rng(0))
        assert not isinstance(mic, BandedEDSMapper)
        with pytest.raises(TypeError, match="one row band at a time"):
            run_eds_map(
                mic, sample_id=ARCHIVE_SAMPLE, method="native",
                scan_shape=(4, 4), eds_dwell=1.0, haadf_dwell=1e-5,
                haadf_shape=(8, 8), sink=MemorySink(), drift_correct=True,
            )

    def test_a_rastered_map_cannot_be_drift_corrected(self):
        with pytest.raises(ValueError, match="one row band at a time"):
            run_eds_map(
                MockMicroscope(rng=np.random.default_rng(0)),
                sample_id=ARCHIVE_SAMPLE, method="rastered",
                scan_shape=(4, 4), eds_dwell=1.0, haadf_dwell=1e-5,
                haadf_shape=(8, 8), sink=MemorySink(), drift_correct=True,
            )

    def test_off_by_default_the_map_is_the_one_it_always_was(self):
        """The feature ships default-off: the same single call, the same cube."""
        sink = MemorySink()
        mic = MockMicroscope(rng=np.random.default_rng(7))
        eds_map = run_eds_map(
            mic, sample_id=ARCHIVE_SAMPLE, method="native",
            scan_shape=(4, 4), eds_dwell=1.0, haadf_dwell=1e-5,
            haadf_shape=(8, 8), sink=sink,
        )
        assert [name for name, _ in mic.calls].count("acquire_eds_map") == 1
        assert not any(
            name == "acquire_eds_map_band" for name, _ in mic.calls
        )
        assert _parameters(sink)["drift_correct"] is False
        assert "drift_bands" not in _parameters(sink)

        unchanged = MockMicroscope(rng=np.random.default_rng(7))
        assert np.array_equal(
            eds_map.cube,
            unchanged.acquire_eds_map(
                scan_shape=(4, 4), eds_dwell=1.0, haadf_dwell=1e-5,
                haadf_shape=(8, 8),
            ).cube,
        )


# --- the kernel: correcting between bands on a drifting scope --------------

# Two and a bit pixels a band: past the two the correction tolerates, and
# small enough that three bands' worth stays inside the cumulative cap.
BAND_DRIFT_M = 2.2e-7


class DriftingMapScope(ShiftingScope):
    """Images, maps band by band, and drifts a fixed step during each band."""

    def __init__(self, *, band_drift_m=BAND_DRIFT_M, raises_on_row=None) -> None:
        super().__init__()
        self.band_drift_m = float(band_drift_m)
        self.raises_on_row = raises_on_row
        self.fields_at_band: list[tuple[float, float]] = []

    def acquire_eds_map(self, scan_shape, eds_dwell, haadf_dwell,
                        haadf_shape=(512, 512), offset=(0.0, 0.0),
                        dispersion_index=14, spot_size=3,
                        dwell_per_pixel=None, sweep_count=1,
                        collection_mode="Sweep"):
        rows, cols = (int(n) for n in scan_shape)
        self._record("acquire_eds_map", scan_shape=scan_shape)
        from nimbus.microscopes.types import EDSMap as _EDSMap

        return _EDSMap(
            cube=np.ones((rows, cols, 4), dtype=np.float32),
            dispersion_ev=10.0,
            offset_ev=0.0,
            haadf=self.render(haadf_shape),
            beam_positions_m=np.zeros((rows, cols, 2)),
            scan_shape=(rows, cols),
        )

    def acquire_eds_map_band(self, scan_shape, eds_dwell, haadf_dwell,
                             haadf_shape=(512, 512), row_start=0, row_end=None,
                             offset=(0.0, 0.0), with_haadf=True,
                             dispersion_index=14, spot_size=3):
        rows, cols = (int(n) for n in scan_shape)
        row_end = rows if row_end is None else int(row_end)
        self._record(
            "acquire_eds_map_band", row_start=row_start, row_end=row_end,
            with_haadf=with_haadf,
        )
        if self.raises_on_row == row_start:
            raise RuntimeError("TIA wedged mid-map")
        self.fields_at_band.append(self.field_m())
        # The specimen moves while the band is being acquired.
        self.drift[0] += self.band_drift_m
        band_rows = row_end - int(row_start)
        return EDSMapBand(
            cube=np.full((band_rows, cols, 4), float(row_start), dtype=np.float32),
            dispersion_ev=10.0,
            offset_ev=0.0,
            beam_positions_m=np.zeros((band_rows, cols, 2)),
            row_start=int(row_start),
            row_end=row_end,
            haadf=self.render(haadf_shape) if with_haadf else None,
        )


def _map_states(view) -> list[dict]:
    return [s for s in view.states if s["kind"] == "eds_map"]


class TestDriftCorrectedMapOnTheLoop:
    @pytest.fixture(autouse=True)
    def _stack(self):
        pytest.importorskip("skimage", reason="the alignment needs skimage")
        pytest.importorskip("zarr", reason="the working store needs zarr>=3")
        pytest.importorskip("h5py")
        pytest.importorskip("zmq", reason="the publisher needs pyzmq")

    @pytest.fixture()
    def archived(self, monkeypatch):
        """The keyword arguments each map run was started with.

        The drift summary is a live dict the kernel keeps filling in, and it is
        the object the experiment reads when it writes the run's parameters —
        so watching it here watches what the archive is told.
        """
        import nimbus.experiments.eds_map as experiment

        seen: list[dict] = []
        real = experiment.run_eds_map

        def spy(*args, **kwargs):
            seen.append(kwargs)
            return real(*args, **kwargs)

        monkeypatch.setattr(experiment, "run_eds_map", spy)
        return seen

    def _session(self, module, tmp_path, scope=None, calibrated=True):
        from .test_roi_study import _measured_calibration

        scope = DriftingMapScope() if scope is None else scope
        return _Session(
            module, tmp_path, scope=scope, frame=scope.render(),
            calibration=_measured_calibration() if calibrated else None,
        )

    def _map(self, session, **params):
        return session.run(
            "eds_map", x0_px=4.0, y0_px=4.0, x1_px=28.0, y1_px=28.0,
            scan_w=4, scan_h=6, eds_dwell_s=0.001, band_rows=2,
            drift_correct=True, **params,
        )

    def test_the_beam_shift_is_corrected_between_bands(
        self, module, tmp_path
    ):
        session = self._session(module, tmp_path)
        assert self._map(session)[1] == "done"

        bands = [kw for name, kw in session.scope.calls
                 if name == "acquire_eds_map_band"]
        assert [(b["row_start"], b["row_end"]) for b in bands] == [
            (0, 2), (2, 4), (4, 6)
        ]
        # One correction between each pair of bands, and none after the last.
        assert len(session.calls("add_beam_shift")) == len(bands) - 1
        # Every band but the first started from a field put back where the
        # reference was, rather than one band's drift further out.
        for field in session.scope.fields_at_band[1:]:
            assert abs(field[0]) < BAND_DRIFT_M / 2.0
            assert abs(field[1]) < BAND_DRIFT_M / 2.0

    def test_the_reference_is_the_map_start_not_the_previous_band(
        self, module, tmp_path
    ):
        """Correcting band-to-band lets the error walk; correcting against the
        map's own reference is what keeps the last band on the first band's
        field."""
        session = self._session(module, tmp_path)
        self._map(session)

        first, last = (
            session.scope.fields_at_band[0], session.scope.fields_at_band[-1]
        )
        assert abs(last[0] - first[0]) < BAND_DRIFT_M / 2.0
        assert abs(last[1] - first[1]) < BAND_DRIFT_M / 2.0

    def test_the_bands_are_published_as_they_are_corrected(
        self, module, tmp_path
    ):
        session = self._session(module, tmp_path)
        self._map(session)

        states = _map_states(session.view)
        banded = [s for s in states if s.get("band")]
        assert [s["band"] for s in banded] == [1, 2]
        assert all(s["status"] == "running" for s in banded)
        assert all(
            s["drift_note"] == "first hardware validation pending"
            for s in banded
        )
        assert all(s["band_status"] == "corrected" for s in banded)
        done = states[-1]
        assert done["status"] == "done"
        assert (done["drift_correct"], done["bands"], done["corrections"]) == (
            True, 3, 2
        )

    def test_a_map_that_fails_mid_band_keeps_the_bands_before_it(
        self, module, tmp_path
    ):
        from nimbus.runs.storage import MANIFEST_NAME
        import json

        session = self._session(
            module, tmp_path, scope=DriftingMapScope(raises_on_row=4)
        )
        _id, status, reason = self._map(session)
        assert status == "error" and "TIA wedged" in reason

        runs = sorted((tmp_path / ARCHIVE_SAMPLE).iterdir())
        assert len(runs) == 1
        manifest = json.loads((runs[0] / MANIFEST_NAME).read_text())
        assert manifest["experiment"] == "eds_map"
        assert manifest["complete"] is False

    def test_the_corrections_stop_when_their_total_leaves_the_safe_range(
        self, module, tmp_path
    ):
        """No single band is out of range, but three of them in a row are —
        and a beam walked that far off axis is a stage recentring, not a
        correction."""
        session = self._session(
            module, tmp_path, scope=DriftingMapScope(band_drift_m=3e-7)
        )
        _id, status, reason = session.run(
            "eds_map", x0_px=4.0, y0_px=4.0, x1_px=28.0, y1_px=28.0,
            scan_w=4, scan_h=8, eds_dwell_s=0.001, band_rows=1,
            drift_correct=True,
        )

        assert status == "error"
        assert "off where the map started" in reason
        assert "archived" in reason
        # It stopped rather than carrying on, and it stopped after the
        # corrections it could safely make.
        applied = len(session.calls("add_beam_shift"))
        assert 0 < applied < 7
        # The shift already applied is left on the column: it is cancelling
        # real sample motion, and taking it back would move the field.
        assert session.scope.beam != {"X": 0.0, "Y": 0.0}

    def test_the_run_records_where_the_beam_shift_started_and_ended(
        self, module, tmp_path, archived
    ):
        session = self._session(module, tmp_path)
        self._map(session)

        summary = archived[-1]["drift_summary"]
        assert summary["beam_shift_start"] == (0.0, 0.0)
        assert summary["corrections"] == 2
        assert summary["restored"] is False
        assert summary["limit_m"] == module.ROI_BEAM_SHIFT_WARN_M
        assert summary["applied_total_m"] == pytest.approx(
            2 * BAND_DRIFT_M, abs=1e-7
        )
        assert summary["beam_shift_end"] != summary["beam_shift_start"]
        assert summary["validation"] == "first hardware validation pending"
        # The shift the map ends at is the sum of what it applied — nothing
        # took it back, and the record is what makes that traceable.
        assert session.scope.beam["X"] != 0.0

    def test_a_publisher_that_fails_does_not_lose_the_correction(
        self, module, tmp_path, caplog, archived
    ):
        """The beam has already moved by the time the band is published, so a
        broken publisher must not be able to unmake it."""
        session = self._session(module, tmp_path)
        published = session.view.publish_state

        def fails_on_bands(kind, **fields):
            if fields.get("band"):
                raise RuntimeError("the publisher socket is gone")
            published(kind, **fields)

        session.view.publish_state = fails_on_bands
        with caplog.at_level("WARNING"):
            _id, status, _reason = self._map(session)

        assert status == "done"
        assert "could not publish band" in caplog.text
        assert len(session.calls("add_beam_shift")) == 2
        assert archived[-1]["drift_summary"]["corrections"] == 2

    def test_an_uncalibrated_session_is_told_why_rather_than_drifting(
        self, module, tmp_path
    ):
        session = self._session(module, tmp_path, calibrated=False)
        _id, status, reason = self._map(session)

        assert status == "rejected"
        assert "beam-shift calibration" in reason
        assert not session.calls("acquire_eds_map_band")

    def test_a_client_that_cannot_band_is_told_why(self, module, tmp_path):
        from .test_roi_study import RoiScope, _frame, _measured_calibration

        session = _Session(
            module, tmp_path, scope=RoiScope(), frame=_frame(),
            calibration=_measured_calibration(),
        )
        _id, status, reason = self._map(session)

        assert status == "rejected"
        assert "row band" in reason

    def test_off_by_default_nothing_is_measured_or_corrected(
        self, module, tmp_path
    ):
        session = self._session(module, tmp_path)
        _id, status, _reason = session.run(
            "eds_map", x0_px=4.0, y0_px=4.0, x1_px=28.0, y1_px=28.0,
            scan_w=4, scan_h=6, eds_dwell_s=0.001,
        )

        assert status == "done"
        assert session.calls("add_beam_shift") == []
        assert session.calls("acquire_eds_map_band") == []
        assert session.calls("acquire_eds_map")
        states = _map_states(session.view)
        assert states[0]["drift_correct"] is False
        assert "bands" not in states[-1]

    def test_an_roi_study_carries_the_toggle_into_its_map_pass(
        self, module, tmp_path
    ):
        session = self._session(module, tmp_path)
        session.run(
            "roi_study", x_px=[18.0], y_px=[14.0], scan_w=4, scan_h=6,
            eds_dwell_s=0.001, band_rows=2, drift_correct=True, pump=False,
        )
        assert session.state.study["drift_correct"] is True
        session.scope.calls.clear()
        assert session.run("roi_study_continue")[1] == "done"

        bands = [kw for name, kw in session.scope.calls
                 if name == "acquire_eds_map_band"]
        assert [(b["row_start"], b["row_end"]) for b in bands] == [
            (0, 2), (2, 4), (4, 6)
        ]
        # The region's own confirmed view is the map's reference, and it is
        # still alive while the map runs — it is dropped after, not before.
        assert len(session.calls("acquire_eds_map_band")) == 3

    def test_an_roi_study_without_the_toggle_maps_as_it_always_did(
        self, module, tmp_path
    ):
        session = self._session(module, tmp_path)
        session.run(
            "roi_study", x_px=[18.0], y_px=[14.0], scan_w=4, scan_h=6,
            eds_dwell_s=0.001, pump=False,
        )
        session.scope.calls.clear()
        assert session.run("roi_study_continue")[1] == "done"
        assert session.calls("acquire_eds_map_band") == []
        assert session.calls("acquire_eds_map")

    def test_the_capability_says_whether_a_map_can_be_stopped_part_way(self):
        from .test_roi_study import RoiScope

        assert probe_capabilities(DriftingMapScope())["eds_map_bands"] is True
        assert probe_capabilities(RoiScope())["eds_map_bands"] is False


class TestDriftRateHelpers:
    """Option (b)'s scope experiment, as far as it can be taken off-hardware.

    ``SetDriftRate`` itself is unvalidated — TIA documents no semantics — so
    what is tested is that the measurement is a measurement and the route is a
    route. What the microscope does with the number is next session's question.
    """

    def test_the_rate_is_the_displacement_over_the_time_it_took(
        self, monkeypatch
    ):
        pytest.importorskip("skimage", reason="the alignment needs skimage")
        from nimbus.workflows import drift as drift_module

        scope = ShiftingScope()

        def _drift_while_waiting(seconds):
            scope.drift[0] += 4e-7
            scope.drift[1] -= 2e-7

        monkeypatch.setattr(drift_module.time, "sleep", _drift_while_waiting)
        rate = drift_module.measure_drift_rate(
            scope, dwell=1e-6, shape=(32, 32), interval_s=5.0
        )

        assert rate.dx_m == pytest.approx(4e-7, abs=5e-8)
        assert rate.dy_m == pytest.approx(-2e-7, abs=5e-8)
        assert rate.elapsed_s > 0.0
        assert rate.x_m_per_s == pytest.approx(rate.dx_m / rate.elapsed_s)
        assert rate.y_m_per_s == pytest.approx(rate.dy_m / rate.elapsed_s)

    def test_the_client_routes_carry_the_rate_both_ways(self):
        sent: list[dict] = []

        client = _ThemisLike(
            InProcessTransport({
                "set_drift_rate": lambda msg: sent.append(msg) or (1.0, -2.0),
                "get_drift_rate": lambda msg: (1.0, -2.0),
            })
        )
        assert client.set_drift_rate(1.0, -2.0) == (1.0, -2.0)
        assert (sent[-1]["x"], sent[-1]["y"]) == (1.0, -2.0)
        assert client.get_drift_rate() == (1.0, -2.0)


# --- the wire contract -----------------------------------------------------


class TestDriftParameters:
    def test_drift_correct_must_be_a_real_bool(self):
        for kind in ("eds_map", "roi_study"):
            params = {"drift_correct": "yes"}
            if kind == "eds_map":
                params.update(x0_px=0.0, y0_px=0.0, x1_px=8.0, y1_px=8.0)
            else:
                params.update(x_px=[1.0], y_px=[1.0])
            reason = validate_params(kind, params)
            assert reason is not None and "true or false" in reason

    def test_band_rows_is_a_bounded_integer(self):
        base = {"x0_px": 0.0, "y0_px": 0.0, "x1_px": 8.0, "y1_px": 8.0}
        assert validate_params("eds_map", {**base, "band_rows": 4}) is None
        assert "integer" in validate_params(
            "eds_map", {**base, "band_rows": 2.5}
        )
        assert "between 1 and 256" in validate_params(
            "eds_map", {**base, "band_rows": 0}
        )

    def test_the_default_is_off_and_carries_no_parameters(self):
        base = {"x0_px": 0.0, "y0_px": 0.0, "x1_px": 8.0, "y1_px": 8.0}
        assert validate_params("eds_map", base) is None

    def test_intake_refuses_a_correction_the_session_cannot_make(self):
        from nimbus.companion.control import ControlPlane

        from .test_roi_study import PEN

        params = {"x0_px": 0.0, "y0_px": 0.0, "x1_px": 8.0, "y1_px": 8.0,
                  "drift_correct": True}

        def _submit(capabilities):
            plane = ControlPlane(lambda message: None)
            plane.kernel_attached = True
            plane.claim(**PEN)
            plane.set_capabilities(capabilities)
            return plane.submit(
                "eds_map", dict(params), 7, latest_frame_id=7,
                latest_frame_age=1.0,
            )

        status, body = _submit(
            {"eds_map": True, "eds_map_bands": False, "beam_calibrated": True}
        )
        assert (status, body["reason"]) == (409, DRIFT_NEEDS_BANDS_REASON)

        status, body = _submit(
            {"eds_map": True, "eds_map_bands": True, "beam_calibrated": False}
        )
        assert (status, body["reason"]) == (409, DRIFT_NEEDS_CALIBRATION_REASON)

        assert _submit(
            {"eds_map": True, "eds_map_bands": True, "beam_calibrated": True}
        )[0] == 200
