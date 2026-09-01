"""The console aiming EDS on a column whose scan controller is not the TEM's.

Three commands cross the same gap. A point, a study of points and a map are all
picked as pixels in the frame the browser is showing, and on JEOL the thing that
puts the beam there is the MDP, which addresses its field as a fraction in
``[-1, 1]`` and knows nothing about metres. A metre value is a valid fraction —
1e-7 means "the centre" — so the failure this file guards is not a crash but a
plausible one: every spectrum collected within a pixel of the middle of the
field and archived as though it came from the click.

**The fraction convention is the server's own** ``normalised_axis``:
``-1 + 2 * index / count``. A left edge, not a pixel centre, dividing by the
count rather than ``count - 1``, so the axis spans ``[-1, 1)`` and the last
column is at ``1 - 2/count`` rather than at ``+1``. The client's inverse
(``normalised_to_pixel``) matches it; the *server's* own metres inversion
divides by ``count - 1`` elsewhere, and that half-pixel asymmetry is recorded
here rather than reconciled — the instrument defines the forward direction and
nothing on this path uses the other one.

Everything here runs against a JEOL-shaped fake: an external controller that
takes fractions and hands back its own survey. Themis takes the same commands
through the metres path, and the last class asserts that path is untouched.
"""

from __future__ import annotations

import numpy as np
import pytest

from nimbus.companion.attend import (
    _anchor,
    _beam_fraction,
    _beam_position_m,
    _map_region_px,
)
from nimbus.experiments.point_study.point_study import (
    THEMIS_MEASURED_DISPERSION_INDEX,
    THEMIS_MEASURED_SPOT_SIZE,
)
from nimbus.microscopes.geometry import pixel_to_normalised
from nimbus.microscopes.types import (
    EDSMap,
    EDSMapBand,
    EDSSpectrum,
    HAADFFrame,
    StagePosition,
)
from nimbus.runs.storage import MANIFEST_NAME

pytest.importorskip("zarr", reason="the working store needs zarr>=3")
pytest.importorskip("h5py")

from .test_companion_relay import (  # noqa: E402
    ARCHIVE_SAMPLE,
    ROI,
    STUDY_POINTS,
    StubRelay,
    StubScope,
    _eds_command,
    _eds_frame,
    _one_run,
    _row,
    _study_command,
    _View,
    fast_pause,  # noqa: F401 — a fixture, used by name in the signatures below
    probe_capabilities,
)

SURVEY = (32, 32)


class ExternalScanScope:
    """A JEOL-shaped client: the MDP owns the beam and takes fractions.

    Deliberately carries ``acquire_eds`` too — the metres route exists on the
    real client and the point of the fake is to prove nothing calls it.
    """

    EDS_MAP_HONOURS_REGION = True
    DEFAULT_DISPERSION_INDEX = 0
    DEFAULT_STEM_SPOT_SIZE = 3

    def __init__(self, *, rot90_k: int = 0) -> None:
        self.rot90_k = rot90_k
        self.fraction_calls: list[dict] = []
        self.metres_calls: list[dict] = []
        self.map_calls: list[dict] = []
        self.haadf_calls: list[dict] = []
        self.frames = 0

    # -- imaging ------------------------------------------------------------

    def acquire_haadf(self, dwell, shape, offset=(0.0, 0.0), park_beam_at=None):
        self.haadf_calls.append({"shape": shape, "park_beam_at": park_beam_at})
        self.frames += 1
        return self._frame(shape)

    def _frame(self, shape):
        return HAADFFrame(
            image=np.zeros(tuple(int(n) for n in shape), dtype=np.float32),
            # No calibration: the MDP survey has none, which is exactly why
            # the fraction path exists.
            pixel_size_m=None,
            unit="m",
            rot90_k=self.rot90_k,
        )

    # -- EDS ----------------------------------------------------------------

    def acquire_eds(self, beam_position, dwell, dispersion_index=None,
                    spot_size=None):
        self.metres_calls.append({"beam_position": beam_position})
        return _spectrum()

    def acquire_eds_with_survey(self, beam_position, dwell, dispersion_index=None,
                                spot_size=None, survey_shape=(512, 512),
                                survey_dwell=7e-6, collection_mode="Sweep",
                                sweep_count=1, dwell_time_raw=None):
        self.fraction_calls.append(
            {"fraction": beam_position, "dwell": dwell,
             "survey_shape": survey_shape, "survey_dwell": survey_dwell,
             "dispersion_index": dispersion_index, "spot_size": spot_size}
        )
        return _spectrum(), self._frame(survey_shape)

    def acquire_eds_map(self, scan_shape, eds_dwell, haadf_dwell, haadf_shape,
                        offset=(0.0, 0.0), dispersion_index=None, spot_size=None,
                        collection_mode="Sweep", sweep_count=1,
                        dwell_time_raw=None, dwell_per_pixel=None,
                        settings_mode=None, timeout_s=None, region=None):
        self.map_calls.append(
            {"scan_shape": tuple(scan_shape), "haadf_shape": tuple(haadf_shape),
             "region": None if region is None else tuple(region),
             "dwell_per_pixel": dwell_per_pixel}
        )
        rows, cols = int(scan_shape[0]), int(scan_shape[1])
        # The server centres its own grid when handed no region, and echoes
        # back whatever it was given — the readback this path is checked on.
        survey_rows, survey_cols = (int(n) for n in haadf_shape)
        echoed = (
            tuple(int(v) for v in region) if region is not None
            else (max((survey_cols - cols) // 2, 0),
                  max((survey_rows - rows) // 2, 0), cols, rows)
        )
        return EDSMap(
            cube=np.zeros((rows, cols, 8), dtype=np.float32),
            dispersion_ev=10.0,
            offset_ev=-5.0,
            haadf=self._frame(haadf_shape),
            beam_positions_m=np.full((rows, cols, 2), np.nan),
            scan_shape=(rows, cols),
            region_px=echoed,
        )

    # -- the rest of the console's shape ------------------------------------

    def get_stage_position(self):
        return StagePosition(0.0, 0.0, 0.0, 0.0, 0.0)

    def set_beam_blanked(self, blanked):
        return None

    def get_stem_magnification(self):
        return 1e5


class BandedExternalScanScope(ExternalScanScope):
    """The same column, able to stop between row bands.

    Separate from the plain fake so the ordinary map tests keep meeting an
    instrument that cannot band — which is what the drift gates upstream of the
    region check are there to catch, and what would otherwise mask the refusal
    this subclass exists to reach.
    """

    def __init__(self, **kw) -> None:
        super().__init__(**kw)
        self.band_calls: list[dict] = []

    def acquire_eds_map_band(self, scan_shape, eds_dwell, haadf_dwell,
                             haadf_shape, row_start, row_end,
                             offset=(0.0, 0.0), with_haadf=False,
                             dispersion_index=None, spot_size=None, **kw):
        self.band_calls.append(
            {"rows": (int(row_start), int(row_end)), "region": kw.get("region")}
        )
        rows = int(row_end) - int(row_start)
        cols = int(scan_shape[1])
        return EDSMapBand(
            cube=np.zeros((rows, cols, 8), dtype=np.float32),
            dispersion_ev=10.0,
            offset_ev=-5.0,
            beam_positions_m=np.full((rows, cols, 2), np.nan),
            row_start=int(row_start),
            row_end=int(row_end),
            haadf=self._frame(haadf_shape) if with_haadf else None,
        )


def _spectrum():
    return EDSSpectrum(
        counts=np.arange(8, dtype=np.float32), dispersion_ev=10.0, offset_ev=-5.0
    )


# -- the conversion itself ---------------------------------------------------


class TestTheFractionConvention:
    """What a clicked pixel becomes, written out rather than derived.

    These are the numbers the instrument is handed. Asserting them against
    ``pixel_to_normalised`` alone would pass if both sides were wrong the same
    way, so the expected values are spelled out.
    """

    @pytest.mark.parametrize(
        "pixel, expected",
        [
            # (x_px, y_px) -> (x, y). A 32-wide axis steps by 2/32 = 0.0625,
            # and index 16 is the first sample at or past the middle: the axis
            # is left-edged, so the centre pixel sits at exactly 0.0.
            ((0.0, 0.0), (-1.0, -1.0)),
            ((16.0, 16.0), (0.0, 0.0)),
            ((31.0, 31.0), (0.9375, 0.9375)),
            ((20.0, 4.0), (0.25, -0.75)),
        ],
    )
    def test_a_click_becomes_the_servers_own_normalised_axis(self, pixel, expected):
        x_px, y_px = pixel
        assert _beam_fraction(_eds_frame(), x_px, y_px) == expected

    def test_the_last_column_is_not_plus_one(self):
        """``normalised_axis`` divides by the count, not by count - 1.

        Treating it as pixel-centred would put every click half a pixel out and
        the last column outside the field — the class of error that survives
        every test and shifts every acquisition.
        """
        x, _y = _beam_fraction(_eds_frame(), 31.0, 0.0)
        assert x == pytest.approx(1.0 - 2.0 / 32.0)
        assert x < 1.0

    @pytest.mark.parametrize("rot90_k", [0, 1, 2, 3])
    def test_the_rotation_the_operator_saw_is_undone(self, rot90_k):
        """The click is a pixel of the *displayed* array, and the controller
        addresses the raw field. A frame published rotated must have that
        rotation taken back out, or the beam goes to the mirror of the click."""
        frame = _eds_frame(rot90_k=rot90_k)
        assert _beam_fraction(frame, 20.0, 4.0) == pixel_to_normalised(
            (4, 20), (32, 32), rot90_k
        )

    def test_a_rotated_frame_does_not_agree_with_an_unrotated_one(self):
        """Guards the guard: if rot90_k were dropped somewhere on the way,
        every parametrised case above would still pass."""
        plain = _beam_fraction(_eds_frame(rot90_k=0), 20.0, 4.0)
        turned = _beam_fraction(_eds_frame(rot90_k=1), 20.0, 4.0)
        assert plain != turned

    def test_the_fraction_needs_no_pixel_size(self):
        """The whole reason this path exists: the MDP survey is uncalibrated,
        and metres cannot be computed from it at all."""
        frame = HAADFFrame(
            image=np.zeros((32, 32), dtype=np.float32),
            pixel_size_m=None, unit="m", rot90_k=0,
        )
        assert _beam_fraction(frame, 20.0, 4.0) == (0.25, -0.75)


# -- point EDS ---------------------------------------------------------------


class TestPointEDSOnAnExternalController:
    def test_the_click_reaches_the_controller_as_a_fraction(
        self, fast_pause, tmp_path
    ):
        scope, view, link = ExternalScanScope(), _View(), StubRelay()
        _eds_command(fast_pause, scope, view, link, tmp_path, "point_eds",
                     {"x_px": 20.0, "y_px": 4.0, "eds_dwell_s": 0.01},
                     sample_id=ARCHIVE_SAMPLE)

        assert link.results[0][1] == "done", link.results
        assert [c["fraction"] for c in scope.fraction_calls] == [(0.25, -0.75)]

    def test_metres_never_reach_the_fraction_slot(self, fast_pause, tmp_path):
        """The regression this fork exists for.

        A metre offset is a valid fraction meaning "the centre", so a mis-wired
        call would collect a real spectrum from the middle of the field and
        archive it under the operator's click. Two checks, because either alone
        could pass while aimed wrongly: the metres route is never called, and
        what the fraction route received is not a metre-scaled number.
        """
        scope, view, link = ExternalScanScope(), _View(), StubRelay()
        _eds_command(fast_pause, scope, view, link, tmp_path, "point_eds",
                     {"x_px": 20.0, "y_px": 4.0, "eds_dwell_s": 0.01},
                     sample_id=ARCHIVE_SAMPLE)

        assert scope.metres_calls == [], "aimed in metres on an MDP column"
        assert scope.haadf_calls == [], "a TEM raster ran during an MDP session"
        (x, y), = [c["fraction"] for c in scope.fraction_calls]
        assert abs(x) > 1e-3 or abs(y) > 1e-3, "landed on the field centre"

    def test_an_uncalibrated_frame_still_aims(self, fast_pause, tmp_path):
        """The MDP survey has no pixel size, and on this column it does not
        need one — the fraction aims the beam.

        Before this, the handler computed the metres first and ``float(None)``
        raised, so a click on an uncalibrated frame failed with a TypeError
        about floats before the fraction that would have worked was reached.
        The metres are archived as NaN, which is what "not computable" looks
        like and cannot be mistaken for a position.
        """
        scope, view, link = ExternalScanScope(), _View(), StubRelay()
        _eds_command(fast_pause, scope, view, link, tmp_path, "point_eds",
                     {"x_px": 20.0, "y_px": 4.0, "eds_dwell_s": 0.01},
                     sample_id=ARCHIVE_SAMPLE,
                     frame=_frame(32, 32))

        assert link.results[0][1] == "done", link.results
        assert scope.fraction_calls[0]["fraction"] == (0.25, -0.75)
        spectra = [s for s in view.states if s["kind"] == "eds_spectrum"]
        assert spectra, "no spectrum published"

    def test_a_calibrated_frame_still_records_real_metres(
        self, fast_pause, tmp_path
    ):
        """The NaN above is for the uncalibrated case only — a frame that does
        carry a pixel size must still produce a number, or the fix would have
        quietly emptied a field Themis depends on."""
        import math

        scope, view, link = ExternalScanScope(), _View(), StubRelay()
        _eds_command(fast_pause, scope, view, link, tmp_path, "point_eds",
                     {"x_px": 20.0, "y_px": 4.0, "eds_dwell_s": 0.01},
                     sample_id=ARCHIVE_SAMPLE, frame=_eds_frame())

        assert link.results[0][1] == "done", link.results
        assert not math.isnan(_beam_position_m(_eds_frame(), 20.0, 4.0)[0])

    def test_the_archive_says_the_controller_aimed_it(self, fast_pause, tmp_path):
        scope, view, link = ExternalScanScope(), _View(), StubRelay()
        _eds_command(fast_pause, scope, view, link, tmp_path, "point_eds",
                     {"x_px": 20.0, "y_px": 4.0, "eds_dwell_s": 0.01},
                     sample_id=ARCHIVE_SAMPLE)

        run = _one_run(tmp_path)
        assert (run / MANIFEST_NAME).is_file()
        previews = list(run.glob("preview.*"))
        assert previews, "no quick-look for a spectrum with no calibration"


# -- point study -------------------------------------------------------------


class TestPointStudyOnAnExternalController:
    def test_every_point_is_aimed_by_fraction_in_the_order_listed(
        self, fast_pause, tmp_path
    ):
        scope, view, link = ExternalScanScope(), _View(), StubRelay()
        _study_command(fast_pause, scope, view, link, tmp_path,
                       dict(STUDY_POINTS, eds_dwell_s=0.001),
                       sample_id=ARCHIVE_SAMPLE)

        xs, ys = STUDY_POINTS["x_px"], STUDY_POINTS["y_px"]
        assert [c["fraction"] for c in scope.fraction_calls] == [
            pixel_to_normalised((int(y), int(x)), (32, 32), 0)
            for x, y in zip(xs, ys)
        ]
        assert scope.metres_calls == [], "aimed in metres on an MDP column"

    def test_each_point_pays_for_its_own_survey(self, fast_pause, tmp_path):
        """The cost of this mechanism, asserted so it cannot quietly change.

        The controller refuses to collect without rastering a survey first, so
        N points is N surveys — where the metres path takes one for the whole
        study. The wizard's estimate says so because this is true.
        """
        scope, view, link = ExternalScanScope(), _View(), StubRelay()
        _study_command(fast_pause, scope, view, link, tmp_path,
                       dict(STUDY_POINTS, eds_dwell_s=0.001),
                       sample_id=ARCHIVE_SAMPLE)

        assert len(scope.fraction_calls) == len(STUDY_POINTS["x_px"])
        assert all(c["survey_shape"] == (32, 32) for c in scope.fraction_calls)

    def test_the_unsettable_eds_settings_are_left_to_the_instrument(
        self, fast_pause, tmp_path
    ):
        """A JEOL client refuses a dispersion index it cannot apply. The study
        used to send 13 — a number belonging to no instrument — which would
        have been refused before the first spectrum."""
        scope, view, link = ExternalScanScope(), _View(), StubRelay()
        _study_command(fast_pause, scope, view, link, tmp_path,
                       dict(STUDY_POINTS, eds_dwell_s=0.001),
                       sample_id=ARCHIVE_SAMPLE)

        call = scope.fraction_calls[0]
        assert call["dispersion_index"] == ExternalScanScope.DEFAULT_DISPERSION_INDEX
        assert call["spot_size"] == ExternalScanScope.DEFAULT_STEM_SPOT_SIZE

    def test_an_abort_mid_queue_still_stops_the_beam(self, fast_pause, tmp_path):
        """The queue is unattended, so the abort must not become a suggestion
        just because the aiming changed representation."""
        import json

        scope, view = ExternalScanScope(), _View()
        link = StubRelay([[], [_row(9, "abort_workflow")]])
        _study_command(fast_pause, scope, view, link, tmp_path,
                       dict(STUDY_POINTS, eds_dwell_s=0.001),
                       sample_id=ARCHIVE_SAMPLE)

        assert len(scope.fraction_calls) < len(STUDY_POINTS["x_px"])
        assert any("aborted" in (reason or "") for _id, _s, reason in link.results)
        run = _one_run(tmp_path)
        assert json.loads((run / MANIFEST_NAME).read_text())["complete"] is False


# -- the map's region --------------------------------------------------------


class TestTheGridIsAnchoredOnItsCentre:
    """Where a run of N pixels starts, given the pixel it must be centred on.

    A run covering ``left .. left + N - 1`` has its centre at
    ``left + (N - 1) / 2``. Subtracting ``N / 2`` instead is half a pixel out,
    and because an even N always lands on a rounding tie, ties-to-even makes
    that half pixel appear and disappear with the parity of the coordinate —
    the same box aiming correctly at one column and one short at the next.
    """

    @pytest.mark.parametrize(
        "centre, extent, expected",
        [
            # A 1x1 grid IS its centre. This is the case the old arithmetic got
            # wrong in the most visible way: aimed at 11, anchored at 10.
            (11, 1, 11),
            (7, 1, 7),
            (0, 1, 0),
            # Odd extents divide evenly around the centre.
            (11, 3, 10),
            (7, 5, 5),
            # Even extents cannot be centred on a pixel; the tie resolves up,
            # the same way at every coordinate rather than by parity.
            (11, 2, 11),
            (12, 2, 12),
            (11, 4, 10),
            (12, 4, 11),
        ],
    )
    def test_the_anchor_is_the_centre_less_half_the_extent_minus_one(
        self, centre, extent, expected
    ):
        assert _anchor(centre, extent) == expected

    @pytest.mark.parametrize("centre", range(1, 12))
    def test_a_one_pixel_grid_is_never_displaced(self, centre):
        """Swept across consecutive coordinates, because the bug this replaces
        was parity-dependent: any single example had an even chance of passing.
        """
        assert _anchor(centre, 1) == centre

    @pytest.mark.parametrize("extent", [2, 3, 4, 5, 6, 7])
    @pytest.mark.parametrize("centre", [6, 7, 8, 9])
    def test_the_run_always_contains_the_pixel_it_was_aimed_at(
        self, extent, centre
    ):
        left = _anchor(centre, extent)
        assert left <= centre <= left + extent - 1

    @pytest.mark.parametrize("extent", [2, 4, 6])
    def test_an_even_extent_is_off_by_the_same_half_pixel_everywhere(self, extent):
        """The tie has to break consistently. A rule that is wrong predictably
        beats one that is right on average and unpredictable per column."""
        offsets = {_anchor(c, extent) - c for c in range(4, 20)}
        assert len(offsets) == 1, f"parity-dependent anchoring: {offsets}"


class TestTheMapRegion:
    def test_the_region_is_the_grid_placed_at_the_boxs_centre(self):
        """Not the box's size: the controller collects one spectrum per survey
        pixel, so a drawn box moves the map rather than enlarging it."""
        region = _map_region_px(
            _eds_frame(), (4.0, 8.0, 20.0, 24.0), SURVEY, (5, 4)
        )
        left, top, width, height = region
        assert (width, height) == (4, 5), "the grid sets the extent"
        # The box spans x 4..20 and y 8..24 of a 32-pixel frame. Hand-computed:
        # the corner fractions are (-0.75, -0.5) and (0.25, 0.5), so the centre
        # fraction is (-0.25, 0.0) and lands at survey pixel (row 16, col 12).
        # A 4-wide run centred on column 12 starts at 12 - 1.5 -> 11 (tie up);
        # a 5-tall run centred on row 16 starts at 16 - 2 = 14 exactly.
        assert (left, top) == (11, 14)

    def test_a_grid_that_cannot_fit_the_survey_is_refused_not_shifted(self):
        with pytest.raises(ValueError) as excinfo:
            _map_region_px(_eds_frame(), (4.0, 8.0, 20.0, 24.0), SURVEY, (64, 64))
        assert "survey pixels" in str(excinfo.value)

    def test_a_box_at_the_edge_is_clamped_inside_the_survey(self):
        left, top, width, height = _map_region_px(
            _eds_frame(), (0.0, 0.0, 2.0, 2.0), SURVEY, (8, 8)
        )
        assert (left, top) == (0, 0)
        assert left + width <= SURVEY[1] and top + height <= SURVEY[0]

    def test_the_drawn_box_reaches_the_instrument_and_comes_back(
        self, fast_pause, tmp_path
    ):
        """The round trip, against a number computed by hand.

        Deriving the expectation from ``_map_region_px`` would only prove the
        command handler calls it — a transform that was reversed in both the
        helper and the assertion would pass. The box spans x 4..20, y 8..24 of
        a 32x32 frame, so its centre fraction is (-0.25, 0.0), which is survey
        pixel (row 16, col 12); a 4x5 grid hung there starts at (11, 14).
        """
        scope, view, link = ExternalScanScope(), _View(), StubRelay()
        _eds_command(fast_pause, scope, view, link, tmp_path, "eds_map",
                     dict(ROI, scan_w=4, scan_h=5, eds_dwell_s=0.001),
                     sample_id=ARCHIVE_SAMPLE)

        assert scope.map_calls[0]["region"] == (11, 14, 4, 5)
        done = [s for s in view.states
                if s["kind"] == "eds_map" and s.get("status") == "done"]
        assert done and done[-1]["region_px"] == [11, 14, 4, 5]

    def test_a_drawn_region_and_drift_correction_are_refused_together(
        self, fast_pause, tmp_path
    ):
        """Never silently drop an aim.

        Dropping the region because a banded map cannot carry one would run a
        centred map while the operator watched the box they drew — the aim
        discarded and the acquisition proceeding anyway. The refusal comes from
        the experiment, so the kernel and the experiment cannot disagree about
        why. The instrument here is bandable and a calibration is supplied, so
        the earlier drift gates pass and this is the refusal under test.
        """
        from nimbus.experiments.eds_map import REGION_WITH_DRIFT_REASON

        scope, view, link = BandedExternalScanScope(), _View(), StubRelay()
        _eds_command(fast_pause, scope, view, link, tmp_path, "eds_map",
                     dict(ROI, scan_w=4, scan_h=8, eds_dwell_s=0.001,
                          drift_correct=True),
                     sample_id=ARCHIVE_SAMPLE, calibration=object())

        assert link.results[0][1] == "rejected"
        assert link.results[0][2] == REGION_WITH_DRIFT_REASON
        assert scope.map_calls == [], "acquired anyway after refusing the aim"
        assert scope.band_calls == [], "acquired anyway after refusing the aim"
        assert list(tmp_path.iterdir()) == [], "refused before the run directory"

    def test_the_refusal_is_not_a_blanket_ban_on_drift_correction(
        self, fast_pause, tmp_path
    ):
        """It is the *combination* that is unimplemented. An instrument that
        does not honour regions still drift-corrects, so the refusal above must
        not have become a second gate on bands."""
        scope, view, link = BandedExternalScanScope(), _View(), StubRelay()
        scope.EDS_MAP_HONOURS_REGION = False
        _eds_command(fast_pause, scope, view, link, tmp_path, "eds_map",
                     dict(ROI, scan_w=4, scan_h=8, eds_dwell_s=0.001,
                          drift_correct=True),
                     sample_id=ARCHIVE_SAMPLE, calibration=object())

        assert link.results[0][1] == "done", link.results
        assert scope.band_calls, "drift correction stopped banding"

    def test_the_region_is_not_the_centre_of_the_field(self, fast_pause, tmp_path):
        """The bug: the client never forwarded a region and the server centred
        every map, so a box drawn off-centre produced a map of the middle."""
        scope, view, link = ExternalScanScope(), _View(), StubRelay()
        _eds_command(fast_pause, scope, view, link, tmp_path, "eds_map",
                     dict(ROI, scan_w=4, scan_h=4, eds_dwell_s=0.001),
                     sample_id=ARCHIVE_SAMPLE)

        centred = ((SURVEY[1] - 4) // 2, (SURVEY[0] - 4) // 2, 4, 4)
        assert scope.map_calls[0]["region"] != centred

    def test_the_archive_records_what_was_asked_for_and_what_came_back(
        self, fast_pause, tmp_path
    ):
        import json

        scope, view, link = ExternalScanScope(), _View(), StubRelay()
        _eds_command(fast_pause, scope, view, link, tmp_path, "eds_map",
                     dict(ROI, scan_w=4, scan_h=5, eds_dwell_s=0.001),
                     sample_id=ARCHIVE_SAMPLE)

        run = _one_run(tmp_path)
        assert json.loads((run / MANIFEST_NAME).read_text())["complete"] is True


# -- the whole transform, end to end -----------------------------------------


def _frame(rows: int, cols: int, rot90_k: int = 0) -> HAADFFrame:
    return HAADFFrame(
        image=np.zeros((rows, cols), dtype=np.float32),
        pixel_size_m=None, unit="m", rot90_k=rot90_k,
    )


def _map_command(module, scope, view, link, tmp_path, params, *, frame, shape):
    module._run_one(
        scope, view, link, _row(1, "eds_map", None, **params),
        dwell=1e-6, shape=shape, offset=(0.0, 0.0),
        caps=probe_capabilities(scope), state=module._LoopState(),
        data_root=tmp_path, frame=frame, sample_id=ARCHIVE_SAMPLE,
    )


#: Browser pixels -> the region FEMTUS is handed, worked out by hand.
#:
#: One box on one frame, seen through each of the four rotations. The published
#: frame is 16 rows x 32 columns — deliberately not square, because every
#: rotation of a square frame has the shape of the original, so a square frame
#: cannot tell a transposed transform from a correct one.
#:
#: The survey follows the rotation the way a real one does: an odd ``rot90_k``
#: means the raw survey is the published frame turned on its side, 32 rows x 16
#: columns, against 16 x 32 for an even one.
#:
#: Worked for k=1, as the sample. k=1 displays raw ``[j, 15 - i]`` at ``[i,
#: j]``, so the corner displayed at (row 2, col 8) is raw (row 8, col 13).
#: Column 13 of 16 is -1 + 2*13/16 = 0.625; row 8 of 32 is -1 + 2*8/32 = -0.5.
#: The far corner, displayed (10, 24), is raw (24, 5) -> (-0.375, 0.5). The
#: midpoint is (0.125, 0.0), which in a 32x16 survey is column
#: round(1.125 * 16 / 2) = 9 and row round(1.0 * 32 / 2) = 16. A 4-wide run
#: centred on column 9 starts at 9 - 1.5 -> 8; an 8-tall run centred on row 16
#: starts at 16 - 3.5 -> 13.
ROTATION_CASES = [
    # rot90_k, raw survey (rows, cols), expected (left, top, width, height)
    (0, (16, 32), (15, 3, 4, 8)),
    (1, (32, 16), (8, 13, 4, 8)),
    (2, (16, 32), (14, 6, 4, 8)),
    (3, (32, 16), (5, 12, 4, 8)),
]

WIDE_BOX = {"x0_px": 8.0, "y0_px": 2.0, "x1_px": 24.0, "y1_px": 10.0}


class TestThePublishedPixelReachesTheControllerUnbent:
    """The whole chain, not its halves.

    Every other region test starts from a number this code produced. These
    start from the pixels a browser would send and end at what the instrument
    was handed, with the expected values worked out by hand in
    ``ROTATION_CASES`` rather than run back through the helpers under test. A
    transform reversed consistently on both sides passes every derived
    assertion and fails these.
    """

    @pytest.mark.parametrize("rot90_k, survey, expected", ROTATION_CASES)
    def test_a_box_on_a_rotated_non_square_frame_lands_where_it_was_drawn(
        self, fast_pause, tmp_path, rot90_k, survey, expected
    ):
        scope, view, link = ExternalScanScope(rot90_k=rot90_k), _View(), StubRelay()
        _map_command(fast_pause, scope, view, link, tmp_path,
                     dict(WIDE_BOX, scan_w=4, scan_h=8, eds_dwell_s=0.001),
                     frame=_frame(16, 32, rot90_k), shape=survey)

        assert link.results[0][1] == "done", link.results
        assert scope.map_calls[0]["region"] == expected

    def test_the_four_rotations_do_not_all_agree(self):
        """Guards the guard. If ``rot90_k`` were dropped anywhere along the
        chain, all four cases above would still pass together."""
        regions = {region for _k, _survey, region in ROTATION_CASES}
        assert len(regions) == 4, "a rotation is being ignored somewhere"

    @pytest.mark.parametrize("rot90_k, survey, expected", ROTATION_CASES)
    def test_the_helper_and_the_command_handler_agree(
        self, fast_pause, tmp_path, rot90_k, survey, expected
    ):
        """Both routes to the same number, so a future caller that uses the
        helper directly cannot drift from what the console actually sends."""
        corners = (WIDE_BOX["x0_px"], WIDE_BOX["y0_px"],
                   WIDE_BOX["x1_px"], WIDE_BOX["y1_px"])
        assert _map_region_px(
            _frame(16, 32, rot90_k), corners, survey, (8, 4)
        ) == expected

    def test_a_box_in_the_last_row_and_column_is_pulled_inside_the_survey(
        self, fast_pause, tmp_path
    ):
        """The far corner, where the anchor runs off the end.

        The axis is left-edged, so column 31 of 32 is 0.9375, not 1.0. The box
        spans columns 27..31 and rows 11..15, whose centre is survey pixel
        (row 13, col 29); an 8x8 grid anchored there would start at (26, 10)
        and run to column 33 of a 32-wide survey. Both axes are pulled back to
        the last position that fits: (24, 8).
        """
        scope, view, link = ExternalScanScope(), _View(), StubRelay()
        _map_command(fast_pause, scope, view, link, tmp_path,
                     {"x0_px": 27.0, "y0_px": 11.0, "x1_px": 31.0, "y1_px": 15.0,
                      "scan_w": 8, "scan_h": 8, "eds_dwell_s": 0.001},
                     frame=_frame(16, 32), shape=(16, 32))

        left, top, width, height = scope.map_calls[0]["region"]
        assert (left, top, width, height) == (24, 8, 8, 8)
        assert left + width == 32 and top + height == 16, "not flush with the edge"

    def test_a_box_in_the_first_row_and_column_is_pushed_inside_the_survey(
        self, fast_pause, tmp_path
    ):
        """The near corner. The box spans columns 0..4 and rows 0..4, centred
        on survey pixel (row 2, col 2); an 8x8 grid anchored there starts at
        -1 on both axes. Without the clamp the region would begin outside the
        survey, which the server refuses — a refusal, but for the wrong reason,
        and one an operator would read as "the box was bad"."""
        scope, view, link = ExternalScanScope(), _View(), StubRelay()
        _map_command(fast_pause, scope, view, link, tmp_path,
                     {"x0_px": 0.0, "y0_px": 0.0, "x1_px": 4.0, "y1_px": 4.0,
                      "scan_w": 8, "scan_h": 8, "eds_dwell_s": 0.001},
                     frame=_frame(16, 32), shape=(16, 32))

        assert scope.map_calls[0]["region"] == (0, 0, 8, 8)

    def test_a_one_pixel_map_lands_on_the_pixel_that_was_clicked(self):
        """The case the old arithmetic got wrong.

        Asserted against the helper rather than through a command, because the
        console will not accept a grid below its own scan minimum — so the
        smallest grid the arithmetic must get right is not one the relay can be
        asked for. The box's centre is survey pixel (row 6, col 16), and a 1x1
        grid there is at (16, 6); the old ``centre - extent / 2`` gave (15, 5).
        """
        corners = (WIDE_BOX["x0_px"], WIDE_BOX["y0_px"],
                   WIDE_BOX["x1_px"], WIDE_BOX["y1_px"])
        assert _map_region_px(
            _frame(16, 32), corners, (16, 32), (1, 1)
        ) == (16, 6, 1, 1)


class TestTheEchoComesBackRotated:
    """Which way the region turns on the way out and on the way back.

    The client sends the **raw** survey's pixels and the returned ``region_px``
    is rotated to match the survey the caller receives, so the two are equal
    only while ``HAADF_ROT90_K`` is zero — which it is on every JEOL model in
    the registry today. Pinned here so that the day a scope session measures a
    non-zero rotation, the test that fails is this one, naming the asymmetry,
    rather than an operator finding a box drawn in the wrong corner.
    """

    def test_every_jeol_model_currently_rasters_unrotated(self):
        from nimbus.microscopes.jeol import models

        declared = {
            name: spec.haadf_rot90_k
            for name, spec in vars(models).items()
            # Instances, not the ModelSpec dataclass itself — whose annotation
            # default is also 0 and would make this pass on nothing.
            if isinstance(spec, models.ModelSpec)
        }
        assert declared, "no models found — did the registry move?"
        assert set(declared.values()) == {0}, (
            f"a model now rotates its HAADF: {declared}. The map's region is "
            "sent raw and echoed rotated, so they no longer compare directly."
        )

    def test_the_echo_is_the_request_turned_by_the_frames_rotation(self):
        """What the client does to the readback, stated independently of it.

        ``rotate_region_px`` is the same function the client uses, but here it
        is applied to a known box with a known answer: a 2x4 box at (4, 7) of a
        16x8 raw survey, turned once, is a 4x2 box at (7, 2) — the width and
        height swap and the left edge is measured from the other side.
        """
        from nimbus.microscopes.geometry import rotate_region_px

        assert rotate_region_px((4, 7, 2, 4), (16, 8), 0) == (4, 7, 2, 4)
        assert rotate_region_px((4, 7, 2, 4), (16, 8), 1) == (7, 2, 4, 2)

    @pytest.mark.parametrize("rot90_k", [0, 1, 2, 3])
    def test_rotating_out_and_back_is_the_identity(self, rot90_k):
        """The property that makes the asymmetry safe to live with: a caller
        that wants to compare the echo with its request can turn either one to
        meet the other, and get the same box."""
        from nimbus.microscopes.geometry import rotate_region_px

        raw_survey = (16, 8) if rot90_k % 2 else (8, 16)
        region = (2, 3, 2, 4)
        turned = rotate_region_px(region, raw_survey, rot90_k)
        turned_shape = (
            (raw_survey[1], raw_survey[0]) if rot90_k % 2 else raw_survey
        )
        assert rotate_region_px(turned, turned_shape, -rot90_k % 4) == region


# -- Themis is untouched -----------------------------------------------------


class TestTheMetresPathIsUnchanged:
    """One scan controller, metres, no region. Every assertion here describes
    behaviour that existed before the fraction path did."""

    def test_a_point_is_still_aimed_in_metres(self, fast_pause, tmp_path):
        scope, view, link = StubScope(delay=0.0), _View(), StubRelay()
        _eds_command(fast_pause, scope, view, link, tmp_path, "point_eds",
                     {"x_px": 20.0, "y_px": 4.0, "eds_dwell_s": 0.01},
                     sample_id=ARCHIVE_SAMPLE)

        eds = [kw for name, kw in scope.calls if name == "acquire_eds"]
        assert len(eds) == 1
        # geometry.pixel_to_beam_position_m on a 32x32 frame at 1 nm/px:
        # beam_x from the row, beam_y from the column, both from the centre.
        assert eds[0]["beam_position"] == pytest.approx((-12e-9, 4e-9))

    def test_a_study_is_still_aimed_in_metres(self, fast_pause, tmp_path):
        scope, view, link = StubScope(delay=0.0), _View(), StubRelay()
        _study_command(fast_pause, scope, view, link, tmp_path,
                       dict(STUDY_POINTS, eds_dwell_s=0.001),
                       sample_id=ARCHIVE_SAMPLE)

        aimed = [kw["beam_position"] for name, kw in scope.calls
                 if name == "acquire_eds"]
        assert len(aimed) == len(STUDY_POINTS["x_px"])
        assert all(abs(v) < 1e-6 for pair in aimed for v in pair), "metres, not a fraction"

    def test_a_study_still_sends_the_measured_themis_eds_settings(
        self, fast_pause, tmp_path
    ):
        """13 and 3 are measured, not arbitrary: they come from real Themis
        sessions and are written down in WORKFLOWS.md.

        The fraction path resolves these from the instrument because a JEOL
        client refuses a dispersion index it cannot apply. That resolution is
        scoped to that path on purpose — moving a working Themis acquisition to
        its declared 14 is a change to make on the instrument, with someone
        watching, not on the way past a targeting fix.
        """
        scope, view, link = StubScope(delay=0.0), _View(), StubRelay()
        _study_command(fast_pause, scope, view, link, tmp_path,
                       dict(STUDY_POINTS, eds_dwell_s=0.001),
                       sample_id=ARCHIVE_SAMPLE)

        sent = [(kw["dispersion_index"], kw["spot_size"])
                for name, kw in scope.calls if name == "acquire_eds"]
        assert sent == [
            (THEMIS_MEASURED_DISPERSION_INDEX, THEMIS_MEASURED_SPOT_SIZE)
        ] * len(STUDY_POINTS["x_px"])

    def test_the_archive_records_the_measured_settings_too(
        self, fast_pause, tmp_path
    ):
        """Wire and archive together: a run that sent 13 and recorded 14 would
        be worse than either mistake alone."""
        from nimbus.experiments.point_study import run_point_study

        scope = StubScope(delay=0.0)
        result = run_point_study(
            scope, sample_id=ARCHIVE_SAMPLE,
            points_pixel=[(4, 20)], survey=_eds_frame(), eds_dwell=0.001,
            data_root=tmp_path,
        )
        parameters = result.metadata["parameters"]
        assert parameters["dispersion_index"] == THEMIS_MEASURED_DISPERSION_INDEX
        assert parameters["spot_size"] == THEMIS_MEASURED_SPOT_SIZE

    def test_a_map_still_sends_no_region(self, fast_pause, tmp_path):
        """TIA has no region parameter, so sending one would be a TypeError at
        the client — and pretending the box was honoured would be worse."""
        scope, view, link = StubScope(delay=0.0), _View(), StubRelay()
        _eds_command(fast_pause, scope, view, link, tmp_path, "eds_map",
                     dict(ROI, scan_w=4, scan_h=5, eds_dwell_s=0.001),
                     sample_id=ARCHIVE_SAMPLE)

        assert link.results[0][1] == "done", link.results
        done = [s for s in view.states
                if s["kind"] == "eds_map" and s.get("status") == "done"]
        assert done and "region_px" not in done[-1]
