"""Tests for EDS mapping (spectrum imaging).

Covers both acquisition mechanisms against the same ``EDSMap`` contract:
  - A (software-rastered) ``eds_map_scan`` workflow on MockMicroscope.
  - B (native) ``acquire_eds_map`` on MockMicroscope + client wire-parse.
Plus map↔HAADF beam-grid registration via the shared geometry helper.

The COM server method ``TIAControl.acquire_eds_map`` is not unit-testable
off-hardware (Windows/TIA only), same as every other server method.
"""

from __future__ import annotations

import numpy as np
import pytest

from nimbus.experiments.eds_map import run_eds_map
from nimbus.microscopes.capabilities import EDSMapper
from nimbus.microscopes.geometry import pixel_to_beam_position_m
from nimbus.microscopes.mock import MockMicroscope
from nimbus.microscopes.tfs.base import TFSMicroscopeBase
from nimbus.microscopes.transport import InProcessTransport
from nimbus.microscopes.types import EDSMap
from nimbus.procedures import eds_map_scan


# --- Mechanism A: software-rastered loop ---------------------------------


def test_rastered_scan_shapes_and_call_counts():
    mic = MockMicroscope(rng=np.random.default_rng(0))
    m = eds_map_scan(
        mic,
        scan_shape=(4, 5),
        eds_dwell=1.0,
        haadf_dwell=1e-5,
        haadf_shape=(32, 32),
    )
    assert isinstance(m, EDSMap)
    assert m.cube.shape == (4, 5, 4000)
    assert m.beam_positions_m.shape == (4, 5, 2)
    assert m.scan_shape == (4, 5)
    assert m.haadf is not None
    # Exactly one spectrum per grid position + one companion HAADF.
    eds_calls = sum(1 for n, _ in mic.calls if n == "acquire_eds")
    haadf_calls = sum(1 for n, _ in mic.calls if n == "acquire_haadf")
    assert eds_calls == 4 * 5
    assert haadf_calls == 1


def test_rastered_scan_requires_eds_spectrometer():
    class _HaadfOnly:
        HAADF_ROT90_K = 0

        def acquire_haadf(self, dwell, shape, offset=(0.0, 0.0), park_beam_at=None):
            raise AssertionError("should not be reached")

    import pytest

    with pytest.raises(TypeError):
        eds_map_scan(
            _HaadfOnly(),
            scan_shape=(2, 2),
            eds_dwell=1.0,
            haadf_dwell=1e-5,
            haadf_shape=(8, 8),
        )


# --- Mechanism B: native capability --------------------------------------


def test_mock_satisfies_eds_mapper_protocol():
    mic = MockMicroscope(rng=np.random.default_rng(0))
    assert isinstance(mic, EDSMapper)


def test_native_acquire_eds_map_on_mock():
    mic = MockMicroscope(rng=np.random.default_rng(0))
    m = mic.acquire_eds_map(
        scan_shape=(3, 3),
        eds_dwell=1.0,
        haadf_dwell=1e-5,
        haadf_shape=(16, 16),
    )
    assert isinstance(m, EDSMap)
    assert m.cube.shape == (3, 3, 4000)
    assert m.beam_positions_m.shape == (3, 3, 2)
    assert m.haadf.image.shape == (16, 16)
    # One native call, no per-pixel acquire_eds.
    assert sum(1 for n, _ in mic.calls if n == "acquire_eds_map") == 1
    assert sum(1 for n, _ in mic.calls if n == "acquire_eds") == 0


def test_native_client_parses_wire_tuple_and_applies_rotation():
    """``TFSMicroscopeBase.acquire_eds_map`` must parse the server's primitive
    tuple into an EDSMap and rotate the companion HAADF per HAADF_ROT90_K."""

    class _ThemisLike(TFSMicroscopeBase):
        HAADF_ROT90_K = 1

    rows, cols, channels = 2, 3, 10
    fake_cube = np.arange(rows * cols * channels, dtype=float).reshape(
        rows, cols, channels
    )
    fake_haadf = np.arange(20 * 24, dtype=float).reshape(20, 24)  # non-square
    fake_beam = np.zeros((rows, cols, 2))

    def handler(msg):
        assert msg["scan_shape"] == (rows, cols)
        # None, not the client's DEFAULT_DISPERSION_INDEX: an unspecified
        # dispersion leaves the detector as the operator set it. Substituting a
        # constant here replaced 2 eV/ch with index 14 ("5 eV/ch, 10.0 us") on
        # 2026-09-02 and put every peak at 2.5x its energy.
        assert msg["dispersion_number"] is None
        return (fake_cube, 5.0, fake_haadf, 1e-9, "m", fake_beam)

    client = _ThemisLike(InProcessTransport({"eds_map": handler}))
    m = client.acquire_eds_map(
        scan_shape=(rows, cols),
        eds_dwell=1.0,
        haadf_dwell=1e-5,
        haadf_shape=(20, 24),
    )
    assert m.cube.shape == (rows, cols, channels)
    assert m.dispersion_ev == 5.0
    # rot90(k=1) on a (20,24) image → (24,20).
    assert m.haadf.image.shape == (24, 20)
    assert m.haadf.pixel_size_m == 1e-9


# --- Map ↔ HAADF registration --------------------------------------------


def test_rastered_grid_registers_to_haadf_corners():
    """The first/last grid positions must map to the HAADF corners via the
    same convention the client/particle-loop use (centre-origin metres)."""
    mic = MockMicroscope(rng=np.random.default_rng(0))
    m = eds_map_scan(
        mic,
        scan_shape=(2, 2),
        eds_dwell=1.0,
        haadf_dwell=1e-5,
        haadf_shape=(32, 32),
    )
    px = m.haadf.pixel_size_m
    # Mock HAADF is 32×32 with pixel_size 1e-9 and rot90_k=0.
    expected_tl = pixel_to_beam_position_m((0, 0), (32, 32), px, rot90_k=0)
    expected_br = pixel_to_beam_position_m((31, 31), (32, 32), px, rot90_k=0)
    assert np.allclose(m.beam_positions_m[0, 0], expected_tl)
    assert np.allclose(m.beam_positions_m[-1, -1], expected_br)


# --- Experiment wrapper ---------------------------------------------------


def test_run_eds_map_dispatches_to_both_mechanisms():
    rastered_mic = MockMicroscope(rng=np.random.default_rng(0))
    m_a = run_eds_map(
        rastered_mic,
        sample_id="fkf-test-20260808-01",
        method="rastered",
        scan_shape=(3, 4),
        eds_dwell=1.0,
        haadf_dwell=1e-5,
        haadf_shape=(16, 16),
    )
    assert m_a.cube.shape == (3, 4, 4000)
    assert sum(1 for n, _ in rastered_mic.calls if n == "acquire_eds") == 12

    native_mic = MockMicroscope(rng=np.random.default_rng(0))
    m_b = run_eds_map(
        native_mic,
        sample_id="fkf-test-20260808-01",
        method="native",
        scan_shape=(3, 4),
        # A map takes a dwell and a pass count, not a budget.
        eds_dwell_per_pixel=5e-3,
        sweeps=10,
        haadf_dwell=1e-5,
        haadf_shape=(16, 16),
    )
    assert m_b.cube.shape == (3, 4, 4000)
    assert sum(1 for n, _ in native_mic.calls if n == "acquire_eds_map") == 1


def test_run_eds_map_rejects_bad_method():
    import pytest

    mic = MockMicroscope(rng=np.random.default_rng(0))
    with pytest.raises(ValueError):
        run_eds_map(mic, sample_id="fkf-test-20260808-01", method="bogus")


def test_tfs_refuses_multiple_sweeps_rather_than_dropping_them():
    """TIA makes one pass; asking for more must fail, not quietly under-collect.

    A cube with a tenth of the requested statistics looks exactly like a
    correct one, which is why this refuses at the point of asking.
    """

    class _ThemisLike(TFSMicroscopeBase):
        HAADF_ROT90_K = 0

    client = _ThemisLike(InProcessTransport({}))
    with pytest.raises(NotImplementedError, match="one pass"):
        client.acquire_eds_map(
            scan_shape=(2, 2),
            eds_dwell=1.0,
            haadf_dwell=1e-5,
            haadf_shape=(8, 8),
            sweep_count=10,
        )


def test_tfs_takes_dwell_per_pixel_as_its_own_dwell():
    """The two names mean the same thing on TIA, so the explicit one wins."""

    class _ThemisLike(TFSMicroscopeBase):
        HAADF_ROT90_K = 0

    seen = {}

    def handler(msg):
        seen.update(msg)
        return (
            np.zeros((2, 2, 4)), 5.0, np.zeros((8, 8)), 1e-9, "m",
            np.zeros((2, 2, 2)),
        )

    client = _ThemisLike(InProcessTransport({"eds_map": handler}))
    client.acquire_eds_map(
        scan_shape=(2, 2),
        eds_dwell=1.0,
        haadf_dwell=1e-5,
        haadf_shape=(8, 8),
        dwell_per_pixel=3e-3,
    )
    assert seen["eds_dwell"] == 3e-3


def test_a_native_map_needs_a_dwell_and_will_not_invent_one():
    """No default exists across vendors, so none is supplied.

    This briefly defaulted to 0.05 s — an F200 number, in the shared
    experiment layer, which TFS would have taken as an override of TIA's own
    dwell. A Thermo map would then have acquired at a JEOL constant without
    saying so.
    """
    mic = MockMicroscope(rng=np.random.default_rng(0))
    with pytest.raises(TypeError, match="no default"):
        run_eds_map(
            mic,
            sample_id="fkf-test-20260808-01",
            method="native",
            scan_shape=(3, 4),
        )


def test_eds_dwell_is_a_per_pixel_dwell_for_a_native_map():
    """On TIA it already means seconds per position.

    Refusing it for native rejected the vendor's own correct usage. Only on
    JEOL did the name mean a budget, and that meaning is gone rather than
    reinterpreted.
    """
    mic = MockMicroscope(rng=np.random.default_rng(0))
    run_eds_map(
        mic, sample_id="fkf-test-20260808-01", method="native",
        scan_shape=(2, 2), haadf_shape=(16, 16), haadf_dwell=1e-5,
        eds_dwell=3e-3,
    )
    kwargs = next(kw for name, kw in mic.calls if name == "acquire_eds_map")
    assert kwargs["dwell_per_pixel"] == 3e-3

    # Two names for one thing must not disagree.
    with pytest.raises(TypeError, match="disagree"):
        run_eds_map(
            mic, sample_id="fkf-test-20260808-01", method="native",
            scan_shape=(2, 2), eds_dwell=1e-3, eds_dwell_per_pixel=2e-3,
        )


def test_a_native_map_sends_the_operators_dwell_and_sweeps():
    """The two numbers reach the microscope unmodified.

    The point of the change: no budget conversion stands between what the
    operator asked for and what the instrument is told.
    """
    mic = MockMicroscope(rng=np.random.default_rng(0))
    run_eds_map(
        mic,
        sample_id="fkf-test-20260808-01",
        method="native",
        scan_shape=(4, 4),
        eds_dwell_per_pixel=2e-3,
        sweeps=7,
        haadf_dwell=1e-5,
        haadf_shape=(16, 16),
    )
    kwargs = next(kw for name, kw in mic.calls if name == "acquire_eds_map")
    assert kwargs["dwell_per_pixel"] == 2e-3
    assert kwargs["sweep_count"] == 7
    assert kwargs["collection_mode"] == "Sweep"
    # Total collection, recorded rather than obeyed: 7 x 16 x 2 ms.
    assert kwargs["eds_dwell"] == pytest.approx(0.224)


# --- Where the map was taken -----------------------------------------------


def test_the_region_survives_the_wire_and_the_rotation():
    """A map must record where in its survey it came from.

    The server computes the region, sends it to FEMTUS and logs it; before
    this it returned none of that, so a completed archive held the survey and
    the cube with no way to relate them.
    """
    from nimbus.microscopes.jeol import F200Microscope

    rows, cols, channels = 4, 4, 8
    survey = np.zeros((128, 128))

    def identify(msg):
        return {"model": "f200", "capabilities": {
            "eds": True, "eds_inserted": True,
            "external_scan_controller": True}}

    def handler(msg):
        return (
            np.zeros((rows, cols, channels)), 5.0, 0.0, survey, 1e-9, "completed",
            (56, 60, 4, 4),
        )

    client = F200Microscope(InProcessTransport(
        {"acquire_eds_map": handler, "identify": identify}))
    m = client.acquire_eds_map(
        scan_shape=(rows, cols), eds_dwell=1.0, haadf_dwell=1e-5,
        haadf_shape=(128, 128),
    )
    assert m.region_px is not None, "the region was dropped"
    left, top, w, h = m.region_px
    assert (w, h) == (4, 4)
    # Inside the survey, and consistent with whatever rotation was applied.
    assert 0 <= left and left + w <= m.haadf.image.shape[1]
    assert 0 <= top and top + h <= m.haadf.image.shape[0]


def test_a_server_without_the_region_warns_rather_than_inventing_one():
    """The two halves are updated by hand, separately, and drift."""
    from nimbus.microscopes.jeol import F200Microscope

    def identify(msg):
        return {"model": "f200", "capabilities": {
            "eds": True, "eds_inserted": True,
            "external_scan_controller": True}}

    def handler(msg):
        return (np.zeros((2, 2, 4)), 5.0, 0.0, np.zeros((16, 16)), 1e-9,
                "completed")

    client = F200Microscope(InProcessTransport(
        {"acquire_eds_map": handler, "identify": identify}))
    with pytest.warns(RuntimeWarning, match="region"):
        m = client.acquire_eds_map(
            scan_shape=(2, 2), eds_dwell=1.0, haadf_dwell=1e-5,
            haadf_shape=(16, 16),
        )
    assert m.region_px is None, "invented a region it was not told"


def test_every_experiment_offers_a_preview():
    """A run with no quick-look is a run nobody checks.

    eds_map wrote none while every other experiment did, so a spectrum image
    archived with no way to see at a glance where it came from — or whether
    the survey was black, which is how several on-scope attempts were wasted.
    """
    import pathlib

    root = pathlib.Path(__file__).resolve().parent.parent / "src/nimbus/experiments"
    missing = [
        p.parent.name
        for p in sorted(root.glob("*/*.py"))
        if p.name != "__init__.py" and "offer_preview" not in p.read_text()
    ]
    assert not missing, f"experiments with no preview: {missing}"


def test_a_point_spectrum_carries_its_survey_and_its_point():
    """A spectrum must say where it was taken, as a map now does.

    EDSSpectrum held counts and two calibration numbers, so an archived point
    spectrum recorded what was measured and not where. The survey sat beside
    it as a picture of the neighbourhood.
    """
    from nimbus.microscopes.geometry import pixel_to_normalised
    from nimbus.microscopes.jeol import F200Microscope

    survey = np.zeros((64, 64))

    def identify(msg):
        return {"model": "f200", "capabilities": {
            "eds": True, "eds_inserted": True,
            "external_scan_controller": True}}

    def handler(msg):
        return (np.arange(8.0), 5.0, 0.0, survey, 1e-9, "completed")

    client = F200Microscope(InProcessTransport(
        {"acquire_eds": handler, "identify": identify}))

    wanted = (20, 44)
    fraction = pixel_to_normalised(wanted, survey.shape, client.HAADF_ROT90_K)
    spectrum, frame = client.acquire_eds_with_survey(fraction, dwell=1.0)

    assert spectrum.haadf is not None, "the survey was dropped"
    assert spectrum.beam_fraction == pytest.approx(fraction)
    # Back to the pixel it came from, in the frame the caller is given.
    assert spectrum.point_px == wanted
    assert spectrum.haadf.image.shape == frame.image.shape


def test_no_experiment_carries_a_default_eds_dwell():
    """How long to collect belongs to the operator, on every vendor.

    Three defaults were baked in — 50 s for a point spectrum, 5 s per particle,
    1 s per point of a rastered map — and none had an instrument behind it.
    The right duration follows from the count rate, which is a property of the
    spectrometer, the beam current and the specimen.
    """
    import inspect

    from nimbus.experiments.multi_modal_particle.particle_loop import (
        run_particle_loop,
    )
    from nimbus.experiments.point_eds import run_point_eds

    for fn in (run_point_eds, run_particle_loop, run_eds_map):
        default = inspect.signature(fn).parameters["eds_dwell"].default
        assert default is None, f"{fn.__name__} still defaults eds_dwell={default!r}"


def test_a_long_dwell_is_not_capped_by_another_vendors_ceiling():
    """The JEM-F200 refuses above 0.09 s. TIA has no such restriction.

    That limit exists because FEMTUS accepts an over-range dwell and then
    collects nothing — a fact about one spectrometer. Enforcing it in the
    shared layer would cap Thermo hardware at a number with nothing to do
    with it.
    """
    class _ThemisLike(TFSMicroscopeBase):
        HAADF_ROT90_K = 0

    seen = {}

    def handler(msg):
        seen.update(msg)
        return (np.zeros((2, 2, 4)), 5.0, np.zeros((8, 8)), 1e-9, "m",
                np.zeros((2, 2, 2)))

    client = _ThemisLike(InProcessTransport({"eds_map": handler}))
    # Twenty times the F200's ceiling, and an order above its "collects
    # nothing" threshold.
    client.acquire_eds_map(
        scan_shape=(2, 2), eds_dwell=1.0, haadf_dwell=1e-5,
        haadf_shape=(8, 8), dwell_per_pixel=1.8,
    )
    assert seen["eds_dwell"] == 1.8, "a JEOL limit reached the TFS path"


def test_the_dwell_ceiling_is_enforced_only_by_the_instrument_that_has_one():
    """Grep is the test here: no ceiling may live outside the JEOL server."""
    import pathlib

    root = pathlib.Path(__file__).resolve().parent.parent / "src/nimbus"
    offenders = []
    for path in root.rglob("*.py"):
        if path.name == "server.py" and path.parent.name == "jeol":
            continue
        for n, line in enumerate(path.read_text().splitlines(), 1):
            code = line.split("#")[0]
            if "_EDS_DWELL_CEILING" in code:
                offenders.append(f"{path.relative_to(root)}:{n}")
    assert not offenders, f"a dwell ceiling leaked out of the JEOL server: {offenders}"


def test_no_experiment_overrides_the_instruments_own_defaults():
    """13 belonged to no instrument: JEOL declares 0, TFS declares 14.

    A constant in the shared layer was overriding both vendors' declared
    defaults with a number from neither, on every point spectrum and every
    particle in a loop.
    """
    import inspect

    from nimbus.experiments.multi_modal_particle.particle_loop import (
        run_particle_loop,
    )
    from nimbus.experiments.point_eds import run_point_eds

    for fn in (run_point_eds, run_particle_loop, run_eds_map):
        params = inspect.signature(fn).parameters
        for name in ("dispersion_index", "spot_size"):
            assert params[name].default is None, (
                f"{fn.__name__} forces {name}={params[name].default!r} instead "
                "of asking the instrument"
            )


def test_each_vendor_receives_its_own_dispersion_index():
    """Resolved from the microscope, so the archive records what was used."""
    from nimbus.microscopes.jeol.base import JEOLMicroscopeBase
    from nimbus.microscopes.tfs.base import TFSMicroscopeBase

    assert JEOLMicroscopeBase.DEFAULT_DISPERSION_INDEX == 0
    assert TFSMicroscopeBase.DEFAULT_DISPERSION_INDEX == 14
    assert MockMicroscope.DEFAULT_DISPERSION_INDEX == 14


# --- Front-end portability --------------------------------------------------


def _both_vendors():
    """A JEOL and a TFS client over fakes, ready for the same call."""
    from nimbus.microscopes.jeol import F200Microscope

    class Cap(InProcessTransport):
        def __init__(self, replies):
            self._replies = replies

        def send(self, msg):
            return {"reply_message": "ok",
                    "reply_data": self._replies.get(msg["type"])}

    jeol = F200Microscope(Cap({
        "identify": {"model": "f200", "capabilities": {
            "eds": True, "eds_inserted": True,
            "external_scan_controller": True}},
        "acquire_eds": (np.arange(8.0), 5.0, 0.0, np.zeros((16, 16)), 1e-9,
                        "completed"),
        "acquire_eds_map": (np.zeros((2, 2, 8)), 5.0, 0.0, np.zeros((16, 16)),
                            1e-9, "completed", (7, 7, 2, 2)),
        "get_instrument_state": {}, "get_stage_pos": (0.0,) * 5,
        "get_screen_position": 2,
    }), verify_gun=False)

    class _Themis(TFSMicroscopeBase):
        HAADF_ROT90_K = 0

    tfs = _Themis(Cap({
        "point_edx": (np.arange(8.0), 5.0),
        "eds_map": (np.zeros((2, 2, 8)), 5.0, np.zeros((16, 16)), 1e-9, "m",
                    np.zeros((2, 2, 2))),
        "HAADF_beampos": (np.zeros((16, 16)), 1e-9, 1e-9, "m"),
        "HAADF": (np.zeros((16, 16)), 1e-9, 1e-9, "m"),
        "get_instrument_state": {}, "get_stage_pos": (0.0,) * 5,
        "get_screen_position": 2,
    }))
    return jeol, tfs


def test_one_point_eds_call_runs_on_both_vendors(tmp_path):
    """The front end is portable in shape, whatever differs underneath.

    JEOL positions EDS through an external controller addressed as a fraction
    of the field; TFS parks the beam in metres. Passing both leaves one call
    that runs on either — which is the property that makes a workflow written
    for one instrument usable on the other.
    """
    from nimbus.experiments.point_eds import run_point_eds

    for microscope in _both_vendors():
        run_point_eds(
            microscope, sample_id="fkf-test-20260808-01",
            beam_position_m=(1e-7, 2e-7), beam_fraction=(0.25, -0.5),
            shape=(16, 16), eds_dwell=30.0, data_root=tmp_path,
        )


def test_one_native_map_call_runs_on_both_vendors(tmp_path):
    """Same, for a spectrum image, at the one sweep every mapper supports."""
    for microscope in _both_vendors():
        run_eds_map(
            microscope, sample_id="fkf-test-20260808-01", method="native",
            scan_shape=(2, 2), haadf_shape=(16, 16), haadf_dwell=1e-5,
            eds_dwell_per_pixel=0.05, sweeps=1, data_root=tmp_path,
        )


def test_where_the_vendors_differ_it_refuses_rather_than_substitutes(tmp_path):
    """Divergence must be loud. That is the whole design.

    TIA makes one pass over its position collection, and FEMTUS's collection
    mode is its own vocabulary. Neither can be honoured on the other, and
    quietly doing something else is how a cube ends up with a tenth of the
    requested statistics and no sign of it.
    """
    jeol, tfs = _both_vendors()
    common = dict(sample_id="fkf-test-20260808-01", method="native",
                  scan_shape=(2, 2), haadf_shape=(16, 16), haadf_dwell=1e-5,
                  eds_dwell_per_pixel=0.05, data_root=tmp_path)

    run_eds_map(jeol, sweeps=4, **common)                    # fine on JEOL
    with pytest.raises(NotImplementedError, match="one pass"):
        run_eds_map(tfs, sweeps=4, **common)

    run_eds_map(jeol, eds_settings_mode="RealTime", **common)   # FEMTUS only
    with pytest.raises(TypeError):
        run_eds_map(tfs, eds_settings_mode="RealTime", **common)


def test_jeol_refuses_an_eds_setting_it_would_silently_drop():
    """The JEOL server accepts dispersion_index and never sends it.

    An operator changing it would see no error and no effect, and the archive
    would record a value the acquisition never used. Refused rather than
    warned: an unattended run cannot read a warning, and a spectrum taken at
    the wrong dispersion is indistinguishable afterwards from a right one.
    """
    from nimbus.microscopes.jeol import F200Microscope

    class Cap(InProcessTransport):
        def send(self, msg):
            return {"reply_message": "ok", "reply_data": None}

    client = F200Microscope(Cap({}), verify_gun=False)

    with pytest.raises(ValueError, match="cannot be applied"):
        client.acquire_eds_map(
            scan_shape=(2, 2), eds_dwell=1.0, haadf_dwell=1e-5,
            haadf_shape=(16, 16), dispersion_index=13,
        )
    with pytest.raises(ValueError, match="cannot be applied"):
        client.acquire_eds_with_survey(
            (0.0, 0.0), dwell=1.0, spot_size=7,
        )


def test_an_unspecified_dispersion_leaves_the_detector_alone():
    """Measured on the Themis 2026-09-02: the operator selected 2 eV/ch, nimbus
    applied its DEFAULT_DISPERSION_INDEX of 14, and the archive honestly
    recorded 5 eV/ch for a spectrum nobody meant to take at 5.

    Worse than a wrong number in one file: the index was set and never
    restored, unlike SpotsizeIndex, so it changed the instrument for whoever
    used it next.

    The index selects a PAIR — eV/ch and shaping time — so a default here also
    chose the detector's resolution and throughput.
    """
    import numpy as np

    from nimbus.microscopes.tfs.base import TFSMicroscopeBase

    sent = {}

    class _Fake(TFSMicroscopeBase):
        DEFAULT_DISPERSION_INDEX = 14

        def __init__(self):
            pass

        def _call(self, msg_type, **kw):
            sent.update(kw)
            return np.zeros(8), 2.0

    _Fake().acquire_eds(beam_position=(0.0, 0.0), dwell=1.0)
    assert sent["dispersion_number"] is None, (
        "an unspecified dispersion must not become the client's constant"
    )

    sent.clear()
    _Fake().acquire_eds(beam_position=(0.0, 0.0), dwell=1.0, dispersion_index=7)
    assert sent["dispersion_number"] == 7, "an explicit index must still apply"


def test_the_server_restores_any_dispersion_it_sets():
    """SpotsizeIndex was saved and restored; Dispersion was set and left. So a
    nimbus run changed the operator's TIA setting permanently."""
    import pathlib

    import nimbus.servers.tfs.themis_server as server

    source = pathlib.Path(server.__file__).read_text()
    sets = source.count("self._xray.Dispersion = self._xray.DispersionNames")
    restores = source.count("self._xray.Dispersion = prev_dispersion")
    assert sets == restores and sets > 0, (
        f"{sets} route(s) set the dispersion but {restores} restore it; every "
        "route that changes a shared instrument setting must put it back"
    )


def test_diffraction_gets_the_ED_spot_size_not_the_STEM_one():
    """TFS declares two: DEFAULT_STEM_SPOT_SIZE = 3 and DEFAULT_ED_SPOT_SIZE = 9.

    The experiment layer resolved the STEM one and handed it to both
    modalities, so every diffraction acquisition ran at 3 and the ED default
    was unreachable. On FEI a LOWER spot number is MORE probe current, so that
    put considerably more beam on the camera than the vendor default intends —
    a shared-layer constant removing a safety margin on the one modality
    documented as needing a scientist beside the column.
    """
    import numpy as np

    from nimbus.microscopes.tfs.base import TFSMicroscopeBase

    sent = {}

    class _Fake(TFSMicroscopeBase):
        DEFAULT_STEM_SPOT_SIZE = 3
        DEFAULT_ED_SPOT_SIZE = 9

        def __init__(self):
            pass

        def _call(self, msg_type, **kw):
            sent.clear()
            sent.update(kw)
            if msg_type == "point_ed_without_window":
                return np.zeros((4, 4)), 0.01, "1/nm"
            return np.zeros(8), 2.0

    _Fake().acquire_ed(exposure=0.1)
    assert sent["spotnumber"] == 9, "diffraction must use the ED spot size"

    _Fake().acquire_eds(beam_position=(0.0, 0.0), dwell=1.0)
    assert sent["spotnumber"] == 3, "EDS must use the STEM spot size"


def test_the_experiment_layer_resolves_the_right_default_per_modality(
    tmp_path, monkeypatch
):
    """The client defaults above are only reachable if the experiment does not
    substitute one of them for both, which is what it used to do.

    Uses `au` from the BUILT-IN vocabulary rather than writing a materials
    file. The first version set NIMBUS_MATERIALS_FILE with bare os.environ and
    took 115 unrelated tests down; the second used monkeypatch and still took
    17, because reload_materials() caches and the cache outlived the env var
    that monkeypatch dutifully restored. Not needing the file at all is the
    only version with no global state to leak.
    """
    from nimbus.experiments.point_eds import run_point_ed, run_point_eds
    from nimbus.microscopes.mock import MockMicroscope

    monkeypatch.setenv("NIMBUS_DATA_ROOT", str(tmp_path / "data"))

    seen = []

    class _Watch(MockMicroscope):
        DEFAULT_STEM_SPOT_SIZE = 3
        DEFAULT_ED_SPOT_SIZE = 9

        def acquire_ed(self, exposure, image_size=2, binning=2, spot_size=None):
            seen.append(("ed", spot_size))
            return super().acquire_ed(exposure)

        def acquire_eds(self, beam_position, dwell, dispersion_index=None,
                        spot_size=None):
            seen.append(("eds", spot_size))
            return super().acquire_eds(beam_position, dwell)

    common = dict(sample_id="fkf-au-20260902-01", beam_position_m=(0.0, 0.0),
                  shape=(16, 16))
    ed_result = run_point_ed(_Watch(), **common)
    eds_result = run_point_eds(_Watch(), eds_dwell=1.0, **common)

    assert dict(seen) == {"ed": 9, "eds": 3}
    # And the archive records what was applied, not a placeholder.
    assert ed_result.metadata["parameters"]["ed_spot_size"] == 9
    assert eds_result.metadata["parameters"]["eds_spot_size"] == 3


def test_the_server_restores_any_spot_size_it_sets():
    """point_edx saved and restored it; the ED route set it and left it. So a
    diffraction run changed the column for whoever came next — and what it left
    behind was the low-current value meant only to protect the camera."""
    import pathlib

    import nimbus.servers.tfs.themis_server as server

    source = pathlib.Path(server.__file__).read_text()
    sets = source.count("self._ill.SpotsizeIndex = int(spotnumber)")
    restores = source.count("self._ill.SpotsizeIndex = prev_spotnumber")
    assert sets == restores and sets > 0, (
        f"{sets} route(s) set the spot size but {restores} restore it"
    )
