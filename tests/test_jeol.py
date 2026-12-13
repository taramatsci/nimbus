"""JEOL adapter: units, model identity, and what is deliberately absent.

Everything here runs against ``InProcessTransport`` with hand-written fakes —
no PyJEM, no instrument. That is not a limitation to apologise for: it is the
only way these tests run anywhere, since PyJEM is licensed, single-computer,
and may not leave its Country of Installation.

The one thing these cannot prove is that the *server's* PyJEM calls are right.
Those need the instrument (Phase 3B).
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from nimbus.metadata.fields import INSTRUMENT_STATE_FIELDS
from nimbus.microscopes.capabilities import (
    DetectorMechanics,
    InstrumentState,
    ScreenControl,
    ScreenReadable,
    Tiltable,
)
from nimbus.microscopes.jeol import ARM200FMicroscope, F200Microscope
from nimbus.microscopes.jeol.base import (
    GunMismatchError,
    JEOLMicroscopeBase,
    deg_to_rad,
    m_to_nm,
    nm_to_m,
    s_to_us,
)
from nimbus.microscopes.jeol.models import (
    ARM200F,
    EXCLUDED_CALLS,
    F200,
    MODELS,
    emitter_type_for,
    model_spec,
)
from nimbus.microscopes.transport import InProcessTransport
from nimbus.microscopes.types import ScreenPosition

# gun 12 = CFEG (ARM200F type) — valid for both declared models
_GUN_CFEG = 12
_GUN_PLAIN_FEG = 3
_GUN_ARM300F = 13


def _handlers(*, model="f200", gun=_GUN_CFEG, offline=False, **extra):
    # offline=False by default: these fakes stand in for a real instrument, and
    # the gun check is deliberately skipped when a server reports offline. The
    # fixture used to declare offline=True for everything, which was harmless
    # only while nothing read the flag — the moment the client honoured it, the
    # gun check silently stopped running across the whole suite.
    base = {
        "identify": lambda msg: {"model": model, "gun_type": gun, "offline": offline},
    }
    base.update(extra)
    return base


def _f200(**kw):
    return F200Microscope(InProcessTransport(_handlers(**kw)))


class _FakeBlanker:
    """Enough of PyJEM's Def3 to exercise the unblank/restore bracket."""

    def __init__(self, blanked=False):
        self.blanked = blanked
        self.calls = []

    def GetBeamBlank(self):
        self.calls.append(("get", self.blanked))
        return 1 if self.blanked else 0

    def SetBeamBlank(self, status):
        self.blanked = bool(int(status))
        self.calls.append(("set", self.blanked))


class JEOLControlForTest:
    """``JEOLControl`` without its PyJEM constructor.

    The class is instantiable only on a machine with a licensed PyJEM install,
    so the methods under test are borrowed onto a bare object instead. Methods
    are taken from the real class rather than reimplemented, so a change there
    is seen here.
    """

    from nimbus.servers.jeol.server import JEOLControl as _real

    acquire_haadf = _real.acquire_haadf
    _decode_frame = _real._decode_frame
    _require_ok = staticmethod(_real._require_ok)
    _coerce_bool = staticmethod(_real._coerce_bool)
    _beam_unblanked = _real._beam_unblanked
    get_beam_blanked = _real.get_beam_blanked
    set_beam_blanked = _real.set_beam_blanked
    _coerce_inserted = staticmethod(_real._coerce_inserted)


# --- identity ------------------------------------------------------------


def test_connect_verifies_model_and_gun():
    mic = _f200()
    assert mic.gun_type == _GUN_CFEG
    assert mic.emitter_type == "cold_field_emission"


def test_wrong_server_model_refuses_to_connect():
    """An F200 client pointed at an ARM200F server must not proceed."""
    with pytest.raises(GunMismatchError, match="arm200f"):
        _f200(model="arm200f")


def test_unexpected_gun_refuses_to_connect():
    """A gun this model never has means something is wrong. Stop."""
    with pytest.raises(GunMismatchError, match="gun type"):
        _f200(gun=_GUN_ARM300F)


def test_mismatch_message_names_both_values():
    """The error has to say what was declared AND what was found."""
    with pytest.raises(GunMismatchError) as exc:
        _f200(gun=_GUN_ARM300F)
    text = str(exc.value)
    assert "f200" in text
    assert "13" in text or "ARM300F" in text


def test_f200_accepts_either_feg_flavour_for_now():
    """Which FEG the F200 reports is unknown until read on the instrument."""
    for gun in (_GUN_PLAIN_FEG, _GUN_CFEG):
        mic = _f200(gun=gun)
        assert mic.gun_type == gun


def test_arm200f_is_a_real_second_model():
    """A model layer with one implementation is hardcoding with extra steps."""
    mic = ARM200FMicroscope(
        InProcessTransport(_handlers(model="arm200f", gun=_GUN_CFEG))
    )
    assert mic.MODEL.has_six_axis_stage is True
    assert F200Microscope.MODEL.has_six_axis_stage is False
    assert mic.MODEL is not F200Microscope.MODEL


def test_arm200f_rejects_a_plain_feg():
    """The ARM200F guns are enumerated; a generic FEG is not one of them."""
    with pytest.raises(GunMismatchError):
        ARM200FMicroscope(
            InProcessTransport(_handlers(model="arm200f", gun=_GUN_PLAIN_FEG))
        )


def test_an_offline_server_does_not_fail_the_gun_check():
    """Offline mode must not be blocked by verifying a canned value.

    PyJEM's stubs report gun 14 (ARM300F CFEG); the F200 accepts 3, 11, 12, 19
    and 20. Checking the stub against the model therefore refused **every**
    offline connection — blocking exactly the rehearsal offline mode exists
    for, on a machine where the alternative is spending beam time. Seen on the
    JEM-F200 deployment 2026-08-18, whose real gun reads 3.
    """
    mic = F200Microscope(
        InProcessTransport(
            {"identify": lambda msg: {"model": "f200", "gun_type": 14, "offline": True}}
        )
    )
    assert mic.offline is True


def test_an_offline_session_claims_no_emitter_type():
    """A stub's gun is not this instrument's gun, and must not be archived.

    ``emitter_type`` is NXem-required and comes from the gun index. Recording
    "cold_field_emission" because a stub said so would put an unmeasured claim
    into an archive, which is worse than leaving it absent — nothing
    downstream could tell it was invented.
    """
    mic = F200Microscope(
        InProcessTransport(
            {"identify": lambda msg: {"model": "f200", "gun_type": 14, "offline": True}}
        )
    )
    assert mic.gun_type is None
    assert mic.emitter_type is None


def test_the_model_check_still_applies_offline():
    """Only the gun comparison is meaningless offline.

    ``--model`` is the operator's declaration, not a stub's reading, so
    pointing an F200 client at an arm200f server is a real mistake either way.
    """
    with pytest.raises(GunMismatchError, match="arm200f"):
        F200Microscope(
            InProcessTransport(
                {
                    "identify": lambda msg: {
                        "model": "arm200f", "gun_type": 14, "offline": True
                    }
                }
            )
        )


def test_a_live_session_still_verifies_the_gun():
    """The guard must not be weakened for real sessions.

    A mislabelled live session writes subtly wrong metadata into every archive
    it produces, and nothing downstream can detect it.
    """
    with pytest.raises(GunMismatchError, match="gun type"):
        F200Microscope(
            InProcessTransport(
                {
                    "identify": lambda msg: {
                        "model": "f200", "gun_type": 14, "offline": False
                    }
                }
            )
        )
    # And absent means live, not offline.
    with pytest.raises(GunMismatchError):
        _f200(gun=_GUN_ARM300F)


def test_base_class_alone_is_not_usable():
    with pytest.raises(TypeError, match="MODEL"):
        JEOLMicroscopeBase(InProcessTransport(_handlers()))


def test_gun_type_fills_the_required_nxem_emitter_type():
    """NXem requires electron_source/emitter_type; this is where it comes from."""
    assert emitter_type_for(11) == "thermionic_field_emission"
    assert emitter_type_for(12) == "cold_field_emission"
    assert emitter_type_for(3) == "field_emission"
    assert emitter_type_for(999) is None, "unknown guns must not be guessed"


# --- protocol conformance ------------------------------------------------


def test_satisfies_the_acquisition_protocols():
    mic = _f200()
    assert isinstance(mic, Tiltable)
    assert isinstance(mic, InstrumentState)
    assert isinstance(mic, ScreenReadable)


def test_can_read_the_screen_but_not_drive_it():
    """The capability split that the second vendor forced.

    ``Detector3.SetScreen`` is on the DO NOT TOUCH list, so JEOL must never
    move the screen — but it can report where it is, and the snapshot needs
    that. Before ScreenReadable was split out, JEOL failed a combined protocol
    and the archive recorded 'cannot read the screen', which was untrue.
    """
    mic = _f200()
    assert isinstance(mic, ScreenReadable)
    assert not isinstance(mic, ScreenControl), (
        "JEOL must not expose screen drive: SetScreen is excluded"
    )


def test_tfs_still_satisfies_the_stronger_protocol():
    """The split must not weaken the vendor that could already do both."""
    from nimbus.microscopes.mock import MockMicroscope

    assert isinstance(MockMicroscope(), ScreenControl)
    assert isinstance(MockMicroscope(), ScreenReadable)


def test_the_snapshot_records_a_jeol_screen_rather_than_a_false_null():
    """The bug the split fixes, asserted end to end."""
    from nimbus.metadata.snapshot import acquisition_snapshot

    mic = _f200(
        get_screen_position=lambda msg: 2,
        get_instrument_state=lambda msg: {"magnification": 91000.0},
        get_stage_pos=lambda msg: [0.0, 0.0, 0.0, 0.0, 0.0],
    )
    snap = acquisition_snapshot(mic, sample_id="fkf-test-20260808-01")
    assert snap["screen_position"] == str(ScreenPosition.UP)
    assert "screen_position" not in snap.get("unavailable_reasons", {})


# --- units at the boundary ----------------------------------------------


def test_stage_position_is_converted_to_metres_and_radians():
    """JEOL reports nm and degrees; nimbus is metres and radians."""
    mic = _f200(get_stage_pos=lambda msg: [1000.0, -2000.0, 500.0, 15.0, -3.0])
    pos = mic.get_stage_position()
    assert pos.x == pytest.approx(1e-6)  # 1000 nm
    assert pos.y == pytest.approx(-2e-6)
    assert pos.z == pytest.approx(5e-7)
    assert pos.alpha == pytest.approx(math.radians(15.0))
    assert pos.beta == pytest.approx(math.radians(-3.0))


def test_stage_move_sends_vendor_units_on_the_wire():
    """The protocol takes metres/radians; the wire must carry nm/degrees."""
    sent = {}

    def move(msg):
        sent.update(msg)
        return [0.0, 0.0, 0.0, 0.0, 0.0]

    mic = _f200(move_stage_delta=move)
    mic.move_stage_by(dx=1e-6, da=math.radians(2.0))

    assert sent["dX"] == pytest.approx(1000.0), "metres must become nanometres"
    assert sent["dA"] == pytest.approx(2.0), "radians must become degrees"


def test_dwell_is_seconds_at_the_protocol_and_microseconds_on_the_wire():
    sent = {}

    def acquire(msg):
        sent.update(msg)
        return (np.zeros((4, 4), dtype=np.int16), 1e-9)

    mic = _f200(acquire_haadf=acquire)
    mic.acquire_haadf(dwell=3e-6, shape=(4, 4))
    assert sent["dwell_us"] == pytest.approx(3.0)


def test_conversion_helpers_round_trip():
    assert nm_to_m(m_to_nm(1.5e-7)) == pytest.approx(1.5e-7)
    assert deg_to_rad(90.0) == pytest.approx(math.pi / 2)
    assert s_to_us(1e-6) == pytest.approx(1.0)
    assert nm_to_m(None) is None, "None must survive conversion, not become 0"


def test_acquired_frame_records_its_rotation():
    mic = _f200(acquire_haadf=lambda msg: (np.zeros((4, 4), dtype=np.int16), 2e-9))
    frame = mic.acquire_haadf(dwell=1e-6, shape=(4, 4))
    assert frame.rot90_k == F200Microscope.HAADF_ROT90_K
    assert frame.pixel_size_m == pytest.approx(2e-9)
    assert frame.unit == "m"


# --- rotation: applied, not merely announced -----------------------------
#
# Until 2026-08-16 acquire_haadf set ``rot90_k`` on the frame and never
# rotated the array. Every test passed, because the constant was 0 on both
# declared models and ``np.rot90(a, k=0)`` is a no-op — so the bug was
# invisible until the on-scope measurement made the constant non-zero, which
# is precisely the measurement this phase exists to take.
#
# ``test_acquired_frame_records_its_rotation`` above is the test that should
# have caught it and could not: it compares the label against the constant,
# and both stay correct while the pixels go untouched. The image itself has
# to be checked.


def _rotating_f200(k, handler):
    """An F200 client whose *model* declares ``k`` rotations.

    Built through ``dataclasses.replace`` on the real ``ModelSpec`` rather
    than by setting a class constant, because setting the constant is now a
    ``TypeError`` — which is the point of the next test but makes this one
    read oddly if you skip it.
    """
    spec = dataclasses.replace(F200, haadf_rot90_k=k)
    cls = type("RotatingF200", (JEOLMicroscopeBase,), {"MODEL": spec})
    return cls(InProcessTransport(_handlers(acquire_haadf=handler)))


@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_a_declared_rotation_actually_moves_the_pixels(k):
    """The array the caller receives is ``np.rot90(raw, k)`` — not raw.

    Non-square and non-uniform on purpose: a square frame hides a transpose,
    and a constant frame hides every rotation.
    """
    raw = np.arange(24, dtype=np.int16).reshape((4, 6))
    mic = _rotating_f200(k, lambda msg: (raw, 1e-9))

    frame = mic.acquire_haadf(dwell=1e-6, shape=(4, 6))

    np.testing.assert_array_equal(frame.image, np.rot90(raw, k=k))
    assert frame.rot90_k == k, "the label must describe what was applied"
    if k % 2:
        assert frame.image.shape == (6, 4), "an odd k transposes the frame"


@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_a_targeted_pixel_round_trips_to_the_right_beam_position(k):
    """The consequence, stated as the beam sees it.

    This is why a label without a rotation is not cosmetic.
    ``geometry.pixel_to_beam_position_m`` *un-rotates* a displayed pixel to
    reach server coordinates, so it trusts the label completely. Pick a
    feature in the displayed image, ask where the beam should go, and it must
    land on that same feature's position in the un-rotated server frame.

    With the array unrotated but labelled, this fails for every k except 0 —
    the beam goes to the feature's mirror or its 90-degree neighbour, which
    on a real specimen means EDS from the wrong particle with nothing in the
    archive to say so.
    """
    from nimbus.microscopes.geometry import pixel_to_beam_position_m

    rows_orig, cols_orig, px = 4, 6, 1e-9
    marker_row, marker_col = 1, 2

    raw = np.zeros((rows_orig, cols_orig), dtype=np.int16)
    raw[marker_row, marker_col] = 99

    mic = _rotating_f200(k, lambda msg: (raw, px))
    frame = mic.acquire_haadf(dwell=1e-6, shape=(rows_orig, cols_orig))

    # Where the feature appears to whoever is looking at the frame.
    (found_row,), (found_col,) = np.nonzero(frame.image)

    beam_x, beam_y = pixel_to_beam_position_m(
        (int(found_row), int(found_col)),
        frame.image.shape,
        px,
        rot90_k=frame.rot90_k,
    )

    assert beam_x == pytest.approx((marker_row - rows_orig / 2.0) * px)
    assert beam_y == pytest.approx((marker_col - cols_orig / 2.0) * px)


def test_the_rotation_has_exactly_one_home():
    """Writing it in a client class body is an import-time error.

    ``ModelSpec.haadf_rot90_k`` existed with **zero readers** while each client
    carried its own copy, so recording an on-scope measurement in the model
    registry — the obvious place, and where every other per-model fact lives —
    silently did nothing. Two homes, one inert, and no way to tell them apart
    by reading either one.
    """
    with pytest.raises(TypeError, match="models.py"):

        class _WrongHome(JEOLMicroscopeBase):
            MODEL = F200
            HAADF_ROT90_K = 1


def test_the_client_takes_its_rotation_from_the_registry():
    """Change the spec, and the client changes with it."""
    spec = dataclasses.replace(F200, haadf_rot90_k=2)
    cls = type("SpecDriven", (JEOLMicroscopeBase,), {"MODEL": spec})

    assert cls.HAADF_ROT90_K == 2
    assert F200Microscope.HAADF_ROT90_K == F200.haadf_rot90_k
    assert ARM200FMicroscope.HAADF_ROT90_K == ARM200F.haadf_rot90_k


def test_both_vendors_mean_the_same_thing_by_rot90_k():
    """``rot90_k`` is "already applied" on TFS and must mean that on JEOL too.

    Themis declares k=1 and rotates; the JEOL clients declared a k and did
    not. A field whose meaning depends on which vendor produced the frame is
    unreadable years later, when the only thing left is the archive.
    """
    from nimbus.microscopes.tfs.themis import ThemisMicroscope

    raw = np.arange(24, dtype=np.int16).reshape((4, 6))

    jeol = _rotating_f200(1, lambda msg: (raw, 1e-9))
    tfs = ThemisMicroscope(InProcessTransport({"HAADF": lambda msg: (raw, 1e-9, 1e-9, "m")}))

    jeol_frame = jeol.acquire_haadf(dwell=1e-6, shape=(4, 6))
    tfs_frame = tfs.acquire_haadf(dwell=1e-6, shape=(4, 6))

    assert jeol_frame.rot90_k == tfs_frame.rot90_k == 1
    np.testing.assert_array_equal(jeol_frame.image, tfs_frame.image)


# --- beam positioning ----------------------------------------------------


def test_beam_position_crosses_the_wire_in_metres():
    """The protocol is metres end to end; pixels are a server-side detail.

    Only the server knows the live imaging area and pixel calibration, so it
    resolves metres to scan pixels. The client must not send pixels, or the
    two sides would each need the calibration and could disagree.
    """
    sent = {}

    def acquire(msg):
        sent.update(msg)
        return (np.zeros((64, 64), dtype=np.int16), 1e-9)

    mic = _f200(acquire_haadf=acquire)
    mic.acquire_haadf(dwell=1e-6, shape=(64, 64), park_beam_at=(10e-9, 20e-9))

    assert sent["beam_m"] == (10e-9, 20e-9)
    assert "spot_xy" not in sent, "pixels are the server's business, not the wire's"


class _FakeControl:
    """Enough of JEOLControl to exercise its coordinate maths without PyJEM."""

    def __init__(self, pixel_size):
        self._pixel_size = pixel_size

    def _pixel_size_m(self, shape):
        return self._pixel_size


def test_server_beam_conversion_inverts_the_geometry_helper():
    """metres -> pixels on the server must undo pixel_to_beam_position_m.

    Asserted rather than assumed: if these two drift apart, the beam parks
    somewhere plausible and the spectrum comes from the wrong feature, which
    no downstream check would catch.
    """
    from nimbus.microscopes.geometry import pixel_to_beam_position_m
    from nimbus.servers.jeol.server import JEOLControl

    shape, pixel_size = (128, 128), 1e-9
    for original_px in [(30, 90), (0, 0), (64, 64), (127, 5)]:
        beam_m = pixel_to_beam_position_m(original_px, shape, pixel_size)
        got = JEOLControl._beam_m_to_scan_px(_FakeControl(pixel_size), beam_m, shape)
        assert got == original_px, f"round trip failed for {original_px}"


def test_server_refuses_to_park_the_beam_without_a_pixel_size():
    """Refusing beats guessing: a guessed position acquires from the wrong place
    and still looks like a successful acquisition."""
    from nimbus.servers.jeol.server import JEOLControl

    with pytest.raises(RuntimeError, match="pixel size"):
        JEOLControl._beam_m_to_scan_px(_FakeControl(None), (0.0, 0.0), (8, 8))


# --- instrument state ----------------------------------------------------


def test_state_returns_every_field_and_converts_vendor_units():
    mic = _f200(
        get_instrument_state=lambda msg: {
            "magnification": 91000.0,
            "high_tension": 200_000.0,
            "camera_length_nm": 1.15e8,  # 115 mm
            "rotation_deg": 90.0,
            "emission_current_ua": 0.05,
            "_unavailable": {"eds_dead_time": "no acquisition running"},
        }
    )
    state = mic.get_instrument_state()

    assert set(INSTRUMENT_STATE_FIELDS) <= set(state)
    assert state["magnification"] == pytest.approx(91000.0)
    assert state["camera_length"] == pytest.approx(0.115)
    assert state["rotation"] == pytest.approx(math.pi / 2)
    assert state["emission_current"] == pytest.approx(5e-8)  # 0.05 uA
    assert state["_unavailable"]["eds_dead_time"] == "no acquisition running"


def test_an_uncalibrated_model_does_not_write_a_raw_integer_as_a_length():
    """NXem types defocus as NX_LENGTH. An uncalibrated integer is not one.

    The value is preserved with a reason rather than converted by an invented
    factor, which would put a plausible wrong length in every archive. Uses
    ARM200F because it has no calibration — the F200 acquired one on
    2026-08-19 and now converts.
    """
    mic = ARM200FMicroscope(
        InProcessTransport(
            _handlers(
                model="arm200f",
                get_instrument_state=lambda msg: {"defocus_raw": 32768},
            )
        )
    )
    state = mic.get_instrument_state()

    assert state["defocus"] is None
    reason = state["_unavailable"]["defocus"]
    assert "32768" in reason and "NX_LENGTH" in reason and "arm200f" in reason


def test_the_f200_converts_defocus_with_the_measured_factor():
    """One raw unit is one angstrom, measured against the instrument's own UI.

    JEM-F200, 2026-08-19: GetDefocus returned -1162 while TEM Center displayed
    -116.2 nm. It cross-checks against the 2026-08-11 session, where
    SetObjFocus(10) moved GetDefocus 0 -> 140 — 14 nm over ten knob steps.
    """
    mic = _f200(get_instrument_state=lambda msg: {"defocus_raw": -1162})
    state = mic.get_instrument_state()

    assert state["defocus"] == pytest.approx(-116.2e-9)
    assert "defocus" not in state.get("_unavailable", {})


def test_the_calibration_has_exactly_one_home():
    """On the ModelSpec, like the rotation — not a constant in the client.

    An ARM200F must not inherit the F200's factor by being the same vendor.
    """
    assert F200.defocus_raw_to_m == 1e-10
    assert ARM200F.defocus_raw_to_m is None


def test_get_defocus_returns_metres_where_calibrated():
    mic = _f200(get_instrument_state=lambda msg: {"defocus_raw": -1162})
    assert mic.get_defocus() == pytest.approx(-116.2e-9)


def test_get_defocus_still_refuses_for_an_uncalibrated_model():
    mic = ARM200FMicroscope(InProcessTransport(_handlers(model="arm200f")))
    with pytest.raises(NotImplementedError, match="arm200f"):
        mic.get_defocus()


# --- screen --------------------------------------------------------------


@pytest.mark.parametrize(
    "index, expected",
    [
        (0, ScreenPosition.DOWN),
        (1, ScreenPosition.UNKNOWN),  # 7 degrees — no nimbus equivalent
        (2, ScreenPosition.UP),
        (99, ScreenPosition.UNKNOWN),
    ],
)
def test_screen_positions_map_without_collapsing_the_middle_state(index, expected):
    """JEOL has three screen angles; nimbus has two.

    The 7-degree state maps to UNKNOWN rather than DOWN on purpose: it is a
    real, distinguishable position and recording it as DOWN would be a false
    statement in the archive.
    """
    mic = _f200(get_screen_position=lambda msg: index)
    assert mic.get_screen_position() is expected


# --- safety --------------------------------------------------------------


def test_no_excluded_call_is_wired_into_the_client_or_server():
    """Enforced, not merely omitted.

    A client that happens not to call SetOrg today is one refactor away from
    calling it, so the exclusion list is asserted against the source.
    """
    from pathlib import Path

    import nimbus.microscopes.jeol as jeol_pkg
    import nimbus.servers.jeol as jeol_server_pkg

    sources = []
    for pkg in (jeol_pkg, jeol_server_pkg):
        for path in Path(pkg.__file__).parent.glob("*.py"):
            sources.append((path.name, path.read_text()))

    for excluded in EXCLUDED_CALLS:
        method = excluded.rsplit(".", 1)[-1]
        for name, text in sources:
            if name == "models.py":
                continue  # the list itself lives here
            assert f".{method}(" not in text, (
                f"{name} calls {excluded}, which is on the DO NOT TOUCH list"
            )


def test_excluded_list_covers_the_calls_with_no_tfs_analogue():
    """Two entries would be missed by porting the TFS list across."""
    assert "Stage3.SetOrg" in EXCLUDED_CALLS
    assert "detector.Detector.AutoZ" in EXCLUDED_CALLS


def test_the_eds_detector_stays_excluded():
    """The boundary that did NOT move when HAADF insert/retract was allowed.

    Porting the TFS list brought both across together, but they are not the
    same risk: the TFS entry is an EDS detector entering the column beside the
    specimen, while a HAADF sits below it and moving it is routine. Asserted
    positively so that "we allowed detector motion" cannot quietly grow to
    include the EDS one.
    """
    assert "eds.acquisition.set_detector_status" in EXCLUDED_CALLS
    assert "Detector3.SetPosition" in EXCLUDED_CALLS, (
        "TEM3-level detector positioning is a different call and was not part "
        "of the 2026-08-14 decision"
    )


def test_haadf_insert_and_retract_are_deliberately_allowed():
    """Removed from the list on purpose, not lost in an edit.

    The camera cannot see past an inserted HAADF, so diffraction requires
    retracting it. Excluding the call never stopped that motion happening — it
    only stopped it being automated, which is incompatible with unattended
    operation.
    """
    assert "detector.Detector.insert" not in EXCLUDED_CALLS
    assert "detector.Detector.retract" not in EXCLUDED_CALLS


# --- the forced duplications stay in step --------------------------------


def _client_routes() -> set[str]:
    """Every RPC route name the JEOL client sends."""
    import re
    from pathlib import Path

    import nimbus.microscopes.jeol as pkg

    routes: set[str] = set()
    for path in Path(pkg.__file__).parent.glob("*.py"):
        routes |= set(re.findall(r'_call\(\s*"([a-z_]+)"', path.read_text()))
    return routes


def _server_routes() -> set[str]:
    """Every RPC route name the JEOL server answers."""
    import re
    from pathlib import Path

    import nimbus.servers.jeol.server as server

    text = Path(server.__file__).read_text()
    return set(re.findall(r'instruction == "([a-z_]+)"', text))


def test_every_route_the_client_calls_is_served():
    """Client and server must agree on the wire, and nothing enforces that.

    The two halves live in different packages and cannot import each other —
    the server deliberately imports nothing from nimbus so it can run on a
    constrained Python. So a client route with no server handler is invisible
    until someone connects to real hardware, which is the worst possible time
    to discover it. This test is the only thing standing between those.
    """
    missing = _client_routes() - _server_routes()
    assert not missing, (
        f"the client calls routes the server does not implement: "
        f"{sorted(missing)}. Add a handler in servers/jeol/server.py::_dispatch."
    )


#: Routes the transport issues directly rather than through the client's
#: ``_call``: the connect handshake and the ownership protocol. They are not
#: dead, they simply belong to a lower layer.
_TRANSPORT_ROUTES = {"ping", "acquire_lock", "release_lock", "lock_status"}


def test_no_dead_routes_on_the_server():
    """The other direction: a handler nobody calls is dead weight."""
    unused = _server_routes() - _client_routes() - _TRANSPORT_ROUTES
    assert not unused, f"server implements routes nothing calls: {sorted(unused)}"


def test_server_model_list_matches_the_client_registry():
    """The server cannot import nimbus, so the list exists twice."""
    from nimbus.servers.jeol.server import _MODELS

    assert set(_MODELS) == set(MODELS)


def test_server_state_fields_match_the_canonical_list():
    from nimbus.servers.jeol.server import _INSTRUMENT_STATE_FIELDS

    assert _INSTRUMENT_STATE_FIELDS == INSTRUMENT_STATE_FIELDS


def test_unknown_model_names_the_declared_ones():
    with pytest.raises(KeyError, match="declared models"):
        model_spec("titan")


# --- PyJEM, only where it exists -----------------------------------------


def test_offline_stubs_if_a_licensed_install_is_present():
    """Runs only where PyJEM is installed.

    Skipped rather than vendored: the licence forbids reproducing any part of
    it and forbids taking it out of the Country of Installation, so this can
    never be a CI-guaranteed test.
    """
    TEM3 = pytest.importorskip(
        "PyJEM.offline.TEM3", reason="no licensed PyJEM install on this machine"
    )
    assert TEM3.connect() is True
    gun = TEM3.GUN3()
    assert isinstance(gun.GetGunTypeEx(), int)


# --- decoding a frame the detector refused to produce ---------------------
#
# Observed on the JEM-F200, 2026-08-11: snapshot_rawdata() returns
# {'status': 'Select Detector is not Active!'} instead of bytes when the HAADF
# is not active. It reports the failure in-band rather than raising, and the
# vendor's own documented example calls np.frombuffer straight on the result.


def _decode(raw, width=4, height=4):
    import nimbus.servers.jeol.server as server

    return server.JEOLControl._decode_frame(None, raw, width, height)


def test_a_status_dict_becomes_a_readable_error_not_a_numpy_typeerror():
    """The failure mode this actually has on hardware.

    Without the check the caller gets "a bytes-like object is required, not
    'dict'" from inside numpy, which says nothing about the detector being off
    — and that is exactly the message the on-scope run produced.
    """
    import pytest

    with pytest.raises(RuntimeError, match="not Active"):
        _decode({"status": "Select Detector is not Active!"})


def test_the_error_names_the_likely_cause():
    """A server-side error is read by someone at the microscope, not a
    debugger; it should say what to go and check."""
    import pytest

    with pytest.raises(RuntimeError, match="TEM rather than STEM"):
        _decode({"status": "Select Detector is not Active!"})


def test_an_unexpected_type_is_also_refused_rather_than_passed_to_numpy():
    import pytest

    with pytest.raises(RuntimeError, match="expected bytes"):
        _decode(None)


def test_real_bytes_still_decode():
    """The check must not cost the normal path."""
    import numpy as np

    raw = np.arange(16, dtype="<i2").tobytes()
    out = _decode(raw, width=4, height=4)
    assert out.shape == (4, 4)
    assert out[0, 0] == 0 and out[3, 3] == 15


# --- pixel size from PixelsPerMeter --------------------------------------
#
# Source found 2026-08-11: OutputImageInformation.PixelsPerMeter, already in
# the settings dict the server fetches. Read as an image-plane resolution and
# divided by magnification it yields exactly-round fields of view; read as a
# specimen scale it yields 390 um pixels, which the bounds check rejects.


class _FakeOptics:
    """Enough of the PyJEM surface for _pixel_size_m, and nothing more.

    The bounds come from the real class rather than being restated, so a change
    to them is exercised here instead of being shadowed by a stale copy.
    """

    @property
    def _PIXEL_SIZE_BOUNDS_M(self):
        from nimbus.servers.jeol.server import JEOLControl

        return JEOLControl._PIXEL_SIZE_BOUNDS_M

    def __init__(self, horizontal=2560.0, vertical=None, magnification=100000.0,
                 settings=None):
        self._horizontal = horizontal
        self._vertical = horizontal if vertical is None else vertical
        self._magnification = magnification
        self._settings = settings

    # stands in for _haadf()
    def _haadf(self):
        return self, "HAADF"

    def get_detectorsetting(self):
        if self._settings is not None:
            return self._settings
        return {
            "ImagingArea": {"X": 0, "Y": 0, "Width": 512, "Height": 512},
            "OutputImageInformation": {
                "DataBits": 16,
                "ImageSize": {"Width": 512, "Height": 512},
                "PixelsPerMeter": {
                    "Horizontal": self._horizontal,
                    "Vertical": self._vertical,
                },
            },
        }

    @property
    def _eos(self):
        magnification = self._magnification

        class _EOS:
            @staticmethod
            def GetMagValue():
                return [magnification, "x", f"x{magnification:g}"]

        return _EOS

    def _pixel_size_m(self, shape):
        """Delegates to the real implementation.

        Present so _beam_m_to_scan_px can be driven against this fake without
        stubbing the value it is supposed to be computing — the integration is
        the thing worth testing.
        """
        from nimbus.servers.jeol.server import JEOLControl

        return JEOLControl._pixel_size_m(self, shape)


def _pixel_size(**kw):
    from nimbus.servers.jeol.server import JEOLControl

    return JEOLControl._pixel_size_m(_FakeOptics(**kw), (512, 512))


def test_pixel_size_matches_the_calibration_femtus_reports():
    """Anchored on FEMTUS's **reported** calibration, not a hand-measured bar.

    ``CalibrationCoefficients.Scale`` from the JEM-F200 worksheet, 2026-08-17.
    These are exact to every digit the instrument prints, at two magnifications
    an order of magnitude apart and on two different detectors.

    This replaces an earlier anchor of 0.11% against a scale bar measured by
    eye. That tolerance described the error of reading a bar off a screen, not
    anything about the instrument, and carrying it here gave a machine-reported
    constant the precision of a manual measurement.
    """
    # HAADF, 50 000x, 1024 px image
    assert _pixel_size(horizontal=5120.0, magnification=50000.0) == pytest.approx(
        3.90625e-9, rel=1e-12
    )
    # SKYFiberBottom camera, 600 000x, 2048 px image
    assert _pixel_size(horizontal=188583.05272953512, magnification=600000.0) == (
        pytest.approx(0.008837839045149998e-9, rel=1e-12)
    )


def test_the_two_sources_are_not_independent():
    """**The limit of the agreement above, asserted so it is not forgotten.**

    FEMTUS's ``Scale`` and PyJEM's ``PixelsPerMeter`` both evaluate
    ``1/(ppm x mag)``. Their agreement shows the two programs share one
    convention; it cannot show the convention gives the distance on the
    specimen, because neither source measures the specimen.

    That distinction was glossed over once already — exact agreement was
    reported as the pixel size being "closed" — and the first physical check,
    a stage displacement, disagreed by a factor of 2.2. This test exists so the
    next reader meets the caveat next to the confirmation.
    """
    ppm, mag, pixels = 5120.0, 50000.0, 1024
    model = _pixel_size(horizontal=ppm, magnification=mag)

    # FEMTUS's number is derived the same way, so it cannot fail to agree.
    femtus_reported = 1.0 / (ppm * mag)
    assert model == femtus_reported

    # A physical displacement is a different kind of evidence, and on
    # 2026-08-17 it did not match: 195.3125 nm of commanded stage motion at
    # 120 000x moved the image 27 px where this model predicts 60.
    stage_nm, observed_px = 195.3125, 27.0
    model_120k = _pixel_size(horizontal=2560.0, magnification=120000.0)
    predicted_px = stage_nm * 1e-9 / model_120k
    assert predicted_px == pytest.approx(60.0, rel=0.01)
    assert observed_px / predicted_px == pytest.approx(0.45, rel=0.05), (
        "the recorded stage-vs-model discrepancy; check 7c separates backlash "
        "from a calibration error"
    )

    assert model * pixels == pytest.approx(4.0e-6, rel=1e-9), "4 um field"


def test_the_reference_plane_is_200_mm():
    """FOV x magnification recovers the plate dimension, from either source."""
    pixel = _pixel_size(horizontal=2560.0, magnification=50000.0)
    assert pixel * 512 * 50000 == pytest.approx(0.200, rel=1e-9)


def test_a_pixel_size_is_meaningless_without_its_pixel_count():
    """The mistake this suite exists to prevent, made explicit.

    Reading the 1024-vs-512 sampling ratio as a physical factor of two — and
    inventing a 0.100 m reference plane to explain it — is an error that was
    actually made here. It looks like a real constant; it is a pixel-count
    ratio. Same field, different sampling, same physics.

    Stated in exact reported values: 2560 px/m at 512 px and 5120 px/m at
    1024 px, both 4.000 um.
    """
    at_512 = _pixel_size(horizontal=2560.0, magnification=50000.0)
    at_1024 = _pixel_size(horizontal=5120.0, magnification=50000.0)

    assert at_512 / at_1024 == pytest.approx(2.0, rel=1e-12), "exactly 2, not 1.998"
    assert at_512 * 512 == pytest.approx(at_1024 * 1024, rel=1e-12)
    assert at_512 * 512 == pytest.approx(4.0e-6, rel=1e-9)


def test_pixel_size_scales_inversely_with_magnification():
    """The *form* of the relation, independent of the constant.

    Only one magnification has been measured, so this asserts what is
    structural — doubling the magnification halves the pixel — rather than
    pinning values that a second measurement might revise.
    """
    a = _pixel_size(horizontal=2560.0, magnification=25000.0)
    b = _pixel_size(horizontal=2560.0, magnification=50000.0)
    assert a == pytest.approx(2.0 * b)


def test_a_specimen_scale_reading_is_rejected_by_the_bounds():
    """The misinterpretation this guards against.

    If PixelsPerMeter were ever treated as a specimen scale, pixels would come
    out at ~390 um. That must not reach an archive.
    """
    assert _pixel_size(horizontal=2560.0, magnification=1.0) is None


def test_non_square_pixels_refuse_rather_than_using_the_horizontal():
    """One scalar cannot express two axes, and silently taking the horizontal
    would displace the beam along one axis only — the hardest error to see."""
    assert _pixel_size(horizontal=2560.0, vertical=1280.0) is None
    # A float-noise difference is not non-square.
    assert _pixel_size(horizontal=2560.0, vertical=2560.0000001) is not None


def test_absent_data_is_a_null_not_a_crash():
    """Older firmware without the key must still return a usable HAADF frame;
    the scale is simply unknown."""
    assert _pixel_size(settings={"ImagingArea": {"Width": 512}}) is None
    assert _pixel_size(settings={"OutputImageInformation": {}}) is None
    assert _pixel_size(horizontal=0.0) is None


def test_beam_parking_now_works_once_the_pixel_size_resolves():
    """The whole point: point EDS on JEOL was blocked on this returning None."""
    from nimbus.microscopes.geometry import pixel_to_beam_position_m
    from nimbus.servers.jeol.server import JEOLControl

    optics = _FakeOptics(horizontal=2560.0, magnification=100000.0)
    pixel = JEOLControl._pixel_size_m(optics, (512, 512))
    beam_m = pixel_to_beam_position_m((100, 300), (512, 512), pixel)
    got = JEOLControl._beam_m_to_scan_px(optics, beam_m, (512, 512))
    assert got == (100, 300)


# --- detector mechanics --------------------------------------------------
#
# Off the DO NOT TOUCH list as of 2026-08-14. Exposed as capability only: the
# camera cannot see past an inserted HAADF, so diffraction requires retracting
# it, and that sequencing belongs to the workflow rather than to acquire_*.


def test_jeol_satisfies_detector_mechanics():
    assert isinstance(_f200(), DetectorMechanics)


@pytest.mark.parametrize(
    "raw, expected",
    [
        # MEASURED on the F200, 2026-08-17, detector physically in then out.
        ("True", True),
        ("False", False),
        # bool('False') is True, which is what the original code returned.
        ("false", False),
        ("TRUE", True),
        (" true ", True),
        # Shapes not seen but cheap to survive.
        (True, True),
        (False, False),
        (1, True),
        (0, False),
        ({"Inserted": True}, True),
        ({"Inserted": False}, False),
        ({"Inserted": "False"}, False),
        (None, False),
    ],
)
def test_insert_state_strings_are_read_as_booleans(raw, expected):
    """``get_insert_state()`` returns the STRING 'True' or 'False' on the F200.

    Measured, not assumed — both values were captured back to back with the
    detector physically in and then physically out.

    The obvious reading is wrong in the dangerous direction: ``bool('False')``
    is ``True``, since a non-empty string is truthy. So a retracted detector
    reported as inserted, and ``retract_detector()`` returned True immediately
    after retracting it. A caller trusting that would take a diffraction
    pattern through a detector it had been told was out of the beam.
    """
    from nimbus.servers.jeol.server import JEOLControl

    assert JEOLControl._coerce_inserted(raw) is expected


def test_non_square_scans_are_refused_before_the_instrument_is_touched():
    """A non-square imaging area froze the detector service on the F200.

    Observed directly on 2026-08-17 at 256x128. Undiagnosed, and not being
    chased — this instrument is used with square scans.

    Refusing also retires an open question instead of deferring it. JEOL's
    detector code reshapes width-first, a transpose relative to the
    (rows, cols) nimbus uses everywhere else, and nothing has ever settled
    which is correct for a non-square buffer. While frames are square the two
    readings are the same array. A non-square frame would revive that ambiguity
    *and* risk the freeze, and a silently transposed frame puts the beam on the
    wrong feature with nothing in the archive to show it.

    Refused **before** any setter runs: the freeze happened inside
    set_imaging_area, so validating afterwards would be validating too late.
    """
    touched = []

    class _Detector:
        def __getattr__(self, name):
            def record(*args, **kwargs):
                touched.append(name)
            return record

    class _Control(JEOLControlForTest):
        def _haadf(self):
            return _Detector(), "HAADF"

    control = _Control()
    with pytest.raises(ValueError, match="non-square"):
        control.acquire_haadf(dwell_us=5.0, shape=(128, 256))

    assert not touched, f"the instrument was touched before refusing: {touched}"


@pytest.mark.parametrize("shape", [(512, 512), (256, 256), (8, 8)])
def test_square_scans_are_allowed(shape):
    """The refusal must be about inequality, not about size."""
    calls = {}

    class _Detector:
        def set_exposuretime_value(self, value):
            calls["exposure"] = value

        def set_imaging_area(self, Width, Height):
            calls["area"] = (Width, Height)

        def set_scanmode(self, mode):
            calls["scanmode"] = mode

        def snapshot_rawdata(self):
            return np.zeros(shape, dtype="<i2").tobytes()

    class _Control(JEOLControlForTest):
        _def3 = _FakeBlanker()

        def _haadf(self):
            return _Detector(), "HAADF"

        def _pixel_size_m(self, shape):
            return 1e-9

    image, pixel = _Control().acquire_haadf(dwell_us=5.0, shape=shape)
    assert image.shape == shape
    assert calls["area"] == (shape[1], shape[0])


@pytest.mark.parametrize(
    "reply",
    [
        {"status": "FAILED"},
        {"status": "failed"},
        {"status": "Select Detector is not Active!"},
    ],
)
def test_a_refused_setter_raises_instead_of_hanging(reply):
    """PyJEM setters report refusal in band and do not raise.

    Measured on the F200, 2026-08-17: ``set_imaging_area`` returns
    ``{'status': 'FAILED'}`` when the scan is in Ronchigram mode, and succeeds
    on identical arguments once switched to Scan.

    Dropping that return turned a refused setting into an apparent hang — the
    area was never applied, and ``snapshot_rawdata()`` waited on a raster that
    was never configured. Two on-scope sessions went into diagnosing that,
    blamed first on the scan shape and then on the dwell time.
    """
    from nimbus.servers.jeol.server import JEOLControl

    with pytest.raises(RuntimeError, match="Ronchigram"):
        JEOLControl._require_ok(reply, "set_imaging_area(512, 512)")


@pytest.mark.parametrize(
    "reply", [{"status": "OK"}, {"ScanRotation": 90.0}, {}, None, 0, "anything"]
)
def test_a_successful_setter_passes_through(reply):
    """Only a non-OK status is a failure.

    ``set_scanrotation`` replies ``{'ScanRotation': 90.0}`` with no status key
    at all, so treating every dict as suspect would break working calls.
    """
    from nimbus.servers.jeol.server import JEOLControl

    assert JEOLControl._require_ok(reply, "call") is reply


def test_the_imaging_area_refusal_stops_the_acquisition():
    """End to end: a refused area must not reach snapshot_rawdata."""
    reached = []

    class _Detector:
        def set_exposuretime_value(self, value):
            pass

        def set_imaging_area(self, Width, Height):
            return {"status": "FAILED"}

        def set_scanmode(self, mode):
            reached.append("set_scanmode")

        def snapshot_rawdata(self):
            reached.append("snapshot_rawdata")
            return b""

    class _Control(JEOLControlForTest):
        def _haadf(self):
            return _Detector(), "HAADF"

    with pytest.raises(RuntimeError, match="Ronchigram"):
        _Control().acquire_haadf(dwell_us=5.0, shape=(512, 512))

    assert "snapshot_rawdata" not in reached, (
        "the acquisition continued after the imaging area was refused — this "
        "is the hang, not a clean failure"
    )


def test_the_capability_is_genuinely_optional():
    """A mock with no detector mechanics must not satisfy it.

    If everything satisfied the protocol, `isinstance` would gate nothing and
    a workflow could not tell whether moving the detector was possible.
    """
    from nimbus.microscopes.mock import MockMicroscope

    assert not isinstance(MockMicroscope(), DetectorMechanics)


def test_insert_and_retract_report_the_resulting_state():
    """Not whether the request was accepted — what is true afterwards.

    The service answers `{"status": "OK"}` to a request it has merely received.
    A caller must not conclude the detector moved from that.
    """
    state = {"in": False}

    def inserted(msg):
        return state["in"]

    def do_insert(msg):
        state["in"] = True
        return state["in"]

    def do_retract(msg):
        state["in"] = False
        return state["in"]

    mic = _f200(
        get_detector_inserted=inserted,
        insert_detector=do_insert,
        retract_detector=do_retract,
    )
    assert mic.get_detector_inserted() is False
    assert mic.insert_detector() is True
    assert mic.get_detector_inserted() is True
    assert mic.retract_detector() is False


def test_acquisition_never_moves_the_detector_by_itself():
    """The scope boundary, asserted rather than assumed.

    Sequencing modalities is a workflow decision. Burying a physical motion
    inside acquire_haadf or acquire_ed is exactly how it stops being visible,
    and this test is what stops that drifting back in.
    """
    import ast
    import pathlib

    import nimbus.microscopes.jeol.base as base

    tree = ast.parse(pathlib.Path(base.__file__).read_text())
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        for fn in node.body:
            if not isinstance(fn, ast.FunctionDef):
                continue
            if not fn.name.startswith("acquire_"):
                continue
            calls = {
                n.func.attr
                for n in ast.walk(fn)
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
            }
            moved = calls & {"insert_detector", "retract_detector"}
            assert not moved, f"{fn.name} moves the detector: {moved}"



def test_the_server_can_bind_one_interface_rather_than_all():
    """``--bind`` exists, defaults to every interface, and reaches the socket.

    The FEMTUS machine sits on four networks at once — a VME bus, a camera
    fibre link, a control leg and the general switch. Binding to ``*`` offers
    the server on buses that have no reason to reach it, so the address is a
    decision worth being able to make.
    """
    import ast
    import inspect
    import pathlib

    from nimbus.servers.jeol import server as module

    signature = inspect.signature(module.main)
    assert "bind" in signature.parameters
    assert signature.parameters["bind"].default == "*", (
        "the default must stay every-interface; changing it would break "
        "existing single-homed deployments on upgrade"
    )

    source = inspect.getsource(module.main)
    assert 'tcp://%s:%d' in source, "the bind address must reach the socket"
    assert 'tcp://*:%d' not in source, "the interface is no longer hard-coded"

    # The CLI must expose it, or the option is unreachable in deployment.
    tree = ast.parse(pathlib.Path(module.__file__).read_text())
    flags = {
        node.args[0].value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "add_argument"
        and node.args
        and isinstance(node.args[0], ast.Constant)
    }
    assert "--bind" in flags


def test_an_unavailable_bind_address_is_not_reported_as_a_port_clash():
    """Two different mistakes, two different messages.

    Binding an address the machine does not hold is the likely error when
    someone passes the *client's* address by mistake. Reporting that as "port
    in use" sends them to hunt a process that does not exist.
    """
    import inspect

    from nimbus.servers.jeol import server as module

    source = inspect.getsource(module.main)
    assert "EADDRNOTAVAIL" in source
    assert "no interface with" in source
    assert "not the address of the client" in source


# --- beam blanker ---------------------------------------------------------
#
# Def3.SetBeamBlank was on the DO NOT TOUCH list until 2026-08-19. Removing it
# makes the instrument safer, not less: a HAADF cannot be acquired through a
# blanked beam, so excluding the setter did not prevent that acquisition — it
# only stopped nimbus noticing, and a frame of noise archives exactly like a
# real one.


def _blanker_control(blanked, raw=None):
    """A JEOLControl with a fake blanker and a detector that returns a frame."""

    class _Detector:
        def set_exposuretime_value(self, value): pass
        def set_imaging_area(self, Width, Height): return {"status": "OK"}
        def set_scanmode(self, mode): pass
        def snapshot_rawdata(self):
            return np.zeros((32, 32), dtype="<i2").tobytes()

    class _Control(JEOLControlForTest):
        def __init__(self):
            self._def3 = _FakeBlanker(blanked)
            if raw is not None:
                self._def3.GetBeamBlank = lambda: raw
        def _haadf(self):
            return _Detector(), "HAADF"
        def _pixel_size_m(self, shape):
            return 1e-9

    return _Control()


def test_a_blanked_beam_is_unblanked_to_acquire_and_blanked_again():
    """The state found is the state restored.

    An operator who blanked deliberately — a beam-sensitive specimen, or
    stepping away — must not come back to an irradiated sample.
    """
    control = _blanker_control(blanked=True)
    control.acquire_haadf(dwell_us=5.0, shape=(32, 32))

    assert [c for c in control._def3.calls if c[0] == "set"] == [
        ("set", False),
        ("set", True),
    ]
    assert control._def3.blanked is True, "the beam was left unblanked"


def test_an_unblanked_beam_is_left_alone():
    """Restoring means restoring, not blanking unconditionally.

    TFS blanked after every acquisition whatever the initial state, so taking a
    picture silently changed what the operator had set. Both vendors now
    restore.
    """
    control = _blanker_control(blanked=False)
    control.acquire_haadf(dwell_us=5.0, shape=(32, 32))

    assert not [c for c in control._def3.calls if c[0] == "set"]
    assert control._def3.blanked is False


def test_the_beam_is_restored_even_when_the_acquisition_fails():
    """The case where leaving the beam on matters most.

    Nobody is watching a run that has already failed.
    """
    control = _blanker_control(blanked=True)

    class _Boom:
        def set_exposuretime_value(self, value): pass
        def set_imaging_area(self, Width, Height): return {"status": "OK"}
        def set_scanmode(self, mode): pass
        def snapshot_rawdata(self):
            raise RuntimeError("detector not active")

    control._haadf = lambda: (_Boom(), "HAADF")

    with pytest.raises(RuntimeError, match="detector not active"):
        control.acquire_haadf(dwell_us=5.0, shape=(32, 32))

    assert control._def3.blanked is True, "a failed run left the beam unblanked"


def test_an_unreadable_blanker_refuses_the_acquisition():
    """Refuse rather than archive noise.

    A frame taken through a blanked beam looks like a real acquisition and
    archives like one. That silent failure is worse than a stopped run — it is
    the class that cost two on-scope sessions this week.
    """
    control = _blanker_control(blanked=False)

    def _explode():
        raise OSError("COM error")

    control._def3.GetBeamBlank = _explode

    with pytest.raises(RuntimeError, match="cannot read the beam blanker"):
        control.acquire_haadf(dwell_us=5.0, shape=(32, 32))


def test_a_blanker_that_will_not_unblank_refuses():
    control = _blanker_control(blanked=True)
    control._def3.SetBeamBlank = lambda status: None  # accepts, does nothing

    with pytest.raises(RuntimeError, match="still blanked"):
        control.acquire_haadf(dwell_us=5.0, shape=(32, 32))


@pytest.mark.parametrize(
    "raw, expected",
    [
        (0, False), (1, True), (False, False), (True, True),
        # The shapes this API has actually produced. bool('0') is True and
        # bool('False') is True — both in the direction that makes a safety
        # check report the reassuring answer.
        ("0", False), ("1", True), ("False", False), ("True", True),
        ("off", False), ("on", True),
    ],
)
def test_the_blank_state_is_read_by_content_not_truthiness(raw, expected):
    from nimbus.servers.jeol.server import JEOLControl

    assert JEOLControl._coerce_bool(raw) is expected


def test_the_client_satisfies_the_blanker_capability():
    from nimbus.microscopes.capabilities import BeamBlanker

    # MockMicroscope used to be the negative witness here, but it grew
    # blanker support with the companion work, so no shipping class lacks
    # the methods any more; a local stub keeps the optionality assertion.
    class _NoBlanker:
        def get_stage_position(self):
            raise NotImplementedError

    assert isinstance(_f200(), BeamBlanker)
    assert not isinstance(_NoBlanker(), BeamBlanker), (
        "the capability must stay optional"
    )


def test_setting_the_blanker_is_no_longer_excluded_but_the_rest_still_is():
    """The boundary, asserted so 'we allowed blanking' cannot quietly grow."""
    assert "Def3.SetBeamBlank" not in EXCLUDED_CALLS
    for still_excluded in (
        "GUN3.SetBeamSw",
        "FEG3.SetBeamValve",
        "HT3.SetHtValue",
        "Apt3.SetPosition",  # aperture holes allowed 2026-12-06, centring not
    ):
        assert still_excluded in EXCLUDED_CALLS


def test_closing_the_client_releases_the_instrument():
    """Nothing released the lock until 2026-08-19, and the lease is 5 minutes.

    ``RunLock.require`` claims a free instrument implicitly on the first write,
    so every acquisition took ownership and never gave it back. A second run in
    the same session was refused as an interleaving attempt — by the same
    person, at the same machine, with a different process id. Found on the
    instrument, not in a test.
    """
    sent = []

    class _Recording(InProcessTransport):
        def send(self, message):
            sent.append(message.get("type"))
            return super().send(message)

        def close(self):
            self.send({"type": "release_lock"})

    mic = F200Microscope(
        _Recording(_handlers(release_lock=lambda msg: {"released": True}))
    )
    mic.close()

    assert "release_lock" in sent


def test_the_client_is_a_context_manager():
    """So a script cannot forget, which is how this happened."""
    released = []

    class _Recording(InProcessTransport):
        def close(self):
            released.append(True)

    with F200Microscope(_Recording(_handlers())) as mic:
        assert mic.gun_type is not None

    assert released == [True]


# --- STEM samples are unsigned -------------------------------------------
#
# 2026-12-08, F200: a 4D-STEM survey read as <i2 spanned -32619..+32672 —
# ten pixels past 32767 had wrapped negative. Each decoder is fed a value
# above 32767, the only kind that tells the two dtypes apart.


def test_a_haadf_pixel_past_32767_is_read_as_itself_not_wrapped_negative():
    values = np.array([0, 25, 32767, 32917, 37779, 65535], dtype="<u2")
    frame = _decode(values.tobytes(), width=2, height=3)
    assert frame.min() >= 0
    assert sorted(frame.ravel().tolist()) == sorted(values.tolist())


def test_mdp_point_readings_past_32767_are_not_wrapped_negative():
    import nimbus.servers.jeol.server as server

    control = server.JEOLControl.__new__(server.JEOLControl)
    values = np.array([1834, 40000, 12586], dtype="<u2")
    samples = control._decode_mdp_samples(values.tobytes(), 3, det=None)
    assert samples.tolist() == [1834, 40000, 12586]


def test_an_mdp_raster_pixel_past_32767_is_not_wrapped_negative():
    import nimbus.servers.jeol.server as server

    control = server.JEOLControl.__new__(server.JEOLControl)
    values = np.array([100, 33000, 37779, 5], dtype="<u2")
    frame = control._decode_mdp_frame(None, values.tobytes(), 2, 2, {})
    assert frame.min() >= 0 and frame.max() == 37779
