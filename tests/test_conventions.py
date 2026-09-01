"""Conventions are executable, not decorative.

Two groups of test here:

* ``sample_id`` validation — pure, exhaustive, and the whole contract.
* the pixel -> beam mapping — asserts the *sign and direction* declared in
  ``metadata/conventions.py`` against what ``geometry.py`` actually computes.

On the scope of the second group, stated plainly because it is easy to
overclaim: these prove the declared convention matches the **code**. They
cannot prove either matches the **instrument** — only a commanded shift on real
hardware does that, which is a Phase 3B deliverable. What they do buy is that
if someone flips a sign in ``geometry.py``, or edits the convention block to
disagree with it, a test fails instead of a year of archives being quietly
wrong.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from nimbus.metadata.conventions import (
    UNVERIFIED,
    CONVENTIONS_VERSION,
    INSTITUTE_CODE,
    CATALOG_IDENTIFIER_MAX_LEN,
    MATERIAL_VOCABULARY,
    NO_PARENT,
    PIXEL_CALIBRATION_SOURCES,
    RUN_SUFFIX_BUDGET,
    SAMPLE_ID_MAX_LEN,
    conventions_for,
    make_sample_id,
    parent_sample_id,
    rot90_k_for,
    unverified_fields,
    validate_sample_id,
)
from nimbus.microscopes.geometry import pixel_to_beam_position_m
from nimbus.microscopes.mock import MockMicroscope
from nimbus.microscopes.tfs.themis import ThemisMicroscope
from nimbus.microscopes.transport import InProcessTransport
from nimbus.microscopes.types import HAADFFrame

# --- sample identity -----------------------------------------------------


def test_make_sample_id_documented_form():
    assert make_sample_id("tio2", date(2026, 8, 8), 1) == "fkf-tio2-20260808-01"


def test_make_sample_id_with_subsample_suffix():
    assert (
        make_sample_id("tio2", date(2026, 8, 8), 1, suffix="l3")
        == "fkf-tio2-20260808-01-l3"
    )


def test_documented_forms_are_within_the_length_budget():
    """The budget exists so Phase 5 can append a run suffix under Kadi's 50."""
    longest = make_sample_id("steel", date(2026, 12, 31), 99, suffix="l12")
    assert len(longest) <= SAMPLE_ID_MAX_LEN


def test_budget_leaves_room_for_a_kadi_run_identifier():
    """Guard the arithmetic: sample budget + run suffix must fit Kadi's cap.

    Kadi's own limit is 50. If either number is edited without the other, a
    Phase 5 record identifier silently overflows and Kadi rejects the push.
    """
    assert SAMPLE_ID_MAX_LEN + RUN_SUFFIX_BUDGET <= CATALOG_IDENTIFIER_MAX_LEN


def test_nested_subsamples_are_representable():
    """A lamella cut from a named grid is a real EM case, not a corner case."""
    nested = make_sample_id("tio2", date(2026, 8, 8), 1, suffix="g2-l1")
    assert nested == "fkf-tio2-20260808-01-g2-l1"
    validate_sample_id(nested)


@pytest.mark.parametrize(
    "bad, reason",
    [
        ("FKF-tio2-20260808-01", "uppercase is not a valid Kadi identifier"),
        ("fkf tio2 20260808 01", "spaces are not a valid Kadi identifier"),
        ("fkf-tio2-20260808-01!", "punctuation is not a valid Kadi identifier"),
        ("fkf-" + "x" * 40 + "-20260808-01", "over the length budget"),
        ("fkf-unobtainium-20260808-01", "material outside the vocabulary"),
        ("fkf-tio2-20261338-01", "invalid calendar date"),
        ("fkf-tio2-2026-01", "date is not yyyymmdd"),
        ("fkf-tio2-20260808", "missing serial"),
        ("fkf-tio2-20260808-1", "serial is not two digits"),
        ("", "empty"),
    ],
)
def test_validate_sample_id_rejects(bad, reason):
    with pytest.raises(ValueError):
        validate_sample_id(bad)


@pytest.mark.parametrize(
    "good",
    [
        "fkf-tio2-20260808-01",
        "fkf-tio2-20260808-01-l3",
        "fkf-tio2-20260808-01-g2-l1",  # a lamella off a grid
        "fkf-aupd-20260812-99",
    ],
)
def test_validate_sample_id_accepts(good):
    validate_sample_id(good)


def test_every_vocabulary_entry_builds_a_valid_id():
    """A material in the vocabulary that cannot form a valid id is a trap."""
    for material in MATERIAL_VOCABULARY:
        validate_sample_id(make_sample_id(material, date(2026, 8, 8), 1))


def test_parent_of_subsample_is_the_stem():
    assert parent_sample_id("fkf-tio2-20260808-01-l3") == "fkf-tio2-20260808-01"


def test_parent_of_toplevel_is_the_nexus_none_string():
    """NXem specifies the literal string 'None', not a null."""
    assert parent_sample_id("fkf-tio2-20260808-01") == NO_PARENT
    assert NO_PARENT == "None"


# --- convention block ----------------------------------------------------


def test_conventions_carry_their_version():
    block = conventions_for("tfs")
    assert block["conventions_version"] == CONVENTIONS_VERSION
    assert block["vendor"] == "tfs"


def test_unknown_vendor_raises_rather_than_defaulting():
    """An unrecorded vendor must stop the run, not silently take TFS's block.

    This used ``"jeol"`` as its example of an unknown vendor, which was true
    when written and stopped being true once JEOL got a block. The assertion
    was always about the *behaviour*; only the example needed replacing.
    """
    with pytest.raises(KeyError, match="known vendors"):
        conventions_for("hitachi")


def test_jeol_has_its_own_block():
    """A JEOL run must not be archived under the TFS conventions.

    Until 2026-08-17 there was no JEOL block at all and every experiment took
    the ``vendor="tfs"`` default, so a JEOL acquisition would have recorded
    sign conventions measured on a different vendor's instrument — in a field
    no downstream reader could check against the data.
    """
    block = conventions_for("jeol")
    assert block["vendor"] == "jeol"
    assert block["conventions_version"] == CONVENTIONS_VERSION
    assert block["beam_frame"] is not conventions_for("tfs")["beam_frame"]


def test_the_measured_stage_relation_is_recorded_but_not_confused_with_the_beam():
    """The one spatial fact measured on the F200, and its limit.

    Stage +X moves image content along +columns, with a zero row component,
    repeated at two step sizes on 2026-08-17. That is recorded.

    It constrains the STAGE-to-image mapping. It does not settle the
    BEAM-to-image mapping that parking uses — a different path, through the
    scan generator rather than the specimen holder — so the beam directions
    stay UNVERIFIED. Asserted here because "we measured the orientation" is
    exactly the kind of shorthand that would quietly promote one into the
    other.
    """
    frame = conventions_for("jeol")["beam_frame"]
    assert frame["stage_x_axis_in_image"] == "col"
    assert frame["stage_x_sign_in_image"] == "+"
    assert frame["x_direction"] == UNVERIFIED
    assert frame["y_direction"] == UNVERIFIED


def test_the_vendor_comes_from_the_microscope():
    """Each client declares its own block; unknown objects fall back to TFS."""
    from nimbus.metadata.conventions import vendor_for
    from nimbus.microscopes.jeol import F200Microscope
    from nimbus.microscopes.mock import MockMicroscope
    from nimbus.microscopes.tfs.themis import ThemisMicroscope

    assert vendor_for(F200Microscope) == "jeol"
    assert vendor_for(ThemisMicroscope) == "tfs"
    assert vendor_for(MockMicroscope()) == "tfs", "the mock emulates a TFS shape"
    assert vendor_for(object()) == "tfs", "unchanged default for anything else"


def test_rotation_conventions_name_all_five_nxem_fields():
    """NXem consistent_rotations requires all five when the group is present."""
    required = {
        "rotation_handedness",
        "rotation_convention",
        "euler_angle_convention",
        "axis_angle_convention",
        "sign_convention",
    }
    assert set(conventions_for("tfs")["rotation_conventions"]) == required


def test_unverified_fields_are_reported_not_hidden():
    """The honest-nulls rule: what we don't know must be enumerable.

    These are the entries that cannot be derived from the source — geometry.py
    defines a pixel->beam mapping but says nothing about the beam frame's
    relation to the specimen, so handedness is genuinely unknown until a
    commanded shift on hardware settles it (Phase 3B).
    """
    unknown = unverified_fields("tfs")
    assert unknown, "expected some UNVERIFIED entries before hardware validation"
    assert all(isinstance(path, str) for path in unknown)

    # Axis directions: not derivable from a pixel-index mapping alone.
    for axis in ("x", "y", "z"):
        assert f"beam_frame.{axis}_direction" in unknown

    # All five NXem rotation-convention fields are open until hardware.
    for field in (
        "rotation_handedness",
        "rotation_convention",
        "euler_angle_convention",
        "axis_angle_convention",
        "sign_convention",
    ):
        assert f"rotation_conventions.{field}" in unknown

    # What IS derivable must not be sitting in the unknown list.
    assert "beam_frame.origin" not in unknown
    assert "beam_frame.x" not in unknown
    assert "beam_frame.y" not in unknown


def test_frozen_block_excludes_per_instrument_state():
    """Lifetime separation: state that changes must not be frozen here.

    rot90_k is a per-instrument-model constant read off the client; scan
    rotation and pixel calibration are per-acquisition state. Restating any of
    them in the versioned block creates a second source of truth that can
    silently disagree with the instrument.
    """
    frame = conventions_for("tfs")["beam_frame"]
    for leaked in ("rot90_k", "scan_rotation_rad", "scan_rotation_source"):
        assert leaked not in frame, f"{leaked} is state, not a frozen convention"
    assert "pixel_calibration" not in conventions_for("tfs")
    # rotation_center is the beam-tilt pivot, a different quantity entirely.
    assert "rotation_center" not in frame


def test_rot90_k_is_read_from_the_microscope_not_restated():
    """Single source of truth is the client class constant."""

    class _Rotating:
        HAADF_ROT90_K = 3

    class _Plain:
        pass

    assert rot90_k_for(_Rotating()) == 3
    assert rot90_k_for(_Plain()) == 0
    assert rot90_k_for(MockMicroscope()) == 0
    assert rot90_k_for(ThemisMicroscope(InProcessTransport({}))) == 1


def test_acquired_frame_records_the_rotation_applied_to_it():
    """The rotation is baked into the array, so the frame must state it."""
    raw = np.zeros((8, 16), dtype=np.float32)
    themis = ThemisMicroscope(
        InProcessTransport({"HAADF": lambda msg: (raw, 1.5e-9, 1.5e-9, "m")})
    )
    frame = themis.acquire_haadf(dwell=1e-6, shape=(8, 16))

    assert frame.rot90_k == 1, "Themis applies one CCW rotation"
    # And the array really was rotated: 8x16 becomes 16x8.
    assert frame.image.shape == (16, 8)

    assert MockMicroscope().acquire_haadf(1e-6, (8, 8)).rot90_k == 0


def test_frame_orientation_survives_losing_its_instrument():
    """The regression this field exists for.

    A frame acquired on a rotating client, then analysed without it — saved,
    reloaded, or handed to different code — must still convert pixels to beam
    coordinates correctly. Reading rot90_k off some *other* microscope silently
    returns a wrong position with no error, which is exactly the bug.
    """
    raw = np.zeros((64, 64), dtype=np.float32)
    themis = ThemisMicroscope(
        InProcessTransport({"HAADF": lambda msg: (raw, 1e-9, 1e-9, "m")})
    )
    frame = themis.acquire_haadf(dwell=1e-6, shape=(64, 64))
    del themis  # the instrument is gone; the frame is not

    from_frame = pixel_to_beam_position_m(
        (10, 20), frame.image.shape, frame.pixel_size_m, rot90_k=frame.rot90_k
    )
    # What the old code would have computed if it asked a non-rotating client.
    from_wrong_instrument = pixel_to_beam_position_m(
        (10, 20), frame.image.shape, frame.pixel_size_m, rot90_k=0
    )

    assert from_frame != from_wrong_instrument, (
        "the two must differ, or this test proves nothing about the bug"
    )

    # The frame's own answer is the correct one. Derive the expectation from
    # the documented convention rather than hardcoding a number:
    #   np.rot90 CCW by 1: displayed[i, j] == raw[j, N-1-i]
    # so displayed pixel (10, 20) came from raw (row=20, col=64-1-10=53),
    # and the convention is beam_x <- row, beam_y <- col, origin at centre.
    n = 64
    row_i, col_j = 10, 20
    raw_row, raw_col = col_j, n - 1 - row_i
    expected = (
        (raw_row - n / 2.0) * frame.pixel_size_m,
        (raw_col - n / 2.0) * frame.pixel_size_m,
    )
    assert from_frame == pytest.approx(expected)


def test_haadf_frame_defaults_to_no_rotation():
    """Defaulted and last, so existing keyword construction is unaffected."""
    frame = HAADFFrame(image=np.zeros((4, 4)), pixel_size_m=1e-9, unit="m")
    assert frame.rot90_k == 0


def test_site_configuration_is_valid_for_this_installation():
    """The two values a new site must edit are checked, not assumed."""
    from nimbus.metadata.conventions import _check_site_configuration

    _check_site_configuration()  # raises if this deployment is misconfigured
    assert INSTITUTE_CODE == "fkf"
    assert "-" not in INSTITUTE_CODE


@pytest.mark.parametrize(
    "bad_code, why",
    [
        ("FKF", "uppercase is not a valid Kadi identifier"),
        ("mpi fkf", "spaces are not a valid Kadi identifier"),
        ("mpi-fkf", "hyphen collides with the field separator"),
        ("", "empty"),
    ],
)
def test_a_misconfigured_institute_code_fails_at_import(monkeypatch, bad_code, why):
    """A new site that mis-edits the block finds out immediately.

    The hyphen case is the subtle one: 'mpi-fkf' is a perfectly valid Kadi
    identifier, but it would make 'mpi-fkf-tio2-20260808-01' parse with the
    wrong field boundaries and silently mint ids nobody can decompose.
    """
    from nimbus.metadata import conventions as conv

    monkeypatch.setattr(conv, "INSTITUTE_CODE", bad_code)
    with pytest.raises(ValueError, match="INSTITUTE_CODE"):
        conv._check_site_configuration()


def test_an_empty_material_vocabulary_fails_at_import(monkeypatch):
    from nimbus.metadata import conventions as conv

    monkeypatch.setattr(conv, "MATERIAL_VOCABULARY", frozenset())
    with pytest.raises(ValueError, match="MATERIAL_VOCABULARY is empty"):
        conv._check_site_configuration()


def test_pixel_calibration_sources_are_a_closed_set():
    assert "vendor_reported" in PIXEL_CALIBRATION_SOURCES
    assert "measured" in PIXEL_CALIBRATION_SOURCES
    assert "unknown" in PIXEL_CALIBRATION_SOURCES


# --- the pixel -> beam mapping -------------------------------------------


PIXEL_SIZE = 1e-9
SHAPE = (128, 128)


def test_declared_axis_assignment_matches_geometry():
    """conventions says x<-row and y<-col. Prove geometry.py agrees.

    Move one pixel down a row: only beam_x may change, and it must increase.
    Move one pixel along a column: only beam_y may change, and it must increase.
    """
    frame = conventions_for("tfs")["beam_frame"]
    assert frame["x"] == "row" and frame["y"] == "col"

    centre = (SHAPE[0] // 2, SHAPE[1] // 2)
    base_x, base_y = pixel_to_beam_position_m(centre, SHAPE, PIXEL_SIZE)

    down_x, down_y = pixel_to_beam_position_m(
        (centre[0] + 1, centre[1]), SHAPE, PIXEL_SIZE
    )
    assert down_x == pytest.approx(base_x + PIXEL_SIZE)
    assert down_y == pytest.approx(base_y)

    right_x, right_y = pixel_to_beam_position_m(
        (centre[0], centre[1] + 1), SHAPE, PIXEL_SIZE
    )
    assert right_x == pytest.approx(base_x)
    assert right_y == pytest.approx(base_y + PIXEL_SIZE)


def test_declared_origin_is_the_image_centre():
    """conventions says origin='image_centre'. Prove it, including the sign."""
    assert conventions_for("tfs")["beam_frame"]["origin"] == "image_centre"

    centre_x, centre_y = pixel_to_beam_position_m(
        (SHAPE[0] // 2, SHAPE[1] // 2), SHAPE, PIXEL_SIZE
    )
    assert centre_x == pytest.approx(0.0)
    assert centre_y == pytest.approx(0.0)

    # The top-left corner must therefore be negative in both axes.
    corner_x, corner_y = pixel_to_beam_position_m((0, 0), SHAPE, PIXEL_SIZE)
    assert corner_x < 0 and corner_y < 0
    assert corner_x == pytest.approx(-SHAPE[0] / 2 * PIXEL_SIZE)
    assert corner_y == pytest.approx(-SHAPE[1] / 2 * PIXEL_SIZE)


@pytest.mark.parametrize("rot90_k", [0, 1, 2, 3])
def test_rot90_k_round_trips_a_marked_feature(rot90_k):
    """The convention that actually bites: rot90_k folded into the mapping.

    Put a marker in a raw (un-rotated) image, rotate it the way the client
    does at acquire time, find the marker in the *displayed* image, and convert
    that displayed pixel back to beam coordinates. The result must equal the
    beam coordinates of the marker's ORIGINAL position — which is the whole
    promise of ``rot90_k`` being folded into pixel_to_beam_position_m.

    The expected value is computed independently, straight from the documented
    convention (row -> x, col -> y, origin at centre), so this is a real
    round-trip rather than geometry.py restating itself.
    """
    raw = np.zeros(SHAPE, dtype=np.float32)
    raw_row, raw_col = 30, 90  # deliberately asymmetric
    raw[raw_row, raw_col] = 1.0

    expected_x = (raw_row - SHAPE[0] / 2.0) * PIXEL_SIZE
    expected_y = (raw_col - SHAPE[1] / 2.0) * PIXEL_SIZE

    displayed = np.rot90(raw, k=rot90_k)
    found = np.argwhere(displayed == 1.0)
    assert len(found) == 1
    displayed_pixel = (int(found[0][0]), int(found[0][1]))

    got_x, got_y = pixel_to_beam_position_m(
        displayed_pixel, displayed.shape, PIXEL_SIZE, rot90_k=rot90_k
    )

    assert got_x == pytest.approx(expected_x), f"beam_x wrong for rot90_k={rot90_k}"
    assert got_y == pytest.approx(expected_y), f"beam_y wrong for rot90_k={rot90_k}"


def test_a_flipped_sign_in_geometry_would_fail_these_tests():
    """Guard the guard: assert the mapping is not sign-symmetric.

    If beam_x were negated, test_declared_axis_assignment_matches_geometry
    would still pass a symmetric check. Pin the actual sign at a known pixel so
    the convention cannot drift by an overall flip.
    """
    x, y = pixel_to_beam_position_m((SHAPE[0] - 1, 0), SHAPE, PIXEL_SIZE)
    assert x > 0, "bottom row must map to positive beam_x"
    assert y < 0, "leftmost column must map to negative beam_y"


def test_the_instrument_model_reaches_the_required_nxem_field():
    """NXem requires fabrication/model, and nothing was filling it.

    ``build.py`` reads ``snapshot["instrument_model"]`` and no snapshot set it,
    so every archive this package has produced — both vendors — declared its
    instrument as "unknown". A required identity field carrying a placeholder,
    in files whose whole purpose is to stay interpretable without the person
    who made them.
    """
    from nimbus.metadata.conventions import model_for
    from nimbus.microscopes.jeol import ARM200FMicroscope, F200Microscope
    from nimbus.microscopes.mock import MockMicroscope
    from nimbus.microscopes.tfs.themis import ThemisMicroscope

    assert model_for(F200Microscope) == "f200"
    assert model_for(ARM200FMicroscope) == "arm200f"
    assert model_for(ThemisMicroscope) == "themis"
    assert model_for(MockMicroscope()) == "mock"

    # Never guessed: a wrong model in an archive is worse than an absent one,
    # because nothing downstream can tell it is wrong.
    assert model_for(object()) == "unknown"


def test_the_model_reaches_the_archive_end_to_end():
    """Through the snapshot into the tree, not just through the helper."""
    from nimbus.metadata.snapshot import acquisition_snapshot
    from nimbus.microscopes.mock import MockMicroscope

    snapshot = acquisition_snapshot(MockMicroscope(), sample_id="fkf-test-20260817-01")
    assert snapshot["instrument_model"] == "mock"
    assert snapshot["vendor"] == "tfs"
