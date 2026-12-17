"""NXem: the tree IR, and what the validator actually says about our output.

The IR tests run everywhere. The validation test needs ``pynxtools``, an
optional extra, and skips without it.

**On "valid":** the Phase 2B deliverable is not a green tick, it is an honest
gap list — which required fields we cannot fill, split into those an instrument
could supply and those only the ELN can. Two of the validator's current
complaints are artifacts of ``pynxtools`` 0.15.0 rather than defects in the
file, and are pinned below as a known baseline so a *new* complaint is visible
rather than lost in noise.
"""

from __future__ import annotations

import numpy as np
import pytest

from nimbus.metadata.sample import StaticSampleSource
from nimbus.metadata.snapshot import acquisition_snapshot
from nimbus.microscopes.mock import MockMicroscope
from nimbus.nxem import build_nxem_tree, collection, nxdata
from nimbus.nxem.tree import Field, Group

SAMPLE = "fkf-tio2-20260808-01"


def _snapshot(with_eln: bool = True, sample_id: str = SAMPLE):
    source = (
        StaticSampleSource(
            {sample_id: {"atom_types": "Ti,O", "preparation_date": "2026-08-08T09:00:00+00:00"}}
        )
        if with_eln
        else None
    )
    mic = MockMicroscope(rng=np.random.default_rng(0))
    snap = acquisition_snapshot(mic, sample_id=sample_id, sample_source=source)
    return snap, mic


# --- the IR --------------------------------------------------------------


def test_the_ir_imports_no_storage_library():
    """The whole point of the IR: one tree, two backends, no drift.

    If h5py or zarr appears here, the HDF5 and Zarr writers stop being two
    views of one structure.
    """
    import pathlib

    import nimbus.nxem.tree as tree_module

    source = pathlib.Path(tree_module.__file__).read_text()
    assert "import h5py" not in source
    assert "import zarr" not in source


def test_none_valued_fields_are_omitted_not_written_as_null():
    """A null in a numeric field is a value that looks real.

    An absent required field is reported clearly by the validator; a null is
    not. What we know we do not know is recorded separately.
    """
    group = Group("NXcollection")
    group.field("present", 1.0)
    group.field("absent", None)
    assert "present" in group.children
    assert "absent" not in group.children


def test_groups_are_idempotent_so_builders_read_as_assertions():
    root = Group("NXroot")
    first = root.group("entry", "NXentry")
    second = root.group("entry", "NXentry")
    assert first is second


def test_walk_yields_every_path():
    """Phase 5 builds its catalog record by walking this rather than carrying
    a field list, so a field that stops being emitted cannot go unnoticed."""
    root = Group("NXroot")
    entry = root.group("entry", "NXentry")
    entry.field("definition", "NXem")
    entry.group("sample", "NXsample").field("atom_types", "Ti,O")
    assert set(root.paths()) == {
        "/entry",
        "/entry/definition",
        "/entry/sample",
        "/entry/sample/atom_types",
    }


def test_nxdata_wires_the_attributes_the_validator_checks():
    """Signal, axes, per-axis indices and long_name — all attributes, all easy
    to omit, all invisible until something validates."""
    data = nxdata(
        "real",
        np.zeros((4, 5)),
        {"axis_j": np.arange(4.0), "axis_i": np.arange(5.0)},
        axis_units="m",
    )
    assert data.attrs["signal"] == "real"
    assert data.attrs["axes"] == ["axis_j", "axis_i"]
    assert data.attrs["axis_j_indices"] == 0
    assert data.attrs["axis_i_indices"] == 1
    # NX_UINT, not a Python int: a plain int lands as int64 and is rejected.
    assert data.attrs["axis_j_indices"].dtype == np.uint32
    assert data.children["real"].attrs["long_name"]


# --- the mapping ---------------------------------------------------------


def test_required_nxem_fields_are_present():
    """The eight NXem actually requires, from Phase 0 item 2."""
    snap, mic = _snapshot()
    tree = build_nxem_tree(snap, haadf=mic.acquire_haadf(3e-6, (16, 16)))
    for path in (
        "/entry/definition",
        "/entry/start_time",
        "/entry/sample/is_simulation",
        "/entry/sample/preparation_date",
        "/entry/sample/atom_types",
        "/entry/measurement/instrument/fabrication/vendor",
        "/entry/measurement/instrument/fabrication/model",
        "/entry/measurement/instrument/ebeam_column/electron_source/emitter_type",
    ):
        assert tree.get(path) is not None, f"required field missing: {path}"


def test_the_eln_gap_is_visible_without_a_sample_source():
    """The gap is now narrower, and what remains must still be visible.

    Both fields are NXem-required. Without a sample source they used to be
    null, which failed validation on two counts — while the answers sat inside
    the sample id, whose format *defines* its date field as the preparation
    date and whose material token is often an unambiguous formula. Those are
    now read out rather than left empty.

    What a sample source is still needed for: a material that is not a formula.
    ``steel`` is an alloy whose composition varies by grade, so it gets no
    expansion, and that residual gap is what this asserts. Inventing a
    composition would be worse than leaving it absent, because nothing
    downstream could tell it was invented.
    """
    snap, mic = _snapshot(with_eln=False, sample_id="fkf-steel-20260808-01")
    tree = build_nxem_tree(snap, haadf=mic.acquire_haadf(3e-6, (16, 16)))

    assert tree.get("/entry/sample/atom_types") is None, "an alloy is not guessed"
    # The date is structural, so it is available even here.
    assert tree.get("/entry/sample/preparation_date").value == "2026-08-08T00:00:00+00:00"


def test_a_local_identifier_scheme_declares_itself_custom():
    """NeXus @type is an open enumeration; anything outside it needs custom=True.

    Our scheme is deliberately local rather than a DOI — minting one per
    specimen would put a network round trip in an automated loop and publish an
    identifier for data that must stay on institute infrastructure — so
    custom=True is the correct declaration, not a workaround.
    """
    snap, mic = _snapshot()
    tree = build_nxem_tree(snap, haadf=mic.acquire_haadf(3e-6, (16, 16)))
    identifier = tree.get("/entry/sample/identifier_sample")
    assert identifier.attrs["type"] == "local"
    # The companion attribute is ``<attribute>_custom``, so for @type it is
    # @type_custom. A bare @custom is what this asserted until 2026-08-17, and
    # the validator ignored it completely — the test passed while the file kept
    # failing validation on exactly this point. The name comes from
    # pynxtools.dataconverter.helpers.get_custom_attr_path, not from the
    # wording of the validator's message.
    assert identifier.attrs["type_custom"] is True
    assert "custom" not in identifier.attrs, "the bare name is not looked up"


def test_the_image_signal_is_named_real():
    """The validator asks for it by that name; 'intensity' draws a complaint."""
    snap, mic = _snapshot()
    tree = build_nxem_tree(snap, haadf=mic.acquire_haadf(3e-6, (16, 16)))
    image = tree.get("/entry/measurement/event/image/image_2d")
    assert image.attrs["signal"] == "real"
    assert isinstance(image.children["real"], Field)


def test_a_diffraction_pattern_gets_reciprocal_axes_not_metres():
    """``_image_2d`` understood only ``pixel_size_m`` until ED was implemented.

    A ``DiffractionFrame`` has ``pixel_to_inv_nm`` instead, so a pattern
    archived through the old path got **bare index axes labelled "HAADF
    intensity"** — wrong twice, and it validated both times.
    """
    snap, mic = _snapshot()
    tree = build_nxem_tree(snap, diffraction=mic.acquire_ed(0.5))

    data = tree.get("/entry/measurement/event/diffraction/image_2d")
    axis = data.children["axis_i"]
    assert axis.units == "1/nm"
    assert data.children["real"].attrs["long_name"] == "diffracted intensity"
    assert axis.attrs["long_name"] == "column spatial frequency"


def test_an_unmeasured_reciprocal_axis_is_indices_not_a_derived_scale():
    """The JEOL case, and the reason ``pixel_to_inv_nm`` is optional.

    Nothing on that instrument measures the reciprocal scale, and deriving it
    from a *nominal* camera length would put a plausible, wrong axis on every
    pattern. Bare indices say so; a derived number would not.
    """
    from nimbus.microscopes.mock import MockMicroscope

    snap, _ = _snapshot()
    mic = MockMicroscope(ed_calibrated=False)
    tree = build_nxem_tree(snap, diffraction=mic.acquire_ed(0.5))

    data = tree.get("/entry/measurement/event/diffraction/image_2d")
    axis = data.children["axis_i"]
    assert axis.units is None
    assert axis.attrs["long_name"] == "column index (uncalibrated)"
    assert data.children["real"].attrs["long_name"] == "diffracted intensity"


def test_a_haadf_frame_still_gets_metres():
    """The reciprocal branch must not have captured the real-space one."""
    snap, mic = _snapshot()
    tree = build_nxem_tree(snap, haadf=mic.acquire_haadf(3e-6, (16, 16)))
    data = tree.get("/entry/measurement/event/image/image_2d")
    assert data.children["axis_i"].units == "m"
    assert data.children["real"].attrs["long_name"] == "HAADF intensity"


def test_an_uncalibrated_energy_axis_is_channels_not_fabricated_eV():
    """On JEOL there is no calibration to be had, so a spectrum gets channel
    numbers and no units rather than an invented energy scale. A wrong energy
    axis is worse than an absent one: it looks usable."""

    class _Uncalibrated:
        counts = np.arange(8)
        dispersion_ev = 0.0
        offset_ev = 0.0

    snap, _ = _snapshot()
    tree = build_nxem_tree(snap, eds_spectrum=_Uncalibrated())
    axis = tree.get("/entry/measurement/event/spectrum/spectrum_0d/axis_energy")
    assert axis.units is None
    assert list(axis.value) == list(range(8))


def test_custom_fields_live_in_an_nxcollection():
    """Verified silent to the validator, unlike the same fields loose in a
    group. Not suppressed with --ignore-undocumented, which hides the signal
    that a field is in the wrong place."""
    snap, mic = _snapshot()
    tree = build_nxem_tree(snap, haadf=mic.acquire_haadf(3e-6, (16, 16)))
    nimbus_group = tree.get("/entry/nimbus")
    assert nimbus_group.nx_class == "NXcollection"
    assert nimbus_group.get("conventions_version") is not None
    assert nimbus_group.get("unavailable_fields") is not None


def test_each_unavailable_field_is_written_with_its_reason():
    """The archive must say why a field is empty, not only that it is.

    The reasons existed in the snapshot and in the printed null report, but
    the record carried names only, so the archive could not answer "why?".
    """
    snap, mic = _snapshot()
    tree = build_nxem_tree(snap, haadf=mic.acquire_haadf(3e-6, (16, 16)))
    nimbus_group = tree.get("/entry/nimbus")
    fields = list(nimbus_group.get("unavailable_fields").value)
    reasons = list(nimbus_group.get("unavailable_reasons").value)
    assert fields, "precondition: the mock leaves some fields unavailable"
    assert len(reasons) == len(fields)
    assert all(reasons), "every unavailable field needs a non-empty reason"


def test_the_per_event_instrument_group_is_only_created_when_filled():
    """Creating it obliges you to supply ebeam_column inside it, so an empty
    shell built just to hold optics fails where writing nothing passes."""
    snap, mic = _snapshot()
    tree = build_nxem_tree(snap, haadf=mic.acquire_haadf(3e-6, (16, 16)))
    event_instrument = tree.get("/entry/measurement/event/instrument")
    assert event_instrument is not None
    assert event_instrument.get("ebeam_column") is not None


def test_collection_helper_skips_nones():
    assert "b" not in collection(a=1, b=None).children


# --- against the real validator ------------------------------------------

#: Complaints from ``pynxtools`` 0.15.0 that are artifacts, not defects.
#: Both were checked against the written file with h5py: the attributes the
#: validator asks for are present and correctly typed.
#:
#: * ``custom=True`` is written (h5py reports ``np.True_``) and still reported
#:   missing.
#: * ``AXISNAME_indices`` is a NeXus *placeholder* — the convention is
#:   ``axis_i_indices`` — and writing the literal template name would corrupt
#:   the file to satisfy a broken check.
#:
#: **``AXISNAME_indices`` IS FIXED UPSTREAM and this entry is now a liability.**
#: pynxtools issue #813, fixed by PR #814 on 2026-07-17, after the 0.15.0
#: release of 29 June — which is why the pin still sees it. Verified on
#: 2026-08-24: a real F200 archive validates `True` against ``master`` and
#: fails only on this under 0.15.0.
#:
#: **Delete it the moment a release containing #814 is pinned.** Until then it
#: tolerates a complaint that a fixed validator would not make, so a genuine
#: recurrence would be silently swallowed — the entry protects against a bug
#: that no longer exists while hiding any that replaces it.
#:
#: Pinned so a *new* complaint is visible rather than lost in the noise.
KNOWN_VALIDATOR_ARTIFACTS = ("custom=True", "AXISNAME_indices")


def test_validates_apart_from_known_validator_artifacts(tmp_path):
    pytest.importorskip("pynxtools", reason="optional extra; not installed here")
    from nimbus.nxem import validate, validation_findings, write_nxs

    snap, mic = _snapshot()
    # With an operator note, so entry/experiment_description is covered here
    # rather than only where somebody happens to pass --note. A new field in
    # the entry is exactly the kind of addition the unit tests wave through and
    # the validator does not.
    snap["note"] = "focused, 4.0M, -116 nm"
    # And with a logged-in operator, so NXuser is validated with every field
    # nimbus writes into it — facility_user_id included.
    snap["operator"] = {
        "name": "Tara Matsci", "email": "t@fkf.mpg.de",
        "orcid": "0000-0002-1825-0097", "username": "tpm",
    }
    tree = build_nxem_tree(
        snap,
        haadf=mic.acquire_haadf(3e-6, (16, 16)),
        eds_spectrum=mic.acquire_eds((0.0, 0.0), 1.0),
    )
    path = write_nxs(tree, tmp_path / "mock.nxs")
    assert "experiment_description" in tree.children["entry"].children
    from nimbus.nxem.build import USER_GROUP_NAME

    user = tree.children["entry"].children[USER_GROUP_NAME]
    assert user.children["facility_user_id"].value == "tpm"

    _valid, report = validate(path)
    unexplained = [
        finding
        for finding in validation_findings(report)
        if not any(artifact in finding for artifact in KNOWN_VALIDATOR_ARTIFACTS)
        and "is NOT valid" not in finding
    ]
    assert not unexplained, "new validator findings:\n" + "\n".join(unexplained)


@pytest.mark.parametrize(
    "modality",
    [
        "haadf",
        "eds_point",
        "eds_map",
        "diffraction",
        # The JEOL shape, and the one the F200 actually produces: no reciprocal
        # calibration, so the axes are bare indices. A validator sweep that
        # only covered the calibrated pattern would not exercise the branch
        # every real JEOL archive takes.
        "diffraction_uncalibrated",
    ],
)
def test_all_four_modalities_validate(tmp_path, modality):
    """The Phase 2B sweep: every modality, against the real validator.

    Four findings came out of running this that reading the schema did not
    give: the eds branch belongs under a region of interest rather than at
    entry level, a spectrum image needs *per-axis* units because it mixes
    length and energy, and preparation_date must be timezone-aware.

    **Run it against the working tree, not an installed copy.** The validator
    env has nimbus in site-packages; without ``PYTHONPATH=src`` this passes
    while testing code from a previous install. See ``two-local-conda-envs``.
    """
    pytest.importorskip("pynxtools", reason="optional extra; not installed here")
    from nimbus.microscopes.mock import MockMicroscope
    from nimbus.nxem import validate, validation_findings, write_nxs

    snap, mic = _snapshot()
    payloads = {
        "haadf": {"haadf": mic.acquire_haadf(3e-6, (16, 16))},
        "eds_point": {"eds_spectrum": mic.acquire_eds((0.0, 0.0), 1.0)},
        "eds_map": {"eds_cube": mic.acquire_eds_map((4, 4), 1.0, 3e-6, (16, 16))},
        "diffraction": {"diffraction": mic.acquire_ed(0.5)},
        "diffraction_uncalibrated": {
            "diffraction": MockMicroscope(ed_calibrated=False).acquire_ed(0.5)
        },
    }
    tree = build_nxem_tree(snap, **payloads[modality])
    path = write_nxs(tree, tmp_path / f"{modality}.nxs")

    _valid, report = validate(path)
    unexplained = [
        finding
        for finding in validation_findings(report)
        if not any(a in finding for a in KNOWN_VALIDATOR_ARTIFACTS)
        and "is NOT valid" not in finding
    ]
    assert not unexplained, f"{modality}:\n" + "\n".join(unexplained)


def test_the_eds_branch_sits_under_a_region_of_interest():
    """NXem puts eds at /NXentry/roiID/eds, not at entry level.

    Placing it directly under entry drew 'has no documentation' for the whole
    branch — the validator's way of saying the group does not belong there.
    """
    snap, mic = _snapshot()
    tree = build_nxem_tree(snap, eds_spectrum=mic.acquire_eds((0.0, 0.0), 1.0))
    assert tree.get("/entry/eds") is None
    assert tree.get("/entry/roi1/eds/indexing/atom_types") is not None


def test_the_element_list_defaults_to_the_sample_composition():
    """Operator knowledge supplied upfront, not an analysis result: element
    identification lives downstream on the dataset."""
    snap, mic = _snapshot()
    tree = build_nxem_tree(snap, eds_spectrum=mic.acquire_eds((0.0, 0.0), 1.0))
    assert tree.get("/entry/roi1/eds/indexing/atom_types").value == "Ti,O"


def test_an_explicit_element_list_overrides_the_sample_composition():
    """'Absent' and 'unsought' must stay distinguishable: EDS cannot find an
    element nobody configured it to look for."""
    snap, mic = _snapshot()
    snap["elements"] = ["Cr", "Ni"]
    tree = build_nxem_tree(snap, eds_spectrum=mic.acquire_eds((0.0, 0.0), 1.0))
    assert tree.get("/entry/roi1/eds/indexing/atom_types").value == ["Cr", "Ni"]
    # The sample still says what the specimen is made of.
    assert tree.get("/entry/sample/atom_types").value == "Ti,O"


def test_a_spectrum_image_carries_per_axis_units():
    """It mixes length and energy; one shared unit mislabels whichever axis it
    does not describe, and the validator checks category per axis."""
    snap, mic = _snapshot()
    tree = build_nxem_tree(
        snap, eds_cube=mic.acquire_eds_map((4, 4), 1.0, 3e-6, (16, 16))
    )
    base = "/entry/measurement/event/spectrum_image/spectrum_2d"
    assert tree.get(f"{base}/axis_j").units == "m"
    assert tree.get(f"{base}/axis_i").units == "m"


def test_the_exit_code_is_not_trusted():
    """Measured in Phase 0: the validator returns 0 for an invalid file.

    Anything asserting on the return code passes on broken output, so
    ``validate`` parses the report instead.
    """
    import inspect

    from nimbus.nxem import hdf5

    source = inspect.getsource(hdf5.validate)
    assert "is NOT valid" in source
    assert "returncode" not in source


def test_nxdata_axes_carry_their_indices_attributes():
    """Every axis in ``@axes`` needs a matching ``<axis>_indices``, as NX_UINT.

    Written as ``np.uint32`` because the validator checks the stored dtype and
    a Python int lands as int64. That was already true on this path; what was
    **not** true is that it survived the Zarr working store — Zarr attributes
    are JSON, so uint32 serialised to a plain number and read back as int, and
    every archive produced through the sink (which is every real acquisition)
    carried the wrong dtype while this test passed. The HDF5 writer now coerces
    on the way out, so no path can bypass it.
    """
    import numpy as np

    snap, mic = _snapshot()
    tree = build_nxem_tree(snap, haadf=mic.acquire_haadf(3e-6, (16, 16)))
    image = tree.get("/entry/measurement/event/image/image_2d")

    for axis in image.attrs["axes"]:
        key = f"{axis}_indices"
        assert key in image.attrs, f"{axis} has no {key}"
        assert np.asarray(image.attrs[key]).dtype.kind == "u", f"{key} must be NX_UINT"


def test_events_sit_where_nxem_expects_them():
    """``measurement/eventID``, not ``measurement/events/eventID``.

    NXem declares ``<group name="eventID" type="NXem_event_data"
    nameType="partial">`` directly under ``measurement`` — groups whose names
    begin with ``event``. They used to be nested one level deeper inside an
    ``events`` NXcollection, which is not an NXem concept, so the validator
    reported every group beneath it as undocumented and refused the whole
    entry. The store was shaped like NXem without being NXem.

    Only running the validator against a real file showed the difference, which
    is why this assertion exists rather than a comment.
    """
    from nimbus.nxem.sink import EVENT_PREFIX, EVENTS_PARENT, event_group_name

    assert EVENTS_PARENT == "entry/measurement"
    assert EVENT_PREFIX == "event_"
    assert event_group_name(0) == "event_00000"
    # Zero-padded so lexical order is acquisition order: unpadded, step 10
    # would sort before step 2 and a resumed run would misidentify its last
    # completed step.
    assert sorted([event_group_name(2), event_group_name(10)]) == [
        "event_00002",
        "event_00010",
    ]


# --- a diffraction pattern records what it was taken under ----------------
#
# pixel_to_inv_nm is None on JEOL, and DiffractionFrame justifies that by
# promising the inputs are recorded "so a calibration measured later applies to
# archives taken today". Until this existed the promise was false in the
# archive: the frame carried them and packaging wrote only the image, so a
# pattern could never be calibrated afterwards by anyone.


def _pattern(**kw):
    import numpy as np

    from nimbus.microscopes.types import DiffractionFrame

    kw.setdefault("image", np.zeros((8, 8), dtype=np.uint16))
    return DiffractionFrame(**kw)


_ACQUISITION = "/entry/measurement/event/diffraction/acquisition"


def _built(frame):
    snap, _ = _snapshot()
    group = build_nxem_tree(snap, diffraction=frame).get(_ACQUISITION)
    return {} if group is None else {k: v.value for k, v in group.children.items()}


def test_an_uncalibrated_pattern_still_records_its_camera_length():
    """The case the whole design rests on: no axis now, calibratable later."""
    fields = _built(_pattern(camera_length_m=1.5, sensor_pitch_m=4.6155e-6,
                             high_tension_v=200000.0, camera_name="TVCAM_B"))
    assert fields["camera_length_m"] == 1.5
    assert fields["sensor_pitch_m"] == pytest.approx(4.6155e-6)
    assert fields["high_tension_v"] == 200000.0
    assert fields["camera_name"] == "TVCAM_B"


def test_binning_is_written_as_a_string():
    """A pair, and a reader should not have to know which number is width."""
    assert _built(_pattern(binning=(2, 2)))["binning"] == "2x2"


def test_calibration_source_says_how_the_axis_was_arrived_at():
    """A reader must tell a measured axis from a derived one without knowing
    which vendor wrote the file."""
    fields = _built(_pattern(pixel_to_inv_nm=0.00614,
                             calibration_source="calibration_file"))
    assert fields["calibration_source"] == "calibration_file"


def test_the_illumination_is_archived_with_the_pattern():
    """A calibration measured later is matched by the same key as a live one."""
    assert _built(_pattern(illumination="STEM"))["illumination"] == "STEM"


def test_absent_inputs_are_omitted_rather_than_written_as_null():
    """An absent field is 'nobody recorded this'. A null one is a claim."""
    fields = _built(_pattern(camera_length_m=1.5))
    assert "camera_length_m" in fields
    for absent in ("sensor_pitch_m", "binning", "camera_name",
                   "calibration_source", "exposure_s"):
        assert absent not in fields


def test_a_pattern_with_no_inputs_at_all_writes_no_collection():
    """An empty collection would claim the conditions were looked for and found
    to be nothing, which is not the same as never having them."""
    snap, _ = _snapshot()
    tree = build_nxem_tree(snap, diffraction=_pattern())
    assert tree.get(_ACQUISITION) is None


# --- condenser optics in the event's ebeam_column --------------------------


def _column(snapshot):
    tree = build_nxem_tree(snapshot)
    return tree.get("/entry/measurement/event/instrument/ebeam_column")


def test_every_lens_is_written_with_its_dac_count_and_mode():
    snap, mic = _snapshot()
    column = _column(snap)
    lenses = sorted(k for k in column.children if k.startswith("lens_"))
    assert len(lenses) == 15
    cl3 = column.children["lens_cl3"]
    assert cl3.nx_class == "NXelectromagnetic_lens"
    assert cl3.children["name"].value == "CL3"
    assert cl3.children["power_setting"].value == 0xAC00
    assert cl3.children["power_setting"].units == "counts"
    assert cl3.children["mode"].value == "preset"


def test_a_lens_under_free_control_says_so():
    snap, mic = _snapshot()
    mic.set_lens_flc("CM", 0x0100)
    snap = acquisition_snapshot(mic, sample_id=SAMPLE)
    cm = _column(snap).children["lens_cm"]
    assert cm.children["power_setting"].value == 0x0100
    assert cm.children["mode"].value == "free lens control"


def test_no_lens_claims_a_current():
    """A DAC count in an NX_CURRENT field would claim tens of kiloamperes."""
    snap, _ = _snapshot()
    column = _column(snap)
    for name, node in column.children.items():
        if name.startswith(("lens_", "deflector_")):
            assert "current" not in node.children, name


def test_deflectors_are_named_and_their_counts_are_in_the_collection():
    snap, _ = _snapshot()
    column = _column(snap)
    ba1 = column.children["deflector_ba1"]
    assert ba1.nx_class == "NXdeflector"
    assert "CLA1" in ba1.children["name"].value
    raw = column.children["nimbus_optics"]
    assert raw.nx_class == "NXcollection"
    assert raw.children["deflector_ba1_dac"].value == [0x7800, 0x7EE0]
    assert raw.children["spot_size_index_base"].value == 0


def test_an_instrument_without_optics_control_says_why():
    class NoOptics:
        MODEL_NAME = "mock"

    snap = acquisition_snapshot(NoOptics(), sample_id=SAMPLE)
    assert snap["optics_state"] is None
    assert "OpticsControl" in snap["unavailable_reasons"]["optics_state"]


def test_a_failed_optics_read_does_not_cost_the_acquisition():
    _, mic = _snapshot()

    def broken():
        raise RuntimeError("TEMError: [Lens] An error was returned")

    mic.get_optics_state = broken
    snap = acquisition_snapshot(mic, sample_id=SAMPLE)
    assert snap["optics_state"] is None
    assert "get_optics_state failed" in snap["unavailable_reasons"]["optics_state"]
