"""Snapshot + arrays -> an NXem tree.

The mapping is against the **ratified** NXem in NeXus v2025.11, which lives
under ``classes/applications/`` and ships with ``pynxtools`` 0.15.0. Field
names and the two-tier instrument split come from reading that definition
directly (Phase 0 item 2), not from the older contributed drafts.

Two things learned by actually running the validator, which are easy to miss
from the schema alone:

* **Attributes are required as well as fields** — ``identifier_sample/@type``,
  ``@AXISNAME_indices`` and ``@long_name`` on every signal and axis.
* **Creating the per-event ``instrument`` group obliges you to fill it.** The
  validator demands ``ebeam_column`` inside it. So it is only created when
  there is something to put there, rather than as an empty shell for ``optics``.
"""

from __future__ import annotations

import json

from typing import Any

import numpy as np

from ..metadata.conventions import pixel_size_caveat, pixel_size_source
from .tree import Group, collection, nxdata

#: Name for the NXuser group. NXem declares ``name="userID"`` with
#: ``nameType="partial"``, so the name is a pattern rather than a literal.
#:
#: **Checked against the validator, which turned out not to police it.**
#: ``user1``, ``user_1``, ``userOperator`` and ``user`` all validate with no
#: finding, so this is a choice rather than a requirement — ``user1`` because
#: ``maxOccurs="unbounded"`` means a second operator would be ``user2``, and a
#: numbered name says that where ``userOperator`` would not.
#:
#: Recorded because the expectation going in was that only one name would
#: validate, on the ``AXISNAME_indices`` precedent. It was worth checking and
#: the answer was the opposite; leaving the guess in the comment would have
#: made a free choice look like a constraint.
USER_GROUP_NAME = "user1"

#: NXem requires these and nothing else can supply them. Named here so a
#: missing one is a recognisable condition rather than a validator surprise.
ELN_REQUIRED = ("atom_types", "preparation_date")

#: Identifier schemes NeXus knows by name. Anything else is legal but must
#: declare ``custom=True`` alongside it.
_REGISTERED_IDENTIFIER_SCHEMES = frozenset(
    {
        "ARK", "DOI", "Hdl", "IGSN", "ISNI", "ISSN",
        "ISSN-L", "ORCID", "PURL", "ROR", "URL", "URN",
    }
)


def _instrument_group(parent: Group, snapshot: dict[str, Any]) -> Group:
    """The static, session-invariant instrument facts.

    ``fabrication/vendor`` and ``fabrication/model`` are both **required**, so
    they are filled from the snapshot's vendor with a placeholder model rather
    than left out — an absent required field fails validation, and the point of
    this phase is to find out what else fails.
    """
    instrument = parent.group("instrument", "NXem_instrument")

    # WHERE THIS WAS MEASURED. The sample id carries where the specimen was
    # PREPARED, and until 2026-09-03 that was the only institute in the file —
    # so a sample that travelled between sites was indistinguishable from one
    # that did not. NXem_instrument/location is the standard slot; the short
    # code goes in the nimbus collection, where it can be compared with the
    # sample id's prefix by a machine.
    instrument.field("location", snapshot.get("instrument_location"))

    fabrication = instrument.group("fabrication", "NXfabrication")
    fabrication.field("vendor", snapshot.get("vendor", "unknown"))
    fabrication.field("model", snapshot.get("instrument_model", "unknown"))

    column = instrument.group("ebeam_column", "NXebeam_column")
    source = column.group("electron_source", "NXsource")
    # Required. On JEOL this comes from GUN3.GetGunTypeEx() rather than
    # configuration, so it cannot drift out of step with the hardware.
    source.field("emitter_type", snapshot.get("emitter_type", "field_emission"))
    # .get throughout: a partial snapshot must produce a partial tree, not an
    # exception. The sink builds the static half before any acquisition has
    # happened, so this is called with less than a full snapshot by design.
    state = snapshot.get("instrument_state") or {}
    source.field("voltage", state.get("high_tension"), units="V")
    return instrument


def _optics_group(parent: Group, state: dict[str, Any]) -> None:
    """Per-event optical state, using NXem_optical_system's own field names.

    Every one of these is optional in NXem — the definition declares ``optics``
    as an empty group and constrains nothing inside it — so none of this is
    needed to validate. It is written because an archive without defocus and
    camera length is not quantitatively reusable, which is the whole point.
    """
    optics = parent.group("optics", "NXem_optical_system")
    for name, units in (
        ("defocus", "m"),
        ("magnification", None),
        ("camera_length", "m"),
        ("semi_convergence_angle", "rad"),
        ("field_of_view", "m"),
        ("probe_current", "A"),
        ("rotation", "rad"),
        ("probe", None),
    ):
        optics.field(name, state.get(name), units=units)

    dose = state.get("_dose") or {}
    optics.field("dose_management", dose.get("dose_management"))


#: What each alignment deflector is, for ``NXdeflector/name``: the operator's
#: panel name and the PyJEM call it was identified as (F200, 2026-11-09).
_DEFLECTOR_NAMES = {
    "BA1": "Beam Align 1, shift (Def3 CLA1)",
    "BA2": "Beam Align 2, tilt (Def3 CLA2)",
    "CL_STIG": "condenser stigmator (Def3 CLs)",
    "PLA": "projector lens alignment (Def3 PLA)",
    "SPOT_A": "spot alignment (Def3 SpotA)",
}


def _column_settings(column: Group, optics: dict[str, Any]) -> None:
    """Every lens and alignment deflector setting, as the raw DAC integers.

    **Lenses** go in ``NXelectromagnetic_lens`` groups with the DAC count in
    ``power_setting``, which NXem defines for exactly this: "descriptor for the
    lens excitation when the exact technical details are unknown ... can still
    give useful context to reproduce the lens setting". ``current`` is left
    empty on purpose. The count drives the coil current, but the conversion is
    not exposed, and a count written into an ``NX_CURRENT`` field would claim
    tens of thousands of amperes -- the validator enforces the unit category,
    so the only way to make it pass would be to make it false. ``mode`` says
    whether the lens was under free lens control or following its preset,
    which is the difference between a value someone set and one the
    microscope chose.

    **Deflectors** get an ``NXdeflector`` with their name. NXdeflector has no
    field for a raw setting (only voltage, current and a spatial offset), so
    their ``[x, y]`` counts go in the ``NXcollection`` beside them.
    """
    for name, lens in sorted((optics.get("lenses") or {}).items()):
        group = column.group(f"lens_{name.lower()}", "NXelectromagnetic_lens")
        group.field("name", name)
        group.field("power_setting", int(lens["value"]), units="counts")
        group.field("mode", "free lens control" if lens.get("flc") else "preset")

    raw: dict[str, Any] = {}
    for name, xy in sorted((optics.get("deflectors") or {}).items()):
        group = column.group(f"deflector_{name.lower()}", "NXdeflector")
        group.field("name", _DEFLECTOR_NAMES.get(name, name))
        raw[f"deflector_{name.lower()}_dac"] = [int(xy[0]), int(xy[1])]

    mode = optics.get("function_mode") or {}
    if mode.get("name"):
        column.field(
            "operation_mode",
            " ".join(str(p) for p in (mode.get("imaging_mode"), mode["name"]) if p),
        )
        if mode.get("index") is not None:
            raw["function_mode_index"] = int(mode["index"])

    if optics.get("spot_size_index") is not None:
        raw["spot_size_index"] = int(optics["spot_size_index"])
    if optics.get("spot_size_index_base") is not None:
        raw["spot_size_index_base"] = int(optics["spot_size_index_base"])
    raw["dac_range"] = "0..65535, the instrument's I/O output value (JEOL Lens3/Def3)"
    column.children["nimbus_optics"] = collection(**raw)


def _stage_group(parent: Group, snapshot: dict[str, Any]) -> None:
    """Where the stage was, per event.

    NXem models the stage as an ``NXmanipulator`` and requires nothing inside
    it, so this is written for our own sake rather than the validator's — and
    it is not optional in practice: **resume restores from this**. A run that
    dies at step 40 needs the absolute position of step 39, because replaying
    the relative tilt schedule from wherever the stage now sits compounds the
    error that caused the crash.
    """
    position = snapshot.get("stage_position") or {}
    if not position:
        return
    stage = parent.group("stage", "NXmanipulator")
    # NXmanipulator names these `position` and `rotation` — vectors, not
    # per-axis fields. Writing x/y/z/alpha/beta drew "has no documentation" for
    # every one of them plus "required field position hasn't been supplied",
    # which is the validator saying the shape is wrong rather than the values.
    stage.field(
        "position",
        [position.get(axis, 0.0) for axis in ("x", "y", "z")],
        units="m",
    )
    # tilt1/tilt2 are the two tilt axes; `rotation` is the in-plane rotation
    # axis, which a five-axis stage does not have. Mapping alpha/beta onto
    # `rotation` would satisfy the validator's presence check while saying
    # something false about the geometry, so they go where they belong and
    # rotation is written as zero.
    stage.field("tilt1", position.get("alpha"), units="rad")
    stage.field("tilt2", position.get("beta"), units="rad")
    stage.field("rotation", 0.0, units="rad")


def _user_group(entry: Group, snapshot: dict[str, Any]) -> None:
    """Who acquired this, when anybody said.

    **Created only when there is an operator.** NXem declares ``userID`` with
    ``minOccurs="0"``, so an archive without one is valid, and an empty
    ``NXuser`` would be a claim that somebody was recorded rather than a
    silence. Same rule ``_instrument_group`` follows for ``optics``.

    ``identifier_orcid`` needs no ``type_custom``: ORCID is in NeXus's own
    registered enumeration, unlike the deliberately local sample scheme. The
    conditional is shared with ``_sample_group`` rather than written twice, so
    a change to that list cannot leave the two disagreeing.
    """
    operator = snapshot.get("operator")
    if not operator or not operator.get("name"):
        return

    user = entry.group(USER_GROUP_NAME, "NXuser")
    user.field("name", operator["name"])

    # NXem defines ``email`` on NXuser natively, so this needs no invention
    # and reaches the catalog through extras_from_tree like everything else.
    #
    # It is also personal data, and every archive carrying it goes into the
    # catalog. That is a decision for the lab rather than a default to slip
    # in — it is written only when the operator supplied one.
    if operator.get("email"):
        user.field("email", operator["email"])

    # The ``nimbus login`` name. ``facility_user_id`` is NXuser's own field
    # for "the ID used by the facility to identify the user", which is exactly
    # this. It is in the archive rather than added at deposit so that a record
    # rebuilt weeks later by ``nimbus deposit`` still knows who it belongs to.
    if operator.get("username"):
        user.field("facility_user_id", operator["username"])

    orcid = operator.get("orcid")
    if orcid:
        scheme = "ORCID"
        custom = (
            {"type_custom": True}
            if scheme not in _REGISTERED_IDENTIFIER_SCHEMES
            else {}
        )
        user.field("identifier_orcid", orcid, type=scheme, **custom)


def _sample_group(root: Group, snapshot: dict[str, Any]) -> Group:
    sample_info = snapshot.get("sample", {})
    sample = root.group("sample", "NXsample")

    # Required by NXem.
    sample.field("is_simulation", False)
    sample.field("atom_types", sample_info.get("atom_types"))
    sample.field("preparation_date", sample_info.get("preparation_date"))

    # NXsample's own free-text field, and where a commercial specimen's
    # supplier and lot belong: those identify the material, and a preparation
    # date does not exist for something nobody prepared. Written only when
    # supplied -- `field` skips None, so a lab that records nothing here gets
    # no empty field.
    sample.field("description", sample_info.get("description"))
    sample.field("name", sample_info.get("name"))
    sample.field("chemical_formula", sample_info.get("chemical_formula"))
    sample.field("physical_form", sample_info.get("physical_form"))

    # identifier_sample and identifier_parent each carry a required @type
    # naming the scheme, so a later move to a globally resolvable identifier
    # stays interpretable.
    #
    # @type is an *open enumeration* — ARK, DOI, Hdl, IGSN, ISNI, ISSN,
    # ISSN-L, ORCID, PURL, ROR, URL, URN — and NeXus requires a companion
    # ``custom=True`` for anything outside it. Our scheme is deliberately
    # local (see the sample-id decision: minting a public DOI per specimen
    # puts a network round trip in an automated loop and publishes an
    # identifier for data that must stay on institute infrastructure), so
    # custom=True is the correct declaration rather than a workaround. Found
    # by running the validator, not by reading the schema.
    # The companion attribute is named ``<attribute>_custom``, so for ``@type``
    # it is ``@type_custom`` — NOT a bare ``@custom``, which is what this wrote
    # until 2026-08-17 and which the validator ignores entirely.
    #
    # The bug came from implementing the validator's *message* ("a boolean
    # 'custom=True' attribute must be added") instead of its behaviour; the
    # name it actually looks for comes from
    # ``pynxtools.dataconverter.helpers.get_custom_attr_path``. Writing the
    # attribute was not enough — it has to be the name the reader looks up, and
    # the file validated no better for having a plausible one.
    scheme = sample_info.get("identifier_sample_type", "local")
    custom = (
        {"type_custom": True} if scheme not in _REGISTERED_IDENTIFIER_SCHEMES else {}
    )
    sample.field(
        "identifier_sample",
        sample_info.get("identifier_sample"),
        type=scheme,
        **custom,
    )
    sample.field(
        "identifier_parent",
        sample_info.get("identifier_parent"),
        type=scheme,
        **custom,
    )
    return sample


def _eds_indexing(entry: Group, snapshot: dict[str, Any]) -> None:
    """The ``eds`` branch: which elements this acquisition was configured for.

    NXem requires ``eds/indexing/atom_types`` when the group is present. That
    is **not** an analysis result nimbus has to produce — element
    identification lives downstream on the dataset — it is operator knowledge
    supplied before the run, the same as ``sample_id``.

    Distinct from ``sample/atom_types`` on purpose. The sample field says what
    the specimen is made of; this says what the acquisition looked for, and EDS
    cannot find an element nobody configured it to seek. A reader who sees no
    Fe peak needs to know whether Fe was absent or simply unsought. They are
    the same list unless the operator says otherwise.
    """
    elements = snapshot.get("elements") or snapshot.get("sample", {}).get("atom_types")
    if not elements:
        # No element list means no valid eds branch, and an empty one would be
        # a claim we cannot support. Omitted rather than half-written.
        return
    # NXem places eds under a region of interest — /NXentry/roiID/eds — not at
    # entry level. Putting it directly under entry drew "has no documentation"
    # for the whole branch, which is the validator's way of saying the group
    # does not belong there.
    roi = entry.group("roi1", "NXroi_process")
    eds = roi.group("eds", "NXem_eds")
    indexing = eds.group("indexing", "NXprocess")
    indexing.field("atom_types", elements)


def build_nxem_tree(
    snapshot: dict[str, Any],
    *,
    haadf: Any = None,
    eds_spectrum: Any = None,
    eds_cube: Any = None,
    diffraction: Any = None,
    tem_image: Any = None,
) -> Group:
    """Assemble one NXentry from a snapshot and whichever arrays were acquired.

    Only the modalities passed in are written; NXem does not require any of
    them, and inventing an empty one to look complete would be worse than an
    honest omission.
    """
    root = Group(nx_class="NXroot")
    entry = root.group("entry", "NXentry")

    entry.field("definition", "NXem")

    # WHICH nimbus wrote this. `program_name` with a @version attribute is
    # where NXentry already puts it; NXem inherits the field rather than
    # requiring it, which is why nothing ever complained that it was absent.
    #
    # Until 2026-09-03 no archive named the software that produced it — only
    # `conventions_version`, which is the schema and does not move when the
    # code does. So "produced by nimbus 2.0.0" was unprovable from the dataset.
    from ..metadata.provenance import program_version, source_revision

    entry.field("program_name", "nimbus", version=program_version())
    entry.field("start_time", snapshot.get("timestamp_utc"))

    # The operator's own words, in the NXentry slot NeXus already defines for
    # them. Written only when there is one: an empty experiment_description
    # reads as "the operator had nothing to say", which is a different claim
    # from "nobody was asked".
    if snapshot.get("note"):
        entry.field("experiment_description", snapshot["note"])

    _user_group(entry, snapshot)
    _sample_group(entry, snapshot)

    measurement = entry.group("measurement", "NXem_measurement")
    _instrument_group(measurement, snapshot)

    event = measurement.group("event", "NXem_event_data")
    event.field("start_time", snapshot.get("timestamp_utc"))
    event.field(
        "identifier_sample", snapshot.get("sample", {}).get("identifier_sample")
    )

    state = dict(snapshot.get("instrument_state", {}))
    state["_dose"] = snapshot.get("dose", {})

    # The per-event instrument group is only created when it will be filled:
    # the validator demands ebeam_column inside it, so an empty shell built
    # just to hold optics fails where writing nothing passes.
    optics_state = snapshot.get("optics_state")
    if optics_state or any(
        state.get(k) is not None for k in ("defocus", "magnification")
    ):
        event_instrument = event.group("instrument", "NXem_instrument")
        column = event_instrument.group("ebeam_column", "NXebeam_column")
        _optics_group(event_instrument, state)
        _stage_group(event_instrument, snapshot)
        if optics_state:
            _column_settings(column, optics_state)

    if haadf is not None:
        image = event.group("image", "NXimage")
        image.children["image_2d"] = _image_2d(haadf)
        # WHERE THE METRES CAME FROM (2.2.1). Every real-space axis before this
        # was the instrument's own scale for the magnification, unmarked. On the
        # F200 that is 8-10 % off in normal STEM and wrong by up to 1.7x with CM
        # under free lens control, where it also ignores the scan rotation CM
        # adds (2026-12-11). The caveat says so in the file, beside the axes.
        if getattr(haadf, "pixel_size_m", None) is not None:
            source = pixel_size_source(haadf)
            scale = {"pixel_size_source": source,
                     "pixel_size_caveat": pixel_size_caveat(source, optics_state)}
            image.children["acquisition"] = collection(
                **{k: v for k, v in scale.items() if v is not None})

    if tem_image is not None:
        image = event.group("image", "NXimage")
        image.children["image_2d"] = _image_2d(
            tem_image, signal_name="real-space camera intensity"
        )
        conditions = {
            "sensor_pixel_size_m": getattr(
                tem_image, "sensor_pixel_size_m", None
            ),
            "exposure_s": getattr(tem_image, "exposure_s", None),
            "camera_name": getattr(tem_image, "camera_name", None),
        }
        binning = getattr(tem_image, "binning", None)
        if binning:
            conditions["binning"] = f"{int(binning[0])}x{int(binning[1])}"
        conditions = {k: v for k, v in conditions.items() if v is not None}
        if conditions:
            image.children["acquisition"] = collection(**conditions)

    if diffraction is not None:
        pattern = event.group("diffraction", "NXimage")
        pattern.children["image_2d"] = _image_2d(
            diffraction, signal_name="diffracted intensity"
        )
        # WHAT THE PATTERN WAS TAKEN UNDER, and the reason it is not optional.
        #
        # ``pixel_to_inv_nm`` is None on JEOL: the instrument reports no
        # reciprocal calibration and nimbus refuses to derive one from a nominal
        # camera length. ``DiffractionFrame`` justifies that by promising the
        # inputs are recorded, "so a calibration measured later applies to
        # archives taken today" -- and until this existed that promise was false
        # in the archive. The frame carried them; packaging wrote only the image.
        # A pattern with no camera length can never be calibrated afterwards by
        # anyone, which turns an honest missing axis into a permanent one.
        #
        # Per event, not per entry: camera length is a lens setting an operator
        # can change between patterns in one run.
        #
        # Units are in the field names, as ``beam_position`` above does with
        # ``row_pixel``. A bare number is the defect this package spends most of
        # its comments on.
        conditions = {
            "camera_length_m": getattr(diffraction, "camera_length_m", None),
            "sensor_pitch_m": getattr(diffraction, "sensor_pitch_m", None),
            "high_tension_v": getattr(diffraction, "high_tension_v", None),
            "exposure_s": getattr(diffraction, "exposure_s", None),
            "camera_name": getattr(diffraction, "camera_name", None),
            # Says how the axis was arrived at, or that it was not. A reader
            # must be able to tell a measured axis from a derived one without
            # knowing which vendor wrote the file.
            "calibration_source": getattr(diffraction, "calibration_source", None),
            # The calibration key's illumination, so a calibration measured
            # later is matched to this pattern by the same rule as a live one.
            "illumination": getattr(diffraction, "illumination", None),
            # The key's CM (2.2.1), as the lookup read it. The event's
            # ``lens_cm`` says the same for a snapshot taken at the same time;
            # this is the value the calibration was matched against.
            "cm_dac": getattr(diffraction, "cm_dac", None),
        }
        binning = getattr(diffraction, "binning", None)
        if binning:
            # As a string, because it is a pair and a reader should not have to
            # know whether the first number is width or height.
            conditions["binning"] = f"{int(binning[0])}x{int(binning[1])}"

        conditions = {k: v for k, v in conditions.items() if v is not None}
        if conditions:
            pattern.children["acquisition"] = collection(**conditions)

    if eds_spectrum is not None:
        spectrum = event.group("spectrum", "NXspectrum")
        spectrum.children["spectrum_0d"] = _spectrum_0d(eds_spectrum)
        # WHERE the spectrum was taken, matching region_of_interest on a
        # spectrum image. Both the pixel and the fraction that was sent: the
        # pixel is what a reader draws, the fraction is what the instrument
        # was actually given, and keeping only the derived one would lose the
        # evidence if the derivation were ever wrong.
        point = getattr(eds_spectrum, "point_px", None)
        fraction = getattr(eds_spectrum, "beam_fraction", None)
        if point is not None or fraction is not None:
            fields = {"reference_frame": "companion HAADF survey, as stored"}
            if point is not None:
                fields["row_pixel"] = int(point[0])
                fields["column_pixel"] = int(point[1])
            if fraction is not None:
                fields["scan_field_x"] = float(fraction[0])
                fields["scan_field_y"] = float(fraction[1])
            spectrum.children["beam_position"] = collection(**fields)

    if eds_cube is not None:
        cube = event.group("spectrum_image", "NXspectrum")
        cube.children["spectrum_2d"] = _spectrum_2d(eds_cube)
        # WHERE the map was taken, not just what it collected. The survey and
        # the cube are both archived; without this the relationship between
        # them is gone, and no later processing recovers it.
        #
        # In pixels of the companion HAADF as archived, rotation applied, so a
        # reader can draw the box without knowing the vendor's conventions.
        region = getattr(eds_cube, "region_px", None)
        if region is not None:
            left, top, width, height = (int(v) for v in region)
            cube.children["region_of_interest"] = collection(
                left_pixel=left,
                top_pixel=top,
                width_pixels=width,
                height_pixels=height,
                reference_frame="companion HAADF survey, as stored",
            )

    if eds_spectrum is not None or eds_cube is not None:
        _eds_indexing(entry, snapshot)

    from ..metadata.snapshot import unavailable_reason

    nulls = sorted(snapshot.get("nulls", []))

    # Everything NeXus has no name for. Verified silent to the validator,
    # unlike the same fields loose in a group.
    entry.children["nimbus"] = collection(
        conventions_version=snapshot.get("conventions_version"),
        # The short code of the site that ran the acquisition, to be read
        # against the sample id's own prefix. Equal for a specimen measured
        # where it was prepared; different, legitimately, when it travelled.
        measured_at_institute=snapshot.get("measured_at_institute"),
        # The exact source, with a dirty flag. nimbus runs from an editable
        # install on both control PCs, so uncommitted changes are normal while
        # developing — and a bare hash from a dirty tree names code that is not
        # what ran, which is a false statement nothing downstream can detect.
        source_revision=source_revision(),
        vendor=snapshot.get("vendor"),
        rot90_k=snapshot.get("rot90_k"),
        run_id=snapshot.get("run_id"),
        # Mode lives here, not under `optics`, because NXem genuinely has no
        # term for it — checked against the ratified definition and against
        # NXem_optical_system's fifteen fields, none of which describe a mode.
        # NXem expects TEM-vs-STEM to be inferred from which components are
        # configured, and that inference is not available to a reader of this
        # file. Writing it under `optics` would mint a term_iri pointing at a
        # concept that does not exist, which is worse than having none.
        #
        # Without it, `optics/camera_length` is uninterpretable: it still reads
        # in TEM mode, where it means nothing.
        imaging_mode=state.get("imaging_mode"),
        function_mode=state.get("function_mode"),
        # Illumination mode, likewise without an NXem term; null in STEM, where
        # GetProbeMode's meaning is unestablished (see metadata/fields.py).
        probe_mode=state.get("probe_mode"),
        # The honest-nulls record. Kept in the file, not only in the log,
        # because a reader years later needs to distinguish "not measured"
        # from "not recorded".
        unavailable_fields=nulls,
        # Same order as `unavailable_fields`, one entry each. The reasons were
        # collected during acquisition and printed, but not written here, so
        # the archive said what was missing and never why.
        unavailable_reasons=[unavailable_reason(snapshot, path) for path in nulls],
        unverified_conventions=sorted(snapshot.get("unverified_conventions", [])),
        # What the run was asked to do -- dwell, settle, beam position, and a
        # workflow's own decisions under ``caller`` -- as JSON text. Until
        # 2026-12-13 the snapshot's ``parameters`` reached no field outside the
        # 4D-STEM datacube, so a point or particle run could not be replayed
        # from its archive. Written once per run, from the run's first snapshot.
        run_parameters=(None if snapshot.get("parameters") is None
                        else json.dumps(snapshot["parameters"], default=str)),
    )
    return root


def _image_2d(frame: Any, *, signal_name: str = "HAADF intensity") -> Group:
    """An NXdata for a 2D image, real-space or reciprocal.

    The signal is named ``real`` because the validator asks for it by that
    name — a hand-built NXdata calling it ``intensity`` draws
    "The required field .../image_2d/real hasn't been supplied". That is the
    NeXus field name and says nothing about real *space*; a diffraction pattern
    uses it too.

    **Two calibrations, and a frame carries at most one.** A HAADF frame has
    ``pixel_size_m`` and its axes are lengths; a diffraction pattern has
    ``pixel_to_inv_nm`` and its axes are spatial frequencies. Writing a
    reciprocal axis in metres — which is what this function did before
    diffraction was handled, since it only ever looked for ``pixel_size_m`` —
    produced a pattern with bare index axes labelled "HAADF intensity". It
    validated, and it was wrong in two ways at once.
    """
    image = np.asarray(getattr(frame, "image", frame))
    rows, cols = image.shape[:2]

    # Reciprocal first: a DiffractionFrame has no pixel_size_m at all, so the
    # order only matters for a hypothetical frame carrying both, where the
    # explicit reciprocal calibration is the more specific claim.
    scale = getattr(frame, "pixel_to_inv_nm", None)
    unit = "1/nm"
    axis_long = ("row spatial frequency", "column spatial frequency")
    if scale is None:
        # No pixel size means no spatial axis, exactly as _energy_axis does
        # below for an uncalibrated spectrum: bare indices and no units, rather
        # than a fabricated scale that looks usable.
        #
        # This is not hypothetical. A survey rastered by the MDP scan
        # controller has no measured pixel calibration — the MDP's is a
        # separate quantity from the TEM raster's — and the previous default of
        # 1.0 would have labelled those axes as **one-metre pixels** while the
        # file still validated. On JEOL a diffraction pattern lands here too:
        # the reciprocal calibration is not measurable on that instrument yet,
        # and an axis derived from a nominal camera length would be plausible
        # and wrong. See ``microscopes.types.DiffractionFrame``.
        scale = getattr(frame, "pixel_size_m", None)
        unit = "m"
        axis_long = ("row position", "column position")

    if scale is None:
        return nxdata(
            "real",
            image,
            {
                "axis_j": np.arange(rows, dtype=float),
                "axis_i": np.arange(cols, dtype=float),
            },
            axis_units=None,
            long_names={
                "real": signal_name,
                "axis_j": "row index (uncalibrated)",
                "axis_i": "column index (uncalibrated)",
            },
        )

    scale = float(scale)
    return nxdata(
        "real",
        image,
        {
            "axis_j": np.arange(rows, dtype=float) * scale,
            "axis_i": np.arange(cols, dtype=float) * scale,
        },
        axis_units=unit,
        long_names={
            "real": signal_name,
            "axis_j": axis_long[0],
            "axis_i": axis_long[1],
        },
    )


def _energy_axis(spectrum: Any, channels: int) -> tuple[Any, str | None]:
    """Energy axis in eV, or channel index when there is no calibration.

    **The JEOL note here was wrong, and is corrected 2026-08-25.** It read
    "PyJEM exposes no eV-per-channel or offset anywhere". It does: every EDS
    graph carries ``{'Scale': 0.01, 'Offset': 0, 'Unit': 'keV'}`` at
    ``Clump.Information.MeasurementInformation.CalibrationCoefficients`` — 10
    eV per channel. It is not on the acquisition API, which is where the
    earlier search stopped, and an absence of evidence was written down as
    evidence of absence.

    The fallback stays exactly as it was, because it is still right when there
    genuinely is no calibration: bare channel numbers and no units rather than
    a fabricated energy scale. A wrong energy axis is worse than an absent one,
    because it looks usable.
    """
    dispersion = float(getattr(spectrum, "dispersion_ev", 0.0) or 0.0)
    offset = float(getattr(spectrum, "offset_ev", 0.0) or 0.0)
    if dispersion <= 0.0:
        return np.arange(channels, dtype=float), None
    return offset + np.arange(channels, dtype=float) * dispersion, "eV"


def _spectrum_0d(spectrum: Any) -> Group:
    counts = np.asarray(getattr(spectrum, "counts", spectrum))
    if counts.ndim == 0:
        raise ValueError(
            "the EDS spectrum has no channels — its counts are a scalar "
            f"({counts!r}). A spectrum with no axis cannot be written, and "
            "writing it as one would archive a single number as a measurement."
        )
    energy, units = _energy_axis(spectrum, counts.shape[-1])
    return nxdata(
        "intensity",
        counts,
        {"axis_energy": energy},
        axis_units=units,
        long_names={"intensity": "X-ray counts", "axis_energy": "photon energy"},
    )


def _spectrum_2d(eds_map: Any) -> Group:
    cube = np.asarray(getattr(eds_map, "cube", eds_map))
    rows, cols, channels = cube.shape
    energy, units = _energy_axis(eds_map, channels)
    pixel_size = float(
        getattr(getattr(eds_map, "haadf", None), "pixel_size_m", 1.0) or 1.0
    )
    # Mixed units: two spatial axes and one energy axis. The validator checks
    # unit category per axis, so a single shared unit fails whichever axis it
    # does not describe.
    return nxdata(
        "intensity",
        cube,
        {
            "axis_j": np.arange(rows, dtype=float) * pixel_size,
            "axis_i": np.arange(cols, dtype=float) * pixel_size,
            "axis_energy": energy,
        },
        axis_units={
            "axis_j": "m",
            "axis_i": "m",
            # Omitted when there is no calibration, so an uncalibrated axis
            # carries channel numbers and says so rather than claiming eV.
            **({"axis_energy": units} if units else {}),
        },
        long_names={
            "intensity": "X-ray counts",
            "axis_j": "row position",
            "axis_i": "column position",
            "axis_energy": "photon energy",
        },
    )
