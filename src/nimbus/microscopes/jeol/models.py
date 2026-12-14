"""JEOL instrument models: what varies between them, in one place.

PyJEM annotates method availability **per method**, in terms of gun type and
instrument family — "This works for ARM200F", "This does not work for FEG",
"ARM200F or later, 6-axis compatible". Those notes are the whole reason this
module exists: they are enumerable, so capability can be declared rather than
discovered by hitting COM errors mid-run.

Two facts shape the design:

* **The model is not discoverable.** PyJEM exposes no instrument-model getter,
  so which microscope this is must be *declared* — see ``--model`` on
  ``servers/jeol/server.py``.
* **The gun is discoverable.** ``GUN3.GetGunTypeEx()`` reports it, so cold
  versus thermal FEG needs no declaring: one model class covers both and the
  instrument says which. That same call also fills NXem's required
  ``electron_source/emitter_type``, so it is read on every connect regardless.

Nothing here imports PyJEM. These are facts *about* the API, taken from its
public documentation; the vendor package is licensed and must never be
vendored into this repository.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

# --- gun types, as reported by GUN3.GetGunTypeEx() -----------------------

#: index -> (short name, NXem emitter_type)
#:
#: The second column matters: NXem *requires*
#: ``electron_source/emitter_type``, and this call is its source. Mapping it
#: here means the required field is filled from the instrument rather than
#: from an operator's memory.
GUN_TYPES: Final[dict[int, tuple[str, str]]] = {
    1: ("W", "filament"),
    2: ("LaB6", "LaB6"),
    3: ("FEG", "field_emission"),
    4: ("W (self bias)", "filament"),
    5: ("LaB6 (self bias)", "LaB6"),
    6: ("LaB6 (1000k self bias)", "LaB6"),
    11: ("TFEG (ARM200F)", "thermionic_field_emission"),
    12: ("CFEG (ARM200F)", "cold_field_emission"),
    13: ("TFEG (ARM300F)", "thermionic_field_emission"),
    14: ("CFEG (ARM300F)", "cold_field_emission"),
    15: ("TFEG (monochromator)", "thermionic_field_emission"),
    16: ("CFEG (60kV TripleC3)", "cold_field_emission"),
    19: ("TFEG (ARM200F Slim)", "thermionic_field_emission"),
    20: ("CFEG (ARM200F Slim)", "cold_field_emission"),
    21: ("TFEG (ARM300F2)", "thermionic_field_emission"),
    22: ("CFEG (ARM300F2)", "cold_field_emission"),
}

#: Every field-emission gun, whatever the family. Used to decide the
#: "does not work for FEG" exclusions.
FIELD_EMISSION_GUNS: Final[frozenset[int]] = frozenset(
    {3, 11, 12, 13, 14, 15, 16, 19, 20, 21, 22}
)

#: Guns fitted to ARM200F-family instruments, whose documentation notes say
#: the gun-current getters work.
ARM200F_FAMILY_GUNS: Final[frozenset[int]] = frozenset({11, 12, 19, 20})


def emitter_type_for(gun_type: int) -> str | None:
    """NXem ``emitter_type`` for a reported gun index, or ``None`` if unknown.

    Unknown rather than guessed: a wrong emitter type in an archive is worse
    than an absent one, because nothing downstream can tell it is wrong.
    """
    entry = GUN_TYPES.get(gun_type)
    return entry[1] if entry else None


def gun_name_for(gun_type: int) -> str:
    entry = GUN_TYPES.get(gun_type)
    return entry[0] if entry else f"unknown ({gun_type})"


# --- what is never exposed ----------------------------------------------

#: PyJEM calls this package must not wrap, drawn from ``SAFETY.md``'s DO NOT
#: TOUCH list and the JEOL API surface. Enforced by test, not just by
#: omission: a client that happens not to call one of these today is one
#: refactor away from calling it.
#:
#: Two entries have no TFS analogue and would be missed by porting the
#: existing list across:
#:   * ``Stage3.SetOrg`` drives *all five* axes to origin, tilts included — a
#:     single call producing a large uncommanded move with a specimen and
#:     inserted detectors in the path.
#:   * the ``detector.Auto*`` routines move the stage and lenses outside our
#:     control and outside our logging; ``AutoZ`` moves stage Z. Excluded not
#:     because they are unsafe in an operator's hands, but because an unlogged
#:     instrument-initiated move breaks both the provenance record and the
#:     bounded-executor guarantee.
EXCLUDED_CALLS: Final[frozenset[str]] = frozenset(
    {
        # high tension
        "HT3.SetHtValue",
        "GUN3.SetHtStts",
        "GUN3.SetHtWobbler",
        # gun / emission
        "GUN3.SetBeamSw",  # initiates filament heating
        "GUN3.SetFilamentVal",
        "GUN3.SetSelfBias",
        "GUN3.SetA2Abs",
        "GUN3.SetA2Rel",
        "GUN3.SetA2Wobbler",
        "FEG3.SetBeamValve",
        "FEG3.SetFEGEmissionOff",
        "FEG3.ExecAutoFlashing",
        "FEG3.ExecEmissionOn",
        # apertures. ``Apt3.SelectKind`` and ``Apt3.SetSize`` (which aperture,
        # which hole; 0 = open) were removed deliberately on 2026-12-06: the
        # F200's apertures are motorised and the nanobeam alignment takes the
        # condenser aperture out itself (SOP 6.3). Centring stays excluded,
        # and so do the ARM-only expansion and the Cryo ARM phase plate.
        "Apt3.SetPosition",
        "Apt3.SelectExpKind",
        "Apt3.SetExpSize",
        "Apt3.SetPhasePlateToNext",
        # NOTE: ``Def3.SetBeamBlank`` was here and was removed deliberately
        # (2026-08-19). The stated reason — "behaviour is instrument-configured
        # and unknowable from the API" — is true and was the wrong conclusion.
        #
        # A HAADF cannot be acquired through a blanked beam. Excluding the
        # setter did not prevent that; it only prevented nimbus from noticing,
        # so an acquisition with the beam blanked returned a frame of noise
        # that archived exactly like a real one. That is the silent-failure
        # class this package has spent a week removing, and the exclusion was
        # creating it rather than preventing it.
        #
        # What is exposed is **state-restoring**: read the blanker, unblank
        # only if it was blanked, acquire, and put back what was found. An
        # operator who blanked deliberately gets the beam blanked again. The
        # read is never the risk; the risk was leaving the beam on, and
        # restoring is what removes it.
        #
        # TFS has done the unblank/blank bracket in its server since before
        # this list existed — unconditionally, which is worse: it ends blanked
        # whatever the initial state, silently changing what the operator set.
        # screen and detector mechanics
        "Detector3.SetScreen",
        "Detector3.SetPosition",
        # NOTE: ``detector.Detector.insert`` / ``.retract`` were here and were
        # removed deliberately (2026-08-14). They arrived by porting the TFS
        # list, where ``tia.XrayServer().Insert(...)`` is an *EDS* detector
        # entering the column beside the specimen. A HAADF sits below the
        # specimen and moving it is routine STEM operation — and it is not
        # optional: the camera cannot see past an inserted HAADF, so
        # diffraction requires retracting it. Excluding the call did not make
        # that motion stop happening, only stop being automated, which is
        # incompatible with unattended operation.
        #
        # The EDS detector stays excluded below. Insert and retract are exposed
        # as a capability; *when* to move is a workflow decision, not this
        # layer's.
        "eds.acquisition.set_detector_status",
        # vacuum and cryogen
        "VACUUM3.SetPegMonitorSw",
        "VACUUM3.SetPigMonitorSw",
        "Nitrogen3",
        # whole-stage moves
        "Stage3.SetOrg",
        # condenser optics never written by the nanobeam alignment (2026-11-09).
        # Scan1/2 and StemIS read identical to CLA1/2 even while scanning, so
        # what writing them does is unknown; CLA1/2 are the identified knobs.
        "Def3.SetScan1",
        "Def3.SetScan2",
        "Def3.SetStemIS",
        # The probe is focused with CL3 in quasi-parallel mode; chasing it with
        # the objective dragged OLf far off its reference on 2026-11-05. The
        # direct setters stay excluded. OLf may only be rocked, through FLC and
        # within OpticsSession's window (approved 2026-11-09).
        "Lens3.SetOLc",
        "Lens3.SetOLf",
        # Many lenses or deflectors at once, outside OpticsSession's restore.
        "Lens3.SetFLCSwAllLens",
        "Lens3.SetStdFocus",
        "Lens3.SetNtrl",
        "Def3.SetNtrl",
        # instrument-side automatic routines
        "detector.Detector.AutoFocus",
        "detector.Detector.AutoZ",
        "detector.Detector.AutoStigmator",
        "detector.Detector.AutoOrientation",
        "detector.Detector.AutoContrastBrightness",
    }
)


# --- model declarations --------------------------------------------------


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Declared capability for one instrument model.

    ``expected_gun_types`` is checked against ``GUN3.GetGunTypeEx()`` on
    connect. A mismatch refuses the connection: a mislabelled session writes
    subtly wrong metadata into every archive it produces, and nothing
    downstream can detect that afterwards.
    """

    name: str
    #: Gun indices this model may legitimately report. Empty means "accept
    #: any", which should be rare and deliberate.
    expected_gun_types: frozenset[int]
    #: GetPosEx / GetStatusEx / SetRotation — "ARM200F or later" in the docs.
    has_six_axis_stage: bool
    #: Beam current at the specimen, in amps, **supplied by the operator** —
    #: not read from the instrument, which exposes no accessor for it.
    #:
    #: PROVISIONAL (2026-08-19). 0.04 nA with a 40 um condenser aperture
    #: inserted, stated by the microscopist. It is a stand-in so the dose path
    #: can be built and tested; it is not a calibration this package performed,
    #: it is not traceable, and it is only valid under the conditions named in
    #: ``probe_current_conditions``.
    #:
    #: **Every archive carrying it also carries that provenance string**, so a
    #: reader can tell a stated value from a measurement. That distinction is
    #: the whole lesson of the emission-current mistake this replaces: a
    #: plausible number in the right field with no indication of where it came
    #: from is worse than an absent one.
    #:
    #: Replace with a real measurement — screen current in a hole, or a Faraday
    #: cup — once the infrastructure exists. Until then treat any dose derived
    #: from it as indicative.
    probe_current_a: float | None = None
    probe_current_conditions: str | None = None

    #: Metres per unit of ``EOS3.GetDefocus()``, or ``None`` while unknown.
    #:
    #: PyJEM documents no unit for GetDefocus and the release notes do not
    #: supply one, so this can only come from the instrument. On the JEM-F200
    #: (2026-08-19) GetDefocus read **-1162** while TEM Center displayed
    #: **-116.2 nm** — exactly ten raw units per nanometre, i.e. one raw unit
    #: is one angstrom. It cross-checks against the 2026-08-11 session, where
    #: SetObjFocus(10) moved GetDefocus 0 -> 140: 14 nm over ten knob steps,
    #: a sensible fine-focus increment.
    #:
    #: ``None`` keeps the honest null. A model without this calibration
    #: records defocus as unavailable-with-a-reason rather than writing a raw
    #: instrument integer into a field NXem types as NX_LENGTH.
    #:
    #: **[verify] one point.** A single UI comparison fixes the scale but
    #: cannot exclude an offset; a second reading at a different focus would.
    #: Until then this is calibrated, not proven.
    defocus_raw_to_m: float | None = None

    #: CCW 90-degree rotations applied to a raw frame at acquire time.
    #: Unknown until measured on the instrument; 0 until then.
    #:
    #: **This is the only place the number is written.** The client classes
    #: derive ``HAADF_ROT90_K`` from here in ``__init_subclass__``, and setting
    #: it in a client class body is a ``TypeError`` rather than a silent
    #: override. Until 2026-08-16 this field had *zero readers* while the
    #: clients each carried their own copy — so the registry, which is the
    #: obvious place to record an on-scope measurement, was inert. Tomorrow's
    #: orientation measurement is exactly what would have been lost to that.
    haadf_rot90_k: int = 0

    def supports_gun(self, gun_type: int) -> bool:
        if not self.expected_gun_types:
            return True
        return gun_type in self.expected_gun_types

    def gun_current_available(self, gun_type: int) -> bool:
        """Whether ``GUN3.GetEmissionCurrentValue()`` is expected to work.

        The docs note it works for ARM200F, which is a field-emission
        instrument — so this is *not* the blanket "no current on a FEG" that
        an earlier reading of the summary suggested. Still model- and
        gun-scoped rather than universal, and still worth confirming on the
        instrument, because a wrong assumption here silently removes dose
        from every archive.
        """
        return gun_type in ARM200F_FAMILY_GUNS


#: The F200 is a field-emission instrument. Which *kind* of FEG it reports is
#: unknown until read on the scope — it may be a generic 3 or an
#: ARM200F-family index — and that answer decides whether beam current, and
#: therefore dose, is available. First on-scope check.
F200 = ModelSpec(
    name="f200",
    expected_gun_types=frozenset({3, 11, 12, 19, 20}),
    has_six_axis_stage=False,
    #: 1 raw unit = 1 angstrom, from the UI comparison above.
    defocus_raw_to_m=1e-10,
    #: PROVISIONAL, operator-supplied. See the field docs above.
    probe_current_a=0.04e-9,
    probe_current_conditions=(
        "PROVISIONAL, operator-supplied 2026-08-19: 0.04 nA with a 40 um "
        "condenser aperture inserted. Not measured by this package and not "
        "traceable; valid only under those conditions. Replace with a screen-"
        "current or Faraday-cup measurement."
    ),
)

#: ARM200F: 6-axis stage, thermal or cold FEG. One class covers both because
#: the instrument reports which.
ARM200F = ModelSpec(
    name="arm200f",
    expected_gun_types=frozenset({11, 12, 19, 20}),
    has_six_axis_stage=True,
)

#: Declared models, keyed by the string passed to the server's ``--model``.
MODELS: Final[dict[str, ModelSpec]] = {
    F200.name: F200,
    ARM200F.name: ARM200F,
}


def model_spec(name: str) -> ModelSpec:
    """Look up a declared model, or raise naming the ones that exist."""
    try:
        return MODELS[name]
    except KeyError:
        raise KeyError(
            f"unknown JEOL model {name!r}; declared models: {sorted(MODELS)}. "
            "Add a ModelSpec rather than passing an undeclared name — the "
            "capability differences are what this registry exists to record."
        ) from None
