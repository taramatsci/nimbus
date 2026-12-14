"""One honest description of the instrument at one moment.

``acquisition_snapshot`` is called at acquisition time and returns everything
needed to reconstruct what the instrument was doing: state, stage, conventions,
sample identity, and — explicitly — a list of what could not be determined.

Three rules shape it.

**One moment, not a smear.** State comes from a single
``get_instrument_state()`` round trip rather than a dozen getters, and the
timestamp is taken once. The hard constraint is one full snapshot per
acquisition, never reconciled from separate logs afterwards.

**Nulls are explicit, and explained.** A field the instrument cannot supply is
present with value ``None`` and, where known, a reason. Silently omitting it
would make "unsupported" indistinguishable from "nobody looked", and the
resulting null list is the direct input to the JEOL mapping work.

**Nothing is fabricated.** Where a derived quantity needs an input we do not
have — dose being the standing example — the snapshot records the inputs it
does have and states in ``dose_management`` why the derivation was not made.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from ..microscopes.capabilities import (
    InstrumentState,
    OpticsControl,
    ScreenReadable,
    Tiltable,
)
from .operator import current_operator
from .conventions import (
    CONVENTIONS_VERSION,
    INSTRUMENT_LOCATION_ENV_VAR,
    NO_PARENT,
    SAMPLE_ID_TYPE,
    conventions_for,
    parent_sample_id,
    atom_types_for_sample_id,
    model_for,
    preparation_date_for_sample_id,
    rot90_k_for,
    vendor_for,
    unverified_fields,
    foreign_institute,
    institute_code,
    instrument_location,
    validate_sample_id,
)
from .fields import INSTRUMENT_STATE_FIELDS, empty_state
from .sample import NullSampleSource, REQUIRED_SAMPLE_FIELDS, SampleSource

#: Electron charge, C. Only used to turn a beam current into a rate of
#: electrons; no other physics happens in this module.
_ELEMENTARY_CHARGE = 1.602_176_634e-19


def _utc_now_iso() -> str:
    """UTC, ISO-8601, timezone-explicit.

    Timezone-naive timestamps are the classic archive defect: readable, and
    wrong by an unknown offset once the machine that wrote them is gone.
    """
    return datetime.now(timezone.utc).isoformat()


def _electron_rate(probe_current_a: float | None) -> float | None:
    """Electrons per second from beam current, or ``None``."""
    if probe_current_a is None:
        return None
    return float(probe_current_a) / _ELEMENTARY_CHARGE


def _dose_block(state: dict[str, Any]) -> dict[str, Any]:
    """Dose, and — when it cannot be computed — why not.

    NXem types ``dose_rate`` as 1/(angstrom^2 * s): a fluence rate, so it needs
    a **beam area** as well as a current. The snapshot describes instrument
    state and does not know the scanned area, which is an acquisition
    parameter. Rather than invent an area or silently emit nothing, the honest
    record is: the electron rate we can derive, and a ``dose_management``
    string saying what is missing.

    This is also where a permanently-unavailable current gets explained rather
    than left as a bare null — the JEOL FEG case, where no beam-current getter
    exists at all.
    """
    current = state.get("probe_current")
    dwell = state.get("dwell_time")
    rate = _electron_rate(current)

    if current is None:
        management = (
            "dose not derived: beam current unavailable from this instrument"
        )
    elif dwell is None:
        management = (
            "dose not derived: beam current known but per-pixel dwell time "
            "unavailable"
        )
    else:
        management = (
            "electron rate derived from probe_current; dose_rate requires a "
            "beam area, which is an acquisition parameter and not instrument "
            "state"
        )

    # Where the current came from, carried beside the number it qualifies.
    #
    # On JEOL there is no accessor for beam current at the specimen, so the
    # value is a constant stated by the operator under named conditions. A
    # reader must be able to tell that from a measurement — the emission-current
    # mistake was exactly a plausible number in the right field with nothing
    # saying where it came from, and it survived for months.
    provenance = state.get("probe_current_provenance")
    if provenance:
        management = "%s  [probe_current provenance: %s]" % (management, provenance)

    return {
        "dose_rate": None,  # NXem 1/(angstrom^2 s) — needs an area, see above
        "dose_management": management,
        "electron_rate_per_s": rate,
        "probe_current": current,
        "probe_current_provenance": provenance,
        "dwell_time": dwell,
    }


def add_fluence(snapshot: dict[str, Any], pixel_size_m: float | None) -> dict[str, Any]:
    """Fill the dose block's area-dependent terms, in place, once one is known.

    ``_dose_block`` runs at snapshot time and deliberately leaves these empty:
    it describes *instrument state*, and the scanned area is an acquisition
    parameter the instrument does not report. The pixel size only exists once a
    frame comes back, carrying its own calibration.

    Two quantities, and they are not interchangeable:

    * ``dose_rate`` — NXem's field, typed 1/(angstrom^2 s). A *rate*: how fast
      the specimen is being irradiated while the beam sits on a pixel.
    * ``fluence_per_pixel`` — the accumulated electrons per unit area a pixel
      actually received, i.e. the rate times the dwell. This is what damage
      arguments are usually made in, and what was asked for.

    Both are only as good as ``probe_current``, which on JEOL is currently an
    operator-supplied constant. The provenance string travels with them.
    """
    dose = snapshot.get("dose") or {}
    rate = dose.get("electron_rate_per_s")
    dwell = dose.get("dwell_time")

    if not pixel_size_m or rate is None:
        return snapshot

    # Angstroms, because that is the unit NXem types dose_rate in. Converting
    # here rather than at the point of use keeps the stored number and its
    # declared unit together.
    pixel_area_a2 = (float(pixel_size_m) * 1e10) ** 2
    if pixel_area_a2 <= 0:
        return snapshot

    dose["pixel_area_angstrom2"] = pixel_area_a2
    dose["dose_rate"] = rate / pixel_area_a2
    if dwell:
        dose["fluence_per_pixel_per_angstrom2"] = (rate * float(dwell)) / pixel_area_a2

    dose["dose_management"] = (
        "dose_rate and per-pixel fluence derived from probe_current, dwell "
        "time and the acquired pixel size"
        + (
            "  [probe_current provenance: %s]" % dose["probe_current_provenance"]
            if dose.get("probe_current_provenance")
            else ""
        )
    )
    snapshot["dose"] = dose

    # Recompute the null list. It was built by acquisition_snapshot before the
    # pixel size existed, so without this it goes on reporting dose_rate as
    # missing from an archive that now contains it.
    #
    # A stale null list is worse than an incomplete one: the list is the
    # archive's own statement of what it could not determine, and one that
    # disagrees with the data beside it is the same class of defect as every
    # other found this week — a summary that reads plausibly and is wrong.
    snapshot["nulls"] = _collect_nulls(snapshot)
    return snapshot


def _stage_block(microscope: object) -> dict[str, Any]:
    if not isinstance(microscope, Tiltable):
        return {
            "x": None, "y": None, "z": None, "alpha": None, "beta": None,
            "_unavailable": "microscope does not implement Tiltable",
        }
    pos = microscope.get_stage_position()
    return {
        "x": pos.x, "y": pos.y, "z": pos.z, "alpha": pos.alpha, "beta": pos.beta,
        "units": {"x": "m", "y": "m", "z": "m", "alpha": "rad", "beta": "rad"},
    }


def _sample_block(
    sample_id: str, sample_source: SampleSource
) -> dict[str, Any]:
    from .sample import OPTIONAL_SAMPLE_FIELDS, UNKNOWN

    fetched = sample_source.fetch(sample_id)
    block: dict[str, Any] = {
        "identifier_sample": sample_id,
        "identifier_sample_type": SAMPLE_ID_TYPE,
        "identifier_parent": parent_sample_id(sample_id),
    }
    for field in REQUIRED_SAMPLE_FIELDS:
        block[field] = fetched.get(field)

    # Anything else the source offered — description carries supplier and lot
    # for a commercial specimen, which is what identifies it.
    for field in OPTIONAL_SAMPLE_FIELDS:
        if field in fetched and fetched[field] is not None:
            block[field] = fetched[field]

    # Fall back to what the identifier already states. The sample source is the
    # authority and is never overridden; this only fills a field it left empty.
    # Both are NXem-required, and both were being written as null while the
    # answer sat inside the sample id — which is why every archive produced so
    # far failed validation on two counts.
    #
    # **UNKNOWN is an answer and stops the fallback.** `None` means the source
    # had nothing to say; UNKNOWN means it looked and there is no such value.
    # A commercially obtained specimen has no preparation date — nobody
    # prepared it — and reading the identifier's date into the field would put
    # a claim in the archive that nobody can support. It becomes an explicit
    # null instead, and appears in `unavailable_fields` with everything else
    # the instrument could not report.
    reasons: dict[str, str] = {}
    for field in ("preparation_date", "atom_types"):
        if block.get(field) is UNKNOWN:
            # Becomes an ordinary null, and so is listed in
            # `unavailable_fields` with everything else that could not be
            # supplied. No parallel bookkeeping: one mechanism for "absent",
            # whatever the reason.
            block[field] = None
            reasons[field] = "declared unknown by the sample source"
        elif block.get(field) is None:
            block[field] = (
                preparation_date_for_sample_id(sample_id)
                if field == "preparation_date"
                else atom_types_for_sample_id(sample_id)
            )
            if block[field] is None:
                reasons[field] = (
                    "not supplied by the sample source and not stated by the "
                    "sample identifier"
                )
    # Kept with the block it explains, like the stage block's. The leading
    # underscore keeps it out of the null list and out of the NXsample group.
    if reasons:
        block["_unavailable"] = reasons
    return block


def _collect_nulls(snapshot: dict[str, Any]) -> list[str]:
    """Every ``None`` leaf, as a dotted path. Sorted, so diffs are readable."""
    nulls: list[str] = []

    def walk(node: Any, path: str) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key.startswith("_") or key == "units":
                    continue
                walk(value, f"{path}.{key}" if path else str(key))
        elif node is None:
            nulls.append(path)

    walk(snapshot, "")
    return sorted(nulls)


#: Written when nothing says why a field is empty. Explicit, so a reader can
#: tell "no reason was reported" from a reason that was lost on the way.
NO_REASON = "no reason reported"


def unavailable_reason(snapshot: dict[str, Any], path: str) -> str:
    """Why the null at dotted *path* has no value.

    Reasons live in three places, checked nearest first: the ``_unavailable``
    entry of the block the field sits in (stage, sample), the snapshot-wide
    ``unavailable_reasons`` (instrument state, screen, site), and, for dose, its
    ``dose_management`` string. The snapshot-wide table is keyed by full path
    where nimbus added the reason and by leaf name where a server supplied it,
    so both are tried.
    """
    parent_path, _, leaf = path.rpartition(".")
    parent: Any = snapshot
    for key in parent_path.split(".") if parent_path else ():
        parent = parent.get(key) if isinstance(parent, dict) else None
    local = parent.get("_unavailable") if isinstance(parent, dict) else None
    if isinstance(local, str):
        return local
    if isinstance(local, dict) and local.get(leaf):
        return str(local[leaf])

    reasons = snapshot.get("unavailable_reasons") or {}
    why = reasons.get(path) or reasons.get(leaf)
    if why:
        return str(why)

    if parent_path == "dose":
        management = (snapshot.get("dose") or {}).get("dose_management")
        if management:
            return str(management)
    return NO_REASON


def acquisition_snapshot(
    microscope: object,
    *,
    sample_id: str,
    sample_source: SampleSource | None = None,
    vendor: str | None = None,
) -> dict[str, Any]:
    """Describe the instrument at this moment.

    ``vendor`` selects the frozen convention block. It is **derived from the
    microscope** when not given: the default used to be the literal ``"tfs"``,
    and no experiment ever passed anything else, so a JEOL acquisition would
    have been archived under the TFS conventions — with sign conventions that
    were never measured on it, and nothing downstream able to detect the
    mismatch.

    ``sample_id`` is validated before anything else, so a malformed identifier
    fails before the instrument is touched rather than after an acquisition has
    been paid for.

    The returned dict is deliberately plain data — no numpy, no dataclasses —
    so it serialises into any container Phase 2B chooses without a conversion
    step.
    """
    validate_sample_id(sample_id)

    # Said once, at the single point every run passes through, and never
    # enforced: the institute code records where the specimen was PREPARED, so
    # a sample from a collaborating site legitimately keeps its own code. But
    # an unguarded prefix also means a typo attributes an archive to an
    # institute that does not exist, silently and permanently.
    foreign = foreign_institute(sample_id)
    if foreign:
        print(
            f"[NOTE] sample id says {foreign!r}; this site is "
            f"{institute_code()!r}. Correct if the specimen was prepared "
            "elsewhere — otherwise the archive will name the wrong institute."
        )

    vendor = vendor if vendor is not None else vendor_for(microscope)
    source = sample_source if sample_source is not None else NullSampleSource()

    # Timestamp first: it dates the reads that follow, and taking it after
    # would date them optimistically.
    timestamp = _utc_now_iso()

    if isinstance(microscope, InstrumentState):
        state = microscope.get_instrument_state()
        unavailable = dict(state.pop("_unavailable", {}) or {})
    else:
        state = empty_state()
        unavailable = {
            field: "microscope does not implement InstrumentState"
            for field in INSTRUMENT_STATE_FIELDS
        }

    # Gated on ScreenReadable, not ScreenControl: an instrument that can report
    # the screen but must not move it (JEOL, where SetScreen is excluded on
    # safety grounds) can still supply this, and recording it as unavailable
    # would be a false statement in the archive.
    screen = None
    if isinstance(microscope, ScreenReadable):
        screen = str(microscope.get_screen_position())
    else:
        unavailable["screen_position"] = (
            "microscope does not implement ScreenReadable"
        )

    # Every lens with its FLC state and every alignment deflector, as raw DAC
    # integers. Same round of reads as the state above, so one event's optics
    # and its instrument state describe the same moment. An instrument without
    # OpticsControl records why, rather than leaving the reader to guess.
    optics_state = None
    if isinstance(microscope, OpticsControl):
        try:
            optics_state = microscope.get_optics_state()
            for key, why in (optics_state.pop("unavailable", None) or {}).items():
                unavailable[f"optics_state.{key}"] = why
        except Exception as exc:  # noqa: BLE001 - one failed read must not cost the acquisition
            unavailable["optics_state"] = (
                f"get_optics_state failed: {type(exc).__name__}: {exc}"
            )
    else:
        unavailable["optics_state"] = "microscope does not implement OpticsControl"

    snapshot: dict[str, Any] = {
        "timestamp_utc": timestamp,
        "conventions_version": CONVENTIONS_VERSION,
        # Where the measurement happened, as distinct from where the specimen
        # was prepared (which the sample id carries). Both are needed: a
        # specimen that travelled between sites was previously indistinguishable
        # from one that did not.
        "measured_at_institute": institute_code(),
        "instrument_location": instrument_location(),
        "vendor": vendor,
        # NXem requires fabrication/model. Nothing set this before, so every
        # archive declared its instrument "unknown".
        "instrument_model": model_for(microscope),
        "sample": _sample_block(sample_id, source),
        "instrument_state": {name: state.get(name) for name in INSTRUMENT_STATE_FIELDS},
        "stage_position": _stage_block(microscope),
        "optics_state": optics_state,
        "screen_position": screen,
        # Read off the acquired array where one exists; this is the configured
        # value, which is why acquire-time frames carry their own rot90_k.
        "rot90_k": rot90_k_for(microscope),
        "dose": _dose_block(state),
        "conventions": conventions_for(vendor),
    }

    if snapshot["instrument_location"] is None:
        unavailable["instrument_location"] = (
            f"not configured at this site ({INSTRUMENT_LOCATION_ENV_VAR} is unset)"
        )

    snapshot["unverified_conventions"] = unverified_fields(vendor)
    snapshot["unavailable_reasons"] = unavailable
    snapshot["nulls"] = _collect_nulls(snapshot)
    return snapshot


def acquisition_metadata(
    microscope: object,
    *,
    sample_id: str,
    parameters: dict[str, Any],
    sample_source: SampleSource | None = None,
    vendor: str | None = None,
    elements: list[str] | str | None = None,
    note: str | None = None,
) -> dict[str, Any]:
    """A snapshot plus the parameters that produced it.

    This is what the experiments write. The two halves stay separated on
    purpose: ``parameters`` is what we *asked for*, everything else is what the
    instrument *was actually doing*. Before Phase 1 the archives held only the
    first half and called it metadata, which is why a dwell time was
    recoverable from an archive but the defocus it was taken at was not.

    ``note`` is a **third** category and is kept out of both: an operator's
    assertion about the run, which nothing in the package measured or requested.
    It is free text and must never be parsed — "focused, 4.0M" in a note does
    not make the magnification readable, and the moment anything reads it back
    as data the distinction the other two halves exist to preserve is gone.

    Call it once per saved acquisition, not once per run: in a tilt series the
    stage, focus and thermal state differ at every step, so a single snapshot
    reused across steps would describe only the first one.
    """
    snapshot = acquisition_snapshot(
        microscope,
        sample_id=sample_id,
        sample_source=sample_source,
        vendor=vendor,
    )
    # Who ran it. Read from the environment rather than passed through every
    # experiment, because it is session state like the data root — see
    # ``metadata/operator.py`` for why it is emphatically NOT taken from the
    # login name.
    #
    # Set here rather than in ``acquisition_snapshot`` so the warning fires on
    # the path that actually archives, not on every internal snapshot a
    # workflow happens to take.
    operator = current_operator()
    if operator:
        snapshot["operator"] = operator

    snapshot["parameters"] = parameters
    # Normalised here rather than at each entry point, so every caller agrees
    # on what an empty note means. Whitespace-only is absence: a key holding ""
    # would claim the operator wrote something down when they did not.
    if note is not None and note.strip():
        snapshot["note"] = note.strip()
    # Which elements this acquisition was configured to look for. Distinct from
    # the sample's composition: EDS cannot find an element nobody set it to
    # seek, so "absent" and "unsought" must stay distinguishable. Defaults to
    # the sample composition when the operator does not narrow it.
    if elements is not None:
        snapshot["elements"] = elements
    return snapshot


def null_report(snapshot: dict[str, Any]) -> str:
    """Human-readable account of what this snapshot could not determine.

    Phase 1's deliverable is not only the snapshot but the list of what is
    still missing, because that list is what the JEOL mapping work has to
    close. Printing it after a run is cheaper than reading a dict.
    """
    lines = [
        f"snapshot {snapshot['timestamp_utc']}  "
        f"({snapshot['conventions_version']}, vendor={snapshot['vendor']})",
        "",
        f"{len(snapshot['nulls'])} field(s) with no value:",
    ]
    for path in snapshot["nulls"]:
        lines.append(f"  {path}  <- {unavailable_reason(snapshot, path)}")

    unverified = snapshot.get("unverified_conventions", [])
    if unverified:
        lines += [
            "",
            f"{len(unverified)} convention(s) not yet validated on hardware:",
        ]
        lines += [f"  {path}" for path in unverified]
    return "\n".join(lines)
