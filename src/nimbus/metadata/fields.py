"""The canonical instrument-state field set, and its NXem units.

One list, shared by the mock, the vendor clients, the snapshot and the tests,
so "which fields exist" cannot drift between them. Names and units are taken
from the ratified NXem application definition and its ``NXem_optical_system``
base class (``pynxtools`` 0.15.0) rather than invented, so the Phase 2B writer
maps them across without a translation table.

Adding a field here is the deliberate act: every implementation is expected to
return every key, using ``None`` where the instrument cannot supply it.
"""

from __future__ import annotations

from typing import Final

#: field name -> (NXem unit, short description)
#:
#: The unit column is not decoration. ``defocus`` is NX_LENGTH — metres — which
#: is precisely why a vendor exposing only a raw lens DAC cannot fill it
#: without a calibration, and why writing the DAC integer here would be wrong.
INSTRUMENT_STATE_SCHEMA: Final[dict[str, tuple[str, str]]] = {
    # --- NXem_optical_system ---
    "defocus": ("m", "Defocus. NX_LENGTH: a physical length, never a lens DAC."),
    "magnification": ("", "Magnification, dimensionless."),
    "camera_length": ("m", "Camera length; sets the ADF collection angles."),
    "semi_convergence_angle": ("rad", "Probe semi-convergence angle."),
    "field_of_view": ("m", "Scanned field of view."),
    "probe": ("", "Spot size / probe setting. Often an index, not a physical value."),
    "probe_current": (
        "A",
        "Beam current AT THE SPECIMEN. With dwell time and pixel area this "
        "gives dose. NOT the gun emission current: apertures and spot-size "
        "selection sit between them, so emission exceeds probe current by "
        "several orders of magnitude. Measured from screen current or a "
        "Faraday cup, never inferred from emission.",
    ),
    "emission_current": (
        "A",
        "Gun emission current, off the tip. A real quantity - it tracks gun "
        "health and stability - but not the beam current at the specimen, and "
        "useless for dose on its own.",
    ),
    "rotation": ("rad", "Scan raster rotation. NOT rot90_k, NOT rotation_centre."),
    # --- imaging mode ---
    #
    # NXem has NO term for either of these. Checked against the ratified
    # definition and NXem_optical_system's fifteen fields: the TEM/STEM
    # distinction is meant to be inferred from which components are configured.
    # That inference is not available to us, so both are written into the
    # ``nimbus`` NXcollection rather than into ``optics`` — a field under
    # ``optics`` would be minted a term_iri pointing at a concept that does not
    # exist, and a dangling IRI is worse than admitting there is not one.
    #
    # They are not optional detail. ``camera_length`` is a STEM quantity that
    # still reads in TEM, so a TEM acquisition without ``imaging_mode`` records
    # a camera length that means nothing, with nothing saying so.
    #
    # ``function_mode`` is worse than first assumed. On the F200 (2026-08-11),
    # ``GetFunctionMode()`` returned ``[0, 'MAG']`` in TEM and ``[2, 'MAG']``
    # in STEM — the **same name at different indices**, and PyJEM's own
    # documented STEM table calls index 2 ``SM-MAG``, not ``MAG``. So neither
    # half identifies the mode on its own: the index is mode-dependent, and the
    # name is not unique across modes *and* does not match the vendor's table.
    # Only the pair ``imaging_mode`` + ``function_mode`` is unambiguous, which
    # is why both are recorded and why neither is optional.
    "imaging_mode": ("", "TEM or STEM. Disambiguates function_mode, magnification and camera_length."),
    "function_mode": ("", "Imaging function by name. Meaningless without imaging_mode: 'MAG' occurs in both."),
    # Illumination mode (JEOL: TEM / EDS / NBD / CBD). No NXem term either, so
    # it goes beside imaging_mode in the ``nimbus`` collection. It is what sets
    # the convergence, so it is the context a diffraction pattern's
    # reciprocal scale depends on. Recorded only where its meaning is
    # established: on the F200 GetProbeMode() read [0, 'TEM'] while the column
    # was in STEM (2026-08-11), so in STEM it is unavailable with the raw
    # reading quoted in the reason, not archived as a value.
    "probe_mode": ("", "Illumination (probe) mode by name, e.g. TEM, NBD, CBD. Interpreted against imaging_mode."),
    # --- beam / column ---
    "high_tension": ("V", "Accelerating voltage."),
    "screen_current": (
        "A",
        "Fluorescent screen current. The usual route to probe current: with "
        "the beam in a hole the screen acts as a Faraday cup, so this is what "
        "a dose calculation should rest on.",
    ),
    # --- scan / detector ---
    "dwell_time": ("s", "Per-pixel dwell. With probe current this gives dose."),
    "detector_gain": ("", "HAADF detector gain; often an index."),
    "detector_offset": ("", "HAADF detector offset; often an index."),
    # --- EDS ---
    "eds_dead_time": ("%", "EDS dead time. A spectrum without it cannot be quantified."),
    "eds_input_count_rate": ("1/s", "EDS input count rate."),
    "eds_output_count_rate": ("1/s", "EDS output count rate."),
}

#: Stable ordering, for reproducible snapshots and readable diffs.
INSTRUMENT_STATE_FIELDS: Final[tuple[str, ...]] = tuple(INSTRUMENT_STATE_SCHEMA)


def units_for(field: str) -> str:
    """NXem unit string for *field*, or ``""`` if dimensionless."""
    return INSTRUMENT_STATE_SCHEMA[field][0]


def empty_state() -> dict[str, object]:
    """Every field, all ``None``.

    The starting point for any implementation: fill what the instrument can
    supply and leave the rest, so an unsupported field is an explicit null
    rather than a missing key. Callers can then tell "not supported" from
    "nobody looked".
    """
    return {name: None for name in INSTRUMENT_STATE_FIELDS}
