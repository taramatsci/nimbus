"""The lab's measured reciprocal calibrations for diffraction cameras.

    export NIMBUS_ED_CALIBRATION_FILE=/scratch/nimbus_site_files/ed_calibration.json
    nimbus ed-calibration add --camera TVCAM_B --camera-length 300mm \
        --illumination STEM --cm 8000 --scale 0.000614 --unit 1/A
    nimbus ed-calibration list

**Keyed by CM as well as camera length** (since 2.2.1). The condenser mini
lens changes the reciprocal scale at a fixed nominal camera length: on the
F200 at 80 mm, 0.0609 nm⁻¹/px at CM 0x8000 against 0.0660 at CM 0, 8.5 %
(2026-12-11). Before 2.2.1 one entry was applied at every CM. CL3 is not in
the key: after the alignment it stays fixed for that CM, and focusing goes
back to OLf.

**Why this is a file and not a number the instrument reports.** FEMTUS draws a
scalebar on a diffraction pattern, so it knows the reciprocal scale — but it
does not persist one. Measured 2026-09-02, in both ``ImageFormingMode: MAG``
and ``DIFF``, every ``CalibrationCoefficients`` block on the worksheet reported
``{Scale: 216663, Unit: Nanometer}``: the sensor's pixels-per-metre, real space,
unchanged by mode. The scalebar is computed at display time and thrown away.

So the number has to be measured against a standard — polycrystalline gold,
whose ring d-spacings are known — and it has to be measured **per camera
length**, because those are discrete lens settings that do not scale linearly.
Hence a file keyed by camera length rather than a single value.

**Nothing here guesses.** A camera length with no entry yields ``None``, the
archive gets bare index axes, and ``nxem.build._image_2d`` already handles that
exactly as it does an uncalibrated spectrum. A derived-from-nominal value would
be present, correctly typed, plausible and wrong.

Not under ``NIMBUS_DATA_ROOT``: that may be per-user, and a calibration is a
property of the instrument, not of whoever is sitting at it.
"""

from __future__ import annotations

import json
import os
import re
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

#: Where the lab's calibrations live. Defaults beside the material list, so a
#: site that has set ``NIMBUS_MATERIALS_FILE`` needs no further configuration —
#: the same derivation ``metadata.operator.users_path`` uses.
CALIBRATION_FILE_ENV_VAR = "NIMBUS_ED_CALIBRATION_FILE"

#: Accepted spellings of a reciprocal unit, and the factor that takes a value
#: **to** inverse nanometres.
#:
#: **1 Å⁻¹ = 10 nm⁻¹, so an inverse-angstrom value multiplies by ten.** Stated
#: because getting it backwards is a factor-of-100 error in d-spacing and the
#: result still looks like a diffraction pattern. This package has already lost
#: sessions to a unit that was assumed rather than declared — see the EDS
#: ``DwellTime`` microseconds-vs-milliseconds question — so the unit is required
#: at entry and never inferred from the magnitude.
UNIT_TO_INV_NM: dict[str, float] = {
    "1/nm": 1.0, "nm-1": 1.0, "nm^-1": 1.0, "/nm": 1.0, "inv_nm": 1.0,
    "1/a": 10.0, "a-1": 10.0, "a^-1": 10.0, "/a": 10.0, "inv_a": 10.0,
    "1/angstrom": 10.0, "angstrom-1": 10.0,
}

#: The unit everything is stored and returned in. ``DiffractionFrame`` names its
#: field ``pixel_to_inv_nm`` and ``nxem.build._image_2d`` writes ``1/nm``
#: literally, so storing anything else here would make the field name a lie.
STORED_UNIT = "1/nm"

_CAMERA_LENGTH_RE = re.compile(r"^\s*([0-9]*\.?[0-9]+)\s*(mm|cm|m)?\s*$", re.I)

#: Camera, length, binning, illumination and CM already warned about, so a
#: series of fifty patterns at an uncalibrated setting warns once rather than
#: fifty times. Each is part of the key because changing it is a different miss.
_WARNED: set[tuple[str, int, str, str, str]] = set()

#: The CM key of an entry recorded before CM was part of the key, and of a
#: pattern whose CM could not be read.
#:
#: **It matches nothing**, unlike an unknown binning or illumination, which
#: match their own kind. CM moves the scale by several percent, so two unknown
#: CMs are not the same lens setting. An old entry applies again once
#: ``nimbus ed-calibration migrate`` gives it the CM it was measured at.
UNKNOWN_CM = "unknown"


def reset_warning_state() -> None:
    """Forget which lengths have been warned about. For tests."""
    _WARNED.clear()


#: Beyond this a "camera length" is a typo, not a lens setting. A metre is
#: already long for a TEM; a hundred is not a number anyone means.
_MAX_PLAUSIBLE_MM = 100_000


def parse_camera_length_mm(text: str) -> int:
    """Operator input -> integer millimetres. ``"300mm"``, ``"30cm"``, ``"0.3m"``.

    **A bare number here means millimetres**, because that is what somebody
    typing ``--camera-length 300`` at a prompt means. The instrument's own
    value is metres and goes through :func:`metres_to_mm` instead — these are
    two different conventions and one function that guessed between them by
    argument type read ``300`` as 300 metres.

    **Integer millimetres is the key on purpose.** Camera lengths are discrete
    lens settings and the instrument reports them that way — ``GetMagValue`` in
    DIFF returned ``[1500, 'mm', '1500 mm']`` on 2026-08-31 — so rounding to mm
    makes lookup exact. Keying on a float in metres would need a tolerance, and
    a tolerance is a decision about when two camera lengths are the same lens
    setting, which is not a decision this module can make.
    """
    match = _CAMERA_LENGTH_RE.match(str(text))
    if not match:
        raise ValueError(
            f"camera length {text!r} is not a length. Give millimetres, "
            "centimetres or metres: 300mm, 30cm, 0.3m. A bare number is "
            "read as millimetres."
        )
    value, unit = float(match.group(1)), (match.group(2) or "mm").lower()
    millimetres = value * {"mm": 1.0, "cm": 10.0, "m": 1000.0}[unit]
    return _checked_mm(millimetres, text)


def metres_to_mm(camera_length_m: float) -> int:
    """The instrument's ``camera_length_m`` -> the integer-millimetre key.

    Separate from :func:`parse_camera_length_mm` and deliberately not merged
    with it: this side is unambiguously metres because
    ``DiffractionFrame.camera_length_m`` says so, and the operator side is
    unambiguously millimetres because that is what people type. Only the
    combination is ambiguous.
    """
    return _checked_mm(float(camera_length_m) * 1000.0, f"{camera_length_m} m")


def _checked_mm(millimetres: float, original) -> int:
    if millimetres <= 0:
        raise ValueError(f"camera length {original!r} must be greater than zero")
    if millimetres > _MAX_PLAUSIBLE_MM:
        raise ValueError(
            f"camera length {original!r} is {millimetres:g} mm, which is not a "
            "lens setting. Did you mean millimetres? A bare number is read as "
            "millimetres and the instrument's own value is metres."
        )
    return int(round(millimetres))


def to_inv_nm(value: float, unit: str) -> float:
    """A scale in the operator's unit -> inverse nanometres.

    Refuses an unknown unit rather than assuming one. The whole point of asking
    for the unit is that the value alone cannot tell you: 0.006 is a plausible
    per-pixel step in either nm⁻¹ or Å⁻¹.
    """
    key = str(unit).strip().lower().replace(" ", "")
    if key not in UNIT_TO_INV_NM:
        raise ValueError(
            f"unit {unit!r} is not a reciprocal unit this understands. Use one "
            f"of: {', '.join(sorted(set(UNIT_TO_INV_NM)))}"
        )
    scale = float(value)
    if scale <= 0:
        raise ValueError("a reciprocal scale must be greater than zero")
    return scale * UNIT_TO_INV_NM[key]


def binning_key(binning: tuple[int, int] | None) -> str:
    """``(2, 2)`` -> ``"2x2"``; ``None`` -> ``"unknown"``.

    **Unknown is its own key, not 1x1.** A camera that does not report binning
    has not told us it is unbinned, and matching such a pattern against a 1x1
    calibration would be assuming the one thing that cannot be assumed: binning
    multiplies the effective pixel pitch, so it multiplies the reciprocal
    scale.
    """
    if not binning:
        return "unknown"
    return f"{int(binning[0])}x{int(binning[1])}"


def cm_key(value: int | None) -> str:
    """The CM lens's DAC value -> its key. ``0x8000`` -> ``"0x8000"``; ``None`` -> unknown.

    The raw 16-bit value, whether CM is under free lens control or following
    its preset: the excitation is what forms the pattern, and the FLC dialogue
    and ``get_optics_state`` both report it either way.
    """
    if value is None:
        return UNKNOWN_CM
    if isinstance(value, bool) or int(value) != value or not 0 <= int(value) <= 0xFFFF:
        raise ValueError(f"CM {value!r} is not a 16-bit DAC value (0 to 0xFFFF)")
    return f"0x{int(value):04X}"


def parse_cm(text: str | int) -> int:
    """Operator input -> the CM DAC value. **Always hexadecimal**: ``8000``, ``0x8000``.

    Hexadecimal because that is how the FLC dialogue and the operator write it:
    "CM 8000" means 0x8000. A decimal reading of the same digits (0x1F40) is a
    different lens setting, and nothing downstream would notice.
    """
    if isinstance(text, int) and not isinstance(text, bool):
        cm_key(text)
        return int(text)
    cleaned = str(text).strip().lower()
    if cleaned.startswith("cm"):
        cleaned = cleaned[2:].strip()
    digits = cleaned[2:] if cleaned.startswith("0x") else cleaned
    if not digits or any(ch not in "0123456789abcdef" for ch in digits):
        raise ValueError(
            f"CM {text!r} is not a hexadecimal DAC value. Give it as the FLC dialogue "
            "shows it: 8000 or 0x8000 (both mean 0x8000)."
        )
    value = int(digits, 16)
    cm_key(value)
    return value


#: The probe-mode names ``GetProbeMode`` reports, from one table.
PROBE_MODES = ("TEM", "EDS", "NBD", "CBD")

#: Every illumination key a calibration can be stored under.
ILLUMINATIONS = ("STEM",) + tuple(f"TEM/{m}" for m in PROBE_MODES) + ("TEM/unknown", "unknown")


def illumination_key(imaging_mode: str | None, probe_mode_raw: Any = None) -> str:
    """The illumination a pattern was formed under, as a calibration key.

    **Why it is in the key** (automation brief, Part 7 "Probe mode, and NBD"):
    the convergence and the lens settings that form the pattern differ between
    illuminations, so a reciprocal scale measured under one is not known to
    hold under another, and nothing recorded which one an entry was measured
    with until 2026-11-22.

    - ``"STEM"``: STEM, any probe. Probe mode is not part of it, because on the
      F200 ``GetProbeMode`` read ``[0, 'TEM']`` in STEM ALIGN and MAG alike
      (2026-08-11, 2026-11-16): it does not describe STEM illumination.
    - ``"TEM/<mode>"``: TEM with the probe mode read cleanly (TEM, EDS, NBD,
      CBD); ``"TEM/unknown"`` when it was not.
    - ``"unknown"``: the imaging mode was not read (an older server, a failed
      read, an entry written before the key existed). **Its own key, never
      relabelled** -- the ``binning_key`` rule: likely is not measured.
    """
    mode = str(imaging_mode or "").strip().upper()
    if mode == "STEM":
        return "STEM"
    if mode != "TEM":
        return "unknown"
    name = None
    if isinstance(probe_mode_raw, (list, tuple)) and len(probe_mode_raw) >= 2:
        try:
            index, name = int(probe_mode_raw[0]), str(probe_mode_raw[1]).strip().upper()
        except (TypeError, ValueError):
            name = None
        else:
            # Both halves must agree with the one table, or the read is not trusted.
            if not (0 <= index < len(PROBE_MODES) and PROBE_MODES[index] == name):
                name = None
    return f"TEM/{name}" if name in PROBE_MODES else "TEM/unknown"


def parse_illumination(text: str) -> str:
    """Operator input -> a key. ``stem``, ``tem/nbd``, ``TEM-NBD``, ``unknown``."""
    cleaned = str(text).strip().upper().replace("-", "/").replace(":", "/")
    if cleaned == "UNKNOWN":
        return "unknown"
    if cleaned == "TEM/UNKNOWN":
        return "TEM/unknown"
    if cleaned in ILLUMINATIONS:
        return cleaned
    raise ValueError(
        f"illumination {text!r} is not one of {', '.join(ILLUMINATIONS)}. STEM for any "
        "STEM pattern (the 4D-STEM route); TEM/<probe mode> for TEM diffraction."
    )


def _is_entry(node: Any) -> bool:
    return isinstance(node, dict) and "scale_inv_nm" in node


def _normalised(store: dict[str, Any]) -> dict[str, Any]:
    """Old files stop at binning or at illumination; read them as five levels.

    ``camera -> length -> binning -> illumination -> cm -> entry``. A file from
    before 2026-11-22 stops at binning, and its entries read as illumination
    ``unknown``. A file from before 2.2.1 stops at illumination, and its
    entries read as CM ``unknown``. Neither is relabelled: likely is not
    measured.
    """
    for lengths in store.values():
        for binnings in lengths.values():
            for key, node in list(binnings.items()):
                if _is_entry(node):
                    node = binnings[key] = {"unknown": {**node, "illumination": "unknown"}}
                for lit, leaf in list(node.items()):
                    if _is_entry(leaf):
                        node[lit] = {UNKNOWN_CM: {**leaf, "cm": UNKNOWN_CM}}
    return store


def _entries(store: dict[str, Any]):
    """Every entry as ``(camera, length, binning, illumination, cm, entry)``."""
    for camera, lengths in store.items():
        for length, binnings in lengths.items():
            for binning, lits in binnings.items():
                for lit, cms in lits.items():
                    for cm, entry in cms.items():
                        yield camera, length, binning, lit, cm, entry


def _write_store(path: Path, store: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(store, indent=2, sort_keys=True), encoding="utf-8")


def calibration_path() -> Path | None:
    """Where the calibrations live, or ``None`` when no site is configured."""
    explicit = (os.environ.get(CALIBRATION_FILE_ENV_VAR) or "").strip()
    if explicit:
        return Path(explicit).expanduser()

    from .conventions import MATERIALS_FILE_ENV_VAR

    materials = (os.environ.get(MATERIALS_FILE_ENV_VAR) or "").strip()
    if materials:
        return Path(materials).expanduser().parent / "ed_calibration.json"
    return None


def read_calibrations() -> dict[str, dict[str, Any]]:
    """Everything on file, ``{camera: {length_mm: {binning: {illumination: {cm: entry}}}}}``.

    A missing file is not an error: a lab that has never calibrated a camera is
    in a legitimate state, and every pattern it takes is honestly uncalibrated.
    """
    path = calibration_path()
    if path is None or not path.exists():
        return {}
    try:
        return _normalised(json.loads(path.read_text(encoding="utf-8")))
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"{path} is not readable as JSON ({exc}). Fix or remove it — a "
            "damaged calibration file must not be silently ignored, because "
            "the consequence is patterns that quietly lose their axes."
        ) from exc


def write_calibration(
    camera: str,
    camera_length_mm: int,
    *,
    binning: tuple[int, int] | None = None,
    illumination: str = "unknown",
    cm: int,
    scale_inv_nm: float,
    entered_value: float,
    entered_unit: str,
    sensor_pitch_m: float | None = None,
    image_shape: tuple[int, int] | None = None,
    note: str | None = None,
) -> Path:
    """Record one measured calibration, returning where it was written.

    ``entered_value`` and ``entered_unit`` are kept alongside the converted
    number. If the conversion here is ever found to be wrong, what the operator
    actually measured is still on file and every entry can be recomputed;
    storing only the result would make that impossible.

    ``cm`` is the CM lens's DAC value when the standard was measured, and it is
    required: an entry without one would apply to nothing.
    """
    key = cm_key(parse_cm(cm))
    path = calibration_path()
    if path is None:
        raise RuntimeError(
            f"No calibration file configured. Set {CALIBRATION_FILE_ENV_VAR}, "
            "or set NIMBUS_MATERIALS_FILE so it can sit beside that."
        )

    store = read_calibrations()
    entry = {
        "scale_inv_nm": float(scale_inv_nm),
        "unit": STORED_UNIT,
        "entered_value": float(entered_value),
        "entered_unit": str(entered_unit),
        "measured_utc": datetime.now(timezone.utc).isoformat(),
    }
    # The geometry the calibration was measured under. Not part of the key —
    # binning is set but never read back on this instrument, so it cannot be
    # keyed on — but recorded so a later lookup can say "this was calibrated
    # with a different readout" instead of silently applying the wrong number.
    if sensor_pitch_m is not None:
        entry["sensor_pitch_m"] = float(sensor_pitch_m)
    if image_shape is not None:
        entry["image_shape"] = [int(image_shape[0]), int(image_shape[1])]
    if note:
        entry["note"] = str(note)

    illumination = parse_illumination(illumination)
    entry["binning"] = binning_key(binning)
    entry["illumination"] = illumination
    entry["cm"] = key
    (store.setdefault(str(camera), {})
          .setdefault(str(int(camera_length_mm)), {})
          .setdefault(binning_key(binning), {})
          .setdefault(illumination, {}))[key] = entry
    _write_store(path, store)
    return path


def entries_without_cm() -> list[tuple[str, str, str, str, dict[str, Any]]]:
    """Entries recorded before CM was in the key: ``(camera, length, binning, illumination, entry)``.

    They apply to nothing until :func:`assign_cm` gives each one its CM.
    """
    return [(camera, length, binning, lit, entry)
            for camera, length, binning, lit, cm, entry in _entries(read_calibrations())
            if cm == UNKNOWN_CM]


def assign_cm(camera: str, camera_length_mm: int, binning: str, illumination: str,
              cm: int | str) -> Path:
    """Give an entry recorded before 2.2.1 the CM it was measured at.

    The one-off migration. The operator states the CM; it is never inferred,
    not even from the entry's note. The entry moves from CM ``unknown`` to
    ``cm`` and records that it was assigned afterwards and when. Refused if
    there is no such entry, or if an entry already sits at that CM: two
    measurements of one setting are for the operator to choose between.
    """
    path = calibration_path()
    if path is None:
        raise RuntimeError(f"No calibration file configured. Set {CALIBRATION_FILE_ENV_VAR}.")
    store = read_calibrations()
    lit = parse_illumination(illumination)
    key = cm_key(parse_cm(cm))
    cms = (((store.get(str(camera)) or {}).get(str(int(camera_length_mm))) or {})
           .get(str(binning)) or {}).get(lit)
    where = f"{camera} at {int(camera_length_mm)} mm, binning {binning}, illumination {lit}"
    if not cms or UNKNOWN_CM not in cms:
        raise ValueError(f"no entry without a CM for {where}")
    if key in cms:
        raise ValueError(f"{where} already has an entry at CM {key}; remove one by hand "
                         "and run this again")
    entry = cms.pop(UNKNOWN_CM)
    entry["cm"] = key
    entry["cm_assigned_utc"] = datetime.now(timezone.utc).isoformat()
    entry["cm_source"] = "assigned by the operator in the 2.2.1 migration"
    cms[key] = entry
    _write_store(path, store)
    return path


def lookup(
    camera: str | None,
    camera_length_m: float | None,
    *,
    binning: tuple[int, int] | None = None,
    illumination: str = "unknown",
    cm: int | None = None,
    sensor_pitch_m: float | None = None,
    image_shape: tuple[int, int] | None = None,
    warn: bool = True,
) -> tuple[float | None, str | None]:
    """``(pixel_to_inv_nm, calibration_source)`` for this camera, length and CM.

    ``(None, None)`` when there is no entry, which is the honest answer and the
    one the archive already handles: ``nxem.build._image_2d`` writes bare index
    axes when the scale is absent.

    **Never falls back to a nearby camera length or CM.** Two settings that
    differ are two different lens configurations, and borrowing one for the
    other would put a wrong reciprocal axis on a pattern with nothing to mark
    it. ``cm=None`` (not read) matches nothing; see ``UNKNOWN_CM``.
    """
    if not camera or camera_length_m is None:
        return None, None

    try:
        millimetres = metres_to_mm(camera_length_m)
    except (ValueError, TypeError):
        return None, None

    at_length = (read_calibrations().get(str(camera)) or {}).get(str(millimetres)) or {}
    wanted = binning_key(binning)
    lit = illumination if illumination in ILLUMINATIONS else "unknown"
    try:
        wanted_cm = cm_key(cm)
    except (TypeError, ValueError):
        wanted_cm = UNKNOWN_CM
    at_key = (at_length.get(wanted) or {}).get(lit) or {}
    entry = None if wanted_cm == UNKNOWN_CM else at_key.get(wanted_cm)
    if entry is None:
        if warn and (str(camera), millimetres, wanted, lit, wanted_cm) not in _WARNED:
            _WARNED.add((str(camera), millimetres, wanted, lit, wanted_cm))
            # Binning, illumination and CM are named because these are the
            # misses an operator is most likely to be surprised by: a 300 mm
            # entry exists, but at another binning, illumination or CM, and "no
            # calibration at 300 mm" would look like the file was lost.
            have = ", ".join(f"{b} {i} CM {c}" for b in sorted(at_length)
                             for i in sorted(at_length[b])
                             for c in sorted(at_length[b][i])) or "none"
            hint = ("" if lit != "unknown" else
                    " The illumination is 'unknown' because the server did not report "
                    "the imaging mode -- an older server; re-stage it.")
            if wanted_cm == UNKNOWN_CM:
                hint += (" The CM could not be read, and a calibration is never applied "
                         "without one.")
            if UNKNOWN_CM in at_key:
                hint += (" The entry on file for this setting was recorded before CM "
                         "was part of the key, so it applies to nothing until it is "
                         "given its CM: nimbus ed-calibration migrate.")
            warnings.warn(
                f"no ED calibration for {camera} at {millimetres} mm, binning "
                f"{wanted}, illumination {lit}, CM {wanted_cm}, so this pattern has "
                f"no reciprocal axis (on file at this length: {have}). Binning "
                "multiplies the pixel pitch, and the illumination and CM change how "
                "the pattern is formed, so another entry's scale does not apply."
                + hint +
                " The inputs are archived, so a calibration measured later still "
                "applies to this pattern. Add one with:\n\n"
                f"    nimbus ed-calibration add --camera {camera} "
                f"--camera-length {millimetres}mm --binning {wanted} "
                f"--illumination {lit} --cm "
                f"{wanted_cm[2:] if wanted_cm != UNKNOWN_CM else '<CM>'} "
                "--scale <value> --unit 1/A"
                "\n\nWarned once per camera, length, binning, illumination and CM.",
                RuntimeWarning,
                stacklevel=3,
            )
        return None, None

    # Applied, but not silently, when the readout geometry has changed since the
    # calibration was measured. A different crop or binning changes the
    # effective pixel pitch and therefore the scale; refusing outright would be
    # worse, because the operator may have deliberately recalibrated.
    _warn_geometry_drift(camera, millimetres, entry, sensor_pitch_m, image_shape)

    return float(entry["scale_inv_nm"]), "calibration_file"


def _warn_geometry_drift(camera, millimetres, entry, sensor_pitch_m, image_shape):
    """Say so when the camera is not set up as it was when calibrated."""
    recorded_pitch = entry.get("sensor_pitch_m")
    if (
        recorded_pitch and sensor_pitch_m
        and abs(float(recorded_pitch) - float(sensor_pitch_m)) / float(recorded_pitch)
        > 0.01
    ):
        warnings.warn(
            f"the ED calibration for {camera} at {millimetres} mm was measured "
            f"at a sensor pitch of {recorded_pitch:.4g} m, but this pattern "
            f"reports {sensor_pitch_m:.4g} m. Binning or the readout area has "
            "changed, so the reciprocal scale is probably wrong. Re-measure.",
            RuntimeWarning,
            stacklevel=4,
        )

    recorded_shape = entry.get("image_shape")
    if recorded_shape and image_shape and list(recorded_shape) != list(image_shape):
        warnings.warn(
            f"the ED calibration for {camera} at {millimetres} mm was measured "
            f"on a {recorded_shape[0]}x{recorded_shape[1]} readout, but this "
            f"pattern is {image_shape[0]}x{image_shape[1]}. The per-pixel scale "
            "does not carry across a change of readout size.",
            RuntimeWarning,
            stacklevel=4,
        )
