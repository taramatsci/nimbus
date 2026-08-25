"""On-scope discovery for both instruments' SDKs, as runnable blocks.

Two blocks live here: the Phase 3B JEOL ``[verify]`` checklist (needs PyJEM)
and the Spectra AutoScript survey A1–A5 (needs
``autoscript_tem_microscope_client``). Neither SDK exists on the other's PC,
so every check is gated per-SDK (``pyjem_only`` / ``autoscript_only``) and
the file as a whole needs at least one of them.

**These do not run anywhere by accident.** They need a vendor SDK importable
*and* ``NIMBUS_ONSCOPE=1`` in the environment, so a stray ``pytest`` on the
microscope PC does nothing. Everything below is also self-contained — imports
inside each test — so a block can be lifted straight into a scratch script if
you would rather not run pytest on that machine at all.

    # on the JEOL PC (PyJEM env) or the Spectra support PC (AutoScript env)
    set NIMBUS_ONSCOPE=1
    pytest tests/test_instrument_discovery.py -v -s

``-s`` matters: these *report* as much as they assert. The output is the
deliverable — paste it back and it settles the model class, the defocus
decision and the pixel-size accessor.

**Safety.** By default this file only ever *reads*. Nothing calls a setter,
nothing on the ``SAFETY.md`` DO NOT TOUCH list is touched, the stage does not
move and the beam is not blanked or parked. Two checks genuinely need more than
a read — one acquisition, one stage move — and they sit behind a second flag,
``NIMBUS_ONSCOPE_ACTIVE=1``, so first contact with a new instrument stays
passive. Run the read-only set first, read the output, then decide.

Expect some of these to fail. Several accessor names in
``servers/jeol/server.py`` are unverified guesses, and finding out which are
wrong is the point — an error here is a result, not a problem.
"""

from __future__ import annotations

import datetime
import json
import os
import pathlib
import traceback

try:
    import pytest

    _HAS_PYTEST = True
except ImportError:  # pragma: no cover - microscope PC may not have pytest
    # Asking for an install on a new instrument, in order to answer questions
    # about that instrument, is backwards. Without pytest the file still runs
    # as a plain script; these stubs are only enough for the decorators and
    # the module to import.
    _HAS_PYTEST = False

    class _PytestStub:
        class mark:
            @staticmethod
            def skipif(condition, reason=""):
                def decorate(func):
                    func._skip_if = (condition, reason)
                    return func

                return decorate

        @staticmethod
        def fixture(*a, **kw):
            def decorate(func):
                return func

            return decorate

        @staticmethod
        def skip(reason=""):
            print(f"    SKIPPED: {reason}")

        @staticmethod
        def importorskip(name, reason=""):
            import importlib

            return importlib.import_module(name)

    pytest = _PytestStub()  # type: ignore[assignment]

# --- findings collector --------------------------------------------------
#
# Every _report call appends here, and the whole lot is written out at the end
# as one file. Scattered prints interleaved with pytest output are awkward to
# copy back accurately; a single file is not.
FINDINGS: list[dict] = []
REPORT_PATH = pathlib.Path(
    os.environ.get("NIMBUS_ONSCOPE_REPORT", "nimbus_onscope_report.txt")
)


def write_report() -> pathlib.Path:
    """Write everything collected so far to one file. Safe to call repeatedly."""
    lines = [
        "nimbus on-scope discovery report",
        f"written: {datetime.datetime.now().astimezone().isoformat()}",
        "=" * 70,
        "",
    ]
    for entry in FINDINGS:
        lines.append(f"[{entry['item']}] {entry['question']}")
        lines.append(f"    -> {entry['value']}")
        for extra in entry.get("detail", []):
            lines.append(f"    {extra}")
        lines.append("")
    lines += [
        "=" * 70,
        f"{len(FINDINGS)} findings.",
        "Paste this whole file back. Failures are results, not problems:",
        "several accessor names were guesses and this is how we learn which.",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    return REPORT_PATH

# Probed rather than importorskip'd: that raises at module level, which is
# right under pytest but crashes the plain-script path with a traceback. A
# missing SDK is an ordinary condition off-scope, not an error.
#
# Ordering matters: these probes must run BEFORE pytestmark is built below —
# it reads the flags at module-definition time. They once sat after it, and
# the mark read a default False, silently skipping the whole module under
# pytest even on the instrument PC.
try:
    from PyJEM import TEM3 as _TEM3_PROBE  # noqa: F401

    _HAS_PYJEM = True
except Exception:  # pragma: no cover - the off-scope case
    _HAS_PYJEM = False

try:
    import autoscript_tem_microscope_client as _AUTOSCRIPT_PROBE  # noqa: F401

    _HAS_AUTOSCRIPT = True
except Exception:  # pragma: no cover - the off-scope case
    _HAS_AUTOSCRIPT = False

pytestmark = [
    pytest.mark.skipif(
        os.environ.get("NIMBUS_ONSCOPE") != "1",
        reason="on-scope only; set NIMBUS_ONSCOPE=1 on the microscope PC",
    ),
    pytest.mark.skipif(
        not (_HAS_PYJEM or _HAS_AUTOSCRIPT),
        reason="neither PyJEM nor AutoScript importable here",
    ),
]


def _report(item: str, question: str, value) -> None:
    print(f"\n[checklist {item}] {question}\n    -> {value!r}")
    FINDINGS.append(
        {"item": item, "question": question, "value": repr(value), "detail": []}
    )


def _detail(line: str) -> None:
    """A supporting line, attached to the finding it belongs to."""
    print(f"    {line}")
    if FINDINGS:
        FINDINGS[-1].setdefault("detail", []).append(line)


def _try(item: str, label: str, call):
    """Call something that may not exist, and record either way.

    Several accessor names here are guesses; a failure is the finding.
    """
    try:
        value = call()
        _detail(f"{label:28} -> {value!r}")
        return value
    except Exception as exc:
        _detail(f"{label:28} -> FAILED {type(exc).__name__}: {exc}")
        return None


def _ok(item, label, result):
    """Did a detector setter actually work? **They report failure in band.**

    ``set_imaging_area`` returns ``{'status': 'FAILED'}`` rather than raising —
    measured on the F200, 2026-08-17. The known trigger is the scan being in
    **Ronchigram mode**, where the imaging area cannot be set at all; switching
    to full Scan makes the identical call succeed.

    This return value used to be discarded. So the area was never set, the
    following ``snapshot_rawdata()`` had no raster to read, and the routine sat
    there looking like a hung acquisition. Two sessions were spent on that,
    once blamed on a non-square shape and once on dwell time; the cause was a
    setter whose refusal nobody read.

    Same class of defect as ``snapshot_rawdata`` returning
    ``{'status': 'Select Detector is not Active!'}``: this API reports failure
    as data, so any return value that is dropped is an error that is dropped.
    """
    if isinstance(result, dict) and str(result.get("status", "")).upper() == "FAILED":
        _detail(f"{label:28} -> FAILED  {result!r}")
        _detail("  ** The scan is most likely in RONCHIGRAM mode. **")
        _detail("  Switch it to Scan (full) in TEM Center, then re-run.")
        _detail("  Continuing would hang on snapshot_rawdata with no raster.")
        return False
    _detail(f"{label:28} -> {result!r}")
    return True


def _is_inserted(state):
    """Interpret whatever ``get_insert_state()`` returned as a boolean.

    **Measured on the F200, 2026-08-17: it returns the STRING ``'True'`` or
    ``'False'``.** Not a bool, not the ``{'Inserted': ...}`` dict this code
    originally assumed. Both readings were captured back to back, with the
    detector physically in and then physically out, so this is not inference.

    That matters because ``bool('False')`` is ``True`` — a non-empty string is
    truthy — so the obvious version of this reports a retracted detector as
    inserted, and reports it confidently. It would have said INSERTED in both
    reports, and the run that inserts before acquiring would have skipped the
    insert and failed exactly as the last two sessions did.

    Every shape is handled rather than only the observed one: the vendor is
    free to change this, and the failure is silent in the direction that
    matters.
    """
    if isinstance(state, dict):
        state = state.get("Inserted", state.get("inserted"))
    if isinstance(state, str):
        return state.strip().lower() in {"true", "1", "yes", "inserted", "in"}
    return bool(state)


def _haadf_detector(item: str, *, insert: bool = False):
    """The HAADF, chosen **by name**, optionally inserted first.

    ``detector.get_attached_detector()[0]`` was used before, which is whatever
    the service happens to list first — on this instrument that has never been
    verified to be the HAADF, and acquiring through the wrong detector produces
    a frame that looks entirely plausible and answers a different question.

    ``insert`` moves the detector, so only pass it from an active check.
    Returns ``(detector, name)`` or ``(None, None)``, having already reported
    why if it could not.
    """
    from PyJEM import detector as detector_mod

    names = detector_mod.get_attached_detector()
    _detail(f"{'attached detectors':28} -> {names!r}")

    name = next((n for n in ("HAADF", "ADF", "DF") if n in names), None)
    if name is None:
        _detail(f"no HAADF-like detector among {names!r} — cannot continue")
        return None, None

    det = detector_mod.Detector(name)
    _detail(f"{'using detector':28} -> {name!r}")

    if insert:
        state = _try(item, f"{name}.get_insert_state()", det.get_insert_state)
        inserted = _is_inserted(state)
        if not inserted:
            _detail(f"{name} is retracted — inserting it")
            _try(item, f"{name}.insert()", det.insert)
        else:
            _detail(f"{name} already inserted")

    return det, name


def _save_array(name, arr):
    """Write an array as .npy, and a PNG beside it when PIL is available."""
    import numpy as np

    try:
        np.save(REPORT_PATH.parent / f"{name}.npy", arr)
        _detail(f"saved {name}.npy")
    except Exception as exc:
        _detail(f"could not save {name}.npy: {type(exc).__name__}: {exc}")
    try:
        from PIL import Image

        scaled = arr.astype(np.float64)
        span = scaled.max() - scaled.min()
        scaled = (scaled - scaled.min()) / (span if span else 1.0) * 255.0
        Image.fromarray(scaled.astype(np.uint8)).save(REPORT_PATH.parent / f"{name}.png")
        _detail(f"saved {name}.png")
    except Exception as exc:
        _detail(f"no PNG ({type(exc).__name__}) - the .npy is the record")


_active_skipif = pytest.mark.skipif(
    os.environ.get("NIMBUS_ONSCOPE_ACTIVE") != "1",
    reason="needs an acquisition or a stage move; set NIMBUS_ONSCOPE_ACTIVE=1",
)

_pyjem_skipif = pytest.mark.skipif(
    not _HAS_PYJEM, reason="PyJEM not importable here"
)

_autoscript_skipif = pytest.mark.skipif(
    not _HAS_AUTOSCRIPT, reason="AutoScript not importable here"
)


# Per-SDK gates, in the mould of active_only. Two instruments share this
# file and neither SDK is installed on the other's PC; ungated JEOL checks
# on the Spectra visit would bury the AutoScript findings under ImportErrors
# (and vice versa). _onscope_needs is read by _main so the plain-script path
# gates identically to pytest.


def pyjem_only(func):
    func._onscope_needs = "PyJEM"
    return _pyjem_skipif(func)


def autoscript_only(func):
    func._onscope_needs = "AutoScript"
    return _autoscript_skipif(func)


def active_only(func):
    """Mark a check that does more than read, and gate it under **both** runners.

    The pytest mark alone is not enough. The plain-script path in ``_main`` is
    the one actually used on the microscope PC — the vjem environment may have
    no pytest — and it cannot see pytest marks, so it used to recognise active
    checks by matching substrings of their names.

    A new active check therefore ran **unguarded** as a script unless someone
    remembered to extend that list. For a check that moves the stage, forgetting
    means an uncommanded move on a machine holding someone's specimen. Setting
    an attribute the runner reads makes the gate travel with the decorator,
    which is the only version of this that stays true as checks are added.
    """
    func._onscope_active = True
    return _active_skipif(func)


# --- 1. the gun ----------------------------------------------------------


@pyjem_only
def test_01_gun_type():
    """Which gun does this F200 report?

    The single highest-value read. It settles three things at once: whether
    the declared model matches the instrument, whether
    GUN3.GetEmissionCurrentValue works (and therefore whether dose is
    recordable), and NXem's REQUIRED electron_source/emitter_type.

    Expected: 3 (generic FEG) or an ARM200F-family index (11, 12, 19, 20).
    """
    from PyJEM import TEM3

    gun_type = TEM3.GUN3().GetGunTypeEx()
    _report("1", "GUN3.GetGunTypeEx()", gun_type)

    # Inlined rather than imported from nimbus: this file must run on a
    # microscope PC where nothing is installed but PyJEM.
    known = {
        1: "W", 2: "LaB6", 3: "FEG",
        11: "TFEG (ARM200F)", 12: "CFEG (ARM200F)",
        13: "TFEG (ARM300F)", 14: "CFEG (ARM300F)",
        19: "TFEG (ARM200F Slim)", 20: "CFEG (ARM200F Slim)",
    }
    _detail(f"name        : {known.get(int(gun_type), 'UNKNOWN — report this')}")
    _detail("F200 expects: [3, 11, 12, 19, 20]")
    if int(gun_type) in (11, 12, 19, 20):
        _detail("ARM200F-family gun: emission current expected to work, so dose")
    elif int(gun_type) == 3:
        _detail("generic FEG: emission current UNCONFIRMED — see checklist 2")
    assert isinstance(gun_type, int)


@pyjem_only
def test_02_emission_current():
    """Does beam current read on this gun? Decides whether dose exists.

    Documented as "works for ARM200F". If this raises or returns something
    meaningless, the JEOL dose path does not exist and Phase 3B records a
    permanent null with the reason rather than a TODO.
    """
    from PyJEM import TEM3

    try:
        value = TEM3.GUN3().GetEmissionCurrentValue()
        _report("2", "GUN3.GetEmissionCurrentValue() [uA]", value)
    except Exception as exc:
        _report("2", "GUN3.GetEmissionCurrentValue() FAILED", f"{type(exc).__name__}: {exc}")
        pytest.skip("emission current unavailable on this gun — a real result")


# --- 4 & 5. defocus ------------------------------------------------------


@pyjem_only
def test_04_defocus_reads_and_its_relationship_to_the_lens_dacs():
    """What unit does GetDefocus return, and is it tied to the OL DACs?

    Undocumented in both the published docs and the shipped source. The
    vendor's own offline stub comments that the defocus value does *not*
    synchronise with Lens3's OLc/OLf — this checks that on real hardware,
    because it decides which quantity a calibration should target.

    Read-only: it records the numbers as they are. Establishing the *unit*
    needs a known focus change, which is an active step — see test 04b.
    """
    from PyJEM import TEM3

    eos, lens = TEM3.EOS3(), TEM3.Lens3()
    defocus = eos.GetDefocus()
    olc, olf = lens.GetOLc(), lens.GetOLf()
    _report("4", "EOS3.GetDefocus()", defocus)
    _detail(f"{'Lens3.GetOLc()':28} -> {olc!r}")
    _detail(f"{'Lens3.GetOLf()':28} -> {olf!r}")
    _detail("unit still unknown; needs the active check 04b")


@pyjem_only
@active_only
def test_04b_defocus_unit_via_a_known_change():
    """ACTIVE: nudges focus to calibrate the unit.

    Uses SetObjFocus, which is a *relative* knob step and the gentlest focus
    control available. Small value, and it steps back afterwards. Still an
    active change — run only when you are watching.
    """
    from PyJEM import TEM3

    eos = TEM3.EOS3()
    before = eos.GetDefocus()
    eos.SetObjFocus(10)
    after = eos.GetDefocus()
    eos.SetObjFocus(-10)  # step back
    restored = eos.GetDefocus()
    _report("4b", "GetDefocus before / after SetObjFocus(10) / restored",
            (before, after, restored))
    _detail(f"{'delta per 10 knob steps':28} -> {after - before!r}")
    _detail(f"{'restored exactly?':28} -> {restored == before}")


# --- 6. pixel size -------------------------------------------------------


@pyjem_only
def test_05_detector_insertion_state():
    """Is the HAADF actually in the beam path?

    **The check that should have existed two sessions ago.** ``test_07`` has
    failed twice with ``Select Detector is not Active!``, and the cause was
    assumed to be a retracted detector — never established. That string admits
    at least four readings: retracted; inserted but not selected; selected but
    not enabled; or a scan-mode problem (the settings dump showed
    ``scanMode = 1``, Spot).

    This is a read. ``get_insert_state()`` was never called by anything, which
    is why the question stayed open through two instrument sessions.

    **If this reports Inserted: True, insertion was never the problem** and the
    real cause is still unfound — which is the more valuable outcome, because
    it falsifies the standing hypothesis instead of confirming it.
    """
    from PyJEM import detector

    _report("5", "HAADF insertion state", "see detail below")

    names = _try("5", "get_attached_detector()", detector.get_attached_detector)
    if not names:
        _detail("no detectors attached — nothing to check")
        return

    for wanted in ("HAADF", "ADF", "DF"):
        if wanted in names:
            det = detector.Detector(wanted)
            state = _try("5", f"{wanted}.get_insert_state()", det.get_insert_state)

            # Guarded on the dict shape alone until 2026-08-17, so on the real
            # instrument — which returns the string 'True' or 'False' — this
            # branch never ran and the check produced no verdict at all. The
            # raw value from _try above is the only reason the run was still
            # useful. Interpret every shape, and say which one arrived.
            _detail(f"{'returned type':28} -> {type(state).__name__}")
            inserted = _is_inserted(state)
            _detail(f"{'=> INSERTED' if inserted else '=> RETRACTED':28} ({wanted})")
            if not inserted:
                _detail("test_07 will fail unless this is inserted; the active")
                _detail("checks now insert it themselves before acquiring.")
            else:
                _detail("insertion is NOT the cause of the test_07 failures —")
                _detail("look at detector SELECTION or scanMode instead")
            break
    else:
        _detail(f"no HAADF-like detector among {names!r}")


@pyjem_only
def test_06_pixel_size_inputs():
    """Metres per scan pixel. Currently the biggest blocker.

    _pixel_size_m returns None, so beam parking refuses and point EDS cannot
    run on JEOL at all. This looks for the inputs: a field of view and the
    scan width.

    The accessor name is a guess. If it raises, that is the finding — try the
    alternatives printed below and report which works.
    """
    from PyJEM import TEM3, detector

    eos = TEM3.EOS3()
    _report("6", "candidates for field of view / scan size", "see detail below")
    for label, call in [
        ("EOS3.GetMagValue()", lambda: eos.GetMagValue()),
        ("EOS3.GetStemCamValue()", lambda: eos.GetStemCamValue()),
        ("EOS3.GetFunctionMode()", lambda: eos.GetFunctionMode()),
    ]:
        _try("6", label, call)

    try:
        names = detector.get_attached_detector()
        _detail(f"{'attached detectors':28} -> {names!r}")
        det = detector.Detector(names[0])
        settings = det.get_detectorsetting()
        # EVERY value, not a hand-picked subset. Twice now a key has been named
        # as the thing to check and then not actually dumped, because the list
        # of interesting keys was decided before the settings were seen. The
        # dump is ~36 lines; that is cheaper than another session.
        _detail(f"{'detector settings (all)':28} ->")
        for key in sorted(settings):
            _detail(f"    {key:34} = {settings[key]!r}")

        # OutputImageInformation.PixelsPerMeter is the scale PyJEM does expose.
        # The open question is WHICH PLANE it refers to. Taken as a specimen
        # scale, 2560 px/m would mean 390 um pixels, which is absurd for STEM -
        # so it is almost certainly the IMAGE-PLANE (print/display) resolution,
        # and the specimen scale is that divided by the magnification:
        #
        #     specimen_pixel_m = 1 / (PixelsPerMeter * magnification)
        #
        # Both candidates are printed so one FEMTUS scale bar settles it.
        try:
            ppm = (settings.get("OutputImageInformation") or {}).get("PixelsPerMeter")
            mag = float(eos.GetMagValue()[0])
            if ppm:
                horiz = float(ppm.get("Horizontal"))
                naive = 1.0 / horiz
                derived = naive / mag if mag else None
                _detail(f"{'PixelsPerMeter.Horizontal':28} -> {horiz!r}")
                _detail(f"{'if SPECIMEN scale':28} -> {naive:.3e} m/px  (sanity-check this)")
                _detail(f"{'if IMAGE-PLANE scale':28} -> {derived:.3e} m/px at {mag:g}x")
                if derived:
                    _detail(f"{'=> FOV across 512 px':28} -> {derived * 512:.3e} m")
                _detail("COMPARE AGAINST A FEMTUS SCALE BAR AT THIS MAGNIFICATION")
        except Exception as exc:
            _detail(f"PixelsPerMeter arithmetic failed: {type(exc).__name__}: {exc}")
    except Exception as exc:
        _detail(f"{'detector settings':28} -> FAILED {type(exc).__name__}: {exc}")


# --- 7. frame orientation ------------------------------------------------


@pyjem_only
@active_only
def test_07_square_frame_decodes():
    """ACTIVE: one square acquisition. Does a frame decode into a sane image?

    **This check used to request a NON-SQUARE 256x128 scan, and that froze the
    routine on the F200 (2026-08-17).** The freeze is not diagnosed and is not
    being chased: square scans are what this instrument is used for, so the
    non-square path is now refused at the server rather than explored here.

    Losing the non-square scan costs nothing, because the question it answered
    **stops existing** when scans are square. JEOL's detector code reshapes
    width-first, which for a non-square buffer is a transpose relative to the
    (rows, cols) nimbus assumes everywhere else. At 512x512 the two reshapes
    are the same array, so the ambiguity is unobservable and harmless.

    What remains worth checking, and is checked here: that ``snapshot_rawdata``
    returns a buffer at all, that its element count matches the requested area,
    and that it decodes into something with the statistics of an image rather
    than of noise.

    Orientation is measured by ``test_07b`` instead, from a known stage shift.
    That method never needed a non-square frame.
    """
    import numpy as np

    _report("7", "does a square frame decode into an image", "see detail")

    det, _name = _haadf_detector("7", insert=True)
    if det is None:
        return

    # Square, and the size the detector already reports. The freeze happened
    # inside a set_imaging_area call with unequal sides; nothing here asks for
    # one again.
    size = 512
    if not _ok("7", "set_imaging_area", det.set_imaging_area(Width=size, Height=size)):
        return
    if not _ok("7", "set_scanmode(0)", det.set_scanmode(0)):
        return
    raw = det.snapshot_rawdata()

    # Documented to return bytes. On the F200 in TEM mode it returned a *dict*
    # (recorded 2026-08-11), which is why this reports the type before assuming
    # it. servers/jeol/server.py::_decode_frame raises a named error on that
    # shape rather than handing a dict to numpy.
    _detail(
        f"snapshot_rawdata() returned {type(raw).__name__}: "
        + (repr(sorted(raw)) if isinstance(raw, dict) else f"{len(raw)} bytes")
    )
    if not isinstance(raw, (bytes, bytearray, memoryview)):
        if isinstance(raw, dict):
            for key, value in raw.items():
                _detail(f"  {key:24} -> {type(value).__name__}  {str(value)[:60]}")
        _detail("not a buffer — the server's decode path must handle this shape")
        return

    flat = np.frombuffer(raw, dtype=np.dtype("<i2"))
    _detail(f"{'raw element count':28} -> {flat.size}  (expected {size * size})")
    if flat.size != size * size:
        _detail("ELEMENT COUNT MISMATCH — the buffer is not the area requested.")
        _detail("Report this; the server's decode assumes it is.")
        return

    image = flat.reshape((size, size))
    _save_array("frame_square", image)

    # Roughness across vs down. A real micrograph is roughly as rough in both
    # directions; a mis-folded buffer is strongly anisotropic. This cannot
    # distinguish the two reshapes on a square frame - they are identical - so
    # it is reporting image sanity, not orientation.
    def roughness(arr, axis):
        return float(np.abs(np.diff(arr.astype(np.float64), axis=axis)).mean())

    vertical, horizontal = roughness(image, 0), roughness(image, 1)
    ratio = max(vertical, horizontal) / max(min(vertical, horizontal), 1e-9)
    _detail(f"{'roughness down / across':28} -> {vertical:.1f} / {horizontal:.1f}")
    _detail(f"{'anisotropy':28} -> {ratio:.2f}  (near 1.0 = image-like)")
    _detail(f"{'intensity min / max':28} -> {int(image.min())} / {int(image.max())}")
    if image.min() == image.max():
        _detail("FLAT FRAME — no signal. Beam off, or detector not selected.")
    elif ratio > 3.0:
        _detail("strongly anisotropic — check the saved PNG before trusting it")


@pyjem_only
def test_06b_pixel_size_scales_with_magnification():
    """Read-only. Does the pixel size vary as **1/magnification**?

    ``1/(PixelsPerMeter x magnification)`` reproduces the calibration FEMTUS
    reports **exactly**, at 50 000x and again at 600 000x. Prefer those figures
    to the earlier 0.11% comparison against a hand-measured scale bar: that
    tolerance was the error of reading a bar by eye, not a property of the
    instrument.

    But both sources evaluate the same expression, so their agreement shows one
    convention applied consistently — not that it gives the distance on the
    specimen. The stage displacement in check 7b is the first evidence of a
    different kind, and it disagrees by a factor of 2.2. Check 7c settles
    whether that is backlash or calibration.

    That distinction is not academic here. The last pixel-size error came from
    reading a ratio of 1.998 as a physical factor of two, inventing a 0.100 m
    reference plane to explain it, and "correcting" a model that was right. The
    missing information was the image size. A second magnification is the
    cheapest possible guard against repeating that: this is a read, it needs no
    beam, and if PixelsPerMeter is constant across magnifications then the
    1/mag form holds and no scale bar is needed to check it.

    Purely a read of reported values — it changes no instrument setting. To
    sample a second magnification, change it **by hand** and run this again;
    the two reports can then be compared.
    """
    from PyJEM import TEM3

    eos = TEM3.EOS3()
    _report("6b", "pixel-size scaling with magnification", "see detail below")

    mag = _try("6b", "EOS3.GetMagValue()", eos.GetMagValue)
    det, _name = _haadf_detector("6b")
    if det is None:
        return

    settings = _try("6b", "get_detectorsetting()", det.get_detectorsetting) or {}
    info = settings.get("OutputImageInformation") or {}
    ppm = info.get("PixelsPerMeter") or {}

    _detail(f"{'magnification':28} -> {mag!r}")
    _detail(f"{'PixelsPerMeter':28} -> {ppm!r}")
    _detail(f"{'ImagingArea':28} -> {settings.get('ImagingArea')!r}")

    try:
        horizontal = float(ppm.get("Horizontal"))
        magnitude = float(mag[0]) if isinstance(mag, (list, tuple)) else float(mag)
        pixel_m = 1.0 / (horizontal * magnitude)
        _detail(f"{'=> pixel size':28} -> {pixel_m:.4e} m/px at {magnitude:g}x")
        _detail(f"{'=> FOV across 512 px':28} -> {pixel_m * 512:.4e} m")
        _detail("")
        _detail("RUN THIS AT TWO MAGNIFICATIONS (e.g. 50k and 100k).")
        _detail("If PixelsPerMeter is IDENTICAL at both, the 1/mag form holds")
        _detail("and the model is confirmed as a form, not only at a point.")
        _detail("If it CHANGES with magnification, the form is wrong and the")
        _detail("single-point agreement at 50k was a coincidence of fitting.")
    except (TypeError, ValueError, KeyError, ZeroDivisionError) as exc:
        _detail(f"could not compute: {type(exc).__name__}: {exc}")


# --- 7b. which way is up -------------------------------------------------


def _peak_shift(first, second):
    """Displacement of ``second`` relative to ``first``, by **normalised
    cross-correlation**, with a prominence figure.

    Returns ``(row, col, ncc, prominence)``.

    **Phase correlation was used here first, and its confidence figure was
    misleading.** On the 2026-08-17 run it scored 0.0618 for a displacement
    that is unambiguously real: plain NCC put the peak at (0, 27) with 0.513,
    the next distinct candidate at 0.435, and ``skimage`` independently
    returned (0.00, 27.35). The measurement was sound and the *metric*
    rejected it, so a good answer was withheld three times.

    NCC is used instead because its value is interpretable — it is a
    correlation coefficient, so 0.5 means what 0.5 usually means — whereas the
    normalised phase-correlation peak height is not comparable between images
    and has no natural threshold.

    ``prominence`` is the best peak over the best *distinct* rival, at least 6
    px away. That is what actually distinguishes a real displacement from the
    strongest bump in a noise field: a true peak stands clear of its
    neighbours, a spurious one does not.
    """
    import numpy as np

    a = first.astype(np.float64)
    b = second.astype(np.float64)
    a -= a.mean()
    b -= b.mean()
    if a.std() == 0 or b.std() == 0:
        return 0, 0, 0.0, 0.0

    correlation = np.real(np.fft.ifft2(np.fft.fft2(a) * np.conj(np.fft.fft2(b))))
    correlation /= a.std() * b.std() * a.size
    correlation = np.fft.fftshift(correlation)

    centre = np.array(correlation.shape) // 2
    peak = np.unravel_index(np.argmax(correlation), correlation.shape)
    row = int(peak[0] - centre[0])
    col = int(peak[1] - centre[1])
    best = float(correlation[peak])

    # Best rival at least 6 px away from the winner.
    rows, cols = np.indices(correlation.shape)
    far = (np.abs(rows - peak[0]) > 6) | (np.abs(cols - peak[1]) > 6)
    rival = float(correlation[far].max()) if far.any() else 0.0
    prominence = best / rival if rival > 1e-9 else float("inf")

    return row, col, best, prominence


def _correlatable(image, floor=0.30):
    """Does this frame carry **structure**, or only amplified noise?

    Measured as the correlation between horizontally adjacent pixels. A real
    micrograph is smooth on the scale of a pixel, so neighbours are strongly
    correlated; noise has no spatial correlation at all, so neighbours are
    independent and the coefficient sits near zero.

    Returns ``(usable, neighbour_correlation)``.

    **The obvious version of this check is worthless, and was written first.**
    It rolled the frame by a known amount and confirmed the correlation
    recovered it — but phase-correlating an image against an *exact* copy of
    itself succeeds perfectly whatever the content, because it is literally the
    same data. Pure noise scored 1.0000. Two real acquisitions differ by
    independent noise on top of shared structure, which a rolled copy does not
    reproduce, so the test proved nothing it was written to prove.

    This version cannot pass on noise, because it measures the one property
    that distinguishes the two.
    """
    import numpy as np

    a = image[:, :-1].astype(np.float64).ravel()
    b = image[:, 1:].astype(np.float64).ravel()
    if a.std() == 0 or b.std() == 0:
        return False, 0.0
    neighbour = float(np.corrcoef(a, b)[0, 1])
    return neighbour >= floor, neighbour


def _gain_offset(det):
    """Current detector gain and offset indices, or ``(None, None)``.

    Read from ``get_detectorsetting()``. **Not** from ``Detector3.GetCont(0)``,
    which returned 0 in every run on this instrument while the real gain was
    49168 and then 64259 — the server reads the wrong source and records zero
    gain in every archive. Cross-checked against FEMTUS, which reports the same
    number as a percentage: 49168/65535 = 75.0256%, and FEMTUS said 75.0256.
    """
    try:
        settings = det.get_detectorsetting()
        return settings.get("GainIndex"), settings.get("OffsetIndex")
    except Exception:
        return None, None


@pyjem_only
@active_only
def test_07b_orientation_by_stage_shift():
    """ACTIVE: two acquisitions and a stage move. **Which image axis is stage X?**

    This produces ``ModelSpec.haadf_rot90_k``, the last thing blocking
    automated targeting: every experiment that picks a feature and points the
    beam at it converts pixels to beam coordinates through
    ``geometry.pixel_to_beam_position_m``, which needs the frame's orientation
    relative to the instrument.

    Acquire, move the stage a known distance in +X, acquire again,
    phase-correlate. The axis the content moves along and the sign it moves in
    are read off the result.

    **The 2026-08-17 run is why this now checks its own answer.** It reported
    24 px of shift for a 1000 nm move at 40 000x. The pixel size is known
    independently — 1/(PixelsPerMeter x magnification) — so the shift should
    have been 51 px on a rescaled 256 frame or 102 px on a cropped one.
    Neither is 24, and the correlation confidence was 0.0953, barely over the
    floor. The peak was spurious and the axis verdict was worthless, but it was
    printed as a verdict all the same.

    Three changes follow from that:

    * the **full 512 raster**, not a 256 sub-area, so the two frames overlap
      almost completely;
    * the move is sized as a **fraction of the measured field of view** rather
      than fixed at 1 um, targeting a shift near 60 px — big enough to beat
      correlation noise, small enough to keep ~88% overlap;
    * the measured shift is compared against the **expected** one, and a
      disagreement refuses the verdict instead of reporting it.

    A wrong orientation is not a visible failure. It sends the beam to the
    wrong feature and records the result as though nothing were amiss, so this
    must decline to answer rather than answer badly.

    Needs a region with visible texture, and one that is **not saturated** —
    check 7 reports the intensity range, and a frame clipped at +/-32767
    correlates poorly.
    """
    import time

    import numpy as np
    from PyJEM import TEM3

    _report("7b", "which image axis does stage +X move along", "see detail below")

    det, _name = _haadf_detector("7b", insert=True)
    if det is None:
        return

    # The pixel size, from the same arithmetic check 6 confirmed against two
    # independent FEMTUS calibrations. Needed BEFORE the move, to size it.
    eos = TEM3.EOS3()
    size = 512
    try:
        settings = det.get_detectorsetting()
        ppm = (settings.get("OutputImageInformation") or {}).get("PixelsPerMeter")
        horizontal = float(ppm["Horizontal"])
        magnification = float(eos.GetMagValue()[0])
        pixel_m = 1.0 / (horizontal * magnification)
    except Exception as exc:
        _detail(f"cannot read the pixel size ({type(exc).__name__}: {exc})")
        _detail("without it the shift cannot be checked, so this would be a guess")
        return

    field_m = pixel_m * size
    _detail(f"{'magnification':28} -> {magnification:g}x")
    _detail(f"{'pixel size':28} -> {pixel_m * 1e9:.4f} nm/px")
    _detail(f"{'field across 512 px':28} -> {field_m * 1e6:.3f} um")

    # Aim for ~60 px of shift: clear of correlation noise, ~88% overlap kept.
    target_px = 60.0
    shift_nm = round(target_px * pixel_m * 1e9, 1)
    expected_px = shift_nm * 1e-9 / pixel_m
    _detail(f"{'commanded move':28} -> {shift_nm} nm  (~{expected_px:.0f} px expected)")

    if not _ok("7b", "set_imaging_area", det.set_imaging_area(Width=size, Height=size)):
        return
    if not _ok("7b", "set_scanmode(0)", det.set_scanmode(0)):
        return

    def grab(label):
        raw = det.snapshot_rawdata()
        if not isinstance(raw, (bytes, bytearray, memoryview)):
            _detail(f"{label}: snapshot_rawdata returned {type(raw).__name__}: {raw!r}")
            return None
        return np.frombuffer(raw, dtype=np.dtype("<i2")).reshape((size, size))

    before = grab("before")
    if before is None:
        _detail("no frame — resolve check 7 first, this depends on it")
        return

    clipped = float(np.mean((before <= -32767) | (before >= 32767)))
    _detail(f"{'saturated pixels':28} -> {clipped * 100:.1f}%")

    # Is the image usable, before the stage is touched?
    #
    # Gain sat at 98% of maximum through runs 5 and 6, which amplifies noise
    # rather than contrast: the frames looked rough and detailed and correlated
    # like static. set_gainindex is the only way to change what PyJEM actually
    # captures — the GUI contrast controls affect the displayed micrograph, not
    # the buffer.
    gain, offset = _gain_offset(det)
    _detail(f"{'gain / offset index':28} -> {gain!r} / {offset!r}  (max 65535)")
    if isinstance(gain, (int, float)) and gain > 0:
        _detail(f"{'gain as fraction of max':28} -> {gain / 65535 * 100:.1f}%")

    ok, neighbour = _correlatable(before)
    _detail(f"{'neighbour correlation':28} -> {neighbour:.3f}  (>0.30 = has structure)")

    restore_gain = None
    if not ok:
        _detail("This frame is NOISE, not structure: adjacent pixels are")
        _detail("uncorrelated. That is a picture problem, not a stage problem,")
        _detail("and no amount of moving would help.")
        _detail("Trying lower gains before giving up:")

        for fraction in (0.60, 0.40, 0.25):
            candidate = int(65535 * fraction)
            result = _try("7b", f"set_gainindex({candidate})", 
                          lambda c=candidate: det.set_gainindex(c))
            if result is None:
                _detail("set_gainindex unavailable — adjust gain by hand and re-run")
                break
            if restore_gain is None:
                restore_gain = gain
            time.sleep(1.0)
            trial = grab(f"gain {candidate}")
            if trial is None:
                break
            ok, neighbour = _correlatable(trial)
            _detail(f"  gain {candidate} ({fraction * 100:.0f}%) -> "
                    f"neighbour {neighbour:.3f}, {'USABLE' if ok else 'still noise'}")
            if ok:
                before = trial
                break

        if not ok:
            if restore_gain is not None:
                _try("7b", f"restore set_gainindex({restore_gain})",
                     lambda: det.set_gainindex(int(restore_gain)))
            _detail("")
            _detail("VERDICT WITHHELD: no gain setting produced a correlatable")
            _detail("image. Check focus, and move to a region with real")
            _detail("structure — then re-run. Nothing was moved.")
            return

    stage = TEM3.Stage3()
    start = list(stage.GetPos())
    stage.SetXRel(shift_nm)
    time.sleep(3.0)
    moved = list(stage.GetPos())
    actual_nm = moved[0] - start[0]
    _detail(f"{'actual dX (GetPos)':28} -> {actual_nm} nm")

    after = grab("after")

    # Return the stage — and the gain — before anything below can fail.
    stage.SetXRel(-shift_nm)
    time.sleep(3.0)
    _detail(f"{'returned to':28} -> {list(stage.GetPos())!r}")
    if restore_gain is not None:
        _try("7b", f"restore set_gainindex({restore_gain})",
             lambda: det.set_gainindex(int(restore_gain)))

    if after is None:
        return

    _save_array("orientation_before", before)
    _save_array("orientation_after", after)

    row, col, ncc, prominence = _peak_shift(before, after)
    measured_px = (row * row + col * col) ** 0.5
    expected_px = abs(actual_nm) * 1e-9 / pixel_m

    _detail(f"{'image shift (row, col)':28} -> ({row}, {col}) px")
    _detail(f"{'shift magnitude':28} -> {measured_px:.1f} px")
    _detail(f"{'expected from pixel size':28} -> {expected_px:.1f} px")
    _detail(f"{'NCC at peak':28} -> {ncc:.4f}")
    _detail(f"{'peak prominence':28} -> {prominence:.2f}x over the next rival")

    if ncc < 0.15 or prominence < 1.15:
        _detail("VERDICT WITHHELD: no clear correlation peak. Move to a region")
        _detail("with more texture and re-run.")
        return

    # --- the AXIS, which is the answer this check exists for -------------
    #
    # Reported whenever the peak is clean, INDEPENDENTLY of whether the
    # magnitude matches. Those are two different results with two different
    # failure modes, and conflating them threw away three good measurements:
    # the direction was correct every time while the scale disagreed, and
    # withholding on scale withheld the direction too.
    axis = "ROWS (down the image)" if abs(row) > abs(col) else "COLS (across the image)"
    dominant = row if abs(row) > abs(col) else col
    cross = min(abs(row), abs(col))
    sign = "+" if dominant > 0 else "-"

    _detail("")
    _detail(f"=> AXIS: stage +X moves image content along {axis}, sign {sign}")
    _detail(f"   cross-axis component {cross} px "
            f"({'clean' if cross <= 3 else 'LARGE — axes may not be aligned'})")

    # --- the SCALE, reported separately ----------------------------------
    if expected_px >= 1.0:
        agreement = measured_px / expected_px
        implied_nm = abs(actual_nm) / measured_px if measured_px else float("nan")
        _detail("")
        _detail(f"=> SCALE: measured/expected = {agreement:.2f}")
        _detail(f"   stage-derived pixel size {implied_nm:.4f} nm/px")
        _detail(f"   model  pixel size        {pixel_m * 1e9:.4f} nm/px")
        if not 0.85 <= agreement <= 1.18:
            _detail("   ** THESE DISAGREE. **")
            _detail("   The stage is the first PHYSICAL check on the pixel size:")
            _detail("   FEMTUS 'Scale' and PyJEM PixelsPerMeter are not")
            _detail("   independent of each other — both are 1/(ppm x mag) — so")
            _detail("   their agreement never tested the specimen-plane scale.")
            _detail("   Likely candidates, in order: stage backlash at this step")
            _detail("   size; reported magnification not being the scan")
            _detail("   magnification; PixelsPerMeter referring to another plane.")
            _detail("   Check 7c separates backlash from calibration.")

    _detail("")
    _detail("Report the AXIS line. The number goes in ONE place:")
    _detail("ModelSpec.haadf_rot90_k in microscopes/jeol/models.py.")


@pyjem_only
@active_only
def test_07c_backlash_or_calibration():
    """ACTIVE: a staircase of equal stage steps. **Which is wrong, the stage or
    the pixel size?**

    Check 7b found a real displacement of 27 px where the pixel size predicted
    60 — a factor of 2.2 — with the direction clean and unambiguous. One
    measurement cannot say whether the stage under-travelled or the scale is
    wrong, and the two demand opposite responses.

    A staircase separates them. Take several equal steps in the same
    direction and measure each. **Backlash is a first-step effect**: the first
    move takes up mechanical slack and falls short, and every step after it is
    full size. **A calibration error is uniform**: every step falls short by
    the same factor.

    Backlash is already known on this class of stage — a 100 nm out-and-back
    move left a measurable residual during the PR 2 smoke test, which is why
    ``workflows/stage_alignment.py`` exists — and 7b's 195 nm step is squarely
    in that range.

    All steps run in **one direction**, with no reversal, so slack is taken up
    once. The stage returns in a single move at the end.
    """
    import time

    import numpy as np
    from PyJEM import TEM3

    _report("7c", "is the shortfall backlash or calibration", "see detail below")

    det, _name = _haadf_detector("7c", insert=True)
    if det is None:
        return

    eos = TEM3.EOS3()
    size = 512
    try:
        settings = det.get_detectorsetting()
        ppm = (settings.get("OutputImageInformation") or {}).get("PixelsPerMeter")
        pixel_m = 1.0 / (float(ppm["Horizontal"]) * float(eos.GetMagValue()[0]))
    except Exception as exc:
        _detail(f"cannot read the pixel size: {type(exc).__name__}: {exc}")
        return

    if not _ok("7c", "set_imaging_area", det.set_imaging_area(Width=size, Height=size)):
        return
    if not _ok("7c", "set_scanmode(0)", det.set_scanmode(0)):
        return

    step_nm = round(40.0 * pixel_m * 1e9, 1)  # ~40 px per step, 5 steps
    steps = 5
    _detail(f"{'model pixel size':28} -> {pixel_m * 1e9:.4f} nm/px")
    _detail(f"{'step':28} -> {step_nm} nm  (~40 px expected, {steps} steps)")

    def grab():
        raw = det.snapshot_rawdata()
        if not isinstance(raw, (bytes, bytearray, memoryview)):
            return None
        return np.frombuffer(raw, dtype=np.dtype("<i2")).reshape((size, size))

    stage = TEM3.Stage3()
    frame = grab()
    if frame is None:
        _detail("no frame — resolve check 7 first")
        return

    usable, neighbour = _correlatable(frame)
    _detail(f"{'neighbour correlation':28} -> {neighbour:.3f}")
    if not usable:
        _detail("frame is noise — see check 7b's gain search. Nothing moved.")
        return

    measurements = []
    for index in range(steps):
        stage.SetXRel(step_nm)
        time.sleep(3.0)
        nxt = grab()
        if nxt is None:
            _detail(f"step {index + 1}: no frame")
            break
        row, col, ncc, prominence = _peak_shift(frame, nxt)
        shifted = (row * row + col * col) ** 0.5
        measurements.append((shifted, ncc, prominence))
        _detail(f"  step {index + 1}: ({row}, {col}) = {shifted:5.1f} px   "
                f"NCC {ncc:.3f}  prom {prominence:.2f}")
        frame = nxt

    # One move back, so slack is taken up once rather than per step.
    stage.SetXRel(-step_nm * len(measurements))
    time.sleep(4.0)
    _detail(f"{'returned to':28} -> {list(stage.GetPos())!r}")

    good = [m for m in measurements if m[1] >= 0.15 and m[2] >= 1.15]
    if len(good) < 4:
        _detail("too few clean steps to judge — needs more texture")
        return

    expected_px = step_nm * 1e-9 / pixel_m
    sizes = [m[0] for m in good]
    _detail("")
    _detail(f"{'expected per step':28} -> {expected_px:.1f} px")
    _detail(f"{'measured':28} -> {[round(s, 1) for s in sizes]}")

    # The settled plateau: the longest run of trailing steps agreeing within
    # 15%. Backlash and a scale error are NOT exclusive, and the 2026-08-17 run
    # showed both — 7, 14, 16, 16, 16 — which the first version of this verdict
    # called inconclusive because it tested only for one or the other. The
    # steady state is what the plateau says; the slack is however far the early
    # steps fell short of it.
    plateau = [sizes[-1]]
    for size in reversed(sizes[:-1]):
        reference = sum(plateau) / len(plateau)
        if abs(size - reference) <= 0.15 * max(reference, 1e-9):
            plateau.insert(0, size)
        else:
            break

    if len(plateau) < 2:
        _detail("=> NO PLATEAU: the steps never settled. Report the numbers")
        _detail("   above; the stage may still have been moving when each frame")
        _detail("   was taken, which a settle longer than 3 s would test.")
        return

    settled = sum(plateau) / len(plateau)
    slack_steps = len(sizes) - len(plateau)
    ratio = settled / expected_px if expected_px else float("nan")
    implied_nm = step_nm / settled if settled else float("nan")

    _detail(f"{'settled plateau':28} -> {len(plateau)} steps at {settled:.1f} px")
    _detail(f"{'steps before settling':28} -> {slack_steps}")
    _detail("")

    if slack_steps:
        missing = sum(settled - s for s in sizes[:slack_steps])
        _detail(f"=> BACKLASH CONFIRMED: the first {slack_steps} step(s) fell")
        _detail(f"   short by {missing * implied_nm:.0f} nm of take-up in total.")
        _detail("   Any move after a direction change needs slack absorbed —")
        _detail("   which is what workflows/stage_alignment.py exists for.")
        _detail("")

    if 0.85 <= ratio <= 1.18:
        _detail("=> SCALE OK: once settled, steps are full size. The pixel-size")
        _detail("   model now has a physical confirmation, not just an")
        _detail("   internally consistent one.")
        return

    _detail(f"=> SCALE DISCREPANCY, SURVIVING SETTLING: ratio {ratio:.3f}")
    _detail(f"   stage-derived pixel {implied_nm:.4f} nm/px")
    _detail(f"   model pixel         {pixel_m * 1e9:.4f} nm/px")
    _detail(f"   factor              {1 / ratio:.3f}x")
    _detail("")
    _detail("   **This does not say the pixel size is wrong.** Two hypotheses")
    _detail("   fit these data identically, because this check measures only")
    _detail("   their ratio:")
    _detail(f"     (a) the pixel size is {1 / ratio:.2f}x larger than the model;")
    _detail(f"     (b) the stage travels {1 / ratio:.2f}x less than commanded.")
    _detail("")
    _detail("   Under (a) every scale bar this instrument draws would be wrong")
    _detail("   by that factor, which daily use would surely have surfaced, so")
    _detail("   (b) is the better prior. A prior is not a measurement.")
    _detail("")
    _detail("   TO SETTLE IT: image a specimen of KNOWN periodicity — a cross")
    _detail("   grating, or lattice fringes. That yields the pixel size from")
    _detail("   the specimen itself, independent of both the stage and the")
    _detail("   model, and it is the only measurement involving neither.")
    _detail("")
    try:
        mag = float(eos.GetMagValue()[0])
        _detail(f"   reference (FOV x mag): model {pixel_m * 512 * mag:.3f} m, "
                f"stage {implied_nm * 1e-9 * 512 * mag:.3f} m.")
        _detail("   Both round, so a TEM-vs-STEM reference-plane difference is a")
        _detail("   live candidate worth checking against JEOL's own docs.")
    except Exception:
        pass




# --- 8. stage blocking ---------------------------------------------------


@pyjem_only
@active_only
def test_08_do_stage_setters_block():
    """ACTIVE: a small stage move. Do setters return before the move finishes?

    The JEOL server polls GetStatus to completion on the assumption they do
    not block. If they do block, that poll is harmless; if they do not and we
    removed it, acquisitions would happen mid-move.

    1 micron in X. Confirm the holder is safe to move before running.
    """
    import time

    from PyJEM import TEM3

    stage = TEM3.Stage3()
    before = list(stage.GetPos())
    status_immediately_after = list(stage.GetStatus())
    stage.SetXRel(1000.0)  # nanometres
    status_after_command = list(stage.GetStatus())
    time.sleep(2.0)
    settled = list(stage.GetStatus())
    after = list(stage.GetPos())

    _report("8", "GetStatus before / right after SetXRel / settled",
            (status_immediately_after, status_after_command, settled))
    _detail(f"{'position before':28} -> {before!r}")
    _detail(f"{'position after':28} -> {after!r}")
    _detail(f"{'delta X':28} -> {after[0] - before[0]!r}")
    # THE UNIT ANSWER. SetXRel(1000.0) is documented as 1000 nm = 1 um. If the
    # delta is ~1000 the axis is in nm as documented; if it is ~1 the axis is
    # in um and every stage coordinate nimbus writes is out by 1000x.
    _detail("delta ~1000 => nm (as documented);  delta ~1 => um (conversion bug)")
    _detail("a '1' right after the command means non-blocking, so the "
            "server's poll loop is required")

    stage.SetXRel(-1000.0)  # put it back


# --- 9. stage axes -------------------------------------------------------


@pyjem_only
def test_09_is_the_stage_five_or_six_axis():
    """GetPosEx is documented "ARM200F or later, 6-axis". Expected to fail here.

    A failure confirms HAS_SIX_AXIS_STAGE=False for the F200 model class.
    """
    from PyJEM import TEM3

    stage = TEM3.Stage3()
    _report("9", "Stage3.GetPos() [5-axis]", list(stage.GetPos()))
    try:
        _detail(f"{'GetPosEx() [6-axis]':28} -> {list(stage.GetPosEx())!r}")
    except Exception as exc:
        _detail(
            f"{'GetPosEx() [6-axis]':28} -> FAILED {type(exc).__name__}: {exc}"
            "  (expected on a 5-axis stage)"
        )


# --- 10. EDS calibration -------------------------------------------------


@pyjem_only
def test_10_eds_energy_calibration_is_absent():
    """Confirms what the source already showed: PyJEM exposes no energy axis.

    dispersion_ev and offset_ev have to come from the EDS vendor software or a
    measured calibration. This checks the acquisition settings for anything
    that might serve, so the search can stop being re-run.
    """
    from PyJEM import eds

    try:
        settings = eds.acquisition.get_acquisition_settings()
        _report("10", "eds.acquisition.get_acquisition_settings()", settings)
        _detail("SpectrumEnergyRange is a CHANNEL COUNT, not a calibration")
    except Exception as exc:
        _report("10", "EDS settings FAILED", f"{type(exc).__name__}: {exc}")
        pytest.skip("EDS service unreachable — check the detector is enabled")


# --- 11. FEMTUS calibration ----------------------------------------------


@pyjem_only
def test_11_femtus_calibration_coefficients():
    """Where the scale bar comes from — and possibly the EDS energy axis.

    ``PyJEM.eds`` IS femtus: ``eds/__init__.py`` sets ``name = 'femtus'`` and
    connects to the same service ``uri.json`` registers under that name. So the
    server already depends on it for EDS, and its worksheet API costs nothing
    extra. (Addresses come from PyJEM's own config, never from here.)

    ``MeasurementInformation.CalibrationCoefficients`` is a list of
    ``{Offset, Scale, Unit}``, one per axis. For an image that is nm/pixel —
    literally what draws the scale bar. **For a spectrum it should be the
    energy axis**, which would overturn the earlier "PyJEM exposes no EDS
    energy calibration" finding.

    Read-only, and defensive at every step: this walks a document tree that may
    simply be empty if nothing has been acquired into a worksheet yet. An empty
    result is a finding, not a failure.
    """
    from PyJEM import femtus

    _report("11", "femtus worksheet calibration", "see detail below")

    sheets = _try("11", "get_worksheets()", lambda: femtus.worksheet.get_worksheets())
    if not sheets:
        _detail("no worksheets — acquire something in FEMTUS first, then re-run")
        return

    # Walk the first worksheet down to whatever carries a calibration. Names
    # differ by content type, so try each accessor rather than assuming.
    for sheet in list(sheets)[:2]:
        sheet_id = sheet.get("Id") if isinstance(sheet, dict) else sheet
        _detail(f"worksheet {sheet_id!r}")
        detail = _try("11", "  get_worksheet()",
                      lambda: femtus.worksheet.get_worksheet(str(sheet_id)))
        if not isinstance(detail, dict):
            continue
        # The children key is ``Children``, not ``WorksheetElements`` — the
        # first version guessed the latter, found nothing, and silently never
        # reached a calibration on the 2026-08-13 run. Structure confirmed from
        # that report:
        #
        #   get_worksheets() -> [{Id, Title, Children: [...]}]
        #   child            -> {Id, Title, ContentSummary: {Id, ContentType}}
        #   ContentSummary.Id -> get_image_content() / get_graph_content()
        #
        # The content id is what carries MeasurementInformation, so the child's
        # own Id is the wrong thing to ask about.
        for child in (detail.get("Children") or [])[:4]:
            if not isinstance(child, dict):
                continue
            summary = child.get("ContentSummary") or {}
            content_id = summary.get("Id")
            content_type = summary.get("ContentType", "")
            title = child.get("Title", "")
            if not content_id:
                _detail(f"  child {title!r} has no ContentSummary — skipped")
                continue

            # Images and graphs take different accessors; a spectrum is a
            # graph, and the spectrum is where an ENERGY axis would appear.
            getters = [("get_image_content", femtus.worksheet.get_image_content)]
            if "Graph" in content_type or "Spectrum" in content_type:
                getters.insert(
                    0, ("get_graph_content", femtus.worksheet.get_graph_content)
                )

            for getter_name, getter in getters:
                content = _try(
                    "11",
                    f"  {title!r} [{content_type}] {getter_name}",
                    lambda g=getter, i=content_id: g(str(i)),
                )
                if not isinstance(content, dict):
                    continue
                found = _find_calibration(content)
                if found:
                    for path, coeffs in found:
                        _detail(f"    CALIBRATION at {path}: {coeffs!r}")
                else:
                    _detail(f"    no CalibrationCoefficients; keys = {sorted(content)}")
                break


def _find_calibration(node, path=""):
    """Every CalibrationCoefficients in a nested structure, with its path.

    Searched rather than indexed: the key sits at a different depth for images,
    graphs, datasets and clumps, and guessing one shape would find nothing on
    the other four.
    """
    out = []
    if isinstance(node, dict):
        for key, value in node.items():
            here = f"{path}.{key}" if path else key
            if key == "CalibrationCoefficients":
                out.append((here, value))
            else:
                out.extend(_find_calibration(value, here))
    elif isinstance(node, list):
        for i, value in enumerate(node[:4]):
            out.extend(_find_calibration(value, f"{path}[{i}]"))
    return out


# --- 12. index-only fields -----------------------------------------------


@pyjem_only
def test_12_detector_gain_and_offset_are_indices():
    """Are contrast/brightness indices, or physical quantities?

    NXem wants physical values. If these are bare indices they are recorded as
    indices and not dressed up as something they are not.
    """
    from PyJEM import TEM3

    det3 = TEM3.Detector3()
    _report("12", "are contrast/brightness indices or physical values?", "see detail below")
    for label, call in [
        ("GetCont(0)", lambda: det3.GetCont(0)),
        ("GetBrt(0)", lambda: det3.GetBrt(0)),
        ("GetScreen()", lambda: det3.GetScreen()),
    ]:
        _try("12", f"Detector3.{label}", call)


# --- the whole state sweep ----------------------------------------------


@pyjem_only
def test_13_is_beam_current_readable_at_all():
    """Read-only. **The blocker on dose.** Can we measure current at the specimen?

    ``GUN3.GetEmissionCurrentValue()`` reads 119.7 uA and filled
    ``probe_current`` until 2026-08-19, which was wrong: that is what leaves
    the gun, and the condenser apertures, spot-size selection and objective
    aperture all sit between there and the specimen. Emission exceeds probe
    current by orders of magnitude. It went unnoticed because 119.7 uA is a
    perfectly plausible number for a current — a field present, correctly
    typed, and meaningless for the purpose the schema gives it.

    Dose needs the beam current at the specimen. The usual route is the
    fluorescent screen acting as a Faraday cup with the beam in a hole. So:
    does PyJEM expose it anywhere?

    This **enumerates rather than guesses names**. Every accessor tried by name
    in this file so far has been a guess, and roughly half were wrong; listing
    what an object actually offers costs one call and settles it. Report the
    whole dump — a promising name here closes the last gap in the dose path.
    """
    from PyJEM import TEM3

    _report("13", "is beam current readable at the specimen", "see detail below")

    for label, factory in (
        ("Detector3", TEM3.Detector3),
        ("GUN3", TEM3.GUN3),
        ("FEG3", getattr(TEM3, "FEG3", None)),
        ("EOS3", TEM3.EOS3),
    ):
        if factory is None:
            _detail(f"{label:12} -> not present in this PyJEM")
            continue
        try:
            obj = factory()
        except Exception as exc:
            _detail(f"{label:12} -> could not construct: {type(exc).__name__}: {exc}")
            continue

        names = [n for n in dir(obj) if not n.startswith("_")]
        interesting = [
            n for n in names
            if any(word in n.lower() for word in ("current", "screen", "faraday", "dose"))
        ]
        _detail(f"{label:12} -> {len(names)} methods; current/screen-related: {interesting!r}")

        # Call the read-only-looking ones. A Get* that takes no argument is
        # safe; anything else is left alone.
        for name in interesting:
            if not name.lower().startswith("get"):
                continue
            _try("13", f"{label}.{name}()", getattr(obj, name))

    _detail("")
    _detail("If nothing here reports a current at the specimen, probe_current")
    _detail("stays an explicit null and dose must come from an operator-supplied")
    _detail("calibration — screen current measured in a hole, entered once per")
    _detail("session. That is a real answer too; record which it is.")


@pyjem_only
def test_99_full_instrument_state_sweep():
    """Every accessor the JEOL server tries, each isolated.

    The one that most directly closes the loop: it exercises exactly what
    servers/jeol/server.py::get_instrument_state does and reports which
    accessors are real and which were guesses. Whatever fails here becomes an
    explicit null with a reason rather than a wrong value.
    """
    from PyJEM import TEM3

    eos, ht, gun, scan, det3, lens = (
        TEM3.EOS3(), TEM3.HT3(), TEM3.GUN3(),
        TEM3.Scan3(), TEM3.Detector3(), TEM3.Lens3(),
    )
    checks = [
        ("magnification", lambda: eos.GetMagValue()),
        ("probe (spot size)", lambda: eos.GetSpotSize()),
        ("alpha", lambda: eos.GetAlpha()),
        ("probe mode", lambda: eos.GetProbeMode()),
        ("function mode", lambda: eos.GetFunctionMode()),
        ("TEM/STEM mode", lambda: eos.GetTemStemMode()),
        ("high tension [V]", lambda: ht.GetHtValue()),
        ("camera length", lambda: eos.GetStemCamValue()),
        ("defocus (raw)", lambda: eos.GetDefocus()),
        ("OL coarse", lambda: lens.GetOLc()),
        ("OL fine", lambda: lens.GetOLf()),
        ("emission current [uA]", lambda: gun.GetEmissionCurrentValue()),
        ("scan rotation [deg]", lambda: scan.GetRotationAngleEx()),
        ("detector contrast", lambda: det3.GetCont(0)),
        ("detector brightness", lambda: det3.GetBrt(0)),
        ("screen position", lambda: det3.GetScreen()),
    ]
    _report("99", "full instrument state sweep", "see detail below")
    working, failed = [], []
    for label, call in checks:
        try:
            value = call()
            _detail(f"{label:24} -> {value!r}")
            working.append(label)
        except Exception as exc:
            _detail(f"{label:24} -> FAILED {type(exc).__name__}: {exc}")
            failed.append(label)
    _detail(f"{len(working)} readable, {len(failed)} unavailable")
    if failed:
        _detail(f"unavailable: {failed}")


# --- 98. the capture, for archiving off-instrument ------------------------

#: Where the capture lands. The importer on the analysis machine reads this.
CAPTURE_PATH = pathlib.Path(
    os.environ.get("NIMBUS_ONSCOPE_CAPTURE", "nimbus_onscope_capture.json")
)


@pyjem_only
@active_only
def test_98_capture_for_offline_archiving():
    """ACTIVE: one acquisition, recorded so it can be archived elsewhere.

    **This is how a first real acquisition happens on a PC that cannot have
    nimbus installed.** Rather than running the package here, this records
    exactly what the nimbus JEOL *server* would have replied — same field
    names, same vendor units — and saves the frame beside it. On the analysis
    machine, ``tools/import_capture.py`` replays those replies through the real
    client, the real snapshot builder, the real Zarr sink and the real NXem
    packager. Every layer is genuine except the socket.

    So the acquisition is real, the metadata is real, and the resulting `.nxs`
    is a real JEOL archive — without installing anything here beyond what PyJEM
    already needs.

    Two files are written: ``nimbus_onscope_capture.json`` and
    ``capture_haadf.npy``. Send back both, along with the report.
    """
    import numpy as np
    from PyJEM import TEM3

    _report("98", "capture for offline archiving", "see detail below")

    eos, ht, gun = TEM3.EOS3(), TEM3.HT3(), TEM3.GUN3()
    scan, det3 = TEM3.Scan3(), TEM3.Detector3()

    # Field names and units are the JEOL server's wire contract, NOT nimbus
    # units — magnification unitless, camera length nm, rotation degrees,
    # defocus raw, emission current microamps. Deviating here would mean the
    # importer converts differently from the real client, so the archive would
    # not be the one a live run produces, which is the entire point.
    state, unavailable = {}, {}

    def read(field, getter):
        try:
            state[field] = getter()
        except Exception as exc:
            unavailable[field] = f"{type(exc).__name__}: {exc}"

    read("magnification", lambda: float(eos.GetMagValue()[0]))
    read("probe", lambda: int(eos.GetSpotSize()))
    read("high_tension", lambda: float(ht.GetHtValue()))
    read("imaging_mode", lambda: ("TEM", "STEM")[int(eos.GetTemStemMode())])
    read("function_mode", lambda: str(eos.GetFunctionMode()[1]))
    read("camera_length_nm", lambda: float(eos.GetStemCamValue()[0]) * 1e6)
    read("rotation_deg", lambda: float(scan.GetRotationAngleEx()))
    read("defocus_raw", lambda: int(eos.GetDefocus()))
    # EMISSION current, named as such. It is not the beam current at the
    # specimen — apertures and spot-size selection sit between them — and it
    # filled probe_current until 2026-08-19, which was wrong by orders of
    # magnitude. Recorded because it tracks gun health, not for dose.
    read("emission_current_ua", lambda: float(gun.GetEmissionCurrentValue()))
    # From the detector service, NOT Detector3.GetCont/GetBrt — those returned
    # 0 in every run on this instrument while the HAADF's real gain was 49168
    # and later 64259, so the previous captures archived both fields as zero.
    # Confirmed against FEMTUS, which reports the same quantity as a
    # percentage: 49168/65535 = 75.0255588617, and FEMTUS said 75.0255588617.
    # The server was fixed on 2026-08-17; this is the capture side of the same
    # bug, and it would have written zeros into the next archive.
    def _setting(key):
        det_for_gain, _ = _haadf_detector("98")
        if det_for_gain is None:
            raise RuntimeError("no HAADF to read %s from" % (key,))
        value = det_for_gain.get_detectorsetting().get(key)
        if value is None:
            raise KeyError("%s absent from get_detectorsetting()" % (key,))
        return int(value)

    read("detector_gain", lambda: _setting("GainIndex"))
    read("detector_offset", lambda: _setting("OffsetIndex"))

    for field, value in sorted(state.items()):
        _detail(f"{field:28} -> {value!r}")
    if unavailable:
        _detail(f"{'unavailable':28} -> {sorted(unavailable)}")

    capture = {
        "captured_at": datetime.datetime.now().astimezone().isoformat(),
        "note": "replies as the nimbus JEOL server would send them (vendor units)",
        "identify": {},
        "get_instrument_state": dict(state, _unavailable=unavailable),
        "stage": None,
        # Raw angle index (0 = 0 deg, 1 = 7 deg, 2 = 90 deg), converted by the
        # client exactly as the server's route would be. Left null if it cannot
        # be read, which the client maps to UNKNOWN rather than to a position.
        "screen_position": None,
        "haadf": None,
    }

    read_gun = _try("98", "GUN3.GetGunTypeEx()", gun.GetGunTypeEx)
    capture["identify"] = {"model": "f200", "gun_type": read_gun, "offline": False}

    stage = _try("98", "Stage3.GetPos()", TEM3.Stage3().GetPos)
    if stage is not None:
        capture["stage"] = [float(v) for v in stage]

    screen = _try("98", "Detector3.GetScreen()", det3.GetScreen)
    if screen is not None:
        capture["screen_position"] = int(screen)

    # The frame.
    det, name = _haadf_detector("98", insert=True)
    if det is not None:
        size = 512
        ok = _ok("98", "set_imaging_area", det.set_imaging_area(Width=size, Height=size))
        ok = _ok("98", "set_scanmode(0)", det.set_scanmode(0)) and ok
        raw = det.snapshot_rawdata() if ok else {"status": "not attempted"}
        if isinstance(raw, (bytes, bytearray, memoryview)):
            image = np.frombuffer(raw, dtype=np.dtype("<i2")).reshape((size, size))
            _save_array("capture_haadf", image)

            pixel_size_m = None
            try:
                settings = det.get_detectorsetting()
                ppm = (settings.get("OutputImageInformation") or {}).get(
                    "PixelsPerMeter"
                )
                horizontal = float(ppm["Horizontal"])
                pixel_size_m = 1.0 / (horizontal * float(state["magnification"]))
            except Exception as exc:
                _detail(f"pixel size unavailable: {type(exc).__name__}: {exc}")

            capture["haadf"] = {
                "array_file": "capture_haadf.npy",
                "shape": [size, size],
                "dtype": "<i2",
                "pixel_size_m": pixel_size_m,
                "detector": name,
            }
            _detail(f"{'captured frame':28} -> {size}x{size}, {pixel_size_m!r} m/px")
        else:
            _detail(f"no frame: snapshot_rawdata returned {type(raw).__name__}")
            _detail(f"  {raw!r}")

    CAPTURE_PATH.write_text(json.dumps(capture, indent=2, default=str), encoding="utf-8")
    _detail(f"wrote {CAPTURE_PATH.resolve()}")
    _detail("SEND BACK: this JSON, capture_haadf.npy, and the report")


# --- the Spectra over AutoScript -----------------------------------------

AUTOSCRIPT_HOST = os.environ.get("NIMBUS_MICROSCOPE_HOST", "localhost")

_AUTOSCRIPT_CLIENT = None

_SPECTROSCOPY_WORDS = (
    "eds",
    "edx",
    "xray",
    "x_ray",
    "spectr",
    "analy",
    "elemental",
    "drift_tube",
    "eels",
)


def _autoscript_client():
    global _AUTOSCRIPT_CLIENT
    if _AUTOSCRIPT_CLIENT is None:
        from autoscript_tem_microscope_client import TemMicroscopeClient

        client = TemMicroscopeClient()
        client.connect(AUTOSCRIPT_HOST)
        _AUTOSCRIPT_CLIENT = client
    return _AUTOSCRIPT_CLIENT


def _children(node):
    for name in sorted(dir(node)):
        if name.startswith("_"):
            continue
        try:
            yield name, getattr(node, name), None
        except Exception as exc:
            yield name, None, exc


def _walk(node, path, depth, seen, limit=3):
    if depth > limit or id(node) in seen:
        return
    seen.add(id(node))
    for name, child, exc in _children(node):
        child_path = f"{path}.{name}"
        if exc is not None:
            _detail(f"{child_path:52} -> FAILED {type(exc).__name__}: {exc}")
            continue
        if callable(child):
            _detail(f"{child_path:52} -> callable")
            continue
        if isinstance(child, (str, int, float, bool, bytes, type(None))):
            _detail(f"{child_path:52} -> {child!r}")
            continue
        if isinstance(child, (list, tuple, dict, set)):
            _detail(f"{child_path:52} -> {type(child).__name__} {child!r}")
            continue
        _detail(f"{child_path:52} -> {type(child).__name__}")
        _walk(child, child_path, depth + 1, seen, limit)


def _spectroscopy_hits(node, path, depth, hits, seen, limit=3):
    if depth > limit or id(node) in seen:
        return hits
    seen.add(id(node))
    for name, child, exc in _children(node):
        child_path = f"{path}.{name}"
        if any(word in name.lower() for word in _SPECTROSCOPY_WORDS):
            kind = (
                f"FAILED {type(exc).__name__}"
                if exc is not None
                else ("callable" if callable(child) else type(child).__name__)
            )
            hits.append((child_path, kind))
        if exc is None and not callable(child) and not isinstance(
            child, (str, int, float, bool, bytes, type(None), list, tuple, dict, set)
        ):
            _spectroscopy_hits(child, child_path, depth + 1, hits, seen, limit)
    return hits


@autoscript_only
def test_A1_autoscript_import_and_version():
    """Which AutoScript is this? Version pins every later finding.

    The wiki's autoscript page holds claims only 'pending capture'; the
    capture starts by recording exactly which client TFS installed here.
    """
    import autoscript_tem_microscope_client as asc

    version = None
    for attr in ("__version__", "version", "VERSION"):
        version = getattr(asc, attr, None)
        if version is not None:
            break
    _report("A1", "autoscript_tem_microscope_client version", version)
    _detail(f"{'module file':28} -> {getattr(asc, '__file__', None)!r}")
    _detail(
        f"{'top-level names':28} -> "
        f"{[n for n in dir(asc) if not n.startswith('_')]!r}"
    )
    _try("A1", "TemMicroscopeClient", lambda: asc.TemMicroscopeClient)


@autoscript_only
def test_A2_service_attribute_tree():
    """Walk the whole client tree: the API surface nothing has documented here.

    The COM entity pages were built from wrapper dumps; this is AutoScript's
    equivalent. Depth-bounded, callables listed but never called — the dump
    is what turns every stub route in autoscript.py into a real one.
    """
    client = _autoscript_client()
    _report(
        "A2",
        f"AutoScript client attribute tree at host {AUTOSCRIPT_HOST!r}",
        "see detail below",
    )
    _try("A2", "service.system.name", lambda: client.service.system.name)
    _try("A2", "service.system.version", lambda: client.service.system.version)
    _try(
        "A2",
        "service.autoscript.server.version",
        lambda: client.service.autoscript.server.version,
    )
    _walk(client, "client", 0, set())


@autoscript_only
def test_A3_stage_position_shape():
    """Does the stage read back as the (x, y, z, a, b) floats we assumed?

    AutoScriptTransport._get_stage_pos was written from documentation, not a
    live SDK: attribute path, axis order and units are all assumptions this
    check either confirms or corrects before anything drives through them.
    """
    client = _autoscript_client()
    position = client.specimen.stage.position
    _report("A3", "client.specimen.stage.position", position)
    _detail(f"{'type':28} -> {type(position).__name__}")
    _detail(
        f"{'attributes':28} -> "
        f"{[n for n in dir(position) if not n.startswith('_')]!r}"
    )
    values = {}
    for axis in ("x", "y", "z", "a", "b"):
        value = getattr(position, axis, None)
        values[axis] = value
        _detail(f"{'axis ' + axis:28} -> {value!r} ({type(value).__name__})")
    _try("A3", "stage.position.coordinate_system", lambda: position.coordinate_system)
    _try("A3", "stage.limits", lambda: client.specimen.stage.limits)
    _try("A3", "stage.holder_type", lambda: client.specimen.stage.holder_type)

    absent = [axis for axis, value in values.items() if value is None]
    _detail(
        "AutoScriptTransport._get_stage_pos assumes five float axes "
        f"(x, y, z, a, b); absent here: {absent!r}"
    )
    not_numeric = [
        axis
        for axis, value in values.items()
        if value is not None and not isinstance(value, (int, float))
    ]
    _detail(f"{'axes that are not numeric':28} -> {not_numeric!r}")
    # ``b`` alone may be None: measured on the Talos (2026-08-24) with what is
    # presumably a single-tilt holder, and _get_stage_pos now records an
    # absent axis as NaN. Any other axis missing is still a real failure.
    if absent == ["b"]:
        _detail("b is None — known shape (single-tilt holder / four-axis stage)")
    else:
        assert not absent, f"axes missing from the AutoScript stage position: {absent}"
    assert not not_numeric, f"axes that float() will not accept: {not_numeric}"


@autoscript_only
def test_A4_is_eds_reachable_from_autoscript():
    """THE open question: can AutoScript do EDS, or does that stay with TIA?

    On the COM path EDS comes from TIA's XrayServer. If nothing
    spectroscopy-shaped exists in this tree, the AutoScript path can never
    cover the EDS experiments and the ZMQ server stays mandatory for them —
    an answer worth having either way, so an empty hit list is a finding.
    """
    client = _autoscript_client()
    _report(
        "A4",
        "does AutoScript expose EDS, or is TIA XrayServer still the only path",
        "see detail below",
    )
    for path in (
        "detectors.camera_detectors",
        "detectors.scanning_detectors",
        "detectors.detector_types",
        "analysis",
        "acquisition",
    ):
        node = client
        for part in path.split("."):
            node = getattr(node, part, None)
            if node is None:
                break
        if node is None:
            _detail(f"{path:52} -> absent")
            continue
        shown = "callable" if callable(node) else repr(node)
        _detail(f"{path:52} -> {shown}")

    hits = _spectroscopy_hits(client, "client", 0, [], set())
    _detail(f"{'spectroscopy-shaped names found':52} -> {len(hits)}")
    for path, kind in hits:
        _detail(f"{path:52} -> {kind}")
    if not hits:
        _detail("nothing spectroscopy-shaped in the tree: EDS stays a COM/TIA job")


@autoscript_only
def test_A5_is_the_com_stack_on_this_pc_too():
    """Do both control paths coexist on this PC, or is AutoScript alone?

    Decides whether spectra_server.py can even be deployed here and what the
    fallback story is. GetActiveObject and registry reads only — this probe
    must never start TIA on a machine where it was deliberately not running.
    """
    try:
        import comtypes.client
    except Exception as exc:
        _report("A5", "comtypes importable here", f"NO: {type(exc).__name__}: {exc}")
        return

    _report("A5", "is the COM/TIA stack present alongside AutoScript", "see detail")
    prog_ids = (
        "ESVision.Application",
        "TEMScripting.Instrument",
        "TEMScripting.Instrument.1",
        "Tecnai.Instrument",
    )

    try:
        import winreg
    except Exception as exc:
        _detail(f"{'winreg':52} -> unavailable ({type(exc).__name__}: {exc})")
        winreg = None

    for prog_id in prog_ids:
        if winreg is None:
            break
        try:
            with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, prog_id) as key:
                clsid = winreg.QueryValue(key, "CLSID")
            _detail(f"{'registered ' + prog_id:52} -> CLSID {clsid}")
        except OSError as exc:
            _detail(f"{'registered ' + prog_id:52} -> no ({exc.__class__.__name__})")

    for prog_id in prog_ids:
        try:
            obj = comtypes.client.GetActiveObject(prog_id)
            _detail(f"{'running ' + prog_id:52} -> {obj!r}")
        except Exception as exc:
            _detail(f"{'running ' + prog_id:52} -> no ({type(exc).__name__}: {exc})")
    _detail("GetActiveObject only: nothing here starts TIA or the COM server")


# --- writing the report --------------------------------------------------


@pytest.fixture(scope="module", autouse=True)
def _write_report_at_the_end():
    """Write the collected findings once, after every test in this module."""
    yield
    path = write_report()
    print(f"\n\n=== report written to {path.resolve()} ===")
    print("Send that file back — it is the deliverable.")


# --- running without pytest ----------------------------------------------


def _main() -> int:
    """Run every check directly, no pytest needed.

    The vjem environment on a microscope PC may not have pytest, and asking
    for an install on a new instrument to answer questions about that
    instrument is backwards. This runs the same checks with the standard
    library alone:

        set NIMBUS_ONSCOPE=1
        python test_instrument_discovery.py

    Active checks still require NIMBUS_ONSCOPE_ACTIVE=1; they are skipped
    otherwise, exactly as under pytest.
    """
    if os.environ.get("NIMBUS_ONSCOPE") != "1":
        print("Refusing to touch the instrument without NIMBUS_ONSCOPE=1.")
        return 1
    if not (_HAS_PYJEM or _HAS_AUTOSCRIPT):
        print("Neither PyJEM nor AutoScript is importable here. Run this on the")
        print("microscope PC, in the environment where the vendor SDK is")
        print("installed (e.g. vjem on the JEOL, the AutoScript interpreter on")
        print("the Spectra).")
        return 1

    available = {"PyJEM": _HAS_PYJEM, "AutoScript": _HAS_AUTOSCRIPT}

    active = os.environ.get("NIMBUS_ONSCOPE_ACTIVE") == "1"
    checks = [
        (name, obj)
        for name, obj in sorted(globals().items())
        if name.startswith("test_") and callable(obj)
    ]

    for name, func in checks:
        # The decorator sets this; no name matching. See ``active_only``.
        is_active = getattr(func, "_onscope_active", False)
        if is_active and not active:
            print(f"\n--- {name}: SKIPPED (needs NIMBUS_ONSCOPE_ACTIVE=1)")
            continue
        needs = getattr(func, "_onscope_needs", None)
        if needs is not None and not available.get(needs, False):
            print(f"\n--- {name}: SKIPPED ({needs} not importable here)")
            continue
        print(f"\n--- {name}")
        try:
            func()
        except (KeyboardInterrupt, SystemExit):
            # Ctrl-C must ABORT, not advance to the next check. Catching
            # BaseException here would swallow it and move on — and in active
            # mode the next check may nudge focus or move the stage, so "stop"
            # has to mean stop. The report is written before re-raising, so an
            # interrupted run still yields everything gathered up to that point.
            print("\n    !! interrupted — aborting remaining checks")
            write_report()
            raise
        except BaseException as exc:  # noqa: BLE001 - a failure is a finding
            print(f"    !! {type(exc).__name__}: {exc}")
            FINDINGS.append(
                {
                    "item": name,
                    "question": "raised",
                    "value": f"{type(exc).__name__}: {exc}",
                    "detail": traceback.format_exc().strip().splitlines()[-3:],
                }
            )

    path = write_report()
    print(f"\n\n=== report written to {path.resolve()} ===")
    print("Send that file back — it is the deliverable.")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
