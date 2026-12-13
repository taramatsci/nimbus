"""Return the column from quasi-parallel STEM to normal STEM (SOP 6.11).

The alignment leaves the condenser under FLC and the alignment deflectors
wherever the run put them. Going back is three things, in this order:

1. **Release every lens under FLC.** FLC is one register per lens, shared by
   every function mode (F200, 2026-11-16), so one release per lens returns it
   to its preset in *all* modes. No remembered lens value is needed: the
   preset is the normal value.
2. **Deflectors back to a recorded normal-STEM baseline**, in capped writes
   through :class:`OpticsSession`: BA1/BA2 once (shared between modes), CL stig
   and PLA in each mode the baseline covers (they are per mode).
3. **The operator** puts the normal condenser aperture back and sets the
   probe size. nimbus moves no aperture and never presses probe size.

Deflectors are the part that needs a baseline, because there is no "preset"
for a hand-set alignment deflector. :func:`capture_baseline` records one from
a column in normal STEM; :func:`baseline_from_snapshot` builds a partial one
from a single-mode optics read (e.g. ``nbd-session`` s01). A mode the baseline
does not cover is left as it is and reported -- a guessed deflector value is
a misaligned beam with nothing saying so.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from ..optics_session import (
    PER_MODE_DEFLECTORS,
    SHARED_DEFLECTORS,
    WRITABLE_LENSES,
    OpticsSession,
)

#: The mode normal STEM imaging ends in.
FINAL_MODE = "MAG"


def _mode_name(function_mode: dict | None) -> str | None:
    return None if not function_mode else str(function_mode.get("name"))


def baseline_from_snapshot(optics: dict, *, source: str = "") -> dict:
    """A (partial) baseline from one optics read: shared deflectors + that mode."""
    mode = _mode_name(optics.get("function_mode"))
    deflectors = optics.get("deflectors", {})
    return {
        "shared": {n: list(deflectors[n]) for n in SHARED_DEFLECTORS if n in deflectors},
        "modes": {mode: {n: list(deflectors[n]) for n in PER_MODE_DEFLECTORS if n in deflectors}}
        if mode else {},
        "source": source or "optics snapshot",
        "taken_utc": None,
    }


def capture_baseline(microscope: Any, modes: tuple[str, ...] = ("Alignment", "MAG"),
                     *, source: str = "") -> dict:
    """Read the normal-STEM deflectors in every mode; end in the starting mode.

    Run it on a column in normal STEM -- after :func:`return_to_normal_stem`,
    or at the start of a session before anything is aligned.
    """
    start = microscope.get_function_mode()
    out = {"shared": {}, "modes": {}, "source": source or "capture_baseline",
           "taken_utc": datetime.now(timezone.utc).isoformat()}
    try:
        for mode in modes:
            microscope.select_function_mode(mode, settle_s=0.0)
            optics = microscope.get_optics_state()
            deflectors = optics["deflectors"]
            out["modes"][mode] = {n: list(deflectors[n]) for n in PER_MODE_DEFLECTORS}
            if not out["shared"]:
                out["shared"] = {n: list(deflectors[n]) for n in SHARED_DEFLECTORS}
            # A lens still under FLC means this is not normal STEM.
            under = sorted(n for n, lens in optics["lenses"].items()
                           if n in WRITABLE_LENSES and lens.get("flc"))
            if under:
                out.setdefault("warnings", []).append(
                    f"{mode}: {', '.join(under)} under FLC -- not a normal-STEM column")
    finally:
        microscope.select_function_mode(_mode_name(start) or FINAL_MODE, settle_s=0.0)
    return out


def save_baseline(baseline: dict, path: str | Path) -> Path:
    path = Path(path)
    path.write_text(json.dumps(baseline, indent=2), encoding="utf-8")
    return path


def load_baseline(path: str | Path) -> dict:
    """A baseline file, or a ``nbd-session`` ``session.json`` (its s01 snapshot)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "shared" in data and "modes" in data:
        return data
    for key in ("s01_snapshot", "n01_kept_alignment"):
        optics = (data.get(key) or {}).get("optics")
        if isinstance(optics, dict) and "deflectors" in optics:
            return baseline_from_snapshot(optics, source=f"{path} ({key})")
    raise ValueError(f"{path} holds neither a baseline nor an s01 optics snapshot")


def _hexpair(value: Any) -> Any:
    return [f"{int(v):04X}" for v in value] if isinstance(value, (list, tuple)) else value


def return_to_normal_stem(microscope: Any, baseline: dict, *,
                          ask: Callable[[str], str] | None = None,
                          final_mode: str = FINAL_MODE) -> dict:
    """SOP 6.11. Returns what was done and what still differs from the baseline."""
    start = microscope.get_optics_state()
    report: dict[str, Any] = {"released": [], "deflectors": {}, "not_covered": [],
                              "mismatches": {}}
    with OpticsSession(microscope) as optics:
        for name in WRITABLE_LENSES:
            if start["lenses"].get(name, {}).get("flc"):
                optics.release_lens(name, why="SOP 6.11: back to the preset")
                report["released"].append(name)
        for name, (x, y) in baseline.get("shared", {}).items():
            before = optics.state()["deflectors"][name]
            optics.move_deflector(name, x, y, why="SOP 6.11: normal-STEM baseline")
            report["deflectors"][name] = {"from": _hexpair(before), "to": _hexpair([x, y])}
        modes = baseline.get("modes", {})
        for mode in ("Alignment", "MAG"):
            if mode not in modes:
                report["not_covered"].append(mode)
        for mode, values in modes.items():
            optics.select_function_mode(mode, why="SOP 6.11: per-mode deflectors")
            for name, (x, y) in values.items():
                before = optics.state()["deflectors"][name]
                optics.move_deflector(name, x, y, why=f"SOP 6.11: {mode} baseline")
                report["deflectors"][f"{name}@{mode}"] = {"from": _hexpair(before),
                                                          "to": _hexpair([x, y])}
        optics.select_function_mode(final_mode, why="SOP 6.11: end in normal STEM imaging")
        optics.keep()  # the point of the run is the new state

    # Read back every covered mode against the baseline.
    for mode, values in baseline.get("modes", {}).items():
        microscope.select_function_mode(mode, settle_s=0.0)
        now = microscope.get_optics_state()
        for name, want in list(values.items()) + list(baseline.get("shared", {}).items()):
            have = now["deflectors"].get(name)
            if list(have or []) != list(want):
                report["mismatches"][f"{name}@{mode}"] = {"want": _hexpair(want), "have": _hexpair(have)}
        still = sorted(n for n in WRITABLE_LENSES if now["lenses"].get(n, {}).get("flc"))
        if still:
            report["mismatches"][f"flc@{mode}"] = still
    microscope.select_function_mode(final_mode, settle_s=0.0)

    if ask is not None:
        for instruction in (
            "Put the normal condenser aperture back in and centre it.",
            "Set the probe size you use for normal STEM (e.g. 10).",
            "Insert the HAADF and set the scan to Scan mode if you will image.",
        ):
            while str(ask(f"{instruction}\n  'done' when ready: ")).strip().lower() != "done":
                pass
    report["complete"] = not report["mismatches"]
    return report
