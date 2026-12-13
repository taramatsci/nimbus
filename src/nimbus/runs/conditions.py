"""Declared pre- and postconditions per experiment (H-5 item 2, 2026-11-30).

Each experiment declares, here and written by a person:

- its **reversibility class**: what it changes physically, so a caller (the
  operator, later the agent) knows what undoing it means;
- **before**: what the instrument must read before the first acquisition. A
  reading that disagrees stops the run before anything is acquired, naming the
  field;
- **after**: what the instrument must read once the run has finished. Most
  experiments promise to leave the column as they found it; a reading that
  disagrees is recorded, and the run raises naming the field (its data kept).

Every reading, before and after, is written to the archive
(``entry/nimbus_conditions``), so a replay knows the state the run started in --
the particle-loop decision-input gap.

**Unreadable is not wrong.** An instrument that cannot report a field (no
``ScreenReadable`` on this client, a server too old for the route, a read that
raises) records it as unknown, and the condition is not checked. What each
vendor can read differs; refusing a run for that would refuse every TFS run on
JEOL's terms, and the reverse.

``run_context(experiment, microscope=...)`` checks the declaration for
``experiment`` itself, so the experiments do not each carry this code.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable

#: The physical classes. Shown to whoever asks to run the experiment.
REVERSIBILITY = {
    "beam": "beam exposure only: no optics, stage or mode change left behind",
    "beam+stage": "beam exposure and stage motion (tilt) not undone at the end",
    "beam+mode": "beam exposure, and a function-mode change within TEM made and "
                 "verified by the experiment",
}


class PreconditionError(RuntimeError):
    """The instrument was not in the declared state; nothing was acquired."""


class PostconditionError(RuntimeError):
    """The run finished but left the instrument other than declared; data kept."""


# --- readings ------------------------------------------------------------------------


def _screen(m: Any) -> Any:
    from ..microscopes.capabilities import ScreenReadable

    if not isinstance(m, ScreenReadable):
        raise _Unreadable("no ScreenReadable")
    position = m.get_screen_position()
    value = getattr(position, "value", position)
    if value in ("unknown", None):
        raise _Unreadable("the instrument reports the screen as unknown")
    return value


def _function_mode(m: Any) -> dict:
    from ..microscopes.capabilities import FunctionModeControl, TEMCameraImager

    if not isinstance(m, (FunctionModeControl, TEMCameraImager)):
        raise _Unreadable("no function-mode reading")
    return m.get_function_mode() or {}


def _imaging_mode(m: Any) -> Any:
    value = _function_mode(m).get("imaging_mode")
    if value is None:
        raise _Unreadable("the instrument reports no imaging mode")
    return value


def _function_mode_name(m: Any) -> Any:
    value = _function_mode(m).get("name")
    if value is None:
        raise _Unreadable("the instrument reports no function-mode name")
    return value


def _beam_blanked(m: Any) -> Any:
    from ..microscopes.capabilities import BeamBlanker

    if not isinstance(m, BeamBlanker):
        raise _Unreadable("no BeamBlanker")
    return bool(m.get_beam_blanked())


def _haadf_inserted(m: Any) -> Any:
    from ..microscopes.capabilities import DetectorMechanics

    if not isinstance(m, DetectorMechanics):
        raise _Unreadable("no DetectorMechanics")
    return bool(m.get_detector_inserted())


class _Unreadable(Exception):
    """This instrument cannot report the field: recorded as unknown."""


#: Field -> reader. A reader raises ``_Unreadable`` when the field cannot be
#: read on this instrument; any other exception is recorded as a failed read.
READERS: dict[str, Callable[[Any], Any]] = {
    "imaging_mode": _imaging_mode,
    "function_mode": _function_mode_name,
    "screen": _screen,
    "beam_blanked": _beam_blanked,
    "haadf_inserted": _haadf_inserted,
}


# --- declarations ---------------------------------------------------------------------


@dataclass(frozen=True)
class Expect:
    """``field`` must read ``value``; ``why`` is shown when it does not."""

    field: str
    value: Any
    why: str


@dataclass(frozen=True)
class Declaration:
    experiment: str
    reversibility: str
    #: Checked before the first acquisition.
    before: tuple[Expect, ...] = ()
    #: Fields that must read the same after the run as before it.
    unchanged: tuple[str, ...] = ()
    #: Fields read and archived, before and after, but not checked.
    recorded: tuple[str, ...] = ("imaging_mode", "function_mode", "screen",
                                 "beam_blanked", "haadf_inserted")

    def fields(self) -> list[str]:
        names = [e.field for e in self.before] + list(self.unchanged) + list(self.recorded)
        return list(dict.fromkeys(names))


_STEM = Expect("imaging_mode", "STEM",
               "this experiment rasters or parks a STEM probe; in TEM there is none")
_TEM = Expect("imaging_mode", "TEM", "this experiment images with the TEM camera")
_SCREEN_UP = Expect("screen", "up",
                    "the camera is below the fluorescent screen: a lowered screen "
                    "blocks every pattern")
_AS_FOUND = ("imaging_mode", "function_mode", "screen", "beam_blanked", "haadf_inserted")
#: TEM experiments select their own function mode (MAG / DIFF) and verify it.
_AS_FOUND_BUT_MODE = ("imaging_mode", "screen", "beam_blanked", "haadf_inserted")

DECLARATIONS: dict[str, Declaration] = {d.experiment: d for d in (
    Declaration("lut_4dstem", "beam", before=(_STEM, _SCREEN_UP), unchanged=_AS_FOUND),
    Declaration("pointwise_4dstem", "beam", before=(_STEM, _SCREEN_UP),
                unchanged=_AS_FOUND),
    Declaration("single_frame", "beam", before=(_STEM,), unchanged=_AS_FOUND),
    Declaration("point_eds", "beam", before=(_STEM,), unchanged=_AS_FOUND),
    Declaration("eds_map", "beam", before=(_STEM,), unchanged=_AS_FOUND),
    Declaration("particle_loop", "beam", before=(_STEM,), unchanged=_AS_FOUND),
    Declaration("tilt_series", "beam+stage", before=(_STEM,), unchanged=_AS_FOUND),
    Declaration("tracked_tilt_series", "beam+stage", before=(_STEM,), unchanged=_AS_FOUND),
    Declaration("saed", "beam+mode", before=(_TEM, _SCREEN_UP),
                unchanged=_AS_FOUND_BUT_MODE),
    Declaration("tem_camera_image", "beam+mode", before=(_TEM, _SCREEN_UP),
                unchanged=_AS_FOUND_BUT_MODE),
)}


# --- checking ---------------------------------------------------------------------------


@dataclass
class Reading:
    field: str
    value: Any = None
    #: "ok", "unreadable" (this instrument cannot say) or "error" (the read failed).
    status: str = "ok"
    detail: str | None = None


def read_state(microscope: Any, fields: list[str]) -> dict[str, Reading]:
    out = {}
    for name in fields:
        try:
            out[name] = Reading(name, READERS[name](microscope))
        except _Unreadable as exc:
            out[name] = Reading(name, status="unreadable", detail=str(exc))
        except Exception as exc:  # noqa: BLE001 - recorded; unknown is not wrong
            out[name] = Reading(name, status="error", detail=f"{type(exc).__name__}: {exc}")
    return out


@dataclass
class ConditionCheck:
    """One run's declared conditions and what the instrument read."""

    declaration: Declaration
    before: dict[str, Reading] = field(default_factory=dict)
    after: dict[str, Reading] = field(default_factory=dict)
    failed_before: list[str] = field(default_factory=list)
    failed_after: list[str] = field(default_factory=list)

    def check_before(self, microscope: Any) -> None:
        self.before = read_state(microscope, self.declaration.fields())
        for expect in self.declaration.before:
            got = self.before[expect.field]
            if got.status == "ok" and got.value != expect.value:
                self.failed_before.append(
                    f"{expect.field} is {got.value!r}, must be {expect.value!r}: {expect.why}")
        if self.failed_before:
            raise PreconditionError(
                f"{self.declaration.experiment} not started, nothing acquired: "
                + "; ".join(self.failed_before))

    def check_after(self, microscope: Any) -> None:
        self.after = read_state(microscope, self.declaration.fields())
        for name in self.declaration.unchanged:
            a, b = self.before.get(name), self.after.get(name)
            if a and b and a.status == "ok" and b.status == "ok" and a.value != b.value:
                self.failed_after.append(f"{name} was {a.value!r} before, {b.value!r} after")

    def postcondition_error(self) -> PostconditionError | None:
        if not self.failed_after:
            return None
        return PostconditionError(
            f"{self.declaration.experiment} finished, its data is kept, but it left the "
            "instrument other than declared: " + "; ".join(self.failed_after)
            + ". Check it at the console before the next run.")

    def record(self) -> dict[str, Any]:
        """For the archive: strings and numbers only."""
        def readings(state):
            return json.dumps({k: {"value": r.value, "status": r.status, "detail": r.detail}
                               for k, r in state.items()})

        d = self.declaration
        return {
            "experiment": d.experiment, "reversibility": d.reversibility,
            "reversibility_meaning": REVERSIBILITY.get(d.reversibility, ""),
            "declared_before": json.dumps([{"field": e.field, "value": e.value, "why": e.why}
                                           for e in d.before]),
            "declared_unchanged": json.dumps(list(d.unchanged)),
            "read_before": readings(self.before),
            "read_after": readings(self.after) if self.after else "null",
            "failed_before": json.dumps(self.failed_before),
            "failed_after": json.dumps(self.failed_after),
        }


def declaration_for(experiment: str) -> Declaration | None:
    return DECLARATIONS.get(experiment)
