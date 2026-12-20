"""Bounded, restorable changes to the condenser optics.

The quasi-parallel (nanobeam) alignment moves the condenser lenses through FLC
and the alignment deflectors, often in two function modes. This is the one
place a workflow does that, so that three things are true of every run:

1. **No single write is larger than the step cap** for that knob. The caps
   here are deliberately tight first-run values -- one tenth of the largest
   step made by hand on the F200 on 2026-11-05 -- to be revisited after the
   first runs on the instrument. They are caps per write, not limits on where a
   knob may end up: a larger move is several writes, each read back.
   **One exception, named:** :meth:`OpticsSession.jump_lens` takes CM or CL3
   to a recorded target in one write, as the operator does in the one-step
   nanobeam route (user decision 2026-12-18: the scale measured on that route
   came from a single FLC write, and ramp vs jump is not known to be the same
   state). It is recorded as a jump.
2. **The column is put back** when the session ends, however it ends. A lens
   that started off FLC is released (the dialogue's Reset), which returns it to
   its preset without needing any remembered value; a lens that started under
   FLC is written back to its starting FLC value; deflectors are written back
   to what was read at the start.
3. **Every write is recorded** -- before, after, and the caller's reason -- so
   a run can be reconstructed afterwards.

What is per mode, and what is not
---------------------------------
Measured on the F200:

* **CL stigmator and PLA** keep a value per function mode (2026-11-09, and
  CL stig ALIGN 8E31/789A vs MAG 8B61/7B8A on 2026-11-16). Restored by
  visiting every mode the run touched and writing back *that mode's*
  baseline.
* **BA1 and BA2** are shared between modes. Restored once, from the very first
  snapshot -- never from a later mode's, which may already contain this run's
  changes.
* **FLC lens state is GLOBAL** (2026-11-16, CM and CL3 tested directly, then
  all four condenser lenses in a real alignment): one FLC switch and one
  value per lens, used in every mode. FLC off, each mode falls back to its own
  preset; releasing in one mode releases in all. So lenses are restored
  **once, from the first snapshot**, like BA1/BA2.

  This corrects the model this module was first built on ("every FLC lens
  value is stored separately for MAG and ALIGN", 2026-11-09). That was
  harmless while every session started with all lenses off FLC -- releasing
  is right in any mode -- but wrong the moment a session starts with a kept
  alignment under FLC: restoring mode by mode wrote each mode's snapshot of
  the *same* register in turn, and the last mode visited won.

Mode switches must go through :meth:`OpticsSession.select_function_mode` for
this to hold: a mode entered behind the session's back has no baseline.
"""

from __future__ import annotations

import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

#: How far OLf is rocked either side of its reference when no one says, in DAC
#: counts. Only a library default (the simulator's halo is tuned to it): the
#: nanobeam session asks the operator and offers :data:`OPERATOR_OLF_ROCK`.
#: The operator changes it per run (``OpticsSession.set_olf_rock``).
#:
#: **There is no fixed limit on OLf** (user decision 2026-12-11). The relative
#: window (0x300) and its ceiling (0x2000) are gone: in the per-CM loop OLf is
#: rocked in 0x1000 steps and taken to the smallest spot, which is further
#: than either allowed. Instead the **operator supplies the maximum OLf
#: value** (``olf_max``, an absolute DAC value); no OLf write above it is made.
#: OLf is still never used to *focus*: focus is CL3's job, in MAG on the HAADF
#: image. OLf is only borrowed in ALIGN and always goes back to its reference.
DEFAULT_OLF_ROCK = 0x0300

#: The rock the operator uses: "mostly in 0x1000 steps" (per-CM loop, 2026-12-11).
OPERATOR_OLF_ROCK = 0x1000

#: Wait after a function-mode switch, seconds, before the session goes on.
#: Measured on the F200 (STEM ALIGN <-> MAG, 2026-11-16): the call returns in
#: ~0.5 s with the read-back already right, but the image takes ~2 s more to
#: settle by eye. A camera frame taken inside that window is of a moving beam.
#: Waited on the instrument server, so a simulator pays nothing for it. Pass
#: ``settle_s=0`` where only DAC values are read.
MODE_SETTLE_S = 2.5

#: Largest single write per knob, in DAC counts. **First-run values**, one tenth
#: of the largest step logged by hand on 2026-11-05 (rounded down to 0x10):
#: CM 0x1000, CL1 0x1840 (67C0 -> 8000), CL3 0x12B0 (B6C0 -> A410),
#: BA1 0x2D30 (Y 6C20 -> 3EF0), BA2 0x04E0 (X 67F3 -> 6313), PLA 0x0360.
#: CL2 and the CL stigmator were never stepped by hand through FLC, so they get
#: a conservative 0x0100. Decide the real values after the first runs.
#: **BA2 raised to 0x200 on 2026-12-07**: on the F200 BA2 moves the halo only
#: ~0.005 px per count, so 0x70 took eight capped moves to close ~10 % of a
#: 30 px error, and the operator then moved it ~0x260 further by hand.
STEP_CAPS: dict[str, int] = {
    "CM": 0x0190,
    "CL1": 0x0260,
    "CL2": 0x0100,
    "CL3": 0x01D0,
    "BA1": 0x0480,
    "BA2": 0x0200,
    "CL_STIG": 0x0100,
    "PLA": 0x0050,
    # OLf has no step cap: a rock, or a condense to the smallest spot, is one
    # jump. It is bounded only by the operator's maximum OLf value.
}

#: Deflectors shared between function modes (measured 2026-11-05 and -09).
SHARED_DEFLECTORS = ("BA1", "BA2")

#: Deflectors whose value belongs to one function mode.
PER_MODE_DEFLECTORS = ("CL_STIG", "PLA")

WRITABLE_LENSES = ("CL1", "CL2", "CL3", "CM", "OLf")

#: Lenses :meth:`OpticsSession.jump_lens` may take to a target in one write.
JUMP_LENSES = ("CM", "CL3")


#: Warn when a deflector comes this close to either end of the 16-bit range.
#: On 2026-11-05 raising CL1 pushed BA1 Y to 0x3EF0, a quarter of the range.
HEADROOM_FRACTION = 0.25

_DAC_MAX = 0xFFFF


class OpticsStepError(ValueError):
    """A requested write is larger than the step cap for that knob."""


@dataclass
class RestoreReport:
    """What restoring the column did, and whether it got everything back."""

    actions: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    mismatches: dict[str, Any] = field(default_factory=dict)
    #: True when the session ended with :meth:`OpticsSession.keep` and no
    #: exception: the changes were deliberately left on the column.
    kept: bool = False

    @property
    def complete(self) -> bool:
        return not self.errors and not self.mismatches


def _link_lost(exc: BaseException) -> bool:
    """The server is unreachable or not answering: no later write will land."""
    return isinstance(exc, (ConnectionError, TimeoutError))


def _abandoned(report: "RestoreReport") -> "RestoreReport":
    report.errors.append("restore abandoned: the link to the microscope is gone; put the "
                         "optics back at the console (the session's events list every "
                         "write made)")
    return report


def _fold(name: Any) -> str:
    return "".join(ch for ch in str(name).upper() if ch not in " -_")


def mode_key(function_mode: dict | None) -> tuple:
    """A function mode as a dictionary key.

    By index where the instrument reports one, because the F200's names are
    not unique across TEM and STEM; by name otherwise.
    """
    if not function_mode:
        return ("?", "?")
    index = function_mode.get("index")
    ident = int(index) if index is not None else _fold(function_mode.get("name"))
    return (function_mode.get("imaging_mode"), ident)


class OpticsSession:
    """Context manager for every optics change a workflow makes.

    >>> with OpticsSession(microscope) as optics:
    ...     optics.nudge_deflector("BA1", dx=0x10, why="centre the probe")
    ...     optics.set_lens("CM", 0x0100, why="CM ramp step 1")
    ... # the column is back where it started; optics.restore_report says so
    """

    def __init__(self, microscope: Any, step_caps: dict[str, int] | None = None,
                 olf_rock: int | None = None, olf_max: int | None = None):
        for method in ("get_optics_state", "set_deflector", "set_lens_flc", "release_lens_flc"):
            if not callable(getattr(microscope, method, None)):
                raise TypeError(
                    f"{type(microscope).__name__} has no {method}(); it does not "
                    "implement OpticsControl."
                )
        self.microscope = microscope
        self.step_caps = dict(STEP_CAPS if step_caps is None else step_caps)
        #: How far OLf is rocked either side of its reference. Changed with
        #: :meth:`set_olf_rock`.
        self.olf_rock = DEFAULT_OLF_ROCK
        self.set_olf_rock(DEFAULT_OLF_ROCK if olf_rock is None else olf_rock)
        #: The largest OLf value any write may set (the operator's), or None:
        #: no limit, for a library caller that writes no OLf. The nanobeam
        #: session always asks the operator for it.
        self.olf_max = None if olf_max is None else int(olf_max)
        if self.olf_max is not None and not 0 < self.olf_max <= _DAC_MAX:
            raise ValueError(f"maximum OLf {self.olf_max:#x} is outside 0x1..{_DAC_MAX:#x}")
        self.events: list[dict[str, Any]] = []
        self.restore_report: RestoreReport | None = None
        self._initial: dict | None = None
        #: mode key -> the optics state when the session first entered it.
        self._baselines: dict[tuple, dict] = {}
        self._keep = False
        self._visit_order: list[tuple] = []

    # --- lifecycle -------------------------------------------------------

    def __enter__(self) -> OpticsSession:
        self._initial = self._snapshot_for_baseline()
        self._remember(self._initial)
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if self._keep and exc_type is None:
            # A finished alignment is the point of the run: leave it. The
            # starting state stays in ``baselines`` (and in the decision log)
            # so returning to normal STEM later is a deliberate step.
            self.restore_report = RestoreReport(kept=True)
            return False
        self.restore_report = self.restore()
        if not self.restore_report.complete:
            warnings.warn(
                "the optics were NOT fully restored: errors=%s mismatches=%s. "
                "Reset the lenses in the FLC dialogue and check BA1/BA2/CL stig/PLA "
                "against the session's starting values."
                % (self.restore_report.errors, self.restore_report.mismatches),
                RuntimeWarning,
                stacklevel=2,
            )
        return False  # never swallow the workflow's own exception

    def _snapshot_for_baseline(self) -> dict:
        """Read the optics, refusing if anything this session could change is unreadable.

        A knob whose starting value is unknown cannot be put back, so a
        session that might move it does not start.
        """
        state = self.microscope.get_optics_state()
        missing = [n for n in WRITABLE_LENSES if n not in state.get("lenses", {})]
        missing += [
            n for n in SHARED_DEFLECTORS + PER_MODE_DEFLECTORS
            if n not in state.get("deflectors", {})
        ]
        if missing or not state.get("function_mode"):
            raise RuntimeError(
                "cannot start an optics session: %s unreadable (%s). What cannot "
                "be read cannot be restored."
                % (missing or ["function_mode"], state.get("unavailable"))
            )
        return state

    def _remember(self, state: dict) -> None:
        key = mode_key(state["function_mode"])
        if key not in self._baselines:
            self._baselines[key] = state
            self._visit_order.append(key)

    def _record(self, action: str, name: str, why: str, reply: dict) -> None:
        self.events.append(
            {
                "action": action,
                "name": name,
                "why": why,
                "mode": mode_key(self.microscope.get_function_mode())
                if callable(getattr(self.microscope, "get_function_mode", None))
                else None,
                "before": reply.get("before"),
                "after": reply.get("after"),
            }
        )

    # --- reads -----------------------------------------------------------

    def keep(self) -> None:
        """Leave this session's changes on the column when it ends normally.

        For a completed alignment. An exception still restores everything:
        ``keep`` is a statement that the run *succeeded*, and a run that
        raised did not.
        """
        self._require_entered()
        self._keep = True

    @property
    def baselines(self) -> dict[tuple, dict]:
        """The optics of every mode, as first entered by this session."""
        return dict(self._baselines)

    def move_lens(self, name: str, target: int, why: str = "") -> dict | None:
        """Take a lens to ``target`` in writes no larger than its step cap."""
        self._require_entered()
        if name == "OLf":
            # No step cap on OLf: one write, bounded by the maximum OLf.
            return self.set_lens(name, int(target), why=why)
        reply = None
        current = self.state()["lenses"][name]["value"]
        cap = self.step_caps[name]
        while current != int(target):
            current += max(-cap, min(cap, int(target) - current))
            reply = self.set_lens(name, current, why=why)
        return reply

    def jump_lens(self, name: str, target: int, why: str = "") -> dict:
        """Take CM or CL3 to a recorded ``target`` in one FLC write, past the step cap.

        The one-step nanobeam route (operator 2026-12-17, decided 2026-12-18)
        types CM and CL3 straight to their values; a capped ramp is a different
        route, and the scale measured on the jump may not hold for it. Only the
        lenses in :data:`JUMP_LENSES` may jump; OLf has its own bound
        (:meth:`set_lens`). Restored like any other FLC write.
        """
        self._require_entered()
        if name not in JUMP_LENSES:
            raise OpticsStepError(f"{name} may not jump past its step cap; only {JUMP_LENSES} may.")
        if not 0 <= int(target) <= _DAC_MAX:
            raise OpticsStepError(f"{name} {int(target):#x} is outside the DAC range; not written.")
        reply = self.microscope.set_lens_flc(name, int(target))
        self._record("jump_lens_flc", name, why, reply)
        return reply

    def move_deflector(self, name: str, x: int, y: int, why: str = "") -> dict | None:
        """Take a deflector to ``(x, y)`` in writes no larger than its step cap."""
        self._require_entered()
        reply = None
        cx, cy = self.state()["deflectors"][name]
        cap = self.step_caps[name]
        while (cx, cy) != (int(x), int(y)):
            cx += max(-cap, min(cap, int(x) - cx))
            cy += max(-cap, min(cap, int(y) - cy))
            reply = self.set_deflector(name, cx, cy, why=why)
        return reply

    def state(self) -> dict:
        return self.microscope.get_optics_state()

    @property
    def initial_state(self) -> dict | None:
        return self._initial

    # --- guarded writes ----------------------------------------------------

    def _require_entered(self) -> None:
        if self._initial is None:
            raise RuntimeError("use OpticsSession as a context manager: `with OpticsSession(m) as o:`")

    def _check_step(self, name: str, current: int, target: int) -> None:
        cap = self.step_caps.get(name)
        if cap is None:
            raise OpticsStepError(f"no step cap is defined for {name!r}; refusing to write it.")
        if abs(int(target) - int(current)) > cap:
            raise OpticsStepError(
                f"{name}: {current:#06x} -> {int(target):#06x} is a step of "
                f"{abs(int(target) - int(current)):#06x}, over the cap of {cap:#06x}. "
                "Make it in smaller writes."
            )

    def set_deflector(self, name: str, x: int, y: int, why: str = "") -> dict:
        self._require_entered()
        current = self.state()["deflectors"][name]
        self._check_step(name, current[0], x)
        self._check_step(name, current[1], y)
        reply = self.microscope.set_deflector(name, int(x), int(y))
        self._record("set_deflector", name, why, reply)
        margin = int(HEADROOM_FRACTION * _DAC_MAX)
        for axis, value in zip("xy", reply.get("after", [x, y])):
            if value < margin or value > _DAC_MAX - margin:
                warnings.warn(
                    f"{name} {axis} is at {value:#06x}, within "
                    f"{int(HEADROOM_FRACTION * 100)}% of the end of its range.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        return reply

    def nudge_deflector(self, name: str, dx: int = 0, dy: int = 0, why: str = "") -> dict:
        self._require_entered()
        x, y = self.state()["deflectors"][name]
        return self.set_deflector(name, x + int(dx), y + int(dy), why=why)

    def set_lens(self, name: str, value: int, why: str = "") -> dict:
        self._require_entered()
        current = self.state()["lenses"][name]["value"]
        if name == "OLf":
            self._check_olf_max(value)
        else:
            self._check_step(name, current, value)
        reply = self.microscope.set_lens_flc(name, int(value))
        self._record("set_lens_flc", name, why, reply)
        return reply

    def nudge_lens(self, name: str, delta: int, why: str = "") -> dict:
        self._require_entered()
        current = self.state()["lenses"][name]["value"]
        return self.set_lens(name, current + int(delta), why=why)

    def _check_olf_max(self, value: int) -> None:
        if not 0 <= int(value) <= _DAC_MAX:
            raise OpticsStepError(f"OLf {int(value):#x} is outside the DAC range; not written.")
        if self.olf_max is not None and int(value) > self.olf_max:
            raise OpticsStepError(
                f"OLf {int(value):#06x} is above the maximum OLf {self.olf_max:#06x} the "
                "operator set; not written."
            )

    def set_olf_rock(self, counts: int) -> None:
        """Rock OLf by ``counts`` either side of its reference from now on.

        Any positive rock is accepted: the bound is the maximum OLf value,
        checked on every write.
        """
        counts = int(counts)
        if counts <= 0:
            raise ValueError(f"OLf rock {counts:#x} must be positive")
        self.olf_rock = counts

    @property
    def olf_start(self) -> dict:
        """OLf as the session found it: ``{"value": ..., "flc": ...}``."""
        self._require_entered()
        return dict(self._initial["lenses"]["OLf"])

    @property
    def olf_reference(self) -> int:
        """OLf as the session found it: the value every rock and condense returns to."""
        self._require_entered()
        return int(self._initial["lenses"]["OLf"]["value"])

    def hold_olf(self, value: int, why: str = "") -> dict:
        """Set OLf and leave it there (per-CM loop 3.7: condensed to the smallest spot).

        Unlike :meth:`olf_rocked`, nothing puts it back by itself:
        :meth:`return_olf` does (3.9, 3.12), and so does the session's restore.
        """
        return self.set_lens("OLf", int(value), why=why or "hold OLf")

    def return_olf(self, why: str = "") -> dict | None:
        """OLf back to its reference (per-CM loop 3.9, 3.12), read back.

        A lens that started off FLC is released (back to the panel value). If
        the panel value itself has moved -- the operator rocked or condensed
        with the knob -- the reference is written under FLC instead. A lens
        that started under FLC is written back to its starting value. Returns
        the last reply, or None when OLf was already at the reference.
        """
        self._require_entered()
        start = self._initial["lenses"]["OLf"]
        reference = int(start["value"])
        now = self.state()["lenses"]["OLf"]
        if now == start:
            return None
        why = why or "OLf back to its reference"
        reply = None
        if not start["flc"] and now["flc"]:
            reply = self.release_lens("OLf", why=why)
            now = self.state()["lenses"]["OLf"]
        if int(now["value"]) != reference or (start["flc"] and not now["flc"]):
            reply = self.set_lens("OLf", reference, why=why)
        return reply

    @contextmanager
    def olf_rocked(self, delta: int, why: str = ""):
        """Rock OLf by ``delta`` counts from its reference, and always put it back.

        For the tilt check (SOP 6.2): observe inside the ``with`` block. On
        leaving -- normally or not -- OLf goes back to how the session found
        it: released if it started off FLC (back to the panel focus, which is
        the reference), or written back to its starting FLC value if it
        started under FLC. A plain release in the second case would drop the
        lens to its preset, not to the reference.
        """
        self._require_entered()
        reference = self.olf_reference
        self.set_lens("OLf", reference + int(delta), why=why or f"rock OLf {int(delta):+#x}")
        try:
            yield
        finally:
            self.return_olf(why="end of OLf rock")

    def release_lens(self, name: str, why: str = "") -> dict:
        """Release from FLC: the lens returns to its preset (no step cap applies)."""
        self._require_entered()
        reply = self.microscope.release_lens_flc(name)
        self._record("release_lens_flc", name, why, reply)
        return reply

    def select_function_mode(self, name: str, settle_s: float | None = None, why: str = "") -> dict:
        """Switch mode and, on the first visit, record that mode's baseline."""
        self._require_entered()
        if settle_s is None:
            settle_s = MODE_SETTLE_S
        reply = self.microscope.select_function_mode(name, settle_s=settle_s)
        self.events.append({"action": "select_function_mode", "name": str(name), "why": why})
        self._remember(self._snapshot_for_baseline())
        return reply

    # --- restore -----------------------------------------------------------

    def restore(self) -> RestoreReport:
        """Put the column back, ending in the starting mode. Never raises.

        Per-mode deflectors in every mode the run touched (other modes first);
        then, in the starting mode, the global state once: lenses (FLC) and
        BA1/BA2, all from the first snapshot. Then every touched mode is read
        back and compared -- a per-mode register can only be checked in its
        own mode.
        """
        from ..runs.safe_state import BLANK_REPLY_S, bounded_replies

        report = RestoreReport()
        if self._initial is None:
            return report
        # Each reply bounded, and the restore abandoned once the link is gone
        # (H-5, 2026-11-30): against a dead server every write would otherwise
        # wait out the client's ten-minute deadline, one after another. What
        # was not put back is in the report, and the operator restores it.
        with bounded_replies(self.microscope, BLANK_REPLY_S):
            start_key = self._visit_order[0]
            for key in self._visit_order[1:] + [start_key]:
                baseline = self._baselines[key]
                try:
                    self._go_to(baseline, report)
                    self._restore_per_mode(baseline, report)
                except Exception as exc:  # noqa: BLE001 - restore must not raise
                    report.errors.append(f"mode {key}: {type(exc).__name__}: {exc}")
                    if _link_lost(exc):
                        return _abandoned(report)
            try:
                self._restore_global(report)
            except Exception as exc:  # noqa: BLE001
                report.errors.append(f"global optics: {type(exc).__name__}: {exc}")
                if _link_lost(exc):
                    return _abandoned(report)
            self._verify(report)
        return report

    def _verify(self, report: RestoreReport) -> None:
        """Read back every touched mode; end in the starting mode."""
        start_key = self._visit_order[0]
        for key in self._visit_order[1:]:
            baseline = self._baselines[key]
            try:
                self._go_to(baseline, report)
                here = self.microscope.get_optics_state()
                for name in PER_MODE_DEFLECTORS:
                    want, have = baseline["deflectors"][name], here["deflectors"].get(name)
                    if want != have:
                        report.mismatches[f"deflector:{name}@{key}"] = {"start": want, "end": have}
            except Exception as exc:  # noqa: BLE001
                report.errors.append(f"read-back in mode {key}: {type(exc).__name__}: {exc}")
        try:
            self._go_to(self._baselines[start_key], report)
            final = self.microscope.get_optics_state()
            report.mismatches.update(_differences(self._initial, final))
        except Exception as exc:  # noqa: BLE001
            report.errors.append(f"final read-back: {type(exc).__name__}: {exc}")

    def _go_to(self, baseline: dict, report: RestoreReport) -> None:
        here = mode_key(self.microscope.get_function_mode())
        if here == mode_key(baseline["function_mode"]):
            return
        name = baseline["function_mode"].get("name")
        self.microscope.select_function_mode(name)
        report.actions.append({"action": "select_function_mode", "name": name})

    def _restore_global(self, report: RestoreReport) -> None:
        """FLC lenses and BA1/BA2, once, from the first snapshot."""
        now = self.microscope.get_optics_state()
        for name in WRITABLE_LENSES:
            want, have = self._initial["lenses"][name], now["lenses"].get(name)
            try:
                if not want["flc"] and (have is None or have["flc"]):
                    self.microscope.release_lens_flc(name)
                    report.actions.append({"action": "release_lens_flc", "name": name})
                elif want["flc"] and have != want:
                    # One register for every mode: written once, here.
                    self.microscope.set_lens_flc(name, want["value"])
                    report.actions.append({"action": "set_lens_flc", "name": name, "value": want["value"]})
            except Exception as exc:  # noqa: BLE001
                if _link_lost(exc):
                    raise  # restore() records it and stops
                report.errors.append(f"lens {name}: {type(exc).__name__}: {exc}")
        self._write_deflectors(SHARED_DEFLECTORS, self._initial, now, report)

    def _restore_per_mode(self, baseline: dict, report: RestoreReport) -> None:
        """CL stig and PLA, from this mode's own baseline."""
        now = self.microscope.get_optics_state()
        self._write_deflectors(PER_MODE_DEFLECTORS, baseline, now, report)

    def _write_deflectors(self, names, origin: dict, now: dict, report: RestoreReport) -> None:
        for name in names:
            want = origin["deflectors"][name]
            if now["deflectors"].get(name) == want:
                continue
            try:
                self.microscope.set_deflector(name, want[0], want[1])
                report.actions.append({"action": "set_deflector", "name": name, "value": want})
            except Exception as exc:  # noqa: BLE001
                if _link_lost(exc):
                    raise  # restore() records it and stops
                report.errors.append(f"deflector {name}: {type(exc).__name__}: {exc}")


def _differences(initial: dict, final: dict) -> dict:
    """Writable lenses and alignment deflectors that differ from the start."""
    out: dict[str, Any] = {}
    if mode_key(initial.get("function_mode")) != mode_key(final.get("function_mode")):
        out["function_mode"] = {"start": initial.get("function_mode"), "end": final.get("function_mode")}
    for name in WRITABLE_LENSES:
        a, b = initial["lenses"].get(name), final.get("lenses", {}).get(name)
        if a != b:
            out["lens:" + name] = {"start": a, "end": b}
    for name in SHARED_DEFLECTORS + PER_MODE_DEFLECTORS:
        a, b = initial["deflectors"].get(name), final.get("deflectors", {}).get(name)
        if a != b:
            out["deflector:" + name] = {"start": a, "end": b}
    return out
