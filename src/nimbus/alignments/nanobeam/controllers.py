"""The controllers of the nanobeam alignment: measure, correct, measure again.

Each controller does one SOP step with a quantitative observer (the screen
camera, or HAADF for 6.7) through an :class:`OpticsSession`:

==========================  ======================  ============================
controller                  knob                    SOP
==========================  ======================  ============================
:func:`centre`              BA1 (probe) / PLA       6.2, 6.4 re-centre; 6.5 PLA
:func:`correct_tilt`        BA2, spot in its halo   6.2 tilt
:func:`focus`               CL3 (V-curve)           6.4 focus the dot; 6.7 MAG
:func:`correct_stigmation`  CL stigmator            6.4 above CM ~6000
:func:`check_aperture`      none -- the operator    6.6 off-centre aperture
==========================  ======================  ============================

**Supervised corrections.** Every controller takes ``approve``: when given,
each *correction* is proposed to it before it is written (knob, delta, and
what it is expected to do) and is written only on True. A refusal ends the
step with a handover, so the operator makes that correction by hand and the
step re-measures. The small response-measuring nudges and the OLf rock are
not proposed: they are capped, undone at once, and part of measuring.

**The operator sets the move limit and checks each result** (F200,
2026-12-04: a fixed BA2 cap of 0x70 needed ~12 moves for a 6 px tilt, and a
BA1 move once had no visible effect). ``approve`` may answer :data:`RECAP`
after changing ``optics.step_caps``: the correction is clipped again to the
new limit and proposed again. ``confirm``, when given, is shown the result of
each written correction (before, expected, now); a ``False`` puts the
correction back and hands the step to the operator.

The rules every controller follows:

- **Act only on a usable observation** (confidence >= 0.5). Anything less ends
  the step with a handover that says what the operator should do.
- **Never guess a response.** Corrections come from a response matrix measured
  on the spot by known nudges, because the response changes with CM (the
  centring BA1 walked as CM rose on 2026-11-05).
- **Every write is clipped to the step cap**, so a large correction takes
  several iterations, each measured.
- **A fixed number of tries**, then a handover. A controller never loops
  forever and never widens its own limits.
- **Every iteration is a decision record**: observation, action, and the
  numbers the decision used.

The operator observer is not accepted here: a yes/no cannot be turned into a
correction. Operator-judged steps are run by the procedure engine instead.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..decision_records import DecisionLog, DecisionRecord, optics_digest
from .observers import Observation
from ..optics_session import OpticsSession


@dataclass
class ControllerResult:
    step: str
    converged: bool
    iterations: int
    reason: str
    #: What the operator must do before the step can be retried, if anything.
    handover: str | None = None
    final: Observation | None = None
    #: What later steps may use (focus: the V-curve fit).
    details: dict = field(default_factory=dict)


def _require_quantitative(observer: Any) -> None:
    if getattr(observer, "name", None) == "operator":
        raise TypeError(
            "controllers need a measuring observer; an operator's yes/no cannot "
            "be turned into a correction. Run operator-judged steps through the "
            "procedure engine."
        )


def _log(log: DecisionLog, step: str, decision: str, *, iteration: int = 0,
         obs: Observation | None = None, action: dict | None = None,
         before: dict | None = None, after: dict | None = None,
         **reasoning: Any) -> None:
    log.add(DecisionRecord(
        step=step, decided_by="controller", decision=decision, iteration=iteration,
        observation=obs.record() if obs is not None else None, action=action,
        state_before=optics_digest(before), state_after=optics_digest(after),
        reasoning={k: _plain(v) for k, v in reasoning.items()},
    ))


def _plain(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def _handover(step: str, iterations: int, message: str, obs: Observation | None,
              log: DecisionLog, optics: OpticsSession) -> ControllerResult:
    _log(log, step, "hand over: " + message, iteration=iterations, obs=obs,
         before=optics.state())
    return ControllerResult(step, False, iterations, message, handover=message, final=obs)


#: What ``approve`` answers after the operator changed the knob's move limit:
#: clip the correction to the new limit and propose it again.
RECAP = "recap"


def _proposed(approve: Any, step: str, action: dict) -> bool | str:
    """True if the correction may be written (always, when nobody supervises).

    :data:`RECAP` passes through: the caller re-clips and asks again.
    """
    if approve is None:
        return True
    verdict = approve(step, action)
    return RECAP if verdict == RECAP else bool(verdict)


def _kept(confirm: Any, step: str, report: dict, obs: Observation | None = None) -> bool:
    """True if the operator keeps a written correction (always, when nobody checks).

    ``obs`` is the frame the result was judged on, so the operator can be
    shown what nimbus saw.
    """
    return True if confirm is None else bool(confirm(step, report, obs))


def _no_change_report(verdict: str, shift: np.ndarray, rock: int, tol_px: float) -> dict:
    """What the operator is asked to accept when a rock showed nothing to correct."""
    return {"verdict": verdict, "through_focus_shift_px": [round(float(v), 2) for v in shift],
            "rock": int(rock), "tol_px": tol_px}


def _rejected(step: str, iteration: int, knob: str, move: np.ndarray, obs: Observation | None,
              log: DecisionLog, optics: OpticsSession) -> ControllerResult:
    """Put a correction the operator did not keep back, and hand the step over."""
    optics.nudge_deflector(knob, -int(move[0]), -int(move[1]),
                           why=f"{step}: the operator did not keep the correction; undo it")
    return _handover(step, iteration, f"the operator did not keep the {knob} correction "
                     f"{[int(move[0]), int(move[1])]} (put back): make it by hand, then confirm",
                     obs, log, optics)


def _declined(step: str, iteration: int, action: dict, obs: Observation | None,
              log: DecisionLog, optics: OpticsSession) -> ControllerResult:
    what = action.get("knob", "the move")
    return _handover(step, iteration, f"the operator declined the {what} correction "
                     f"{_plain(action.get('delta', action.get('to')))}: make it by hand, then confirm",
                     obs, log, optics)


#: A correction expected to move the beam by more than this, px, that moved it
#: by less than :data:`_NO_EFFECT_FRACTION` of that, "showed no effect".
_NO_EFFECT_FLOOR_PX = 2.0
_NO_EFFECT_FRACTION = 0.25


def _no_effect(before: np.ndarray, expected: np.ndarray, now: np.ndarray) -> bool:
    wanted = float(np.hypot(*(expected - before)))
    return wanted > _NO_EFFECT_FLOOR_PX and float(np.hypot(*(now - before))) < (
        _NO_EFFECT_FRACTION * wanted)


def _checked_frame(observe: Any, step: str, knob: str, before: np.ndarray,
                   expected: np.ndarray, obs: Observation, log: DecisionLog,
                   optics: OpticsSession) -> tuple[Observation, str | None]:
    """The frame after a correction, taken once more if it shows no effect.

    F200 2026-12-04: a BA1 move had no visible effect and the identical move
    was proposed again; the second converged. The write itself is read back by
    the server, so a frame that shows nothing is a stale frame or a column
    that did not respond. One more frame tells them apart; if it still shows
    nothing, the operator is told when asked to keep the correction.
    """
    if not obs.usable or not _no_effect(before, expected, _xy(obs)):
        return obs, None
    _log(log, step, "frame taken again: the correction showed no effect", obs=obs,
         before=optics.state(), offset_px=before, expected_px=expected)
    again = observe()
    if again.usable and not _no_effect(before, expected, _xy(again)):
        return again, None
    return again, (f"two frames show no effect of this {knob} move: the frame may be stale "
                   "or the column did not respond; check the screen")


def _xy(obs: Observation) -> np.ndarray:
    return np.array([obs.values["dx_px"], obs.values["dy_px"]], dtype=float)


def _clip(vector: np.ndarray, cap: int) -> np.ndarray:
    return np.clip(np.round(vector), -cap, cap)


def _solve(matrix: np.ndarray, rhs: np.ndarray) -> np.ndarray | None:
    """``matrix^-1 @ rhs``, or None if the response is too weak or degenerate."""
    if abs(np.linalg.det(matrix)) < 1e-6 or not np.all(np.isfinite(matrix)):
        return None
    return np.linalg.solve(matrix, rhs)


# --- centring: BA1 (probe, ALIGN) or PLA (disc, MAG) ------------------------------


def centre(optics: OpticsSession, observer: Any, log: DecisionLog, *,
           step: str = "centre", knob: str = "BA1", quantity: str = "probe",
           tol_px: float = 1.0, nudge: int = 0x100, max_iter: int = 8,
           approve: Any = None, confirm: Any = None) -> ControllerResult:
    """Put the probe (or disc) on the target with ``knob``.

    The response matrix is measured first, by nudging each axis of the knob a
    known amount and putting it back. ``nudge`` must move the probe clearly
    (well above the centroid noise) and stay within the step cap.
    """
    _require_quantitative(observer)
    nudge = min(int(nudge), optics.step_caps[knob])
    obs = observer.observe(quantity)
    if not obs.usable:
        return _handover(step, 0, f"the {quantity} is not visible on the screen: bring it into "
                         f"view with {knob} and confirm", obs, log, optics)
    if np.hypot(*_xy(obs)) <= tol_px:
        _log(log, step, "already centred", obs=obs, before=optics.state(), tol_px=tol_px)
        return ControllerResult(step, True, 0, "already centred", final=obs)

    # Response matrix: pixels per count, one column per knob axis. Each nudge
    # goes TOWARDS the centre (by the sign of the offset on the matching
    # image axis): a probe already near the edge would otherwise be pushed
    # off the screen by the measurement itself. The knob axes are only
    # roughly aligned with the image (12 degrees on the simulator), which is
    # enough for choosing a sign.
    offset0 = _xy(obs)
    columns = []
    for axis in (0, 1):
        sign = -1 if offset0[axis] > 0 else 1
        delta = [0, 0]
        delta[axis] = sign * nudge
        optics.nudge_deflector(knob, *delta, why=f"{step}: measure response")
        try:   # undone even if the frame fails: a measuring nudge never stays
            moved = observer.observe(quantity)
        finally:
            optics.nudge_deflector(knob, *(-d for d in delta), why=f"{step}: undo response nudge")
        if not moved.usable:
            return _handover(step, 0, f"lost the {quantity} while measuring how {knob} moves it",
                             moved, log, optics)
        columns.append((_xy(moved) - offset0) / delta[axis])
    response = np.column_stack(columns)
    _log(log, step, f"measured the {knob} response", obs=obs, before=optics.state(),
         response_px_per_count=response, nudge=nudge)

    for iteration in range(1, max_iter + 1):
        offset = _xy(obs)
        if np.hypot(*offset) <= tol_px:
            _log(log, step, "converged", iteration=iteration, obs=obs, before=optics.state(),
                 tol_px=tol_px)
            return ControllerResult(step, True, iteration - 1, "converged", final=obs)
        correction = _solve(response, -offset)
        if correction is None:
            return _handover(step, iteration, f"{knob} hardly moves the {quantity}; check it "
                             "by hand", obs, log, optics)
        while True:
            move = _clip(correction, optics.step_caps[knob])
            expected = offset + response @ move
            proposal = {"knob": knob, "delta": [int(move[0]), int(move[1])],
                        "limit": int(optics.step_caps[knob]),
                        "offset_px": [round(float(v), 2) for v in offset],
                        "expected_offset_px": [round(float(v), 2) for v in expected]}
            verdict = _proposed(approve, step, proposal)
            if verdict != RECAP:
                break
        if not verdict:
            return _declined(step, iteration, proposal, obs, log, optics)
        before = optics.state()
        optics.nudge_deflector(knob, int(move[0]), int(move[1]), why=f"{step}: centre")
        obs, no_effect = _checked_frame(lambda: observer.observe(quantity), step, knob,
                                        offset, expected, observer.observe(quantity), log,
                                        optics)
        _log(log, step, f"correct {knob}", iteration=iteration, obs=obs,
             action={"knob": knob, "delta": move.tolist()}, before=before,
             after=optics.state(), offset_px=offset, wanted=correction)
        if not obs.usable:
            return _handover(step, iteration, f"lost the {quantity} after a {knob} correction",
                             obs, log, optics)
        report = {"knob": knob, "delta": [int(move[0]), int(move[1])],
                  "offset_px_before": [round(float(v), 2) for v in offset],
                  "expected_offset_px": [round(float(v), 2) for v in expected],
                  "offset_px_now": [round(float(v), 2) for v in _xy(obs)]}
        if no_effect:
            report["warning"] = no_effect
        if not _kept(confirm, step, report, obs):
            return _rejected(step, iteration, knob, move, obs, log, optics)
    if np.hypot(*_xy(obs)) <= tol_px:
        return ControllerResult(step, True, max_iter, "converged", final=obs)
    return _handover(step, max_iter, f"centring with {knob} did not converge in {max_iter} "
                     "tries", obs, log, optics)


# --- tilt: BA2, the bright spot centred in its halo -----------------------------------


def _halo_at(optics: OpticsSession, observer: Any, olf: int) -> Observation:
    """The spot-in-halo observation with OLf at its reference (0) or rocked by ``olf``."""
    if olf == 0:
        return observer.observe("halo")
    with optics.olf_rocked(olf, why=f"tilt check: OLf {olf:+#x}"):
        return observer.observe("halo")


def _halo_summary(obs: Observation) -> dict:
    v = obs.values
    return {"usable": obs.usable, "confidence": round(float(obs.confidence), 2),
            "core_offset_px": [round(float(v.get("dx_px", float("nan"))), 2),
                               round(float(v.get("dy_px", float("nan"))), 2)],
            "halo_width_px": round(float(v.get("halo_width_px", 0.0)), 1),
            "halo_area_px": int(v.get("halo_area_px", 0)),
            "core_area_px": int(v.get("core_area_px", 0)),
            "core_fill": round(float(v.get("core_fill", 1.0)), 2)}


def _lopsidedness(obs: Observation) -> float:
    """Spot offset from the halo centre as a share of the halo's width."""
    width = float(obs.values.get("halo_width_px", 0.0))
    return float(np.hypot(*_xy(obs))) / width if width > 0 else 0.0


def _halo_tolerance(obs: Observation, tol_fraction: float) -> float:
    return tol_fraction * float(obs.values["halo_width_px"])


def correct_tilt(optics: OpticsSession, observer: Any, log: DecisionLog, *,
                 step: str = "tilt", rock: int | None = None, tol_fraction: float = 0.1,
                 nudge: int | None = None, max_iter: int = 10,
                 approve: Any = None, confirm: Any = None,
                 show: Any = None) -> ControllerResult:
    """Centre the bright spot in its faint halo with BA2 (SOP 6.2, 6.4).

    **The operator's criterion** (F200, 2026-12-07): with OLf rocked, the
    probe is a bright, often saturated spot inside a faint, larger halo that
    is lopsided while the tilt is wrong. Beam Align 2 moves the halo (and the
    whole beam with it); the tilt is right when the spot is in the middle of
    the halo, the halo equally wide on every side. It usually shows on one
    side of the rock only, so OLf is looked at on both sides and at its
    reference, and the step works on whichever shows the halo most lopsided
    (spot offset as a share of halo width). A side where the bright region
    is a ring -- the saturated rim of a defocused disc -- is not usable.

    **Done when** the spot is off the halo centre by less than
    ``tol_fraction`` of the halo's width (one tenth, the operator's rule): the
    tolerance follows the halo as it grows or shrinks with CM.

    This replaced "rock OLf until the probe stays put" (the brightness-weighted
    centre through focus), which reported convergence on 2026-12-07 with the
    spot still ~30 px off the halo centre. ``rock`` defaults to the session's
    (``optics.olf_rock``, which the operator sets).

    **``rock=0``: judge the beam as it is, OLf not touched** (per-CM loop 3.8,
    operator 2026-12-11): OLf has already been taken to the smallest spot and
    is held there, and the halo is judged on that condensed beam.
    """
    _require_quantitative(observer)
    rock = optics.olf_rock if rock is None else int(rock)
    cap = optics.step_caps["BA2"]
    nudge = min(int(nudge or cap), cap)

    sides_looked_at = (0,) if rock == 0 else (0, +rock, -rock)
    seen = {olf: _halo_at(optics, observer, olf) for olf in sides_looked_at}
    if show is not None:
        # Every side, for the operator and the record: the halo usually
        # shows on one side only, and which one is part of the judgement.
        for olf, o in seen.items():
            show(step, f"OLf {olf:+#x}", o)
    usable = [olf for olf, o in seen.items() if o.usable]
    sides = {f"{olf:+#x}": _halo_summary(o) for olf, o in seen.items()}
    if not usable:
        best = max(seen.values(), key=lambda o: o.confidence)
        where = ("on the condensed beam: condense with OLf again" if rock == 0 else
                 f"at OLf 0 or ±{rock:#x}: rock wider")
        return _handover(step, 0, f"no halo around the bright spot {where}, or correct "
                         "BA2 by hand, then confirm", best, log, optics)
    # The most lopsided halo: spot offset relative to halo width. Not the
    # largest halo (2026-12-08, CM 1000): the largest was a defocused disc
    # with a saturated rim, nearly symmetric, while the other side showed the
    # spot well off its halo centre -- the side the operator judges.
    side = max(usable, key=lambda olf: _lopsidedness(seen[olf]))
    obs = seen[side]
    _log(log, step, f"halo judged at OLf {side:+#x}", obs=obs, before=optics.state(),
         sides=sides, rock=rock)

    offset = _xy(obs)
    tol = _halo_tolerance(obs, tol_fraction)
    if np.hypot(*offset) <= tol:
        _log(log, step, "no tilt", obs=obs, before=optics.state(), core_offset_px=offset,
             tol_px=tol, rock=rock, olf_side=side)
        report = {"verdict": "no tilt", "core_offset_px": [round(float(v), 2) for v in offset],
                  "halo_width_px": round(float(obs.values["halo_width_px"]), 1),
                  "tol_px": round(tol, 2), "rock": int(rock), "olf_side": f"{side:+#x}"}
        if not _kept(confirm, step, report, obs):
            return _handover(step, 0, "the operator did not accept 'no tilt': check the tilt "
                             "by hand, then confirm", obs, log, optics)
        return ControllerResult(step, True, 0, "no tilt", final=obs)

    columns = []
    for axis in (0, 1):
        delta = [0, 0]
        delta[axis] = nudge
        optics.nudge_deflector("BA2", *delta, why=f"{step}: measure response")
        try:
            moved = _halo_at(optics, observer, side)
        finally:
            optics.nudge_deflector("BA2", *(-d for d in delta), why=f"{step}: undo response nudge")
        if not moved.usable:
            return _handover(step, 0, "lost the halo while measuring the BA2 response",
                             moved, log, optics)
        columns.append((_xy(moved) - offset) / nudge)
    response = np.column_stack(columns)
    _log(log, step, "measured the BA2 response", obs=obs, before=optics.state(),
         response_px_per_count=response, core_offset_px=offset, rock=rock, olf_side=side,
         nudge=nudge)

    for iteration in range(1, max_iter + 1):
        correction = _solve(response, -offset)
        if correction is None:
            return _handover(step, iteration, "BA2 hardly moves the halo; check the tilt "
                             "by hand", obs, log, optics)
        while True:
            move = _clip(correction, optics.step_caps["BA2"])
            expected = offset + response @ move
            proposal = {"knob": "BA2", "delta": [int(move[0]), int(move[1])],
                        "limit": int(optics.step_caps["BA2"]),
                        "spot_from_halo_centre_px": [round(float(v), 2) for v in offset],
                        "expected_px": [round(float(v), 2) for v in expected],
                        "tol_px": round(tol, 2)}
            verdict = _proposed(approve, step, proposal)
            if verdict != RECAP:
                break
        if not verdict:
            return _declined(step, iteration, proposal, obs, log, optics)
        before = optics.state()
        optics.nudge_deflector("BA2", int(move[0]), int(move[1]), why=f"{step}: correct tilt")
        obs, no_effect = _checked_frame(lambda: _halo_at(optics, observer, side), step, "BA2",
                                        offset, expected, _halo_at(optics, observer, side),
                                        log, optics)
        _log(log, step, "correct BA2", iteration=iteration, obs=obs,
             action={"knob": "BA2", "delta": move.tolist()}, before=before,
             after=optics.state(), core_offset_px=offset, wanted=correction, olf_side=side)
        if not obs.usable:
            return _handover(step, iteration, "lost the halo after a BA2 correction",
                             obs, log, optics)
        now = _xy(obs)
        tol = _halo_tolerance(obs, tol_fraction)
        report = {"knob": "BA2", "delta": [int(move[0]), int(move[1])],
                  "spot_from_halo_centre_px_before": [round(float(v), 2) for v in offset],
                  "expected_px": [round(float(v), 2) for v in expected],
                  "spot_from_halo_centre_px_now": [round(float(v), 2) for v in now],
                  "tol_px": round(tol, 2), "olf_side": f"{side:+#x}"}
        if no_effect:
            report["warning"] = no_effect
        if not _kept(confirm, step, report, obs):
            return _rejected(step, iteration, "BA2", move, obs, log, optics)
        offset = now
        if np.hypot(*offset) <= tol:
            _log(log, step, "converged", iteration=iteration, obs=obs, before=optics.state(),
                 core_offset_px=offset, tol_px=tol, olf_side=side)
            return ControllerResult(step, True, iteration, "converged", final=obs)
    return _handover(step, max_iter, f"the tilt did not converge in {max_iter} tries",
                     obs, log, optics)


# --- focus: CL3 ------------------------------------------------------------------------


def focus(optics: OpticsSession, observer: Any, log: DecisionLog, *,
          step: str = "focus", lens: str = "CL3", quantity: str = "probe",
          span: int = 0x800, spacing: int = 0x100, recentre_window: int = 2,
          max_travel: int = 0x2000, min_per_arm: int = 2, min_r2: float = 0.9,
          symmetry_tol: float = 0.2, max_size_ratio: float = 3.0,
          approve: Any = None) -> ControllerResult:
    """Best focus with CL3, OLf untouched (in this mode OLf barely focuses).

    For the probe (ALIGN) this is a **V-curve** fit, built because the
    focused probe clips the 12-bit Screen Camera even at 1 ms (n02,
    2026-11-20/26): the size of a clipped frame is meaningless, so the frame
    *at* focus cannot be the measurement. Instead ``lens`` is scanned over
    ``±span`` and every frame whose size can be trusted (``size_valid``: no
    saturated pixel, peak above 10 noise sigma) is kept; the clipped core is
    simply absent. Those frames are fitted with

        σ_major² + σ_minor² = a (x - f)² + c,

    the probe's size law (crossover ⊕ convergence × defocus): a hyperbola in
    σ whose asymptotes are the two arms of the V. Fitting σ² over both arms
    uses every unclipped frame and has none of the bias the rounded bottom
    gives two intersected lines. The sum of both axes keeps the minimum at
    best focus when the probe is astigmatic. Frames more than
    ``max_size_ratio`` times the smallest trusted size are left out: a large,
    dim probe loses its tails to the noise cut and is measured too small,
    and on an arm reaching further out than the other that bias moves the
    vertex (0x40 on the simulator before this rule).

    The fit is accepted only with ``min_per_arm`` trusted frames on **each**
    side of ``f``, ``f`` inside the scan, ``a > 0`` and R² >= ``min_r2``.
    With frames on one arm only, focus is estimated from that arm's line (its
    intercept with zero size) and the scan moves there, up to
    ``recentre_window`` times and never more than ``max_travel`` from where
    the step started; then a handover. After the move to ``f``, the probe is
    measured once either side at the innermost trusted distance: the two
    sizes must agree within ``symmetry_tol`` -- the operator's "check both
    sides of focus".

    For HAADF (SOP 6.7, ``quantity="sharpness"``) nothing clips, and the
    gradient energy is maximised with a parabola near the best point.

    Supervised, the scan is proposed once per window (many writes, all within
    ``±span``) and the move to best focus once; the symmetry check is part of
    measuring and is not proposed.
    """
    _require_quantitative(observer)
    if quantity == "sharpness":
        return _focus_sharpness(optics, observer, log, step=step, lens=lens, span=span,
                                spacing=spacing, recentre_window=min(recentre_window, 1),
                                approve=approve)
    start = optics.state()["lenses"][lens]["value"]
    centre_value = start
    last: Observation | None = None
    for window in range(recentre_window + 1):
        scan = {"knob": lens, "scan": [hex(centre_value - span), hex(centre_value + span)],
                "spacing": hex(spacing), "then": "to the fitted focus"}
        if not _proposed(approve, step, scan):
            optics.move_lens(lens, start, why=f"{step}: declined, back to start")
            return _declined(step, window, scan, last, log, optics)
        trusted: list[tuple[int, float]] = []
        rejected = {"not found": 0, "size not trusted": 0}
        for value in range(centre_value - span, centre_value + span + 1, spacing):
            optics.move_lens(lens, value, why=f"{step}: V-curve scan")
            o = observer.observe(quantity)
            last = o
            if not o.usable:
                rejected["not found"] += 1
            elif not o.values.get("size_valid", True):
                rejected["size not trusted"] += 1
            else:
                trusted.append((value, _size2(o)))
        if trusted:
            smallest = min(m for _, m in trusted)
            far = [p for p in trusted if p[1] > smallest * max_size_ratio ** 2]
            rejected["too large to measure well"] = len(far)
            trusted = [p for p in trusted if p not in far]
        fit = _vcurve(trusted, min_per_arm=min_per_arm, min_r2=min_r2)
        _log(log, step, "V-curve scan", iteration=window, obs=last, before=optics.state(),
             scan=[[int(v), round(m, 3)] for v, m in trusted], rejected=rejected,
             fit={k: v for k, v in fit.items() if k != "points"})
        if fit["ok"]:
            break
        estimate = fit.get("estimate")
        if estimate is None or window == recentre_window:
            optics.move_lens(lens, start, why=f"{step}: back to start")
            return _handover(step, window, f"{fit['why']}; focus with CL3 by hand", last,
                             log, optics)
        if abs(estimate - start) > max_travel:
            optics.move_lens(lens, start, why=f"{step}: back to start")
            return _handover(step, window, f"focus looks {int(round(estimate - start)):+#x} away from where "
                             f"the step started, beyond the {max_travel:#x} limit; focus with "
                             "CL3 by hand", last, log, optics)
        centre_value = int(round(estimate))
    target = int(round(fit["focus"]))
    proposal = {"knob": lens, "to": hex(target), "from": hex(start)}
    if not _proposed(approve, step, proposal):
        optics.move_lens(lens, start, why=f"{step}: declined, back to start")
        return _declined(step, window, proposal, last, log, optics)
    before = optics.state()
    # Both sides of focus, at the innermost trusted distance, then focus.
    d = int(fit["inner_distance"])
    sizes = []
    for value in (target - d, target + d):
        optics.move_lens(lens, value, why=f"{step}: check both sides of focus")
        o = observer.observe(quantity)
        sizes.append(_size2(o) ** 0.5 if o.usable and o.values.get("size_valid", True) else None)
    optics.move_lens(lens, target, why=f"{step}: best focus (V-curve)")
    final = observer.observe(quantity)
    symmetric = None
    if None not in sizes:
        symmetric = abs(sizes[0] - sizes[1]) / max(1e-9, 0.5 * (sizes[0] + sizes[1]))
    _log(log, step, "converged" if symmetric is None or symmetric <= symmetry_tol
         else "asymmetric about the fitted focus", iteration=window, obs=final,
         action={"knob": lens, "to": target}, before=before, after=optics.state(),
         fit={k: v for k, v in fit.items() if k != "points"},
         sides={"distance": d, "sizes_px": sizes, "asymmetry": symmetric})
    if symmetric is not None and symmetric > symmetry_tol:
        return _handover(step, window, f"the probe is {symmetric:.0%} larger on one side of the "
                         "fitted focus than the other; focus with CL3 by hand", final, log, optics)
    reason = "converged" if symmetric is not None else \
        "converged (sides not checked: a side frame was not trusted)"
    details = {k: fit[k] for k in ("focus", "a", "minimum", "double_area_distance") if k in fit}
    details["cl3"] = target
    return ControllerResult(step, True, window, reason, final=final, details=details)


def _size2(o: Observation) -> float:
    return float(o.values["sigma_major_px"]) ** 2 + float(o.values["sigma_minor_px"]) ** 2


def _vcurve(points: list[tuple[int, float]], *, min_per_arm: int, min_r2: float) -> dict:
    """Fit σ² = a (x - f)² + c to trusted frames; say why not, and where to look.

    ``estimate`` (when the fit fails) is where the next scan should centre:
    from one arm's straight line in σ, its intercept with zero size.
    """
    out: dict[str, Any] = {"ok": False, "n": len(points)}
    if len(points) < 3:
        out["why"] = f"only {len(points)} trusted frames in the scan (clipped, faint or lost)"
        return out
    x = np.array([p[0] for p in points], dtype=float)
    y = np.array([p[1] for p in points], dtype=float)
    x0 = float(x.mean())
    a, b, c = np.polyfit(x - x0, y, 2)
    model = np.polyval([a, b, c], x - x0)
    ss = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float(((y - model) ** 2).sum()) / ss if ss > 0 else 0.0
    out.update(a=float(a), r2=r2)
    if a > 0:
        f = x0 - b / (2 * a)
        minimum = float(c - b * b / (4 * a))
        out["minimum"] = minimum
        if minimum > 0:
            # Where the probe's area has doubled: the best place to see its shape.
            out["double_area_distance"] = float(np.sqrt(minimum / a))
        left, right = int((x < f).sum()), int((x > f).sum())
        out.update(focus=float(f), left=left, right=right)
        if left >= min_per_arm and right >= min_per_arm and x.min() < f < x.max():
            if r2 < min_r2:
                out["why"] = f"the V-curve fits poorly (R² {r2:.2f} < {min_r2})"
                return out
            out["ok"] = True
            inner_left = float((f - x[x < f]).min())
            inner_right = float((x[x > f] - f).min())
            out["inner_distance"] = max(inner_left, inner_right)
            return out
    out["why"] = "trusted frames on one side of focus only"
    if a > 0 and r2 >= min_r2:
        # The curve bends up and fits: its own vertex is the best guess, also
        # beyond the scan (an arm's straight line would overshoot by as much
        # as the focused probe is wide -- ~0x7C0 at CM 3000 on the simulator).
        out["estimate"] = float(out["focus"])
        return out
    # Straight (far out on one arm): follow it down to zero size.
    sigma = np.sqrt(np.clip(y, 0, None))
    slope, intercept = np.polyfit(x, sigma, 1)
    if slope != 0 and np.isfinite(slope):
        out["estimate"] = float(-intercept / slope)
    return out


def _focus_sharpness(optics: OpticsSession, observer: Any, log: DecisionLog, *, step: str,
                     lens: str, span: int, spacing: int, recentre_window: int,
                     approve: Any) -> ControllerResult:
    """HAADF sharpness (SOP 6.7): scan, then a parabola near the sharpest point."""
    def metric(o: Observation) -> float:
        return -float(o.values["gradient_energy"])

    centre_value = optics.state()["lenses"][lens]["value"]
    for window in range(recentre_window + 1):
        points: list[tuple[int, float]] = []
        last: Observation | None = None
        scan = {"knob": lens, "scan": [hex(centre_value - span), hex(centre_value + span)],
                "spacing": hex(spacing), "then": "back to the best point"}
        if not _proposed(approve, step, scan):
            return _declined(step, window, scan, last, log, optics)
        for value in range(centre_value - span, centre_value + span + 1, spacing):
            optics.move_lens(lens, value, why=f"{step}: scan")
            o = observer.observe("sharpness")
            last = o
            if o.usable:
                points.append((value, metric(o)))
        if len(points) < 3:
            optics.move_lens(lens, centre_value, why=f"{step}: back to start")
            return _handover(step, window, f"too few usable frames while scanning {lens}; "
                             "focus by hand", last, log, optics)
        values = np.array([p[0] for p in points], dtype=float)
        scores = np.array([p[1] for p in points])
        best = int(np.argmin(scores))
        _log(log, step, f"scanned {lens}", iteration=window, obs=last, before=optics.state(),
             scan=[[int(v), float(m)] for v, m in points])
        at_edge = best in (0, len(points) - 1)
        if at_edge and window < recentre_window:
            centre_value = int(values[best])
            continue
        if at_edge:
            optics.move_lens(lens, int(values[best]), why=f"{step}: best of scan")
            return _handover(step, window, f"best focus lies beyond the {lens} scan; focus by "
                             "hand", last, log, optics)
        lo, hi = max(0, best - 2), min(len(points), best + 3)
        a, b, _c = np.polyfit(values[lo:hi], scores[lo:hi], 2)
        target = values[best] if a <= 0 else -b / (2 * a)
        target = int(round(min(max(target, values[lo]), values[hi - 1])))
        proposal = {"knob": lens, "to": hex(target), "from": hex(optics.state()["lenses"][lens]["value"])}
        if not _proposed(approve, step, proposal):
            optics.move_lens(lens, centre_value, why=f"{step}: declined, back to start")
            return _declined(step, window, proposal, last, log, optics)
        before = optics.state()
        optics.move_lens(lens, target, why=f"{step}: best focus")
        final = observer.observe("sharpness")
        _log(log, step, "converged", iteration=window, obs=final,
             action={"knob": lens, "to": target}, before=before, after=optics.state(),
             fit=[a, b])
        return ControllerResult(step, True, window, "converged", final=final)
    raise AssertionError("unreachable")


# --- stigmation: CL stig ---------------------------------------------------------------


def _astig(obs: Observation) -> np.ndarray:
    e = float(obs.values["ellipticity"])
    angle = float(obs.values["angle_rad"])
    return e * np.array([math.cos(2 * angle), math.sin(2 * angle)])


def _astig_pair(optics: OpticsSession, observer: Any, focus_value: int, defocus: int,
                step: str) -> tuple[np.ndarray | None, Observation | None, list]:
    """The astigmatism vector from one frame either side of focus.

    An astigmatic probe is stretched one way on one side of focus and the
    perpendicular way on the other, so its vector ``e (cos 2θ, sin 2θ)``
    flips sign; half the difference is the astigmatism, and any elongation
    that does *not* flip (camera, residual clipping) cancels. Returns None
    when either frame's shape cannot be trusted. CL3 is back at focus after.
    """
    frames = []
    try:
        for value in (focus_value + defocus, focus_value - defocus):
            optics.move_lens("CL3", value, why=f"{step}: off focus to see the astigmatism")
            frames.append(observer.observe("probe"))
    finally:
        optics.move_lens("CL3", focus_value, why=f"{step}: back to focus")
    sides = [{"ellipticity": round(float(o.values["ellipticity"]), 4),
              "angle_rad": round(float(o.values["angle_rad"]), 4),
              "size_valid": bool(o.values.get("size_valid", True)), "usable": o.usable}
             for o in frames]
    if not all(o.usable and o.values.get("size_valid", True) for o in frames):
        bad = next(o for o in frames if not (o.usable and o.values.get("size_valid", True)))
        return None, bad, sides
    return 0.5 * (_astig(frames[0]) - _astig(frames[1])), frames[0], sides


#: Defocus for judging the stigmation, when no focus fit says better, and its bounds.
STIG_DEFOCUS_DEFAULT = 0x400
STIG_DEFOCUS_RANGE = (0x200, 0x1000)


def stig_defocus(focus_fit: dict | None) -> int:
    """CL3 distance from focus at which to judge the probe's shape.

    Where the probe's area has doubled (``double_area_distance`` from the
    V-curve; defocus ≈ crossover / convergence): nearer, the crossover hides
    the shape; further, the ellipticity falls off as 2A/d. Clamped to
    ``STIG_DEFOCUS_RANGE``; without a fit, ``STIG_DEFOCUS_DEFAULT``.
    """
    d = (focus_fit or {}).get("double_area_distance")
    if d is None or not np.isfinite(d):
        return STIG_DEFOCUS_DEFAULT
    lo, hi = STIG_DEFOCUS_RANGE
    return int(round(min(max(float(d), lo), hi)))


def correct_stigmation(optics: OpticsSession, observer: Any, log: DecisionLog, *,
                       step: str = "stigmation", tol: float = 0.05, defocus: int | None = None,
                       focus_fit: dict | None = None, nudge: int | None = None,
                       max_iter: int = 8, min_response: float = 0.01,
                       approve: Any = None, confirm: Any = None) -> ControllerResult:
    """Make the probe round with the CL stigmator (needed above CM ~6000).

    **Judged off focus, on both sides** (2026-11-27). At best focus an
    astigmatic probe is round -- the circle of least confusion -- so there is
    nothing to measure there, and on the F200 the focused probe clips the
    Screen Camera anyway. The probe is measured at CL3 ``focus ± defocus``,
    where it is larger and unclipped; the astigmatism is half the difference
    of the two shape vectors (:func:`_astig_pair`). The step starts at focus
    (the procedure runs it after the focus step) and always ends there.

    ``defocus``: by default where the last focus fit says the probe's area
    has doubled (:func:`stig_defocus`), the most sensitive place. There, an
    ellipticity ``tol`` of 0.05 leaves astigmatism that enlarges the focused
    probe by well under 1%. If the pair is not trusted there (clipped, faint),
    it is tried once at twice the distance.

    Corrections come from a response matrix measured with two stigmator
    nudges, as for centring; ``tol`` is on the astigmatism vector's length.
    """
    _require_quantitative(observer)
    cap = optics.step_caps["CL_STIG"]
    nudge = min(int(nudge or cap), cap)
    focus_value = int(optics.state()["lenses"]["CL3"]["value"])
    defocus = int(defocus) if defocus is not None else stig_defocus(focus_fit)

    def measure():
        return _astig_pair(optics, observer, focus_value, defocus, step)

    v, obs, sides = measure()
    if v is None and defocus < STIG_DEFOCUS_RANGE[1]:
        defocus = min(2 * defocus, STIG_DEFOCUS_RANGE[1])
        v, obs, sides = measure()
    if v is None:
        return _handover(step, 0, f"the probe's shape is not trusted at CL3 ±{defocus:#x} "
                         "(clipped, faint or lost): stigmate by hand", obs, log, optics)
    if np.hypot(*v) <= tol:
        _log(log, step, "already round", obs=obs, before=optics.state(), astig=v, tol=tol,
             sides=sides, defocus=defocus)
        return ControllerResult(step, True, 0, "already round", final=obs)

    columns = []
    for axis in (0, 1):
        delta = [0, 0]
        delta[axis] = nudge
        optics.nudge_deflector("CL_STIG", *delta, why=f"{step}: measure response")
        try:
            moved, lost, _ = measure()
        finally:
            optics.nudge_deflector("CL_STIG", *(-d for d in delta), why=f"{step}: undo nudge")
        if moved is None:
            return _handover(step, 0, "lost the probe's shape while measuring the stigmator",
                             lost, log, optics)
        columns.append(moved - v)
    # Per nudge, not per count: the shape changes by ~0.03 per 0x100, so a
    # determinant threshold in per-count units would call any stigmator dead.
    per_nudge = np.column_stack(columns)
    response = per_nudge / nudge
    weak = min(float(np.hypot(*per_nudge[:, 0])), float(np.hypot(*per_nudge[:, 1]))) < min_response
    _log(log, step, "measured the CL stig response", obs=obs, before=optics.state(),
         response=response, astig=v, sides=sides, defocus=defocus)

    for iteration in range(1, max_iter + 1):
        correction = None
        if not weak and np.linalg.cond(per_nudge) < 1e3:
            correction = np.linalg.solve(per_nudge, -v) * nudge
        if correction is None:
            return _handover(step, iteration, "the CL stigmator hardly changes the shape; "
                             "check by hand", obs, log, optics)
        while True:
            move = _clip(correction, optics.step_caps["CL_STIG"])
            proposal = {"knob": "CL_STIG", "delta": [int(move[0]), int(move[1])],
                        "limit": int(optics.step_caps["CL_STIG"]),
                        "astigmatism": round(float(np.hypot(*v)), 3)}
            verdict = _proposed(approve, step, proposal)
            if verdict != RECAP:
                break
        if not verdict:
            return _declined(step, iteration, proposal, obs, log, optics)
        before = optics.state()
        optics.nudge_deflector("CL_STIG", int(move[0]), int(move[1]), why=f"{step}: correct")
        v_new, obs_new, sides = measure()
        _log(log, step, "correct CL stig", iteration=iteration, obs=obs_new,
             action={"knob": "CL_STIG", "delta": move.tolist()}, before=before,
             after=optics.state(), astig=v_new, sides=sides)
        if v_new is None:
            return _handover(step, iteration, "lost the probe's shape after a stigmator "
                             "correction", obs_new, log, optics)
        report = {"knob": "CL_STIG", "delta": [int(move[0]), int(move[1])],
                  "astigmatism_before": round(float(np.hypot(*v)), 3),
                  "astigmatism_now": round(float(np.hypot(*v_new)), 3)}
        if not _kept(confirm, step, report, obs_new):
            return _rejected(step, iteration, "CL_STIG", move, obs_new, log, optics)
        v, obs = v_new, obs_new
        if np.hypot(*v) <= tol:
            return ControllerResult(step, True, iteration, "converged", final=obs)
    return _handover(step, max_iter, f"stigmation did not converge in {max_iter} tries",
                     obs, log, optics)


# --- the condenser aperture: detected here, fixed by the operator ---------------------------


def _rock_spot_shift(optics: OpticsSession, observer: Any, rock: int
                     ) -> tuple[np.ndarray | None, Observation]:
    """How far the bright spot moves between OLf -rock and +rock.

    The spot alone, not the beam's brightness-weighted centre: on the F200 the
    faint halo shows on one side of the rock only (2026-12-07), and a halo a
    little off-centre would drag a weighted centre and read as an aperture
    error.
    """
    with optics.olf_rocked(+rock, why="aperture check: rock OLf +"):
        a = observer.observe("halo")
    with optics.olf_rocked(-rock, why="aperture check: rock OLf -"):
        b = observer.observe("halo")
    for o in (a, b):
        if float(o.values.get("core_confidence", 0.0)) < 0.5:
            return None, o
    spot = lambda o: np.array([o.values["core_x"], o.values["core_y"]], dtype=float)
    return spot(a) - spot(b), a


def check_aperture(optics: OpticsSession, observer: Any, log: DecisionLog, *,
                   step: str = "aperture", rock: int | None = None, tol_px: float = 1.5,
                   approve: Any = None, confirm: Any = None) -> ControllerResult:
    """Does the probe move when OLf is rocked? Then the aperture is off-centre (SOP 6.6).

    The operator's check on the F200 (2026-11-26): "rock OLf, centre the
    condenser aperture". It replaces the 2026-11-05 reading, "rock CL3: if the
    spot moves, centre the aperture". The measurement is the tilt check's; what
    makes it an aperture check is **when** it runs: after the small aperture
    goes in, with BA2 already corrected with the aperture out. So a
    through-focus shift now is the aperture's, and the fix is the aperture --
    never BA2.

    Nimbus never moves an aperture; it measures, hands over, and the procedure
    re-checks after the operator confirms. ``approve`` is accepted for a uniform
    signature; there is no correction to propose. ``confirm``, when given, asks
    the operator to accept "aperture centred", as for "no tilt" in
    :func:`correct_tilt`.
    """
    _require_quantitative(observer)
    rock = optics.olf_rock if rock is None else int(rock)
    shift, obs = _rock_spot_shift(optics, observer, rock)
    if shift is None:
        return _handover(step, 0, "the probe leaves the screen when OLf is rocked: centre it "
                         "and confirm", obs, log, optics)
    if np.hypot(*shift) <= tol_px:
        _log(log, step, "aperture centred", obs=obs, before=optics.state(), shift_px=shift,
             tol_px=tol_px, rock=rock)
        if not _kept(confirm, step, _no_change_report("aperture centred", shift, rock, tol_px),
                     obs):
            return _handover(step, 0, "the operator did not accept 'aperture centred': check "
                             "it by hand, then confirm", obs, log, optics)
        return ControllerResult(step, True, 0, "aperture centred", final=obs)
    _log(log, step, "aperture off-centre", obs=obs, before=optics.state(), shift_px=shift,
         tol_px=tol_px, rock=rock)
    return _handover(step, 0, f"the bright spot moves {np.hypot(*shift):.1f} px when OLf is "
                     "rocked with the small aperture in: centre the condenser aperture with "
                     "its knobs (not BA2), then confirm", obs, log, optics)
