"""Guaranteed cleanup, whatever the run does on its way out.

The gap this closes: ``finally`` appears **nowhere** in ``src/nimbus/``. A
60-step tilt series that raises at step 40 leaves ``start_live_scan`` with no
matching stop, possibly a stage mid-move, and a sink still open. On a shared
instrument with hour-long series that is safety-adjacent.

**Each cleanup action is attempted independently.** The obvious implementation
— a single ``finally`` doing everything in sequence — breaks the moment one
action raises: everything after it silently never runs. That matters more with
a second vendor, because a JEOL acquisition spans a COM connection and two REST
services, so "stop the scan" and "close the store" can fail independently. Each
action here is isolated, recorded, and reported, and the original exception is
never displaced by a failure during cleanup.
"""

from __future__ import annotations

import contextlib
from contextlib import contextmanager
from typing import Any, Callable, Iterator

from .logging import RunLogger
from .sink import Sink, new_run_id


class RunContext:
    """Cleanup actions registered while a run proceeds, run in reverse order.

    Reverse order because these are nested resources: the live scan started
    after the sink opened, so it should stop before the sink closes.
    """

    def __init__(self, run_id: str, log: RunLogger):
        self.run_id = run_id
        self.log = log
        self.steps_completed = 0
        self._actions: list[tuple[str, Callable[[], Any]]] = []
        self._failure_actions: list[tuple[str, Callable[[], Any]]] = []
        self.teardown_errors: list[tuple[str, BaseException]] = []
        #: Why the run was asked to stop between steps, once it was (H-5).
        self.stop_reason: str | None = None
        self._stops: list[Callable[[], Any]] = []
        self._watch_root: Any = None
        import time as _time

        self.started = _time.time()

    def add_stop(self, stop_requested: Callable[[], Any] | None) -> None:
        """A caller's own stop flag (e.g. ``lut-4dstem``'s Ctrl-C handler)."""
        if stop_requested is not None:
            self._stops.append(stop_requested)

    def should_stop(self) -> str | None:
        """Why to stop before the next step, or None. Call between steps.

        True for the caller's own ``stop_requested`` and for the watchdog's
        stop file when it is newer than this run (2026-12-01): a run asked to
        stop ends its loop the ordinary way, and ``run_context`` marks it
        incomplete and records why. A broken flag is never a stop.
        """
        if self.stop_reason is not None:
            return self.stop_reason
        for stop in self._stops:
            try:
                if stop():
                    self.stop_reason = (getattr(stop, "watchdog_reason", None)
                                        or "the operator")
                    break
            except Exception:  # noqa: BLE001 - a broken flag is not a stop
                pass
        if self.stop_reason is None and self._watch_root is not None:
            from .watchdog import stop_reason

            self.stop_reason = stop_reason(self._watch_root, since=self.started)
        if self.stop_reason is not None:
            self.log.teardown("stop requested: " + self.stop_reason, ok=True)
        return self.stop_reason

    def on_teardown(self, name: str, action: Callable[[], Any]) -> None:
        """Register cleanup. Called at most once, even if teardown fails."""
        self._actions.append((name, action))

    def on_failure(self, name: str, action: Callable[[], Any]) -> None:
        """Register an action for the failure path only, run before teardown.

        For putting the instrument in a safe state when a run did not finish
        (H-5, 2026-11-30): blanking the beam is right after a fault, wrong after
        a run that ended as planned. Isolated like teardown: it never raises.
        """
        self._failure_actions.append((name, action))

    def _run_failure_actions(self) -> None:
        while self._failure_actions:
            name, action = self._failure_actions.pop()
            try:
                action()
            except BaseException as exc:  # noqa: BLE001 - reported, not raised
                self.teardown_errors.append((name, exc))
                self.log.teardown(name, ok=False, error=f"{type(exc).__name__}: {exc}")
                import warnings

                warnings.warn(f"the run failed and '{name}' failed too: "
                              f"{type(exc).__name__}: {exc}. Check the instrument at the "
                              "console.", RuntimeWarning, stacklevel=4)
            else:
                self.log.teardown(name, ok=True)

    def step_done(self) -> None:
        self.steps_completed += 1

    def _run_teardown(self) -> None:
        while self._actions:
            name, action = self._actions.pop()
            try:
                action()
            except BaseException as exc:  # noqa: BLE001 - reported, not raised
                # Never let a cleanup failure replace the original exception:
                # the first failure is the one that explains the run, and a
                # secondary error raised from a finally block hides it.
                self.teardown_errors.append((name, exc))
                self.log.teardown(name, ok=False, error=f"{type(exc).__name__}: {exc}")
            else:
                self.log.teardown(name, ok=True)


@contextmanager
def run_context(
    experiment: str,
    *,
    sink: Sink | None = None,
    snapshot: dict[str, Any] | None = None,
    run_id: str | None = None,
    microscope: Any = None,
    **fields: Any,
) -> Iterator[RunContext]:
    """Wrap a run: identity, logging, and cleanup that actually happens.

    Opens the sink if one was given and guarantees ``close()``; logs the start,
    each teardown action, and the failure if there is one. The exception
    propagates — callers decide what to do with it, and swallowing it here
    would turn a failed acquisition into a silently short one.

    ``BaseException`` is caught rather than ``Exception`` so that
    ``KeyboardInterrupt`` also tears down. Ctrl-C during a tilt series is a
    normal way for a run to end and must not leave the scan running.

    ``microscope`` (2026-11-30, H-5) turns on two things:

    - **the beam is blanked when the run raises.** Without it a failed run left
      the beam parked on the last point -- a particle, a scan position -- until
      someone came back. A run that finishes, or that the operator stops
      between steps, is not blanked. Ignored for a microscope without a
      blanker.
    - **the experiment's declared conditions** (``runs.conditions``): read
      before the body runs, which raises ``PreconditionError`` naming the field
      before anything is acquired; read again after a run that finished, which
      raises ``PostconditionError`` once the data is closed. Both readings go
      into the archive, on every path.
    """
    rid = run_id or new_run_id()
    log = RunLogger(rid)
    ctx = RunContext(rid, log)

    log.started(experiment, **fields)

    if sink is not None:
        sink.open(rid, snapshot or {})
        ctx.on_teardown("sink.close", sink.close)
    check = None
    if microscope is not None:
        from .conditions import ConditionCheck, declaration_for
        from .safe_state import register_blank_on_failure

        register_blank_on_failure(ctx, microscope)
        declaration = declaration_for(experiment)
        if declaration is not None:
            check = ConditionCheck(declaration)

    ctx._watch_root = getattr(sink, "nimbus_data_root", None)

    try:
        if check is not None:
            check.check_before(microscope)
        yield ctx
        if check is not None:
            check.check_after(microscope)
    except BaseException as exc:
        log.failed(exc, step_index=ctx.steps_completed)
        # The instrument first: blank before anything is written.
        ctx._run_failure_actions()
        _record_conditions(sink, check, log)
        _record_run_events(sink, ctx, log)
        # Tell the sink the run did not finish, before teardown closes it.
        # Teardown runs on both paths, so without this a crashed store is
        # marked complete and nothing will offer to resume it.
        if sink is not None and hasattr(sink, "mark_incomplete"):
            sink.mark_incomplete()
        ctx._run_teardown()
        raise
    else:
        _record_conditions(sink, check, log)
        if ctx.stop_reason is not None and sink is not None and hasattr(sink, "mark_incomplete"):
            # Stopped between steps: an ordinary exit, but not a finished run.
            sink.mark_incomplete()
        _record_run_events(sink, ctx, log)
        ctx._run_teardown()
        log.finished(ctx.steps_completed)
        failed = check.postcondition_error() if check is not None else None
        if failed is not None:
            # The data is closed and complete; the instrument is not as
            # declared. Safe state, then stop whoever runs next.
            ctx._run_failure_actions()
            raise failed


def _record_run_events(sink: Any, ctx: RunContext, log: Any) -> None:
    """A stop between steps and the watchdog's events during the run, into the archive.

    H-5: "watchdog events go into NXem as events". Never raises.
    """
    record = getattr(sink, "record_event", None)
    if record is None:
        return
    try:
        if ctx.stop_reason is not None:
            record("stopped", {"reason": ctx.stop_reason,
                               "after_steps": ctx.steps_completed})
        if ctx._watch_root is not None:
            from .watchdog import events_since

            for event in events_since(ctx._watch_root, ctx.started):
                record("watchdog", event)
    except BaseException as exc:  # noqa: BLE001 - the run's own outcome comes first
        log.teardown("record run events", ok=False, error=f"{type(exc).__name__}: {exc}")


def _record_conditions(sink: Any, check: Any, log: Any) -> None:
    """The declared conditions and their readings, into the archive. Never raises."""
    record = getattr(sink, "record_conditions", None)
    if check is None or record is None:
        return
    try:
        record(check.record())
    except BaseException as exc:  # noqa: BLE001 - the run's own outcome comes first
        log.teardown("record conditions", ok=False, error=f"{type(exc).__name__}: {exc}")


@contextlib.contextmanager
def not_masking(failure: BaseException | None, what: str):
    """On the failure path, a cleanup step's own error warns instead of replacing it.

    Found by fault injection (H-5, 2026-11-30) in the LUT 4D-STEM scan: with the
    disk gone read-only at point 8, the error raised was the cube description's
    write in the ``finally``, not the pattern's. Any cleanup error would have hidden the
    fault that stopped the scan -- an EOS error at point 5 reported as a save
    failure. With no failure in flight the step raises as usual: a run that
    finished but could not be described must say so.
    """
    if failure is None:
        yield
        return
    try:
        yield
    except Exception as exc:  # noqa: BLE001 - the scan's own failure is what is raised
        import warnings

        warnings.warn(f"the scan failed ({type(failure).__name__}: {failure}) and "
                      f"{what} then failed too: {type(exc).__name__}: {exc}. The scan's "
                      "failure is the one raised; the cube may lack its description.",
                      RuntimeWarning, stacklevel=3)
