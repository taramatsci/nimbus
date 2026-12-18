"""Is this failure worth retrying, fatal, or does it need a person?

Teardown answers "leave the instrument safe". It does not answer "should this
run continue?" — and for an unattended overnight series that is the more
common question. A transient acquisition hiccup at step 12 of 60 should not
lose the other 48; a stage against a hardware limiter should not be retried
into the pole piece.

Three dispositions, deliberately few:

* ``RETRY`` — transient, and the same call may well work again.
* ``FATAL`` — the run cannot continue. Tear down, keep what was written.
* ``NEEDS_HUMAN`` — do not abort and do not retry: hold safe and wait. The
  case where continuing is unsafe but discarding the session is wasteful.

The default for anything unrecognised is ``FATAL``. An unknown failure during
unattended operation on a shared instrument is not something to guess about.
"""

from __future__ import annotations

import enum
from typing import Callable


class Disposition(enum.Enum):
    RETRY = "retry"
    FATAL = "fatal"
    NEEDS_HUMAN = "needs_human"


class StageLimiterError(RuntimeError):
    """A stage axis stopped against a hardware limiter.

    Its own type because it is the clearest ``NEEDS_HUMAN`` case we know of and
    it has no TFS equivalent: JEOL's ``GetStatus()`` reports a per-axis code 2,
    which the server raises rather than swallowing. Retrying drives further
    into the limit; aborting discards a session that a person could rescue by
    repositioning the holder.
    """


class ServerStopped(RuntimeError):
    """The microscope server refused an instruction because a watchdog stop is in force.

    The server has already ended the MDP hold and blanked the beam; it refuses
    everything but reads, the blanker and the hold's release until
    ``nimbus watchdog --clear-server-stop``. ``NEEDS_HUMAN``: retrying meets the
    same refusal, and lifting the stop is the operator's decision. Its own type
    so a workflow can end the way it does on the operator's Ctrl-C instead of
    as a crash (column test 2026-12-18).
    """


class AcquisitionError(RuntimeError):
    """An acquisition failed on the instrument side."""


class TransportError(RuntimeError):
    """The link to the instrument server failed."""


#: Exception type -> disposition. Checked most-specific first.
_DISPOSITIONS: dict[type[BaseException], Disposition] = {
    StageLimiterError: Disposition.NEEDS_HUMAN,
    ServerStopped: Disposition.NEEDS_HUMAN,
    TimeoutError: Disposition.RETRY,
    ConnectionError: Disposition.RETRY,
    TransportError: Disposition.RETRY,
    AcquisitionError: Disposition.RETRY,
    KeyboardInterrupt: Disposition.FATAL,
    MemoryError: Disposition.FATAL,
}


def classify(exc: BaseException) -> Disposition:
    """Disposition for *exc*, defaulting to ``FATAL``.

    ``KeyboardInterrupt`` is FATAL on purpose: an operator reaching for Ctrl-C
    is asking the run to stop, and retrying past it would be the opposite of
    what they asked for. Teardown still runs.
    """
    for exc_type, disposition in _DISPOSITIONS.items():
        if isinstance(exc, exc_type):
            return disposition
    return Disposition.FATAL


def is_retryable(exc: BaseException) -> bool:
    return classify(exc) is Disposition.RETRY


def with_retries(
    func: Callable[[], object],
    *,
    attempts: int = 3,
    on_retry: Callable[[int, BaseException], None] | None = None,
) -> object:
    """Call *func*, retrying only what ``classify`` says is retryable.

    Bounded on purpose. An unbounded retry against a failing instrument is a
    way to spend a night achieving nothing while looking busy, and on a shared
    instrument it also holds the column.
    """
    last: BaseException | None = None
    for attempt in range(1, attempts + 1):
        try:
            return func()
        except BaseException as exc:  # noqa: BLE001 - classified immediately
            if not is_retryable(exc) or attempt == attempts:
                raise
            last = exc
            if on_retry is not None:
                on_retry(attempt, exc)
    if last is not None:  # pragma: no cover - unreachable
        raise last
    return None
