"""The instrument's safe state after a run that did not finish (H-5, 2026-11-30).

The named safe state is **the beam blanked**. Until this, a run that raised left
the beam wherever its last call put it: parked on a particle, on a 4D-STEM
scan position, or on the camera with the central beam on it. Unattended, that
spot took dose until someone came back to the console.

Only on failure. A run that ends as planned, or that the operator stops between
steps, leaves the beam as it would anyway; blanking then would change the
instrument behind the operator's back.

The blank request is bounded to ``BLANK_REPLY_S``: the run may have failed
because the server stopped answering, and the default ten-minute reply deadline
would hold the failure for that long before reporting it.
"""

from __future__ import annotations

import contextlib
from typing import Any

#: Seconds to wait for the blanker's reply on the failure path.
BLANK_REPLY_S = 30.0


@contextlib.contextmanager
def bounded_replies(microscope: Any, seconds: float):
    """Cap the client's reply deadline for the calls inside, where it has one."""
    if not hasattr(microscope, "reply_deadline_s"):
        yield
        return
    previous = getattr(microscope, "reply_timeout_override_s", None)
    microscope.reply_timeout_override_s = float(seconds)
    try:
        yield
    finally:
        microscope.reply_timeout_override_s = previous


def blank_beam(microscope: Any) -> bool:
    """Blank, within ``BLANK_REPLY_S``; returns the blanker's reported state."""
    with bounded_replies(microscope, BLANK_REPLY_S):
        state = microscope.set_beam_blanked(True)
    if state is False:
        raise RuntimeError("asked the beam to blank; the blanker reports it is not")
    return bool(state)


def register_blank_on_failure(run: Any, microscope: Any) -> bool:
    """Blank ``microscope``'s beam if ``run`` fails; False when it has no blanker."""
    from ..microscopes.capabilities import BeamBlanker

    if not isinstance(microscope, BeamBlanker):
        return False
    run.on_failure("blank the beam", lambda: blank_beam(microscope))
    return True
