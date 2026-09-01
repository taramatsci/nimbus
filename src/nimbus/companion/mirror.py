"""Blocking acquire-and-publish loop: the companion's answer to ``live_view``.

Same shape as :func:`nimbus.workflows.live_view.live_view` — one thread, one
frame at a time, stop with the kernel interrupt button — but the pixels go to
the browser instead of an inline figure. Use it when you want a full-screen
live view on a second monitor while the notebook stays free for commands (well,
free after you interrupt this cell).

The single-thread rule is not a style preference: the ZMQ REQ transport to the
microscope server enforces strict send/recv alternation, so a background
acquisition thread would corrupt the REQ/REP state machine and interleave COM
calls on hardware we cannot easily reset remotely. Never call the microscope
from anywhere but the loop below.
"""

from __future__ import annotations

import time
from typing import Optional

from ..microscopes.capabilities import STEMImager
from .publisher import DEFAULT_ADDRESS, CompanionView


def mirror(
    microscope: STEMImager,
    *,
    address: str = DEFAULT_ADDRESS,
    dwell: float = 1e-6,
    shape: tuple[int, int] = (512, 512),
    offset: tuple[float, float] = (0.0, 0.0),
    mag_kx: Optional[float] = None,
    publish_stage: bool = True,
    max_frames: Optional[int] = None,
    max_seconds: Optional[float] = None,
    frame_sleep: float = 0.0,
):
    """Stream HAADF frames to the companion until interrupted.

    Loops ``acquire_haadf`` and publishes each frame (plus, by default, the
    stage position — one extra round-trip per frame) to the companion process
    at ``address``. Stops on ``KeyboardInterrupt``, ``max_frames`` or
    ``max_seconds``; returns the last :class:`HAADFFrame`.

    ``mag_kx`` is whatever magnification you last *set* — nothing here reads it
    back — and is forwarded so the browser can label the view. ``frame_sleep``
    throttles the loop when you want to leave the scope idle between frames.
    """
    view = CompanionView(address, source="mirror", mag_kx=mag_kx)
    view.dwell_us = float(dwell) * 1e6

    frame = None
    n = 0
    t0 = time.monotonic()
    try:
        while True:
            frame = microscope.acquire_haadf(dwell, shape, offset)
            n += 1
            elapsed = time.monotonic() - t0
            fps = n / elapsed if elapsed > 0 else 0.0
            view.publish_frame(
                frame,
                title=f"mirror · frame {n}",
                info=f"{elapsed:5.1f}s · {fps:4.1f} fps",
                origin="live",
            )
            if publish_stage:
                try:
                    view.publish_stage(microscope.get_stage_position())  # type: ignore[attr-defined]
                except Exception:  # noqa: BLE001 — no stage is not a failure
                    publish_stage = False

            if max_frames is not None and n >= int(max_frames):
                break
            if max_seconds is not None and elapsed >= float(max_seconds):
                break
            if frame_sleep > 0:
                # Never sleep past the deadline: a long frame_sleep with a
                # short max_seconds must still return on time, not an hour
                # later with the scope left scanning.
                nap = frame_sleep
                if max_seconds is not None:
                    nap = min(nap, float(max_seconds) - (time.monotonic() - t0))
                if nap > 0:
                    time.sleep(nap)
                if (
                    max_seconds is not None
                    and time.monotonic() - t0 >= float(max_seconds)
                ):
                    break
    except KeyboardInterrupt:
        print(f"\n[mirror] stopped by user after {n} frames "
              f"({time.monotonic() - t0:.1f}s).")
    finally:
        view.close()
    return frame
