"""Synthetic publisher for developing the companion without a microscope.

``python -m nimbus.companion.demo`` drives :class:`MockMicroscope` through the
same :class:`CompanionView` the real kernel uses, so the browser sees a
genuinely contract-shaped stream (frames, stage state, hello/bye) with nothing
plugged in. Start the server first, then this.
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np

from ..microscopes.mock import MockMicroscope
from .publisher import DEFAULT_ADDRESS, CompanionView

MAX_FPS = 20.0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m nimbus.companion.demo",
        description="Publish synthetic frames to a running companion server.",
    )
    p.add_argument(
        "--fps", type=float, default=1.0, help=f"target frame rate (0 < fps <= {MAX_FPS:g})"
    )
    p.add_argument("--address", default=DEFAULT_ADDRESS, help="companion frame port")
    p.add_argument("--size", type=int, default=512, help="frame edge in pixels")
    args = p.parse_args(argv)
    # Unthrottled the loop saturates a core and floods the SUB's high-water
    # mark, which looks like a companion bug rather than a demo one.
    if not math.isfinite(args.fps) or args.fps <= 0 or args.fps > MAX_FPS:
        p.error(f"--fps must be a finite number in (0, {MAX_FPS:g}]")
    if args.size <= 0:
        p.error("--size must be a positive number of pixels")

    mic = MockMicroscope()
    shape = (args.size, args.size)
    dwell = 4e-6
    period = 1.0 / args.fps

    view = CompanionView(args.address, source="demo")
    view.dwell_us = dwell * 1e6
    view.mag_kx = 160.0

    n = 0
    t0 = time.monotonic()
    print(f"[demo] publishing {args.size}x{args.size} frames to {args.address} "
          f"at ~{args.fps} fps — Ctrl-C to stop.")
    try:
        while True:
            tick = time.monotonic()
            frame = mic.acquire_haadf(dwell, shape)
            # A drifting blob on top of the mock's noise, so the browser has
            # something recognisable to window and pan.
            yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
            cx = shape[1] / 2 + 80 * np.cos(n / 12.0)
            cy = shape[0] / 2 + 80 * np.sin(n / 12.0)
            blob = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 60.0**2))
            frame.image = (frame.image + 3.0 * blob).astype(np.float32)

            n += 1
            elapsed = time.monotonic() - t0
            view.publish_frame(
                frame,
                title=f"demo · frame {n}",
                info=f"{elapsed:5.1f}s · mean {float(frame.image.mean()):.3g}",
                origin="live",
            )
            view.publish_stage(mic.get_stage_position())
            mic.move_stage_by(dx=2e-8, da=np.deg2rad(0.1))

            time.sleep(max(0.0, period - (time.monotonic() - tick)))
    except KeyboardInterrupt:
        print(f"\n[demo] stopped after {n} frames.")
    finally:
        view.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
