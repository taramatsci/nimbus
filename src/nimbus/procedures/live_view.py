"""Remote software live view for STEM/HAADF.

The microscope's own "live scan" (``start_live_scan`` -> TIA
``AcquireMode = CONTINUOUS``) runs the scan on the microscope PC and paints
frames into a TIA window *there*. A remote operator driving the scope from a
Jupyter notebook over ZMQ never sees any of it — which is exactly the blind spot
this module fills.

Instead of the (invisible) server-side continuous scan, :func:`live_view` builds
a live feed **client-side**: it repeatedly grabs single ``acquire_haadf`` frames
and redraws them in place in the notebook. No server change is required — it uses
only the single-frame HAADF route the rest of the stack already relies on.

Design constraints that shaped this:

* **Single-threaded, blocking, interrupt-to-stop.** The ZMQ transport is one
  REQ socket with strict send/recv alternation (see
  :class:`nimbus.microscopes.tfs.transport.ZMQTransport`). A background thread
  sharing that socket with the main thread would interleave requests and corrupt
  the REQ/REP state machine — and worse, interleave COM calls on a microscope we
  can't easily recover remotely. So the feed blocks the cell and stops on the
  kernel-interrupt button (or ``max_frames`` / ``max_seconds``). To *watch a
  long routine*, hand it a :class:`LiveView` (see below) rather than running two
  microscope conversations at once.

* **Streaming from inside routines.** :class:`LiveView` is a reusable in-place
  display. Long routines (eucentric search, tilt measurements) take an optional
  ``live=LiveView(...)`` and push every frame they already acquire to it, so the
  remote operator sees the routine's actual frames — not a second, competing
  scan.

Rendering uses a bare ``matplotlib.figure.Figure`` rendered to PNG and pushed
through an IPython display handle (``handle.update``). That updates the image in
place with no flicker and — unlike pyplot's inline backend — leaves no stray
duplicate figure at cell end. If matplotlib/IPython aren't importable (headless,
tests) it degrades to printing frame statistics.
"""

from __future__ import annotations

import time
from typing import Any, Optional

import numpy as np

from ..microscopes.capabilities import STEMImager


def _in_notebook() -> bool:
    """True only inside a live IPython kernel (Jupyter/JupyterLab), where an
    updatable display handle actually renders. A plain script or a terminal
    IPython returns False so callers degrade to text output."""
    try:
        from IPython import get_ipython  # type: ignore

        ip = get_ipython()
        return ip is not None and ip.__class__.__name__ == "ZMQInteractiveShell"
    except Exception:  # noqa: BLE001
        return False


class LiveView:
    """An in-place image display for the notebook, updated frame by frame.

    Create one, then call :meth:`update` with each new image; the same cell
    output region is redrawn (no scrolling wall of plots). Pass an instance to
    any routine that accepts ``live=`` to watch its frames stream by, or drive it
    yourself via :func:`live_view`.

    Contrast (``clim``) auto-scales to the ``percentile`` window of each frame by
    default, so a live HAADF stays visible as counts drift; pass a fixed
    ``clim=(lo, hi)`` to freeze it. ``downsample`` thins the image before drawing
    (display only — it does not change what is transferred over the wire; control
    payload size with the acquisition ``shape``).
    """

    def __init__(
        self,
        *,
        figsize: tuple[float, float] = (5.0, 5.0),
        cmap: str = "gray",
        percentile: tuple[float, float] = (1.0, 99.0),
        clim: Optional[tuple[float, float]] = None,
        title: str = "live",
        downsample: int = 1,
        dpi: int = 100,
        crosshair: bool = False,
    ) -> None:
        self.figsize = figsize
        self.cmap = cmap
        self.percentile = percentile
        self.clim = clim
        self.title = title
        self.downsample = max(1, int(downsample))
        self.dpi = int(dpi)
        self.crosshair = bool(crosshair)

        # Lazy, optional deps: a live view is a notebook nicety, not a hard
        # requirement of the workflow. Graphical mode needs both the imports AND
        # a live IPython kernel with a frontend (a plain script or a bare shell
        # can't host an updatable display handle) — otherwise fall back to text.
        self._ok = _in_notebook()
        if self._ok:
            try:
                from IPython.display import Image, display  # type: ignore
                from matplotlib.backends.backend_agg import FigureCanvasAgg  # type: ignore
                from matplotlib.figure import Figure  # type: ignore

                self._Figure = Figure
                self._Canvas = FigureCanvasAgg
                self._display = display
                self._IPImage = Image
            except Exception:  # noqa: BLE001 — any import problem => text fallback
                self._ok = False

        self._fig: Any = None
        self._ax: Any = None
        self._im: Any = None
        self._handle: Any = None
        self._closed = False

    def _clims(self, img: np.ndarray) -> tuple[float, float]:
        if self.clim is not None:
            return float(self.clim[0]), float(self.clim[1])
        lo, hi = np.percentile(img, self.percentile)
        lo, hi = float(lo), float(hi)
        if hi <= lo:
            hi = lo + 1.0
        return lo, hi

    def _render(self):
        from io import BytesIO

        buf = BytesIO()
        self._fig.savefig(
            buf, format="png", bbox_inches="tight", pad_inches=0.05, dpi=self.dpi
        )
        buf.seek(0)
        return self._IPImage(data=buf.read())

    def _ensure(self, img: np.ndarray) -> None:
        if self._fig is not None:
            return
        self._fig = self._Figure(figsize=self.figsize)
        self._Canvas(self._fig)  # attach an Agg canvas so savefig works
        self._ax = self._fig.add_subplot(111)
        self._ax.set_axis_off()
        lo, hi = self._clims(img)
        self._im = self._ax.imshow(img, cmap=self.cmap, vmin=lo, vmax=hi)
        if self.crosshair:
            rows, cols = img.shape[:2]
            self._ax.axhline(rows / 2, color="#ff3b3b", lw=0.6, alpha=0.7)
            self._ax.axvline(cols / 2, color="#ff3b3b", lw=0.6, alpha=0.7)
        self._handle = self._display(self._render(), display_id=True)

    def update(
        self, image: np.ndarray, *, title: Optional[str] = None, info: Optional[str] = None
    ) -> None:
        """Redraw the display with ``image``. ``title`` overrides the header for
        this frame; ``info`` is a second title line for live stats."""
        if self._closed:
            return
        img = np.asarray(image)
        if self.downsample > 1:
            img = img[:: self.downsample, :: self.downsample]

        if not self._ok:
            ttl = title if title is not None else self.title
            print(
                f"[live] {ttl}  shape={img.shape}  "
                f"mean={float(np.mean(img)):.3g}  max={float(np.max(img)):.3g}"
                + (f"  {info}" if info else "")
            )
            return

        self._ensure(img)
        self._im.set_data(img)
        self._im.set_clim(*self._clims(img))
        ttl = title if title is not None else self.title
        if info:
            ttl = f"{ttl}\n{info}"
        self._ax.set_title(ttl, fontsize=9)
        if self._handle is not None:
            self._handle.update(self._render())

    def close(self) -> None:
        """Release the figure. Safe to call more than once."""
        self._closed = True
        if self._fig is not None and self._ok:
            try:
                import matplotlib.pyplot as plt  # noqa: F401

                plt.close(self._fig)
            except Exception:  # noqa: BLE001
                pass
        self._fig = None

    def __enter__(self) -> "LiveView":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


def live_view(
    microscope: STEMImager,
    *,
    dwell: float = 1e-6,
    shape: tuple[int, int] = (512, 512),
    offset: tuple[float, float] = (0.0, 0.0),
    cmap: str = "gray",
    percentile: tuple[float, float] = (1.0, 99.0),
    clim: Optional[tuple[float, float]] = None,
    max_frames: Optional[int] = None,
    max_seconds: Optional[float] = None,
    show_stage: bool = False,
    display: Optional[LiveView] = None,
):
    """Stream a client-side HAADF live view into the notebook.

    Loops ``acquire_haadf`` and redraws each frame in place until you press the
    kernel **interrupt** button (``KeyboardInterrupt``), or until ``max_frames``
    / ``max_seconds`` is reached. Returns the last :class:`HAADFFrame` acquired.

    This is the remote operator's "what is the beam doing right now" window: run
    it, watch, interrupt, then issue a stage nudge in the next cell and run it
    again. Keep ``shape`` modest (default 512x512) and ``dwell`` short — frame
    rate is bounded by scan time (``dwell x pixels``) plus the pickled round-trip
    over ZMQ, so a 1024x1024 feed is sluggish.

    ``show_stage=True`` adds the live alpha tilt to the caption (one extra
    round-trip per frame). Pass an existing ``display=LiveView(...)`` to reuse a
    display object across cells; otherwise a fresh one is created and closed on
    exit.
    """
    lv = display if display is not None else LiveView(
        cmap=cmap, percentile=percentile, clim=clim, title="live"
    )
    owns_display = display is None

    frame = None
    n = 0
    t0 = time.monotonic()
    try:
        while True:
            frame = microscope.acquire_haadf(dwell, shape, offset)
            n += 1
            elapsed = time.monotonic() - t0
            fps = n / elapsed if elapsed > 0 else 0.0
            title = f"live · frame {n} · {elapsed:5.1f}s · {fps:4.1f} fps"
            if show_stage:
                try:
                    pos = microscope.get_stage_position()  # type: ignore[attr-defined]
                    title += f" · α={np.rad2deg(pos.alpha):+.2f}°"
                except Exception:  # noqa: BLE001
                    pass
            info = (
                f"mean {float(np.mean(frame.image)):.3g}  "
                f"max {float(np.max(frame.image)):.3g}"
            )
            lv.update(frame.image, title=title, info=info)

            if max_frames is not None and n >= int(max_frames):
                break
            if max_seconds is not None and elapsed >= float(max_seconds):
                break
    except KeyboardInterrupt:
        print(f"\n[live_view] stopped by user after {n} frames "
              f"({time.monotonic() - t0:.1f}s).")
    finally:
        if owns_display:
            lv.close()
    return frame


_RECENTER_HELP = (
    "  move: w/a/s/d = +y/-x/-y/+x by step   z/x = defocus -/+   "
    "'DX DY' = nudge DX,DY nm\n"
    "  step: +/- = double/halve    f = refresh frame    "
    "<Enter> or 'ok' = accept    'q' = abort"
)


def remote_recenter(
    microscope,
    *,
    display: Optional[LiveView] = None,
    dwell: float = 1e-6,
    shape: tuple[int, int] = (512, 512),
    offset: tuple[float, float] = (0.0, 0.0),
    step_nm: float = 100.0,
    focus_step_nm: float = 50.0,
    show_stage: bool = True,
    prompt=input,
):
    """Remote, human-in-the-loop recenter: watch a client-side frame and nudge.

    The stage↔image axis mapping isn't calibrated (which is exactly why the teach
    pass recenters by eye), so this doesn't try to compute a move from a clicked
    pixel. Instead it is a **watch-and-nudge pad**: each round it acquires and
    shows a frame with a centre crosshair, then reads a one-line command —

        w / a / s / d   nudge the stage by ``step_nm`` (+y / -x / -y / +x)
        z / x           step the defocus by ``focus_step_nm`` (-/+)
        + / -           double / halve the step
        "DX DY"         nudge the stage by DX, DY nm (explicit)
        f               re-acquire (refresh) without moving
        <Enter> / ok    accept the current position and return the frame
        q               abort (raises KeyboardInterrupt)

    You judge which key moves which way by watching the image respond — the same
    visual loop as a by-eye recenter, just driven from here. Designed to be passed
    as ``teach_recenter(..., prompt=lambda msg: remote_recenter(mic, display=LV))``
    and used in the manual go-to-start / reseat cells. Returns the accepted
    :class:`HAADFFrame`.
    """
    lv = display if display is not None else LiveView(crosshair=True, title="recenter")
    owns_display = display is None
    step = float(step_nm)
    frame = None

    def _show(note: str = "") -> None:
        nonlocal frame
        frame = microscope.acquire_haadf(dwell, shape, offset)
        info = f"step={step:.0f} nm"
        if show_stage:
            try:
                p = microscope.get_stage_position()
                info += (f"  x={p.x * 1e9:+.0f} y={p.y * 1e9:+.0f} nm "
                         f"α={np.rad2deg(p.alpha):+.1f}°")
            except Exception:  # noqa: BLE001
                pass
        lv.update(frame.image, title=f"recenter · {note}" if note else "recenter", info=info)

    try:
        _show("start")
        while True:
            cmd = str(prompt(_RECENTER_HELP + "\n> ")).strip().lower()
            if cmd in ("", "ok", "done", "y"):
                return frame
            if cmd == "q":
                raise KeyboardInterrupt("remote_recenter aborted by user")
            if cmd == "f":
                _show("refresh")
                continue
            if cmd == "+":
                step *= 2; _show(); continue
            if cmd == "-":
                step /= 2; _show(); continue
            if cmd in ("w", "a", "s", "d"):
                dx = {"d": step, "a": -step}.get(cmd, 0.0) * 1e-9
                dy = {"w": step, "s": -step}.get(cmd, 0.0) * 1e-9
                microscope.move_stage_by(dx=float(dx), dy=float(dy))
                _show(f"moved {cmd}")
                continue
            if cmd in ("z", "x"):
                try:
                    df = (-focus_step_nm if cmd == "z" else focus_step_nm) * 1e-9
                    microscope.change_defocus(float(df))
                    _show(f"defocus {cmd}")
                except Exception:  # noqa: BLE001
                    print("  [recenter] this microscope has no focus control.")
                continue
            # explicit "DX DY" nudge in nm
            parts = cmd.replace(",", " ").split()
            if len(parts) == 2:
                try:
                    dx, dy = float(parts[0]) * 1e-9, float(parts[1]) * 1e-9
                    microscope.move_stage_by(dx=dx, dy=dy)
                    _show(f"nudge {parts[0]},{parts[1]} nm")
                    continue
                except ValueError:
                    pass
            print(f"  [recenter] unrecognised: {cmd!r}")
    finally:
        if owns_display:
            lv.close()

