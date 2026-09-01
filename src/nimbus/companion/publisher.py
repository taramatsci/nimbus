"""Kernel-side publisher for the NIMBUS Companion.

The notebook kernel owns the one ZMQ REQ socket that talks to the microscope
server (strict send/recv alternation — see
:class:`nimbus.microscopes.tfs.transport.ZMQTransport`), so anything that also
wants to *see* the frames must not become a second conversation with the scope.
:class:`CompanionView` therefore never acquires: it is a passive tee. Workflows
already hand every frame they acquire to a display object (``live=LiveView()``);
``CompanionView`` implements that same duck type and, instead of drawing into
the notebook, shoves the pixels out of a ``zmq.PUB`` socket to the companion
process, which serves them to the browser.

Design constraints:

* **Fire-and-forget.** Every send is ``NOBLOCK`` with ``SNDHWM=4`` and
  ``LINGER=0``. If nobody is listening, or the browser is slow, frames are
  dropped on the floor — silently. A stalled or crashed companion must never
  block, slow, or raise into a microscope routine that is mid-tilt-series.
* **No exception escapes.** Not just the send: array conversion, metadata
  construction and JSON encoding all live inside the guard, because a workflow
  can legitimately hand over an object-dtype array or a ``np.float32`` title
  and a viewer must not be able to abort a tilt series over it. Drops are
  counted in :attr:`CompanionView.dropped` and warned about once per process.
* **Connect, don't bind.** The companion is the long-lived process and binds;
  publishers come and go with every kernel restart.
* **No readbacks.** ``dwell_us`` / ``mag_kx`` / ``pixel_size_m`` are plain
  mutable attributes the caller sets after it changes the corresponding
  microscope state. Querying the scope for them would cost a round-trip per
  frame and, worse, interleave with whatever the routine is doing.

The wire format lives in ``server.pack_frame_message``/``validate_frame`` and
their tests; existing fields are frozen, new fields are added optional-only so
an older peer on either side keeps working (``origin``/``client_ref`` are the
precedent).
"""

from __future__ import annotations

import json
import math
import time
import uuid
import warnings
from contextlib import contextmanager
from typing import Any, Iterator, Optional

import numpy as np
import zmq

from ..microscopes.types import HAADFFrame

# Dtypes the browser can build a TypedArray from directly. Anything else
# (int8, uint32, float16, complex, bool…) is cast to float32 on the way out.
ALLOWED_DTYPES = ("uint8", "uint16", "int32", "float32", "float64")

DEFAULT_ADDRESS = "tcp://127.0.0.1:8642"

# What produced the pixels, as a machine field rather than a display string.
# ``title`` is prose and gets copy-edited; a browser that has to know whether
# the frame on screen is the one *it* asked for cannot key off prose.
#
# * ``live``     — the free-running acquisition loop.
# * ``acquire``  — a frame taken to serve one browser command; carries that
#                  command's ``client_ref``.
# * ``workflow`` — streamed from a multi-step experiment (tilt series, teach
#                  pass, ROI study); no single command owns it, so no ref.
ORIGINS = ("live", "acquire", "workflow")

# One warning per process, not per frame: a workflow publishing a bad array at
# 5 fps would otherwise bury the notebook in identical warnings.
_warned = False


def _warn_dropped(what: str, exc: BaseException) -> None:
    """Say something, once, and never at the cost of the caller.

    ``warnings.warn`` is not a safe call in someone else's kernel: a notebook
    run under ``warnings.simplefilter("error")`` — or with a ``-W error`` in
    ``PYTHONWARNINGS``, which CI images set routinely — turns this line into a
    raised ``RuntimeWarning`` inside a tilt series. The whole module promises
    never to raise into the kernel, and that promise has to cover the code that
    reports the failures too.
    """
    global _warned
    if _warned:
        return
    _warned = True
    try:
        warnings.warn(
            f"companion publisher dropped a {what} ({type(exc).__name__}: {exc}); "
            "further drops are silent",
            RuntimeWarning,
            stacklevel=3,
        )
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:  # noqa: BLE001 — warnings-as-errors, or a broken filter
        pass


class CompanionView:
    """A :class:`~nimbus.workflows.live_view.LiveView`-compatible sink that
    publishes frames to the companion web app instead of the notebook.

    Drop-in for any routine that takes ``live=``::

        cv = CompanionView(source="tilt_series", mag_kx=160.0)
        tracked_tilt_series(mic, ..., live=cv)
        cv.close()

    or use it as a context manager. Because workflows call
    ``live.update(frame.image, ...)`` with a bare array, the pixel calibration
    cannot be inferred per frame — set :attr:`pixel_size_m` (and :attr:`unit`)
    once after you know it, or use :meth:`publish_frame` with the full
    :class:`HAADFFrame`, which sets them for you.
    """

    def __init__(
        self,
        address: str = DEFAULT_ADDRESS,
        *,
        source: str = "live_view",
        dwell_us: Optional[float] = None,
        mag_kx: Optional[float] = None,
        capabilities: Optional[dict[str, bool]] = None,
    ) -> None:
        self.address = address
        self.source = source
        self.dwell_us = dwell_us
        self.mag_kx = mag_kx
        # Identifies *this* publisher on the wire. The companion binds and
        # outlives us; a kernel restarted without closing the old view leaves
        # two publishers on the same port, and without an id the dead one's
        # ``bye`` would blank the live one's badge and its stale dose state
        # would overwrite the running guardrail.
        self.publisher_id = uuid.uuid4().hex
        # What this kernel can actually do, probed once by the caller (see
        # ``attend``). Announced in ``hello`` so the browser can grey out a
        # control instead of offering a button that will 409 — the scope PC
        # runs whatever server build was last deployed on site.
        self.capabilities = capabilities
        self.pixel_size_m: Optional[float] = None
        self.unit = "m"
        # Provenance stamped on frames published without an explicit one. A
        # workflow handed ``live=view`` calls ``update(image, title=...)`` and
        # cannot be asked to label its own frames, so the caller that handed
        # the view over sets this instead — see :meth:`publishing_as`.
        self.origin: Optional[str] = None
        self.client_ref: Optional[str] = None

        self._frame_id = 0
        self._closed = False
        self._sock: Optional[zmq.Socket] = None
        self.dropped = 0  # frames/messages lost to conversion or backpressure

        # A publisher that cannot open its socket degrades to a no-op rather
        # than failing the cell that constructed it.
        sock = None
        try:
            self._ctx = zmq.Context.instance()
            sock = self._ctx.socket(zmq.PUB)
            sock.setsockopt(zmq.SNDHWM, 4)
            sock.setsockopt(zmq.LINGER, 0)
            sock.connect(address)
            self._sock = sock
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:  # noqa: BLE001
            self._closed = True
            self._sock = None
            self.dropped += 1
            _warn_dropped("socket", exc)
            if sock is not None:
                try:
                    sock.close(linger=0)
                except Exception:  # noqa: BLE001
                    pass
            return

        try:
            info: dict[str, Any] = {
                "source": _text(self.source) or "unknown",
                "ts": time.time(),
                "publisher_id": self.publisher_id,
            }
            if self.capabilities is not None:
                info["capabilities"] = {
                    str(k): bool(v) for k, v in dict(self.capabilities).items()
                }
            hello = _dumps(info)
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:  # noqa: BLE001
            self.dropped += 1
            _warn_dropped("hello", exc)
            return
        self._send([b"hello", hello])

    # -- transport ---------------------------------------------------------

    def _send(self, parts: list[bytes]) -> None:
        """Best-effort multipart send. Drops on a full queue, and swallows any
        socket error — a broken companion is not the caller's problem."""
        if self._closed or self._sock is None:
            return
        try:
            self._sock.send_multipart(parts, flags=zmq.NOBLOCK)
        except zmq.Again:
            self.dropped += 1
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:  # noqa: BLE001
            self.dropped += 1
            _warn_dropped("message", exc)

    # -- frames ------------------------------------------------------------

    def _meta(
        self,
        img: np.ndarray,
        *,
        frame_id: int,
        title: Optional[str],
        info: Optional[str],
        ts: float,
        origin: Optional[str] = None,
        client_ref: Optional[str] = None,
    ) -> dict[str, Any]:
        # Every value is sanitised here rather than trusted: the calibration
        # attributes are public and a caller may well have parked a numpy
        # scalar, a nan or an arbitrary object in one of them.
        meta: dict[str, Any] = {
            "frame_id": frame_id,
            "ts": _num(ts),
            "dtype": str(img.dtype),
            "shape": [int(n) for n in img.shape],
            "pixel_size_m": _num(self.pixel_size_m),
            "unit": _text(self.unit) or "m",
            "dwell_us": _num(self.dwell_us),
            "mag_kx": _num(self.mag_kx),
            "title": _text(title),
            "info": _text(info),
            "source": _text(self.source) or "unknown",
        }
        # Omitted rather than sent as null when unknown: absent is exactly what
        # an older kernel sends, so a browser needs one code path for both.
        provenance = _text(origin if origin is not None else self.origin)
        if provenance is not None:
            meta["origin"] = provenance
        ref = _text(client_ref if client_ref is not None else self.client_ref)
        if ref is not None:
            meta["client_ref"] = ref
        return meta

    def update(
        self,
        image: np.ndarray,
        *,
        title: Optional[str] = None,
        info: Optional[str] = None,
        origin: Optional[str] = None,
        client_ref: Optional[str] = None,
    ) -> None:
        """Publish one frame. Signature matches ``LiveView.update`` so a
        routine cannot tell the two apart — the two provenance fields are
        keyword-only extras a plain ``LiveView`` caller never passes.

        Never raises: a frame that cannot be converted or encoded is dropped.
        """
        if self._closed or self._sock is None:
            return  # checked before any conversion work
        try:
            img = _wire_array(np.asarray(image))
            frame_id = self._frame_id + 1
            meta = self._meta(
                img, frame_id=frame_id, title=title, info=info, ts=time.time(),
                origin=origin, client_ref=client_ref,
            )
            parts = [b"frame", _dumps(meta), img.tobytes()]
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:  # noqa: BLE001
            self.dropped += 1
            _warn_dropped("frame", exc)
            return
        self._frame_id = frame_id  # only a wire-ready frame consumes an id
        self._send(parts)

    def publish_frame(
        self,
        frame: HAADFFrame,
        *,
        title: Optional[str] = None,
        info: Optional[str] = None,
        origin: Optional[str] = None,
        client_ref: Optional[str] = None,
    ) -> None:
        """Publish a full :class:`HAADFFrame`, adopting its calibration.

        Preferred over :meth:`update` when you hold the dataclass: the pixel
        size travels with the pixels, so the browser's scale bar is right even
        after a magnification change. Never raises.
        """
        if self._closed or self._sock is None:
            return
        try:
            self.pixel_size_m = _num(frame.pixel_size_m)
            self.unit = _text(frame.unit) or "m"
            image = frame.image
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:  # noqa: BLE001
            self.dropped += 1
            _warn_dropped("frame", exc)
            return
        self.update(
            image, title=title, info=info, origin=origin, client_ref=client_ref
        )

    @contextmanager
    def publishing_as(
        self, origin: Optional[str], *, client_ref: Optional[str] = None
    ) -> Iterator["CompanionView"]:
        """Stamp every frame published inside the block with this provenance.

        For the frames a routine publishes through the ``live=`` duck type,
        which knows nothing about commands or the companion. Restores the
        previous stamp on the way out — nested blocks (a workflow that runs
        inside a commanded step) leave the outer one intact — and never
        raises, so it cannot break the routine it wraps.
        """
        previous = (self.origin, self.client_ref)
        self.origin = origin
        self.client_ref = client_ref
        try:
            yield self
        finally:
            self.origin, self.client_ref = previous

    # -- state -------------------------------------------------------------

    def publish_stage(self, pos: Any) -> None:
        """Publish a stage position: a :class:`StagePosition` (or anything with
        ``.x .y .z .alpha .beta``), or a dict of the same keys.

        Sent in the microscope's own units — metres and **radians**. The
        frontend does the degree/micron conversion for display; converting here
        would mean two places to get it wrong.

        Never raises: an axis that will not become a finite float goes out as
        ``null``, and a position that cannot be read at all is dropped.
        """
        if self._closed or self._sock is None:
            return
        keys = ("x", "y", "z", "alpha", "beta")
        try:
            if isinstance(pos, dict):
                stage = {k: _num(pos.get(k)) for k in keys}
            else:
                stage = {k: _num(getattr(pos, k, None)) for k in keys}
            parts = [
                b"state",
                _dumps({
                    "kind": "stage",
                    "ts": time.time(),
                    "publisher_id": self.publisher_id,
                    "stage": stage,
                }),
            ]
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:  # noqa: BLE001
            self.dropped += 1
            _warn_dropped("stage position", exc)
            return
        self._send(parts)

    def publish_state(self, kind: str, **fields: Any) -> None:
        """Publish a non-frame state message of any ``kind``.

        Same ``state`` topic as :meth:`publish_stage` — the companion routes on
        ``kind``. Used for the dose guardrail (``kind="dose"``) so a browser can
        show how long the beam stays on the sample without asking the kernel.

        Never raises: an unencodable field costs the message, not the loop.
        """
        if self._closed or self._sock is None:
            return
        try:
            payload = {
                "kind": _text(kind) or "unknown",
                "ts": time.time(),
                "publisher_id": self.publisher_id,
            }
            for key, value in fields.items():
                if isinstance(value, bool) or value is None:
                    payload[str(key)] = value
                elif isinstance(value, (int, float)):
                    payload[str(key)] = _num(value)
                elif isinstance(value, (list, tuple)):
                    payload[str(key)] = [_wire_scalar(v) for v in value]
                else:
                    payload[str(key)] = _text(value)
            parts = [b"state", _dumps(payload)]
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:  # noqa: BLE001
            self.dropped += 1
            _warn_dropped("state message", exc)
            return
        self._send(parts)

    def publish_capabilities(self, caps: Any) -> None:
        """Re-announce what this kernel can do, mid-session.

        ``hello`` carries the capability set probed at startup, but a
        capability can be *disproved* later — a magnification readback that
        turns out not to exist on the deployed server, for instance. Rather
        than let the browser keep offering a control that will always fail,
        the loop publishes the corrected set and the companion re-broadcasts
        it. Never raises.
        """
        if self._closed or self._sock is None:
            return
        try:
            clean = {str(k): bool(v) for k, v in dict(caps).items()}
            self.capabilities = clean
            parts = [
                b"state",
                _dumps({
                    "kind": "capabilities",
                    "ts": time.time(),
                    "publisher_id": self.publisher_id,
                    "capabilities": clean,
                }),
            ]
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:  # noqa: BLE001
            self.dropped += 1
            _warn_dropped("capabilities message", exc)
            return
        self._send(parts)

    # -- lifecycle ---------------------------------------------------------

    def close(self) -> None:
        """Say goodbye and drop the socket. Safe to call more than once, and
        never raises — ``close()`` runs in ``finally`` blocks that must not be
        able to mask the real exception."""
        if self._closed:
            return
        sock, self._sock = self._sock, None
        self._closed = True
        try:
            if sock is not None:
                sock.send_multipart(
                    [b"bye", _dumps({"source": _text(self.source) or "unknown",
                                     "ts": time.time(),
                                     "publisher_id": self.publisher_id})],
                    flags=zmq.NOBLOCK,
                )
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception:  # noqa: BLE001 — goodbye is advisory; the server
            pass          # also infers death from the liveness timeout
        try:
            if sock is not None:
                sock.close(linger=0)
        except Exception:  # noqa: BLE001
            pass

    def __enter__(self) -> "CompanionView":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


def _wire_array(img: np.ndarray) -> np.ndarray:
    """C-contiguous, two-dimensional and in a dtype the browser knows how to
    unpack. Raises for anything else — the caller drops the frame."""
    if img.ndim != 2:
        raise ValueError(f"frame must be 2-D, got shape {img.shape}")
    if str(img.dtype) not in ALLOWED_DTYPES:
        img = img.astype(np.float32)
    return np.ascontiguousarray(img)


# Lists cross the wire whole (a 4096-channel spectrum must not be elided);
# each element passes through here. Raw ndarrays still stringify — callers
# convert with .tolist() first.
def _wire_scalar(v: Any) -> Any:
    if v is None or isinstance(v, (bool, int, str)):
        return v
    return _num(v)


def _num(v: Any) -> Optional[float]:
    """A JSON-safe float, or ``None``. Non-finite is ``None`` too: ``nan`` is
    not valid JSON and a browser cannot render it either way."""
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError, OverflowError):
        return None
    return f if math.isfinite(f) else None


def _text(v: Any) -> Optional[str]:
    """A JSON-safe string, or ``None``. Numpy scalars and dataclasses stringify
    rather than blowing up the encoder."""
    if v is None:
        return None
    if isinstance(v, str):
        return v
    try:
        return str(v)
    except Exception:  # noqa: BLE001
        return None


def _dumps(obj: Any) -> bytes:
    """Encode, with ``allow_nan=False`` as the backstop behind the field-level
    sanitisers: strict JSON is what the browser's ``JSON.parse`` accepts."""
    return json.dumps(obj, allow_nan=False).encode("utf-8")
