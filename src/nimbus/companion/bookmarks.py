"""The ROI library: named poses the operator can drive back to.

A bookmark is the answer to "put it back". The kernel already has
:mod:`nimbus.procedures.stage_bookmark` for that in a notebook; this module is
the *browser's* half — a small persisted list the companion owns, so a saved
region survives a kernel restart, a page reload and the companion itself being
restarted between sessions.

Three deliberate choices:

* **The companion stores them, the kernel does not.** ``restore_bookmark``
  crosses the relay with the pose already resolved into its parameters, so the
  kernel needs no store, no file and no notion of an id — and the audit row
  shows the five numbers the stage was actually asked for rather than an opaque
  handle nobody can check after the fact.
* **Persisted, but never trusted on the way in.** The file is JSON in the
  operator's home directory and may have been hand-edited, truncated by a
  power cut or written by an older build. Every record is re-validated on load
  and anything unusable is dropped; a corrupt file starts an empty library with
  one log line rather than taking the companion down.
* **Bounded.** The whole list is broadcast to every browser on every mutation,
  thumbnails included, so the library has a hard cap. Reaching it refuses the
  save (with a reason) instead of silently evicting a region the operator
  spent ten minutes finding.

Writes are atomic — a temp file in the same directory, then ``os.replace`` —
because the alternative is a half-written library after a crash, and this file
is the only copy of where the sample's interesting bits are.
"""

from __future__ import annotations

import json
import logging
import math
import os
import secrets
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

log = logging.getLogger("nimbus.companion.bookmarks")

# Where the library lives when the caller does not say. Same ``~/.nimbus``
# directory the kernel token uses, one level down so the companion's own state
# stays together.
DEFAULT_BOOKMARKS_FILE = "bookmarks.json"

# How old the companion's cached stage state may be and still describe where
# the microscope *is*. Ten times the frame staleness threshold on purpose: the
# stage is published once per frame and a slow dwell can make a legitimate
# frame period tens of seconds, but a minute-old position is a guess, and a
# bookmark saved from a guess is a wrong place to drive back to.
STAGE_STALE_AFTER = 60.0

# Most bookmarks kept. See the module docstring: the cap is about the size of
# the payload replayed to every browser, not about disk.
MAX_BOOKMARKS = 200

# Thumbnail edge, in pixels. Small enough that a full library is a few hundred
# kilobytes of data-uri, large enough to recognise a particle by.
THUMBNAIL_PX = 128

# Percentile window applied before the grayscale mapping — the same 0.5–99.5
# stretch the live view uses, so a thumbnail looks like the frame it was taken
# from rather than like a black square with one hot pixel.
WINDOW_PERCENTILES = (0.5, 99.5)

# Longest thumbnail data-uri accepted from disk. A hand-edited file must not be
# able to hand every connected browser an arbitrarily large string.
MAX_THUMBNAIL_CHARS = 512 * 1024

MAX_NAME = 120

POSE_KEYS = ("x", "y", "z", "alpha", "beta")
PROVENANCES = ("human", "llm", "sam2")

__all__ = [
    "BookmarkStore",
    "MAX_BOOKMARKS",
    "STAGE_STALE_AFTER",
    "default_bookmarks_path",
    "thumbnail_data_uri",
]


def default_bookmarks_path() -> Path:
    """``~/.nimbus/companion/bookmarks.json``, or a temp-directory fallback.

    Same reasoning as :func:`nimbus.companion.tokens.kernel_token_path`: the
    home directory is the right place, and a locked-down login with no writable
    home must still get a running companion.
    """
    try:
        home = Path.home() / ".nimbus" / "companion"
        return home / DEFAULT_BOOKMARKS_FILE
    except Exception:  # noqa: BLE001 — no home at all; temp is good enough
        return Path(tempfile.gettempdir()) / f"nimbus-companion-{DEFAULT_BOOKMARKS_FILE}"


def _is_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def _name(value: Any, default: str) -> str:
    if not isinstance(value, str):
        return default
    value = value.strip()
    return value[:MAX_NAME] if value else default


def _provenance(value: Any) -> str:
    return value if value in PROVENANCES else "human"


def new_id() -> str:
    return f"bm_{secrets.token_hex(4)}"


def clean_record(raw: Any) -> Optional[dict[str, Any]]:
    """One stored record as it will be served, or ``None`` if unusable.

    Applied both to what a browser posts and to what comes off disk — the file
    is as much a foreign input as the wire is, and a record whose pose is not
    five finite numbers is a stage move waiting to fail.
    """
    if not isinstance(raw, dict):
        return None
    bookmark_id = raw.get("id")
    if not isinstance(bookmark_id, str) or not bookmark_id.strip():
        return None
    pose = {}
    for key in POSE_KEYS:
        value = raw.get(key)
        if not _is_number(value):
            return None
        pose[key] = float(value)
    created = raw.get("created")
    thumbnail = raw.get("thumbnail")
    if not isinstance(thumbnail, str) or len(thumbnail) > MAX_THUMBNAIL_CHARS:
        thumbnail = None
    return {
        "id": bookmark_id.strip()[:64],
        "name": _name(raw.get("name"), "bookmark"),
        "created": float(created) if _is_number(created) else time.time(),
        **pose,
        "provenance": _provenance(raw.get("provenance")),
        "thumbnail": thumbnail,
    }


class BookmarkStore:
    """The persisted ROI library for one companion process.

    Every mutating method returns the record it touched (or ``None`` for an
    unknown id) and leaves the file consistent on disk. Nothing here raises for
    an unwritable path: losing persistence is worth a log line, not a failed
    save the operator has no way to retry.
    """

    def __init__(self, path: Optional[str | Path] = None) -> None:
        self.path = Path(path) if path is not None else default_bookmarks_path()
        self.records: list[dict[str, Any]] = []
        self.load()

    # -- persistence -------------------------------------------------------

    def load(self) -> None:
        """Read the library, or start empty.

        Absent is the ordinary first run and says nothing. Anything else — bad
        JSON, the wrong shape, unreadable — is one warning and an empty list:
        the companion's job is the live view, and it must come up.
        """
        try:
            raw = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            self.records = []
            return
        except Exception as exc:  # noqa: BLE001
            log.warning("companion could not read %s (%s); starting with an "
                        "empty bookmark library", self.path, exc)
            self.records = []
            return
        try:
            payload = json.loads(raw)
        except ValueError as exc:
            log.warning("companion could not parse %s (%s); starting with an "
                        "empty bookmark library", self.path, exc)
            self.records = []
            return
        items = payload.get("bookmarks") if isinstance(payload, dict) else payload
        if not isinstance(items, list):
            log.warning("companion found no bookmark list in %s; starting with "
                        "an empty bookmark library", self.path)
            self.records = []
            return
        cleaned = [record for record in (clean_record(r) for r in items) if record]
        if len(cleaned) != len(items):
            log.warning("companion dropped %d unusable bookmark(s) from %s",
                        len(items) - len(cleaned), self.path)
        self.records = cleaned[:MAX_BOOKMARKS]

    def save(self) -> bool:
        """Write the library atomically. ``False`` if it could not be written.

        Temp file in the destination directory then ``os.replace``: a reader
        (this process next start, or a curious operator) sees either the old
        library or the new one, never a truncated one.
        """
        payload = json.dumps({"bookmarks": self.records}, indent=2)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(
                dir=str(self.path.parent), prefix=".bookmarks-", suffix=".tmp"
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    handle.write(payload)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp, self.path)
            except Exception:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise
        except Exception as exc:  # noqa: BLE001
            log.warning("companion could not write %s (%s); bookmarks are "
                        "live for this session only", self.path, exc)
            return False
        return True

    # -- queries -----------------------------------------------------------

    def list(self) -> list[dict[str, Any]]:
        """The library as it goes on the wire (a copy, newest last)."""
        return [dict(record) for record in self.records]

    def get(self, bookmark_id: Any) -> Optional[dict[str, Any]]:
        if not isinstance(bookmark_id, str):
            return None
        for record in self.records:
            if record["id"] == bookmark_id:
                return dict(record)
        return None

    @property
    def full(self) -> bool:
        return len(self.records) >= MAX_BOOKMARKS

    # -- mutations ---------------------------------------------------------

    def add(
        self,
        pose: dict[str, float],
        *,
        name: Any = None,
        provenance: Any = None,
        thumbnail: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        """Store one bookmark. ``None`` when the library is full."""
        if self.full:
            return None
        record = clean_record({
            "id": new_id(),
            "name": _name(name, f"bookmark {len(self.records) + 1}"),
            "created": time.time(),
            **{key: pose.get(key) for key in POSE_KEYS},
            "provenance": provenance,
            "thumbnail": thumbnail,
        })
        if record is None:
            return None
        self.records.append(record)
        self.save()
        return dict(record)

    def rename(self, bookmark_id: Any, name: Any) -> Optional[dict[str, Any]]:
        for record in self.records:
            if record["id"] == bookmark_id:
                record["name"] = _name(name, record["name"])
                self.save()
                return dict(record)
        return None

    def delete(self, bookmark_id: Any) -> Optional[dict[str, Any]]:
        for index, record in enumerate(self.records):
            if record["id"] == bookmark_id:
                self.records.pop(index)
                self.save()
                return dict(record)
        return None


# -- thumbnails ------------------------------------------------------------


def thumbnail_data_uri(
    header: dict[str, Any], payload: bytes, size: int = THUMBNAIL_PX
) -> Optional[str]:
    """A 128×128 PNG data-uri of one cached frame, or ``None``.

    Windowed at :data:`WINDOW_PERCENTILES` before the grayscale mapping, which
    is what makes a HAADF frame legible: the raw range is set by a handful of
    hot pixels and a linear map over it renders the sample as black.

    Never raises. A thumbnail is a nicety on a bookmark whose *pose* is the
    point, so any failure — an exotic dtype, a header that disagrees with its
    payload, no image library at all — costs the picture and nothing else.
    """
    try:
        import numpy as np

        dtype = np.dtype(str(header.get("dtype")))
        shape = header.get("shape")
        if not isinstance(shape, list) or len(shape) != 2:
            return None
        image = np.frombuffer(payload, dtype=dtype).reshape(int(shape[0]), int(shape[1]))
        grey = _window_to_uint8(image)
        return _png_data_uri(grey, int(size))
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:  # noqa: BLE001 — a missing thumbnail is not a failed save
        log.debug("companion could not render a bookmark thumbnail", exc_info=True)
        return None


def _window_to_uint8(image: Any) -> Any:
    """Percentile-windowed grayscale, as ``uint8``."""
    import numpy as np

    data = np.asarray(image, dtype=np.float64)
    finite = data[np.isfinite(data)]
    if finite.size == 0:
        return np.zeros(data.shape, dtype=np.uint8)
    lo, hi = (float(v) for v in np.percentile(finite, WINDOW_PERCENTILES))
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
        lo, hi = float(finite.min()), float(finite.max())
    if hi <= lo:
        # A constant frame: mid grey says "nothing here" more honestly than
        # black, which reads as a failed acquisition.
        return np.full(data.shape, 128, dtype=np.uint8)
    scaled = (np.nan_to_num(data, nan=lo, posinf=hi, neginf=lo) - lo) / (hi - lo)
    return (np.clip(scaled, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def _png_data_uri(grey: Any, size: int) -> Optional[str]:
    """Resize to ``size``×``size`` and encode as a PNG data-uri.

    Pillow first (it is the smaller dependency and ships with the companion
    extra's toolchain), OpenCV second — already a hard dependency of the
    processing side, so on a scope PC at least one of the two is always there.
    """
    import base64

    blob = _encode_pillow(grey, size)
    if blob is None:
        blob = _encode_cv2(grey, size)
    if not blob:
        return None
    return "data:image/png;base64," + base64.b64encode(blob).decode("ascii")


def _encode_pillow(grey: Any, size: int) -> Optional[bytes]:
    try:
        import io

        from PIL import Image
    except Exception:  # noqa: BLE001 — Pillow is optional
        return None
    try:
        # BOX averages every source pixel a target pixel covers, which is what
        # a downscale wants: bilinear would sample a noisy HAADF frame and
        # return speckle where there is structure.
        image = Image.fromarray(grey, mode="L").resize(
            (size, size), Image.Resampling.BOX
        )
        buffer = io.BytesIO()
        image.save(buffer, format="PNG", optimize=True)
        return buffer.getvalue()
    except Exception:  # noqa: BLE001
        return None


def _encode_cv2(grey: Any, size: int) -> Optional[bytes]:
    try:
        import cv2
    except Exception:  # noqa: BLE001
        return None
    try:
        # INTER_AREA is the right kernel for downscaling: it averages the
        # source pixels a target pixel covers instead of sampling one of them,
        # so a thumbnail of a noisy HAADF frame shows structure, not speckle.
        small = cv2.resize(grey, (size, size), interpolation=cv2.INTER_AREA)
        ok, buffer = cv2.imencode(".png", small)
        return bytes(buffer) if ok else None
    except Exception:  # noqa: BLE001
        return None
