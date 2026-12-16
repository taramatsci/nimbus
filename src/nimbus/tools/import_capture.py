"""Turn an on-scope capture into a real NXem archive, off the instrument.

The JEOL PC cannot have nimbus installed. That is an ordinary situation — a
microscope PC is often offline, locked down, or not yours to change — and it
would otherwise mean no acquisition ever passes through this package on that
instrument.

The way round it is to split the run across two machines. On the microscope,
``tests/test_instrument_discovery.py::test_98_capture_for_offline_archiving``
records **exactly what the nimbus JEOL server would have replied** — same field
names, same vendor units — and saves the frame beside it. Here, those replies
are replayed through ``InProcessTransport`` into the real ``F200Microscope``.

Everything downstream of the socket is then the production path, unmodified:

    F200Microscope.get_instrument_state()   # real vendor-unit conversion
    F200Microscope.acquire_haadf()          # real frame construction, real rot90
    acquisition_metadata()                  # real snapshot, real null accounting
    ZarrSink.open/append/close()            # real working store
    package()                               # real .nxs

So the frame is real, the metadata is real, and the ``.nxs`` is a real JEOL
archive. The only thing simulated is the transport, and it is replaying
recorded traffic rather than inventing any.

**What this does not prove.** The wire itself — JSON and array frames over ZMQ — is not
exercised, and neither is the server's PyJEM code, since its replies were
recorded by hand rather than produced by it. What it does prove is that the
client conversions, the snapshot, the sink contract and the NXem writer all
handle real instrument values, which is the part that has never once run
against anything but hand-written fakes.

Usage::

    nimbus import-capture nimbus_onscope_capture.json \\
        --sample-id fkf-au-20260816-01 --out-dir ./first_jeol_run
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..metadata.snapshot import acquisition_metadata, null_report
from ..microscopes.jeol import F200Microscope
from ..microscopes.jeol.arm200f import ARM200FMicroscope
from ..microscopes.transport import InProcessTransport
from ..nxem.sink import ZarrSink

#: Declared model -> client class. Matches the server's ``--model`` choices.
CLIENTS = {"f200": F200Microscope, "arm200f": ARM200FMicroscope}


class CaptureError(RuntimeError):
    """The capture cannot be imported, and why."""


def load_capture(path: str | Path) -> tuple[dict[str, Any], np.ndarray | None]:
    """Read a capture and its frame.

    The array lives in a ``.npy`` beside the JSON rather than inside it. JSON
    would mean base64, roughly a third larger, unreadable by eye and unopenable
    by anything but this script — and the frame is the one part of a capture
    someone will want to look at directly on the day.
    """
    capture_path = Path(path)
    if not capture_path.exists():
        raise CaptureError(f"no capture at {capture_path}")

    capture = json.loads(capture_path.read_text(encoding="utf-8"))

    haadf = capture.get("haadf")
    if not haadf:
        # Not fatal. A capture whose acquisition failed still carries the full
        # instrument state, and archiving that is worth doing — it is the
        # metadata half of the run, and it is what says why the frame is
        # missing.
        return capture, None

    array_path = capture_path.parent / haadf.get("array_file", "capture_haadf.npy")
    if not array_path.exists():
        raise CaptureError(
            f"the capture references {array_path.name} but it is not beside "
            f"the JSON at {capture_path.parent}. Both files have to travel "
            "together off the microscope PC."
        )

    image = np.load(array_path)
    expected = tuple(haadf.get("shape") or ())
    if expected and tuple(image.shape) != expected:
        raise CaptureError(
            f"{array_path.name} has shape {image.shape}, but the capture "
            f"records {expected}. Refusing rather than reshaping: a frame that "
            "does not match its own record has an unknown orientation, and "
            "orientation is what this session set out to measure."
        )
    return capture, image


def replay_transport(capture: dict[str, Any], image: np.ndarray | None):
    """An ``InProcessTransport`` that answers with the recorded replies.

    The client cannot tell this from a socket to a live server, which is the
    point: it runs its ordinary code path.
    """
    haadf = capture.get("haadf") or {}
    pixel_size_m = haadf.get("pixel_size_m")

    def acquire_haadf(message: dict[str, Any]) -> tuple[np.ndarray, float]:
        if image is None:
            raise CaptureError("this capture holds no frame to acquire")
        if pixel_size_m is None:
            raise CaptureError(
                "the capture has a frame but no pixel size, so the archive "
                "would carry an image with no scale. Check 6 in the on-scope "
                "report says why PixelsPerMeter was unavailable."
            )
        return image, float(pixel_size_m)

    handlers = {
        "identify": lambda message: capture.get("identify") or {},
        "get_instrument_state": lambda message: capture.get("get_instrument_state")
        or {},
        "acquire_haadf": acquire_haadf,
        # Absent screen position replies ``None``, which the client maps to
        # ScreenPosition.UNKNOWN. That is the honest answer for something the
        # capture did not record — unlike defaulting to DOWN, which would put a
        # statement into the archive that nobody made.
        "get_screen_position": lambda message: capture.get("screen_position"),
    }

    stage = capture.get("stage")
    if stage is not None:
        handlers["get_stage_pos"] = lambda message: list(stage)

    class _Replay(InProcessTransport):
        """Refuses unrecorded routes by name, rather than raising ``KeyError``.

        A capture covers the routes the on-scope check thought to record. When
        the client asks for one it did not, the useful thing to say is *which*,
        because the fix is a line in that check — and the person reading this
        message may be standing at the instrument with the session still open.
        """

        def send(self, message: dict[str, Any]) -> dict[str, Any]:
            kind = message.get("type")
            if kind not in handlers:
                raise CaptureError(
                    f"the client asked for {kind!r} but the capture does not "
                    f"record it. Recorded: {sorted(handlers)}. Add it to "
                    "test_98_capture_for_offline_archiving on the microscope "
                    "PC — replying with a plausible value here would put an "
                    "unmeasured number into the archive."
                )
            return super().send(message)

    return _Replay(handlers)


def import_capture(
    capture_path: str | Path,
    *,
    sample_id: str,
    out_dir: str | Path,
    sample_source: Any = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Replay a capture into a Zarr store and an ``.nxs``.

    Returns the paths written plus the snapshot's null report, which is the
    honest account of what the instrument could not tell us.
    """
    capture, image = load_capture(capture_path)

    identify = capture.get("identify") or {}
    model = str(identify.get("model") or "f200")
    if model not in CLIENTS:
        raise CaptureError(
            f"capture declares model {model!r}; known clients: {sorted(CLIENTS)}"
        )

    microscope = CLIENTS[model](replay_transport(capture, image))

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    store_dir = out / "store.zarr"
    nxs_path = out / "acquisition.nxs"

    haadf = capture.get("haadf") or {}
    parameters = {
        "source": "on-scope capture replay",
        "captured_at": capture.get("captured_at"),
        "shape": haadf.get("shape"),
        "detector": haadf.get("detector"),
    }

    # vendor="jeol" matters: it selects the conventions block written into the
    # archive, and a JEOL run labelled tfs would describe the wrong sign
    # conventions for every direction field in it.
    metadata = acquisition_metadata(
        microscope,
        sample_id=sample_id,
        sample_source=sample_source,
        parameters=parameters,
        vendor="jeol",
    )

    sink = ZarrSink(store_dir)
    sink.open(run_id or f"capture-{capture.get('captured_at', 'unknown')}", metadata)
    try:
        payload: dict[str, Any] = {"metadata": metadata}
        if image is not None:
            payload["haadf"] = microscope.acquire_haadf(
                dwell=0.0, shape=tuple(haadf.get("shape") or image.shape)
            )
        sink.append(0, payload)
    finally:
        sink.close()

    from ..nxem.package import package

    package(store_dir, nxs_path)

    return {
        "store": store_dir,
        "nxs": nxs_path,
        "snapshot": metadata,
        "nulls": null_report(metadata),
        "had_frame": image is not None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Replay an on-scope capture into a real NXem archive."
    )
    parser.add_argument("capture", help="path to nimbus_onscope_capture.json")
    parser.add_argument(
        "--sample-id",
        required=True,
        help="the sample this acquisition belongs to; validated, not invented",
    )
    parser.add_argument("--out-dir", default="capture_import")
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args(argv)

    try:
        result = import_capture(
            args.capture,
            sample_id=args.sample_id,
            out_dir=args.out_dir,
            run_id=args.run_id,
        )
    except CaptureError as exc:
        print(f"cannot import this capture: {exc}")
        return 1

    print(f"store : {result['store']}")
    print(f"nxs   : {result['nxs']}")
    if not result["had_frame"]:
        print("NOTE  : no frame in this capture — metadata only")
    print()
    print(result["nulls"])
    print()
    print("Validate with:  pynx validate", result["nxs"])
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
