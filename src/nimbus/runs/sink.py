"""Where a run's data goes, and the seam that lets that change.

Today every experiment writes archives inline: a ``.zip`` per tilt index, a
``.zip`` per particle, one archive per point-EDS or map acquisition. The
*timing* of those writes is already right — the per-step seam is in the correct
place — but the format is not appendable, there is no shared identity across
steps, and nothing can follow a run without polling a directory for new files.

This module introduces the seam without changing any of that behaviour. A
``Sink`` receives ``open(run_id, snapshot)``, then ``append(step_index,
payload)`` per acquisition, then ``close()``. The default preserves existing
output exactly; Phase 2B adds a Zarr implementation behind the same three
methods.

**A run acquires an identity here**, which is the other reason this lands
before the writer: ``run_id`` is what makes per-step records belong to each
other, and what run-scoped logging attaches to.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Protocol, runtime_checkable


def new_run_id(prefix: str = "run") -> str:
    """A sortable, unique run identifier.

    Time-ordered on purpose: run identifiers end up in filenames and log lines,
    and a lexical sort that matches chronological order is worth more than a
    shorter string. The random suffix covers two runs started in the same
    second.
    """
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    return f"{prefix}-{stamp}-{uuid.uuid4().hex[:6]}"


@runtime_checkable
class Sink(Protocol):
    """Receives one run's acquisitions.

    Three methods, in order: ``open`` once, ``append`` per acquisition,
    ``close`` once — and ``close`` is guaranteed by the experiment's teardown
    even when the run raises, because a store left open is a store that may be
    truncated.

    ``payload`` is a plain dict of arrays and metadata rather than a typed
    object, so a sink never needs to know which modality it is receiving.
    """

    def open(self, run_id: str, snapshot: dict[str, Any]) -> None: ...

    def append(self, step_index: int, payload: dict[str, Any]) -> None: ...

    def close(self) -> None: ...


class MemorySink:
    """Keeps everything in memory. The default, and the test double.

    Deliberately the default so that adding ``sink=`` to the experiments
    changes no existing behaviour: callers who pass nothing get this, it writes
    nothing, and the inline archive writes carry on exactly as before.
    """

    def __init__(self) -> None:
        self.run_id: str | None = None
        self.snapshot: dict[str, Any] | None = None
        self.steps: list[tuple[int, dict[str, Any]]] = []
        self.closed = False

    def open(self, run_id: str, snapshot: dict[str, Any]) -> None:
        self.run_id = run_id
        self.snapshot = snapshot
        self.closed = False

    def append(self, step_index: int, payload: dict[str, Any]) -> None:
        if self.closed:
            raise RuntimeError("append() after close() — the run is finished")
        self.steps.append((step_index, payload))

    def close(self) -> None:
        self.closed = True


class QuantemSink:
    """Writes one quantem ``.zip`` per step, exactly as the experiments do now.

    Exists so the current output survives the seam unchanged: the same files,
    the same names, the same contents. It is the bridge that lets Phase 2B
    introduce a Zarr sink without a flag day, and the reference for what
    "unchanged behaviour" means when comparing.

    ``quantem`` is an optional extra, so the import is deferred to ``open()``
    rather than module import — a caller who never uses this sink never needs
    the dependency.
    """

    def __init__(self, save_dir: str, basename: str = "step"):
        self.save_dir = save_dir
        self.basename = basename
        self.run_id: str | None = None
        self.snapshot: dict[str, Any] | None = None
        self.written: list[str] = []
        self.closed = False

    def open(self, run_id: str, snapshot: dict[str, Any]) -> None:
        from pathlib import Path

        Path(self.save_dir).mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.snapshot = snapshot
        self.closed = False

    def append(self, step_index: int, payload: dict[str, Any]) -> None:
        from pathlib import Path

        from ..datasave.save import save_quantem

        if self.closed:
            raise RuntimeError("append() after close() — the run is finished")

        name = payload.pop("_filename", None) or f"{self.basename}_{step_index:04d}"
        path = str(Path(self.save_dir) / f"{name}.zip")
        save_quantem(path, mode="o", **_quantem_kwargs(payload))
        self.written.append(path)

    def close(self) -> None:
        self.closed = True


def _quantem_kwargs(payload: dict[str, Any]) -> dict[str, Any]:
    """Typed acquisition objects -> ``save_quantem``'s flat signature.

    The one place the impedance mismatch lives. Payloads carry self-describing
    objects (``HAADFFrame`` knows its own pixel size); ``save_quantem`` predates
    them and takes arrays plus loose calibration scalars. Unpacking here rather
    than at each call site means four experiments no longer destructure their
    own frames — and, more importantly, that adding a modality changes one
    function instead of every sink.

    Unrecognised keys pass through untouched, so ``metadata`` and any future
    ``save_quantem`` argument keep working without a change here.
    """
    mapping = {
        "haadf": (("haadf_image", "image"), ("pixel_to_m", "pixel_size_m")),
        "eds": (("eds_spectrum", "counts"), ("dispersion_ev", "dispersion_ev")),
        "diffraction": (("ed_image", "image"), ("pixel_to_inv_nm", "pixel_to_inv_nm")),
        "eds_map": (("eds_cube", "cube"), ("eds_cube_dispersion_ev", "dispersion_ev")),
    }

    out: dict[str, Any] = {}
    for key, value in payload.items():
        if key == "point":
            continue
        spec = mapping.get(key)
        if spec is None:
            out[key] = value
            continue
        if value is None:
            continue
        for kwarg, attribute in spec:
            out[kwarg] = getattr(value, attribute)

    # An EDSMap carries its own survey frame, and save_quantem wants that
    # calibration as separate arguments. Taken from the map's own frame rather
    # than a sibling payload key, so the cube and its scale cannot disagree.
    eds_map = payload.get("eds_map")
    haadf = getattr(eds_map, "haadf", None) if eds_map is not None else None
    if haadf is not None:
        out.setdefault("eds_cube_pixel_to_m", haadf.pixel_size_m)
        out.setdefault("haadf_image", haadf.image)
        out.setdefault("pixel_to_m", haadf.pixel_size_m)

    return out
