"""A 4D-STEM datacube in the working store, filled one diffraction pattern at a time.

The sink's ``append`` writes whole arrays, which is right for a frame or a
spectrum and impossible for a scan whose patterns arrive one by one over
minutes or hours and whose total can exceed memory. So a point-by-point scan
writes:

- one ordinary event (``sink.append``) carrying the snapshot and the HAADF
  survey the scan was planned on;
- inside that event, ``diffraction_4d`` (``NXimage``) with ``image_4d``
  (``NXdata``): ``real`` pre-allocated as ``(scan_rows, scan_cols,
  det_rows, det_cols)``, chunked one pattern per scan point (the store's rule
  for 4-D, so each write is one chunk and packaging streams);
- ``points_done``, a boolean map beside it, set *after* each pattern is
  written. A run that dies at point 700 has 700 patterns and a map that says
  so; a resumed run reopens the cube and skips them.

Axes follow NXimage: ``axis_m`` and ``axis_k`` are the scan rows and columns
in metres (beam position at the planned grid, before drift correction);
``axis_j`` and ``axis_i`` are detector pixel indices -- no reciprocal axis,
because JEOL stores no calibration and one derived from a nominal camera
length would be plausible and wrong.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .sink import EVENTS_PARENT, ZarrSink, event_group_name
from .tree import Group, collection, nxdata
from .zarr_store import _chunks_for, _write_group

CUBE_GROUP = "diffraction_4d"


class DatacubeWriter:
    def __init__(self, event: Any, real: Any, done: Any):
        self._event = event
        self._real = real
        self._done = done

    # --- creation --------------------------------------------------------------

    @classmethod
    def create(cls, sink: ZarrSink, step_index: int, snapshot: dict[str, Any], *,
               scan_axes_m: tuple[np.ndarray, np.ndarray], frame_shape: tuple[int, int],
               dtype: str = "uint16", survey: Any = None,
               detector_scale_inv_nm: float | None = None) -> DatacubeWriter:
        """An empty cube in the store.

        ``detector_scale_inv_nm`` is the first pattern's ``pixel_to_inv_nm``:
        with it the detector axes are spatial frequencies (``index × scale``,
        1/nm, origin at pixel 0 -- the same convention as a 2-D pattern in
        ``nxem.build._image_2d``; the direct beam's pixel is archived beside
        them as ``bright_field_disc_px``). Without it they stay pixel indices,
        never a scale derived from the nominal camera length.
        """
        if not isinstance(sink, ZarrSink):
            raise TypeError(
                "a 4D-STEM datacube is written into the Zarr working store, pattern "
                f"by pattern; {type(sink).__name__} cannot hold one."
            )
        payload: dict[str, Any] = {"metadata": snapshot}
        if survey is not None:
            payload["haadf"] = survey
        sink.append(step_index, payload)
        event = sink._root[f"{EVENTS_PARENT}/{event_group_name(step_index)}"]

        rows_m, cols_m = (np.asarray(a, dtype=float) for a in scan_axes_m)
        det_rows, det_cols = (int(v) for v in frame_shape)
        shape = (len(rows_m), len(cols_m), det_rows, det_cols)

        image = Group(nx_class="NXimage")
        # The signal is created below, directly in the store and empty: nxdata
        # skips a None signal but still writes signal/axes attributes.
        if detector_scale_inv_nm:
            q = float(detector_scale_inv_nm)
            det_axes = {"axis_j": np.arange(det_rows, dtype=float) * q,
                        "axis_i": np.arange(det_cols, dtype=float) * q}
            det_units = {"axis_j": "1/nm", "axis_i": "1/nm"}
            det_names = {"axis_j": "row spatial frequency (origin at pixel 0)",
                         "axis_i": "column spatial frequency (origin at pixel 0)"}
        else:
            det_axes = {"axis_j": np.arange(det_rows), "axis_i": np.arange(det_cols)}
            det_units = {}
            det_names = {"axis_j": "detector row (pixel index; no reciprocal calibration)",
                         "axis_i": "detector column (pixel index; no reciprocal calibration)"}
        image.children["image_4d"] = nxdata(
            "real", None,
            {"axis_m": rows_m, "axis_k": cols_m, **det_axes},
            axis_units={"axis_m": "m", "axis_k": "m", **det_units},
            long_names={
                "real": "diffracted intensity",
                "axis_m": "scan position along rows",
                "axis_k": "scan position along columns",
                **det_names,
            },
        )
        cube_group = event.require_group(CUBE_GROUP)
        _write_group(cube_group, image)
        nxd = cube_group["image_4d"]
        real = nxd.create_array("real", shape=shape, chunks=_chunks_for(shape),
                                dtype=dtype, fill_value=0)
        # No units attribute: NXimage declares ``real`` NX_UNITLESS, and the
        # validator rejects "counts" there (checked 2026-11-11).
        real.attrs["long_name"] = "diffracted intensity"

        acquisition = cube_group.require_group("acquisition")
        acquisition.attrs["NX_class"] = "NXcollection"
        done = acquisition.create_array("points_done", shape=shape[:2],
                                        chunks=shape[:2], dtype="bool", fill_value=False)
        return cls(event, real, done)

    @classmethod
    def reopen(cls, sink: ZarrSink, step_index: int) -> DatacubeWriter:
        """The cube of an interrupted run, to resume it."""
        event = sink._root[f"{EVENTS_PARENT}/{event_group_name(step_index)}"]
        cube = event[CUBE_GROUP]
        return cls(event, cube["image_4d/real"], cube["acquisition/points_done"])

    # --- filling ------------------------------------------------------------------

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self._real.shape)

    def write(self, row: int, col: int, frame: np.ndarray) -> None:
        """One pattern; the done flag is set only after the pattern is stored."""
        frame = np.asarray(frame)
        if frame.shape != self.shape[2:]:
            raise ValueError(f"pattern {frame.shape} does not fit the cube {self.shape[2:]}")
        self._real[row, col] = frame.astype(self._real.dtype, copy=False)
        self._done[row, col] = True

    def done_mask(self) -> np.ndarray:
        return np.asarray(self._done[...], dtype=bool)

    def add_metadata(self, **fields: Any) -> None:
        """Per-run arrays and values (positions, drift, timing) into ``acquisition``.

        Rewritten in place: a resumed scan saves the same names again.
        """
        target = self._event[CUBE_GROUP].require_group("acquisition")
        for name in fields:
            if name in target:
                del target[name]
            target.attrs.pop(f"_field_{name}", None)
        group = Group(nx_class="NXcollection")
        coll = collection(**fields)
        group.children.update(coll.children)
        _write_group(target, group)

    def read_metadata(self, name: str) -> Any:
        """A value stored by ``add_metadata``, or None (for a resumed scan)."""
        target = self._event[CUBE_GROUP]["acquisition"]
        if name in target:
            return np.asarray(target[name][...])
        return target.attrs.get(f"_field_{name}")

    def read_axis(self, name: str) -> np.ndarray:
        return np.asarray(self._event[CUBE_GROUP]["image_4d"][name][...])
