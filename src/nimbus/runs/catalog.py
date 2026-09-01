"""Reading the data root back: what runs exist, and what is inside one."""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from .storage import (
    ARCHIVE_NAME,
    MANIFEST_NAME,
    STORE_NAME,
    resolve_data_root,
)

EVENTS_GROUP = "entry/measurement"
EVENT_PREFIX = "event_"

MODALITIES = {
    "image": ("image_2d", "real"),
    "diffraction": ("image_2d", "real"),
    "spectrum": ("spectrum_0d", "intensity"),
    "spectrum_image": ("spectrum_2d", "intensity"),
}

POINT_GROUP = "nimbus_point"
FIELD_PREFIX = "_field_"

#: A quick-look image is a screen-sized PNG. Anything larger is not one, and
#: reading it into the response would hand a browser whatever else is sitting
#: in the run directory under that name.
MAX_PREVIEW_BYTES = 16 * 1024 * 1024

#: Most spectra one request will serve when no point is named.
MAX_SPECTRA = 32


class RunNotFound(LookupError):
    pass


class RunUnreadable(RuntimeError):
    pass


class TooMany(ValueError):
    pass


@dataclass(slots=True)
class _RootCache:
    root_mtime: Optional[int] = None
    samples: list[str] = field(default_factory=list)
    sample_mtime: dict[str, int] = field(default_factory=dict)
    runs: dict[str, list[str]] = field(default_factory=dict)
    entries: dict[tuple[str, str], tuple[tuple, dict[str, Any]]] = field(
        default_factory=dict
    )
    skipped: dict[tuple[str, str], tuple[tuple, dict[str, Any]]] = field(
        default_factory=dict
    )


_CACHE: dict[Path, _RootCache] = {}
_LOCK = threading.Lock()


def clear_cache(root: str | Path | None = None) -> None:
    with _LOCK:
        if root is None:
            _CACHE.clear()
            return
        _CACHE.pop(Path(root).expanduser(), None)


def _mtime(path: Path) -> Optional[int]:
    try:
        return os.stat(path).st_mtime_ns
    except OSError:
        return None


def _subdirectories(path: Path) -> list[str]:
    try:
        with os.scandir(path) as entries:
            return sorted(
                entry.name
                for entry in entries
                if not entry.name.startswith(".") and entry.is_dir()
            )
    except OSError:
        return []


def _run_key(run_dir: Path) -> tuple:
    manifest = run_dir / MANIFEST_NAME
    try:
        stat = os.stat(manifest)
    except OSError:
        return (_mtime(run_dir), None, None)
    return (_mtime(run_dir), stat.st_mtime_ns, stat.st_size)


def _entry_for(root: Path, sample_id: str, run_id: str) -> tuple[
    Optional[dict[str, Any]], Optional[dict[str, Any]]
]:
    run_dir = root / sample_id / run_id
    manifest_path = run_dir / MANIFEST_NAME
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, {
            "sample_id": sample_id,
            "run_id": run_id,
            "path": str(run_dir),
            "reason": (
                f"no {MANIFEST_NAME} — the run is still going, or it died "
                "before one could be written"
            ),
        }
    except (OSError, ValueError) as exc:
        return None, {
            "sample_id": sample_id,
            "run_id": run_id,
            "path": str(run_dir),
            "reason": f"{MANIFEST_NAME} is unreadable: {type(exc).__name__}: {exc}",
        }
    if not isinstance(manifest, dict):
        return None, {
            "sample_id": sample_id,
            "run_id": run_id,
            "path": str(run_dir),
            "reason": f"{MANIFEST_NAME} does not hold an object",
        }

    files = manifest.get("files") if isinstance(manifest.get("files"), dict) else {}
    preview_name = files.get("preview")
    preview = (
        preview_name
        if isinstance(preview_name, str) and (run_dir / preview_name).exists()
        else None
    )
    entry = {
        "run_id": run_id,
        "sample_id": sample_id,
        "experiment": manifest.get("experiment"),
        "started_utc": manifest.get("started_utc"),
        "complete": bool(manifest.get("complete")),
        "note": manifest.get("note"),
        "vendor": manifest.get("vendor"),
        "instrument_model": manifest.get("instrument_model"),
        "files": {
            "store": (run_dir / STORE_NAME).exists(),
            "archive": (run_dir / ARCHIVE_NAME).exists(),
            "preview": preview,
        },
        "path": str(run_dir),
    }
    return entry, None


# Invalidation is layered root -> sample -> run so a repeat listing over cold
# storage costs two stats per run and re-reads no JSON: a new run bumps its
# sample dir's mtime, a rewritten manifest bumps its own. The one blind spot:
# a manifest rewritten in place within the same mtime tick AND the same byte
# length is invisible until refresh=true — accepted, since every writer we
# have changes the length when it changes the content.
def _refresh(root: Path, cache: _RootCache) -> None:
    root_mtime = _mtime(root)
    if root_mtime is None:
        cache.root_mtime = None
        cache.samples = []
        cache.sample_mtime.clear()
        cache.runs.clear()
        cache.entries.clear()
        cache.skipped.clear()
        return

    if root_mtime != cache.root_mtime:
        cache.samples = _subdirectories(root)
        cache.root_mtime = root_mtime
        live = set(cache.samples)
        for stale in [s for s in cache.sample_mtime if s not in live]:
            cache.sample_mtime.pop(stale, None)
            cache.runs.pop(stale, None)
        for key in [k for k in list(cache.entries) if k[0] not in live]:
            cache.entries.pop(key, None)
        for key in [k for k in list(cache.skipped) if k[0] not in live]:
            cache.skipped.pop(key, None)

    for sample_id in cache.samples:
        sample_dir = root / sample_id
        sample_mtime = _mtime(sample_dir)
        if sample_mtime != cache.sample_mtime.get(sample_id):
            cache.runs[sample_id] = _subdirectories(sample_dir)
            cache.sample_mtime[sample_id] = sample_mtime
            live = set(cache.runs[sample_id])
            for key in [
                k for k in list(cache.entries)
                if k[0] == sample_id and k[1] not in live
            ]:
                cache.entries.pop(key, None)
            for key in [
                k for k in list(cache.skipped)
                if k[0] == sample_id and k[1] not in live
            ]:
                cache.skipped.pop(key, None)

        for run_id in cache.runs.get(sample_id, []):
            key = (sample_id, run_id)
            stamp = _run_key(root / sample_id / run_id)
            cached = cache.entries.get(key) or cache.skipped.get(key)
            if cached is not None and cached[0] == stamp:
                continue
            cache.entries.pop(key, None)
            cache.skipped.pop(key, None)
            entry, skipped = _entry_for(root, sample_id, run_id)
            if entry is not None:
                cache.entries[key] = (stamp, entry)
            else:
                cache.skipped[key] = (stamp, skipped or {})


def list_runs(
    *,
    root: str | Path | None = None,
    sample_id: str | None = None,
    limit: int | None = None,
    refresh: bool = False,
) -> dict[str, Any]:
    resolved = resolve_data_root(root)
    with _LOCK:
        if refresh:
            _CACHE.pop(resolved, None)
        cache = _CACHE.setdefault(resolved, _RootCache())
        _refresh(resolved, cache)
        runs = [
            dict(entry)
            for key, (_, entry) in cache.entries.items()
            if sample_id is None or key[0] == sample_id
        ]
        skipped = [
            dict(note)
            for key, (_, note) in cache.skipped.items()
            if sample_id is None or key[0] == sample_id
        ]
    runs.sort(key=lambda entry: (entry["sample_id"], entry["run_id"]))
    runs.sort(key=lambda entry: entry["run_id"], reverse=True)
    skipped.sort(key=lambda note: note.get("run_id", ""), reverse=True)
    total = len(runs)
    if limit is not None and limit > 0:
        runs = runs[:limit]
    return {
        "root": str(resolved),
        "total": total,
        "runs": runs,
        "skipped": skipped,
    }


def find_run(
    run_id: str,
    *,
    root: str | Path | None = None,
    refresh: bool = False,
) -> dict[str, Any]:
    listing = list_runs(root=root, refresh=refresh)
    for entry in listing["runs"]:
        if entry["run_id"] == run_id:
            return entry
    if not refresh:
        return find_run(run_id, root=root, refresh=True)
    for note in listing["skipped"]:
        if note.get("run_id") == run_id:
            raise RunNotFound(
                f"run {run_id!r} is on disk but not listable: {note.get('reason')}"
            )
    raise RunNotFound(
        f"no run {run_id!r} under {listing['root']} — it may be on another "
        "workstation, or its data root may not be the one this companion reads"
    )


def read_preview(
    run_id: str,
    *,
    root: str | Path | None = None,
    max_bytes: int = MAX_PREVIEW_BYTES,
) -> tuple[str, bytes]:
    entry = find_run(run_id, root=root)
    name = entry["files"]["preview"]
    if not name:
        raise RunNotFound(
            f"run {run_id!r} has no preview image — previews are written at the "
            "end of a run and a run that died early may have none"
        )
    path = Path(entry["path"]) / name
    try:
        with open(path, "rb") as handle:
            blob = handle.read(max_bytes + 1)
    except OSError as exc:
        raise RunUnreadable(
            f"{path} could not be read: {type(exc).__name__}: {exc}"
        ) from exc
    if len(blob) > max_bytes:
        raise RunUnreadable(
            f"{path} is larger than {max_bytes} bytes, which a quick-look image "
            "is not — the name in the manifest is pointing at something else"
        )
    return name, blob


# --- what the store holds -------------------------------------------------


def _open_store(entry: dict[str, Any]) -> Any:
    store = Path(entry["path"]) / STORE_NAME
    if not store.exists():
        raise RunUnreadable(
            f"run {entry['run_id']!r} has no {STORE_NAME}; only its manifest "
            "and whatever else survives in the run directory"
        )
    try:
        import zarr
    except ImportError as exc:  # pragma: no cover - zarr is a core dependency
        raise RunUnreadable(f"the working store needs zarr: {exc}") from exc
    try:
        return zarr.open_group(str(store), mode="r")
    except Exception as exc:  # noqa: BLE001
        raise RunUnreadable(
            f"{store} could not be opened: {type(exc).__name__}: {exc}"
        ) from exc


def _get(group: Any, path: str) -> Any:
    node: Any = group
    for part in path.split("/"):
        try:
            node = node[part]
        except (IndexError, KeyError, TypeError):
            return None
    return node


def _fields(group: Any) -> dict[str, Any]:
    return {
        key[len(FIELD_PREFIX):]: value
        for key, value in dict(group.attrs).items()
        if key.startswith(FIELD_PREFIX) and "@" not in key
    }


def _event_names(root: Any) -> list[str]:
    parent = _get(root, EVENTS_GROUP)
    if parent is None:
        return []
    try:
        return sorted(
            name for name in parent.group_keys() if name.startswith(EVENT_PREFIX)
        )
    except Exception:  # noqa: BLE001
        return []


def _axis_summary(data: Any, name: str) -> dict[str, Any]:
    axis = _get(data, name)
    if axis is None:
        return {}
    units = dict(axis.attrs).get("units")
    summary: dict[str, Any] = {"units": units, "length": int(axis.shape[0])}
    if axis.shape[0] >= 2:
        values = axis[:2]
        summary["start"] = float(values[0])
        summary["step"] = float(values[1] - values[0])
    elif axis.shape[0] == 1:
        summary["start"] = float(axis[0])
        summary["step"] = None
    return summary


def _modality_summary(event: Any, name: str) -> Optional[dict[str, Any]]:
    group = _get(event, name)
    if group is None:
        return None
    data_name, signal_name = MODALITIES[name]
    signal = _get(group, f"{data_name}/{signal_name}")
    if signal is None:
        return None
    summary: dict[str, Any] = {"shape": [int(n) for n in signal.shape]}
    data = _get(group, data_name)
    for axis in ("axis_j", "axis_i", "axis_energy"):
        info = _axis_summary(data, axis)
        if info:
            summary[axis] = info
    return summary


def _elements_of(root: Any) -> list[str]:
    for path in ("entry/roi1/eds/indexing", "entry/sample"):
        group = _get(root, path)
        if group is None:
            continue
        value = _fields(group).get("atom_types")
        if isinstance(value, str):
            return [part.strip() for part in value.split(",") if part.strip()]
        if isinstance(value, (list, tuple)):
            return [str(part).strip() for part in value if str(part).strip()]
    return []


def run_contents(entry: dict[str, Any]) -> dict[str, Any]:
    root = _open_store(entry)
    attrs = dict(root.attrs)
    events: list[dict[str, Any]] = []
    totals = {"frames": 0, "spectra": 0, "maps": 0, "diffraction": 0, "points": 0}
    parent = _get(root, EVENTS_GROUP)
    for index, name in enumerate(_event_names(root)):
        group = parent[name]
        record: dict[str, Any] = {"index": index, "name": name}
        for modality, counter in (
            ("image", "frames"),
            ("spectrum", "spectra"),
            ("spectrum_image", "maps"),
            ("diffraction", "diffraction"),
        ):
            summary = _modality_summary(group, modality)
            if summary is not None:
                record[modality] = summary
                totals[counter] += 1
        point = _get(group, POINT_GROUP)
        if point is not None:
            record["point"] = _fields(point)
            totals["points"] += 1
        started = _fields(group).get("start_time")
        if started is not None:
            record["start_time"] = started
        events.append(record)
    return {
        "steps": attrs.get("steps", len(events)),
        "complete": bool(attrs.get("complete", entry["complete"])),
        "store_run_id": attrs.get("run_id"),
        "elements": _elements_of(root),
        "totals": totals,
        "events": events,
    }


def run_detail(
    run_id: str, *, root: str | Path | None = None
) -> dict[str, Any]:
    entry = find_run(run_id, root=root)
    detail: dict[str, Any] = {"run": entry, "contents": None, "unreadable": None}
    manifest_path = Path(entry["path"]) / MANIFEST_NAME
    try:
        detail["manifest"] = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        detail["manifest"] = None
    try:
        detail["contents"] = run_contents(entry)
    except RunUnreadable as exc:
        detail["unreadable"] = str(exc)
    return detail


# --- the spectra -----------------------------------------------------------


def _point_index(event: Any) -> Optional[int]:
    # ``is not None`` rather than a truth test: a zarr group holding only
    # attributes has no members, and so is falsy.
    group = _get(event, POINT_GROUP)
    if group is None:
        return None
    value = _fields(group).get("point_index")
    return None if value is None else int(value)


def read_spectra(
    run_id: str,
    *,
    root: str | Path | None = None,
    event: int | None = None,
    point: int | None = None,
    limit: int = MAX_SPECTRA,
) -> dict[str, Any]:
    import numpy as np

    entry = find_run(run_id, root=root)
    store = _open_store(entry)
    parent = _get(store, EVENTS_GROUP)
    candidates: list[tuple[int, str]] = [
        (index, name)
        for index, name in enumerate(_event_names(store))
        if _get(parent[name], "spectrum/spectrum_0d/intensity") is not None
    ]
    if not candidates:
        raise RunNotFound(
            "this run holds no point spectra — spectra are written by "
            "point_study and point_eds, and this store has none"
        )

    if event is not None:
        candidates = [pair for pair in candidates if pair[0] == event]
        if not candidates:
            raise RunNotFound(f"event {event} holds no spectrum")
    if point is not None:
        candidates = [
            pair for pair in candidates if _point_index(parent[pair[1]]) == point
        ]
        if not candidates:
            raise RunNotFound(f"no spectrum is recorded for point {point}")
    if len(candidates) > limit:
        raise TooMany(
            f"this run holds {len(candidates)} spectra and one request serves "
            f"{limit} — ask for a point (?point=) or an event (?event=)"
        )

    spectra: list[dict[str, Any]] = []
    axes: list[Any] = []
    units: Optional[str] = None
    for index, name in candidates:
        group = parent[name]
        data = _get(group, "spectrum/spectrum_0d")
        energies, axis_units = _energy_axis(data)
        units = axis_units if units is None else units
        axes.append(energies)
        record: dict[str, Any] = {
            "event": index,
            "event_name": name,
            "channels": int(_get(data, "intensity").shape[0]),
            "counts": np.asarray(_get(data, "intensity")[:], dtype=float).tolist(),
        }
        point_group = _get(group, POINT_GROUP)
        if point_group is not None:
            record["point"] = _fields(point_group)
        spectra.append(record)

    shared = all(
        axis is not None and np.array_equal(axis, axes[0]) for axis in axes
    )
    if not shared:
        for record, axis in zip(spectra, axes):
            record["energies"] = None if axis is None else axis.tolist()

    return {
        "run_id": entry["run_id"],
        "sample_id": entry["sample_id"],
        "units": units,
        "energies": (
            axes[0].tolist() if shared and axes[0] is not None else None
        ),
        "count": len(spectra),
        "spectra": spectra,
    }


# --- the map ---------------------------------------------------------------


# The first event holding a spectrum image is the default: most runs have
# exactly one, and the caller can page through the rest by index. An event
# without one is a 404, never an empty map — a blank grid would read as "no
# signal anywhere", which is a scientific claim this run cannot back.
def _map_event(root: Any, event: int | None) -> tuple[int, str, Any]:
    parent = _get(root, EVENTS_GROUP)
    names = _event_names(root)
    candidates = [
        (index, name)
        for index, name in enumerate(names)
        if _get(parent[name], "spectrum_image/spectrum_2d/intensity") is not None
    ]
    if not candidates:
        raise RunNotFound(
            "this run holds no spectrum image — a map is written by eds_map, "
            f"and this store has {len(names)} event(s) with none in them"
        )
    if event is None:
        return (*candidates[0], parent[candidates[0][1]])
    for index, name in candidates:
        if index == event:
            return index, name, parent[name]
    raise RunNotFound(
        f"event {event} holds no spectrum image; events with one: "
        f"{[index for index, _ in candidates]}"
    )


def _energy_axis(data: Any) -> tuple[Any, Optional[str]]:
    axis = _get(data, "axis_energy")
    if axis is None:
        return None, None
    return axis[:], dict(axis.attrs).get("units")


# JSON rather than a second binary framing: scan grids top out around 256²
# (~1 MB of text), the browser parses every other /api/* as JSON, and the
# existing binary frame contract is a live-view shape a float map would need
# to extend. Revisit only if grids grow past that.
def _flat(values: Any) -> dict[str, Any]:
    import numpy as np

    array = np.asarray(values, dtype=float)
    finite = array[np.isfinite(array)]
    return {
        "shape": [int(n) for n in array.shape],
        "data": array.reshape(-1).tolist(),
        "min": float(finite.min()) if finite.size else None,
        "max": float(finite.max()) if finite.size else None,
    }


def read_map(
    run_id: str, *, root: str | Path | None = None, event: int | None = None
) -> dict[str, Any]:
    entry = find_run(run_id, root=root)
    store = _open_store(entry)
    index, name, group = _map_event(store, event)
    data = _get(group, "spectrum_image/spectrum_2d")
    cube = _get(data, "intensity")[:]
    energies, units = _energy_axis(data)
    rows_axis = _axis_summary(data, "axis_j")
    return {
        "run_id": entry["run_id"],
        "sample_id": entry["sample_id"],
        "event": index,
        "event_name": name,
        "shape": [int(cube.shape[0]), int(cube.shape[1])],
        "channels": int(cube.shape[2]),
        "pixel_size_m": rows_axis.get("step"),
        "energy": {
            "units": units,
            "offset": None if energies is None else float(energies[0]),
            "step": (
                None
                if energies is None or energies.size < 2
                else float(energies[1] - energies[0])
            ),
        },
        "elements": _elements_of(store),
        "total_counts": _flat(cube.sum(axis=2)),
        "spectrum": {
            "energies": None if energies is None else energies.tolist(),
            "units": units,
            "counts": cube.sum(axis=(0, 1)).astype(float).tolist(),
        },
    }


def read_net_map(
    run_id: str,
    elements: list[str],
    *,
    root: str | Path | None = None,
    event: int | None = None,
) -> dict[str, Any]:
    from ..processing.net_counts import (
        BACKGROUND_INNER_FWHM,
        BACKGROUND_OUTER_FWHM,
        MN_KA_EV,
        REFERENCE_FWHM_EV,
        WINDOW_HALF_FWHM,
        net_counts,
        symbol_for,
    )

    # By the symbol the table is keyed on, not by the spelling asked for: "Fe"
    # and "fe" are one element and must not be two passes over the cube.
    wanted: list[str] = []
    for element in elements:
        if symbol_for(element) not in {symbol_for(seen) for seen in wanted}:
            wanted.append(element)

    entry = find_run(run_id, root=root)
    store = _open_store(entry)
    index, name, group = _map_event(store, event)
    data = _get(group, "spectrum_image/spectrum_2d")
    energies, units = _energy_axis(data)
    if energies is None or units != "eV":
        raise RunUnreadable(
            "this map has no energy calibration — its channel axis carries "
            f"{units or 'channel indices'}, and a peak window cannot be placed "
            "on a spectrum whose energies are unknown"
        )
    cube = _get(data, "intensity")[:]

    maps: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for element in wanted:
        try:
            result = net_counts(cube, energies, element)
        except (LookupError, ValueError) as exc:
            skipped.append({"element": element, "reason": str(exc)})
            continue
        record = result.describe()
        record["net"] = _flat(result.net)
        record["gross_total"] = float(result.gross.sum())
        record["net_total"] = float(result.net.sum())
        maps.append(record)

    return {
        "run_id": entry["run_id"],
        "sample_id": entry["sample_id"],
        "event": index,
        "event_name": name,
        "shape": [int(cube.shape[0]), int(cube.shape[1])],
        "model": {
            "quantity": "net counts",
            "window": f"line +/- {WINDOW_HALF_FWHM:g} x FWHM(E)",
            "background": (
                f"line +/- [{BACKGROUND_INNER_FWHM:g}, {BACKGROUND_OUTER_FWHM:g}] "
                "x FWHM(E), linear between the two band means"
            ),
            "resolution": (
                f"FWHM(E) = sqrt({REFERENCE_FWHM_EV:g}^2 + 2.5 x (E - "
                f"{MN_KA_EV:g})) eV"
            ),
            "not": "not wt%, not at%, not a peak fit, not element identification",
        },
        "elements": maps,
        "skipped": skipped,
    }
