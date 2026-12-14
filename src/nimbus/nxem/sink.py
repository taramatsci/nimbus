"""A Zarr working store behind the Phase 2A sink protocol.

``open`` writes the session-invariant part of the tree; each ``append`` adds one
event group; ``close`` consolidates. Teardown already guarantees ``close``, so a
run that dies leaves a store whose completed steps are intact — the reason the
seam landed before the writer.

**The store outlives the run**, so it must be self-describing: the snapshot goes
into its attributes at acquire time, not only into the packaged file. A store
retained for months and then found next to no ``.nxs`` should still say what
instrument wrote it, under which conventions, and what it could not measure.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

from .build import build_nxem_tree
from .tree import Group
from .zarr_store import STORE_ATTRS, consolidate, _write_group


#: Every key a payload may carry. Four modalities, plus two sink-control keys.
#:
#: ``metadata`` is the per-step snapshot; ``_filename`` is ``QuantemSink``'s
#: naming hint, which every experiment passes to whichever sink it has and this
#: one ignores. Both are tolerated so a payload works unchanged across sinks.
#: Prefix for a per-acquisition event group, and its parent.
#:
#: NXem declares ``measurement/eventID`` with ``nameType="partial"`` — groups
#: **directly under measurement** whose names begin with ``event``. Until
#: 2026-08-17 these were nested one level deeper, inside an ``events``
#: NXcollection, which is not an NXem concept: the validator reported every
#: group beneath it as undocumented and refused the whole entry. The store was
#: shaped like NXem without being NXem, and only running the validator on a
#: real file showed the difference.
EVENTS_PARENT = "entry/measurement"
EVENT_PREFIX = "event_"


def event_group_name(step_index: int) -> str:
    """Name for step ``step_index``'s event group. Zero-padded so lexical order
    is acquisition order — a store read back with sorted keys must not put step
    10 before step 2."""
    return "%s%05d" % (EVENT_PREFIX, step_index)


KNOWN_PAYLOAD_KEYS = frozenset(
    {
        "haadf",
        "eds",
        "eds_map",
        "diffraction",
        "tem_image",
        "metadata",
        "_filename",
    }
)


class ZarrSink:
    """Writes an NXem-layout Zarr store, one event group per acquisition."""

    def __init__(
        self,
        store_dir: str | Path,
        *,
        resume: bool = False,
        decisions: "tuple[dict[str, Any], ...]" = (),
    ):
        self.path = Path(store_dir)
        #: Records of why this run exists, written as soon as the store opens --
        #: before anything is acquired, so a run that fails still carries them.
        #: See ``nimbus.agent.decision``.
        self.decisions = tuple(decisions)
        #: Reopen an existing store and continue it, rather than starting over.
        #: Separate from ``open()`` because the Sink protocol is fixed and this
        #: is a property of *this* sink, not of the run.
        self.resume = resume
        self.run_id: str | None = None
        self.snapshot: dict[str, Any] | None = None
        #: The first snapshot actually written, whichever event carried it.
        #: The run manifest is built from this rather than from a field each
        #: experiment has to remember to set: only ``single_frame`` ever did,
        #: so four of five wrote a ``run.json`` with a null vendor, model and
        #: start time — the exact fields a catalog sweep reads. Derived from
        #: what reached the store, so it cannot disagree with the archive.
        self.first_snapshot: dict[str, Any] | None = None
        self._static_written = False
        self.steps_written = 0
        self.closed = False
        self._failed = False
        self._root: Any = None

    # --- protocol -------------------------------------------------------

    def open(self, run_id: str, snapshot: dict[str, Any]) -> None:
        import zarr

        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.snapshot = snapshot
        self.closed = False

        if self.resume and self.path.exists():
            # Reopen and continue. Numbering picks up from what is already
            # there, so a resumed step cannot overwrite a completed one — the
            # data that survived the crash is the data worth protecting.
            self._root = zarr.open_group(str(self.path), mode="a")
            try:
                parent = self._root[EVENTS_PARENT]
                self.steps_written = sum(
                    1 for k in parent.group_keys() if k.startswith(EVENT_PREFIX)
                )
            except (KeyError, AttributeError):
                self.steps_written = 0
            self._root.attrs["complete"] = False
            self._root.attrs["resumed_run_id"] = run_id
            self._static_written = True   # already on disk from the first run
            self._write_pending_decisions()
            return

        self.steps_written = 0
        self._root = zarr.open_group(str(self.path), mode="w")
        for key, value in STORE_ATTRS.items():
            self._root.attrs[key] = value
        self._root.attrs["run_id"] = run_id

        # The static half of the tree — sample identity, instrument
        # fabrication, start time — written once, through the same IR the HDF5
        # writer uses so the two containers cannot describe the instrument
        # differently.
        #
        # **Deferred when the caller has no snapshot yet.** Three experiments
        # opened their run before taking one and passed nothing, so this built
        # the static half from ``{}``: their archives carried no
        # identifier_sample and no start_time, and could not be tied to the
        # sample they came from. Nothing reads the store between open() and the
        # first append, so waiting for a real snapshot costs nothing and does
        # not oblige every experiment to pre-build one.
        self._static_written = False
        self._write_static_half(snapshot)
        self._write_pending_decisions()

    def _write_pending_decisions(self) -> None:
        from ..agent.decision import DECISIONS_PATH, group_name

        for record in self.decisions:
            name = group_name(str(record.get("decision_id", "")))
            try:
                if name in self._root[DECISIONS_PATH]:
                    continue  # a resumed run keeps the record it opened with
            except KeyError:
                pass
            self.record_decision(dict(record))

    def _write_static_half(
        self, snapshot: dict[str, Any] | None, *, force: bool = False
    ) -> None:
        if self._static_written or self._root is None:
            return
        if not snapshot and not force:
            return
        static = build_nxem_tree(snapshot or {})
        entry = static.get("/entry")
        if isinstance(entry, Group):
            _write_group(self._root.require_group("entry"), entry)
        self._static_written = True

    def record_discontinuity(self, record: dict[str, Any]) -> None:
        """Write the seam where a resumed run rejoins.

        In an ``NXcollection`` under the entry, because NeXus has no name for
        "this run was interrupted" — and it has to be *in the file*, not only
        in a log. A resumed run and an uninterrupted one produce
        indistinguishable frames; the archive is the only place the difference
        can survive.
        """
        if self._root is None:
            raise RuntimeError("record_discontinuity() before open()")
        group = self._root.require_group("entry/nimbus_discontinuity")
        for key, value in record.items():
            group.attrs[key] = list(value) if isinstance(value, list) else value

    def record_decision(self, record: dict[str, Any]) -> None:
        """Write a decision record into ``entry/nimbus/decisions``.

        For *why the run exists* -- an agent request and its approval. Written
        when the run opens, before anything is acquired, so a run that fails
        still says who asked for it. Format and meaning are in
        ``nimbus.agent.decision``.
        """
        from ..agent.decision import DECISIONS_PATH, group_name, write_record

        if self._root is None:
            raise RuntimeError("record_decision() before open()")
        if self.closed:
            raise RuntimeError("record_decision() after close() — the run is finished")
        self._root.require_group("entry/nimbus").attrs["NX_class"] = "NXcollection"
        parent = self._root.require_group(DECISIONS_PATH)
        parent.attrs["NX_class"] = "NXcollection"
        name = group_name(str(record.get("decision_id", "")))
        if name in parent:
            raise ValueError(f"decision {record['decision_id']} is already recorded in this run")
        write_record(parent.create_group(name), record)

    def record_conditions(self, record: dict[str, Any]) -> None:
        """The experiment's declared pre/postconditions and what was read (H-5).

        Beside the discontinuity, for the same reason: the state the run
        started and ended in is only reconstructable from the file.
        """
        if self._root is None:
            raise RuntimeError("record_conditions() before open()")
        group = self._root.require_group("entry/nimbus_conditions")
        for key, value in record.items():
            group.attrs[key] = value

    def record_event(self, kind: str, record: dict[str, Any]) -> None:
        """Append one run event (a stop, a watchdog alert) to ``entry/nimbus_events``.

        Kept as a JSON list in an attribute, oldest first: NeXus has no class for
        "what happened to the run", and these are few.
        """
        import json
        import time

        if self._root is None:
            raise RuntimeError("record_event() before open()")
        group = self._root.require_group("entry/nimbus_events")
        events = json.loads(group.attrs.get("events", "[]"))
        events.append({"kind": kind, "recorded_unix": time.time(), **record})
        group.attrs["events"] = json.dumps(events, default=str)

    def append(self, step_index: int, payload: dict[str, Any]) -> None:
        if self.closed:
            raise RuntimeError("append() after close() — the run is finished")
        if self._root is None:
            raise RuntimeError("append() before open()")

        # Unknown keys are refused rather than ignored, and this is the whole
        # point. A misspelled or stale modality key used to read as ``None``,
        # so the event was written with no data, the store still consolidated,
        # ``package()`` still succeeded and the ``.nxs`` still validated —
        # because NXem requires no modality. Silence there cost an entire
        # acquisition. QuantemSink already fails loudly on a bad key, since it
        # splats into ``save_quantem``; this makes the two agree.
        #
        # Only *unknown* keys are rejected, never *absent* ones: a step that
        # acquired nothing is legitimate, and ``append(i, {})`` stays valid.
        unknown = set(payload) - KNOWN_PAYLOAD_KEYS
        if unknown:
            raise ValueError(
                "unknown payload key(s) %s — a modality the sink does not know "
                "would be silently dropped and the run would archive no data. "
                "Accepted keys: %s"
                % (sorted(unknown), sorted(KNOWN_PAYLOAD_KEYS))
            )

        # Per-step snapshot when the caller supplied one, so an event group
        # describes the instrument at *its* moment rather than the run's start.
        step_snapshot = payload.get("metadata") or self.snapshot or {}
        if self.first_snapshot is None and step_snapshot:
            self.first_snapshot = step_snapshot

        # Before the event, so entry/measurement exists and the entry describes
        # the sample rather than nothing.
        self._write_static_half(step_snapshot)

        # Modalities are keyed by name and carry the **typed objects** from
        # microscopes/types.py, which are self-describing: HAADFFrame knows its
        # own pixel size, EDSSpectrum its own dispersion. Flat kwargs would
        # split one acquisition into pieces that can drift apart — an image
        # from one step with a calibration from another is a silent error that
        # a typed object cannot express.
        #
        # No leading underscore: this is the public contract between an
        # experiment and any sink, not sink-internal state. Underscores are
        # reserved for genuine sink control (``_filename``). The underscored
        # names this replaced were read here and set nowhere, so every real run
        # wrote metadata and no data at all.
        step_tree = build_nxem_tree(
            step_snapshot,
            haadf=payload.get("haadf"),
            eds_spectrum=payload.get("eds"),
            eds_cube=payload.get("eds_map"),
            diffraction=payload.get("diffraction"),
            tem_image=payload.get("tem_image"),
        )
        event = step_tree.get("/entry/measurement/event")
        if not isinstance(event, Group):
            return

        parent = self._root.require_group(EVENTS_PARENT)
        _write_group(parent.create_group(event_group_name(step_index)), event)
        self.steps_written += 1

    def mark_incomplete(self) -> None:
        """Record that this run did not finish.

        Called by the run context on the failure path *before* teardown closes
        the store. Without it ``close()`` would mark a crashed run complete —
        teardown runs on both paths — and a store that claims it finished is
        one nothing will offer to resume. That is the difference between
        losing 40 steps and keeping them.
        """
        self._failed = True

    def close(self) -> None:
        """Finish the run and consolidate — the only place consolidation happens.

        Consolidation happens either way: a partial store still benefits from
        it, and the ``complete`` flag rather than the presence of consolidated
        metadata is what says whether the run finished.

        Guarded so a double close, which teardown can produce when a run fails
        during its own cleanup, does not raise.
        """
        if self.closed or self._root is None:
            self.closed = True
            return
        # A run that appended nothing still gets its entry, so an aborted or
        # empty run produces a well-formed store rather than a rootless one.
        # Forced, because there may be no snapshot to build it from.
        #
        # Guarded so that failing to describe the instrument cannot also cost
        # the run state below. The static half is metadata about the
        # acquisition; ``complete`` and consolidation are what make the store
        # readable and honest about whether it finished, and losing those to a
        # metadata error would turn a recoverable run into an unreadable one.
        try:
            self._write_static_half(self.snapshot or self.first_snapshot, force=True)
        except Exception as exc:  # noqa: BLE001 - must not cost the run state
            warnings.warn(
                f"the static half of the store could not be written "
                f"({type(exc).__name__}: {exc}), so this archive may lack "
                "sample identity and start time. The acquired data and the "
                "run state are intact.",
                RuntimeWarning,
                stacklevel=2,
            )

        self._root.attrs["steps"] = self.steps_written
        self._root.attrs["complete"] = not self._failed
        consolidate(self.path)
        self.closed = True
