"""The same tree, written to Zarr instead of HDF5.

**This is not a NeXus file and does not claim to be.** There is no ratified
NeXus-Zarr specification, so nothing here can be validated; it is the NXem
*layout* in a Zarr container, used as the working store during a run because
Zarr handles read-during-write and HDF5 SWMR does not do so reliably. The
validated artifact is the ``.nxs`` produced by packaging.

Two rules, both from measurement rather than preference:

* **Consolidated metadata is written only at close.** Phase 0 measured this:
  chunk writes into a pre-allocated array are always visible, but stale
  consolidated metadata hides ``resize()`` and newly added groups from *every*
  reader — including freshly opened ones, which load the consolidated document
  instead of listing the store. Consolidating mid-run would break the
  read-during-write property this container was chosen for.
* **Each step is its own event group**, rather than one array grown by
  ``resize()``. NXem's own model has ``eventID`` as a repeatable group, a
  crashed run leaves completed steps intact and readable, and packaging becomes
  a copy rather than a rechunk. It also sidesteps the resize-visibility problem
  above entirely.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .tree import Field, Group

#: Marks the store as ours and, explicitly, as not a NeXus file. A reader
#: finding NXem-shaped groups in a Zarr store should not conclude it has
#: something a NeXus tool can validate.
STORE_ATTRS = {
    "nimbus_store": "nxem-layout",
    "nexus_compliant": False,
    "note": (
        "NXem group layout in a Zarr container. Not a NeXus file: no ratified "
        "NeXus-Zarr specification exists. Package to .nxs for the validated "
        "artifact."
    ),
}


def _write_group(zgroup: Any, group: Group) -> None:
    zgroup.attrs["NX_class"] = group.nx_class
    for key, value in group.attrs.items():
        if value is not None:
            zgroup.attrs[key] = _jsonable(value)

    for name, node in group.children.items():
        if isinstance(node, Group):
            # ``require_group``, not ``create_group``: writing a subtree over
            # one that already exists must merge, not raise.
            #
            # It raised. ``ZarrSink.close`` re-writes the static half with
            # ``force=True``, and a run whose snapshot never arrived reaches
            # close with ``entry/measurement`` already created by its event
            # writes — so ``create_group`` raised ContainsGroupError from
            # inside close(). The run context catches teardown errors rather
            # than raising them, so the store was left unconsolidated and
            # without its ``complete`` attribute, and nothing said so.
            #
            # No check is lost: ``group.children`` is a dict, so names within
            # one tree are unique already, and the duplicate-step-index guard
            # lives on the caller's own ``create_group`` in ``sink.append``.
            _write_group(zgroup.require_group(name), node)
        elif isinstance(node, Field):
            _write_field(zgroup, name, node)


def _jsonable(value: Any) -> Any:
    """Zarr attributes are JSON, so numpy scalars and arrays must come down."""
    import numpy as np

    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _write_field(zgroup: Any, name: str, field: Field) -> None:
    import numpy as np

    value = field.value

    # String arrays go to attributes too. Zarr V3 has no ratified fixed-width
    # unicode dtype — it warns that such arrays "may be unreadable by other
    # Zarr libraries" — and a working store nobody else can read defeats the
    # point of an open container. JSON attributes are portable and these are
    # small (the null-field list, convention names).
    is_string_sequence = (
        isinstance(value, (list, tuple))
        and value
        and all(isinstance(item, str) for item in value)
    ) or (isinstance(value, np.ndarray) and value.dtype.kind in ("U", "O"))

    if isinstance(value, (str, bytes)) or np.isscalar(value) or is_string_sequence:
        # Scalars and strings ride as attributes: Zarr has no scalar dataset
        # and a 0-d array is awkward to read back. Recorded under a sibling
        # key so packaging can tell them from real attributes.
        zgroup.attrs[f"_field_{name}"] = _jsonable(value)
        for key, attr in field.all_attrs().items():
            zgroup.attrs[f"_field_{name}@{key}"] = _jsonable(attr)
        return

    array = np.asarray(value)
    dataset = zgroup.create_array(
        name,
        shape=array.shape,
        chunks=_chunks_for(array.shape),
        dtype=array.dtype,
    )
    dataset[...] = array
    for key, attr in field.all_attrs().items():
        dataset.attrs[key] = _jsonable(attr)


def _chunks_for(shape: tuple[int, ...]) -> tuple[int, ...]:
    """Chunk along the slowest-varying axis, per modality.

    A frame or spectrum is written whole — one chunk — so an append is
    chunk-aligned and packaging is a copy rather than a full rechunk.

    **4D-STEM is the exception the rule needs.** A full scan row of diffraction
    patterns is an enormous chunk, so a 4-D array is chunked at one detector
    frame per scan position instead. Applying the slow-axis rule blindly there
    would produce chunks nothing can read incrementally.
    """
    if len(shape) >= 4:
        chunks = (1, 1) + tuple(shape[2:])
    else:
        chunks = tuple(shape)

    # **An empty axis must still get a positive chunk.** zarr >= 3.3 rejects a
    # chunk size of 0, and the shape is used directly as the chunking — so a
    # zero-length field raised ValueError from inside ``sink.open``.
    #
    # It is reachable: ``unavailable_fields`` and ``unverified_conventions``
    # are empty lists exactly when nothing is missing and nothing is
    # unverified, so the acquisition would have started failing on the day the
    # instrument reported everything nimbus asks for. Nothing in the test suite
    # covered it because every real snapshot so far has had entries in both.
    return tuple(max(1, int(c)) for c in chunks)


def write_zarr(tree: Group, path: str | Path) -> Path:
    """Write *tree* to a Zarr store. Does not consolidate — see module docs."""
    import zarr

    destination = Path(path)
    root = zarr.open_group(str(destination), mode="w")
    for key, value in STORE_ATTRS.items():
        root.attrs[key] = value
    for name, node in tree.children.items():
        if isinstance(node, Group):
            _write_group(root.create_group(name), node)
    return destination


def consolidate(path: str | Path) -> None:
    """Consolidate metadata. **Only ever call this at close.**

    Stale consolidated metadata hides later structural changes from every
    reader, so calling it mid-run makes the store look frozen at the moment it
    was called — which is precisely the failure the working store exists to
    avoid.
    """
    import zarr

    zarr.consolidate_metadata(zarr.open_group(str(path), mode="a").store)
