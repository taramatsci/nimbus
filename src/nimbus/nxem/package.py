"""Zarr working store -> a validated ``.nxs``.

**Arrays are copied in, not referenced.** The result must survive deletion of
the working store, because the store is garbage-collected on policy while the
``.nxs`` is the archival artifact. A file that silently depends on a directory
someone is entitled to delete is not an archive.

**Packaging is idempotent and re-runnable.** A schema fix should be applied by
repackaging, not by re-acquiring — instrument time is the expensive input, and
a run that cannot be repackaged is a run whose metadata mistakes are permanent.
Packaging the same store twice produces the same file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .hdf5 import write_nxs
from .tree import Field, Group


def _read_group(zgroup: Any) -> Group:
    """Rebuild an IR group from a Zarr group, arrays and all."""
    import numpy as np

    attrs = dict(zgroup.attrs)
    nx_class = attrs.pop("NX_class", "NXcollection")

    group = Group(nx_class=str(nx_class))

    # Scalars and strings were stored as `_field_<name>` attributes because
    # Zarr has no scalar dataset; unpack them back into real fields.
    scalar_attrs: dict[str, dict[str, Any]] = {}
    for key, value in list(attrs.items()):
        if not key.startswith("_field_"):
            continue
        remainder = key[len("_field_") :]
        name, _, attr_name = remainder.partition("@")
        entry = scalar_attrs.setdefault(name, {"value": None, "attrs": {}})
        if attr_name:
            entry["attrs"][attr_name] = value
        else:
            entry["value"] = value
        attrs.pop(key)

    group.attrs.update(attrs)

    for name, spec in scalar_attrs.items():
        field_attrs = dict(spec["attrs"])
        units = field_attrs.pop("units", None)
        group.children[name] = Field(
            value=spec["value"], units=units, attrs=field_attrs
        )

    for name, child in zgroup.groups():
        group.children[name] = _read_group(child)

    for name, array in zgroup.arrays():
        field_attrs = dict(array.attrs)
        units = field_attrs.pop("units", None)
        # Copied, not referenced: np.asarray materialises the chunks now so the
        # .nxs does not depend on the store still existing.
        group.children[name] = Field(
            value=np.asarray(array[...]), units=units, attrs=field_attrs
        )

    return group


#: Root attributes ``ZarrSink.close`` writes, which describe the *run* rather
#: than any group in it, and so are not reached by walking ``root.groups()``.
_RUN_STATE_ATTRS = ("complete", "steps")


def _carry_run_state(tree: Group, attrs: dict[str, Any]) -> None:
    """Move ``complete`` and ``steps`` from the store root into ``entry/nimbus``.

    **Without this the ``.nxs`` cannot say whether its run finished.**
    ``ZarrSink.close`` records both on the store root, but ``read_store`` walks
    ``root.groups()`` and a root *attribute* is not a group, so both were
    dropped in packaging — for successful runs as much as failed ones. Nothing
    downstream could distinguish a complete archive from a truncated one, which
    is why ``archived_run`` refused to package a failed run at all: an
    unmarkable archive is worse than a missing one.

    They go in ``entry/nimbus``, the ``NXcollection`` that already holds what
    NeXus has no name for. NXentry has no field for run completeness, and
    minting one in the NeXus namespace would point a term_iri at a concept that
    does not exist.
    """
    entry = tree.children.get("entry")
    if not isinstance(entry, Group):
        return

    present = {k: attrs[k] for k in _RUN_STATE_ATTRS if k in attrs}
    if not present:
        # Absent, and left absent rather than defaulted. A store written before
        # close() -- or by an older nimbus -- genuinely does not say, and
        # guessing "complete" would turn "nobody recorded this" into a claim
        # that the run finished.
        return

    nimbus = entry.children.get("nimbus")
    if not isinstance(nimbus, Group):
        nimbus = Group(nx_class="NXcollection")
        entry.children["nimbus"] = nimbus

    if "complete" in present:
        # Written as int, not bool: h5py stores a Python bool as an enum-typed
        # dataset that some NeXus readers surface as a plain integer anyway,
        # and 0/1 is unambiguous everywhere.
        nimbus.children["complete"] = Field(value=int(bool(present["complete"])))
    if "steps" in present:
        nimbus.children["steps"] = Field(value=int(present["steps"]))


def read_store(path: str | Path) -> Group:
    """Load a Zarr working store back into the tree IR."""
    import zarr

    root = zarr.open_group(str(path), mode="r")
    tree = Group(nx_class="NXroot")
    for name, child in root.groups():
        tree.children[name] = _read_group(child)
    _carry_run_state(tree, dict(root.attrs))
    return tree


def package(store_dir: str | Path, nxs_path: str | Path) -> Path:
    """Package a working store into a validated-shape ``.nxs``.

    Safe to run repeatedly: the output is overwritten, so repackaging after a
    schema fix replaces the file rather than accumulating a second copy of the
    same entry beside the first.
    """
    return write_nxs(read_store(store_dir), nxs_path)
