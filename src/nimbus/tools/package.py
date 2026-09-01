"""Package a working store that was left without an archive.

    nimbus package /scratch/nimbus_data/tpm/fkf-au-.../run-.../store.zarr

**A rescue tool, not part of the normal path.** Every run archives itself now,
including one that crashed. This exists for the stores stranded before that was
true — a run interrupted under an older nimbus left only ``store.zarr``, which
is the in-flight working container: never deposited, not NXem-validatable, and
unreadable by every NeXus tool. The data is there; nothing can read it as an
archive until it is packaged.

It is also the fallback for the case the teardown itself cannot cover, where
the machine died between the last append and the packaging step.

Deliberately does **not** deposit. Rescuing a store is something you do while
working out what happened, and quietly publishing a record of a run you are
still diagnosing is not part of that. Deposit afterwards, once it looks right:

    nimbus deposit <run directory>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from ..runs.storage import ARCHIVE_NAME, MANIFEST_NAME, STORE_NAME


def _field(tree: Any, path: str) -> Any:
    """Read ``entry/sample/identifier_sample``-style paths out of the IR."""
    node = tree
    for part in path.split("/"):
        children = getattr(node, "children", None)
        if not children or part not in children:
            return None
        node = children[part]
    return getattr(node, "value", None)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Package a stranded working store into a .nxs archive."
    )
    parser.add_argument(
        "store", help="path to store.zarr, or the run directory containing it"
    )
    parser.add_argument(
        "--sample-id",
        help="override the sample id when the store does not record one",
    )
    parser.add_argument(
        "--experiment",
        default="unknown",
        help="experiment name for the manifest (default: unknown)",
    )
    args = parser.parse_args(argv)

    store = Path(args.store).expanduser()
    # Both spellings accepted: the run directory is what an operator has in
    # front of them, the store is what the error messages name.
    if store.is_dir() and (store / STORE_NAME).exists():
        store = store / STORE_NAME

    if not store.exists():
        print(f"no working store at {store}")
        return 2

    directory = store.parent

    from ..nxem.package import read_store, write_nxs
    from ..runs.resume import read_resume_state

    try:
        tree = read_store(store)
    except Exception as exc:  # noqa: BLE001 - report, do not traceback at a user
        print(f"cannot read {store}: {type(exc).__name__}: {exc}")
        return 1

    state = read_resume_state(store)
    sample_id = args.sample_id or _field(tree, "entry/sample/identifier_sample")
    if not sample_id:
        print(
            "the store does not record a sample id, so the archive cannot be "
            "tied to what it was measuring. Supply one:\n\n"
            f"    nimbus package {args.store} --sample-id <id>"
        )
        return 2

    complete = _field(tree, "entry/nimbus/complete")
    print(f"store    {store}")
    print(f"run      {state.run_id or '(not recorded)'}")
    print(f"sample   {sample_id}")
    print(f"steps    {state.completed_steps}")
    # Reported from the store rather than assumed: a store packaged by this
    # tool is one that already went wrong, and saying "complete" about a run
    # nobody watched finish would be the exact false claim the archive format
    # exists to prevent.
    print(
        "state    "
        + (
            "did not finish"
            if complete == 0
            else "finished"
            if complete == 1
            else "not recorded — this store predates the completeness flag"
        )
    )

    archive = directory / ARCHIVE_NAME
    if archive.exists():
        print(f"\n{archive.name} already exists and will be overwritten.")

    try:
        write_nxs(tree, archive)
    except Exception as exc:  # noqa: BLE001
        print(f"\npackaging failed: {type(exc).__name__}: {exc}")
        return 1

    print(f"\nwrote {archive}")
    if not (directory / MANIFEST_NAME).exists():
        print(
            f"No {MANIFEST_NAME} beside it — this run was never described. The "
            "archive is self-contained, so this only affects listing runs "
            "without opening HDF5."
        )
    print(f"\nDeposit when you are satisfied with it:\n    nimbus deposit {directory}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
