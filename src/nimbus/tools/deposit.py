"""Deposit an already-archived run into the catalog.

    export NIMBUS_CATALOG_HOST=https://kadi.example.org
    export NIMBUS_CATALOG_PAT=...
    nimbus deposit /data/nimbus/fkf-c-20260826-01/run-20260826T141500-a1b2c3

**This is what makes a swallowed deposit failure acceptable.** A run deposits
itself on completion, and if the catalog is unreachable the acquisition is
kept and the failure recorded rather than raised — because the archive is
already on disk and losing it to a network blip would be absurd. That trade is
only defensible if the deposit can be redone, which is this.

Safe to run repeatedly. The record identifier derives from the sample and run,
so ``upsert`` updates in place rather than making a second record claiming to
describe the same acquisition.

Also the way to deposit runs acquired before a catalog existed: the record is
rebuilt from the store on disk, not from anything held in memory at
acquisition time, so a run from months ago deposits exactly as a fresh one
does.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ..runs.storage import MANIFEST_NAME, STORE_NAME, deposit_run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Deposit an archived run into the configured catalog."
    )
    parser.add_argument(
        "run_directory",
        help="the run directory, holding the store and the .nxs",
    )
    args = parser.parse_args(argv)

    directory = Path(args.run_directory).expanduser().resolve()
    if not (directory / STORE_NAME).exists():
        print(
            f"{directory} does not look like a run directory: no {STORE_NAME}. "
            "Point this at one run, not at the data root."
        )
        return 2

    # The sample and run come from the manifest rather than from the path, so a
    # directory that has been moved or renamed still deposits under the identity
    # it was acquired with. A run's identity belongs to the run.
    manifest_path = directory / MANIFEST_NAME
    if not manifest_path.exists():
        print(
            f"{directory} has no {MANIFEST_NAME}, so the sample and run it "
            "belongs to cannot be established. This run predates the manifest "
            "or did not complete."
        )
        return 2

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sample_id, run_id = manifest.get("sample_id"), manifest.get("run_id")
    if not sample_id or not run_id:
        print(f"{MANIFEST_NAME} names no sample_id/run_id; cannot deposit.")
        return 2

    if not manifest.get("complete", False):
        # Refused rather than warned. A partial acquisition deposited as though
        # complete is a catalog entry that misrepresents what happened, and
        # nothing downstream could tell.
        print(
            f"{run_id} did not complete, so it is not deposited. The archive "
            "is a partial acquisition and a catalog record would claim "
            "otherwise."
        )
        return 1

    print(f"depositing {run_id} ({sample_id}) from {directory} ...")
    outcome = deposit_run(directory, sample_id=sample_id, run_id=run_id)

    if outcome is None:
        print(
            "No catalog is configured, so there is nowhere to deposit. Set "
            "NIMBUS_CATALOG_HOST and NIMBUS_CATALOG_PAT."
        )
        return 2

    if outcome["error"]:
        print(f"FAILED: {outcome['error']}")
        return 1

    print(f"deposited as {outcome['identifier']}")

    # The manifest is rewritten so the run stops looking undeposited. Merged
    # rather than regenerated: everything else in it describes the acquisition
    # and is not this command's to restate.
    manifest["deposit"] = outcome
    manifest_path.write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
