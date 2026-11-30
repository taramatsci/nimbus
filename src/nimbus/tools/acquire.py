"""Acquire one frame from the command line.

A thin wrapper over ``experiments.single_frame.run_single_frame`` with no logic
of its own — the lock, the teardown and the archiving belong to the experiment,
and duplicating any of it here would give two paths that can disagree.

It exists because bring-up is done from a terminal. Proving the acquisition
path should not require writing Python, and the first thing anyone does after
``check_link`` passes is try to take a picture.

    export NIMBUS_MICROSCOPE_HOST=<instrument PC address>
    export NIMBUS_DATA_ROOT=/data/nimbus
    nimbus acquire --sample-id fkf-au-20260819-01
"""

from __future__ import annotations

import argparse

from ..microscopes.transport import HOST_ENV_VAR
from ..runs.storage import DATA_ROOT_ENV_VAR

#: Every model this CLI can drive, across both vendors. The JEOL server's
#: ``--model`` choices are deliberately a subset (per-instrument TFS servers
#: take no model flag); a test pins the subset relation. Resolved to client
#: classes inside main() so importing this module does not pull the
#: microscope package in.
MODELS = ("f200", "arm200f", "themis", "spectra")

#: Used only when --port is absent. JEOL servers listen on 7002, TFS on 7001;
#: the two TFS instruments share a number because each has its own scope PC.
DEFAULT_PORTS = {"f200": 7002, "arm200f": 7002, "themis": 7001, "spectra": 7001}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Acquire one HAADF frame and archive it as NXem."
    )
    parser.add_argument(
        "--sample-id",
        required=True,
        help="the sample this acquisition belongs to; validated, not invented",
    )
    parser.add_argument(
        "--note",
        default=None,
        help=(
            "free text describing this run, e.g. 'focused, 4.0M, -116 nm'. "
            "Stored verbatim and never parsed. A sample accumulates one "
            "directory per acquisition, and which of forty was the good one is "
            "not reconstructable later"
        ),
    )
    parser.add_argument("--model", default="f200", choices=MODELS)
    parser.add_argument("--host", default=None, help=f"defaults to ${HOST_ENV_VAR}")
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="defaults to the server port for --model",
    )
    parser.add_argument(
        "--autoscript",
        action="store_true",
        help="--model spectra only: reach AutoScript directly, no nimbus server",
    )
    parser.add_argument("--dwell", type=float, default=7e-6, help="seconds per pixel")
    parser.add_argument(
        "--shape",
        type=int,
        default=512,
        help="scan size; square only, so one number",
    )
    parser.add_argument(
        "--data-root", default=None, help=f"defaults to ${DATA_ROOT_ENV_VAR}"
    )
    parser.add_argument(
        "--controller",
        default="tem",
        choices=("tem", "mdp"),
        help=(
            "which scan generator rasters the frame. 'mdp' uses the external "
            "controller where the instrument has one — a different detector, "
            "gain and pixel calibration, so the two are worth comparing at one "
            "field rather than assumed equivalent"
        ),
    )
    parser.add_argument(
        "--no-insert",
        action="store_true",
        help="do not insert the HAADF even if it is retracted",
    )
    args = parser.parse_args(argv)

    # AutoScript is licensed per scope; of the declared models only the
    # Spectra has it (the Themis does not, JEOL never will).
    if args.autoscript and args.model != "spectra":
        parser.error(
            f"--autoscript is a Spectra path only; --model {args.model} reaches "
            "its instrument through a nimbus server"
        )

    from ..experiments.single_frame import run_single_frame
    from ..metadata.snapshot import null_report
    from ..microscopes.jeol import ARM200FMicroscope, F200Microscope
    from ..microscopes.tfs import SpectraMicroscope, ThemisMicroscope

    client = {
        "f200": F200Microscope,
        "arm200f": ARM200FMicroscope,
        "themis": ThemisMicroscope,
        "spectra": SpectraMicroscope,
    }[args.model]
    port = DEFAULT_PORTS[args.model] if args.port is None else args.port

    try:
        if args.autoscript:
            microscope = client.connect_autoscript(args.host)
        else:
            microscope = client.connect(args.host, port=port)
    except RuntimeError as exc:
        # The named error from resolve_host, most often. Reprinting it beats a
        # traceback for something that is a configuration problem.
        print(exc)
        return 2

    if getattr(microscope, "offline", False):
        print(
            "REFUSING: the server is running with --offline, so every value "
            "would be a PyJEM stub. An archive from stub values is worse than "
            "no archive, because nothing in it says so. Restart the server "
            "without --offline."
        )
        return 3

    # Released on every path, including the failure one. The lease runs for
    # five minutes, so a run that exits without releasing locks the instrument
    # against its own operator — the refusal names a different process id
    # belonging to the same person at the same machine, which is a confusing
    # way to discover a missing close().
    try:
        try:
            result = run_single_frame(
                microscope,
                sample_id=args.sample_id,
                note=args.note,
                dwell=args.dwell,
                controller=args.controller,
                shape=(args.shape, args.shape),
                insert_detector=not args.no_insert,
                data_root=args.data_root,
            )
        except (ValueError, RuntimeError) as exc:
            print(f"acquisition refused: {exc}")
            if "LockError" in str(exc) or "in use by" in str(exc):
                print(
                    "\nIf that holder is a run of yours that has already "
                    "finished, it did not release. The lease expires on its "
                    "own after five minutes, or restart the server."
                )
            return 1
    finally:
        microscope.close()

    frame = result.haadf
    print(f"run       : {result.run_id}")
    print(f"directory : {result.directory}")
    print(f"archive   : {result.archive}")
    print(f"frame     : {frame.image.shape} {frame.image.dtype}")
    print(f"pixel size: {frame.pixel_size_m!r} m  (rot90_k {frame.rot90_k})")
    parameters = result.metadata.get("parameters", {})
    if parameters.get("detector_inserted_by_run"):
        print("note      : this run inserted the HAADF")
    print()
    print(null_report(result.metadata))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
