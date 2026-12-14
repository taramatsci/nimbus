"""The ``nimbus`` command.

One entry point with subcommands, rather than four separate binaries or
``python -m nimbus.tools.acquire``. Three reasons, in order of how much they
matter:

* ``python -m`` **leaks the module path**. Moving ``tools/`` would break every
  script and every operator's muscle memory, which makes an internal layout
  decision into a public interface.
* One name is discoverable. ``nimbus --help`` lists what exists; four separate
  binaries do not, and somebody who knows ``nimbus-acquire`` never finds
  ``nimbus-check-link``.
* A tool added later becomes a subcommand rather than a new binary people have
  to be told about.

**The command line is not the main interface, and should not become one.** A
tilt series with drift correction, or a particle loop that finds targets and
points the beam, is a Python script — it has parameters, branching and analysis
between steps, none of which a flag expresses well. This covers bring-up and
the single-frame case; anything real imports from ``nimbus.experiments``.

Each subcommand is an existing ``main(argv)`` — usually a module in
``tools/``, though a subcommand may live elsewhere in the package when it is
a long-running service rather than a tool (``companion``). Imported lazily so
that ``nimbus --help`` does not pay for pyzmq, zarr and h5py just to print a
few lines.
"""

from __future__ import annotations

import argparse
import sys
from typing import Callable

#: subcommand -> (module, one-line help). The module is imported only when the
#: subcommand is actually run.
COMMANDS: dict[str, tuple[str, str]] = {
    "agent-chat": (
        "nimbus.agent_app.__main__",
        "connect a replaceable model provider to local simulator MCP",
    ),
    "agent-simulator": (
        "nimbus.agent.__main__",
        "serve the simulator-only, operator-approved MCP interface",
    ),
    "acquire": (
        "nimbus.tools.acquire",
        "acquire one frame and archive it as NXem",
    ),
    "check-archive": (
        "nimbus.tools.check_archive",
        "check archives against NXem before they become evidence",
    ),
    "check-catalog": (
        "nimbus.tools.check_catalog",
        "check a catalog instance behaves the way nimbus assumes",
    ),
    "nbd-session": (
        "nimbus.tools.nbd_session",
        "guided first session for the nanobeam work: API questions, one answer each",
    ),
    "lut-4dstem": (
        "nimbus.tools.lut_4dstem",
        "point-by-point 4D-STEM on JEOL, beam placed by the MDP lookup table",
    ),
    "plot-4d": (
        "nimbus.tools.plot_4d",
        "average diffraction pattern, survey and virtual images of a 4D-STEM run",
    ),
    "check-points": (
        "nimbus.tools.check_points",
        "check a 4D-STEM run's stalled or stale patterns against their neighbours",
    ),
    "watchdog": (
        "nimbus.runs.watchdog",
        "watch the archive disk and running scans; ask a scan to stop when unsafe",
    ),
    "check-link": (
        "nimbus.tools.check_link",
        "diagnose the link to a microscope, layer by layer",
    ),
    "stage-server": (
        "nimbus.tools.stage_server",
        "build the bundle to copy onto a microscope PC",
    ),
    "login": (
        "nimbus.tools.login",
        "say who is at the microscope for this session",
    ),
    "logout": (
        "nimbus.tools.logout",
        "end the current session",
    ),
    "preview": (
        "nimbus.tools.preview",
        "re-draw a run's preview with the measured positions marked",
    ),
    "deposit": (
        "nimbus.tools.deposit",
        "deposit an archived run into the catalog",
    ),
    "package": (
        "nimbus.tools.package",
        "package a stranded working store into a .nxs archive",
    ),
    "materials": (
        "nimbus.tools.materials",
        "list or extend the lab's material vocabulary",
    ),
    "camera-lengths": (
        "nimbus.tools.camera_lengths",
        "measure or show the instrument's camera-length table (JEOL)",
    ),
    "ed-calibration": (
        "nimbus.tools.ed_calibration",
        "record measured reciprocal calibrations for diffraction cameras",
    ),
    "import-capture": (
        "nimbus.tools.import_capture",
        "replay an on-scope capture into an archive",
    ),
    "verify-targeting": (
        "nimbus.tools.verify_targeting",
        "check the beam lands where the image says",
    ),
    "probe-currents": (
        "nimbus.tools.probe_currents",
        "report which current readings PyJEM exposes",
    ),
    "companion": (
        "nimbus.companion.__main__",
        "serve the companion web app: live view, control pen, relay",
    ),
}


def _load(command: str) -> Callable[[list[str]], int]:
    from importlib import import_module

    module_name, _help = COMMANDS[command]
    return import_module(module_name).main


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)

    parser = argparse.ArgumentParser(
        prog="nimbus",
        description=(
            "Acquisition and archiving for electron microscopes. For anything "
            "beyond a single frame, import from nimbus.experiments instead — "
            "a real workflow is a script, not a command line."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(
            # Column width from the longest name, so adding a command can never
            # butt its help text against it.
            [""]
            + [
                f"  {name:<{max(len(n) for n in COMMANDS) + 2}}{help_}"
                for name, (_m, help_) in COMMANDS.items()
            ]
        ),
        add_help=False,
    )
    parser.add_argument("command", nargs="?", choices=sorted(COMMANDS))
    parser.add_argument("-h", "--help", action="store_true")

    # Only the first token is ours; everything after it belongs to the
    # subcommand, which does its own parsing and prints its own help.
    known, rest = parser.parse_known_args(argv[:1])

    if known.command is None or known.help and known.command is None:
        parser.print_help()
        return 0

    # argparse derives its prog from sys.argv[0], so without this a
    # subcommand's own --help reports `usage: nimbus ...` and omits the
    # subcommand — which is exactly the line somebody copies.
    original = sys.argv[0]
    sys.argv[0] = f"nimbus {known.command}"
    try:
        return _load(known.command)(argv[1:])
    finally:
        sys.argv[0] = original


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
