"""Build the folder that gets copied onto a microscope PC.

The microscope PC cannot have nimbus installed — it is frequently offline,
locked down, or not yours to change — so the server travels there as files. The
question is where those files come from.

**Not from a checked-in copy.** A ``deploy/`` directory holding its own
``server.py`` is a second source of truth: the day someone fixes the real one
and forgets the copy, the USB stick carries a version that is subtly behind and
nothing says so. This copies from the **installed package** at the moment you
run it, so the bundle cannot be older than the code it came from.

What lands on the stick::

    nimbus/
      deps/                          <- extract the pyzmq wheel here
      server/
        nimbus/__init__.py
        nimbus/servers/__init__.py
        nimbus/servers/runlock.py
        nimbus/servers/<vendor>/__init__.py
        nimbus/servers/<vendor>/server.py
      start-<instrument>-server.cmd

A handful of Python files, two of which are real code — each server imports
exactly one internal module (``servers.runlock``), and a test asserts it stays
that way. The rest are package markers that import nothing.

**Two vendors, one bundle shape.** What differs is small enough to be a table
(``VENDORS``): which files travel, which dependency the launcher checks before
starting, and what the server is called. Nothing else about the mechanism
changes, because both servers were written to be copyable.

    nimbus stage-server --dest ~/usb --model f200          # JEOL, port 7002
    nimbus stage-server --dest ~/usb --vendor tfs          # Themis, port 7001
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

#: Distinguishes "caller said nothing" from "caller said no conda".
_UNSET = object()

#: What every bundle carries, whatever the vendor. Three of these are empty
#: package markers; ``runlock`` is the one real module both servers import.
COMMON_FILES = (
    "__init__.py",
    "servers/__init__.py",
    "servers/runlock.py",
    # How every message is written and read (wire 2.0): JSON and raw arrays.
    "servers/wirecodec.py",
    # The client-server message shapes (H-4): the server reports its version
    # and hash; the client checks replies against the same file.
    "servers/wire_schema.json",
)


class Vendor:
    """What differs between one instrument vendor's bundle and another's.

    **The list is short on purpose, and that is the property worth protecting.**
    Both servers import the same two internal modules (``servers.runlock`` and
    ``servers.wirecodec``); everything else they need is stdlib, numpy and pyzmq
    or lives in the microscope PC's own environment. A server that imported
    anything not staged would stop working as copied files, so the difference between vendors stays a
    handful of names rather than a dependency graph.
    """

    def __init__(self, key, files, module, launcher, port, dep_import, dep_hint,
                 label, supports_ed_camera=False, offline_note=None,
                 offline_flag="", start_note="", default_env=None,
                 wheel_name="pyzmq-...-win_amd64.whl"):
        self.key = key
        #: Vendor-specific paths, appended to COMMON_FILES in import order.
        self.files = files
        #: The module the launcher runs with ``python -m``.
        self.module = module
        self.launcher = launcher
        self.port = port
        #: Checked in the launcher BEFORE the server starts. Each vendor needs a
        #: different one, and a single traceback from the server could be any of
        #: the checks — each fixed by a different person.
        self.dep_import = dep_import
        self.dep_hint = dep_hint
        self.label = label
        #: JEOL only: the diffraction camera's name is per-installation there.
        #: TFS declares its camera as a class constant, so there is nothing to
        #: bake in.
        self.supports_ed_camera = supports_ed_camera
        self.offline_note = offline_note
        #: Appended to the README's suggested first run. JEOL rehearses against
        #: PyJEM's stubs; TFS has no equivalent, so suggesting a flag it does
        #: not take would fail at startup.
        self.offline_flag = offline_flag
        self.start_note = start_note
        #: Conda environment to activate, or ``None`` when this vendor's PC does
        #: not use conda. Per vendor because it is a property of the machine.
        self.default_env = default_env
        #: Example pyzmq wheel filename for this vendor's PC. The ABI tag is the
        #: part people get wrong: an abi3 wheel built for 3.12 will not load on
        #: WinPython 3.8, and the failure is an import error with no hint that
        #: the tag is the cause.
        self.wheel_name = wheel_name


VENDORS = {
    "jeol": Vendor(
        key="jeol",
        # lutscan carries beam positions for the MDP lookup-table scan. JEOL
        # only: the TFS server has no MDP and never imports it.
        # watch is the watchdog's status/stop port (2026-12-01), on its own
        # thread; vendor-neutral, so the TFS server can take it up later.
        files=("servers/lutscan.py", "servers/watch.py", "servers/jeol/__init__.py",
               "servers/jeol/server.py"),
        module="nimbus.servers.jeol.server",
        launcher="start-jeol-server.cmd",
        port=7002,
        dep_import="PyJEM",
        dep_hint="Wrong conda environment?",
        label="JEOL",
        supports_ed_camera=True,
        # The JEOL PC runs Miniconda with PyJEM in a named environment.
        default_env="vjem312",
        wheel_name="pyzmq-...-cp312-abi3-win_amd64.whl",
        offline_flag=" --offline",
        offline_note=("`--offline` uses PyJEM's own stubs, so this rehearses\n"
                      "   with the column untouched. Drop it once the checks "
                      "pass."),
        start_note="(add --offline to rehearse with the beam off)",
    ),
    "tfs": Vendor(
        key="tfs",
        files=("servers/tfs/__init__.py", "servers/tfs/themis_server.py"),
        module="nimbus.servers.tfs.themis_server",
        launcher="start-themis-server.cmd",
        port=7001,
        # COM, not a vendor Python package: the TFS server drives TIA and the
        # instrument through comtypes.
        dep_import="comtypes",
        dep_hint="comtypes is missing from this environment.",
        label="Themis",
        # The Themis PC runs a portable WinPython with wheels extracted into
        # it. There is no conda, so defaulting to a conda env made the launcher
        # fail at its first line -- before any check could say why.
        default_env=None,
        # WinPython WPy64-3890 is Python 3.8, so cp38 -- not the cp312 abi3
        # wheel the JEOL PC uses.
        wheel_name="pyzmq-...-cp38-cp38-win_amd64.whl",
        offline_flag="",
        offline_note=("The TFS server has no offline stub mode, so this talks\n"
                      "   to the instrument. The import checks above run first "
                      "and stop\n   before it does."),
        start_note="",
    ),
}

def activation(env: str | None, python_dir: str | None) -> tuple[str, str, str]:
    """``(launcher block, prompt name, wheel-extraction prefix)``.

    **Not every microscope PC runs conda, and assuming one broke the Themis.**
    The JEOL PC has Miniconda with PyJEM in a named environment; the Themis PC
    has a portable WinPython with wheels extracted into it and no ``conda`` on
    PATH at all, so ``call conda activate`` failed before any check could run.

    Three cases, chosen by what the caller declares rather than guessed:

    * ``env`` -> conda. Activation can fail, so it is checked.
    * ``python_dir`` -> a portable interpreter (WinPython). Prepending to PATH
      is the whole of it: nothing to activate and nothing that can fail, which
      is why there is no error branch.
    * neither -> nothing. The operator is expected to already be in a prompt
      where ``python`` is the right one.
    """
    if env and python_dir:
        raise ValueError(
            "give --env or --python-dir, not both: they are two different ways "
            "of putting a Python on PATH and running both would leave which one "
            "wins up to ordering."
        )

    if env:
        block = (
            f"call conda activate {env}\n"
            "if errorlevel 1 (\n"
            "  echo.\n"
            f"  echo Could not activate {env}.\n"
            "  echo Are you in the Miniconda Prompt? Check with:  "
            "conda info --envs\n"
            "  pause & exit /b 1\n"
            ")"
        )
        return block, "Miniconda Prompt", f"conda activate {env}\n     "

    if python_dir:
        block = f"""REM Portable interpreter (WinPython): put it first on PATH for this
REM window only. There is nothing to activate and nothing to fail.
set PATH={python_dir};{python_dir}\\Scripts;%PATH%"""
        return block, "WinPython Command Prompt", ""

    return (
        "REM No interpreter declared: `python` must already be the right one.",
        "WinPython Command Prompt",
        "",
    )


#: Kept for callers that predate --vendor. JEOL's, because that is what it
#: always meant.
SERVER_FILES = COMMON_FILES + VENDORS["jeol"].files
LAUNCHER_NAME = VENDORS["jeol"].launcher

#: Windows launcher. ``PYTHONPATH`` is set inside the window rather than
#: system-wide on purpose: nothing about conda, the registry or the machine is
#: modified, so closing the window undoes everything. That is the same
#: zero-footprint property as extracting the wheel instead of installing it.
#:
#: The three import checks run *before* the server starts, separately, because
#: a single traceback from the server could be any of them and each is fixed by
#: a different person.
LAUNCHER_TEMPLATE = """@echo off
REM nimbus {label} server launcher — generated by nimbus.tools.stage_server.
REM
REM RUN THIS FROM THE {prompt}, not plain cmd.exe and not by
REM double-clicking: an environment is only set up in a shell that
REM initialised it, and Explorer launches a plain cmd.
REM
REM PYTHONPATH is set for this window only. Nothing on the machine is
REM modified, so closing the window undoes everything.
REM
REM The server is started with `python -m`, not the `nimbus` command: nimbus is
REM not installed on this PC and never will be. These are copied files run off
REM PYTHONPATH, so there is no console script to call.

{activate}

set PYTHONPATH={root}\\deps;{root}\\server

echo --- checking imports before touching the instrument ---
python -c "import zmq; print('pyzmq', zmq.__version__)" || (
  echo.
  echo pyzmq did not import. Is the wheel extracted into {root}\\deps ?
  pause & exit /b 1
)
python -c "import {dep_import}; print('{dep_import} ok')" || (
  echo.
  echo {dep_import} did not import. {dep_hint}
  pause & exit /b 1
)
python -c "import {module}; print('server module ok')" || (
  echo.
  echo The server module did not import. Is {root}\\server\\nimbus present?
  pause & exit /b 1
)

echo.
echo --- starting server {start_note}---
python -m {module} {model_flag}--port {port}{ed_camera} %*
pause
"""

README_TEMPLATE = """nimbus {label} server bundle
{underline}

Generated by `nimbus.tools.stage_server`. Copy the whole `nimbus` folder to
`{root}` on the microscope PC.

1. Extract the pyzmq wheel into `deps`:

     {wheel_prefix}python -m zipfile -e <path>\\{wheel_name} {root}\\deps\\

   You should see `zmq\\` and `pyzmq-....dist-info\\` appear.

   The wheel must match THIS machine's interpreter. Check it with:

     python -c "import sys; print(sys.version)"

2. From the **{prompt}** (not plain cmd, not by double-clicking):

     {root}\\{launcher}{offline_flag}

   {offline_note}

3. From the control PC:

     export NIMBUS_MICROSCOPE_HOST=<this machine's address on the private link>
     nimbus check-link --port {port}

Nothing here installs anything. PYTHONPATH is set inside the launcher's window,
so closing it leaves the machine exactly as it was.
"""


def _ed_camera_flag(camera: str | None) -> str:
    """The ``--ed-camera`` fragment baked into the launcher, or nothing.

    **Declared once at staging rather than typed at every start.** The camera's
    name is per-installation — the Detector Service GUI names the kinds, and
    ``get_attached_detector()`` cannot list a camera to discover it — so
    somebody has to say it. Making that somebody the person who builds the
    bundle, once, is better than making it the operator every morning, because
    the one who forgets gets a server that falls back to a guess.

    ``%*`` still follows it in the launcher, so a one-off override on the
    command line wins: later arguments beat earlier ones in argparse.
    """
    if not camera:
        return ""
    return f" --ed-camera {camera}"


def _sightx_camera_flag(camera: str | None) -> str:
    """The ``--sightx-camera`` fragment, for ``lut-4dstem --camera-cache``, or nothing."""
    return f" --sightx-camera {camera}" if camera else ""


def _write_build_stamp(server_root: Path, vendor: str) -> Path:
    """``BUILD.json`` beside ``servers/runlock.py``: version, revision, when staged.

    A ``-dirty`` revision is staged as it is -- the stamp must say what the
    bundle actually contains -- but warned about, because nobody can rebuild
    that bundle from the repository afterwards.
    """
    import json
    from datetime import datetime, timezone

    from ..metadata.provenance import program_version, source_revision
    from ..servers.runlock import BUILD_FILE

    revision = source_revision()
    stamp = {
        "version": program_version(),
        "revision": revision,
        "staged_utc": datetime.now(timezone.utc).isoformat(),
        "vendor": vendor,
    }
    if revision is None:
        print("[WARN] no git revision: the bundle is stamped with the version only, "
              "so a stale server can be recognised by version alone.")
    elif revision.endswith("-dirty"):
        print(f"[WARN] staging from a modified source tree ({revision}): this bundle "
              "cannot be rebuilt from the repository. Commit first if it will be used "
              "for more than a test.")
    path = server_root / "servers" / BUILD_FILE
    path.write_text(json.dumps(stamp, indent=2) + "\n", encoding="utf-8")
    return path


def stage(
    dest: Path,
    *,
    vendor: str = "jeol",
    model: str | None = None,
    port: int | None = None,
    env: str | None = _UNSET,
    python_dir: str | None = None,
    root: str = r"D:\nimbus",
    ed_camera: str | None = None,
    sightx_camera: str | None = None,
    allow_no_revision: bool = False,
) -> list[Path]:
    """Write the bundle under ``dest/nimbus``. Returns the files written.

    **Refused when the package it builds from has no git revision**, unless
    ``allow_no_revision``. On 2026-11-26 pcstem44 imported a non-editable
    site-packages snapshot: ``git pull`` updated ``~/apps/nimbus``, and the
    bundle was copied from the stale snapshot (the files come from the
    *imported* package, not the checkout). The ``stage-f200`` helper printed
    the checkout's revision, so nothing looked wrong, and the whole morning ran
    old server code. A package with no revision is exactly that case.

    ``port`` defaults to the vendor's own (7002 JEOL, 7001 TFS) rather than to
    a constant, because a bundle staged on the wrong port fails as a connection
    timeout on the control PC -- which reads like the server being down.
    """
    try:
        spec = VENDORS[vendor]
    except KeyError:
        raise ValueError(
            f"unknown vendor {vendor!r}. Known: {', '.join(sorted(VENDORS))}"
        ) from None

    if port is None:
        port = spec.port
    # _UNSET, not None: None is a caller saying "no conda", which is exactly
    # what the Themis needs and must not be overwritten by the JEOL default.
    if env is _UNSET:
        env = spec.default_env
    activate_block, prompt, wheel_prefix = activation(env, python_dir)
    if ed_camera and not spec.supports_ed_camera:
        raise ValueError(
            f"--ed-camera is a JEOL setting and {vendor!r} does not take one: "
            "TFS declares its diffraction camera as a class constant, so there "
            "is nothing to bake into the launcher."
        )

    if sightx_camera and not spec.supports_ed_camera:
        raise ValueError(f"--sightx-camera is a JEOL setting and {vendor!r} does not take one")

    package_root = Path(__file__).resolve().parent.parent
    if not allow_no_revision:
        from ..metadata.provenance import source_revision

        if source_revision() is None:
            raise ValueError(
                f"the package this would stage from, {package_root}, has no git "
                "revision, so it is not a checkout: likely a non-editable install "
                "that `git pull` never reaches (pcstem44, 2026-11-26). Install the "
                "checkout editable (`pip install -e <checkout>`) and check "
                "`python -c \"import nimbus; print(nimbus.__file__)\"` points into "
                "it, or pass --allow-no-revision to stage it anyway.")
    bundle = Path(dest) / "nimbus"
    server_root = bundle / "server" / "nimbus"

    if bundle.exists():
        shutil.rmtree(bundle)

    written: list[Path] = []
    for relative in COMMON_FILES + spec.files:
        source = package_root / relative
        if not source.exists():
            raise FileNotFoundError(f"{source} is missing from the installed package")
        target = server_root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        # copyfile: contents only. Not copy2 -- mtimes from a build machine are
        # noise on the target -- and not copy either: its chmod is refused by
        # an SMB share (EOPNOTSUPP), which is exactly where a bundle is staged
        # for a Windows microscope PC, and permission bits mean nothing there.
        # __pycache__ is never copied because only these paths are.
        shutil.copyfile(source, target)
        written.append(target)

    # Which build this bundle is. The server reports it in ``identify`` and the
    # client compares it with its own: until this existed nothing detected a
    # stale server, and re-staging every session was the only defence.
    written.append(_write_build_stamp(server_root, vendor))

    deps = bundle / "deps"
    deps.mkdir(parents=True, exist_ok=True)
    placeholder = deps / "EXTRACT_THE_PYZMQ_WHEEL_HERE.txt"
    placeholder.write_text(
        "Extract the pyzmq wheel into this folder:\n\n"
        f"    python -m zipfile -e <wheel>.whl {root}\\deps\\\n\n"
        "You want the wheel matching the microscope PC's interpreter — for\n"
        "CPython 3.12 on 64-bit Windows that is cp312 (an abi3 wheel is also\n"
        "correct, and is built against the stable ABI for 3.12 and later).\n"
        "Delete this file afterwards.\n",
        encoding="utf-8",
    )
    written.append(placeholder)

    launcher = bundle / spec.launcher
    launcher.write_text(
        LAUNCHER_TEMPLATE.format(
            root=root, port=port, label=spec.label,
            activate=activate_block, prompt=prompt,
            module=spec.module, dep_import=spec.dep_import,
            dep_hint=spec.dep_hint,
            # JEOL's server requires --model; the TFS server has no such flag,
            # so passing one would make the launcher fail at startup.
            model_flag=f"--model {model} " if model else "",
            start_note=(spec.start_note + " ") if spec.start_note else "",
            ed_camera=_ed_camera_flag(ed_camera) + _sightx_camera_flag(sightx_camera),
        ),
        encoding="utf-8",
        newline="\r\n",
    )
    written.append(launcher)

    readme = bundle / "README.txt"
    readme.write_text(
        README_TEMPLATE.format(
            root=root, launcher=spec.launcher, label=spec.label,
            prompt=prompt, wheel_prefix=wheel_prefix,
            wheel_name=spec.wheel_name,
            underline="=" * len(f"nimbus {spec.label} server bundle"),
            port=port, offline_note=spec.offline_note,
            offline_flag=spec.offline_flag,
        ),
        encoding="utf-8",
        newline="\r\n",
    )
    written.append(readme)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stage the JEOL server files for copying to a microscope PC."
    )
    parser.add_argument("--dest", default=".", help="where to write the bundle")
    parser.add_argument(
        "--vendor",
        default="jeol",
        choices=sorted(VENDORS),
        help=(
            "which instrument's server to stage. 'jeol' is the JEM-F200 server "
            "(PyJEM, port 7002); 'tfs' is the Themis server (comtypes/COM, "
            "port 7001)"
        ),
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "declared instrument model, passed to the server as --model. "
            "Required by the JEOL server (default f200 when --vendor jeol); "
            "the TFS server takes no such flag"
        ),
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="defaults to the vendor's own: 7002 for JEOL, 7001 for TFS",
    )
    parser.add_argument(
        "--env",
        default=None,
        help=(
            "conda environment to activate in the launcher. Defaults to "
            "vjem312 for --vendor jeol and to nothing for --vendor tfs, whose "
            "PC runs a portable WinPython with no conda at all"
        ),
    )
    parser.add_argument(
        "--python-dir",
        default=None,
        help=(
            "directory of a portable interpreter (WinPython) to put first on "
            "PATH instead of activating conda, e.g. "
            r"C:\WPy64-3890\python-3.8.9.amd64. Mutually exclusive with --env"
        ),
    )
    parser.add_argument(
        "--ed-camera",
        default=None,
        help=(
            "the diffraction camera's name on THIS instrument (TVCAM_B on the "
            "F200), baked into the launcher so it need not be typed at every "
            "start. Per-installation: the Detector Service GUI names the kinds "
            "and no PyJEM call can enumerate them. Omit it and the server falls "
            "back to a candidate and warns."
        ),
    )
    parser.add_argument(
        "--sightx-camera",
        default=None,
        help=(
            "the same camera's name in SightX (bottomCCD on the F200), baked into "
            "the launcher. Only needed for `lut-4dstem --camera-cache`"
        ),
    )
    parser.add_argument(
        "--root",
        default=r"D:\nimbus",
        help="where the bundle will live ON THE MICROSCOPE PC",
    )
    parser.add_argument(
        "--allow-no-revision",
        action="store_true",
        help=(
            "stage even when the package has no git revision (not a checkout). "
            "Refused by default: that is how a stale site-packages snapshot was "
            "staged on 2026-11-26 while the checkout had been pulled"
        ),
    )
    args = parser.parse_args(argv)

    # JEOL's server requires --model and has always defaulted to f200 here.
    # Applied per vendor rather than as an argparse default so that `--vendor
    # tfs` does not silently inherit a JEOL model name.
    model = args.model
    if model is None and args.vendor == "jeol":
        model = "f200"

    try:
        written = stage(
            Path(args.dest).expanduser(),
            vendor=args.vendor,
            model=model,
            # None means "the caller said nothing", so the vendor default
            # applies; _UNSET is never reachable from the CLI.
            env=args.env if args.env else VENDORS[args.vendor].default_env,
            python_dir=args.python_dir,
            port=args.port,
            root=args.root,
            ed_camera=args.ed_camera,
            sightx_camera=args.sightx_camera,
            allow_no_revision=args.allow_no_revision,
        )
    except ValueError as exc:
        print(f"refused: {exc}")
        return 2

    spec = VENDORS[args.vendor]
    bundle = Path(args.dest).expanduser() / "nimbus"
    # What the files were copied FROM, not the checkout a helper script sits
    # in: on 2026-11-26 the two differed and only this would have shown it.
    from ..metadata.provenance import source_revision

    package_root = Path(__file__).resolve().parent.parent
    print(f"built from {package_root} at revision {source_revision() or 'NONE'}")
    print(f"staged {len(written)} files in {bundle}")
    for path in written:
        print(f"  {path.relative_to(bundle.parent)}")
    print()
    print(f"Copy the 'nimbus' folder to {args.root} on the microscope PC,")
    print("extract the pyzmq wheel into its deps folder, then run")
    print(f"  {args.root}\\{spec.launcher}")
    print("from the Miniconda Prompt.")
    print(f"Then from the control PC: nimbus check-link --port "
          f"{args.port or spec.port}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
