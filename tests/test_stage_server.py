"""The bundle that gets copied onto a microscope PC.

Its whole purpose is to be correct on a machine nobody can debug remotely, so
the things worth asserting are the ones that fail *there*: a missing file, a
stale copy, bytecode from the wrong platform, or a tree that does not import.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

import nimbus.tools.stage_server

from nimbus.tools.stage_server import LAUNCHER_NAME, SERVER_FILES, stage


def test_the_bundle_has_exactly_the_files_the_server_needs(tmp_path):
    stage(tmp_path)
    bundle = tmp_path / "nimbus"

    assert sorted(p.name for p in (bundle / "server" / "nimbus").rglob("*.py")) == [
        "__init__.py",
        "__init__.py",
        "__init__.py",
        # Beam positions for the MDP lookup-table scan. In the bundle because
        # the server uses it, and the server imports nothing from the rest of
        # nimbus — anything it needs has to travel with it.
        "lutscan.py",
        "runlock.py",
        "server.py",
        # The watchdog's status/stop port, on its own thread (2026-12-01).
        "watch.py",
        # The message format both ends share (wire 2.0).
        "wirecodec.py",
    ]
    assert (bundle / LAUNCHER_NAME).exists()
    assert (bundle / "deps").is_dir()


def test_the_staged_tree_imports_on_its_own(tmp_path):
    """The check that matters: does it work with only PYTHONPATH set?

    Run in a subprocess from an unrelated working directory, so the repo's own
    ``src/`` cannot satisfy the import and make a broken bundle look fine.
    """
    stage(tmp_path)
    server_root = tmp_path / "nimbus" / "server"

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import nimbus.servers.jeol.server as s; print(s._MODELS)",
        ],
        cwd=tmp_path,
        env={"PYTHONPATH": str(server_root), "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "f200" in result.stdout


def test_the_bundle_is_copied_from_the_installed_package_not_a_checked_in_copy(tmp_path):
    """No second source of truth.

    A ``deploy/`` folder with its own ``server.py`` goes stale the first time
    someone fixes the real one and forgets it — and the USB stick then carries
    a version that is quietly behind with nothing to say so. The bundle is
    generated, so it cannot be older than the code it came from.
    """
    import nimbus.servers.jeol.server as installed

    stage(tmp_path)
    staged = tmp_path / "nimbus" / "server" / "nimbus" / "servers" / "jeol" / "server.py"

    assert staged.read_bytes() == Path(installed.__file__).read_bytes()

    # And there is no committed duplicate anywhere in the repo.
    repo = Path(__file__).resolve().parent.parent
    copies = [
        p
        for p in repo.rglob("server.py")
        if "jeol" in p.parts and ".git" not in p.parts and "scratchpad" not in str(p)
    ]
    assert len(copies) == 1, f"more than one jeol/server.py in the repo: {copies}"


def test_no_bytecode_or_platform_junk_travels(tmp_path):
    """``__pycache__`` from the build machine is useless on the target.

    It happened while staging this by hand: macOS-compiled ``.pyc`` files were
    copied into a bundle bound for Windows. Harmless, but it is noise in a
    place where the person reading it cannot ask anyone what it is for.
    """
    stage(tmp_path)
    bundle = tmp_path / "nimbus"

    assert not list(bundle.rglob("__pycache__"))
    assert not list(bundle.rglob("*.pyc"))
    assert not list(bundle.rglob(".DS_Store"))


def test_the_launcher_carries_the_declared_model_and_paths(tmp_path):
    stage(tmp_path, model="arm200f", port=7005, env="vjem311", root=r"E:\scope")
    launcher = (tmp_path / "nimbus" / LAUNCHER_NAME).read_text(encoding="utf-8")

    assert "--model arm200f" in launcher
    assert "--port 7005" in launcher
    assert "conda activate vjem311" in launcher
    assert r"set PYTHONPATH=E:\scope\deps;E:\scope\server" in launcher


def test_the_launcher_checks_each_layer_separately(tmp_path):
    """Three imports, three messages.

    One traceback from the server could be pyzmq, PyJEM or the file layout, and
    each is fixed by a different person. Separating them is the difference
    between a diagnosis and a guess.
    """
    stage(tmp_path)
    launcher = (tmp_path / "nimbus" / LAUNCHER_NAME).read_text(encoding="utf-8")

    assert launcher.count("|| (") >= 3
    assert "import zmq" in launcher
    assert "import PyJEM" in launcher
    assert "import nimbus.servers.jeol.server" in launcher
    # And it must say where to run it: `conda activate` fails in a plain cmd,
    # which is what double-clicking from Explorer gives you.
    assert "MINICONDA PROMPT" in launcher.upper()


def test_the_launcher_uses_windows_line_endings(tmp_path):
    """A .cmd with bare LF endings misbehaves on older Windows shells."""
    stage(tmp_path)
    raw = (tmp_path / "nimbus" / LAUNCHER_NAME).read_bytes()
    assert b"\r\n" in raw
    assert b"\n" not in raw.replace(b"\r\n", b"")


def test_restaging_replaces_rather_than_accumulates(tmp_path):
    """A stale file left behind is exactly the drift this tool exists to avoid."""
    stage(tmp_path)
    stray = tmp_path / "nimbus" / "server" / "nimbus" / "servers" / "leftover.py"
    stray.write_text("# from an older bundle\n")

    stage(tmp_path)
    assert not stray.exists()


def test_every_listed_file_actually_exists_in_the_package():
    """Guards the manifest against a rename in the package it copies from."""
    package_root = Path(__import__("nimbus").__file__).parent
    for relative in SERVER_FILES:
        assert (package_root / relative).exists(), f"{relative} moved or was renamed"


def test_ed_camera_is_baked_into_the_launcher(tmp_path):
    """Declared once at staging rather than typed at every start.

    The camera's name is per-installation and no PyJEM call can enumerate it —
    ``get_attached_detector()`` returns ADF1 scan detectors — so somebody has to
    say it. Better the person building the bundle, once, than the operator every
    morning: the one who forgets gets a server that falls back to a guess.
    """
    from nimbus.tools.stage_server import LAUNCHER_NAME, stage

    stage(tmp_path, model="f200", ed_camera="TVCAM_B")
    launcher = (tmp_path / "nimbus" / LAUNCHER_NAME).read_text()
    assert "--ed-camera TVCAM_B" in launcher
    # %* must still follow it, so a one-off override on the command line wins.
    assert launcher.index("--ed-camera") < launcher.index("%*")


def test_omitting_ed_camera_leaves_the_launcher_as_it_was(tmp_path):
    from nimbus.tools.stage_server import LAUNCHER_NAME, stage

    stage(tmp_path, model="f200")
    launcher = (tmp_path / "nimbus" / LAUNCHER_NAME).read_text()
    assert "--ed-camera" not in launcher
    assert "--model f200 --port 7002 %*" in launcher


# --- vendors -------------------------------------------------------------
#
# stage-server was JEOL-only: it staged servers/jeol, checked for PyJEM and ran
# the wrong module. The Themis server has the same property that makes a copied
# bundle work — the same two internal imports, servers.runlock and wirecodec — so the only real
# differences are which files travel and what the launcher checks.


def test_the_tfs_bundle_carries_the_themis_server_and_not_the_jeol_one(tmp_path):
    from nimbus.tools.stage_server import stage

    stage(tmp_path, vendor="tfs")
    staged = {
        str(p.relative_to(tmp_path / "nimbus" / "server" / "nimbus"))
        for p in (tmp_path / "nimbus" / "server").rglob("*.py")
    }
    assert "servers/tfs/themis_server.py" in staged
    assert {"servers/runlock.py", "servers/wirecodec.py"} <= staged, "what both import"
    assert not any("jeol" in p for p in staged)
    # lutscan carries MDP beam positions. JEOL only — the TFS server has no MDP
    # and never imports it, so shipping it would be cargo.
    assert not any("lutscan" in p for p in staged)


def test_the_tfs_launcher_checks_comtypes_not_pyjem(tmp_path):
    """Each vendor's dependency check is fixed by a different person, which is
    why they run separately and before the server starts."""
    from nimbus.tools.stage_server import VENDORS, stage

    stage(tmp_path, vendor="tfs")
    launcher = (tmp_path / "nimbus" / VENDORS["tfs"].launcher).read_text()
    assert "import comtypes" in launcher
    assert "PyJEM" not in launcher
    assert "python -m nimbus.servers.tfs.themis_server" in launcher


def test_the_tfs_launcher_passes_no_model_flag(tmp_path):
    """The JEOL server requires --model; the TFS server has no such argument,
    so passing one would make the launcher fail at startup."""
    from nimbus.tools.stage_server import VENDORS, stage

    stage(tmp_path, vendor="tfs")
    launcher = (tmp_path / "nimbus" / VENDORS["tfs"].launcher).read_text()
    assert "--model" not in launcher


def test_each_vendor_defaults_to_its_own_port(tmp_path):
    """A bundle staged on the wrong port fails as a connection timeout on the
    control PC, which reads like the server being down."""
    from nimbus.tools.stage_server import VENDORS, stage

    for vendor, expected in (("jeol", 7002), ("tfs", 7001)):
        target = tmp_path / vendor
        stage(target, vendor=vendor, model="f200" if vendor == "jeol" else None)
        launcher = (target / "nimbus" / VENDORS[vendor].launcher).read_text()
        assert f"--port {expected}" in launcher


def test_ed_camera_is_refused_for_tfs(tmp_path):
    """It is a JEOL setting: TFS declares its camera as a class constant."""
    import pytest

    from nimbus.tools.stage_server import stage

    with pytest.raises(ValueError, match="JEOL setting"):
        stage(tmp_path, vendor="tfs", ed_camera="BM-Ceta")


def test_an_unknown_vendor_is_refused(tmp_path):
    import pytest

    from nimbus.tools.stage_server import stage

    with pytest.raises(ValueError, match="unknown vendor"):
        stage(tmp_path, vendor="nikon")


def test_every_vendor_stages_files_that_exist(tmp_path):
    """The bundle copies from the installed package, so a renamed module shows
    up here rather than as an ImportError on the microscope PC."""
    from nimbus.tools.stage_server import VENDORS, stage

    for vendor in VENDORS:
        stage(tmp_path / vendor, vendor=vendor,
              model="f200" if vendor == "jeol" else None)


#: The oldest Python a staged bundle must run on.
#:
#: **The microscope PC is not the control PC.** The package declares
#: ``requires-python = ">=3.10"``, but that governs the pip install, and a
#: bundle is never pip-installed — it is copied files run off ``PYTHONPATH`` on
#: a machine whose Python is whatever the vendor left there. The Themis control
#: PC runs WinPython WPy64-3890, i.e. **3.8**, and the F200's is no newer.
#:
#: Nothing else enforces this. A ``match`` statement in a server would pass
#: every test on the development machine and fail on the instrument, at the
#: point where the cost of a failed import is a booked session.
BUNDLE_PYTHON = (3, 8)


def test_every_staged_file_parses_on_the_oldest_supported_python():
    import ast

    from nimbus.tools.stage_server import COMMON_FILES, VENDORS

    package_root = Path(nimbus.tools.stage_server.__file__).resolve().parent.parent
    for vendor, spec in VENDORS.items():
        for relative in COMMON_FILES + spec.files:
            source = (package_root / relative).read_text()
            try:
                ast.parse(source, feature_version=BUNDLE_PYTHON)
            except SyntaxError as exc:  # pragma: no cover - the failure IS the point
                raise AssertionError(
                    f"{relative} ({vendor} bundle) needs Python newer than "
                    f"{'.'.join(map(str, BUNDLE_PYTHON))}: line {exc.lineno}: "
                    f"{exc.msg}. The microscope PC cannot be upgraded to suit "
                    f"the code — the code has to suit it."
                ) from None


def test_the_servers_defer_their_annotations():
    """``from __future__ import annotations`` is what makes modern typing
    syntax safe on an old interpreter: annotations become strings and are never
    evaluated. Without it, ``dict | None`` in a signature is a runtime
    TypeError on 3.9 and earlier."""
    from nimbus.tools.stage_server import COMMON_FILES, VENDORS

    package_root = Path(nimbus.tools.stage_server.__file__).resolve().parent.parent
    for vendor, spec in VENDORS.items():
        for relative in COMMON_FILES + spec.files:
            source = (package_root / relative).read_text()
            if "->" not in source and ": " not in source:
                continue  # a bare package marker annotates nothing
            if "import" not in source:
                continue
            if "def " not in source:
                continue
            assert "from __future__ import annotations" in source, (
                f"{relative} ({vendor} bundle) has annotated functions but does "
                "not defer annotations, so it may fail on the microscope PC's "
                "older Python"
            )


# --- activation ----------------------------------------------------------
#
# The Themis PC runs a portable WinPython with wheels extracted into it and no
# conda on PATH. `--vendor tfs` inherited the JEOL default of `conda activate
# vjem312`, so the launcher failed at its first line — before any import check
# could say why.


def test_the_tfs_launcher_does_not_activate_conda_by_default(tmp_path):
    from nimbus.tools.stage_server import VENDORS, stage

    stage(tmp_path, vendor="tfs")
    launcher = (tmp_path / "nimbus" / VENDORS["tfs"].launcher).read_text()
    assert "conda activate" not in launcher
    assert "vjem312" not in launcher


def test_the_jeol_launcher_still_activates_conda(tmp_path):
    """The JEOL PC does have Miniconda, and that must not regress."""
    from nimbus.tools.stage_server import VENDORS, stage

    stage(tmp_path, vendor="jeol", model="f200")
    launcher = (tmp_path / "nimbus" / VENDORS["jeol"].launcher).read_text()
    assert "call conda activate vjem312" in launcher


def test_a_portable_interpreter_is_put_on_path_not_activated(tmp_path):
    """WinPython has nothing to activate: prepending to PATH is the whole of
    it, which is why the block has no error branch."""
    from nimbus.tools.stage_server import VENDORS, stage

    home = r"C:\WPy64-3890\python-3.8.9.amd64"
    stage(tmp_path, vendor="tfs", python_dir=home)
    launcher = (tmp_path / "nimbus" / VENDORS["tfs"].launcher).read_text()
    assert f"set PATH={home};{home}\\Scripts;%PATH%" in launcher
    assert "conda" not in launcher


def test_env_and_python_dir_together_are_refused(tmp_path):
    import pytest

    from nimbus.tools.stage_server import stage

    with pytest.raises(ValueError, match="not both"):
        stage(tmp_path, vendor="tfs", env="x", python_dir="y")


def test_each_vendor_names_a_wheel_matching_its_interpreter(tmp_path):
    """An abi3 wheel built for 3.12 does not load on WinPython 3.8, and the
    failure is an import error with no hint that the tag is the cause."""
    from nimbus.tools.stage_server import stage

    stage(tmp_path / "j", vendor="jeol", model="f200")
    assert "cp312" in (tmp_path / "j" / "nimbus" / "README.txt").read_text()

    stage(tmp_path / "t", vendor="tfs")
    assert "cp38" in (tmp_path / "t" / "nimbus" / "README.txt").read_text()


def test_the_readme_is_written_for_every_vendor(tmp_path):
    """It was not: an orphaned {env} placeholder raised KeyError after the
    launcher had already been written, leaving a bundle with no instructions."""
    from nimbus.tools.stage_server import VENDORS, stage

    for vendor in VENDORS:
        target = tmp_path / vendor
        stage(target, vendor=vendor, model="f200" if vendor == "jeol" else None)
        readme = target / "nimbus" / "README.txt"
        assert readme.exists(), f"{vendor} bundle has no README"
        assert "{" not in readme.read_text(), "an unfilled placeholder survived"


def test_staging_works_on_a_share_that_refuses_chmod(tmp_path, monkeypatch):
    """The bundle goes to an SMB share the Windows microscope PC mounts, and
    such a share refuses chmod (EOPNOTSUPP). Staging copies contents only."""
    import errno
    import os

    def refuse(*args, **kwargs):
        raise OSError(errno.EOPNOTSUPP, "Operation not supported")

    monkeypatch.setattr(os, "chmod", refuse)
    stage(tmp_path)
    assert (tmp_path / "nimbus" / "server").is_dir()


def test_a_package_with_no_git_revision_is_refused(tmp_path, monkeypatch):
    """2026-11-26: pcstem44 imported a site-packages snapshot with no revision;
    the checkout was pulled, the bundle was copied from the stale snapshot."""
    import nimbus.metadata.provenance as provenance

    monkeypatch.setattr(provenance, "source_revision", lambda: None)
    with pytest.raises(ValueError, match="no git revision"):
        stage(tmp_path)
    assert not (tmp_path / "nimbus").exists()
    stage(tmp_path, allow_no_revision=True)
    assert (tmp_path / "nimbus" / "server").is_dir()


def test_the_cli_names_the_package_it_builds_from(tmp_path, monkeypatch, capsys):
    import nimbus.metadata.provenance as provenance
    from nimbus.tools.stage_server import main

    monkeypatch.setattr(provenance, "source_revision", lambda: "abc1234")
    assert main(["--dest", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "built from " in out and "at revision abc1234" in out

    monkeypatch.setattr(provenance, "source_revision", lambda: None)
    assert main(["--dest", str(tmp_path)]) == 2
    assert "refused:" in capsys.readouterr().out
    assert main(["--dest", str(tmp_path), "--allow-no-revision"]) == 0
    assert "at revision NONE" in capsys.readouterr().out


# --- legacy microscope PCs (2026-12-01) ---------------------------------------------------


@pytest.mark.parametrize("vendor", ["jeol", "tfs"])
def test_every_staged_file_parses_as_python_3_8(tmp_path, vendor):
    """Windows 7 runs no Python past 3.8, and the Themis PC is 3.8.9.

    The grammar only, as far as CPython's ``feature_version`` checks it:
    ``match``, ``except*``, ``type X = ...`` and the like fail here in a
    second, on every run, instead of on a microscope PC. It does not catch
    everything (parenthesised context managers pass, checked 2026-12-01). The
    CI ``server-bundle`` job runs both bundles under a real 3.8 for the rest:
    that syntax, a newer stdlib call, ``list[int]`` evaluated at runtime.
    """
    import ast

    stage(tmp_path, vendor=vendor)
    files = sorted((tmp_path / "nimbus" / "server").rglob("*.py"))
    assert files
    for path in files:
        source = path.read_text(encoding="utf-8")
        try:
            ast.parse(source, filename=str(path), feature_version=(3, 8))
        except SyntaxError as exc:
            pytest.fail(f"{path.name} is not Python 3.8: line {exc.lineno}: {exc.msg}")
