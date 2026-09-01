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

from nimbus.tools.stage_server import (
    LAUNCHER_NAME,
    LAUNCHER_NAMES,
    SERVER_FILES,
    VENDOR_FILES,
    stage,
)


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


@pytest.mark.parametrize("vendor", sorted(VENDOR_FILES))
def test_every_listed_file_exists_for_every_vendor(vendor):
    package_root = Path(__import__("nimbus").__file__).parent
    for relative in VENDOR_FILES[vendor]:
        assert (package_root / relative).exists(), f"{relative} moved or was renamed"


# --- the TFS/Themis bundle -----------------------------------------------


def test_the_default_vendor_is_still_jeol(tmp_path):
    """Adding a second vendor must not change what an existing call produces."""
    stage(tmp_path)
    bundle = tmp_path / "nimbus"

    assert (bundle / LAUNCHER_NAME).exists()
    assert (bundle / "deps").is_dir()
    assert (bundle / "server" / "nimbus" / "servers" / "jeol" / "server.py").exists()
    assert not (bundle / "server" / "nimbus" / "servers" / "tfs").exists()
    assert "--port 7002" in (bundle / LAUNCHER_NAME).read_text(encoding="utf-8")


def test_the_themis_bundle_has_exactly_the_files_that_server_needs(tmp_path):
    """Five files, one of which is real code. No lutscan: that is a JEOL scan."""
    stage(tmp_path, vendor="tfs")
    bundle = tmp_path / "nimbus"
    server_root = bundle / "server" / "nimbus"

    staged = sorted(
        str(p.relative_to(server_root)).replace("\\", "/")
        for p in server_root.rglob("*.py")
    )
    assert staged == [
        "__init__.py",
        "servers/__init__.py",
        "servers/runlock.py",
        "servers/tfs/__init__.py",
        "servers/tfs/themis_server.py",
    ]
    assert (bundle / LAUNCHER_NAMES["tfs"]).exists()
    assert (bundle / "README.txt").exists()


def test_the_themis_bundle_carries_no_wheel_folder(tmp_path):
    """The Themis PC already has pyzmq, so a deps folder would be a lie.

    An empty ``deps`` with a "extract the wheel here" note tells the person at
    the instrument to go find a wheel they do not need and cannot download.
    """
    stage(tmp_path, vendor="tfs")
    assert not (tmp_path / "nimbus" / "deps").exists()


def test_the_themis_bundle_is_copied_from_the_installed_package(tmp_path):
    import nimbus.servers.tfs.themis_server as installed

    stage(tmp_path, vendor="tfs")
    server_root = tmp_path / "nimbus" / "server" / "nimbus"
    staged = server_root / "servers" / "tfs" / "themis_server.py"

    assert staged.read_bytes() == Path(installed.__file__).read_bytes()


def test_the_themis_launcher_checks_each_layer_before_the_instrument(tmp_path):
    """Four imports, four messages, all of them before COM is touched.

    This is the flow that was run by hand on the Themis PC: set PYTHONPATH for
    the window, prove pyzmq, numpy and comtypes are importable, prove the
    server module is on the path, and only then start it. numpy is checked
    separately because its *version* matters there — the control PC pickles
    numpy scalars and a numpy 1.x reader cannot unpickle numpy 2.x output.
    """
    stage(tmp_path, vendor="tfs", port=7001, root=r"D:\nimbus")
    launcher = (tmp_path / "nimbus" / LAUNCHER_NAMES["tfs"]).read_text(encoding="utf-8")

    assert launcher.count("|| (") >= 4
    assert "import zmq" in launcher
    assert "import numpy" in launcher
    assert "import comtypes" in launcher
    assert "import nimbus.servers.tfs.themis_server" in launcher

    assert r"set PYTHONPATH=D:\nimbus\server" in launcher
    assert r"D:\nimbus\deps" not in launcher
    assert "python -m nimbus.servers.tfs.themis_server --port 7001" in launcher

    assert "conda activate" not in launcher
    assert "no conda" in launcher
    assert "PyJEM" not in launcher

    checked = launcher.index("import nimbus.servers.tfs.themis_server; print")
    started = launcher.index("python -m nimbus.servers.tfs.themis_server")
    assert checked < started


def test_the_themis_launcher_defaults_to_port_7001(tmp_path):
    stage(tmp_path, vendor="tfs")
    launcher = (tmp_path / "nimbus" / LAUNCHER_NAMES["tfs"]).read_text(encoding="utf-8")
    assert "--port 7001" in launcher


def test_the_themis_launcher_uses_windows_line_endings(tmp_path):
    stage(tmp_path, vendor="tfs")
    raw = (tmp_path / "nimbus" / LAUNCHER_NAMES["tfs"]).read_bytes()
    assert b"\r\n" in raw
    assert b"\n" not in raw.replace(b"\r\n", b"")


def test_the_themis_readme_says_how_to_get_the_files_there(tmp_path):
    """The machine is offline: no pip, no git. The README has to say so."""
    stage(tmp_path, vendor="tfs", root=r"E:\scope")
    readme = (tmp_path / "nimbus" / "README.txt").read_text(encoding="utf-8")

    assert "Themis" in readme
    assert r"E:\scope" in readme
    assert LAUNCHER_NAMES["tfs"] in readme
    assert "numpy" in readme and "2.0" in readme
    assert "nimbus check-link" in readme


def test_the_themis_tree_imports_on_its_own(tmp_path):
    """Only PYTHONPATH set, from an unrelated directory, so ``src/`` cannot help."""
    stage(tmp_path, vendor="tfs")
    server_root = tmp_path / "nimbus" / "server"

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import nimbus.servers.tfs.themis_server as s; print(s.__name__)",
        ],
        cwd=tmp_path,
        env={"PYTHONPATH": str(server_root), "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "nimbus.servers.tfs.themis_server" in result.stdout


def test_restaging_a_different_vendor_replaces_the_bundle(tmp_path):
    """One dest, one bundle. A leftover JEOL server in a Themis bundle is drift."""
    stage(tmp_path)
    stage(tmp_path, vendor="tfs")
    bundle = tmp_path / "nimbus"

    assert not (bundle / "server" / "nimbus" / "servers" / "jeol").exists()
    assert not (bundle / LAUNCHER_NAME).exists()
    assert not (bundle / "deps").exists()


def test_an_unknown_vendor_is_refused(tmp_path):
    with pytest.raises(ValueError):
        stage(tmp_path, vendor="hitachi")


# --- the Themis PC runs Python 3.8.9 --------------------------------------


def _annotation_nodes(tree):
    import ast

    for node in ast.walk(tree):
        if isinstance(node, ast.AnnAssign):
            yield node.annotation
        elif isinstance(node, ast.arg) and node.annotation is not None:
            yield node.annotation
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.returns is not None:
                yield node.returns


@pytest.mark.parametrize("relative", VENDOR_FILES["tfs"])
def test_the_themis_files_parse_as_python_38(relative):
    """That PC has Python 3.8.9, and no way to get another one.

    ``ast.parse(feature_version=(3, 8))`` rejects grammar the 3.8 parser does
    not have — a match statement, most obviously. It is not a full 3.8
    compatibility check and cannot be: it says nothing about ``str.removeprefix``
    or a 3.9-only stdlib argument. It catches the syntax errors, which are the
    ones that stop the file from loading at all.
    """
    import ast

    source = Path("src/nimbus") / relative
    tree = ast.parse(source.read_text(), feature_version=(3, 8))

    assert not [node for node in ast.walk(tree) if isinstance(node, ast.Match)]


@pytest.mark.parametrize("relative", VENDOR_FILES["tfs"])
def test_the_themis_files_postpone_annotations_if_they_need_to(relative):
    """``dict[str, int]`` and ``int | None`` are evaluated at def time on 3.8.

    Both parse fine on 3.8 — they are ordinary expressions — and both raise at
    import: ``TypeError: 'type' object is not subscriptable``, and the same for
    ``|``. ``from __future__ import annotations`` turns every annotation into a
    string and the problem disappears. So the rule is not "don't write them",
    it is "if you write them, the file must have the future import".
    """
    import ast

    source = Path("src/nimbus") / relative
    tree = ast.parse(source.read_text())

    builtin_generics = {"list", "dict", "set", "tuple", "frozenset", "type"}
    modern = []
    for annotation in _annotation_nodes(tree):
        for node in ast.walk(annotation):
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
                modern.append("PEP 604 union (X | Y)")
            elif (
                isinstance(node, ast.Subscript)
                and isinstance(node.value, ast.Name)
                and node.value.id in builtin_generics
            ):
                modern.append(f"builtin generic ({node.value.id}[...])")

    if not modern:
        return

    postponed = any(
        isinstance(node, ast.ImportFrom)
        and node.module == "__future__"
        and any(alias.name == "annotations" for alias in node.names)
        for node in tree.body
    )
    assert postponed, (
        f"{relative} uses {sorted(set(modern))} in annotations but has no "
        "`from __future__ import annotations`. It is copied onto a Python 3.8 "
        "microscope PC, where that raises TypeError at import."
    )
