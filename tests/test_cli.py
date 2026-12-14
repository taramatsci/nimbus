"""The ``nimbus`` command.

Before this existed the only invocation was ``python -m nimbus.tools.acquire``,
which leaks the module path: moving ``tools/`` would have broken every script
and every operator's habit, turning an internal layout decision into a public
interface.

These assert the dispatcher's contract rather than the tools' behaviour, which
is covered in each tool's own file.
"""

from __future__ import annotations

import sys

import pytest

from nimbus.tools.__main__ import COMMANDS, main


def test_every_declared_command_resolves_to_a_real_main():
    """A typo in the table would only surface when somebody ran that command."""
    from importlib import import_module

    for name, (module_name, help_text) in COMMANDS.items():
        module = import_module(module_name)
        assert callable(getattr(module, "main", None)), f"{name} has no main()"
        assert help_text and help_text[0].islower(), (
            f"{name}: help should read as a lowercase phrase, not a sentence"
        )


def test_the_tools_directory_is_covered():
    """A tool added to ``tools/`` and not to the table is unreachable.

    That is the failure this table invites: the tool works, has a ``main()``,
    and simply cannot be run by anybody who does not read the source.
    """
    import importlib
    import pathlib

    import nimbus.tools

    on_disk = {
        p.stem.replace("_", "-")
        for p in pathlib.Path(nimbus.tools.__file__).parent.glob("*.py")
        if not p.stem.startswith("__")
    }
    # Only tools/ modules are held to the on-disk/table invariant; a
    # subcommand living elsewhere (companion) is out of its scope, and
    # test_every_declared_command_resolves_to_a_real_main still imports it.
    declared = {
        name
        for name, (module_name, _help) in COMMANDS.items()
        if module_name.startswith("nimbus.tools.")
    }

    # A helper is part of another command and has no main() of its own; each
    # is named here, so a tool cannot slip out of the table by being called one.
    helpers = {"ed-calibration-fit": "the `fit` action of `nimbus ed-calibration`"}
    for name in helpers:
        module = importlib.import_module("nimbus.tools." + name.replace("-", "_"))
        assert not hasattr(module, "main"), f"{name} has a main(): put it in the table"
    on_disk -= set(helpers)

    assert on_disk == declared, (
        f"tools/ and the command table disagree: only on disk {on_disk - declared}, "
        f"only declared {declared - on_disk}"
    )


def test_bare_invocation_lists_the_commands(capsys):
    """``nimbus`` alone must be useful, not an error.

    Somebody who has just installed the package types the name and nothing
    else; that is the moment to say what exists.
    """
    assert main([]) == 0
    out = capsys.readouterr().out
    for name in COMMANDS:
        assert name in out


def test_help_lists_the_commands(capsys):
    assert main(["--help"]) == 0
    out = capsys.readouterr().out
    assert "acquire" in out and "check-link" in out


def test_an_unknown_command_is_refused(capsys):
    with pytest.raises(SystemExit):
        main(["wibble"])
    assert "invalid choice" in capsys.readouterr().err


def test_arguments_reach_the_subcommand(monkeypatch):
    """Everything after the subcommand belongs to it, untouched."""
    seen = {}

    def fake_main(argv):
        seen["argv"] = argv
        return 0

    monkeypatch.setattr("nimbus.tools.acquire.main", fake_main)
    assert main(["acquire", "--sample-id", "fkf-au-20260820-01", "--shape", "256"]) == 0
    assert seen["argv"] == ["--sample-id", "fkf-au-20260820-01", "--shape", "256"]


def test_the_exit_code_is_passed_through(monkeypatch):
    """A shell script checking ``$?`` must see what the tool decided.

    ``acquire`` uses 1, 2 and 3 for different refusals; collapsing them here
    would make the distinctions unusable.
    """
    monkeypatch.setattr("nimbus.tools.check_link.main", lambda argv: 3)
    assert main(["check-link"]) == 3


def test_subcommand_help_names_the_subcommand(capsys, monkeypatch):
    """``usage: nimbus acquire``, not ``usage: nimbus``.

    argparse derives prog from ``sys.argv[0]``, so without intervention a
    subcommand's help prints a usage line that omits the subcommand — which is
    exactly the line somebody copies into a script.
    """
    monkeypatch.setattr(sys, "argv", ["nimbus", "acquire", "--help"])
    with pytest.raises(SystemExit):
        main(["acquire", "--help"])

    assert "usage: nimbus acquire" in capsys.readouterr().out


def test_sys_argv_is_restored_afterwards(monkeypatch):
    """Rewriting argv[0] must not leak into the caller's process.

    The command is importable and callable in-process, not only as a binary.
    """
    monkeypatch.setattr("nimbus.tools.acquire.main", lambda argv: 0)
    monkeypatch.setattr(sys, "argv", ["original", "acquire"])

    main(["acquire"])
    assert sys.argv[0] == "original"


def test_the_dispatcher_does_not_import_the_tools_eagerly():
    """``nimbus --help`` must not pay for pyzmq, zarr and h5py.

    Four lines of help should not cost a second of imports, and a broken
    optional dependency in one tool should not stop the others being listed.
    """
    import ast
    import pathlib

    import nimbus.tools.__main__ as module

    tree = ast.parse(pathlib.Path(module.__file__).read_text())
    top_level = {
        alias.name.split(".")[0]
        for node in tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in getattr(node, "names", [])
    }
    assert not (top_level & {"nimbus", "zmq", "zarr", "h5py", "numpy"}), (
        f"the dispatcher imports {top_level} at module level; tools must be "
        "loaded lazily inside the subcommand"
    )


def test_companion_help_costs_nothing_to_print():
    import subprocess

    probe = (
        "import sys\n"
        "from nimbus.tools.__main__ import main\n"
        "try:\n"
        "    main(['companion', '--help'])\n"
        "except SystemExit:\n"
        "    pass\n"
        "assert 'fastapi' not in sys.modules, sorted(sys.modules)\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True
    )

    assert done.returncode == 0, done.stderr
    assert "--frames-port" in done.stdout
    assert "usage: nimbus companion" in done.stdout
