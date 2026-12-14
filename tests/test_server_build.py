"""Detecting a stale instrument server: build stamp, routes, and the client's check."""

from __future__ import annotations

import ast
import json
import pathlib
import warnings

import pytest

from nimbus.microscopes.server_build import (
    ALWAYS_ALLOWED,
    StaleServerError,
    StaleServerWarning,
    read_server_build,
)
from nimbus.servers.runlock import BUILD_FILE, dispatch_routes, server_build

SRC = pathlib.Path(__file__).resolve().parent.parent / "src" / "nimbus"


def _jeol_routes():
    from nimbus.servers.jeol import server

    return set(dispatch_routes(server._dispatch))


def _tfs_routes():
    from nimbus.servers.tfs import themis_server

    return set(dispatch_routes(themis_server._dispatch))


def _client_calls(*paths):
    """Every literal instruction a client sends with ``self._call("...")``."""
    names = set()
    for path in paths:
        for node in ast.walk(ast.parse(path.read_text())):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "_call" and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)):
                names.add(node.args[0].value)
    return names


# --- the servers say what they handle --------------------------------------------


def test_both_servers_report_their_routes_including_identify():
    jeol, tfs = _jeol_routes(), _tfs_routes()
    assert {"identify", "get_optics_state", "park_beam", "acquire_beam_image"} <= jeol
    assert "identify" in tfs


def test_every_instruction_the_jeol_client_sends_is_one_the_server_handles():
    """The static half of the check the client makes at run time."""
    sent = _client_calls(*(SRC / "microscopes" / "jeol").glob("*.py"))
    missing = sent - _jeol_routes() - ALWAYS_ALLOWED
    assert not missing, f"the JEOL client sends instructions its server lacks: {sorted(missing)}"


def test_every_instruction_the_tfs_client_sends_is_one_the_server_handles():
    sent = _client_calls(*(SRC / "microscopes" / "tfs").glob("*.py"))
    missing = sent - _tfs_routes() - ALWAYS_ALLOWED
    assert not missing, f"the TFS client sends instructions its server lacks: {sorted(missing)}"


# --- the build stamp ---------------------------------------------------------------


def test_staging_stamps_the_bundle_and_the_staged_server_reports_it(tmp_path):
    import subprocess
    import sys

    from nimbus.tools.stage_server import stage

    written = stage(tmp_path, vendor="jeol", model="f200")
    (stamp,) = [p for p in written if p.name == BUILD_FILE]
    build = json.loads(stamp.read_text())
    from nimbus import __version__

    assert build["version"] == __version__ and build["vendor"] == "jeol"
    assert "staged_utc" in build and "revision" in build

    # The copied runlock, run from the bundle, reads the stamp -- not git.
    server_root = tmp_path / "nimbus" / "server"
    out = subprocess.run(
        [sys.executable, "-I", "-c",
         "import sys, json; sys.path.insert(0, sys.argv[1]);"
         "from nimbus.servers.runlock import server_build; print(json.dumps(server_build()))",
         str(server_root)],
        capture_output=True, text=True, check=True,
    )
    reported = json.loads(out.stdout)
    assert reported["source"] == "bundle"
    assert reported["revision"] == build["revision"]


def test_a_checkout_server_reports_its_git_revision():
    build = server_build()
    assert build["source"] in ("git", "bundle", "unknown")
    if build["source"] == "git":
        assert build["revision"]


# --- the client's check ---------------------------------------------------------------


def test_a_server_without_build_reporting_is_older_than_this_client():
    build = read_server_build({"model": "f200"})
    (problem,) = build.problems()
    assert "predates build reporting" in problem and "stage-server" in problem


def test_a_matching_server_raises_nothing():
    client = read_server_build(None)
    build = read_server_build({"server_build": {"version": client.client_version,
                                                "revision": client.client_revision},
                               "routes": ["identify"]})
    if client.client_revision and not client.client_revision.endswith("-dirty"):
        assert build.problems() == []


def test_a_different_revision_is_named():
    build = read_server_build({"server_build": {"version": "2.0.0", "revision": "0000000"},
                               "routes": ["identify"]})
    assert any("0000000" in p and "stage-server" in p for p in build.problems())


def test_an_instruction_the_server_lacks_is_refused_before_it_is_sent():
    from nimbus.microscopes.jeol.f200 import F200Microscope

    sent = []

    class Transport:
        def send(self, msg):
            sent.append(msg["type"])
            return {"reply_message": "ok", "reply_data": None}

    scope = F200Microscope.__new__(F200Microscope)
    scope._transport = Transport()
    scope.server_build = read_server_build({"server_build": {"revision": "abc1234"},
                                            "routes": ["identify", "get_stage_pos"]})
    with pytest.raises(StaleServerError, match="get_optics_state.*older than this client"):
        scope.get_optics_state()
    assert sent == []  # nothing reached the instrument
    scope._call("acquire_lock")  # ownership is always allowed
    assert sent == ["acquire_lock"]


def test_an_old_tfs_server_is_warned_about_at_connect():
    from nimbus.microscopes.tfs.base import TFSMicroscopeBase

    class OldServer:
        def send(self, msg):
            return {"reply_message": "Unknown instruction: identify", "reply_data": None}

    scope = TFSMicroscopeBase(OldServer())
    with pytest.warns(StaleServerWarning, match="predates build reporting"):
        scope.check_server_build()
    # Without a route list nothing is refused: the old server answers as before.
    assert scope.server_build.routes is None


def test_check_link_shows_both_revisions_and_fails_a_stale_server():
    from nimbus.tools.check_link import _server_build

    class Old:
        def send(self, msg):
            return {"reply_message": "ok", "reply_data": {"model": "f200"}}

    check = _server_build(Old())
    assert not check.ok and "stage-server" in check.remedy
    assert any(line.startswith("client : nimbus") for line in check.extra)


def test_a_client_with_no_revision_is_named():
    """2026-11-26: pcstem44 ran a site-packages snapshot; the client's revision was
    null, so the revision comparison needed both sides and said nothing."""
    from nimbus.microscopes.server_build import CLIENT_NO_REVISION, ServerBuild

    build = ServerBuild(build={"version": "2.1.0", "revision": "abc1234"},
                        routes=frozenset({"identify"}), client_version="2.1.0",
                        client_revision=None)
    assert CLIENT_NO_REVISION in build.problems()
    assert "pip install -e" in CLIENT_NO_REVISION
