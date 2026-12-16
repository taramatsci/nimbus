"""Bring-up check for the control PC → microscope PC link.

The deployment is two machines and an isolated cable:

    JEOL PC (Windows)                 control PC (Linux)
    PyJEM, TEM Center, FEMTUS         nimbus, Kadi, MinIO client
    server.py + runlock.py            NIC 1 ─── private link ─── (no gateway)
    no route to the institute net     NIC 2 ─── institute network

When something does not work on a link like that, "it didn't connect" is not a
useful answer, because five different things can produce it: no cable or wrong
NIC, a firewall, the server not running, PyJEM not responding, or the
instrument being held by someone else. Each needs a different person to fix it.

So this walks the layers in order and reports **each one separately**, stopping
at the first that fails, because every later check would fail for the same
reason and reporting five failures for one cause is how bring-up turns into
guesswork.

Read-only throughout: it resolves, connects, pings, identifies, asks who holds
the lock, and reads state. It sets nothing and moves nothing, so it is safe to
run against an instrument someone else is using — it will say so.

    nimbus check-link
    nimbus check-link --host <microscope-pc-address> --port 7002
"""

from __future__ import annotations

import argparse
import os
import socket
import time
from dataclasses import dataclass, field
from typing import Any

from ..microscopes.transport import HOST_ENV_VAR


@dataclass
class Check:
    """One layer, and what it found."""

    name: str
    ok: bool
    detail: str = ""
    #: Who fixes it, when it fails. Naming this is most of the value: a
    #: firewall rule and a dead PyJEM look identical from here otherwise.
    remedy: str = ""
    extra: list[str] = field(default_factory=list)


def _resolve(host: str) -> Check:
    try:
        infos = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        return Check(
            "resolve host",
            False,
            f"{host!r} does not resolve: {exc}",
            "Use the microscope PC's IP address on the private link rather "
            "than a name — an isolated segment usually has no DNS.",
        )
    addresses = sorted({info[4][0] for info in infos})
    return Check("resolve host", True, f"{host} -> {', '.join(addresses)}")


def _tcp(host: str, port: int, timeout_s: float) -> Check:
    started = time.monotonic()
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            pass
    except OSError as exc:
        return Check(
            "TCP reachable",
            False,
            f"cannot open {host}:{port} — {exc}",
            "In order: is the cable in the right NIC; are both ends on the "
            "same subnet with static addresses; is the server running; and on "
            "Windows, does the firewall allow inbound TCP on this port? A "
            "refused connection means the host is up and nothing is "
            "listening; a timeout usually means the packet never arrived.",
        )
    elapsed = (time.monotonic() - started) * 1000
    return Check("TCP reachable", True, f"{host}:{port} in {elapsed:.0f} ms")


def _rpc(host: str, port: int, timeout_ms: int) -> tuple[Check, Any]:
    """Ping over ZMQ, and hand back the transport for the later checks."""
    from ..microscopes.tfs.transport import ZMQTransport

    try:
        transport = ZMQTransport(host=host, port=port, connect_timeout_ms=timeout_ms)
    except ConnectionError as exc:
        return (
            Check(
                "server responds",
                False,
                str(exc),
                "The port accepted a connection but nothing answered the "
                "ping in this client's format. The server may be from before "
                "wire 2.0 (re-stage it), something else may be listening on "
                "this port, or the server is wedged — check its console on the "
                "microscope PC.",
            ),
            None,
        )
    return Check("server responds", True, "ping acknowledged"), transport


def _identify(transport: Any) -> Check:
    reply = transport.send({"type": "identify"})
    info = reply.get("reply_data") or {}
    if not info:
        return Check(
            "instrument identifies",
            False,
            f"empty identify reply: {reply!r}",
            "The server is running but returned nothing. It may have started "
            "before PyJEM was available.",
        )

    gun = info.get("gun_type")
    lines = [
        f"model    : {info.get('model')!r}",
        f"gun type : {gun!r}",
        f"offline  : {info.get('offline')!r}",
    ]
    if info.get("gun_type_error"):
        lines.append(f"gun read FAILED: {info['gun_type_error']}")

    # What the instrument says it actually has. Worth showing here rather than
    # only at the point of failure: an operator checking the link before a long
    # run wants to know the spectrometer is in *now*, not after the beam has
    # been taken and a survey rastered.
    declared = info.get("capabilities") or {}
    present = declared.get("present") or {}
    if present:
        lines.append("")
        lines.append("capabilities")
        for name in sorted(present):
            value = present[name]
            mark = {True: "yes", False: "NO", None: "unknown"}[value]
            lines.append(f"  {name:<26} {mark}")
        for name, reason in sorted((declared.get("undetermined") or {}).items()):
            lines.append(f"  {name:<26} - {reason}")
    else:
        lines.append("")
        lines.append("capabilities  : not declared by this server")
        lines.append("  (a server predating capability negotiation; every")
        lines.append("   capability reads as unknown and nothing is refused)")

    if info.get("offline"):
        lines.append("")
        lines.append("NOTE: the server is in --offline mode, so every value")
        lines.append("below is a PyJEM stub and not this instrument.")

    ok = gun is not None or bool(info.get("offline"))
    return Check(
        "instrument identifies",
        ok,
        f"{info.get('model')}",
        "" if ok else "PyJEM answered but could not read the gun — check TEM "
        "Center is running and the server has permission to talk to it.",
        extra=lines,
    )


def _server_build(transport: Any) -> Check:
    """Is the server the same build as this client? Nothing used to say."""
    from ..microscopes.server_build import RESTAGE, read_server_build

    reply = transport.send({"type": "identify"})
    info = reply.get("reply_data") if str(reply.get("reply_message")) == "ok" else None
    build = read_server_build(info)
    problems = build.problems()
    lines = [
        f"server : nimbus {build.server_version or '?'} {build.server_revision or '(no revision)'}"
        + (f"  staged {build.build.get('staged_utc')}" if build.build and
           build.build.get("staged_utc") else ""),
        f"client : nimbus {build.client_version} {build.client_revision or '(no revision)'}",
    ]
    if build.routes is not None:
        lines.append(f"routes : {len(build.routes)} instructions handled")
    lines += [f"NOTE: {p}" for p in problems]
    return Check(
        "server is current",
        not problems,
        build.server_revision or "unknown",
        "" if not problems else RESTAGE[0].upper() + RESTAGE[1:] + ".",
        extra=lines,
    )


def _lock(transport: Any) -> Check:
    reply = transport.send({"type": "lock_status"})
    holder = (reply.get("reply_data") or {}) if isinstance(reply.get("reply_data"), dict) else {}
    owner = holder.get("client_id") or holder.get("owner")
    if owner:
        return Check(
            "instrument free",
            False,
            f"held by {owner}",
            "Someone else owns the instrument. This is a scheduling problem, "
            "not a fault — the lease expires on its own.",
        )
    return Check("instrument free", True, "no run lock held")


def _state(transport: Any) -> Check:
    reply = transport.send({"type": "get_instrument_state"})
    state = reply.get("reply_data") or {}
    unavailable = dict(state.pop("_unavailable", {}) or {})
    readable = sorted(k for k, v in state.items() if v is not None)

    lines = [f"{len(readable)} readable, {len(unavailable)} unavailable"]
    for name in readable:
        lines.append(f"  {name:24} = {state[name]!r}")
    for name, reason in sorted(unavailable.items()):
        lines.append(f"  {name:24} - {reason}")

    return Check(
        "state readable",
        bool(readable),
        f"{len(readable)} field(s)",
        "" if readable else "Every accessor failed. PyJEM is reachable but "
        "not talking to the instrument.",
        extra=lines,
    )


def run_checks(host: str, port: int, timeout_ms: int = 2000) -> list[Check]:
    """Walk the layers, stopping at the first failure."""
    checks = [_resolve(host)]
    if not checks[-1].ok:
        return checks

    checks.append(_tcp(host, port, timeout_ms / 1000.0))
    if not checks[-1].ok:
        return checks

    rpc, transport = _rpc(host, port, timeout_ms)
    checks.append(rpc)
    if transport is None:
        return checks

    try:
        for probe in (_identify, _server_build, _lock, _state):
            try:
                checks.append(probe(transport))
            except Exception as exc:  # noqa: BLE001 - a failure is the finding
                checks.append(
                    Check(probe.__name__.strip("_"), False, f"{type(exc).__name__}: {exc}")
                )
    finally:
        # Release rather than leave a lease behind: this is a diagnostic, and a
        # check that locks the instrument it was run to test would be its own
        # worst finding.
        try:
            transport.close()
        except Exception:
            pass
    return checks


def format_report(checks: list[Check], host: str, port: int) -> str:
    lines = [f"nimbus link check -> {host}:{port}", "=" * 58, ""]
    for check in checks:
        lines.append(f"[{'ok' if check.ok else 'FAIL'}] {check.name}")
        if check.detail:
            lines.append(f"       {check.detail}")
        lines.extend(f"       {line}" for line in check.extra)
        if not check.ok and check.remedy:
            lines.append("")
            lines.append(f"       -> {check.remedy}")
        lines.append("")

    failed = [c for c in checks if not c.ok]
    lines.append("=" * 58)
    if failed:
        lines.append(f"STOPPED at: {failed[0].name}")
        lines.append("Later layers were not tried — they would fail for the")
        lines.append("same reason and tell you nothing new.")
    else:
        lines.append("All layers passed. The control PC can drive the microscope.")
    return "\n".join(lines)


def session_report() -> str:
    """What this session is configured to record, and where it will land.

    Reported by ``check-link`` because that is what gets run before a session.
    Every one of these fails **silently and late** when unset: an archive with
    no operator cannot be attributed afterwards, and a material list nobody
    loaded refuses a colleague's registered material with a message about the
    wrong thing. Somebody noticing at bring-up is worth far more than any of
    them noticing at run forty.

    **Not a check.** None of these makes an acquisition invalid, and none may
    fail the exit code — a lab with no catalog, no material file and one user
    is a perfectly good lab.
    """
    from ..metadata.conventions import MATERIALS_FILE_ENV_VAR, materials
    from ..metadata.operator import (
        OPERATOR_ENV_VAR,
        OPERATOR_ID_ENV_VAR,
        ORCID_ENV_VAR,
    )
    from ..runs.storage import DATA_ROOT_ENV_VAR

    lines = ["", "session configuration"]

    # The session first, because that is what `nimbus login` sets and what an
    # operator will have used. Env vars stay reported as the fallback they are.
    from ..metadata.operator import read_session

    session = read_session()
    if session is not None:
        from datetime import timedelta

        left = int(session["remaining_s"])
        state = (
            f"EXPIRED {timedelta(seconds=-left)} ago — NOT recorded"
            if left <= 0
            else f"{timedelta(seconds=left)} left"
        )
        lines.append(f"  session    {session['username']}  ({state})")
        if left <= 0:
            lines.append(
                f"             nimbus login username={session['username']} "
                "walltime=4h"
            )

    # RESOLVED, not raw environment. The report has to say what will
    # actually happen — an earlier version read the env var directly and
    # announced "operator NOT SET" while a live session was supplying one,
    # which is the sort of wrong reassurance a bring-up check exists to avoid.
    from ..metadata.operator import current_operator, operator_directory

    import warnings as _warnings

    with _warnings.catch_warnings():
        # Reporting must not consume the once-per-process warning that a real
        # acquisition needs to emit.
        _warnings.simplefilter("ignore")
        operator = current_operator()
        token = operator_directory()

    if operator:
        detail = operator["name"]
        if operator.get("email"):
            detail += f"  {operator['email']}"
        if operator.get("orcid"):
            detail += f"  ORCID {operator['orcid']}"
        lines.append(f"  operator   {detail}")
    else:
        lines.append(
            "  operator   NOT SET — archives will not say who acquired them\n"
            "             nimbus login username=<you> walltime=4h"
        )

    root = (os.environ.get(DATA_ROOT_ENV_VAR) or "").strip()
    if root:
        where = f"{root}/{token}/..." if token else f"{root}/...  [shared]"
        lines.append(f"  data       {where}")
    else:
        lines.append(
            f"  data       NOT SET — a run will refuse to start\n"
            f"             export {DATA_ROOT_ENV_VAR}=/path/to/data"
        )

    # The one that is genuinely confusing when missed: an unset file falls
    # back to the built-in list, so a material a colleague registered is
    # refused as "not registered" — true of the list in force, and
    # bewildering to somebody who watched them add it.
    configured = (os.environ.get(MATERIALS_FILE_ENV_VAR) or "").strip()
    try:
        count = len(materials())
    except Exception as exc:  # noqa: BLE001 - report, never fail bring-up
        lines.append(f"  materials  UNREADABLE — {exc}")
    else:
        if configured:
            lines.append(f"  materials  {count} from {configured}")
        else:
            lines.append(
                f"  materials  {count} built in — the lab's list is NOT loaded\n"
                f"             export {MATERIALS_FILE_ENV_VAR}=/path/to/materials.txt"
            )

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check the link from this machine to a microscope server."
    )
    parser.add_argument(
        "--host",
        default=None,
        help=f"microscope PC address; defaults to ${HOST_ENV_VAR}",
    )
    parser.add_argument("--port", type=int, default=7002)
    parser.add_argument("--timeout-ms", type=int, default=2000)
    args = parser.parse_args(argv)

    host = args.host or os.environ.get(HOST_ENV_VAR)
    if not host:
        print(
            f"No host given and {HOST_ENV_VAR} is not set.\n"
            f"  export {HOST_ENV_VAR}=<microscope PC address on the private link>\n"
            "There is no default: no address is correct at more than one "
            "installation."
        )
        return 2

    checks = run_checks(host, args.port, args.timeout_ms)
    print(format_report(checks, host, args.port))

    print(session_report())
    return 0 if all(c.ok for c in checks) else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
