"""Simulator MCP service with an independent local operator console."""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Callable

from .control import AgentError, SimulatorCoordinator

logger = logging.getLogger(__name__)


def open_image(path: Path) -> None:
    """Open an image in the desktop's viewer; best effort, never blocks the console."""
    opener = {"darwin": "open"}.get(sys.platform, "xdg-open")
    try:
        subprocess.Popen([opener, str(path)], stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
    except OSError:
        logger.warning("Could not open %s", path)


def show_survey(coordinator: SimulatorCoordinator, action_id: str,
                show: Callable[[Path], None] | None = None) -> None:
    """The survey an action names, or made: its particle table and an image.

    Before an approval this is what the operator checks the chosen particles
    against -- the notebook's ``CONFIRMED`` step. The model never sees it.
    """
    from .surveys import table, write_overlay

    view = coordinator.operator_survey(action_id)
    if view is None:
        return
    survey, chosen, scan_points = view["survey"], view["chosen"], view["scan_points"]
    print(f"Survey {survey.survey_id} ({survey.purpose}, run {survey.run_id}):", flush=True)
    print(table(survey, chosen, scan_points), flush=True)
    name = survey.survey_id + ("" if chosen is None else f"-{action_id[:8]}") + ".png"
    path = write_overlay(survey, coordinator.directory / "overlays" / name,
                         chosen=chosen, scan_points=scan_points)
    if path is None:
        print("Survey image not drawn (needs matplotlib: nimbus[plot]).", flush=True)
        return
    print(f"Survey image: {path}", flush=True)
    if show is not None:
        show(path)


def operator_console(coordinator: SimulatorCoordinator, stop: threading.Event,
                     show: Callable[[Path], None] | None = None) -> None:
    print("SIMULATION ONLY. Commands: pending, approve <id>, invalidate, quit.", flush=True)
    try:
        while not stop.is_set():
            try:
                line = input("operator> ").strip()
            except EOFError:
                return
            parts = line.split()
            if parts == ["quit"]:
                return
            try:
                if parts == ["pending"]:
                    print(json.dumps(coordinator.pending(), indent=2), flush=True)
                elif len(parts) == 2 and parts[0] == "approve":
                    # Show the exact request before a separate confirmation.
                    action = next(
                        (a for a in coordinator.pending() if a["action_id"] == parts[1]), None,
                    )
                    if action is None:
                        print("No pending action with that ID.", flush=True)
                        continue
                    print(json.dumps(action, indent=2), flush=True)
                    show_survey(coordinator, parts[1], show)
                    try:
                        confirmation = input("Type the full action ID to approve: ").strip()
                    except EOFError:
                        return
                    if confirmation != parts[1]:
                        print("Not approved.", flush=True)
                        continue
                    done = coordinator.approve(parts[1])
                    print(json.dumps(done, indent=2), flush=True)
                    if done.get("workflow") == "particle_survey":
                        show_survey(coordinator, parts[1], show)
                elif parts == ["invalidate"]:
                    coordinator.invalidate()
                    print("All pending approvals invalidated.", flush=True)
                else:
                    print("Use pending, approve <id>, invalidate or quit.", flush=True)
            except (ValueError, OSError, RuntimeError) as exc:
                logger.exception("Operator command failed")
                print(f"FAILED: {exc}", file=sys.stderr, flush=True)
    finally:
        stop.set()


#: In window mode the server logs here, inside the session, not to the terminal.
SERVER_LOG = "server.log"


def _window_problem() -> str | None:
    """Why --approval-window cannot work here; asked before the session exists."""
    try:
        import tkinter  # noqa: F401

        from .approval_window import window_unavailable
    except ImportError as exc:
        return f"the approval window needs tkinter: {exc}"
    reason = window_unavailable()
    if reason is not None:
        return (f"no approval window can be opened here ({reason}); "
                "approve in the console instead: leave out --approval-window")
    return None


def _serve_with_window(server, coordinator: SimulatorCoordinator,
                       stop: threading.Event) -> int:
    """The server on a thread, the approval window on this one (Tk wants the
    main thread on macOS). Quitting the window stops the server."""
    import tkinter

    from .approval_window import run_approval_window

    log = coordinator.directory / SERVER_LOG

    def serve() -> None:
        try:
            server.run()
        finally:
            stop.set()  # a server that stops, or never starts, closes the window

    serving = threading.Thread(target=serve, daemon=True)
    serving.start()
    print("SIMULATION ONLY. Requests open in the approval window; quit there. "
          f"Server log: {log}", flush=True)
    try:
        run_approval_window(coordinator, stop)
    except tkinter.TclError as exc:
        print(f"FAILED: no window could be opened (no display?): {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        server.should_exit = True
        serving.join(10)
    if not server.started:
        print(f"FAILED: the MCP server did not start; see {log}", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(
        "Serve a simulator-only MCP interface on loopback. No hardware option exists."
    ))
    parser.add_argument("--credentials", type=Path, required=True,
                        help="private JSON file of agent tokens and permissions")
    parser.add_argument("--directory", type=Path, required=True,
                        help="new session directory for the audit log and archived runs")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--profile", default="jeol-f200",
                        help="instrument limits the simulator stands in for "
                             "(jeol-f200, unprofiled); default jeol-f200")
    parser.add_argument("--max-scan-seconds", type=float, default=None,
                        help="session beam-time budget in simulated seconds "
                             f"(default {SimulatorCoordinator.MAX_SCAN_SECONDS:g}); "
                             "Not a dose limit")
    parser.add_argument("--open-images", action="store_true",
                        help="open each survey image in the desktop viewer as it is written")
    parser.add_argument("--approval-window", action="store_true",
                        help="approve requests in a pop-up window instead of this console")
    args = parser.parse_args(argv)
    if os.name != "posix":
        parser.error("this simulator milestone requires a macOS/Linux operator terminal")
    if not 1024 <= args.port <= 65535:
        parser.error("port must be between 1024 and 65535")
    if not sys.stdin.isatty():
        parser.error("a local operator terminal is required; unattended startup is disabled")
    try:
        import uvicorn

        from .mcp import create_server, load_credentials
    except ImportError as exc:
        print(f"Install nimbus[mcp] to use this command: {exc}", file=sys.stderr)
        return 2
    if args.approval_window:
        problem = _window_problem()
        if problem is not None:
            print(f"FAILED: {problem}", file=sys.stderr)
            return 1
    else:
        logging.basicConfig(level=logging.INFO)
    try:
        credentials = load_credentials(args.credentials)
        with SimulatorCoordinator(
            args.directory, tuple(c.principal() for c in credentials),
            profile=args.profile, max_scan_seconds=args.max_scan_seconds,
        ) as coordinator:
            logs = {}
            if args.approval_window:
                # The window is the operator's surface, so the terminal is free:
                # the simulator can run in the background of the chat's terminal
                # without its request log running through the conversation.
                logging.basicConfig(level=logging.INFO, force=True,
                                    filename=coordinator.directory / SERVER_LOG)
                logging.captureWarnings(True)
                logs["log_config"] = None  # uvicorn logs through the file too
            mcp = create_server(coordinator, credentials, port=args.port)
            server = uvicorn.Server(uvicorn.Config(
                mcp.streamable_http_app(), host="127.0.0.1", port=args.port, **logs,
            ))
            stop = threading.Event()
            if args.approval_window:
                return _serve_with_window(server, coordinator, stop)
            console = threading.Thread(
                target=operator_console,
                args=(coordinator, stop, open_image if args.open_images else None),
                daemon=True,
            )
            console.start()

            def stop_on_console_exit() -> None:
                stop.wait()
                server.should_exit = True

            threading.Thread(target=stop_on_console_exit, daemon=True).start()
            try:
                server.run()
            finally:
                stop.set()
            return 0 if server.started else 1
    except (ValueError, OSError, AgentError) as exc:
        logger.exception("Simulator MCP startup/shutdown failed")
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
