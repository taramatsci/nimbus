"""Run the companion server: ``python -m nimbus.companion``.

Long-lived by design — start it once, leave it up, restart kernels underneath
it as often as you like.
"""

from __future__ import annotations

import argparse
import sys

from .._optional import missing


def _prog() -> str:
    argv0 = sys.argv[0] if sys.argv else ""
    return argv0 if argv0.startswith("nimbus ") else "python -m nimbus.companion"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog=_prog(),
        description=(
            "Serve the NIMBUS Companion: live view, control pen and the "
            "command relay the notebook's attend() loop polls."
        ),
    )
    p.add_argument("--host", default="127.0.0.1", help="HTTP bind host")
    p.add_argument("--port", type=int, default=8641, help="HTTP/WebSocket port")
    p.add_argument(
        "--frames-port",
        type=int,
        default=8642,
        help="ZMQ port bound for kernel frame publishers",
    )
    p.add_argument(
        "--static-dir",
        default=None,
        help=(
            "Built web app directory (default: the repo's web-app/dist, "
            "else the copy vendored into the installed package)"
        ),
    )
    p.add_argument(
        "--bookmarks-file",
        default=None,
        help=(
            "Where the ROI library is persisted "
            "(default: ~/.nimbus/companion/bookmarks.json)"
        ),
    )
    p.add_argument(
        "--data-root",
        default=None,
        help=(
            "Directory the REVIEW tab lists runs from "
            "(default: $NIMBUS_DATA_ROOT, which every experiment writes under)"
        ),
    )
    p.add_argument(
        "--publisher-timeout",
        type=float,
        default=15.0,
        help=(
            "Seconds of kernel silence before the browser is told the "
            "publisher is gone (a killed kernel never sends 'bye'). The same "
            "budget marks the command relay detached when attend() stops "
            "polling"
        ),
    )
    p.add_argument(
        "--max-clients",
        type=int,
        default=8,
        help="Most browsers served at once; further connections are refused",
    )
    p.add_argument(
        "--kernel-auth",
        dest="kernel_auth",
        action="store_true",
        default=True,
        help=(
            "Require a token on /api/kernel/* from off-box callers (default). "
            "The token is generated at startup, printed once and written to "
            "the token file, which a local attend() reads by itself"
        ),
    )
    p.add_argument(
        "--no-kernel-auth",
        dest="kernel_auth",
        action="store_false",
        help="Serve the kernel relay to anyone who can reach the port",
    )
    args = p.parse_args(argv)
    if not (args.publisher_timeout > 0):
        p.error("--publisher-timeout must be greater than 0")
    if args.max_clients < 1:
        p.error("--max-clients must be at least 1")

    try:
        import uvicorn
    except ImportError as exc:
        raise missing("The companion server", exc, extra="companion") from exc

    from .server import create_app, generate_kernel_token, write_kernel_token

    token = generate_kernel_token() if args.kernel_auth else None
    frames_address = f"tcp://127.0.0.1:{args.frames_port}"
    app = create_app(
        frames_address=frames_address,
        static_dir=args.static_dir,
        publisher_timeout=args.publisher_timeout,
        kernel_token=token,
        max_clients=args.max_clients,
        bookmarks_file=args.bookmarks_file,
        data_root=args.data_root,
    )
    print(f"[companion] http://{args.host}:{args.port}  frames <- {frames_address}")
    if token is not None:
        # Printed once, and once only: a kernel on this machine reads the file
        # and never needs it, so the line is here for the case the file could
        # not be written or the notebook runs somewhere else.
        path = write_kernel_token(token)
        print(f"[companion] kernel token: {token}")
        if path is not None:
            print(f"[companion] kernel token written to {path} (0600)")
        else:
            print(
                "[companion] could not write the token file — pass the token "
                "to attend(token=...) by hand",
                file=sys.stderr,
            )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
