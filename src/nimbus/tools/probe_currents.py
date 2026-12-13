"""Ask the instrument which current-like readings it actually exposes.

``probe_current`` is the one field a dose calculation depends on and the one
nimbus cannot read. It is currently an operator-supplied **0.04 nA at a 40 µm
condenser aperture**, marked PROVISIONAL, and ``screen_current`` is declared
"not yet mapped to a PyJEM accessor". Until that changes every fluence in every
archive is indicative rather than measured.

    nimbus probe-currents

This does not guess. The server enumerates the live TEM3 objects and calls the
zero-argument ``Get*`` methods that genuinely exist — writing an invented PyJEM
method name into the codebase and reporting its absence as a finding would be
worse than the open question, because it would look like evidence.

Read-only: nothing named ``Set`` is reached, so this cannot move a lens, a
stage or an aperture, and it needs no run lock.

**If nothing turns up**, that is the answer, and the fallback is a manual
measurement: beam into a hole so the fluorescent screen acts as a Faraday cup,
read the current off TEM Center, and record it in ``ModelSpec`` together with
the conditions it was measured under.
"""

from __future__ import annotations

import argparse

from ..microscopes.transport import HOST_ENV_VAR

MODELS = ("f200", "arm200f")


def format_report(payload: dict, what: str = "current-like") -> str:
    """Table of what exists, what it returned, and what refused."""
    findings = list(payload.get("findings") or [])
    words = ", ".join(payload.get("matched_on") or [])

    lines = [
        f"{what} readings exposed by PyJEM on this instrument",
        f"  (names containing: {words})",
        "",
    ]
    if not findings and what != "current-like":
        return "\n".join(lines + ["  NONE: no zero-argument getter matches. The watchdog "
                                   "cannot sample vacuum on this instrument."])
    if not findings:
        lines += [
            "  NONE.",
            "",
            "  PyJEM exposes no zero-argument getter whose name mentions a",
            "  current. That is a real answer, not a failure of this tool: it",
            "  means probe current has to be measured rather than read.",
            "",
            "  Fallback: park the beam in a hole so the fluorescent screen acts",
            "  as a Faraday cup, read the current from TEM Center, and record it",
            "  in ModelSpec.probe_current_a with the aperture and spot size it",
            "  was measured at. A number without its conditions is not reusable.",
        ]
        return "\n".join(lines)

    working = [f for f in findings if f.get("error") is None]
    refused = [f for f in findings if f.get("error") is not None]

    if working:
        lines.append("  RETURNED A VALUE")
        for finding in working:
            lines.append(
                "    %-12s %-28s %s"
                % (finding["owner"], finding["name"], finding["value"])
            )
        lines.append("")

    if refused:
        lines.append("  PRESENT BUT DID NOT RETURN")
        for finding in refused:
            lines.append(
                "    %-12s %-28s %s"
                % (finding["owner"], finding["name"], finding["error"])
            )
        lines.append("")
        lines.append(
            "  'Present but refuses' is not 'absent'. A call that needs "
            "arguments,\n  or only answers in another mode, is still a route to "
            "the value —\n  which is the distinction that made set_imaging_area "
            "look like a hang."
        )

    if working:
        lines += [
            "",
            "  Next: confirm which of these is a *specimen-plane* current before",
            "  wiring it to dose. GetEmissionCurrentValue already looked like a",
            "  plausible probe current and was wrong by orders of magnitude —",
            "  apertures and spot size reduce gun emission enormously.",
        ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Report which current-like PyJEM readings exist on the instrument. "
            "Read-only; discovers names rather than assuming them."
        )
    )
    parser.add_argument("--model", default="f200", choices=MODELS)
    parser.add_argument("--host", default=None, help=f"defaults to ${HOST_ENV_VAR}")
    parser.add_argument("--port", type=int, default=7002)
    parser.add_argument("--vacuum", action="store_true",
                        help="list vacuum / valve readings instead (for the watchdog's "
                             "--watch-read on the server)")
    args = parser.parse_args(argv)

    from ..microscopes.jeol import ARM200FMicroscope, F200Microscope

    client = {"f200": F200Microscope, "arm200f": ARM200FMicroscope}[args.model]
    try:
        microscope = client.connect(args.host, port=args.port)
    except RuntimeError as exc:
        print(exc)
        return 2

    try:
        if getattr(microscope, "offline", False):
            print(
                "REFUSING: the server is running with --offline. The stub's "
                "method list is not the instrument's, so a finding here would "
                "say nothing about the F200."
            )
            return 3

        if args.vacuum:
            payload = microscope.discover_vacuum()
            print(format_report(payload or {}, what="vacuum / valve"))
            print("\nA reading that answers can be sampled by the watchdog: restart the "
                  "server with --watch-read <owner>.<name> (repeatable).")
            return 0
        payload = microscope.discover_currents()
        print(format_report(payload or {}))
        return 0
    finally:
        microscope.close()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
