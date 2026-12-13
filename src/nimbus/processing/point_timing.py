"""Where the time of a LUT 4D-STEM point goes, call by call.

Built 2026-11-27, when the scan ran at 2.17 s per point against a 52 ms
exposure and every estimate of what a speed-up would save rested on how four
coarse phases split. The server times each PyJEM call of a point on its own
(``beam.calls_s``, in order) and its whole time for the point
(``beam.handler_s``); the client times the round trip and its decode. This
module turns a scan's worth of those into one summary:

- **per point**: the wall period (start to start), the client's round trip,
  the server's time, the transport (round trip minus server: serialising, the
  network, deserialising), the client's decode and the write;
- **per call**: median, 90th percentile and maximum of each call's time per
  point **that ran it**, how many times it ran in such a point, and on how
  many points it ran, sorted by median, slowest first. A call that runs on
  few points (a setter applied once per hold, a cached read refreshed every
  25 points) shows its own cost, not a per-point average, and the table says
  ``on n/N`` so it is not read as running every point (2026-11-30: the
  once-per-hold dwell setter was read that way);
- **untimed server time**: the server's time not covered by any timed call.

A server staged before 2026-11-27 sends no ``calls_s``; the summary says so
instead of reporting an empty table.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np


class PointTimings:
    """Accumulates the timings of a scan's points as they are taken."""

    PER_POINT = ("period", "client_call", "server", "transport", "decode", "write")

    def __init__(self) -> None:
        self.per_point: dict[str, list[float]] = {k: [] for k in self.PER_POINT}
        #: call name -> that call's total time in each point that ran it
        self.calls: dict[str, list[float]] = defaultdict(list)
        #: call name -> how many times it ran in each point that ran it
        self.counts: dict[str, list[int]] = defaultdict(list)
        self.untimed_server: list[float] = []
        self.points = 0
        self.points_with_calls = 0
        self._last_start: float | None = None

    def add(self, beam: dict, *, started: float, write_s: float | None = None) -> dict[str, float]:
        """One point. ``started`` is a monotonic time taken just before the call."""
        self.points += 1
        row = {k: float("nan") for k in self.PER_POINT}
        if self._last_start is not None:
            row["period"] = started - self._last_start
        self._last_start = started
        call_s = beam.get("client_call_s")
        server_s = beam.get("handler_s")
        if call_s is not None:
            row["client_call"] = float(call_s)
        if server_s is not None:
            row["server"] = float(server_s)
        if call_s is not None and server_s is not None:
            row["transport"] = float(call_s) - float(server_s)
        if beam.get("client_decode_s") is not None:
            row["decode"] = float(beam["client_decode_s"])
        if write_s is not None:
            row["write"] = float(write_s)
        for key, value in row.items():
            self.per_point[key].append(value)

        calls = beam.get("calls_s")
        if calls:
            self.points_with_calls += 1
            totals: dict[str, float] = defaultdict(float)
            counts: dict[str, int] = defaultdict(int)
            for name, seconds in calls:
                totals[str(name)] += float(seconds)
                counts[str(name)] += 1
            for name, total in totals.items():
                self.calls[name].append(total)
                self.counts[name].append(counts[name])
            if server_s is not None:
                self.untimed_server.append(float(server_s) - sum(totals.values()))
        return row

    def summary(self) -> dict[str, Any]:
        def stats(values) -> dict[str, float] | None:
            v = np.asarray([x for x in values if np.isfinite(x)], dtype=float)
            if v.size == 0:
                return None
            return {"median_s": float(np.median(v)), "p90_s": float(np.percentile(v, 90)),
                    "max_s": float(v.max()), "n": int(v.size)}

        out: dict[str, Any] = {
            "points": self.points,
            "points_with_call_timing": self.points_with_calls,
            "per_point": {k: stats(v) for k, v in self.per_point.items()},
        }
        calls = []
        for name, values in self.calls.items():
            s = stats(values)
            s["name"] = name
            s["per_point"] = float(np.median(self.counts[name]))
            s["points_run"] = len(values)
            calls.append(s)
        out["calls"] = sorted(calls, key=lambda c: c["median_s"], reverse=True)
        out["untimed_server"] = stats(self.untimed_server)
        if self.points and not self.points_with_calls:
            out["note"] = ("the server sent no per-call timing: it was staged before "
                           "2026-11-27. Re-stage it (stage-f200) to see each call.")
        return out


def format_summary(summary: dict[str, Any], *, top: int | None = None) -> str:
    """A table for the console: per point, then the calls, slowest first."""
    def ms(stats: dict | None, key: str = "median_s") -> str:
        return "      -" if not stats else f"{1000 * stats[key]:7.1f}"

    lines = [f"Timing over {summary['points']} point(s) (ms; median / p90 / max)"]
    labels = {"period": "wall period", "client_call": "client round trip",
              "server": "server", "transport": "transport (round trip - server)",
              "decode": "client decode", "write": "write"}
    for key, label in labels.items():
        s = summary["per_point"].get(key)
        lines.append(f"  {label:33s}{ms(s)}{ms(s, 'p90_s')}{ms(s, 'max_s')}")
    if summary.get("note"):
        lines.append("  " + summary["note"])
        return "\n".join(lines)
    lines.append("  calls (per point that ran it):")
    every = summary.get("points_with_call_timing") or 0
    for call in summary["calls"][:top]:
        times = "" if call["per_point"] == 1 else f"  x{call['per_point']:g}"
        ran = call.get("points_run", every)
        if ran < every:
            times += f"  on {ran}/{every}"
        lines.append(f"    {call['name']:31s}{ms(call)}{ms(call, 'p90_s')}"
                     f"{ms(call, 'max_s')}{times}")
    untimed = summary.get("untimed_server")
    if untimed:
        lines.append(f"    {'(server time in no timed call)':31s}{ms(untimed)}"
                     f"{ms(untimed, 'p90_s')}{ms(untimed, 'max_s')}")
    return "\n".join(lines)
