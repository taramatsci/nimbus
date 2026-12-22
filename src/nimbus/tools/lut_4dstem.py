"""Point-by-point 4D-STEM on a JEOL, with the beam placed by the MDP lookup table.

    nimbus lut-4dstem --sample-id fkf-au-20261120-01 --scan-shape 4x4 \\
        --step-m 10e-9 --exposure 3/58

One MDP survey (the HAADF in), a targeting check on it, the HAADF out once, a
TVCAM_B pattern per point, the HAADF put back. See
``experiments.lut_4dstem`` for the checks and what is archived.

**This fires the bottom camera at every point.** Run it with a scientist
present (SAFETY.md). The plan is printed and nothing moves until the operator
types ``scan``. Set the camera length and raise the screen first; nimbus does
neither.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Callable

import numpy as np


def _pair(text: str, sep: str = "x") -> tuple[int, int]:
    a, b = text.lower().split(sep)
    return int(a), int(b)


def _region(text: str) -> tuple[int, int, int, int]:
    parts = [int(v) for v in text.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("--region is top,left,height,width in survey pixels")
    return tuple(parts)  # type: ignore[return-value]


#: TVCAM_B's (the SkySight's) exposure step, seconds: one sensor frame at
#: 58 frames/s (manual EM-04500SKY §4.2.2c). The camera takes whole steps and
#: snaps anything else (0.01 s and 0.1 s both ran at 51.7 ms); exact steps are
#: taken as asked (2/58 checked in the GUI, 2026-12-21). This tool drives the
#: F200, so the step is the F200's camera's.
TVCAM_B_EXPOSURE_STEP_S = 1.0 / 58.0


def _exposure(text: str) -> float:
    """``--exposure``: seconds, as ``3/58`` (camera steps) or a decimal."""
    try:
        if "/" in text:
            num, den = text.split("/")
            return float(num) / float(den)
        return float(text)
    except (ValueError, ZeroDivisionError):
        raise argparse.ArgumentTypeError(
            f"--exposure is seconds, e.g. 3/58 (three camera steps) or 0.0517, got {text!r}")


def _exposure_text(exposure_s: float) -> str:
    n = round(exposure_s / TVCAM_B_EXPOSURE_STEP_S)
    return f"{n}/58 s ({exposure_s * 1e3:.1f} ms)"


def _discard(text: str) -> int | str:
    """``--discard-frames``: a count, or ``auto``."""
    if text.strip().lower() == "auto":
        return "auto"
    try:
        return int(text)
    except ValueError:
        raise argparse.ArgumentTypeError("--discard-frames is a number (0 to 5) or 'auto'")


def _discard_text(args: argparse.Namespace) -> str:
    n = getattr(args, "discard_frames", "auto")
    if n == "auto" and getattr(args, "camera_cache", False):
        return "5 frame(s), checked by the carry-over check (auto)"
    return ("0-2 frame(s), chosen by the carry-over check (auto)" if n == "auto"
            else f"{n} frame(s)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="nimbus lut-4dstem", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=7002)
    parser.add_argument("--sample-id", required=True)
    parser.add_argument("--scan-shape", type=_pair, default=(4, 4), help="ROWSxCOLS, e.g. 4x4")
    grid = parser.add_mutually_exclusive_group()
    grid.add_argument("--step-m", type=float, default=None,
                      help="grid step in metres (the MDP survey's pixel size converts it)")
    grid.add_argument("--region", type=_region, default=None,
                      help="top,left,height,width of the scan in survey pixels")
    parser.add_argument("--centre-m", type=float, nargs=2, default=(0.0, 0.0),
                        metavar=("X", "Y"), help="grid centre in metres, with --step-m")
    parser.add_argument("--exposure", type=_exposure, required=True,
                        help="TVCAM_B exposure per pattern, in camera steps of 1/58 s: "
                             "e.g. 3/58. Anything that is not a whole number of steps is "
                             "refused (the camera would snap it). The read-back is what is "
                             "archived")
    parser.add_argument("--survey-dwell", type=float, default=2e-5)
    parser.add_argument("--survey-shape", type=_pair, default=(256, 256))
    parser.add_argument("--binning", type=int, default=None)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--min-targeting-ratio", type=float, default=2.0,
                        help="bright/dark ratio the 'ratio' test needs (always recorded)")
    parser.add_argument("--targeting-test", choices=("linear", "ratio"), default="linear",
                        help="linear (default): a ladder of survey levels fitted against "
                        "the probe, blind to the HAADF offset and gain; ratio: the "
                        "original bright >= N x dark, which a HAADF pedestal defeats")
    parser.add_argument("--min-targeting-r", type=float, default=None,
                        help="Pearson r the ladder must reach for the linear test. Default: "
                        "derived from the rungs probed, so a beam landing somewhere unrelated "
                        "passes with probability <= 0.001 (0.71 for the full 16 rungs)")
    parser.add_argument("--allow-failed-targeting", action="store_true")
    parser.add_argument("--max-saturated-fraction", type=float, default=1e-4)
    parser.add_argument("--max-gb", type=float, default=4.0, metavar="GB",
                        help="refuse a scan whose cube would be larger (default 4 GB), "
                             "checked on the first pattern. The disk must also hold about "
                             "twice that while the run is written and packaged")
    parser.add_argument("--resume-from", default=None, help="the store of an interrupted scan")
    parser.add_argument("--no-mdp-hold", action="store_true",
                        help="open and release the MDP at every point (the 2026-11-20 way, "
                             "~3 s per point) instead of holding one session for the scan")
    parser.add_argument("--point-settle", type=float, default=0.1, metavar="SECONDS",
                        help="wait after livestart at each held point (default 0.1 s; the "
                             "server's own 0.5 s, kept for surveys, was idle time for an "
                             "8-sample table). Held session only")
    parser.add_argument("--setup-every-point", action="store_true",
                        help="set the MDP dwell and scan mode at every point, as on "
                             "2026-11-26, instead of once per hold")
    parser.add_argument("--cache-reads", action="store_true",
                        help="open the camera handle and read camera length, HT and "
                             "illumination once per hold (refreshed every 25 points) "
                             "instead of at every point. Held session only; off by default")
    parser.add_argument("--camera-live", action="store_true",
                        help="with --no-camera-cache only: keep the snapshot camera live "
                             "across the hold, discarding --discard-frames per point. A "
                             "carry-over check runs first and the scan falls back to the "
                             "per-point camera unless it passes")
    parser.add_argument("--discard-frames", type=_discard, default="auto", metavar="N|auto",
                        help="frames thrown away at each point before the one kept, or "
                             "'auto' (default): 5 with the SightX cache, checked by the "
                             "carry-over check (fewer left a ghost of the previous point on "
                             "the F200, 2026-12-22); with --no-camera-cache --camera-live "
                             "the check tries 0, 1, 2 and uses the first that passes")
    parser.add_argument("--lut-offset", action="store_true",
                        help="load the point table once at the centre and move the beam "
                             "with set_LUT_offset at each point, instead of loading a table "
                             "per point (~0.3 s). The offset is read back at every point and "
                             "a mismatch stops the scan. Held session only; off by default")
    parser.add_argument("--camera-cache", action=argparse.BooleanOptionalAction,
                        default=False,
                        help="frames from SightX's live image cache (~0.58 s per point), "
                             "5 frames discarded per point. Off by default since "
                             "2026-12-22: even at 5 discards the descan-corrected average "
                             "kept a faint halo from the previous point. Without it (the "
                             "default) the camera is started and stopped at each point "
                             "through SightX (~0.70 s per point), so no frame can hold "
                             "another point (see --snapshot-camera). SightX must be open "
                             "either way, or the scan is refused before anything moves")
    parser.add_argument("--snapshot-camera", choices=("sightx", "detectorext"),
                        default="sightx",
                        help="where a per-point picture comes from when the camera is not "
                             "live (--no-camera-cache): 'sightx' (default, SightX's "
                             "snapshot, ~5 s stalls; SightX must be open) or 'detectorext' "
                             "(TVCAM_B's snapshot, ~30 s stalls; kept as a control)")
    parser.add_argument("--note", default=None)
    return parser


def plan_text(args: argparse.Namespace) -> str:
    rows, cols = args.scan_shape
    grid = (f"step {args.step_m:.3g} m, centre {tuple(args.centre_m)} m" if args.step_m
            else f"region {args.region} px" if args.region else "the whole survey field")
    return "\n".join([
        f"LUT 4D-STEM for {args.sample_id}: {rows}x{cols} = {rows * cols} patterns, {grid}",
        f"  survey      : MDP, {args.survey_shape[0]}x{args.survey_shape[1]}, "
        f"{args.survey_dwell:g} s dwell, HAADF IN",
        "  targeting   : "
        + (_ladder_plan(args.min_targeting_r)
           if args.targeting_test == "linear"
           else f"bright >= {args.min_targeting_ratio:g} x dark")
        + ", else "
        + ("continue (override)" if args.allow_failed_targeting else "STOP before any pattern"),
        f"  patterns    : TVCAM_B {_exposure_text(args.exposure)} each, HAADF OUT once; "
        f"stop above {args.max_saturated_fraction:.2%} saturated",
        "  MDP         : " + ("one session per point" if getattr(args, "no_mdp_hold", False)
                               else "one session held across the scan (released on every path); "
                               f"point settle {getattr(args, 'point_settle', 0.1):g} s, dwell/scan "
                               "mode " + ("every point" if getattr(args, "setup_every_point", False)
                                          else "set once")),
        *([] if getattr(args, "no_mdp_hold", False) else [
            "  reads       : " + ("once per hold, refreshed every 25 points"
                                  if getattr(args, "cache_reads", False) else "every point"),
            "  camera      : " + (f"SIGHTX LIVE CACHE (keep SightX open and untouched), "
                                  f"{_discard_text(args)} skipped per point; frames "
                                  "that lag their point STOP the scan before any pattern"
                                  if getattr(args, "camera_cache", False)
                                  else f"LIVE across the hold, {_discard_text(args)} "
                                  "discarded per point, if the carry-over check "
                                  "passes" if getattr(args, "camera_live", False)
                                  else "started and stopped per point, picture through "
                                  + ("SightX (keep SightX open)"
                                     if getattr(args, "snapshot_camera", "sightx") == "sightx"
                                     else "detectorext (TVCAM_B)")),
            "  beam        : " + ("centre table once, LUT offset per point (read back each "
                                  "point)" if getattr(args, "lut_offset", False)
                                  else "lookup table per point")]),
        f"  size        : stop after the first pattern if the cube would exceed "
        f"{getattr(args, 'max_gb', 4.0):g} GB (--max-gb), or the disk could not hold it",
        "  drift       : not measured on this route",
        "  before 'scan': camera length set, screen UP, a scientist present",
    ])


def progress_line(done: int, total: int, seconds_per_point: float | None,
                  width: int = 30) -> str:
    """``  37/100 [###########...................]  3.2 s/pt  ETA 3m21s``"""
    filled = int(round(width * done / total)) if total else width
    bar = "#" * filled + "." * (width - filled)
    tail = f"{seconds_per_point:.1f} s/pt" if seconds_per_point else ""
    if seconds_per_point and done < total:
        eta = int(round((total - done) * seconds_per_point))
        tail += f"  ETA {eta // 60}m{eta % 60:02d}s"
    return f"  {done:>{len(str(total))}}/{total} [{bar}]  {tail}".rstrip()


def _print_progress(done: int, total: int, seconds_per_point: float | None) -> None:
    import sys

    sys.stdout.write("\r" + progress_line(done, total, seconds_per_point) + "   ")
    if done >= total:
        sys.stdout.write("\n")
    sys.stdout.flush()


class OperatorStop:
    """Ctrl-C as a request, not an exception (2026-11-26).

    A raised KeyboardInterrupt landed inside a server call, and a second one
    broke the HAADF re-insert. Installed for the scan: the first Ctrl-C asks the
    scan to stop after the pattern in hand, the second says the cleanup is
    running, the third aborts the way Ctrl-C used to. A ZMQ wait interrupted by
    a handler that does not raise simply continues.

    Also honours the watchdog's stop request (``runs.watchdog``, 2026-11-30):
    a ``<data root>/.nimbus/STOP`` newer than this scan stops it the same way.
    """

    ABORT_AFTER = 3

    def __init__(self, say: Callable[[str], None] = print, *,
                 watch_root: Any = None) -> None:
        import time as _time

        self.presses = 0
        self.say = say
        self._previous: Any = None
        self.watch_root = watch_root
        self.started = _time.time()
        self.watchdog_reason: str | None = None

    def __call__(self) -> bool:
        if self.presses > 0:
            return True
        if self.watchdog_reason is None and self.watch_root is not None:
            from ..runs.watchdog import stop_reason

            self.watchdog_reason = stop_reason(self.watch_root, since=self.started)
            if self.watchdog_reason:
                self.say(f"\nStop requested by the {self.watchdog_reason}. Finishing the "
                         "pattern in hand, then the HAADF goes back and the run is saved.")
        return self.watchdog_reason is not None

    def _handle(self, signum: int, frame: Any) -> None:
        self.presses += 1
        if self.presses >= self.ABORT_AFTER:
            self.say("\nCtrl-C x3: aborting now -- check the HAADF and the MDP by hand.")
            raise KeyboardInterrupt
        if self.presses == 1:
            self.say("\nStop requested: finishing the pattern in hand, then the HAADF goes "
                     "back and the run is saved. Please wait.")
        else:
            self.say("\nStill stopping (putting the HAADF back, saving). Ctrl-C once more "
                     "aborts without that.")

    def __enter__(self) -> "OperatorStop":
        import signal

        self._previous = signal.signal(signal.SIGINT, self._handle)
        return self

    def __exit__(self, *exc: Any) -> None:
        import signal

        signal.signal(signal.SIGINT, self._previous)


def _ladder_plan(min_r: float | None) -> str:
    from ..experiments.lut_4dstem.lut_4dstem import (
        MIN_TARGETING_R,
        TARGETING_FALSE_PASS,
        TARGETING_POINTS,
    )

    bar = (f"r >= {min_r:g} (set)" if min_r is not None
           else f"r >= {MIN_TARGETING_R:g} (a misplaced beam passes <= {TARGETING_FALSE_PASS:g})")
    return (f"ladder of {TARGETING_POINTS} points across the survey field, {bar}, "
            "offset-free")


def _watch_root() -> Any:
    """The data root whose watchdog stop file this scan honours, if one is set."""
    try:
        from ..runs.storage import resolve_data_root

        return resolve_data_root()
    except RuntimeError:
        return None


def _ask_to_deposit(ask: Callable[[str], str], progress: dict,
                    resuming: bool = False) -> Callable[[Any], bool]:
    """Ask whether to deposit an incomplete run -- only one that took a pattern.

    A run stopped before its first pattern (a failed targeting check, most
    often) holds no data, so it is not deposited and nobody is asked
    (2026-12-10: the question came twice in a row after "Nothing was
    acquired"). Its survey and targeting readings stay in the run directory,
    and ``nimbus deposit`` can still send it.
    """
    def decide(archive: Any) -> bool:
        done, total = progress.get("done"), progress.get("total")
        where = getattr(archive, "directory", None)
        progress["directory"] = where
        if not done:
            if resuming:
                # 2026-12-18: "Nothing was acquired" read as if the interrupted
                # run's patterns were gone; they are kept.
                print("\nNo new pattern was taken; the interrupted run keeps the patterns "
                      "it already had" + (f" ({where})" if where else "") + ".")
                return False
            saved = where is not None and (Path(where) / "targeting_failed.json").exists()
            print("\nNothing was acquired, so the run is not deposited"
                  + (f"; its survey and targeting readings are in {where}" if saved else "")
                  + ".")
            return False
        where = f" ({done}/{total} patterns)"
        try:
            answer = str(ask(f"\nThe run is incomplete{where}. Deposit it to the catalog "
                             "now? [y/N] ")).strip().lower()
        except (EOFError, KeyboardInterrupt):
            answer = ""
        return answer in ("y", "yes")
    return decide


def main(argv: list[str] | None = None, *, microscope: Any = None,
         ask: Callable[[str], str] = input) -> int:
    args = build_parser().parse_args(argv)
    # Before the plan, not after "scan" (2026-11-20: a DDMMYYYY date was only
    # noticed by eye). The same check the archive applies.
    from ..metadata.conventions import validate_sample_id

    try:
        validate_sample_id(args.sample_id)
    except ValueError as exc:
        print(f"refused: {exc}\nSample ids are <institute>-<material>-<YYYYMMDD>-<nn>, the "
              "date being the PREPARATION date; a new material needs "
              "`nimbus materials add <name> --elements <symbols>`.")
        return 2
    try:
        from ..experiments.lut_4dstem import exposure_in_steps

        exposure_in_steps(args.exposure, TVCAM_B_EXPOSURE_STEP_S)
    except ValueError as exc:
        print(f"refused: {exc}")
        return 2
    if ((args.camera_live or args.camera_cache) and args.discard_frames != "auto"
            and not 0 <= args.discard_frames <= 5):
        print(f"refused: --discard-frames must be 0 to 5, got {args.discard_frames}")
        return 2
    if args.camera_cache and (args.no_mdp_hold or args.discard_frames == 0):
        print("refused: the SightX camera cache needs the MDP hold and at least one frame "
              "discarded per point (drop --no-mdp-hold / --discard-frames 0, or add the "
              "per-point --no-camera-cache)")
        return 2
    if getattr(args, "lut_offset", False) and args.no_mdp_hold:
        print("refused: --lut-offset loads the table once per MDP hold, and --no-mdp-hold "
              "turns the hold off")
        return 2
    if (not args.camera_cache and args.no_mdp_hold
            and getattr(args, "snapshot_camera", "sightx") == "sightx"):
        print("refused: the per-point SightX camera is an option of the MDP hold, and "
              "--no-mdp-hold turns the hold off (add --snapshot-camera detectorext)")
        return 2
    if args.camera_live and args.no_mdp_hold:
        print("refused: --camera-live keeps the camera live across an MDP hold, and "
              "--no-mdp-hold turns the hold off")
        return 2
    print(plan_text(args))
    if str(ask("Type 'scan' to start, anything else to stop: ")).strip().lower() != "scan":
        print("nothing moved")
        return 1

    from ..experiments.lut_4dstem import (
        CameraCacheUnavailable,
        CameraCarryOverError,
        TargetingError,
        describe_targeting,
        run_lut_4dstem,
    )
    from ..experiments.pointwise_4dstem.pointwise_4dstem import ResumeError
    from ..runs.errors import ServerStopped

    progress: dict = {}

    def report(done: int, total: int, seconds_per_point: float | None) -> None:
        progress.update(done=done, total=total)
        _print_progress(done, total, seconds_per_point)

    own = microscope is None
    if own:
        from ..microscopes.jeol import F200Microscope

        microscope = F200Microscope.connect(host=args.host, port=args.port)
    try:
        with OperatorStop(watch_root=_watch_root()) as stop:
            result = run_lut_4dstem(
                microscope, sample_id=args.sample_id, scan_shape=tuple(args.scan_shape),
                step_m=args.step_m, centre_m=tuple(args.centre_m), region_px=args.region,
                ed_exposure=args.exposure, survey_dwell=args.survey_dwell,
                survey_shape=tuple(args.survey_shape), ed_binning=args.binning,
                ed_image_size=args.image_size, min_targeting_ratio=args.min_targeting_ratio,
                targeting_test=args.targeting_test, min_targeting_r=args.min_targeting_r,
                allow_failed_targeting=args.allow_failed_targeting,
                max_saturated_fraction=args.max_saturated_fraction,
                max_bytes=args.max_gb * 1e9,
                resume_from=args.resume_from, note=args.note, progress=report,
                hold_mdp=not args.no_mdp_hold, point_settle_s=args.point_settle,
                setup_once=not args.setup_every_point, cache_reads=args.cache_reads,
                camera_live=args.camera_live, discard_frames=args.discard_frames,
                lut_offset_stepping=args.lut_offset, camera_cache=args.camera_cache,
                snapshot_camera=getattr(args, "snapshot_camera", "sightx"),
                ed_exposure_step_s=TVCAM_B_EXPOSURE_STEP_S, stop_requested=stop,
                deposit_incomplete=_ask_to_deposit(ask, progress,
                                                   resuming=args.resume_from is not None),
            )
    except (CameraCacheUnavailable, CameraCarryOverError, TargetingError, ResumeError) as exc:
        # Expected refusals, each before a pattern: one line, not a traceback
        # (column test 2026-12-18).
        print(f"refused: {exc}")
        if isinstance(exc, ResumeError) and "allow_unregistered_resume" in str(exc):
            print("No command-line override exists for an unregistered resume: start a new "
                  "scan, or resume once the field matches the interrupted scan's survey.")
        return 2
    except ServerStopped as exc:
        done, total = progress.get("done") or 0, progress.get("total")
        where = getattr(exc, "run_directory", None) or progress.get("directory")
        kept = f"{done}/{total} patterns kept" if total else "no pattern taken"
        print(f"\nstopped: {exc}\n{kept}"
              + (f"; resume with --resume-from {where}/store.zarr after clearing the stop"
                 if done and where else "")
              + ".\nThe server ended the MDP hold and blanked the beam; the HAADF was not "
              "moved back, so insert it by hand if you need it.")
        return 3
    finally:
        if own:
            microscope.close()

    if result.stopped:
        who = stop.watchdog_reason or "the operator"
        print(f"\nstopped by {who}: {int(result.done.sum())}/{result.done.size} "
              f"patterns kept; resume with --resume-from {result.directory}/store.zarr")
    t = result.targeting_before
    seconds = result.seconds_per_point[np.isfinite(result.seconds_per_point)]
    print(f"\n{int(result.done.sum())}/{result.done.size} patterns, cube {result.cube_shape}")
    print(f"targeting before: {'pass' if t['passed'] else 'FAIL'}: {describe_targeting(t)}")
    if result.targeting_after is not None:
        ta = result.targeting_after
        print(f"targeting after : {'pass' if ta['passed'] else 'FAIL'}: "
              f"{describe_targeting(ta)}")
    hold, hold_bf = result.hold_correlation, result.hold_correlation_bf
    print(f"hold correlation: dark field {'n/a' if hold is None else f'{hold:+.2f}'}, "
          f"bright field {'n/a' if hold_bf is None else f'{hold_bf:+.2f}'} (either one "
          f"following the survey is enough); LUT moved during "
          f"{int(result.lut_moved.sum())} exposure(s)")
    if result.carry_over is not None:
        co = result.carry_over
        scores = co.get("scores")
        print(f"carry-over check: {co['verdict']}"
              + (f" (scores {min(scores):+.2f} to {max(scores):+.2f}; own point +0.5, "
                 "previous point -0.5)" if scores else f" ({co.get('why')})"))
        for t in co.get("attempts") or []:
            rr = [v for v in t.get("residual_ratio") or [] if v == v]
            print(f"  {t['discard_frames']} discard(s): {t['verdict']}, scores "
                  f"{min(t['scores']):+.2f} to {max(t['scores']):+.2f}"
                  + (f", residual ratio {min(rr):.2f} to {max(rr):.2f} (1 = clean)"
                     if rr else ""))
        if co.get("verdict") == "pass":
            route = ("SightX live cache" if co.get("camera_route") == "sightx_cache"
                     else "live camera")
            print(f"  {route} used with {co['discard_frames']} discard(s) per point"
                  + ((" (nimbus's default)" if co.get("camera_route") == "sightx_cache"
                      else " (chosen by nimbus)") if co.get("chosen_by") == "auto" else ""))
    if seconds.size:
        print(f"time per point  : median {np.median(seconds):.2f} s, max {seconds.max():.2f} s")
    if result.timing:
        from ..processing.point_timing import format_summary

        print("\n" + format_summary(result.timing))
    for note in result.notes:
        print(f"note: {note}")
    print(f"archive: {result.directory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
