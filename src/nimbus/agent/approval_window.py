"""Approve agent requests in a pop-up window instead of the console.

The scientist chatting with the model is usually also the operator approving
its requests. Two terminals keep the two apart; this keeps them apart without
the second terminal. The window belongs to the simulator process -- the one
that owns the microscope, the budget and the audit log -- and has no network
surface: nothing the model or the agent app can reach can press it.

A request opens its own window: the exact request, what it does, what it
costs against the session budget, how long the approval stays open, and for a
particle request the survey with the chosen particles marked. Approve cannot
be pressed for a moment after the window appears and is never the default
button, so a stray keypress approves nothing (the console's "type the ID
again" does the same job). Closing the window rejects the request.

:class:`ApprovalDesk` is everything the window does, without the window, so it
is tested without a display. :func:`run_approval_window` draws it with
tkinter, from Python's standard library.
"""

from __future__ import annotations

import logging
import math
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from .control import AgentError, SimulatorCoordinator

logger = logging.getLogger(__name__)

#: Seconds after a request window appears before Approve can be pressed.
ARM_S = 1.5
#: Widest survey image shown, pixels; larger ones are shown reduced.
IMAGE_MAX_PX = 560


def window_unavailable() -> Optional[str]:
    """Why no window can be opened here, or None if one can.

    Asked in a child process: without a display, Tk on macOS aborts the whole
    process (over SSH, say) instead of raising an error that could be caught.
    """
    probe = "import tkinter; tkinter.Tk().destroy()"
    try:
        done = subprocess.run([sys.executable, "-c", probe], capture_output=True,
                              text=True, timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"could not test for a display: {exc}"
    if done.returncode == 0:
        return None
    lines = done.stderr.strip().splitlines()
    return lines[-1] if lines else f"tkinter exited with {done.returncode} (no display?)"


@dataclass(frozen=True)
class Card:
    """What one window shows."""

    title: str
    text: str
    image: Optional[Path] = None


def _value(value: Any) -> str:
    if isinstance(value, list):
        return ", ".join(str(v) for v in value)
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


class ApprovalDesk:
    """The approval window's decisions, independent of how it is drawn."""

    def __init__(self, coordinator: SimulatorCoordinator):
        self.coordinator = coordinator
        self._shown: set[str] = set()

    def new_requests(self) -> list[str]:
        """Pending requests no window has been opened for yet, oldest first."""
        fresh = [a["action_id"] for a in self.coordinator.pending()
                 if a["action_id"] not in self._shown]
        self._shown.update(fresh)
        return fresh

    def status(self, action_id: str) -> Optional[dict[str, Any]]:
        return self.coordinator.approval_view(action_id)

    def _survey(self, action_id: str) -> tuple[list[str], Optional[Path]]:
        from .surveys import table, write_overlay

        view = self.coordinator.operator_survey(action_id)
        if view is None:
            return [], None
        survey, chosen, scan_points = view["survey"], view["chosen"], view["scan_points"]
        name = survey.survey_id + ("" if chosen is None else f"-{action_id[:8]}") + ".png"
        image = write_overlay(survey, self.coordinator.directory / "overlays" / name,
                              chosen=chosen, scan_points=scan_points)
        lines = [f"Survey {survey.survey_id} ({survey.purpose}, run {survey.run_id}):",
                 table(survey, chosen, scan_points)]
        if image is None:
            lines.append("(no survey image: needs matplotlib, nimbus[plot])")
        return lines, image

    def request_card(self, action_id: str) -> Optional[Card]:
        """The request as the operator decides on it."""
        view = self.status(action_id)
        if view is None:
            return None
        who = view["principal"]
        if view["model"].get("model_id"):
            who += f" ({view['model']['model_id']}, as declared)"
        lines = [f"{view['experiment']} requested by {who}", "", "Parameters:"]
        lines += [f"  {key}: {_value(value)}" for key, value in view["parameters"].items()]
        lines += ["", "Effects: " + "; ".join(view["effects"]) + ".",
                  f"Runs: {view['frames']}. Beam time about {view['beam_seconds']:.0f} s "
                  f"(the session has {view['budget_seconds_left']:.0f} s and "
                  f"{view['runs_left']} runs left). A scan-time estimate, not a dose."]
        if view["hardware_gate"]:
            lines.append(f"Simulator only: {view['hardware_gate']}.")
        survey_lines, image = self._survey(action_id)
        if survey_lines:
            lines += ["", *survey_lines]
        return Card(title=f"Approve {view['experiment']}?", text="\n".join(lines), image=image)

    def outcome_card(self, action_id: str, error: Optional[BaseException] = None) -> Card:
        """What happened after Approve: the runs, or why it did not run."""
        view = self.status(action_id) or {}
        experiment = view.get("experiment", "request")
        if error is not None or view.get("status") != "completed":
            reason = str(error) if error is not None else (view.get("error") or view.get("status"))
            return Card(title=f"{experiment}: not completed", text=f"Not completed: {reason}")
        lines = [f"{experiment}: completed, {len(view['artifacts'])} archived run(s)."]
        for result in view["results"]:
            shown = {k: v for k, v in result.items()
                     if not k.endswith("_detail") and k != "particles"}
            lines.append("  " + ", ".join(f"{k} {_value(v)}" for k, v in shown.items()))
        image = None
        if experiment == "particle_survey":
            survey_lines, image = self._survey(action_id)
            lines += ["", *survey_lines]
        return Card(title=f"{experiment}: completed", text="\n".join(lines), image=image)

    def approve(self, action_id: str) -> dict[str, Any]:
        return self.coordinator.approve(action_id)

    def reject(self, action_id: str) -> Optional[dict[str, Any]]:
        """Reject if still pending; a request that has already moved on is left alone."""
        view = self.status(action_id)
        if view is None or view["status"] != "pending":
            return None
        try:
            return self.coordinator.reject(action_id)
        except AgentError:  # expired or approved a moment ago
            return None


def run_approval_window(coordinator: SimulatorCoordinator, stop: threading.Event, *,
                        poll_ms: int = 300, arm_s: float = ARM_S,
                        on_ready: Callable[[Any], None] | None = None,
                        visible: bool = True) -> None:
    """The approval window, on the calling thread (the main one on macOS).

    Returns when the operator quits or ``stop`` is set; sets ``stop`` either way.
    ``visible=False`` builds every window without showing it, for tests.
    """
    import tkinter as tk
    from tkinter import ttk

    desk = ApprovalDesk(coordinator)
    root = tk.Tk()
    if not visible:
        root.withdraw()
    root.title("Nimbus approvals (simulator)")
    status = tk.StringVar(value="Waiting for requests.")
    frame = ttk.Frame(root, padding=10)
    frame.pack(fill="both", expand=True)
    ttk.Label(frame, text="SIMULATION ONLY. Agent requests open here for approval.").pack(anchor="w")
    ttk.Label(frame, text=f"Session: {coordinator.directory}").pack(anchor="w")
    ttk.Label(frame, text="Closing a request's window rejects it; "
                          "Quit stops the simulator.").pack(anchor="w")
    ttk.Label(frame, textvariable=status).pack(anchor="w", pady=(4, 8))
    buttons = ttk.Frame(frame)
    buttons.pack(anchor="e")

    def invalidate() -> None:
        coordinator.invalidate()
        status.set("All pending requests invalidated.")

    def quit_() -> None:
        stop.set()
        root.destroy()

    ttk.Button(buttons, text="Invalidate pending", command=invalidate).pack(side="left", padx=4)
    ttk.Button(buttons, text="Quit", command=quit_).pack(side="left")
    root.protocol("WM_DELETE_WINDOW", quit_)

    def poll() -> None:
        if stop.is_set():
            root.destroy()
            return
        for action_id in desk.new_requests():
            RequestWindow(root, desk, action_id, arm_s=arm_s)
        try:
            state = coordinator.pending()
            status.set(f"{len(state)} request(s) waiting." if state else "Waiting for requests.")
        except RuntimeError:
            logger.exception("Could not read pending requests")
        root.after(poll_ms, poll)

    class RequestWindow:
        def __init__(self, parent: Any, desk: ApprovalDesk, action_id: str, *, arm_s: float):
            self.desk, self.action_id = desk, action_id
            self.done: dict[str, Any] = {}
            self.closed = False
            card = desk.request_card(action_id)
            self.top = top = tk.Toplevel(parent)
            if not visible:
                top.withdraw()
            top.title(card.title if card else "Request")
            body = ttk.Frame(top, padding=10)
            body.pack(fill="both", expand=True)
            self.image_label = ttk.Label(body)
            self.image_label.pack()
            self.photo = None
            text = tk.Text(body, width=90, height=22, wrap="word", font="TkFixedFont")
            text.pack(fill="both", expand=True, pady=6)
            self.text = text
            self.countdown = tk.StringVar()
            ttk.Label(body, textvariable=self.countdown).pack(anchor="w")
            row = ttk.Frame(body)
            row.pack(anchor="e", pady=(6, 0))
            self.reject_button = ttk.Button(row, text="Reject", command=self.reject)
            self.reject_button.pack(side="left", padx=4)
            # Never the default button, and not pressable at first: a keypress
            # meant for the chat window must not approve anything.
            self.approve_button = ttk.Button(row, text="Approve", command=self.approve,
                                             state="disabled")
            self.approve_button.pack(side="left")
            top.protocol("WM_DELETE_WINDOW", self.close)
            self.show(card)
            top.after(int(arm_s * 1000), self.arm)
            if visible:
                top.lift()
                top.attributes("-topmost", True)
                top.after(300, lambda: top.attributes("-topmost", False))
                top.bell()
            self.tick()

        def show(self, card: Optional[Card]) -> None:
            self.text.configure(state="normal")
            self.text.delete("1.0", "end")
            self.text.insert("1.0", card.text if card else "This request is no longer known.")
            self.text.configure(state="disabled")
            if card and card.image is not None:
                try:
                    photo = tk.PhotoImage(file=str(card.image))
                    factor = math.ceil(max(photo.width(), photo.height()) / IMAGE_MAX_PX)
                    self.photo = photo.subsample(factor) if factor > 1 else photo
                    self.image_label.configure(image=self.photo)
                except tk.TclError:
                    logger.exception("Could not show %s", card.image)

        def arm(self) -> None:
            view = self.desk.status(self.action_id)
            if view is not None and view["status"] == "pending":
                self.approve_button.configure(state="normal")

        def tick(self) -> None:
            if self.done or self.closed:
                return
            view = self.desk.status(self.action_id)
            if view is None or view["status"] != "pending":
                self.countdown.set(f"No longer pending: {view and view['status']}.")
                self.approve_button.configure(state="disabled")
                self.reject_button.configure(state="disabled")
                return
            self.countdown.set(f"Approval open for {view['expires_in_s']:.0f} s more.")
            self.top.after(500, self.tick)

        def approve(self) -> None:
            self.approve_button.configure(state="disabled")
            self.reject_button.configure(state="disabled")
            self.countdown.set("Approved; running...")

            def work() -> None:
                try:
                    self.done["result"] = self.desk.approve(self.action_id)
                except Exception as exc:  # shown to the operator, already audited
                    self.done["error"] = exc

            self.done["thread"] = threading.Thread(target=work, daemon=True)
            self.done["thread"].start()
            self.wait()

        def wait(self) -> None:
            if self.closed:
                return
            if self.done["thread"].is_alive():
                self.top.after(200, self.wait)
                return
            card = self.desk.outcome_card(self.action_id, self.done.get("error"))
            self.top.title(card.title)
            self.countdown.set("")
            self.show(card)

        def reject(self) -> None:
            self.desk.reject(self.action_id)
            self.done["rejected"] = True
            self.close()

        def close(self) -> None:
            # Closing an undecided request declines it; a running one keeps running.
            if not self.done:
                self.desk.reject(self.action_id)
            self.closed = True
            self.top.destroy()

    root.after(poll_ms, poll)
    if on_ready is not None:
        on_ready(root)
    try:
        root.mainloop()
    finally:
        stop.set()
