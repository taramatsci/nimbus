"""Trusted simulator coordinator, independent of the MCP transport."""

from __future__ import annotations

import importlib.util
import json
import logging
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, NoReturn
from uuid import uuid4


from .. import __version__ as NIMBUS_VERSION
from ..metadata.operator import current_operator
from ..runs.sink import new_run_id
from ..runs.storage import ARCHIVE_NAME, run_directory
from .decision import content_hash, llm_decision_record, utc_now
from .grounding import server_instructions
from .registry import EXCLUDED, EXPERIMENTS, PROFILES, Experiment, Refusal, RunOutcome
from .surveys import MAX_AGE_S, Survey
from ..metadata.conventions import canonical_sample_id
from ..microscopes.mock import DetectorMockMicroscope

logger = logging.getLogger(__name__)

Permission = Literal["read", "acquire", "workflow"]
Status = Literal["pending", "running", "completed", "rejected", "expired", "failed"]


class AgentError(RuntimeError):
    """A deterministic refusal suitable for a tool response."""

    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(f"{code}: {message}")


@dataclass(frozen=True)
class ModelDeclaration:
    """Which model the operator says is behind a principal. Declared, not verified:
    an MCP server cannot see who is calling it. Recorded in every decision."""

    model_id: str | None = None
    endpoint: str | None = None
    weights_sha256: str | None = None
    prompt_version: str | None = None

    def public(self) -> dict[str, str]:
        return {k: v for k, v in vars(self).items() if v}


@dataclass(frozen=True)
class Principal:
    name: str
    permissions: frozenset[Permission]
    model: ModelDeclaration | None = None

    def __post_init__(self) -> None:
        if (not self.name or len(self.name) > 64 or not self.name.isascii()
                or not all(c.isalnum() or c in "_-" for c in self.name)):
            raise ValueError("principal names must be 1-64 ASCII letters, digits, '_' or '-'")
        if self.name == "operator":
            raise ValueError("operator is a reserved principal name")
        if not self.permissions <= {"read", "acquire", "workflow"}:
            raise ValueError("unknown agent permission")


@dataclass(frozen=True)
class FrameParameters:
    sample_id: str
    size: int = 128
    dwell_s: float = 1e-6

    def __post_init__(self) -> None:
        if type(self.sample_id) is not str:
            raise ValueError("sample_id must be a string")
        object.__setattr__(self, "sample_id", canonical_sample_id(self.sample_id))
        if type(self.size) is not int or self.size not in (64, 128, 256):
            raise ValueError("size must be 64, 128 or 256")
        if type(self.dwell_s) not in (int, float):
            raise ValueError("dwell_s must be a finite number")
        if not math.isfinite(self.dwell_s) or not 1e-7 <= self.dwell_s <= 1e-5:
            raise ValueError("dwell_s must be between 1e-7 and 1e-5 seconds")

    def public(self) -> dict[str, object]:
        return {"sample_id": self.sample_id, "size": self.size, "dwell_s": self.dwell_s}


@dataclass
class _Action:
    action_id: str
    principal: Principal
    arguments: dict[str, object]
    workflow: str
    frames: int
    epoch: int
    deadline: float
    status: Status = "pending"
    artifacts: tuple[str, ...] = ()
    error: str | None = None
    # The decision record's inputs, captured when the request is made.
    requested_at: str = ""
    tool: str = "acquire_single_frame"
    options: tuple[str, ...] = ()
    state_seen: dict[str, object] | None = None
    approved_at: str = ""
    approved_by: str | None = None
    #: One plain summary per run, in order, as the runs report them.
    results: list[dict[str, Any]] = field(default_factory=list)
    #: The survey the request names, resolved when it was made. Never public.
    survey: Survey | None = field(default=None, repr=False)

    def public(self) -> dict[str, object]:
        return {
            "action_id": self.action_id,
            "status": self.status,
            "simulation": True,
            "principal": self.principal.name,
            "workflow": self.workflow,
            "parameters": dict(self.arguments),
            "frames": self.frames,
            "ownership_epoch": self.epoch,
            "artifacts": list(self.artifacts),
            "results": [dict(r) for r in self.results],
            "error": self.error,
        }


class SimulatorCoordinator:
    """One client and execution thread shared by all adapters in this process.

    This class constructs its own mock -- a ``DetectorMockMicroscope`` with a
    phantom particle specimen, so particle surveys find particles and 4D-STEM
    has a camera. It cannot accept a hardware client or workflow callback.
    Limits are simulated scan-time limits, NOT calibrated specimen-dose limits.

    What may be requested is the experiment registry (``registry.EXPERIMENTS``),
    validated against the bounds there and the ceilings of ``profile`` -- the
    instrument this simulator stands in for. ``max_scan_seconds`` overrides the
    session's beam-time budget, which defaults to the class value.
    """

    APPROVAL_TTL_S = 60.0
    MAX_PENDING = 32
    MAX_ACTIONS = 256
    MAX_FRAMES = 20
    #: A 16 x 16 map at the F200's 90 ms ceiling with four sweeps, plus a survey.
    MAX_SCAN_SECONDS = 120.0
    #: The fixed frame workflows ``request_workflow`` offers, by run count.
    WORKFLOWS = {"single_frame": 1, "preview_pair": 2}

    def registry(self) -> dict[str, object]:
        """Everything that bounds what a request can do. Its hash is the
        registry version in each decision record, so a changed bound, ceiling,
        experiment or session limit is visible in the archive without reading
        the code."""
        return {
            "experiments": [e.public(self.profile) for e in EXPERIMENTS.values()],
            "excluded": dict(EXCLUDED),
            "profile": self.profile.public(),
            "limits": {"max_frames": self.MAX_FRAMES,
                       "max_scan_seconds": self.max_scan_seconds,
                       "approval_ttl_s": self.APPROVAL_TTL_S},
        }

    def instructions(self) -> str:
        """What a model is told at connection, generated from :meth:`registry`."""
        return server_instructions(
            EXPERIMENTS.values(), EXCLUDED, self.profile,
            max_frames=self.MAX_FRAMES, max_scan_seconds=self.max_scan_seconds,
            approval_ttl_s=self.APPROVAL_TTL_S,
        )

    def _options(self, principal: Principal) -> tuple[str, ...]:
        """The tools this principal was offered, as the MCP server names them."""
        options = []
        if "acquire" in principal.permissions:
            options.append("acquire_single_frame")
        if "workflow" in principal.permissions:
            options += [f"request_workflow:{name}" for name in self.WORKFLOWS]
        options += [e.tool for e in EXPERIMENTS.values()
                    if e.id not in self.WORKFLOWS and e.permission in principal.permissions]
        return tuple(options)

    def __init__(
        self,
        directory: Path,
        principals: tuple[Principal, ...],
        *,
        clock: Callable[[], float] = time.monotonic,
        profile: str = "jeol-f200",
        max_scan_seconds: float | None = None,
    ):
        if len({p.name for p in principals}) != len(principals) or not principals:
            raise ValueError("configure at least one uniquely named principal")
        self._principals = {p.name: p for p in principals}
        if profile not in PROFILES:
            raise ValueError(f"unknown limits profile {profile!r}; known: {sorted(PROFILES)}")
        self.profile = PROFILES[profile]
        if max_scan_seconds is None:
            max_scan_seconds = self.MAX_SCAN_SECONDS
        if (type(max_scan_seconds) not in (int, float) or not math.isfinite(max_scan_seconds)
                or not 0 < max_scan_seconds <= 3600):
            raise ValueError("max_scan_seconds must be a finite number in (0, 3600]")
        self.max_scan_seconds = float(max_scan_seconds)
        self.directory = Path(directory).resolve()
        # A fresh directory prevents accidental overwrite or budget reuse.
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=False)
        self._audit = (self.directory / "audit.jsonl").open("x", encoding="utf-8")
        self._lock = threading.RLock()
        # Audit lines come from the execution thread too, which runs without
        # ``_lock`` (see ``approve``); this keeps each line whole.
        self._audit_lock = threading.Lock()
        # Signalled whenever an action leaves "running", for ``close``.
        self._idle = threading.Condition(self._lock)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="nimbus-simulator")
        self._clock = clock
        self._actions: dict[str, _Action] = {}
        self._epoch = 0
        self._frames_used = 0
        self._scan_seconds_used = 0.0
        self._faulted = False
        self._closed = False
        self.registry_version = content_hash(self.registry())
        # The last state each principal read: what the agent had in front of it
        # when it asked. Captured into the request, not re-read at approval.
        self._last_state: dict[str, dict[str, object]] = {}
        self._capabilities = {"haadf": True, "beam_blank": True}
        #: Particle surveys by id, for requests that name one.
        self._surveys: dict[str, Survey] = {}
        self._scope = self._executor.submit(self._simulator).result()
        self._executor.submit(self._scope.set_beam_blanked, True).result()
        try:
            self._record("started", "operator", simulation=True)
        except OSError:
            self._executor.shutdown()
            self._audit.close()
            raise

    @staticmethod
    def _simulator() -> DetectorMockMicroscope:
        """The mock this session drives: HAADF in, a phantom of particles under it."""
        from ..microscopes.specimen_sim import SpecimenPhantom

        scope = DetectorMockMicroscope(haadf_inserted=True)
        scope.specimen = SpecimenPhantom()
        return scope

    def _record(self, event: str, actor: str, **fields: object) -> None:
        line = json.dumps({
            "time_ns": time.time_ns(), "event": event, "actor": actor,
            "ownership_epoch": self._epoch, **fields,
        }, allow_nan=False) + "\n"
        try:
            with self._audit_lock:
                self._audit.write(line)
                self._audit.flush()
                os.fsync(self._audit.fileno())
        except OSError:
            self._faulted = True
            logger.exception("Agent audit failed; coordinator is disabled")
            raise

    def _deny(self, actor: str, code: str, message: str) -> NoReturn:
        self._record("denied", actor, code=code)
        raise AgentError(code, message)

    def _authorize(self, principal: Principal, permission: Permission) -> None:
        if self._closed:
            raise AgentError("closed", "coordinator is shut down")
        if self._faulted:
            raise AgentError("faulted", "operator intervention is required")
        if self._principals.get(principal.name) != principal:
            self._deny("unknown", "unauthorized", "principal is not configured")
        if permission not in principal.permissions:
            self._deny(principal.name, "forbidden", f"{permission} permission is required")

    def _state(self) -> dict[str, object]:
        state = self._scope.get_instrument_state()
        return {
            "instrument": "mock", "simulation": True, "hardware_enabled": False,
            "observed_at_ns": time.time_ns(), "ownership_epoch": self._epoch,
            "beam_blanked": self._scope.get_beam_blanked(),
            "imaging_mode": state["imaging_mode"],
            "capabilities": dict(self._capabilities),
            "frames_remaining": self.MAX_FRAMES - self._frames_used,
            "scan_seconds_remaining": self.max_scan_seconds - self._scan_seconds_used,
            "limits_profile": self.profile.id,
        }

    def get_state(self, principal: Principal) -> dict[str, object]:
        with self._lock:
            self._authorize(principal, "read")
        # Read on the execution thread, so after any run in progress -- but
        # without holding the lock, so status reads answer meanwhile.
        state = self._executor.submit(self._state).result()
        with self._lock:
            self._record("state_read", principal.name)
            self._last_state[principal.name] = dict(state)
        return state

    def list_workflows(self, principal: Principal) -> list[dict[str, object]]:
        """What this principal may request, and what nimbus has but withholds."""
        with self._lock:
            self._authorize(principal, "read")
            offered = [
                {"id": e.id, "frames": e.public(self.profile)["runs"], "simulation": True,
                 **e.public(self.profile)}
                for e in EXPERIMENTS.values() if e.permission in principal.permissions
            ]
            withheld = [{"id": name, "available": False, "reason": reason, "simulation": True}
                        for name, reason in EXCLUDED.items()]
            return offered + withheld

    def describe_experiment(self, principal: Principal, experiment: str) -> dict[str, object]:
        """One registry entry in full, or why it is withheld. Reads nothing
        from the instrument."""
        with self._lock:
            self._authorize(principal, "read")
            entry = EXPERIMENTS.get(experiment) if isinstance(experiment, str) else None
            if entry is not None:
                return {"simulation": True,
                        "available": entry.permission in principal.permissions,
                        **entry.public(self.profile)}
            if isinstance(experiment, str) and experiment in EXCLUDED:
                return {"simulation": True, "id": experiment, "available": False,
                        "reason": EXCLUDED[experiment]}
            self._deny(principal.name, "unknown_experiment", "experiment is not registered")

    def describe_survey(self, principal: Principal, survey_id: str = "") -> dict[str, object]:
        """One of this principal's particle surveys -- the latest when no id is
        given -- as a table of numbers, and whether a request may still name it."""
        with self._lock:
            self._authorize(principal, "read")
            owned = [s for s in self._surveys.values() if s.principal == principal.name]
            if not survey_id:
                if not owned:
                    self._deny(principal.name, "unknown_survey",
                               "no particle survey in this session yet")
                survey = owned[-1]
            else:
                survey = self._surveys.get(survey_id) if isinstance(survey_id, str) else None
                if survey is None or survey.principal != principal.name:
                    self._deny(principal.name, "unknown_survey",
                               "no survey with that id from this agent in this session")
            reason = self._stale(survey)
            return {"simulation": True, **survey.public(self._clock()),
                    "usable": reason is None, "reason": reason,
                    "surveys_in_session": [s.survey_id for s in owned][-8:]}

    def _stale(self, survey: Survey) -> str | None:
        if survey.epoch != self._epoch:
            return "taken before an ownership change; take a new survey"
        if self._clock() - survey.created > MAX_AGE_S:
            return (f"older than {MAX_AGE_S / 60:g} min; the field may have drifted, "
                    "take a new survey")
        return None

    def _survey_for(self, principal: Principal, survey_id: object, purpose: str) -> Survey:
        """The survey a request names, if it may still be used. Lock held."""
        survey = self._surveys.get(survey_id) if isinstance(survey_id, str) else None
        if survey is None or survey.principal != principal.name:
            self._deny(principal.name, "unknown_survey",
                       "no survey with that id from this agent in this session")
        reason = self._stale(survey)
        if reason:
            self._deny(principal.name, "stale_survey", reason)
        if survey.purpose != purpose:
            self._deny(principal.name, "wrong_survey",
                       f"survey {survey.survey_id} was taken for {survey.purpose}; "
                       f"this needs a survey for {purpose} (a different scan route)")
        return survey

    def _run_seconds(self, entry: Experiment, arguments: dict[str, object],
                     survey: Survey | None) -> float:
        """Beam seconds one run of ``entry`` is charged; a run against a survey
        re-scans its field once."""
        seconds = float(entry.beam_seconds(arguments))
        if survey is not None:
            rows, cols = survey.shape
            seconds += rows * cols * survey.dwell_s
        return seconds

    def request(
        self, principal: Principal, parameters: FrameParameters,
        *, workflow: str = "single_frame", as_workflow: bool = False,
    ) -> dict[str, object]:
        """The frame tools: ``acquire_single_frame`` and ``request_workflow``."""
        with self._lock:
            self._authorize(principal, "workflow" if as_workflow else "acquire")
            if type(parameters) is not FrameParameters:
                self._deny(principal.name, "invalid_parameters", "use validated frame parameters")
            if workflow not in self.WORKFLOWS or not as_workflow and workflow != "single_frame":
                self._deny(principal.name, "unknown_workflow", "workflow is not approved")
            tool = "request_workflow" if as_workflow else "acquire_single_frame"
            return self._enqueue(principal, EXPERIMENTS[workflow], parameters.public(), tool)

    def request_experiment(
        self, principal: Principal, experiment: str, arguments: dict[str, object],
    ) -> dict[str, object]:
        """Any registered experiment, by id, with arguments the registry validates."""
        with self._lock:
            self._authorize(principal, "read")
            entry = EXPERIMENTS.get(experiment) if isinstance(experiment, str) else None
            if entry is None or entry.id in self.WORKFLOWS:
                reason = EXCLUDED.get(experiment) if isinstance(experiment, str) else None
                self._deny(principal.name, "unknown_experiment",
                           f"not available to agents: {reason}" if reason
                           else "experiment is not registered")
            self._authorize(principal, entry.permission)
            return self._enqueue(principal, entry, arguments, entry.tool)

    def _enqueue(
        self, principal: Principal, entry: Experiment, arguments: dict[str, object], tool: str,
    ) -> dict[str, object]:
        """Validate and queue one request. Called with the lock held."""
        try:
            validated = entry.validate(arguments, self.profile)
        except Refusal as refusal:
            self._deny(principal.name, refusal.code, str(refusal))
        missing = [name for name in entry.requires if not callable(getattr(self._scope, name, None))]
        if missing:
            self._deny(principal.name, "capability_unavailable",
                       f"this instrument cannot {', '.join(missing)}")
        absent = [module for module in entry.imports if importlib.util.find_spec(module) is None]
        if absent:
            self._deny(principal.name, "capability_unavailable",
                       f"this nimbus install lacks {', '.join(absent)} "
                       "(install nimbus[analysis])")
        survey = None
        if entry.survey is not None:
            survey = self._survey_for(principal, validated.get("survey_id"), entry.survey)
            if entry.check is not None:
                try:
                    entry.check(validated, survey)
                except Refusal as refusal:
                    self._deny(principal.name, refusal.code, str(refusal))
        runs = entry.run_count(validated)
        # The budget is charged at execution; a request it cannot cover is
        # refused now, before anyone is asked to approve it.
        seconds = self._run_seconds(entry, validated, survey) * runs
        if (self._frames_used + runs > self.MAX_FRAMES
                or self._scan_seconds_used + seconds > self.max_scan_seconds):
            self._deny(principal.name, "exposure_limit",
                       f"needs {runs} run(s) and ~{seconds:.0f} s of beam; the session has "
                       f"{self.MAX_FRAMES - self._frames_used} run(s) and "
                       f"{self.max_scan_seconds - self._scan_seconds_used:.0f} s left")
        self._expire()
        if len(self._actions) >= self.MAX_ACTIONS:
            self._deny(principal.name, "session_limit", "start a new simulator session")
        if sum(a.status == "pending" for a in self._actions.values()) >= self.MAX_PENDING:
            self._deny(principal.name, "queue_full", "pending action limit reached")
        action = _Action(
            uuid4().hex, principal, validated, entry.id,
            runs, self._epoch,
            self._clock() + self.APPROVAL_TTL_S,
            requested_at=utc_now(),
            tool=tool,
            options=self._options(principal),
            state_seen=self._last_state.get(principal.name),
            survey=survey,
        )
        self._record("requested", principal.name, **action.public())
        self._actions[action.action_id] = action
        return action.public()

    def _expire(self) -> None:
        for action in self._actions.values():
            if action.status == "pending" and self._clock() >= action.deadline:
                self._record("expired", action.principal.name, action_id=action.action_id)
                action.status = "expired"

    def _owned_action(self, principal: Principal, action_id: str) -> _Action:
        self._authorize(principal, "read")
        action = self._actions.get(action_id)
        if action is None or action.principal != principal:
            self._deny(principal.name, "not_found", "no action belonging to this principal")
        return action

    def get_action(self, principal: Principal, action_id: str) -> dict[str, object]:
        with self._lock:
            action = self._owned_action(principal, action_id)
            self._expire()
            return action.public()

    def cancel(self, principal: Principal, action_id: str) -> dict[str, object]:
        with self._lock:
            action = self._owned_action(principal, action_id)
            if action.status != "pending":
                self._deny(principal.name, "not_pending", "only unstarted work can be cancelled")
            self._record("cancelled", principal.name, action_id=action_id)
            action.status = "rejected"
            return action.public()

    # These methods are trusted in-process operator APIs, never MCP tools.
    def pending(self) -> list[dict[str, object]]:
        with self._lock:
            self._expire()
            return [a.public() for a in self._actions.values() if a.status == "pending"]

    def invalidate(self) -> None:
        with self._lock:
            self._record("ownership_invalidated", "operator")
            self._epoch += 1
            for action in self._actions.values():
                if action.status == "pending":
                    action.status = "rejected"
                    action.error = "ownership_changed"

    def reject(self, action_id: str) -> dict[str, object]:
        """The operator declines one pending request. Audited; the agent sees
        ``rejected`` and nothing ran."""
        with self._lock:
            self._expire()
            action = self._actions.get(action_id)
            if action is None:
                self._deny("operator", "not_found", "unknown action")
            if action.status != "pending":
                self._deny("operator", "not_pending", "only a pending request can be rejected")
            action.status = "rejected"
            action.error = "rejected by the operator"
            self._record("rejected", "operator", action_id=action_id)
            return action.public()

    def approval_view(self, action_id: str) -> dict[str, Any] | None:
        """Everything the operator should see to decide on one action: the
        request, what it does, what it costs against the budget, how long the
        approval stays open, and its outcome once run. Trusted; never a tool."""
        with self._lock:
            self._expire()
            action = self._actions.get(action_id)
            if action is None:
                return None
            entry = EXPERIMENTS[action.workflow]
            model = action.principal.model.public() if action.principal.model else {}
            return {
                **action.public(),
                "experiment": action.workflow,
                "model": model,
                "effects": list(entry.effects),
                "reversibility": entry.reversibility,
                "hardware_gate": entry.hardware_gate,
                "beam_seconds": self._run_seconds(entry, action.arguments, action.survey)
                * action.frames,
                "budget_seconds_left": self.max_scan_seconds - self._scan_seconds_used,
                "runs_left": self.MAX_FRAMES - self._frames_used,
                "expires_in_s": (max(action.deadline - self._clock(), 0.0)
                                 if action.status == "pending" else None),
            }

    def approve(self, action_id: str) -> dict[str, object]:
        with self._lock:
            if self._closed or self._faulted:
                raise AgentError("unavailable", "coordinator is disabled")
            self._expire()
            action = self._actions.get(action_id)
            if action is None:
                self._deny("operator", "not_found", "unknown action")
            if action.status != "pending" or action.epoch != self._epoch:
                self._deny("operator", "not_pending", "action is expired, invalidated or already consumed")
            # Approval binds the entire immutable request; no replacement
            # parameters or caller-supplied approval token can be submitted.
            action.approved_at = utc_now()
            action.approved_by = (current_operator() or {}).get("name")
            self._record("approved", "operator", decision_id=action.action_id,
                         approved_by=action.approved_by, **action.public())
            action.status = "running"
            future = self._executor.submit(self._execute, action)
        # The lock is released while the run executes: status and survey reads
        # answer during a long run, and anything that needs the instrument
        # waits for the one execution thread, as before.
        try:
            try:
                artifacts = future.result()
                with self._lock:
                    self._record("completed", action.principal.name,
                                 action_id=action_id, artifacts=list(artifacts),
                                 results=[dict(r) for r in action.results])
            except (OSError, RuntimeError, ValueError, TypeError) as exc:
                with self._lock:
                    action.status = "failed"
                    action.error = str(exc)
                    logger.exception("Simulator action %s failed", action_id)
                    if not self._faulted:
                        self._record("failed", action.principal.name,
                                     action_id=action_id, error=action.error)
                raise
            with self._lock:
                action.artifacts = artifacts
                action.status = "completed"
                return action.public()
        finally:
            with self._lock:
                if action.status == "running":  # left by an unexpected exception
                    action.status = "failed"
                    action.error = action.error or "execution ended unexpectedly"
                self._idle.notify_all()

    def _execute(self, action: _Action) -> tuple[str, ...]:
        if action.epoch != self._epoch or self._clock() >= action.deadline:
            raise AgentError("stale_approval", "request is no longer current")
        if any(self._capabilities.get(name) is not True for name in ("haadf", "beam_blank")):
            raise AgentError("capability_unavailable", "positive capability declarations are required")
        state = self._state()
        if state["imaging_mode"] != "STEM" or state["beam_blanked"] is not True:
            raise AgentError("not_prepared", "simulator must be in STEM with beam blanked")
        entry = EXPERIMENTS[action.workflow]
        arguments = action.arguments
        scan_seconds = self._run_seconds(entry, arguments, action.survey) * action.frames
        if (self._frames_used + action.frames > self.MAX_FRAMES
                or self._scan_seconds_used + scan_seconds > self.max_scan_seconds):
            raise AgentError("exposure_limit", "session frame or simulated scan-time budget exceeded")
        # Charge the whole workflow before starting and never refund failures:
        # an uncertain acquisition must not free budget for an automatic retry.
        self._record("execution_started", action.principal.name, action_id=action.action_id,
                     frames=action.frames, scan_seconds=scan_seconds)
        self._frames_used += action.frames
        self._scan_seconds_used += scan_seconds
        artifacts: list[str] = []
        # A survey-based request archives under the survey's sample.
        sample_id = str(arguments.get("sample_id") or action.survey.sample_id)
        try:
            self._scope.set_beam_blanked(False)
            data_root = self.directory / "runs"
            for index in range(action.frames):
                # The real experiment, not a bare array: snapshot, NXem working
                # store, a packaged and validated acquisition.nxs, preview and
                # manifest -- the same record a script would produce. Its
                # run directory lives inside this session's directory, and a
                # simulated run is never deposited into a configured catalog
                # (``runs.storage.deposit_run``). The run id is chosen here so
                # the archive can be found whatever the experiment returns.
                run_id = new_run_id()
                outcome = entry.runner(
                    self._scope, arguments, index, data_root=data_root, run_id=run_id,
                    decisions=[self._decision(action, index)], survey=action.survey,
                )
                if not isinstance(outcome, RunOutcome):
                    outcome = RunOutcome()
                summary = dict(outcome.summary)
                if outcome.archived:
                    archive = run_directory(sample_id, run_id, root=data_root) / ARCHIVE_NAME
                    if not archive.is_file():
                        raise RuntimeError("the run finished without an archive")
                    artifacts.append(archive.as_uri())
                if outcome.survey is not None:
                    survey = Survey.from_draft(
                        outcome.survey, survey_id=self._new_survey_id(),
                        principal=action.principal.name, run_id=run_id,
                        epoch=self._epoch, created=self._clock())
                    self._surveys[survey.survey_id] = survey
                    self._record("survey_created", action.principal.name,
                                 action_id=action.action_id, survey_id=survey.survey_id,
                                 run_id=run_id, particles_found=len(survey.targets))
                    summary = {**survey.public(self._clock()), **summary}
                action.results.append(summary)
        finally:
            try:
                self._scope.set_beam_blanked(True)
                if self._scope.get_beam_blanked() is not True:
                    raise AgentError("blanking_unconfirmed", "simulator blanking could not be verified")
            except (RuntimeError, OSError, TypeError, ValueError):
                self._faulted = True
                logger.exception("Blanking failed; simulator coordinator is disabled")
                raise
        return tuple(artifacts)

    def _new_survey_id(self) -> str:
        """Short enough for a model to repeat back; unique in the session."""
        while True:
            survey_id = "s" + uuid4().hex[:8]
            if survey_id not in self._surveys:
                return survey_id

    # Trusted operator API, never an MCP tool: what the operator console shows.
    def operator_survey(self, action_id: str) -> dict[str, Any] | None:
        """The survey an action names (with its chosen particles), or the one a
        completed survey action made; None for any other action."""
        with self._lock:
            action = self._actions.get(action_id)
            if action is None:
                return None
            if action.survey is not None:
                return {"survey": action.survey,
                        "chosen": list(action.arguments.get("particles") or []),
                        "scan_points": action.arguments.get("scan_points")}
            made = [r.get("survey_id") for r in action.results if r.get("survey_id")]
            if made and made[-1] in self._surveys:
                return {"survey": self._surveys[made[-1]], "chosen": None,
                        "scan_points": None}
            return None

    def _decision(self, action: _Action, index: int) -> dict[str, object]:
        """The ``llm`` decision record for frame ``index`` of an approved action."""
        principal = action.principal
        return llm_decision_record(
            decision_id=action.action_id,
            requested_at=action.requested_at,
            principal=principal.name,
            model=principal.model.public() if principal.model else None,
            nimbus_version=NIMBUS_VERSION,
            registry_version=self.registry_version,
            call={"tool": action.tool, "experiment": action.workflow,
                  "arguments": dict(action.arguments)},
            options=list(action.options),
            state_seen=action.state_seen,
            approved_by=action.approved_by,
            approved_at=action.approved_at,
            frame_index=index,
            frames=action.frames,
        )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            # A run in progress finishes and records its outcome first.
            while any(a.status == "running" for a in self._actions.values()):
                self._idle.wait()
            try:
                self._executor.submit(self._scope.set_beam_blanked, True).result()
                if self._executor.submit(self._scope.get_beam_blanked).result() is not True:
                    raise AgentError("blanking_unconfirmed", "shutdown blanking could not be verified")
                self.invalidate()
                self._record("closed", "operator")
            finally:
                self._closed = True
                self._executor.shutdown(wait=True)
                self._audit.close()

    def __enter__(self) -> SimulatorCoordinator:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
