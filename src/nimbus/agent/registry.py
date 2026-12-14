"""What an agent may request: the experiment registry and its validator.

One entry per experiment an agent can ask for. Each says what it runs, which
parameters it takes and within which bounds, what it needs from the
instrument, what it does physically, and which permission it needs. The MCP
tools are generated from these entries, so adding an experiment never means
hand-writing a tool, and a bound cannot be stated in a tool and forgotten in
the validator.

**Two kinds of limit, kept apart.**

- **Bounds** on a parameter are this interface's *policy*: what an agent may
  ask for at all. They are the same on every instrument and are part of the
  tool schema, so a malformed call is refused before it reaches the
  coordinator.
- **Instrument ceilings** come from a *limits profile* for the instrument the
  session drives (or, on the simulator, stands in for). Each one names the
  measurement behind it. They are narrower than the bounds and never wider.

The shared experiment layer deliberately imposes no instrument ceiling
(``run_eds_map``: one vendor's limit must not cap another's hardware), and the
JEOL server treats its 90 ms EDS ceiling as one instrument's measurement. An
agent is held to the profile anyway: refusing a request the hardware might
have taken costs a retry by a person; accepting one that collects nothing, or
worse, costs the specimen. Scripts are unaffected.

Validation is strict: unknown parameters, wrong types (``True`` is not a
number, ``"128"`` is not an integer) and non-finite numbers are refused, not
coerced.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Mapping

import numpy as np

from ..metadata.conventions import canonical_sample_id

Permission = Literal["read", "acquire", "workflow"]
#: ``integers`` is a list of distinct integers (particle numbers); its
#: ``minimum``/``maximum`` bound each item and ``max_items`` the length.
Kind = Literal["integer", "number", "string", "integers"]

_REQUIRED = object()


class Refusal(ValueError):
    """A request the registry will not pass on. ``code`` is stable for tools."""

    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


@dataclass(frozen=True)
class Param:
    name: str
    kind: Kind
    doc: str
    default: Any = _REQUIRED
    minimum: float | None = None
    maximum: float | None = None
    choices: tuple[Any, ...] = ()
    unit: str | None = None
    max_items: int | None = None

    @property
    def required(self) -> bool:
        return self.default is _REQUIRED

    def schema(self) -> dict[str, Any]:
        if self.kind == "integers":
            items: dict[str, Any] = {"type": "integer"}
            if self.minimum is not None:
                items["minimum"] = self.minimum
            if self.maximum is not None:
                items["maximum"] = self.maximum
            schema: dict[str, Any] = {
                "type": "array", "description": self.describe(), "items": items,
                "minItems": 1, "uniqueItems": True,
            }
            if self.max_items is not None:
                schema["maxItems"] = self.max_items
            return schema
        schema = {"type": self.kind, "description": self.describe()}
        if self.choices:
            schema["enum"] = list(self.choices)
        if self.minimum is not None:
            schema["minimum"] = self.minimum
        if self.maximum is not None:
            schema["maximum"] = self.maximum
        if not self.required:
            schema["default"] = self.default
        return schema

    def describe(self) -> str:
        unit = f" [{self.unit}]" if self.unit else ""
        return f"{self.doc}{unit}"

    def check(self, value: Any) -> Any:
        if self.kind == "integers":
            if type(value) is not list or not value or any(type(v) is not int for v in value):
                raise Refusal("invalid_parameters",
                              f"{self.name} must be a non-empty list of integers")
            if len(set(value)) != len(value):
                raise Refusal("invalid_parameters", f"{self.name} repeats a value")
            if self.max_items is not None and len(value) > self.max_items:
                raise Refusal("invalid_parameters",
                              f"{self.name} takes at most {self.max_items} values")
            for item in value:
                if self.minimum is not None and item < self.minimum:
                    raise Refusal("invalid_parameters",
                                  f"{self.name} values must be at least {self.minimum}")
                if self.maximum is not None and item > self.maximum:
                    raise Refusal("invalid_parameters",
                                  f"{self.name} values must be at most {self.maximum}")
            return list(value)
        if self.kind == "string":
            if type(value) is not str:
                raise Refusal("invalid_parameters", f"{self.name} must be a string")
        elif self.kind == "integer":
            if type(value) is not int:
                raise Refusal("invalid_parameters", f"{self.name} must be an integer")
        else:
            if type(value) not in (int, float) or not math.isfinite(value):
                raise Refusal("invalid_parameters", f"{self.name} must be a finite number")
            value = float(value)
        if self.choices and value not in self.choices:
            raise Refusal("invalid_parameters",
                          f"{self.name} must be one of {list(self.choices)}")
        if self.minimum is not None and value < self.minimum:
            raise Refusal("invalid_parameters", f"{self.name} must be at least {self.minimum}")
        if self.maximum is not None and value > self.maximum:
            raise Refusal("invalid_parameters", f"{self.name} must be at most {self.maximum}")
        return value

    def public(self) -> dict[str, Any]:
        out = {k: v for k, v in self.schema().items() if k != "description"}
        return {"name": self.name, "doc": self.doc, "unit": self.unit, **out}


@dataclass(frozen=True)
class Limit:
    """One instrument ceiling, with the measurement that justifies it."""

    experiment: str
    parameter: str
    maximum: float
    unit: str
    source: str


@dataclass(frozen=True)
class Profile:
    id: str
    description: str
    limits: tuple[Limit, ...] = ()

    def for_experiment(self, experiment: str) -> tuple[Limit, ...]:
        return tuple(limit for limit in self.limits if limit.experiment == experiment)

    def public(self) -> dict[str, Any]:
        return {"id": self.id, "description": self.description,
                "limits": [vars(limit) for limit in self.limits]}


#: Runs an experiment on the instrument. Gets the scope, the validated
#: arguments, the index of the run within the request, the archiving
#: arguments every entry point takes, and ``survey``: the survey the request
#: names, or None. Must archive through ``archived_run``, and may return a
#: :class:`RunOutcome`.
Runner = Callable[..., Any]


@dataclass(frozen=True)
class RunOutcome:
    """What one run of a request reports back, beyond its archive.

    ``summary`` is plain data: counts, shifts, a code for why a particle was
    skipped -- never a path, an image or the sample id. Keys ending
    ``_detail`` carry messages for the audit log; the agent app drops them. ``archived`` is
    False for a run that was skipped before it opened an archive (a particle
    that could not be registered), which is an outcome, not a failure.
    ``survey`` is a survey the run made, for later requests to name.
    """

    summary: dict[str, Any] = field(default_factory=dict)
    archived: bool = True
    survey: Any = None  # surveys.SurveyDraft


@dataclass(frozen=True)
class Experiment:
    id: str
    doc: str
    permission: Permission
    params: tuple[Param, ...]
    #: Instrument methods the experiment calls; checked against the scope.
    requires: tuple[str, ...]
    #: What happens physically. Shown to the agent and to the operator.
    effects: tuple[str, ...]
    #: Reversibility class: ``beam`` means beam exposure only -- no optics,
    #: stage or detector state is left changed.
    reversibility: str
    runner: Runner = field(repr=False, compare=False)
    #: Beam-on seconds per run, for the session budget. An estimate of scan
    #: and dwell time, not a dose. For an entry with a ``survey``, the
    #: coordinator adds one survey scan per run: each re-surveys the field.
    beam_seconds: Callable[[Mapping[str, Any]], float] = field(repr=False, compare=False)
    #: How many runs one request produces: a number, or a function of the
    #: validated arguments (one run per chosen particle).
    runs: int | Callable[[Mapping[str, Any]], int] = 1
    #: How an agent asks for it, when not through its generated tool: the
    #: frame experiments predate the registry and keep their hand-written
    #: tools. Empty means the generated ``request_<id>``.
    via: tuple[str, ...] = ()
    #: The survey purpose a request must name with ``survey_id``, or None.
    survey: str | None = None
    #: Checks the arguments against the named survey (are the particles on
    #: it, do their boxes take the scan); raises :class:`Refusal`.
    check: Callable[[Mapping[str, Any], Any], None] | None = field(
        default=None, repr=False, compare=False)
    #: Why the entry is simulator-only for now, or None. Shown to the model and
    #: the operator; the hardware adapter must refuse an entry that has one.
    hardware_gate: str | None = None
    #: Python modules the runner needs beyond the core, with the extra that
    #: installs them; checked when the request is made, not after approval.
    imports: tuple[str, ...] = ()

    def run_count(self, arguments: Mapping[str, Any]) -> int:
        return self.runs(arguments) if callable(self.runs) else self.runs

    @property
    def tool(self) -> str:
        """The name of the tool generated for this entry."""
        return f"request_{self.id}"

    @property
    def tools(self) -> tuple[str, ...]:
        """Every way an agent can request it, as it would call it."""
        return self.via or (self.tool,)

    def validate(self, arguments: Mapping[str, Any], profile: Profile) -> dict[str, Any]:
        if not isinstance(arguments, Mapping):
            raise Refusal("invalid_parameters", "arguments must be an object")
        known = {p.name for p in self.params}
        unknown = set(arguments) - known
        if unknown:
            raise Refusal("invalid_parameters", f"unknown parameter(s): {sorted(unknown)}")
        out: dict[str, Any] = {}
        for param in self.params:
            if param.name in arguments:
                out[param.name] = param.check(arguments[param.name])
            elif param.required:
                raise Refusal("invalid_parameters", f"{param.name} is required")
            else:
                out[param.name] = param.default
        if "sample_id" in out:
            try:
                out["sample_id"] = canonical_sample_id(out["sample_id"])
            except ValueError as exc:
                raise Refusal("invalid_parameters", str(exc)) from None
        for limit in profile.for_experiment(self.id):
            value = out.get(limit.parameter)
            if value is not None and value > limit.maximum:
                raise Refusal(
                    "instrument_limit",
                    f"{limit.parameter}={value} {limit.unit} is above the "
                    f"{limit.maximum} {limit.unit} ceiling of the {profile.id} "
                    f"profile ({limit.source})",
                )
        return out

    def schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {p.name: p.schema() for p in self.params},
            "required": [p.name for p in self.params if p.required],
            "additionalProperties": False,
        }

    def describe(self, profile: Profile) -> str:
        lines = [self.doc, "Effects: " + "; ".join(self.effects) + "."]
        for limit in profile.for_experiment(self.id):
            lines.append(f"On this instrument ({profile.id}) {limit.parameter} "
                         f"is at most {limit.maximum} {limit.unit}.")
        if self.hardware_gate:
            lines.append(f"Simulator only: {self.hardware_gate}.")
        lines.append("Requires separate local operator approval.")
        return " ".join(lines)

    def public(self, profile: Profile) -> dict[str, Any]:
        return {
            "id": self.id, "tools": list(self.tools), "doc": self.doc,
            "permission": self.permission,
            "runs": self.runs if not callable(self.runs) else "one per particle",
            "effects": list(self.effects), "reversibility": self.reversibility,
            "survey": self.survey, "hardware_gate": self.hardware_gate,
            "requires": list(self.requires),
            "parameters": [p.public() for p in self.params],
            "instrument_limits": [vars(limit) for limit in profile.for_experiment(self.id)],
        }


# --- the entries ------------------------------------------------------------------

_SAMPLE = Param("sample_id", "string", "Sample identifier, e.g. fkf-au-20261112-01")
_SURVEY_SIZE = Param("survey_size", "integer", "HAADF survey frame edge, pixels",
                     default=128, choices=(64, 128, 256))
_SURVEY_DWELL = Param("survey_dwell_s", "number", "HAADF survey dwell per pixel",
                      default=1e-6, minimum=1e-7, maximum=1e-5, unit="s")


def _frame_seconds(size: int, dwell: float) -> float:
    return size * size * dwell


def _run_frame(scope, args, index, *, data_root, run_id, decisions, survey=None):
    from ..experiments.single_frame import run_single_frame

    return run_single_frame(
        scope, sample_id=args["sample_id"], dwell=args["dwell_s"],
        shape=(args["size"], args["size"]), data_root=data_root, run_id=run_id,
        decisions=decisions,
    )


_FRAME_PARAMS = (
    _SAMPLE,
    Param("size", "integer", "Frame edge, pixels", default=128, choices=(64, 128, 256)),
    Param("dwell_s", "number", "Dwell per pixel", default=1e-6,
          minimum=1e-7, maximum=1e-5, unit="s"),
)


def _position(scope, args) -> tuple[tuple[float, float], tuple[float, float]]:
    """Survey-field fractions -> (beam position in metres, beam fraction).

    Through the shared geometry helpers, so orientation follows the same
    convention as the particle loop. The pixel size is the simulator's fixed
    one: a hardware adapter needs the survey's real calibration instead.
    """
    from ..microscopes.geometry import pixel_to_beam_position_m, pixel_to_normalised

    pixel_size = getattr(scope, "HAADF_PIXEL_SIZE_M", None)
    if pixel_size is None:
        raise Refusal("capability_unavailable",
                      "this instrument has no fixed survey pixel size; point "
                      "positions need a calibrated survey (hardware adapter)")
    n = args["survey_size"]
    pixel = (round((args["row_fraction"] + 1) / 2 * (n - 1)),
             round((args["col_fraction"] + 1) / 2 * (n - 1)))
    rot = int(getattr(scope, "HAADF_ROT90_K", 0))
    metres = pixel_to_beam_position_m(pixel, (n, n), pixel_size, rot)
    fraction = pixel_to_normalised(pixel, (n, n), rot)
    return metres, fraction


def _run_point_eds(scope, args, index, *, data_root, run_id, decisions, survey=None):
    from ..experiments.point_eds import run_point_eds

    metres, fraction = _position(scope, args)
    n = args["survey_size"]
    return run_point_eds(
        scope, sample_id=args["sample_id"], beam_position_m=metres,
        beam_fraction=fraction, eds_dwell=args["eds_dwell_s"],
        haadf_dwell=args["survey_dwell_s"], shape=(n, n),
        data_root=data_root, run_id=run_id, decisions=decisions,
    )


def _run_eds_map(scope, args, index, *, data_root, run_id, decisions, survey=None):
    from ..experiments.eds_map import run_eds_map

    n = args["survey_size"]
    return run_eds_map(
        scope, sample_id=args["sample_id"], method="native",
        scan_shape=(args["rows"], args["cols"]),
        eds_dwell_per_pixel=args["dwell_per_pixel_s"], sweeps=args["sweeps"],
        haadf_shape=(n, n), haadf_dwell=args["survey_dwell_s"],
        data_root=data_root, run_id=run_id, decisions=decisions,
    )


_FRACTION_DOC = ("Position in the survey field as a fraction from the centre "
                 "(-1 = one edge, 0 = centre, +1 = the other edge)")


# --- particle workflows: a survey, then requests that name its particles --------
#
# The notebooks' particle workflows (``examples/particle_4dstem.ipynb``,
# ``examples/particle_eds.ipynb``) as requests: the survey is one, the chosen
# particles another. Each per-particle run archives what the notebook's
# ``decision`` dict does -- the survey it was chosen on, the detection, every
# particle found, the ones confirmed -- plus the survey's own run id.

#: Most particles one request may name: a request is one approval, and the
#: operator has to be able to check the whole list on the overlay.
MAX_PARTICLES = 10
#: 4D-STEM: seconds the beam holds at a point beyond the exposure, for the
#: budget (F200 2026-12-10: ~1.0 s per point with the live camera).
POINT_OVERHEAD_S = 1.0
#: 4D-STEM: a per-particle cube larger than this is refused by the scan.
PARTICLE_MAX_BYTES = 4e9
#: Below this registration confidence a particle is skipped, never guessed
#: (the notebook's DRIFT_MIN_CONFIDENCE).
DRIFT_MIN_CONFIDENCE = 0.5


def _run_particle_survey(scope, args, index, *, data_root, run_id, decisions, survey=None):
    """One archived HAADF survey, then the particles found on it.

    For 4D-STEM through the external scan controller, whose pixels are the
    positions a lookup-table scan addresses; for EDS through the microscope's
    own raster, whose calibration positions the beam in metres.
    """
    from ..experiments.single_frame import run_single_frame
    from ..processing.particle_targets import DEFAULT_DETECTION, find_particle_targets
    from .surveys import SurveyDraft

    n = args["survey_size"]
    result = run_single_frame(
        scope, sample_id=args["sample_id"], dwell=args["survey_dwell_s"], shape=(n, n),
        controller="mdp" if args["purpose"] == "4dstem" else "tem",
        data_root=data_root, run_id=run_id, decisions=decisions,
    )
    detection = {**DEFAULT_DETECTION, "threshold": args["detection_threshold"]}
    targets = find_particle_targets(result.haadf.image, None, detection=detection)
    return RunOutcome(survey=SurveyDraft(
        purpose=args["purpose"], sample_id=args["sample_id"], frame=result.haadf,
        dwell_s=args["survey_dwell_s"], detection=detection, targets=tuple(targets)))


def _caller(survey, args, index: int, **more: Any) -> dict[str, Any]:
    """What a per-particle run archives about why it was taken (``caller``)."""
    return {**survey.record(), "confirmed": list(args["particles"]), "order": index, **more}


def _check_particles(args: Mapping[str, Any], survey) -> None:
    missing = [n for n in args["particles"] if survey.target(n) is None]
    if missing:
        raise Refusal("invalid_parameters",
                      f"survey {survey.survey_id} has no particle(s) {missing}; "
                      f"it found {len(survey.targets)}, numbered from 0")


def _check_4dstem(args: Mapping[str, Any], survey) -> None:
    _check_particles(args, survey)
    n = args["scan_points"]
    too_small = {number: survey.box(number, n)[1] for number in args["particles"]
                 if survey.box(number, n)[0] is None}
    if too_small:
        raise Refusal("not_scannable",
                      f"a {n}x{n} scan does not fit particle(s) "
                      + "; ".join(f"{k}: {v}" for k, v in too_small.items())
                      + ". Choose other particles or fewer scan points")


def _run_particle_eds(scope, args, index, *, data_root, run_id, decisions, survey):
    """One spectrum at a chosen particle's centre, as ``particle_eds.ipynb`` takes it."""
    from ..experiments.lut_4dstem import RegistrationError, register_to_reference
    from ..experiments.point_eds import run_point_eds
    from ..microscopes.geometry import pixel_to_beam_position_m, pixel_to_normalised

    number = args["particles"][index]
    target = survey.target(number)
    pixel = (int(round(target.row)), int(round(target.col)))
    shape, frame = survey.shape, survey.frame
    rot90_k = int(getattr(frame, "rot90_k", 0) or 0)
    external = hasattr(scope, "acquire_eds_with_survey")
    result = run_point_eds(
        scope, sample_id=survey.sample_id, eds_dwell=args["eds_dwell_s"],
        beam_position_m=pixel_to_beam_position_m(pixel, shape, frame.pixel_size_m,
                                                 rot90_k=rot90_k),
        beam_fraction=pixel_to_normalised(pixel, shape, rot90_k) if external else None,
        # Each particle's own HAADF matches the survey, so drift can be measured.
        haadf_dwell=survey.dwell_s, shape=shape,
        # The simulator settles at once; the hardware adapter uses the instrument's.
        settle_s=0.0, data_root=data_root, run_id=run_id, decisions=decisions,
        extra_parameters=_caller(survey, args, index, particle=vars(target),
                                 pixel=list(pixel)),
    )
    summary: dict[str, Any] = {"particle": number}
    if result.eds is not None:
        summary["eds_counts"] = int(np.sum(result.eds.counts))
    try:
        shift = register_to_reference(survey.frame, result.haadf,
                                      DRIFT_MIN_CONFIDENCE)["shift_px"]
        summary["drift_px"] = [round(float(v), 2) for v in shift]
    except RegistrationError as exc:
        # A code for the model; the message, for the audit log only.
        summary["drift"] = "not_measured"
        summary["drift_detail"] = str(exc)[:300]
    return RunOutcome(summary=summary)


def _run_particle_4dstem(scope, args, index, *, data_root, run_id, decisions, survey):
    """One lookup-table 4D-STEM scan over a chosen particle's box, as
    ``particle_4dstem.ipynb`` runs it. A particle the run cannot register to the
    survey, or target, is skipped before any pattern: an outcome, reported."""
    from ..experiments.lut_4dstem import RegistrationError, TargetingError, run_lut_4dstem

    number = args["particles"][index]
    n = args["scan_points"]
    box, note = survey.box(number, n)
    target = survey.target(number)
    try:
        result = run_lut_4dstem(
            scope, sample_id=survey.sample_id, scan_shape=(n, n),
            ed_exposure=args["ed_exposure_s"], survey_dwell=survey.dwell_s,
            survey_shape=survey.shape, region_px=box, reference_survey=survey.frame,
            drift_min_confidence=DRIFT_MIN_CONFIDENCE,
            extra_parameters=_caller(
                survey, args, index,
                particle=vars(target) | {"box": list(box), "box_note": note},
                # The probe was set up outside this interface; no alignment
                # session is recorded with these scans.
                alignment=None),
            max_bytes=PARTICLE_MAX_BYTES, routed_from="agent", data_root=data_root,
            run_id=run_id, decisions=decisions,
            # The simulator settles at once; the hardware adapter uses the instrument's.
            detector_settle_s=0.0, camera_live=False,
        )
    except (RegistrationError, TargetingError) as exc:
        # A code for the model; the message, for the audit log only.
        return RunOutcome(archived=False, summary={
            "particle": number,
            "skipped": "registration" if isinstance(exc, RegistrationError) else "targeting",
            "skipped_detail": str(exc)[:300]})
    summary: dict[str, Any] = {
        "particle": number, "patterns": int(result.done.sum()),
        "points": int(result.done.size), "stopped": bool(result.stopped),
    }
    shift = (result.registration or {}).get("shift_px")
    if shift is not None:
        summary["drift_px"] = [round(float(v), 2) for v in shift]
    if result.hold_correlation is not None:
        summary["hold_correlation"] = round(float(result.hold_correlation), 3)
    return RunOutcome(summary=summary, archived=result.directory is not None)


_PARTICLES = Param("particles", "integers",
                   "Particle numbers from the survey's table, as the scientist chose them",
                   minimum=0, maximum=999, max_items=MAX_PARTICLES)
_SURVEY_ID = Param("survey_id", "string", "The survey_id of a particle_survey in this session")

EXPERIMENTS: dict[str, Experiment] = {e.id: e for e in (
    Experiment(
        id="single_frame",
        doc="Acquire one HAADF frame.",
        permission="acquire",
        params=_FRAME_PARAMS,
        requires=("acquire_haadf",),
        effects=("one HAADF scan", "one archived NXem run (acquisition.nxs)"),
        reversibility="beam",
        runner=_run_frame,
        beam_seconds=lambda a: _frame_seconds(a["size"], a["dwell_s"]),
        via=("acquire_single_frame", 'request_workflow(workflow="single_frame")'),
    ),
    Experiment(
        id="preview_pair",
        doc="Acquire two HAADF frames with the same settings.",
        permission="workflow",
        params=_FRAME_PARAMS,
        requires=("acquire_haadf",),
        effects=("two HAADF scans", "two archived NXem runs"),
        reversibility="beam",
        runner=_run_frame,
        beam_seconds=lambda a: _frame_seconds(a["size"], a["dwell_s"]),
        runs=2,
        via=('request_workflow(workflow="preview_pair")',),
    ),
    Experiment(
        id="point_eds",
        doc=("HAADF survey, beam parked at one position, then one EDS "
             "spectrum. No diffraction."),
        permission="acquire",
        params=(
            _SAMPLE,
            Param("row_fraction", "number", _FRACTION_DOC, default=0.0,
                  minimum=-0.95, maximum=0.95),
            Param("col_fraction", "number", _FRACTION_DOC, default=0.0,
                  minimum=-0.95, maximum=0.95),
            Param("eds_dwell_s", "number", "EDS collection time at the point",
                  minimum=0.01, maximum=30.0, unit="s"),
            _SURVEY_SIZE, _SURVEY_DWELL,
        ),
        requires=("acquire_haadf", "acquire_eds"),
        effects=("one HAADF survey scan", "beam parked at one point for the EDS dwell",
                 "one archived NXem run"),
        reversibility="beam",
        runner=_run_point_eds,
        beam_seconds=lambda a: (_frame_seconds(a["survey_size"], a["survey_dwell_s"])
                                + a["eds_dwell_s"]),
    ),
    Experiment(
        id="eds_map",
        doc=("HAADF survey, then a spectrum image over a rows x cols grid, "
             "acquired natively by the spectrometer in repeated sweeps."),
        permission="acquire",
        params=(
            _SAMPLE,
            Param("rows", "integer", "Map rows", default=16, minimum=4, maximum=64),
            Param("cols", "integer", "Map columns", default=16, minimum=4, maximum=64),
            Param("dwell_per_pixel_s", "number", "EDS dwell per map pixel per sweep",
                  minimum=0.001, maximum=1.0, unit="s"),
            Param("sweeps", "integer", "Passes over the whole grid", default=1,
                  minimum=1, maximum=50),
            _SURVEY_SIZE, _SURVEY_DWELL,
        ),
        requires=("acquire_haadf", "acquire_eds_map"),
        effects=("one HAADF survey scan",
                 "beam rastered over the map grid for sweeps x pixels x dwell",
                 "one archived NXem run"),
        reversibility="beam",
        runner=_run_eds_map,
        beam_seconds=lambda a: (_frame_seconds(a["survey_size"], a["survey_dwell_s"])
                                + a["sweeps"] * a["rows"] * a["cols"]
                                * a["dwell_per_pixel_s"]),
    ),
    Experiment(
        id="particle_survey",
        doc=("HAADF survey, archived, then particles found on it. Returns a "
             "survey_id and a numbered particle table for particle_eds or "
             "particle_4dstem. purpose sets the scan route: a 4dstem survey "
             "cannot be used for EDS, nor the reverse."),
        permission="acquire",
        params=(
            _SAMPLE,
            Param("purpose", "string", "What the particles will be measured with",
                  choices=("4dstem", "eds")),
            Param("survey_size", "integer", "Survey frame edge, pixels", default=256,
                  choices=(128, 256, 512)),
            Param("survey_dwell_s", "number", "Survey dwell per pixel", default=2e-5,
                  minimum=1e-7, maximum=5e-5, unit="s"),
            Param("detection_threshold", "number",
                  "Particle detection threshold: lower finds fainter particles",
                  default=0.2, minimum=0.02, maximum=0.9),
        ),
        requires=("acquire_haadf", "acquire_haadf_mdp"),
        effects=("one HAADF survey scan, archived", "particle detection, no further beam"),
        reversibility="beam",
        runner=_run_particle_survey,
        imports=("scipy", "skimage"),
        beam_seconds=lambda a: _frame_seconds(a["survey_size"], a["survey_dwell_s"]),
    ),
    Experiment(
        id="particle_eds",
        doc=("One EDS spectrum at the centre of each chosen particle of an "
             "eds survey, each with its own HAADF to measure drift. One run "
             "per particle."),
        permission="acquire",
        params=(
            _SURVEY_ID, _PARTICLES,
            Param("eds_dwell_s", "number", "EDS collection time per particle",
                  minimum=0.01, maximum=30.0, unit="s"),
        ),
        requires=("acquire_haadf", "acquire_eds"),
        effects=("per particle: one HAADF scan the size of the survey",
                 "per particle: beam parked at its centre for the EDS dwell",
                 "one archived NXem run per particle"),
        reversibility="beam",
        runner=_run_particle_eds,
        imports=("scipy", "skimage"),
        # Per particle the spectrum; the coordinator adds each particle's
        # HAADF, which is the survey's size and dwell.
        beam_seconds=lambda a: a["eds_dwell_s"],
        runs=lambda a: len(a["particles"]),
        survey="eds",
        check=_check_particles,
    ),
    Experiment(
        id="particle_4dstem",
        doc=("4D-STEM on chosen particles of a 4dstem survey: a square grid of "
             "scan_points over each one's box, one camera pattern per point, "
             "registered to the survey first (else skipped). One run per particle."),
        permission="acquire",
        params=(
            _SURVEY_ID, _PARTICLES,
            Param("scan_points", "integer", "Points along each side of the square grid",
                  default=10, minimum=4, maximum=32),
            Param("ed_exposure_s", "number",
                  "Camera exposure per pattern (the camera rounds to its own steps)",
                  default=0.0172, minimum=0.0172, maximum=2.0, unit="s"),
        ),
        requires=("acquire_haadf_mdp", "mdp_hold_begin", "acquire_ed_at"),
        effects=("per particle: survey scan, HAADF out, beam held one exposure "
                 "per point, HAADF back",),
        reversibility="beam",
        runner=_run_particle_4dstem,
        imports=("scipy", "skimage"),
        # Per particle each point's exposure and hold; the coordinator adds
        # each particle's own survey, which is the reference survey's size and dwell.
        beam_seconds=lambda a: (a["scan_points"] ** 2
                                * (a["ed_exposure_s"] + POINT_OVERHEAD_S)),
        runs=lambda a: len(a["particles"]),
        survey="4dstem",
        check=_check_4dstem,
        hardware_gate="the camera's safe dose is unchecked on hardware",
    ),
)}

#: Experiments nimbus has that an agent may not request, and why. Listed so an
#: agent can say why a request is refused rather than guess at a near miss.
EXCLUDED: dict[str, str] = {
    "point_ed": ("diffraction on a bottom-mounted camera is a hardware risk and "
                 "needs a scientist beside the column"),
    "saed": "diffraction on a bottom-mounted camera; needs a scientist beside the column",
    "point_multimodal": "includes diffraction; needs a scientist beside the column",
    "tilt_series": "moves the stage through a long series; not a single acquisition",
    "particle_loop": ("a closed loop that picks its own particles; request a "
                      "particle_survey, then particle_eds or particle_4dstem on the "
                      "particles the scientist chooses"),
    "nanobeam_alignment": "writes optics; the alignment engine runs only under the operator",
}

PROFILES: dict[str, Profile] = {p.id: p for p in (
    Profile(
        id="jeol-f200",
        description="JEOL JEM-F200 with FEMTUS EDS, as measured on the column.",
        limits=(
            Limit(
                experiment="eds_map", parameter="dwell_per_pixel_s", maximum=0.09,
                unit="s",
                source=("measured on the JEM-F200, 2026-08-25: FEMTUS accepts "
                        "over-range DwellTime and collects nothing (5 s reached "
                        "0 of 64 pixels twice); its server refuses above 90 ms"),
            ),
        ),
    ),
    Profile(
        id="unprofiled",
        description=("No instrument ceilings recorded. Only the interface's own "
                     "bounds apply."),
    ),
)}
