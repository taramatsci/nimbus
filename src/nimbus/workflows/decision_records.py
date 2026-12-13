"""What was decided during an alignment, by whom, and on what evidence.

One record per decision: a controller computing a correction, an operator
answering a question, the engine moving to the next step or handing over. The
log is the machine-written version of the hand-kept setup log of 2026-11-05,
and it is what makes a run replayable: the state before, the observation the
decision rested on, the action, the state after, and who decided.

Plain data throughout (no numpy, no images), so a log serialises to JSON
lines and can be archived beside the run.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

#: Who can decide. ``controller`` is deterministic code; ``operator`` is a
#: person at the console; ``engine`` is the procedure moving between steps.
#: ML and LLM deciders will be added here when they exist, and only then.
DECIDERS = ("controller", "operator", "engine")

#: Fields of the optics state worth carrying per record: everything an
#: alignment step writes, plus the mode. The full state is in the archive.
_DIGEST_LENSES = ("CL1", "CL2", "CL3", "CM", "OLf")
_DIGEST_DEFLECTORS = ("BA1", "BA2", "CL_STIG", "PLA")


def optics_digest(state: dict[str, Any] | None) -> dict[str, Any] | None:
    """The part of an optics state an alignment decision depends on."""
    if not state:
        return None
    lenses = state.get("lenses") or {}
    deflectors = state.get("deflectors") or {}
    mode = state.get("function_mode") or {}
    return {
        "function_mode": {"index": mode.get("index"), "name": mode.get("name")},
        "lenses": {n: dict(lenses[n]) for n in _DIGEST_LENSES if n in lenses},
        "deflectors": {n: list(deflectors[n]) for n in _DIGEST_DEFLECTORS if n in deflectors},
    }


@dataclass
class DecisionRecord:
    step: str
    decided_by: str
    #: What was decided, in a few words: "correct BA1", "converged",
    #: "hand over: centre the condenser aperture".
    decision: str
    iteration: int = 0
    observation: dict[str, Any] | None = None
    #: The write made, if any: knob, before, after.
    action: dict[str, Any] | None = None
    state_before: dict[str, Any] | None = None
    state_after: dict[str, Any] | None = None
    #: Free-form numbers the decision used (tolerance, response matrix, ...).
    reasoning: dict[str, Any] = field(default_factory=dict)
    taken_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def __post_init__(self) -> None:
        if self.decided_by not in DECIDERS:
            raise ValueError(f"decided_by must be one of {DECIDERS}, not {self.decided_by!r}")


class DecisionLog:
    """An append-only list of :class:`DecisionRecord`, with JSON-lines output."""

    def __init__(self) -> None:
        self.records: list[DecisionRecord] = []

    def add(self, record: DecisionRecord) -> DecisionRecord:
        self.records.append(record)
        return record

    def for_step(self, step: str) -> list[DecisionRecord]:
        return [r for r in self.records if r.step == step]

    def to_dicts(self) -> list[dict[str, Any]]:
        return [asdict(r) for r in self.records]

    def write_jsonl(self, path: str | Path) -> Path:
        path = Path(path)
        with path.open("w", encoding="utf-8") as fh:
            for row in self.to_dicts():
                fh.write(json.dumps(row, default=_jsonable) + "\n")
        return path

    @staticmethod
    def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
        with Path(path).open(encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]


def _jsonable(value: Any) -> Any:
    """numpy scalars and tuples, which observations can carry."""
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, tuple):
        return list(value)
    return str(value)
