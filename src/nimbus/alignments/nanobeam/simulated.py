"""A simulated column and operator for running the nanobeam alignment on the mock.

For the ``examples/`` notebooks and tests: ``align_nanobeam`` needs motorised
apertures (the mock has none) and an operator who answers each handover the
way the per-CM loop expects -- condense with the OLf knob, then turn it back.
Nothing here touches a microscope.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

#: The small condenser aperture's hole on the simulated column.
SMALL_CLA_HOLE = 2
#: How far above the reference OLf the simulated operator condenses.
CONDENSE_BY = 0x800
#: The simulated operator's maximum OLf, above the reference.
OLF_MAX_ABOVE = 0x1000


@dataclass
class SimulatedColumn:
    microscope: Any
    ask: Callable[[str], str]
    olf_max: int
    small_cla_hole: int
    reference_olf: int


def with_motorised_apertures(scope: Any, cla_hole: int = SMALL_CLA_HOLE) -> Any:
    """Give a mock ``set_aperture_hole``/``get_aperture`` (the CLA starts on ``cla_hole``)."""
    scope.aperture_holes = {"CLA": cla_hole, "OLA": 0}

    def set_aperture_hole(aperture: str, hole: int) -> dict:
        before = scope.aperture_holes[aperture]
        scope.aperture_holes[aperture] = hole
        return {"aperture": aperture, "hole": hole, "open": hole == 0,
                "hole_before": before, "seconds": 0.0}

    scope.set_aperture_hole = set_aperture_hole
    scope.get_aperture = lambda aperture: {"aperture": aperture,
                                           "hole": scope.aperture_holes[aperture],
                                           "open": scope.aperture_holes[aperture] == 0}
    return scope


def simulated_operator(scope: Any, *, say: Callable[[str], None] | None = print) -> Callable[[str], str]:
    """Answers ``done``; condenses with the OLf knob and turns it back when asked."""
    reference = scope.get_optics_state()["lenses"]["OLf"]["value"]

    def ask(prompt: str) -> str:
        if say is not None:
            say("  [operator] " + prompt.splitlines()[0][:100])
        if "Condense the beam with OLf" in prompt:
            scope.set_lens_for_test("OLf", reference + CONDENSE_BY)
        if "turn the OLf knob back" in prompt:
            scope.set_lens_for_test("OLf", reference)
        return "done"

    return ask


def simulated_column(*, specimen: bool = True, say: Callable[[str], None] | None = print) -> SimulatedColumn:
    """A mock F200 ready for ``align_nanobeam``: MAG, HAADF in, small CA in, an operator."""
    from ...microscopes.mock import DetectorMockMicroscope

    scope = DetectorMockMicroscope(haadf_inserted=True)
    if specimen:
        from ...microscopes.specimen_sim import SpecimenPhantom

        scope.specimen = SpecimenPhantom()
    scope.select_function_mode("MAG")
    with_motorised_apertures(scope)
    reference = scope.get_optics_state()["lenses"]["OLf"]["value"]
    return SimulatedColumn(microscope=scope, ask=simulated_operator(scope, say=say),
                           olf_max=reference + OLF_MAX_ABOVE, small_cla_hole=SMALL_CLA_HOLE,
                           reference_olf=reference)
