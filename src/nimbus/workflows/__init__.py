"""Workflows. The two that need the ``analysis`` extra are imported lazily.

``autofocus`` (scikit-learn, scipy) and ``stage_alignment`` (scikit-image) are
the only modules here that need anything beyond numpy. Re-exporting them
eagerly made that distinction meaningless: importing
``nimbus.workflows.eds_map_scan`` ran this file, which imported ``autofocus``,
which imported scikit-learn — so the EDS-map experiment required a Gaussian
process regressor it never calls, on a machine that may only be moving frames.

``eds_map_scan`` and ``grid_scan`` stay **eager**, deliberately. They are free
to import, and ``eds_map_scan`` is both a module name and the function name
inside it. A lazily-exported name that collides with its own submodule cannot
work reliably: importing the submodule binds it as an attribute of this
package, and module ``__getattr__`` only runs when normal lookup *fails*, so
whichever happens first wins and the name resolves to the module ever after.
Laziness is worth it for a dependency worth avoiding, not for a free import.
"""

from __future__ import annotations

from typing import Any

from .drift import DRIFT_BAND_TARGET_S, DriftRate, band_bounds, measure_drift_rate
from .eds_map_scan import eds_map_scan
from .grid_scan import GridScanResult, haadf_grid_scan
from .live_view import LiveView, live_view, remote_recenter
from .stage_bookmark import StageBookmark, restore_state, save_state

#: Exported name -> submodule that defines it. Heavy modules only; none of
#: these names collides with the module it comes from.
_LAZY: dict[str, str] = {
    "bayesian_optimisation": "autofocus",
    "evaluate_focus_quality": "autofocus",
    "AlignmentResult": "stage_alignment",
    "align_to_reference": "stage_alignment",
    "measure_actual_displacement": "stage_alignment",
    "EucentricOutOfFrame": "eucentric",
    "EucentricResult": "eucentric",
    "TiltDisplacement": "eucentric",
    "find_eucentric_height": "eucentric",
    "measure_tilt_displacement": "eucentric",
}

__all__ = sorted(
    [
        *_LAZY,
        "DRIFT_BAND_TARGET_S",
        "DriftRate",
        "band_bounds",
        "measure_drift_rate",
        "eds_map_scan",
        "GridScanResult",
        "haadf_grid_scan",
        "LiveView",
        "live_view",
        "remote_recenter",
        "StageBookmark",
        "save_state",
        "restore_state",
    ]
)


def __getattr__(name: str) -> Any:
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    value = getattr(import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return __all__
