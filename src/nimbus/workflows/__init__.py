"""Deprecated: ``nimbus.workflows`` was split on 2026-12-13 (after 2.1.0).

- closed-loop steps (autofocus, eucentric, stage alignment, beam shift, live
  view, grid scan, EDS map scan, stage bookmark) -> ``nimbus.procedures``
- the nanobeam alignment and what it needs -> ``nimbus.alignments``
  (``optics_session``, ``decision_records``, ``check_frames``) and
  ``nimbus.alignments.nanobeam`` (``procedure``, ``controllers``,
  ``observers``, ``normal_stem``, ``capture``)

"Workflow" now means a session in an ``examples/`` notebook. This shim keeps
old imports working, including ``import nimbus.workflows.<module>``: each old
submodule name resolves to the SAME module object at its new path, so private
names and ``mock.patch("nimbus.workflows....")`` still work. It warns once, and
will be removed in a later release.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import sys
import warnings
from typing import Any

#: Old submodule -> its module now.
MOVED: dict[str, str] = {
    "autofocus": "nimbus.procedures.autofocus",
    "beam_shift": "nimbus.procedures.beam_shift",
    "eds_map_scan": "nimbus.procedures.eds_map_scan",
    "eucentric": "nimbus.procedures.eucentric",
    "grid_scan": "nimbus.procedures.grid_scan",
    "live_view": "nimbus.procedures.live_view",
    "stage_alignment": "nimbus.procedures.stage_alignment",
    "stage_bookmark": "nimbus.procedures.stage_bookmark",
    "optics_session": "nimbus.alignments.optics_session",
    "decision_records": "nimbus.alignments.decision_records",
    "check_frames": "nimbus.alignments.check_frames",
    "nanobeam_procedure": "nimbus.alignments.nanobeam.procedure",
    "alignment_controllers": "nimbus.alignments.nanobeam.controllers",
    "observers": "nimbus.alignments.nanobeam.observers",
    "normal_stem": "nimbus.alignments.nanobeam.normal_stem",
    "nanobeam_capture": "nimbus.alignments.nanobeam.capture",
}

warnings.warn(
    "nimbus.workflows is deprecated: use nimbus.procedures (autofocus, eucentric, stage "
    "alignment, live view, ...) or nimbus.alignments (the nanobeam alignment).",
    DeprecationWarning,
    stacklevel=2,
)


class _Alias(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """``nimbus.workflows.<old>`` -> the module at its new path, the same object.

    The import system stamps the alias spec onto the module it is given; the
    real one is put back in ``exec_module``, so the module still knows its own
    name and path (reload, pickling, tracebacks).
    """

    def __init__(self) -> None:
        self._real_specs: dict[str, Any] = {}

    def find_spec(self, fullname: str, path: Any = None, target: Any = None):
        prefix, _, leaf = fullname.rpartition(".")
        if prefix == __name__ and leaf in MOVED:
            return importlib.util.spec_from_loader(fullname, self)
        return None

    def create_module(self, spec):
        module = importlib.import_module(MOVED[spec.name.rpartition(".")[2]])
        self._real_specs[spec.name] = module.__spec__
        return module

    def exec_module(self, module) -> None:
        real = self._real_specs.pop(module.__spec__.name, None)
        if real is not None:
            module.__spec__ = real


if not any(isinstance(f, _Alias) for f in sys.meta_path):
    sys.meta_path.insert(0, _Alias())

# The old package imported these four eagerly and exported their functions,
# two of which share their module's name (``eds_map_scan``, ``live_view``).
# Registering the modules as already loaded keeps a later
# ``import nimbus.workflows.eds_map_scan`` from rebinding the name to the
# module, as it never did before. They are cheap: numpy only.
from nimbus.procedures import (  # noqa: E402
    GridScanResult,
    LiveView,
    StageBookmark,
    eds_map_scan,
    haadf_grid_scan,
    live_view,
    remote_recenter,
    restore_state,
    save_state,
)

for _leaf in ("eds_map_scan", "grid_scan", "live_view", "stage_bookmark"):
    sys.modules.setdefault(f"{__name__}.{_leaf}", importlib.import_module(MOVED[_leaf]))
del _leaf


def __getattr__(name: str) -> Any:
    # The old package's own exports first: ``eds_map_scan`` and ``live_view``
    # were both a submodule and a function there, and the function won.
    procedures = importlib.import_module("nimbus.procedures")
    if name in procedures.__all__:
        return getattr(procedures, name)
    if name in MOVED:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    import nimbus.procedures as procedures

    return sorted(set(MOVED) | set(procedures.__all__))
