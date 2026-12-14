"""Acquisition must work on a machine that has none of the analysis stack.

The JEOL PC cannot have nimbus installed, and that is not unusual — a
microscope PC is often offline, locked down, or not yours to change. Before
2026-08-16 ``pip install nimbus`` pulled opencv, scikit-learn, scikit-image
and scipy as *hard* requirements, so moving a single HAADF frame demanded a
Gaussian process regressor. The four are now an ``analysis`` extra.

These tests run with those four blocked at the import system, which is the
only honest way to check it from a machine that has them installed. Blocking
is done by inserting ``None`` into ``sys.modules``: Python raises
``ImportError`` for that, exactly as if the package were absent.

They also protect the *reason*. It is easy to reintroduce the dependency by
accident — an import added to a shared module, or an eager re-export in a
package ``__init__`` — and nothing else in the suite would notice, because
every development machine has all four installed.
"""

from __future__ import annotations

import builtins
import importlib
import sys

import numpy as np
import pytest

#: Every top-level module the ``analysis`` extra provides.
ANALYSIS_MODULES = ("cv2", "sklearn", "skimage", "scipy")


@pytest.fixture
def without_analysis(monkeypatch):
    """Make the analysis stack unimportable for the duration of a test.

    Also drops any nimbus module already imported, so a module cached by an
    earlier test cannot mask a fresh import that would fail.
    """
    for name in list(sys.modules):
        if name.startswith("nimbus") or name.split(".")[0] in ANALYSIS_MODULES:
            monkeypatch.delitem(sys.modules, name, raising=False)

    blocked = tuple(ANALYSIS_MODULES)
    real_import = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name.split(".")[0] in blocked:
            raise ImportError(f"No module named {name.split('.')[0]!r}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    yield


# --- the acquisition path stands alone -----------------------------------


def test_the_jeol_client_imports_without_the_analysis_stack(without_analysis):
    """Client, transport, types, snapshot, sink — the whole acquisition chain."""
    for module in (
        "nimbus.microscopes.jeol",
        "nimbus.microscopes.transport",
        "nimbus.microscopes.types",
        "nimbus.microscopes.geometry",
        "nimbus.metadata.snapshot",
        "nimbus.nxem.sink",
        "nimbus.nxem.build",
        "nimbus.runs.sink",
        "nimbus.catalog.record",
        # The single-frame experiment is what a bring-up session runs, so it
        # must import on the acquisition-only stack like everything else.
        "nimbus.runs.storage",
        "nimbus.experiments.single_frame",
        # The experiments that only acquire. tilt_series and particle_loop
        # are deliberately absent: they genuinely analyse — cross-correlation
        # alignment between tilts, blob detection to find particles — so
        # needing the extra is correct, and asserted separately below.
        "nimbus.experiments.point_eds",
        "nimbus.experiments.eds_map",
        "nimbus.tools.acquire",
    ):
        importlib.import_module(module)


def test_a_frame_can_be_acquired_without_the_analysis_stack(without_analysis):
    """Not just importable — usable. Acquire a frame and read its calibration."""
    from nimbus.microscopes.jeol import F200Microscope
    from nimbus.microscopes.transport import InProcessTransport

    handlers = {
        "identify": lambda msg: {"model": "f200", "gun_type": 3},
        "acquire_haadf": lambda msg: (np.zeros((8, 8), dtype=np.int16), 2e-9),
    }
    mic = F200Microscope(InProcessTransport(handlers))
    frame = mic.acquire_haadf(dwell=1e-6, shape=(8, 8))

    assert frame.image.shape == (8, 8)
    assert frame.pixel_size_m == pytest.approx(2e-9)


def test_the_server_needs_neither_nimbus_nor_the_analysis_stack():
    """``servers/jeol/server.py`` is a two-file drop onto the microscope PC.

    It may import from the bundle it ships with — ``runlock`` and ``lutscan``,
    both stdlib-plus-numpy — so the footprint on that machine stays pyzmq +
    numpy + PyJEM. Asserted against ``SERVER_FILES`` rather than a hand-written
    list, so an import and the bundle cannot drift apart: an import of
    something not staged breaks the deployment, and a file staged for nothing
    is dead weight nobody removes.

    A single convenience import from ``nimbus.metadata`` or
    ``nimbus.microscopes`` would quietly end this property, and nobody would
    find out until the next time somebody stood at the instrument.
    """
    import ast
    import pathlib

    src = pathlib.Path("src/nimbus/servers/jeol/server.py")
    tree = ast.parse(src.read_text())

    internal = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level:
            internal.add("." * node.level + (node.module or ""))
        elif isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
            "nimbus"
        ):
            internal.add(node.module)

    from nimbus.tools.stage_server import SERVER_FILES

    staged = {
        ".." + pathlib.Path(relative).stem
        for relative in SERVER_FILES
        if relative.startswith("servers/") and not relative.endswith("__init__.py")
    }
    assert internal <= staged, (
        f"the JEOL server imports {sorted(internal - staged)}, which "
        f"stage-server does not ship (it stages {sorted(staged)}). It is copied "
        "onto a microscope PC that cannot install nimbus, so every import here "
        "is another file that has to travel with it."
    )

    import sys

    # Python's own list of standard-library modules rather than a hand-kept
    # subset: the property is "stdlib only", and a hand list both drifts and
    # wrongly flags stdlib modules nobody thought to add (inspect, re and
    # subprocess, when runlock started reporting the server's build).
    runlock = ast.parse(pathlib.Path("src/nimbus/servers/runlock.py").read_text())
    imported = {
        alias.name.split(".")[0]
        for node in ast.walk(runlock)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        (node.module or "").split(".")[0]
        for node in ast.walk(runlock)
        if isinstance(node, ast.ImportFrom) and not node.level
    }
    third_party = imported - set(sys.stdlib_module_names) - {"__future__"}
    assert not third_party, f"runlock.py gained third-party imports: {third_party}"


# --- absence is reported, not merely raised ------------------------------


@pytest.mark.parametrize(
    "module, feature",
    [
        ("nimbus.processing.particle_finding", "Particle finding"),
        ("nimbus.procedures.autofocus", "Autofocus"),
        ("nimbus.procedures.stage_alignment", "Stage alignment"),
    ],
)
def test_an_analysis_module_names_the_extra_it_needs(without_analysis, module, feature):
    """The message has to be an instruction, not a puzzle.

    ``ModuleNotFoundError: No module named 'cv2'`` on an instrument PC in the
    middle of a session tells you nothing about what to do.
    """
    with pytest.raises(ImportError) as excinfo:
        importlib.import_module(module)

    message = str(excinfo.value)
    assert feature in message
    assert "pip install 'nimbus[analysis]'" in message


def test_the_named_error_is_still_an_importerror(without_analysis):
    """``except ImportError`` around an optional feature keeps working."""
    from nimbus._optional import MissingAnalysisDependency

    assert issubclass(MissingAnalysisDependency, ImportError)


def test_an_install_hint_replaces_the_pip_line():
    """Not every optional dependency is a pip install.

    PyJEM ships with the microscope software; telling someone to pip install
    it is worse than saying nothing, so the caller can supply the real
    instruction instead.
    """
    from nimbus._optional import MissingOptionalDependency, missing

    error = missing(
        "Talking to the JEOL",
        ImportError("No module named 'PyJEM'"),
        extra="jeol",
        install_hint="PyJEM ships with the microscope software.",
    )

    assert isinstance(error, MissingOptionalDependency)
    message = str(error)
    assert "PyJEM ships with the microscope software." in message
    assert "pip install" not in message


# --- the companion server, which is a web app the kernel does not need ----


#: Every top-level module the ``companion`` extra provides.
COMPANION_MODULES = ("fastapi", "uvicorn")


@pytest.fixture
def without_companion(monkeypatch):
    """Make fastapi and uvicorn unimportable for the duration of a test."""
    for name in list(sys.modules):
        if name.startswith("nimbus") or name.split(".")[0] in COMPANION_MODULES:
            monkeypatch.delitem(sys.modules, name, raising=False)

    blocked = tuple(COMPANION_MODULES)
    real_import = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name.split(".")[0] in blocked:
            raise ImportError(f"No module named {name.split('.')[0]!r}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    yield


def test_the_kernel_half_of_the_companion_imports_without_the_web_stack(
    without_companion,
):
    """``mirror``/``attend``/``CompanionView`` run in the notebook kernel.

    The kernel publishes frames over ZMQ; only the process that serves them to
    a browser needs fastapi. Importing the package must not drag the web half
    in behind it.
    """
    companion = importlib.import_module("nimbus.companion")

    assert set(companion.__all__) == {"CompanionView", "attend", "mirror"}
    for name in COMPANION_MODULES:
        assert name not in sys.modules, f"{name} was imported as a side effect"


def test_the_companion_server_names_the_extra_it_needs(without_companion):
    """Starting the server without fastapi says which install fixes it."""
    from nimbus._optional import MissingOptionalDependency

    with pytest.raises(MissingOptionalDependency) as excinfo:
        importlib.import_module("nimbus.companion.server")

    message = str(excinfo.value)
    assert "companion server" in message
    assert "pip install 'nimbus[companion]'" in message


def test_the_acquisition_chain_survives_the_web_stack_being_absent(without_companion):
    """The companion extra is not a back door into the acquisition path."""
    for module in (
        "nimbus.microscopes.jeol",
        "nimbus.microscopes.transport",
        "nimbus.metadata.snapshot",
        "nimbus.experiments.single_frame",
        "nimbus.tools.acquire",
    ):
        importlib.import_module(module)


# --- the lazy re-exports, which are the easy thing to undo ----------------


def test_a_light_workflow_does_not_drag_in_a_heavy_sibling(without_analysis):
    """``eds_map_scan`` needs nothing from the analysis stack.

    It used to require all of it anyway: ``workflows/__init__.py`` (now ``procedures/``) eagerly
    imported ``autofocus`` (scikit-learn) and ``stage_alignment``
    (scikit-image), and importing any submodule runs the package ``__init__``.
    So the EDS-map experiment depended on a Gaussian process regressor it
    never calls.
    """
    importlib.import_module("nimbus.procedures.eds_map_scan")
    importlib.import_module("nimbus.procedures.grid_scan")
    importlib.import_module("nimbus.experiments.eds_map")


def test_importing_the_package_root_is_free(without_analysis):
    """``import nimbus.procedures`` / ``nimbus.processing`` must not import them."""
    importlib.import_module("nimbus.procedures")
    importlib.import_module("nimbus.processing")

    for name in ANALYSIS_MODULES:
        assert name not in sys.modules, f"{name} was imported as a side effect"


def test_the_lazy_exports_still_export(without_analysis):
    """Laziness must not quietly drop a name from the public surface."""
    workflows = importlib.import_module("nimbus.procedures")
    processing = importlib.import_module("nimbus.processing")

    assert set(workflows.__all__) == {
        "AlignmentResult",
        "EucentricOutOfFrame",
        "EucentricResult",
        "GridScanResult",
        "LiveView",
        "StageBookmark",
        "TiltDisplacement",
        "align_to_reference",
        "bayesian_optimisation",
        "eds_map_scan",
        "evaluate_focus_quality",
        "find_eucentric_height",
        "haadf_grid_scan",
        "live_view",
        "measure_actual_displacement",
        "measure_tilt_displacement",
        "remote_recenter",
        "restore_state",
        "save_state",
    }
    assert set(processing.__all__) == {
        "ParticleFinding",
        "StackAlignment",
        "align_tilt_stack",
        "align_tracked_result",
        "save_aligned_stack",
    }

    # A lazily-exported name from a light module resolves normally.
    assert callable(workflows.eds_map_scan)

    # An unknown name is an AttributeError, not a confusing ImportError.
    with pytest.raises(AttributeError):
        workflows.no_such_workflow


def test_a_lazy_name_survives_being_looked_up_twice():
    """The submodule must not shadow the function it exports.

    ``eds_map_scan`` is both a module and the function inside it. Importing
    the module binds it as an attribute of ``nimbus.procedures``, and module
    ``__getattr__`` only runs when normal lookup *fails* — so a naive
    implementation returns the function once and the module ever after. The
    first call works, the second raises ``TypeError: 'module' object is not
    callable``, and the traceback points at the caller rather than at the
    export.
    """
    import nimbus.procedures as workflows

    first = workflows.eds_map_scan
    second = workflows.eds_map_scan

    assert first is second
    assert callable(first), "the submodule shadowed the function it exports"

    from nimbus.procedures import eds_map_scan

    assert callable(eds_map_scan)


def test_every_export_resolves_when_the_stack_is_present():
    """With the extra installed, every lazy name still reaches its object."""
    for module in ANALYSIS_MODULES:
        pytest.importorskip(module, reason="the `analysis` extra")
    import nimbus.processing as processing
    import nimbus.procedures as workflows

    for name in workflows.__all__:
        assert getattr(workflows, name) is not None
    for name in processing.__all__:
        assert getattr(processing, name) is not None


# --- the packaging metadata has to agree ---------------------------------


def test_the_four_are_declared_optional_and_not_required():
    """Guard the pyproject itself.

    The lazy imports above are only half the fix; if the four reappear in
    ``[project].dependencies`` the install is fat again and every test here
    still passes.
    """
    try:
        import tomllib
    except ModuleNotFoundError:  # pragma: no cover - Python 3.10
        pytest.skip("tomllib needs Python 3.11+")

    import pathlib

    data = tomllib.loads(pathlib.Path("pyproject.toml").read_text())
    core = " ".join(data["project"]["dependencies"])
    extra = " ".join(data["project"]["optional-dependencies"]["analysis"])

    for package in ("scikit-learn", "scikit-image", "opencv-python", "scipy"):
        assert package not in core, f"{package} is back in the core install"
        assert package in extra, f"{package} vanished from the analysis extra"

    assert "numpy" in core and "pyzmq" in core, "acquisition still needs these"


@pytest.mark.parametrize(
    "module, feature",
    [
        ("nimbus.experiments.tomography", "Stage alignment"),
        ("nimbus.experiments.multi_modal_particle", "Particle finding"),
    ],
)
def test_the_analysing_experiments_name_the_extra_they_need(
    without_analysis, module, feature
):
    """Two experiments genuinely need the analysis stack, and say so.

    ``tilt_series`` cross-correlates successive tilts to correct stage drift;
    ``particle_loop`` finds blobs to decide where to point the beam. Both are
    *deciding where to look*, which is exactly what the extra is for — so
    requiring it is right, and the only question is whether the failure is
    legible.

    Archiving is unaffected: all five write NXem through numpy and pyzmq alone.
    What needs the extra is choosing the next position, not recording it.
    """
    with pytest.raises(ImportError) as excinfo:
        importlib.import_module(module)

    message = str(excinfo.value)
    assert feature in message
    assert "pip install 'nimbus[analysis]'" in message
