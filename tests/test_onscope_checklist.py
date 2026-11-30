"""Guards on the on-scope checklist, enforced from a laptop.

``tests/test_instrument_discovery.py`` is the only nimbus code that runs on the
JEOL PC, and it runs there at most once a day with a specimen loaded. Every
defect in it costs a session, and three already have:

* a bare ``print()`` swallowed checks 06, 12 and 99 in the first run;
* the same defect took check 08's stage positions in the second, because the
  fix verified each check captured *something* rather than everything;
* the plain-script runner gated active checks by matching substrings of their
  names, so a new check that moved the stage would have run **unguarded**
  unless someone remembered to extend the list.

None of those needed an instrument to catch. They needed someone to look, and
looking is what a test is for. These parse the checklist rather than running
it, so they hold off-scope, on any machine, in the ordinary suite.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

CHECKLIST = pathlib.Path(__file__).parent / "test_instrument_discovery.py"
TREE = ast.parse(CHECKLIST.read_text(encoding="utf-8"))

#: Top-level check functions, in definition order.
CHECKS = [
    node
    for node in TREE.body
    if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")
]

#: PyJEM calls that change instrument state rather than reading it. Anything
#: here puts a check behind ``NIMBUS_ONSCOPE_ACTIVE=1``.
MUTATING_CALLS = frozenset(
    {
        "snapshot_rawdata",  # acquires — uses the beam
        "set_imaging_area",
        "set_scanmode",
        "set_exposuretime",
        "livescan",
        "SetXRel",
        "SetYRel",
        "SetZRel",
        "SetTXRel",
        "SetTYRel",
        "SetTiltXAngle",
        "SetTiltYAngle",
        "SetObjFocus",
        "SetDefocus",
        "retract",
    }
)


def _calls(node):
    return [n for n in ast.walk(node) if isinstance(n, ast.Call)]


def _is_active(check) -> bool:
    return any(
        getattr(dec, "id", "") == "active_only" for dec in check.decorator_list
    )


def _mutations(check) -> set[str]:
    """Instrument-changing calls made by a check, directly or via a helper."""
    found = set()
    for call in _calls(check):
        func = call.func
        if isinstance(func, ast.Attribute):
            if func.attr in MUTATING_CALLS:
                found.add(func.attr)
            # ``det.insert()`` moves a detector; ``some_list.insert(0, x)``
            # does not. Arity separates them — list.insert always takes two.
            elif func.attr == "insert" and not call.args:
                found.add("insert")
        elif isinstance(func, ast.Name) and func.id == "_haadf_detector":
            for keyword in call.keywords:
                if keyword.arg == "insert" and getattr(keyword.value, "value", False):
                    found.add("_haadf_detector(insert=True)")
    return found


def test_there_are_checks_to_guard():
    """A silent zero would make every test here vacuously pass."""
    assert len(CHECKS) >= 15, f"only found {len(CHECKS)} checks — did parsing break?"


@pytest.mark.parametrize("check", CHECKS, ids=lambda c: c.name)
def test_no_check_uses_a_bare_print(check):
    """Output must go through ``_report``/``_detail``, which the report captures.

    ``print`` alone goes to a terminal that is then closed. Two sessions' worth
    of findings were lost that way — the second time after a fix that only
    checked each test produced *some* captured output, which passed while
    check 08's stage positions went to the terminal and nowhere else.
    """
    bare = [
        call
        for call in _calls(check)
        if isinstance(call.func, ast.Name) and call.func.id == "print"
    ]
    assert not bare, (
        f"{check.name} calls print() at line {bare[0].lineno}. Use _report for a "
        "finding and _detail for a supporting line, or it will not reach the "
        "report file — which is the only thing that leaves the microscope PC."
    )


@pytest.mark.parametrize("check", CHECKS, ids=lambda c: c.name)
def test_every_check_reports_a_finding(check):
    """A check that records nothing cannot be read back, so it did not happen."""
    reports = [
        call
        for call in _calls(check)
        if isinstance(call.func, ast.Name) and call.func.id == "_report"
    ]
    assert reports, (
        f"{check.name} never calls _report, so it contributes no finding and "
        "its _detail lines would attach to whichever check ran before it."
    )


@pytest.mark.parametrize("check", CHECKS, ids=lambda c: c.name)
def test_a_check_that_changes_the_instrument_is_gated(check):
    """Acquiring or moving requires ``@active_only``. **The safety guard.**

    First contact with an instrument must stay passive: run the read-only set,
    read the output, then decide. A check that acquires or moves the stage
    without the decorator breaks that, and it breaks it on a machine holding
    someone else's specimen.

    Not hypothetical. The decorator used to apply only under pytest, while the
    plain-script runner — the one actually used on the JEOL PC, where the vjem
    environment may have no pytest — matched substrings of check names instead.
    A new active check ran unguarded there until somebody remembered.
    """
    mutations = _mutations(check)
    if mutations and not _is_active(check):
        pytest.fail(
            f"{check.name} calls {sorted(mutations)} but is not decorated "
            "@active_only, so it would run without NIMBUS_ONSCOPE_ACTIVE=1 "
            "and change the instrument on a passive first-contact run."
        )


def test_the_active_decorator_gates_both_runners():
    """``active_only`` must set the attribute the script runner reads.

    The pytest mark is invisible to ``_main``, which is the path used when the
    microscope PC has no pytest — so the gate has to travel with the decorator
    rather than living in a list of names someone maintains by hand.
    """
    decorator = next(
        node
        for node in TREE.body
        if isinstance(node, ast.FunctionDef) and node.name == "active_only"
    )
    marks = [
        node
        for node in ast.walk(decorator)
        if isinstance(node, ast.Attribute) and node.attr == "_onscope_active"
    ]
    assert marks, (
        "active_only no longer marks the function, so the plain-script runner "
        "cannot tell active checks from read-only ones"
    )

    # Structural, not textual: the prose above quotes the old pattern, and a
    # substring search would match its own explanation.
    main = next(
        node
        for node in TREE.body
        if isinstance(node, ast.FunctionDef) and node.name == "_main"
    )
    name_matching = [
        node
        for node in ast.walk(main)
        if isinstance(node, ast.Compare)
        and any(isinstance(op, ast.In) for op in node.ops)
        and isinstance(node.left, ast.Constant)
        and isinstance(node.left.value, str)
    ]
    assert not name_matching, (
        f"_main matches check names against string literals at line "
        f"{name_matching[0].lineno}; that gate silently fails open for every "
        "check added afterwards. Read the _onscope_active attribute instead."
    )


def test_the_checklist_imports_nothing_from_nimbus():
    """It must run on a PC where nimbus is not, and cannot be, installed.

    The JEOL PC has PyJEM and little else. A single ``from nimbus...`` import
    here — easy to add while reusing a constant — would make the checklist
    undeployable, and it would be discovered on the instrument rather than
    here.
    """
    offenders = set()
    for node in ast.walk(TREE):
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("nimbus"):
            offenders.add(node.module)
        elif isinstance(node, ast.Import):
            offenders.update(
                alias.name for alias in node.names if alias.name.startswith("nimbus")
            )
    assert not offenders, f"checklist imports {sorted(offenders)} from nimbus"


def test_the_checklist_needs_only_pyjem_and_numpy():
    """Third-party imports beyond the vendor SDKs, numpy, pytest and PIL are a deployment ask.

    Anything else means "please pip install this on the instrument PC", which
    on a locked-down machine can cost the session it was meant to save. PIL is
    tolerated because every use of it is already wrapped in try/except and the
    ``.npy`` is the real record. The vendor SDKs (PyJEM, AutoScript) are what
    the checklist exists to probe and are installed by the vendor, not us;
    ``comtypes`` is only ever probed behind a guard; ``winreg`` is Windows
    stdlib.
    """
    allowed = {"PyJEM", "numpy", "np", "pytest", "PIL", "datetime", "json", "os",
               "pathlib", "traceback", "time", "importlib", "sys", "math", "__future__",
               "autoscript_tem_microscope_client", "comtypes", "winreg"}
    imported = set()
    for node in ast.walk(TREE):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            imported.add(node.module.split(".")[0])
    assert not (imported - allowed), f"new dependency on the microscope PC: {imported - allowed}"


@pytest.mark.parametrize("check", CHECKS, ids=lambda c: c.name)
def test_every_check_says_what_it_is_for(check):
    """The docstrings are read on the instrument, mid-session, to decide what to run."""
    doc = ast.get_docstring(check)
    assert doc and len(doc) > 40, f"{check.name} needs a docstring explaining the question"


def test_the_capture_and_report_paths_are_overridable():
    """Both outputs must be redirectable without editing the file on that PC."""
    source = CHECKLIST.read_text(encoding="utf-8")
    for variable in ("NIMBUS_ONSCOPE_REPORT", "NIMBUS_ONSCOPE_CAPTURE"):
        assert variable in source, f"{variable} is no longer honoured"
