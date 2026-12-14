"""Every notebook in ``examples/`` runs top to bottom on the mock.

An example that no longer matches the package should fail here, not in front
of a user at the microscope. The code cells are run in order in one
namespace, as a kernel would, with a non-interactive plot backend. Each
example must default to ``MOCK = True`` and must not deposit or touch the
real archive in that mode.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
NOTEBOOKS = sorted(EXAMPLES.glob("*.ipynb"))


def _code_cells(path: Path) -> list[str]:
    nb = json.loads(path.read_text())
    return ["".join(c["source"]) if isinstance(c["source"], list) else c["source"]
            for c in nb["cells"] if c["cell_type"] == "code"]


def test_there_are_examples():
    assert NOTEBOOKS


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_an_example_has_no_saved_outputs(path):
    nb = json.loads(path.read_text())
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            assert not cell.get("outputs") and cell.get("execution_count") is None, (
                f"{path.name} was committed with outputs: clear them first")


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_an_example_defaults_to_the_mock(path):
    assert "MOCK = True" in _code_cells(path)[0]


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_an_example_runs_on_the_mock(path, monkeypatch, tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "show", lambda *a, **k: plt.close("all"))
    monkeypatch.setenv("NIMBUS_CATALOG_HOST", "must-not-be-used.invalid")
    monkeypatch.chdir(tmp_path)
    namespace: dict = {"__name__": "__main__"}
    for i, source in enumerate(_code_cells(path)):
        try:
            exec(compile(source, f"{path.name}[cell {i}]", "exec"), namespace)
        except Exception as exc:  # noqa: BLE001 - name the cell that failed
            raise AssertionError(f"{path.name}, code cell {i}: {type(exc).__name__}: {exc}"
                                 ) from exc
    assert namespace.get("MOCK") is True
    # The mock must have switched deposit off for its kernel (a mock run once
    # tried to deposit into the real catalog, 2026-12-13).
    import os

    assert "NIMBUS_CATALOG_HOST" not in os.environ, f"{path.name} leaves catalog deposit on"
