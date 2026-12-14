"""Every third-party import is declared, and every declaration is used.

Two ways a package's dependencies go wrong without any test noticing, because
every development machine has everything installed:

- **An import nobody declared.** Pillow was imported on the default archive
  path and declared nowhere until 2026-11-30; the import was guarded, so an
  install without it wrote no preview for any run and said nothing. ``mrcfile``
  was the same, on a narrower path.
- **A declaration nothing imports.** That is weight every user installs for
  nothing, and nobody removes it, because nothing says it is unused.

So the table below names, for each top-level module ``src/`` imports, the
distribution that provides it and the group (core or an extra) that must
declare it. The test reads ``pyproject.toml`` and checks both directions.

Adding a dependency means adding a row here, which is the point: it is the
moment to ask whether it belongs in core (only if the default acquisition →
archive path needs it) or in an extra.
"""

from __future__ import annotations

import ast
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "nimbus"

#: import name → (distribution, group that must declare it).
DECLARED = {
    "numpy": ("numpy", "core"),
    "zmq": ("pyzmq", "core"),
    "tqdm": ("tqdm", "core"),
    "zarr": ("zarr", "core"),
    "h5py": ("h5py", "core"),
    "PIL": ("pillow", "core"),
    "scipy": ("scipy", "analysis"),
    "skimage": ("scikit-image", "analysis"),
    "sklearn": ("scikit-learn", "analysis"),
    "cv2": ("opencv-python-headless", "analysis"),
    "mrcfile": ("mrcfile", "analysis"),
    "fastapi": ("fastapi", "companion"),
    "uvicorn": ("uvicorn", "companion"),
    "kadi_apy": ("kadi-apy", "catalog"),
    "boto3": ("boto3", "largetier"),
    "quantem": ("quantem", "quantem"),
    "matplotlib": ("matplotlib", "plot"),
    "mcp": ("mcp", "mcp"),
    "jsonschema": ("jsonschema", "mcp"),
    "pydantic": ("pydantic", "mcp"),
    "starlette": ("starlette", "mcp"),
    "httpx": ("httpx", "agent-app"),
    "httpx2": ("httpx2", "agent-app"),
}

#: Vendor modules. They exist only on a microscope PC, are not installable
#: from PyPI, and may be imported only by the staged servers.
VENDOR = {
    "PyJEM": "servers/jeol/",
    "httplib2": "servers/jeol/",  # PyJEM's own dependency, imported for its errors
    "comtypes": "servers/tfs/",
}

#: Imported, guarded, and deliberately not declared, each with its reason.
UNDECLARED_ON_PURPOSE = {
    # Only inside a live Jupyter kernel, which brings IPython with it; outside
    # one, live_view falls back to text. Declaring it would install a notebook
    # stack for every user to support the case where it is already present.
    "IPython",
}

#: Declared but never imported by ``src/``, each with its reason.
DECLARED_NOT_IMPORTED = {
    "pytest": "dev: the test runner",
    "pynxtools": "nxem: used as the `pynx` validator CLI and by the tests",
}

#: Extras that only repeat core pins, kept so old install lines keep working.
ALIASES = {"zarr"}


def _name(requirement: str) -> str:
    """``"uvicorn[standard]>=0.29"`` → ``"uvicorn"``, normalised per PEP 503."""
    bare = re.split(r"[\[<>=!~;\s]", requirement, maxsplit=1)[0]
    return re.sub(r"[-_.]+", "-", bare).lower()


def _declared() -> dict[str, set[str]]:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    groups = {"core": {_name(r) for r in project["dependencies"]}}
    for extra, requirements in project.get("optional-dependencies", {}).items():
        groups[extra] = {_name(r) for r in requirements}
    return groups


def _imports() -> dict[str, set[str]]:
    """Top-level third-party module → the ``src/nimbus``-relative files using it.

    Every import, including the lazy ones inside functions, which is where
    optional dependencies live.
    """
    found: dict[str, set[str]] = {}
    for path in SRC.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
                modules = [node.module]
            else:
                continue
            for module in modules:
                top = module.split(".")[0]
                if top in sys.stdlib_module_names or top in {"nimbus", "__future__"}:
                    continue
                found.setdefault(top, set()).add(path.relative_to(SRC).as_posix())
    return found


def test_every_third_party_import_is_in_the_table():
    unknown = {
        module: sorted(files)
        for module, files in _imports().items()
        if module not in DECLARED
        and module not in VENDOR
        and module not in UNDECLARED_ON_PURPOSE
    }
    assert not unknown, (
        f"src/ imports {unknown}, which no table here covers. Declare each in "
        "pyproject.toml (core only if the default acquisition -> archive path "
        "needs it; otherwise an extra, imported lazily) and add its row to "
        "DECLARED."
    )


def test_every_import_is_declared_where_the_table_says():
    groups = _declared()
    imported = _imports()
    missing = [
        f"{module} -> {dist} in [{group}]"
        for module, (dist, group) in DECLARED.items()
        if module in imported and _name(dist) not in groups.get(group, set())
    ]
    assert not missing, f"imported but not declared in pyproject.toml: {missing}"


def test_vendor_modules_stay_in_the_servers():
    leaked = {
        module: sorted(f for f in files if not f.startswith(VENDOR[module]))
        for module, files in _imports().items()
        if module in VENDOR
    }
    leaked = {module: files for module, files in leaked.items() if files}
    assert not leaked, (
        f"vendor modules imported outside their server: {leaked}. They exist "
        "only on the microscope PC; the client must reach them over the wire."
    )


def test_every_declaration_is_used():
    imported = _imports()
    provided = {
        _name(dist) for module, (dist, _) in DECLARED.items() if module in imported
    }
    unused = {
        f"{dist} [{group}]"
        for group, dists in _declared().items()
        if group not in ALIASES
        for dist in dists
        if dist not in provided and dist not in DECLARED_NOT_IMPORTED
    }
    assert not unused, (
        f"declared in pyproject.toml but imported nowhere in src/: "
        f"{sorted(unused)}. Remove it, or say why in DECLARED_NOT_IMPORTED."
    )


def test_aliases_add_nothing_beyond_core():
    groups = _declared()
    for alias in ALIASES:
        assert groups[alias] <= groups["core"], (
            f"[{alias}] is kept only as an alias of core pins, but declares "
            f"{sorted(groups[alias] - groups['core'])} beyond them"
        )
