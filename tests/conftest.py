"""Shared fixtures.

The data root is set for the whole session because archiving is now the
default: every experiment writes a run directory, and requiring 46 call sites
to each pass ``data_root=tmp_path`` would mean the tests encode a detail they
do not care about.

Tests that *are* about the root — that an unset one refuses — override this
with ``monkeypatch.delenv``, which takes precedence.

The catalog is switched off for the same reason the session is: a developer
whose shell configures one would otherwise deposit every test run into it.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from nimbus.catalog import config as catalog_config
from nimbus.runs.storage import DATA_ROOT_ENV_VAR


# --- tests that must not skip -------------------------------------------
#
# A skip reads as "fine" in a summary line. NXem validation skipped silently
# for weeks in the `base` env, which has no pynxtools, and that is how a real
# crash under zarr >= 3.3 went unseen. With NIMBUS_MUST_RUN pointing at a file
# of node-id prefixes, any matching test that skips fails the session. CI's
# `full` job sets it; a plain local run is unaffected.

MUST_RUN_ENV_VAR = "NIMBUS_MUST_RUN"
_must_run_skipped: list[str] = []


def _must_run_prefixes() -> list[str]:
    path = os.environ.get(MUST_RUN_ENV_VAR)
    if not path:
        return []
    lines = Path(path).read_text().splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]


def pytest_runtest_logreport(report):
    if report.skipped and any(
        report.nodeid.startswith(prefix) for prefix in _must_run_prefixes()
    ):
        _must_run_skipped.append(report.nodeid)


# --- a named missing extra is a skip, in the core-only job -------------------
#
# CI's `core` job installs nimbus with no extras, to prove the light install
# works. There, a test of an analysis or catalogue feature meets nimbus's own
# MissingOptionalDependency, which names the extra. That is the designed
# behaviour, so with NIMBUS_SKIP_MISSING_EXTRAS=1 it becomes a skip.
#
# A bare ModuleNotFoundError still FAILS. That is the bug this job exists to
# catch: code on the core path reaching for an optional package without
# saying so (as the LUT 4D-STEM scan did with scipy until 2026-11-30).

SKIP_MISSING_EXTRAS_ENV_VAR = "NIMBUS_SKIP_MISSING_EXTRAS"


def _skip_missing_extras() -> bool:
    return os.environ.get(SKIP_MISSING_EXTRAS_ENV_VAR) == "1"


def _named_missing_extra(excinfo) -> bool:
    from nimbus._optional import MissingOptionalDependency

    return excinfo is not None and isinstance(excinfo.value, MissingOptionalDependency)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if _skip_missing_extras() and report.failed and _named_missing_extra(call.excinfo):
        report.outcome = "skipped"
        report.longrepr = (str(item.path), item.location[1] or 0,
                           f"Skipped: {call.excinfo.value}".splitlines()[0])


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    outcome = yield
    report = outcome.get_result()
    if not (_skip_missing_extras() and report.failed):
        return
    from nimbus._optional import MissingOptionalDependency

    text = str(report.longrepr)
    if MissingOptionalDependency.__name__ in text or "MissingAnalysisDependency" in text:
        report.outcome = "skipped"
        reason = next((ln for ln in text.splitlines() if "needs the optional" in ln), text)
        report.longrepr = (str(collector.path), 0, f"Skipped: {reason.strip()}")


def pytest_sessionfinish(session, exitstatus):
    if _must_run_skipped:
        print(
            f"\n{MUST_RUN_ENV_VAR}: these tests must run here but skipped:\n  "
            + "\n  ".join(_must_run_skipped)
        )
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


@pytest.fixture(autouse=True)
def _no_session(tmp_path_factory, monkeypatch):
    """No test inherits whoever is logged in on this machine.

    ``nimbus login`` writes ``~/.nimbus/session.json``, and the operator and
    the data folder are both resolved from it. That is the intent in
    production — a session should affect later commands — but it means a
    developer who is logged in would otherwise see every layout test fail,
    with runs landing in their own folder. Isolated here rather than in each
    test, for the same reason the data root is.
    """
    from nimbus.metadata import operator

    monkeypatch.setattr(
        operator,
        "SESSION_PATH",
        tmp_path_factory.mktemp("nimbus-session") / "session.json",
    )
    operator.reset_warning_state()


@pytest.fixture(autouse=True)
def _data_root(tmp_path_factory, monkeypatch):
    root = tmp_path_factory.mktemp("nimbus-data")
    monkeypatch.setenv(DATA_ROOT_ENV_VAR, str(root))
    return root


@pytest.fixture(autouse=True)
def _no_catalog(monkeypatch):
    """No test deposits into whatever catalog this machine is configured for.

    Finishing a run deposits it whenever ``NIMBUS_CATALOG_HOST`` is set, so a
    developer with a real instance in their shell profile would otherwise push
    a record per test into it, under fixture sample ids. Tests that exercise
    the environment set the variables they need with ``monkeypatch.setenv``,
    which runs after this.
    """
    for name in (
        catalog_config.HOST_ENV_VAR,
        catalog_config.PAT_ENV_VAR,
        catalog_config.EXTERNAL_BASE_URI_ENV_VAR,
        catalog_config.CA_BUNDLE_ENV_VAR,
        catalog_config.INSECURE_ENV_VAR,
    ):
        monkeypatch.delenv(name, raising=False)
