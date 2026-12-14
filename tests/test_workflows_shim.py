"""``nimbus.workflows`` still imports after the split (2026-12-13), with a warning.

Code on the control PCs and old notebooks import ``nimbus.workflows...``; the
shim must hand them the same module objects that now live in
``nimbus.procedures`` and ``nimbus.alignments``, so private names and
``mock.patch`` targets keep working.
"""

from __future__ import annotations

import importlib
import sys
import warnings

import pytest

from nimbus.workflows import MOVED


def _fresh_shim():
    for name in [n for n in sys.modules if n == "nimbus.workflows" or n.startswith("nimbus.workflows.")]:
        del sys.modules[name]


def test_importing_the_old_package_warns():
    _fresh_shim()
    with pytest.warns(DeprecationWarning, match="nimbus.procedures"):
        importlib.import_module("nimbus.workflows")


@pytest.mark.parametrize("old, new", sorted(MOVED.items()))
def test_every_old_submodule_is_the_new_module(old, new):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        try:
            moved = importlib.import_module(new)
        except ImportError as exc:          # an optional extra not installed
            pytest.skip(f"{new}: {exc}")
        aliased = importlib.import_module(f"nimbus.workflows.{old}")
    assert aliased is moved
    assert moved.__spec__.name == new and moved.__name__ == new


def test_the_old_exports_are_still_the_functions():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from nimbus.workflows import eds_map_scan, live_view
    assert callable(eds_map_scan) and callable(live_view)


def test_a_private_name_and_a_patch_target_still_resolve():
    from unittest import mock

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from nimbus.workflows.nanobeam_procedure import _parse_counts
        import nimbus.procedures.stage_bookmark as bookmark

        assert callable(_parse_counts)
        with mock.patch("nimbus.workflows.stage_bookmark.save_state") as patched:
            assert bookmark.save_state is patched


def test_an_unknown_name_is_an_attribute_error():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        import nimbus.workflows as old
    with pytest.raises(AttributeError):
        old.no_such_procedure
