"""The catalog seam: records built by walking the tree, and a swappable backend.

Everything here runs with no instance and no network — which is the point of
the backend protocol, not a limitation of the tests.
"""

from __future__ import annotations

import numpy as np
import pytest

from nimbus.catalog import (
    CatalogBackend,
    CatalogConfig,
    CatalogRecord,
    MemoryCatalog,
    PAT_ENV_VAR,
    extras_from_tree,
    make_identifier,
    record_from_tree,
    term_iri_for,
)
from nimbus.metadata.conventions import CATALOG_IDENTIFIER_MAX_LEN
from nimbus.metadata.sample import StaticSampleSource
from nimbus.metadata.snapshot import acquisition_snapshot
from nimbus.microscopes.mock import MockMicroscope
from nimbus.nxem import build_nxem_tree

SAMPLE = "fkf-tio2-20260808-01"


def _tree():
    source = StaticSampleSource(
        {SAMPLE: {"atom_types": "Ti,O", "preparation_date": "2026-08-08T09:00:00+00:00"}}
    )
    mic = MockMicroscope(rng=np.random.default_rng(0))
    snap = acquisition_snapshot(mic, sample_id=SAMPLE, sample_source=source)
    return build_nxem_tree(snap, haadf=mic.acquire_haadf(3e-6, (16, 16)))


# --- built by walking, not by a field list -------------------------------


def test_extras_are_derived_from_the_tree_not_a_hand_written_list():
    """A hand-written list is a second source of truth that drifts.

    Kadi will not catch a field that silently stopped being emitted — it
    accepts any extras structure without complaint — so the record has to come
    from the tree that was actually written.
    """
    tree = _tree()
    extras = extras_from_tree(tree)
    assert "entry.definition" in extras
    assert "entry.sample.atom_types" in extras

    # Remove a field from the tree and it disappears from the record too.
    del tree.get("/entry/sample").children["atom_types"]
    assert "entry.sample.atom_types" not in extras_from_tree(tree)


def test_units_travel_with_the_values():
    tree = _tree()
    extras = extras_from_tree(tree)
    voltage = extras.get(
        "entry.measurement.instrument.ebeam_column.electron_source.voltage"
    )
    assert voltage is not None and voltage["unit"] == "V"


def test_bulk_arrays_stay_out_of_the_record():
    """A catalog record is for finding things; a HAADF frame is not a search
    term. The record points at the file that holds them."""
    extras = extras_from_tree(_tree())
    assert not any(k.endswith(".real") for k in extras), "image data leaked in"


# --- term_iri ------------------------------------------------------------


def test_nxem_fields_carry_a_concept_iri():
    """The only thing making these records interpretable outside this instance.

    With no schema-aware catalog in the stack, bare strings are readable only
    by this lab.
    """
    iri = term_iri_for("/entry/sample/atom_types")
    assert iri is not None and iri.endswith("#entry-sample-atom_types")
    assert "classes/applications/NXem" in iri, "must point at the ratified location"


def test_our_own_fields_get_no_iri_rather_than_a_fake_one():
    """NXcollection contents are deliberately ours. An IRI that resolves to
    nothing would be worse than admitting there is not one."""
    assert term_iri_for("/entry/nimbus/conventions_version") is None
    assert term_iri_for("/entry/nimbus_discontinuity/resumed") is None


# --- identity ------------------------------------------------------------


def test_the_identifier_is_deterministic():
    """Repackaging must update in place, not create a second record."""
    first = make_identifier(SAMPLE, "run-20260810T142550-9f2c1a")
    second = make_identifier(SAMPLE, "run-20260810T142550-9f2c1a")
    assert first == second


def test_runs_in_the_same_minute_do_not_collide():
    """The bug truncation caused.

    A run id is run-<timestamp>-<random>. Cutting it to the available budget
    dropped the seconds *and* the random suffix, so two runs started in the
    same minute produced one identifier and the second silently overwrote the
    first.
    """
    a = make_identifier(SAMPLE, "run-20260810T142550-9f2c1a")
    b = make_identifier(SAMPLE, "run-20260810T142559-3d81ee")
    assert a != b


def test_identifiers_fit_the_backend_limit():
    long_sample = "fkf-steel-20261231-99-g2-l1"
    identifier = make_identifier(long_sample, "run-20260810T142550-9f2c1a")
    assert len(identifier) <= CATALOG_IDENTIFIER_MAX_LEN


def test_the_sample_id_is_never_mangled():
    """It is the join key to the ELN; truncating it breaks the whole design."""
    identifier = make_identifier(SAMPLE, "run-20260810T142550-9f2c1a")
    assert identifier.startswith(SAMPLE)


def test_no_dangling_hyphen():
    """Legal, but two ids differing only by one look identical at a glance."""
    assert not make_identifier(SAMPLE, "run-2026---").endswith("-")


def test_a_malformed_sample_id_is_rejected():
    with pytest.raises(ValueError):
        make_identifier("NOT VALID", "run-1")


# --- the backend seam ----------------------------------------------------


def test_memory_backend_satisfies_the_protocol():
    assert isinstance(MemoryCatalog(), CatalogBackend)


def test_upsert_updates_rather_than_duplicates():
    """Repackaging a run after a schema fix must not leave two records both
    claiming to describe the same acquisition."""
    catalog = MemoryCatalog()
    record = record_from_tree(_tree(), sample_id=SAMPLE, run_id="run-1")
    catalog.upsert(record)
    catalog.upsert(record)
    assert len(catalog.records) == 1
    assert catalog.writes == [record.identifier, record.identifier]


def test_lookup_is_by_identifier_never_by_a_numeric_id():
    """Nothing may key off a backend id — that is what keeps the host
    swappable."""
    catalog = MemoryCatalog()
    record = record_from_tree(_tree(), sample_id=SAMPLE, run_id="run-1")
    catalog.upsert(record)
    assert catalog.get(record.identifier) is record
    assert catalog.get("nonexistent") is None


def test_parent_links_build_the_provenance_chain():
    record = record_from_tree(
        _tree(), sample_id=SAMPLE, run_id="run-1", parent_id="fkf-tio2-20260808-01"
    )
    assert ("parent", "fkf-tio2-20260808-01") in record.links


def test_a_top_level_sample_gets_no_parent_link():
    """NXem writes the literal string 'None' for a sample with no parent;
    that must not become an edge to a record called 'None'."""
    record = record_from_tree(
        _tree(), sample_id=SAMPLE, run_id="run-1", parent_id="None"
    )
    assert record.links == []


def test_the_record_module_imports_no_catalog_client():
    """CatalogRecord is pure data: no kadi_apy, no HTTP.

    Checked against the parsed imports rather than the file text — the module
    docstring *mentions* Kadi to explain why it is absent, and a substring
    search cannot tell an explanation from a dependency.
    """
    import ast
    import pathlib

    import nimbus.catalog.record as record_module

    tree = ast.parse(pathlib.Path(record_module.__file__).read_text())
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])

    forbidden = {"kadi_apy", "kadi", "requests", "httpx", "urllib3"}
    assert not (imported & forbidden), f"record.py imports {imported & forbidden}"


# --- config --------------------------------------------------------------


def test_the_token_comes_from_the_environment(monkeypatch):
    config = CatalogConfig(host="https://kadi.example")
    monkeypatch.delenv(PAT_ENV_VAR, raising=False)
    with pytest.raises(RuntimeError, match=PAT_ENV_VAR):
        _ = config.token
    monkeypatch.setenv(PAT_ENV_VAR, "secret-value")
    assert config.token == "secret-value"


def test_no_token_is_stored_on_the_config_object(monkeypatch):
    """So a config can be logged or repr'd without leaking the credential."""
    monkeypatch.setenv(PAT_ENV_VAR, "secret-value")
    config = CatalogConfig(host="https://kadi.example")
    assert "secret-value" not in repr(config)


def test_no_credential_appears_in_the_source():
    import pathlib

    import nimbus.catalog.config as config_module

    source = pathlib.Path(config_module.__file__).read_text()
    assert 'PAT = "' not in source
    assert "token = \"" not in source


def test_the_default_threshold_is_250_mb_now_that_the_large_tier_exists():
    """Unset until the MinIO uploader existed (runs/large_tier.py); 250 MB by
    user decision 2026-11-11. At or above it, a payload is referenced."""
    config = CatalogConfig(host="https://kadi.example")
    assert config.upload_max_bytes == 250_000_000
    assert config.is_external(10**12) is True
    assert config.is_external(10**6) is False


def test_an_explicitly_unset_threshold_externalises_nothing():
    config = CatalogConfig(host="https://kadi.example", upload_max_bytes=None)
    assert config.is_external(10**12) is False


def test_the_threshold_applies_once_configured():
    config = CatalogConfig(host="https://kadi.example", upload_max_bytes=1_000_000)
    assert config.is_external(999_999) is False
    assert config.is_external(1_000_000) is True


# --- imaging mode: ours, because NXem has no term for it -----------------


def test_imaging_mode_is_recorded_without_a_fabricated_concept_iri():
    """NXem has no imaging-mode field.

    Checked against the ratified definition and against NXem_optical_system's
    fifteen fields: none describes a mode, because NXem expects TEM-vs-STEM to
    be inferred from which components are configured. That inference is not
    available to a reader of the file, so we record it — under our own
    collection, where it correctly gets no term_iri.
    """
    extras = extras_from_tree(_tree())
    assert "entry.nimbus.imaging_mode" in extras
    assert "term_iri" not in extras["entry.nimbus.imaging_mode"]
    assert term_iri_for("/entry/nimbus/imaging_mode") is None


def test_mode_is_not_written_under_optics_where_it_would_get_a_dangling_iri():
    """The tempting placement, and the wrong one.

    Anything under `optics` is minted an NXem concept IRI. For a concept NXem
    does not define, that IRI resolves to nothing — worse than admitting there
    is not one.
    """
    extras = extras_from_tree(_tree())
    optics_modes = [k for k in extras
                    if k.endswith(("optics.imaging_mode", "optics.function_mode"))]
    assert optics_modes == [], f"mode leaked into optics: {optics_modes}"


def test_function_mode_is_stored_by_name_not_index():
    """The index is mode-dependent and therefore meaningless alone.

    On JEOL, GetFunctionMode() returns 0 for MAG in TEM and 0 for Align in
    STEM. Storing the integer would record something no reader can decode.
    """
    extras = extras_from_tree(_tree())
    value = extras["entry.nimbus.function_mode"]["value"]
    assert isinstance(value, str), f"expected a name, got {value!r}"


def test_camera_length_travels_with_the_mode_that_makes_it_meaningful():
    """camera_length still reads in TEM, where it means nothing.

    The pair is the point: neither field is useful without the other.
    """
    extras = extras_from_tree(_tree())
    assert "entry.measurement.event.instrument.optics.camera_length" in extras
    assert extras["entry.nimbus.imaging_mode"]["value"] in ("TEM", "STEM")


# --- the optional extra -----------------------------------------------------


def test_kadi_absent_names_the_extra_to_install(monkeypatch):
    """A bare ModuleNotFoundError mid-session is a puzzle; an install line is
    an instruction. Same rule as the analysis and companion extras.

    Verified before kadi-apy was installed on this machine and pinned here so
    it stays true once it is — the failure only appears on a host without it,
    which is exactly the host least able to debug it.
    """
    import builtins

    import pytest

    from nimbus.catalog import CatalogConfig, KadiCatalog

    real_import = builtins.__import__

    def _no_kadi(name, *args, **kwargs):
        if name == "kadi_apy" or name.startswith("kadi_apy."):
            raise ImportError("No module named 'kadi_apy'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_kadi)

    catalog = KadiCatalog(CatalogConfig(host="https://kadi.invalid"))
    with pytest.raises(ImportError) as excinfo:
        catalog.manager

    message = str(excinfo.value)
    assert "nimbus[catalog]" in message, "the message must name the extra"
    assert "Depositing to Kadi4Mat" in message, "and what was being attempted"


def test_constructing_a_catalog_needs_neither_token_nor_network():
    """A run that ends up not depositing must not have required credentials to
    get that far — the manager is built on first use, not at construction."""
    from nimbus.catalog import CatalogConfig, KadiCatalog

    KadiCatalog(CatalogConfig(host="https://kadi.invalid"))
