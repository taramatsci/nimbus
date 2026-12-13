"""Align, then scan: the two tracks joined, on the simulated column."""

from __future__ import annotations

import pytest

from nimbus.microscopes.mock import MockMicroscope
from nimbus.microscopes.specimen_sim import SpecimenPhantom
from nimbus.alignments.decision_records import DecisionLog
from nimbus.alignments.nanobeam.capture import DECISIONS_FILE, align_and_scan
from nimbus.alignments.nanobeam.procedure import nanobeam_procedure
from nimbus.alignments.nanobeam.observers import CameraObserver


@pytest.fixture(autouse=True)
def _no_catalog(monkeypatch):
    for name in ("NIMBUS_CATALOG_HOST", "NIMBUS_CATALOG_PAT"):
        monkeypatch.delenv(name, raising=False)


def _scope():
    from nimbus.microscopes.mock import DetectorMockMicroscope

    scope = DetectorMockMicroscope()
    scope.specimen = SpecimenPhantom()
    scope.select_function_mode("Alignment")
    scope.set_deflector("BA1", 0x7800 + 0x200, 0x7EE0 - 0x100)
    return scope


def _scan(tmp_path):
    return dict(sample_id="fkf-au-20261111-01", scan_shape=(6, 6), step_m=12e-9,
                ed_exposure=0.05, survey_dwell=1e-6, survey_shape=(200, 200),
                ed_image_size=3, ed_binning=2, data_root=tmp_path)


def _operator(scope, prompts, at_capture="scan"):
    def ask(prompt):
        prompts.append(prompt)
        if "point scan" in prompt or "start the capture" in prompt:
            return at_capture
        if "smallest condenser aperture" in prompt:
            scope.beam_model.aperture_offset = (5.0, 3.0)
        if "centre the condenser aperture" in prompt:
            scope.beam_model.aperture_offset = (0.0, 0.0)
        return "done"
    return ask


def _camera(scope):
    return CameraObserver(scope, exposure_s={"probe": 0.02, "disc": 0.2})


def test_align_then_scan_records_the_alignment_with_the_capture(tmp_path):
    scope = _scope()
    prompts = []
    result = align_and_scan(scope, ask=_operator(scope, prompts), camera=_camera(scope),
                            procedure=nanobeam_procedure(target_cm=0x2000), scan=_scan(tmp_path))
    assert result.alignment.completed and result.alignment.restore_report.kept
    assert result.scan is not None and result.scan.done.all()
    # The scan ran in STEM MAG, on the aligned condenser.
    assert scope.get_function_mode()["name"] == "MAG"
    assert scope.get_optics_state()["lenses"]["CM"]["value"] == 0x2000
    # The decisions sit in the scan's run directory, beside its archive.
    assert result.decisions_path.name == DECISIONS_FILE
    assert result.decisions_path.parent == result.scan.directory
    assert (result.scan.directory / "acquisition.nxs").exists()
    rows = DecisionLog.read_jsonl(result.decisions_path)
    assert any(r["step"] == "capture" and r["decided_by"] == "operator" for r in rows)
    assert any(r["decided_by"] == "controller" for r in rows)
    assert any("point scan" in p for p in prompts)


def test_no_scan_when_the_alignment_is_aborted(tmp_path):
    scope = _scope()
    replies = iter(["abort", "restore"])     # then the restore-or-keep question
    result = align_and_scan(scope, ask=lambda p: next(replies), camera=_camera(scope),
                            procedure=nanobeam_procedure(target_cm=0x1000), scan=_scan(tmp_path))
    assert not result.alignment.completed
    assert result.scan is None and "alignment did not complete" in result.stopped
    assert not any(c[0] == "acquire_ed" for c in scope.calls)


def test_no_scan_unless_the_operator_says_scan(tmp_path):
    scope = _scope()
    result = align_and_scan(scope, ask=_operator(scope, [], at_capture="abort"),
                            camera=_camera(scope),
                            procedure=nanobeam_procedure(target_cm=0x1000), scan=_scan(tmp_path))
    assert result.alignment.completed
    assert result.scan is None and result.stopped == "operator did not start the scan"
    assert not any(c[0] == "acquire_ed" for c in scope.calls)
    # The aligned column is still kept: declining the scan is not an abort.
    assert scope.get_optics_state()["lenses"]["CM"]["value"] == 0x1000


def test_without_a_camera_the_operator_aligns_and_nimbus_still_scans(tmp_path):
    scope = _scope()
    prompts = []
    result = align_and_scan(scope, ask=_operator(scope, prompts), camera=None,
                            procedure=nanobeam_procedure(target_cm=0x1000), scan=_scan(tmp_path))
    assert result.alignment.completed and result.scan.done.all()
    assert any("Beam Align 1" in p for p in prompts)


def test_on_jeol_the_capture_after_the_alignment_runs_on_the_mdp_lut(tmp_path):
    from nimbus.microscopes.mock import DetectorMockMicroscope

    class _JEOL(DetectorMockMicroscope):
        VENDOR = "jeol"

    scope = _JEOL()
    scope.specimen = SpecimenPhantom()
    scope.select_function_mode("Alignment")
    scope.set_deflector("BA1", 0x7800 + 0x200, 0x7EE0 - 0x100)
    result = align_and_scan(scope, ask=_operator(scope, []), camera=_camera(scope),
                            procedure=nanobeam_procedure(target_cm=0x2000), scan=_scan(tmp_path))
    names = [name for name, _ in scope.calls]
    assert result.scan is not None and result.scan.done.all()
    assert "park_beam" not in names and names.count("acquire_haadf_mdp") == 1
    assert result.scan.targeting_before["passed"]
    assert (result.scan.directory / "acquisition.nxs").exists()
