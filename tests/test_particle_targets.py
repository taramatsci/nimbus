"""Particle targets: found particles with scan boxes, for any per-particle scan (2026-12-13)."""

from __future__ import annotations

import pytest

from nimbus.experiments.lut_4dstem import take_mdp_survey
from nimbus.microscopes.mock import DetectorMockMicroscope
from nimbus.microscopes.specimen_sim import SpecimenPhantom
from nimbus.processing.particle_targets import (
    describe_targets,
    find_particle_targets,
    particle_box,
    scannable,
    targets_from_blobs,
)

SHAPE = (200, 200)


def test_the_box_is_centred_and_sized_from_the_particle():
    box, note = particle_box(100.0, 80.0, 10.0, SHAPE, (10, 10), box_scale=1.5, margin_px=4)
    top, left, h, w = box
    assert note is None and h == w and h >= 2 * (1.5 * 10 + 4)
    assert top + h / 2 == pytest.approx(100.5, abs=1)
    assert left + w / 2 == pytest.approx(80.5, abs=1)


def test_a_box_at_the_edge_is_clipped_and_says_so():
    box, note = particle_box(3.0, 100.0, 10.0, SHAPE, (10, 10))
    assert box[0] == 0 and "clipped" in note


def test_a_box_smaller_than_the_grid_has_no_box():
    box, note = particle_box(100.0, 100.0, 1.0, SHAPE, (20, 20), box_scale=1.0, margin_px=0)
    assert box is None and "smaller than the 20x20 scan" in note


def test_sigma_becomes_a_radius():
    (t,) = targets_from_blobs([(100, 100, 10)], SHAPE, (4, 4))
    assert t.radius_px == pytest.approx(10 * 2 ** 0.5)


def test_only_targets_with_a_box_are_proposed():
    targets = targets_from_blobs([(100, 100, 10), (100, 100, 0.1)], SHAPE, (40, 40),
                                 margin_px=0)
    assert scannable(targets) == [0]
    assert "smaller than" in describe_targets(targets)


def test_the_phantoms_particles_are_found_on_a_reference_survey():
    scope = DetectorMockMicroscope()
    scope.specimen = SpecimenPhantom()
    scope.retract_detector()
    survey = take_mdp_survey(scope, dwell=1e-6, shape=SHAPE, settle_s=0.0)
    assert scope.haadf_inserted                       # put in for the survey, left in
    targets = find_particle_targets(survey.image, (4, 4))
    assert len(targets) >= 6 and len(scannable(targets)) >= 6


def test_without_a_scan_shape_the_targets_are_points():
    targets = targets_from_blobs([(100, 100, 10), (3, 3, 2)], SHAPE, None)
    assert [t.box for t in targets] == [None, None]
    assert all(t.note is None for t in targets)
    assert scannable(targets) == []          # a points workflow proposes them itself
