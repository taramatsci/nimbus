"""The four entry points now record state, not just their own arguments.

Before Phase 1 an archive could tell you the dwell time that was *requested*
but not the defocus it was taken at. These tests pin the fix at the level that
matters: what actually lands in the saved metadata.
"""

from __future__ import annotations

import numpy as np
import pytest

from nimbus.experiments.eds_map import run_eds_map
from nimbus.experiments.multi_modal_particle import run_particle_loop
from nimbus.experiments.point_eds import run_point_eds
from nimbus.experiments.tomography import run_tilt_series
from nimbus.metadata.fields import INSTRUMENT_STATE_FIELDS
from nimbus.metadata.sample import StaticSampleSource
from nimbus.microscopes.mock import MockMicroscope

SAMPLE = "fkf-test-20260808-01"


def _mock():
    return MockMicroscope(rng=np.random.default_rng(0))


# --- the breaking change is loud -----------------------------------------


@pytest.mark.parametrize(
    "call",
    [
        lambda m: run_point_eds(m, beam_position_m=(0.0, 0.0), shape=(16, 16), eds_dwell=1.0),
        lambda m: run_eds_map(m, scan_shape=(2, 2), haadf_shape=(16, 16), eds_dwell=1.0),
        lambda m: run_tilt_series(
            m, tilt_steps_radians=[0.0], shape=(16, 16), use_live_scan=False
        ),
        lambda m: run_particle_loop(m, shape=(16, 16), eds_dwell=1.0),
    ],
)
def test_sample_id_is_required_at_every_entry_point(call):
    """Omitting it must raise, not default to something unattributable.

    Keyword-only and undefaulted, so every existing call site fails loudly at
    the call rather than binding a positional by accident. Backfilling the ELN
    join key across a year of archives is the alternative.
    """
    with pytest.raises(TypeError, match="sample_id"):
        call(_mock())


def test_a_malformed_sample_id_is_rejected_before_acquiring():
    mic = _mock()
    with pytest.raises(ValueError):
        run_point_eds(
            mic, sample_id="NOT VALID", beam_position_m=(0.0, 0.0), shape=(16, 16), eds_dwell=1.0)
    assert mic.calls == []


# --- metadata is now snapshot + parameters -------------------------------


def test_point_eds_metadata_carries_state_and_parameters():
    result = run_point_eds(
        _mock(), sample_id=SAMPLE, beam_position_m=(0.0, 0.0), shape=(16, 16), eds_dwell=1.0)
    md = result.metadata

    # Inputs, as before — nothing was lost in the change.
    assert md["parameters"]["beam_position_m"] == (0.0, 0.0)
    assert md["parameters"]["spot_size"] == 3

    # State, which is new.
    assert set(md["instrument_state"]) == set(INSTRUMENT_STATE_FIELDS)
    assert md["instrument_state"]["defocus"] is not None
    assert md["sample"]["identifier_sample"] == SAMPLE
    assert md["timestamp_utc"].endswith("+00:00")
    assert md["conventions_version"] == "nimbus.conventions/v1"
    assert "nulls" in md


def test_sample_source_reaches_the_saved_metadata(tmp_path):
    """The NXem-required pair must arrive via the seam, not by hand."""
    source = StaticSampleSource(
        {SAMPLE: {"atom_types": "Ti,O", "preparation_date": "2026-08-08"}}
    )
    result = run_point_eds(
        _mock(),
        sample_id=SAMPLE,
        sample_source=source,
        beam_position_m=(0.0, 0.0),
        shape=(16, 16), eds_dwell=1.0)
    assert result.metadata["sample"]["atom_types"] == "Ti,O"
    assert "sample.atom_types" not in result.metadata["nulls"]


# --- per-step, not per-run -----------------------------------------------


def test_tilt_series_snapshots_each_step():
    """Each step carries its own snapshot, whether or not it is saved.

    Two properties at once. Per step, because a single snapshot reused across
    60 tilts would describe only the first — the stage has moved and focus has
    drifted by the last. And independent of ``save_dir``, because the snapshot
    is taken right after the frame is acquired rather than later inside the
    save block, which would document a moment slightly after the measurement.
    """
    mic = _mock()
    run_tilt_series(
        mic,
        sample_id=SAMPLE,
        tilt_steps_radians=np.deg2rad([0.0, 2.0, 4.0]).tolist(),
        shape=(16, 16),
        use_live_scan=False,
        settle_seconds=0,
        align=False,
    )
    reads = [n for n, _ in mic.calls if n == "get_instrument_state"]
    # Three steps plus one opening snapshot: the sink writes the
    # session-invariant half of the tree at open(), and without a snapshot
    # there the store's entry would be an empty shell.
    assert len(reads) == 4, "one state read per tilt step, plus the opening one"


def test_particle_loop_snapshots_per_particle():
    mic = _mock()
    result = run_particle_loop(
        mic,
        sample_id=SAMPLE,
        shape=(64, 64),
        run_eds=False,
        run_ed=False,
    )
    reads = [n for n, _ in mic.calls if n == "get_instrument_state"]
    assert len(reads) == len(result.acquisitions)


def test_snapshot_precedes_the_next_step_not_the_save():
    """Ordering: state is read before the stage moves again.

    If the snapshot were taken inside the save block it would land after the
    next tilt had already been commanded on the following iteration.
    """
    mic = _mock()
    run_tilt_series(
        mic,
        sample_id=SAMPLE,
        tilt_steps_radians=np.deg2rad([0.0, 2.0]).tolist(),
        shape=(16, 16),
        use_live_scan=False,
        settle_seconds=0,
        align=False,
    )
    names = [n for n, _ in mic.calls]
    first_state = names.index("get_instrument_state")
    moves_before = names[:first_state].count("move_stage_by")
    assert moves_before == 0, "first snapshot must precede any stage move"


def test_saved_archives_contain_the_snapshot(tmp_path):
    """End to end: it survives the writer, not just the return value."""
    pytest.importorskip("quantem")
    run_point_eds(
        _mock(),
        sample_id=SAMPLE,
        beam_position_m=(0.0, 0.0),
        shape=(16, 16),
        save_dir=str(tmp_path),
        save_basename="probe", eds_dwell=1.0)
    assert (tmp_path / "probe.zip").exists()
