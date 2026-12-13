"""Pose bookmark: capture full state and drive back to it."""
from __future__ import annotations

import numpy as np

from nimbus.microscopes.types import StagePosition
from nimbus.procedures.stage_bookmark import StageBookmark, restore_state, save_state


class _Scope:
    def __init__(self):
        self._pos = StagePosition(0.0, 0.0, 0.0, 0.0, 0.0)
        self._df = 3e-7
        self._bs = {"X": 0.0, "Y": 0.0}

    def get_stage_position(self):
        return self._pos

    def move_stage_by(self, dx=0.0, dy=0.0, dz=0.0, da=0.0, db=0.0, speed=None):
        s = self._pos
        self._pos = StagePosition(s.x + dx, s.y + dy, s.z + dz, s.alpha + da, s.beta + db)
        return self._pos

    def change_defocus(self, df):
        self._df += float(df)
        return self._df

    def set_defocus(self, df):
        self._df = float(df)
        return self._df

    def get_defocus(self):
        return self._df

    def get_beam_shift(self):
        return dict(self._bs)

    def set_beam_shift(self, x, y):
        self._bs = {"X": float(x), "Y": float(y)}
        return dict(self._bs)

    def add_beam_shift(self, dx, dy):
        return self.set_beam_shift(self._bs["X"] + dx, self._bs["Y"] + dy)


def test_save_captures_full_pose():
    s = _Scope()
    s.move_stage_by(dx=1e-7, dy=-2e-7, dz=5e-7, da=np.deg2rad(15))
    s.set_beam_shift(3e-8, 4e-8)
    bm = save_state(s, label="ref", verbose=False)
    assert bm.x == 1e-7 and bm.z == 5e-7
    assert np.isclose(bm.alpha, np.deg2rad(15))
    assert bm.beam_shift == {"X": 3e-8, "Y": 4e-8}
    assert bm.defocus == 3e-7
    assert bm.label == "ref"


def test_restore_roundtrip_stage_and_beam_shift():
    s = _Scope()
    s.move_stage_by(dx=1e-7, dy=-2e-7, dz=5e-7, da=np.deg2rad(15))
    s.set_beam_shift(3e-8, 4e-8)
    bm = save_state(s, verbose=False)

    # wander off
    s.move_stage_by(dx=6e-7, dy=6e-7, dz=3e-7, da=np.deg2rad(-30))
    s.set_beam_shift(0.0, 0.0)

    restore_state(s, bm, verbose=False)
    p = s.get_stage_position()
    assert np.isclose(p.x, 1e-7) and np.isclose(p.y, -2e-7) and np.isclose(p.z, 5e-7)
    assert np.isclose(p.alpha, np.deg2rad(15))
    assert s.get_beam_shift() == {"X": 3e-8, "Y": 4e-8}


def test_restore_is_selective():
    s = _Scope()
    s.move_stage_by(dz=5e-7)
    bm = save_state(s, verbose=False)
    s.move_stage_by(dx=1e-6, dz=9e-7)
    # restore XY only; Z must be left where it is
    restore_state(s, bm, restore_z=False, verbose=False)
    p = s.get_stage_position()
    assert np.isclose(p.x, 0.0)          # xy restored
    assert np.isclose(p.z, 5e-7 + 9e-7)  # z untouched


def test_json_roundtrip(tmp_path):
    s = _Scope()
    s.move_stage_by(dx=1e-7, dz=5e-7, da=np.deg2rad(15))
    s.set_beam_shift(3e-8, 4e-8)
    path = tmp_path / "bm.json"
    save_state(s, path=path, verbose=False)

    loaded = StageBookmark.load_json(path)
    assert np.isclose(loaded.x, 1e-7) and np.isclose(loaded.alpha, np.deg2rad(15))

    s.move_stage_by(dx=9e-7)
    restore_state(s, path, verbose=False)  # restore straight from the file
    assert np.isclose(s.get_stage_position().x, 1e-7)
