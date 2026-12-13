"""TEM MAG camera imaging stays real-space and refuses other column modes."""

from __future__ import annotations

import pytest

from nimbus.experiments.tem_camera import run_tem_camera_image
from nimbus.microscopes.mock import MockMicroscope

pytest.importorskip("zarr", reason="the working store needs zarr>=3")
pytest.importorskip("h5py")

SAMPLE = "fkf-magical-20260907-01"


class TEMMock(MockMicroscope):
    def get_function_mode(self):
        self._record("get_function_mode")
        return {"imaging_mode": "TEM", "name": self.function_mode}

    def get_instrument_state(self):
        state = super().get_instrument_state()
        state["imaging_mode"] = "TEM"
        state["function_mode"] = self.function_mode
        return state

    def select_function_mode(self, name, settle_s=0.0):
        self._record("select_function_mode", name=name, settle_s=settle_s)
        self.function_mode = name
        return {"imaging_mode": "TEM", "name": name}

    function_mode = "MAG"


@pytest.fixture
def site(tmp_path, monkeypatch):
    monkeypatch.setenv("NIMBUS_MATERIALS_FILE", str(tmp_path / "m.txt"))
    (tmp_path / "m.txt").write_text("magical: Au\n")
    monkeypatch.setenv("NIMBUS_OPERATOR", "Test")
    monkeypatch.setenv("NIMBUS_INSTITUTE_CODE", "fkf")
    from nimbus.metadata.conventions import reload_materials

    reload_materials()
    yield tmp_path
    reload_materials()


def test_it_switches_from_diffraction_to_mag_before_acquisition(site):
    microscope = TEMMock()
    microscope.function_mode = "DIFF"

    result = run_tem_camera_image(
        microscope,
        sample_id=SAMPLE,
        exposure=0.1,
        settle_s=0.8,
        data_root=site / "data",
    )

    assert microscope.function_mode == "MAG"
    assert ("select_function_mode", {"name": "MAG", "settle_s": 0.8}) in (
        microscope.calls
    )
    assert result.metadata["instrument_state"]["function_mode"] == "MAG"
    assert result.metadata["parameters"]["function_mode_settle_s"] == 0.8
    assert any(call[0] == "acquire_tem_image" for call in microscope.calls)


def test_it_refuses_to_acquire_when_mode_readback_does_not_reach_mag(site):
    class RefusesMode(TEMMock):
        def select_function_mode(self, name, settle_s=0.0):
            self._record("select_function_mode", name=name, settle_s=settle_s)
            return {"imaging_mode": "TEM", "name": "DIFF"}

    microscope = RefusesMode()
    microscope.function_mode = "DIFF"

    with pytest.raises(RuntimeError, match="mode read-back reports TEM 'DIFF'"):
        run_tem_camera_image(
            microscope, sample_id=SAMPLE, exposure=0.1, data_root=site / "data"
        )

    assert not any(call[0] == "acquire_tem_image" for call in microscope.calls)


def test_it_refuses_stem_even_when_the_function_name_is_mag(site):
    microscope = MockMicroscope()

    with pytest.raises(RuntimeError, match="cannot switch between TEM and STEM"):
        run_tem_camera_image(
            microscope, sample_id=SAMPLE, exposure=0.1, data_root=site / "data"
        )

    assert not any(call[0] == "acquire_tem_image" for call in microscope.calls)


def test_it_archives_a_real_space_camera_frame(site):
    import h5py

    microscope = TEMMock()
    result = run_tem_camera_image(
        microscope,
        sample_id=SAMPLE,
        exposure=0.1,
        image_size=3,
        binning=2,
        data_root=site / "data",
    )

    with h5py.File(result.archive, "r") as handle:
        image = handle["/entry/measurement/event_00000/image/image_2d"]
        assert image["real"].shape == result.image.image.shape
        assert "axis_j" in image and "axis_i" in image
        assert "units" not in image["axis_j"].attrs
        acquisition = handle[
            "/entry/measurement/event_00000/image/acquisition"
        ]
        assert acquisition["camera_name"][()].decode() == "mock-camera"
        assert acquisition["sensor_pixel_size_m"][()] > 0

    assert result.metadata["parameters"]["modality"] == "tem_camera_image"
    assert result.metadata["instrument_state"]["function_mode"] == "MAG"
    assert result.metadata["parameters"]["function_mode_settle_s"] == 0.0
    assert not any(call[0] == "select_function_mode" for call in microscope.calls)
