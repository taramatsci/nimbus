"""Reading the data root back: the catalog sweep, net counts, and the REVIEW
endpoints that serve them.

Every run here is written by a real experiment through ``archived_run`` rather
than by hand-built directories: the catalog's whole job is to read what the
writers actually wrote, and a fixture that fabricates a manifest would pass
while the writers changed underneath it.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from nimbus.experiments.eds_map import run_eds_map
from nimbus.experiments.point_study import run_point_study
from nimbus.microscopes.mock import MockMicroscope
from nimbus.processing import net_counts as nc
from nimbus.runs import catalog
from nimbus.runs.storage import MANIFEST_NAME

pytest.importorskip("zarr", reason="the working store needs zarr>=3")

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

SAMPLE = "fkf-au-20260819-01"
OTHER_SAMPLE = "fkf-tio2-20260808-01"
POINTS = [(4, 4), (8, 8), (12, 12)]


def _mic():
    return MockMicroscope(rng=np.random.default_rng(0))


@pytest.fixture(autouse=True)
def _no_cache_between_tests():
    catalog.clear_cache()
    yield
    catalog.clear_cache()


def _map_run(root, sample_id=SAMPLE, **kw):
    run_eds_map(
        _mic(),
        sample_id=sample_id,
        scan_shape=(4, 3),
        haadf_shape=(16, 16),
        eds_dwell=0.001,
        data_root=root,
        elements=["Au"],
        **kw,
    )


def _point_run(root, *, sample_id=SAMPLE, should_stop=None):
    microscope = _mic()
    survey = microscope.acquire_haadf(3e-5, (32, 32))
    return run_point_study(
        microscope,
        sample_id=sample_id,
        points_pixel=POINTS,
        survey=survey,
        eds_dwell=0.001,
        data_root=root,
        should_stop=should_stop,
    )


# --- the listing ----------------------------------------------------------


def test_listing_reports_what_the_writers_wrote(tmp_path):
    _map_run(tmp_path)
    _point_run(tmp_path, sample_id=OTHER_SAMPLE)

    listing = catalog.list_runs(root=tmp_path)

    assert listing["root"] == str(tmp_path)
    assert listing["total"] == 2
    assert listing["skipped"] == []
    experiments = {entry["experiment"] for entry in listing["runs"]}
    assert experiments == {"eds_map", "point_study"}
    for entry in listing["runs"]:
        assert entry["complete"] is True
        assert entry["vendor"] == "tfs", "manifest carries the instrument"
        assert entry["started_utc"], "a run with no start time is unsortable"
        assert entry["files"]["store"] and entry["files"]["archive"]
        assert entry["files"]["preview"] == "preview.png"


def test_listing_is_newest_first(tmp_path):
    _map_run(tmp_path)
    _map_run(tmp_path)

    run_ids = [entry["run_id"] for entry in catalog.list_runs(root=tmp_path)["runs"]]

    assert run_ids == sorted(run_ids, reverse=True), (
        "run ids are timestamped and lexically sortable, so newest first is a "
        "reverse sort"
    )


def test_listing_filters_by_sample_and_limits(tmp_path):
    _map_run(tmp_path)
    _map_run(tmp_path, sample_id=OTHER_SAMPLE)
    _map_run(tmp_path, sample_id=OTHER_SAMPLE)

    one_sample = catalog.list_runs(root=tmp_path, sample_id=OTHER_SAMPLE)
    limited = catalog.list_runs(root=tmp_path, limit=1)

    assert {entry["sample_id"] for entry in one_sample["runs"]} == {OTHER_SAMPLE}
    assert one_sample["total"] == 2
    assert len(limited["runs"]) == 1
    assert limited["total"] == 3, "total counts the runs, not the page"


def test_a_corrupt_manifest_is_skipped_with_a_reason(tmp_path):
    _map_run(tmp_path)
    _map_run(tmp_path)
    listing = catalog.list_runs(root=tmp_path)
    broken = listing["runs"][0]
    (tmp_path / broken["sample_id"] / broken["run_id"] / MANIFEST_NAME).write_text(
        "{not json", encoding="utf-8"
    )

    listing = catalog.list_runs(root=tmp_path, refresh=True)

    assert [entry["run_id"] for entry in listing["runs"]] != [broken["run_id"]]
    assert listing["total"] == 1, "the other run still lists"
    assert [note["run_id"] for note in listing["skipped"]] == [broken["run_id"]]
    assert "unreadable" in listing["skipped"][0]["reason"]


def test_a_run_with_no_manifest_is_skipped_not_fatal(tmp_path):
    _map_run(tmp_path)
    (tmp_path / SAMPLE / "run-20260101T000000-aaaaaa").mkdir(parents=True)

    listing = catalog.list_runs(root=tmp_path)

    assert listing["total"] == 1
    assert len(listing["skipped"]) == 1
    assert MANIFEST_NAME in listing["skipped"][0]["reason"]


def test_a_missing_data_root_lists_nothing_rather_than_raising(tmp_path):
    listing = catalog.list_runs(root=tmp_path / "not-created-yet")

    assert listing["runs"] == [] and listing["skipped"] == []


# --- the cache ------------------------------------------------------------


def test_a_repeat_listing_does_not_reread_the_manifests(tmp_path, monkeypatch):
    _map_run(tmp_path)
    catalog.list_runs(root=tmp_path)

    reads: list[str] = []
    original = catalog._entry_for
    monkeypatch.setattr(
        catalog,
        "_entry_for",
        lambda root, sample, run: (reads.append(run), original(root, sample, run))[1],
    )

    catalog.list_runs(root=tmp_path)
    assert reads == [], "an unchanged run directory is not opened again"

    catalog.list_runs(root=tmp_path, refresh=True)
    assert len(reads) == 1, "refresh= forces the walk"


def test_a_new_run_appears_without_a_refresh(tmp_path):
    _map_run(tmp_path)
    assert catalog.list_runs(root=tmp_path)["total"] == 1

    _map_run(tmp_path)

    assert catalog.list_runs(root=tmp_path)["total"] == 2, (
        "a new run directory changes its sample directory's mtime, which is "
        "what invalidates the cached run list"
    )


def test_a_rewritten_manifest_is_noticed(tmp_path):
    _map_run(tmp_path)
    entry = catalog.list_runs(root=tmp_path)["runs"][0]
    path = tmp_path / entry["sample_id"] / entry["run_id"] / MANIFEST_NAME
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["note"] = "the good one"
    path.write_text(json.dumps(manifest), encoding="utf-8")

    assert catalog.list_runs(root=tmp_path)["runs"][0]["note"] == "the good one"


# --- one run --------------------------------------------------------------


def test_detail_inventories_the_store_of_a_map_run(tmp_path):
    _map_run(tmp_path)
    run_id = catalog.list_runs(root=tmp_path)["runs"][0]["run_id"]

    detail = catalog.run_detail(run_id, root=tmp_path)

    assert detail["unreadable"] is None
    assert detail["manifest"]["run_id"] == run_id
    contents = detail["contents"]
    assert contents["totals"] == {
        "frames": 1, "spectra": 0, "maps": 1, "diffraction": 0, "points": 0
    }
    assert contents["elements"] == ["Au"]
    event = contents["events"][0]
    assert event["image"]["shape"] == [16, 16]
    assert event["spectrum_image"]["shape"][:2] == [4, 3]
    assert event["spectrum_image"]["axis_energy"]["units"] == "eV"


def test_detail_inventories_the_per_point_records_of_a_point_run(tmp_path):
    _point_run(tmp_path)
    run_id = catalog.list_runs(root=tmp_path)["runs"][0]["run_id"]

    contents = catalog.run_detail(run_id, root=tmp_path)["contents"]

    assert contents["totals"]["spectra"] == len(POINTS)
    assert contents["totals"]["points"] == len(POINTS)
    points = [event["point"] for event in contents["events"] if "point" in event]
    assert [point["point_index"] for point in points] == [0, 1, 2]
    assert [(point["y_px"], point["x_px"]) for point in points] == [
        (float(y), float(x)) for y, x in POINTS
    ]


def test_an_aborted_run_lists_and_opens(tmp_path):
    stopped = {"n": 0}

    def should_stop() -> bool:
        stopped["n"] += 1
        return stopped["n"] > 1

    result = _point_run(tmp_path, should_stop=should_stop)
    assert result.aborted is True

    entry = catalog.list_runs(root=tmp_path)["runs"][0]
    assert entry["complete"] is False, "aborting keeps partial data, badged"

    detail = catalog.run_detail(entry["run_id"], root=tmp_path)
    assert detail["unreadable"] is None
    assert detail["contents"]["complete"] is False
    assert detail["contents"]["totals"]["spectra"] == 1, "the point it did reach"


def test_an_unknown_run_says_where_it_looked(tmp_path):
    _map_run(tmp_path)

    with pytest.raises(catalog.RunNotFound) as excinfo:
        catalog.run_detail("run-19700101T000000-000000", root=tmp_path)

    assert str(tmp_path) in str(excinfo.value)


def test_a_run_written_after_the_last_listing_is_still_findable(tmp_path):
    _map_run(tmp_path)
    catalog.list_runs(root=tmp_path)
    _map_run(tmp_path, sample_id=OTHER_SAMPLE)
    fresh = [
        entry for entry in catalog.list_runs(root=tmp_path, refresh=True)["runs"]
        if entry["sample_id"] == OTHER_SAMPLE
    ][0]

    assert catalog.find_run(fresh["run_id"], root=tmp_path)["path"] == fresh["path"]


# --- the map --------------------------------------------------------------


def test_the_map_reads_back_as_total_counts_and_a_summed_spectrum(tmp_path):
    _map_run(tmp_path)
    run_id = catalog.list_runs(root=tmp_path)["runs"][0]["run_id"]

    payload = catalog.read_map(run_id, root=tmp_path)

    assert payload["shape"] == [4, 3]
    assert payload["energy"]["units"] == "eV"
    assert payload["total_counts"]["shape"] == [4, 3]
    assert len(payload["total_counts"]["data"]) == 12
    assert payload["spectrum"]["counts"], "the element browser needs the spectrum"
    assert len(payload["spectrum"]["energies"]) == payload["channels"]
    assert sum(payload["total_counts"]["data"]) == pytest.approx(
        sum(payload["spectrum"]["counts"])
    ), "both are the same cube summed on different axes"


def test_a_run_with_no_map_says_so(tmp_path):
    _point_run(tmp_path)
    run_id = catalog.list_runs(root=tmp_path)["runs"][0]["run_id"]

    with pytest.raises(catalog.RunNotFound) as excinfo:
        catalog.read_map(run_id, root=tmp_path)

    assert "spectrum image" in str(excinfo.value)


def test_net_maps_carry_the_window_they_used(tmp_path):
    _map_run(tmp_path)
    run_id = catalog.list_runs(root=tmp_path)["runs"][0]["run_id"]

    payload = catalog.read_net_map(run_id, ["Au", "Zz"], root=tmp_path)

    assert [record["element"] for record in payload["elements"]] == ["Au"]
    record = payload["elements"][0]
    assert record["line"] == "La", "Au Ka is far outside the detector range"
    assert record["window_ev"][0] < nc.LINES["Au"][1] < record["window_ev"][1]
    assert record["net"]["shape"] == [4, 3]
    assert [note["element"] for note in payload["skipped"]] == ["Zz"]
    assert (
        len(catalog.read_net_map(run_id, ["Au", "au", "AU"], root=tmp_path)["elements"])
        == 1
    ), "one symbol, one pass over the cube, however it was spelled"
    assert "net counts" in payload["model"]["quantity"]


# --- the arithmetic -------------------------------------------------------


def _synthetic(line_ev: float, area: float, background: float, dispersion=10.0):
    energies = np.arange(0.0, 20000.0, dispersion)
    sigma = nc.fwhm_ev(line_ev) / 2.3548
    peak = (
        area
        * dispersion
        / (sigma * np.sqrt(2.0 * np.pi))
        * np.exp(-0.5 * ((energies - line_ev) / sigma) ** 2)
    )
    return energies, peak + background


def test_net_counts_recover_a_known_peak_area():
    line_ev = nc.LINES["Fe"][1]
    energies, counts = _synthetic(line_ev, area=10_000.0, background=25.0)

    result = nc.net_counts(counts, energies, "Fe")

    # A +/- 1 FWHM window holds 98.2% of a Gaussian; nothing here fits the
    # tails back on, so the recovered area is short by that much and no more.
    assert float(result.net) == pytest.approx(10_000.0 * 0.98, rel=0.02)
    assert float(result.background) == pytest.approx(
        25.0 * result.peak_channels, rel=0.01
    ), "a flat background must come back as the flat level times the window"
    assert float(result.gross - result.background) == pytest.approx(
        float(result.net)
    )


def test_net_counts_subtract_a_sloping_background():
    line_ev = nc.LINES["Cu"][1]
    energies, counts = _synthetic(line_ev, area=5_000.0, background=0.0)
    counts = counts + (0.01 * energies)

    result = nc.net_counts(counts, energies, "Cu")

    assert float(result.net) == pytest.approx(5_000.0 * 0.98, rel=0.03), (
        "the flanking bands define a line, so a ramp under the peak is removed"
    )


def test_an_empty_window_reports_no_element_rather_than_zero():
    energies = np.arange(0.0, 3000.0, 10.0)
    counts = np.zeros_like(energies)

    with pytest.raises(nc.LineOutOfRange) as excinfo:
        nc.net_counts(counts, energies, "Cu")

    assert "outside the acquired range" in str(excinfo.value)


def test_net_counts_are_computed_per_pixel_on_a_cube():
    line_ev = nc.LINES["Fe"][1]
    energies, one = _synthetic(line_ev, area=1_000.0, background=5.0)
    _, two = _synthetic(line_ev, area=4_000.0, background=5.0)
    cube = np.stack([np.stack([one, two]), np.stack([two, one])])

    result = nc.net_counts(cube, energies, "Fe")

    assert result.net.shape == (2, 2)
    assert result.net[0, 1] == pytest.approx(4.0 * result.net[0, 0], rel=0.01)


def test_a_negative_net_is_reported_rather_than_clipped():
    energies = np.arange(0.0, 20000.0, 10.0)
    counts = np.full_like(energies, 100.0)
    counts[(energies > 6200) & (energies < 6600)] = 60.0

    result = nc.net_counts(counts, energies, "Fe")

    assert float(result.net) < 0, (
        "a dip where a peak was sought is not evidence of the element"
    )


def test_the_line_table_switches_to_l_lines_where_k_leaves_the_range():
    assert nc.LINES["Fe"][0] == "Ka"
    assert nc.LINES["Ru"][0] == "Ka", "the last Ka inside 20 keV"
    assert nc.LINES["Rh"][0] == "La", "Rh Ka is 20.2 keV"
    assert nc.LINES["Pb"] == ("La", pytest.approx(10551.5))
    assert "Li" not in nc.LINES and "H" not in nc.LINES


# --- the endpoints --------------------------------------------------------


class TestReviewEndpoints:
    @pytest.fixture(autouse=True)
    def _needs_fastapi(self):
        pytest.importorskip("fastapi", reason="companion extra not installed")

    def _client(self, tmp_path, data_root):
        from fastapi.testclient import TestClient

        from nimbus.companion.server import create_app

        from .portutils import reserved_port

        app = create_app(
            frames_address=f"tcp://127.0.0.1:{reserved_port()}",
            static_dir="/nonexistent-dir",
            bookmarks_file=tmp_path / "bookmarks.json",
            data_root=data_root,
        )
        return TestClient(app)

    def test_runs_endpoint_serves_the_listing(self, tmp_path):
        root = tmp_path / "data"
        _map_run(root)
        _point_run(root, sample_id=OTHER_SAMPLE)

        with self._client(tmp_path, root) as client:
            body = client.get("/api/runs").json()
            filtered = client.get(f"/api/runs?sample_id={OTHER_SAMPLE}").json()

        assert body["total"] == 2
        assert {entry["experiment"] for entry in body["runs"]} == {
            "eds_map", "point_study"
        }
        assert [entry["sample_id"] for entry in filtered["runs"]] == [OTHER_SAMPLE]

    def test_run_detail_preview_and_map(self, tmp_path):
        root = tmp_path / "data"
        _map_run(root)

        with self._client(tmp_path, root) as client:
            run_id = client.get("/api/runs").json()["runs"][0]["run_id"]
            detail = client.get(f"/api/runs/{run_id}").json()
            preview = client.get(f"/api/runs/{run_id}/preview")
            map_body = client.get(f"/api/runs/{run_id}/map").json()
            net = client.get(f"/api/runs/{run_id}/map/net?elements=Au,O").json()
            no_elements = client.get(f"/api/runs/{run_id}/map/net")

        assert detail["run"]["run_id"] == run_id
        assert detail["contents"]["totals"]["maps"] == 1
        assert preview.status_code == 200
        assert preview.headers["content-type"] == "image/png"
        assert preview.content[:4] == b"\x89PNG"
        assert map_body["shape"] == [4, 3]
        assert [record["element"] for record in net["elements"]] == ["Au", "O"]
        assert len(net["elements"][0]["net"]["data"]) == 12
        assert no_elements.status_code == 400
        assert "elements=" in no_elements.json()["reason"]

    def test_an_unknown_run_is_a_404_that_says_where_it_looked(self, tmp_path):
        root = tmp_path / "data"
        _map_run(root)

        with self._client(tmp_path, root) as client:
            response = client.get("/api/runs/run-19700101T000000-000000")
            missing_map = client.get("/api/runs/run-19700101T000000-000000/map")

        assert response.status_code == 404
        assert response.json()["error"] == "unknown run"
        assert str(root) in response.json()["reason"]
        assert missing_map.status_code == 404

    def test_a_run_with_no_preview_404s_honestly(self, tmp_path):
        root = tmp_path / "data"
        _map_run(root)
        with self._client(tmp_path, root) as client:
            run_id = client.get("/api/runs").json()["runs"][0]["run_id"]
            entry = client.get(f"/api/runs/{run_id}").json()["run"]
            (root / entry["sample_id"] / run_id / "preview.png").unlink()
            response = client.get(f"/api/runs/{run_id}/preview")

        assert response.status_code == 404
        assert "preview" in response.json()["reason"]

    def test_an_aborted_run_is_listed_and_openable(self, tmp_path):
        root = tmp_path / "data"
        _point_run(root, should_stop=lambda: True)

        with self._client(tmp_path, root) as client:
            entry = client.get("/api/runs").json()["runs"][0]
            detail = client.get(f"/api/runs/{entry['run_id']}").json()

        assert entry["complete"] is False
        assert detail["contents"]["complete"] is False

    def test_spectra_serve_a_point_run(self, tmp_path):
        root = tmp_path / "data"
        _point_run(root)

        with self._client(tmp_path, root) as client:
            run_id = client.get("/api/runs").json()["runs"][0]["run_id"]
            everything = client.get(f"/api/runs/{run_id}/spectra").json()
            one = client.get(f"/api/runs/{run_id}/spectra?point=1").json()
            capped = client.get(f"/api/runs/{run_id}/spectra?limit=0")
            bad = client.get(f"/api/runs/{run_id}/spectra?point=-2")

        assert everything["count"] == len(POINTS)
        assert everything["units"] == "eV"
        assert len(everything["energies"]) == everything["spectra"][0]["channels"]
        assert "energies" not in everything["spectra"][0], (
            "one shared axis is sent once, not once per point"
        )
        assert one["count"] == 1
        assert one["spectra"][0]["point"]["point_index"] == 1
        assert one["spectra"][0]["point"]["y_px"] == float(POINTS[1][0])
        assert len(one["spectra"][0]["counts"]) == one["spectra"][0]["channels"]
        assert capped.status_code == 200, "limit= is not a spectra parameter"
        assert bad.status_code == 400

    def test_a_run_with_no_spectra_says_so(self, tmp_path):
        root = tmp_path / "data"
        _map_run(root)

        with self._client(tmp_path, root) as client:
            run_id = client.get("/api/runs").json()["runs"][0]["run_id"]
            response = client.get(f"/api/runs/{run_id}/spectra")

        assert response.status_code == 404
        assert "point spectra" in response.json()["reason"]

    def test_more_spectra_than_one_request_serves_is_a_400(self, tmp_path):
        root = tmp_path / "data"
        _point_run(root)

        with self._client(tmp_path, root) as client:
            run_id = client.get("/api/runs").json()["runs"][0]["run_id"]

        with pytest.raises(catalog.TooMany) as excinfo:
            catalog.read_spectra(run_id, root=root, limit=2)
        assert "?point=" in str(excinfo.value)

    def test_elements_are_deduplicated_and_capped(self, tmp_path):
        root = tmp_path / "data"
        _map_run(root)

        with self._client(tmp_path, root) as client:
            run_id = client.get("/api/runs").json()["runs"][0]["run_id"]
            repeated = client.get(
                f"/api/runs/{run_id}/map/net?elements=Au,Au,%20Au"
            ).json()
            too_many = client.get(
                f"/api/runs/{run_id}/map/net?elements="
                + ",".join(["Fe", "O", "Cu", "Ni", "Ti", "Cr", "Zn", "Si", "Al"])
            )

        assert [record["element"] for record in repeated["elements"]] == ["Au"], (
            "one pass over the cube per distinct element, not per mention"
        )
        assert too_many.status_code == 400
        assert "8" in too_many.json()["reason"]

    def test_negative_indices_are_refused_rather_than_reinterpreted(self, tmp_path):
        root = tmp_path / "data"
        _map_run(root)

        with self._client(tmp_path, root) as client:
            run_id = client.get("/api/runs").json()["runs"][0]["run_id"]
            listing = client.get("/api/runs?limit=-1")
            mapped = client.get(f"/api/runs/{run_id}/map?event=-2")
            net = client.get(f"/api/runs/{run_id}/map/net?elements=Au&event=-2")

        for response in (listing, mapped, net):
            assert response.status_code == 400
            assert response.json()["error"] == "bad request"

    def test_the_preview_content_type_comes_from_the_bytes(self, tmp_path):
        root = tmp_path / "data"
        _map_run(root)

        with self._client(tmp_path, root) as client:
            run_id = client.get("/api/runs").json()["runs"][0]["run_id"]
            entry = client.get(f"/api/runs/{run_id}").json()["run"]
            good = client.get(f"/api/runs/{run_id}/preview")
            (root / entry["sample_id"] / run_id / "preview.png").write_bytes(
                b"GIF89a not an image we serve"
            )
            impostor = client.get(f"/api/runs/{run_id}/preview")

        assert good.headers["content-type"] == "image/png"
        assert impostor.status_code == 409, (
            "a file whose bytes are not PNG or JPEG is not served as one"
        )
        assert "signature" in impostor.json()["reason"]

    def test_an_oversized_preview_is_refused(self, tmp_path):
        root = tmp_path / "data"
        _map_run(root)
        run_id = catalog.list_runs(root=root)["runs"][0]["run_id"]

        with pytest.raises(catalog.RunUnreadable) as excinfo:
            catalog.read_preview(run_id, root=root, max_bytes=16)

        assert "quick-look" in str(excinfo.value)

    def test_the_cli_passes_a_data_root_through(self, tmp_path, monkeypatch):
        import nimbus.companion.server as server
        from nimbus.companion.__main__ import main

        seen: dict[str, object] = {}
        monkeypatch.setattr(
            server, "create_app", lambda **kw: seen.update(kw) or object()
        )
        monkeypatch.setattr(
            "uvicorn.run", lambda *a, **kw: None, raising=False
        )

        main(["--data-root", str(tmp_path), "--no-kernel-auth"])

        assert seen["data_root"] == str(tmp_path)

    def test_no_data_root_is_a_503_rather_than_an_empty_gallery(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.delenv("NIMBUS_DATA_ROOT", raising=False)

        with self._client(tmp_path, None) as client:
            response = client.get("/api/runs")

        assert response.status_code == 503
        assert response.json()["error"] == "no data root"
        assert "NIMBUS_DATA_ROOT" in response.json()["reason"]
