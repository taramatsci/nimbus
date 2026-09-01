"""The ROI library: the store, its REST surface and the restore command.

Three layers, tested separately because they fail separately: the persisted
store (no server, no HTTP), the companion endpoints that build a record from
the caches, and the kernel end of ``restore_bookmark`` — which is the only one
of the three that can move a microscope.
"""

from __future__ import annotations

import base64
import json
import time

import numpy as np
import pytest

from nimbus.companion.bookmarks import (
    MAX_BOOKMARKS,
    STAGE_STALE_AFTER,
    BookmarkStore,
    default_bookmarks_path,
    thumbnail_data_uri,
)
from nimbus.companion.control import ControlPlane, validate_params
from nimbus.microscopes.types import HAADFFrame, StagePosition

from .portutils import reserved_port

PEN = {"holder": "Cedric", "kind": "web", "reason": "aligning"}
POSE = {"x": 1.2e-6, "y": -3.1e-6, "z": 8.0e-7, "alpha": 0.21, "beta": 0.0}

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _free_address() -> str:
    return f"tcp://127.0.0.1:{reserved_port()}"


# -- the store --------------------------------------------------------------


class TestStore:
    def test_crud_and_persistence_round_trip(self, tmp_path):
        path = tmp_path / "bookmarks.json"
        store = BookmarkStore(path)
        assert store.list() == []

        saved = store.add(POSE, name="particle 3", provenance="sam2")
        assert saved["id"].startswith("bm_")
        assert saved["name"] == "particle 3"
        assert saved["provenance"] == "sam2"
        assert saved["x"] == POSE["x"] and saved["alpha"] == POSE["alpha"]
        assert saved["thumbnail"] is None

        assert store.rename(saved["id"], "particle 4")["name"] == "particle 4"
        assert store.rename("bm_nope", "x") is None

        # A second store over the same file is the next companion start.
        reopened = BookmarkStore(path)
        assert [r["id"] for r in reopened.list()] == [saved["id"]]
        assert reopened.list()[0]["name"] == "particle 4"
        assert reopened.get(saved["id"])["y"] == POSE["y"]

        assert reopened.delete(saved["id"])["id"] == saved["id"]
        assert reopened.delete(saved["id"]) is None
        assert BookmarkStore(path).list() == []

    def test_a_corrupt_file_starts_empty_and_says_so(self, tmp_path, caplog):
        path = tmp_path / "bookmarks.json"
        path.write_text('{"bookmarks": [{"id": "bm_1", "x": 1.0}')  # truncated

        with caplog.at_level("WARNING"):
            store = BookmarkStore(path)
        assert store.list() == []
        assert len(caplog.records) == 1
        assert str(path) in caplog.records[0].getMessage()

        # …and the companion can still save into it.
        assert store.add(POSE) is not None
        assert BookmarkStore(path).list()[0]["x"] == POSE["x"]

    def test_records_that_cannot_be_driven_to_are_dropped_on_load(self, tmp_path):
        path = tmp_path / "bookmarks.json"
        good = {"id": "bm_good", **POSE, "name": "ok", "created": 1.0,
                "provenance": "human", "thumbnail": None}
        path.write_text(json.dumps({"bookmarks": [
            good,
            {**good, "id": "bm_nan", "alpha": None},          # unreadable axis
            {**good, "id": "bm_inf", "z": float("1e999")},    # not finite
            {**good, "id": ""},                               # no id
            "not a record",
        ]}))
        store = BookmarkStore(path)
        assert [r["id"] for r in store.list()] == ["bm_good"]
        # An unknown provenance is corrected rather than dropped: the pose is
        # still good and that is what a bookmark is for.
        path.write_text(json.dumps({"bookmarks": [{**good, "provenance": "ufo"}]}))
        assert BookmarkStore(path).list()[0]["provenance"] == "human"

    def test_writes_are_atomic_and_leave_no_litter(self, tmp_path):
        store = BookmarkStore(tmp_path / "bookmarks.json")
        for _ in range(3):
            store.add(POSE)
        assert sorted(p.name for p in tmp_path.iterdir()) == ["bookmarks.json"]
        assert len(json.loads((tmp_path / "bookmarks.json").read_text())["bookmarks"]) == 3

    def test_the_library_is_bounded(self, tmp_path, monkeypatch):
        monkeypatch.setattr("nimbus.companion.bookmarks.MAX_BOOKMARKS", 3)
        store = BookmarkStore(tmp_path / "bookmarks.json")
        for _ in range(3):
            assert store.add(POSE) is not None
        assert store.full
        assert store.add(POSE) is None  # refused, not silently evicting
        assert MAX_BOOKMARKS > 3  # the shipped cap, not the patched one

    def test_an_unwritable_path_costs_persistence_not_the_save(self, tmp_path):
        store = BookmarkStore(tmp_path / "nope" / "bookmarks.json")
        (tmp_path / "nope").write_text("i am a file")  # mkdir will fail
        record = store.add(POSE)
        assert record is not None and store.list()[0]["id"] == record["id"]

    def test_the_default_path_is_under_the_nimbus_directory(self):
        path = default_bookmarks_path()
        assert path.name == "bookmarks.json"
        assert "nimbus" in str(path)


class TestThumbnails:
    @staticmethod
    def _frame(image: np.ndarray) -> tuple[dict, bytes]:
        header = {
            "type": "frame", "frame_id": 1, "ts": time.time(),
            "dtype": str(image.dtype), "shape": list(image.shape),
            "received_at": time.time(),
        }
        return header, image.tobytes()

    def test_a_frame_becomes_a_128px_png_data_uri(self):
        image = np.tile(np.linspace(0, 5000, 512, dtype=np.float32), (512, 1))
        uri = thumbnail_data_uri(*self._frame(image))
        assert uri.startswith("data:image/png;base64,")
        blob = base64.b64decode(uri.split(",", 1)[1])
        assert blob.startswith(PNG_MAGIC)
        # IHDR carries the dimensions: bytes 16..24 are width and height.
        width = int.from_bytes(blob[16:20], "big")
        height = int.from_bytes(blob[20:24], "big")
        assert (width, height) == (128, 128)

    def test_the_window_survives_hot_pixels(self):
        image = np.full((64, 64), 100.0, dtype=np.float32)
        image[0, 0] = 1e9  # one dead-hot pixel
        image[32:, :] = 200.0
        grey = _decode(thumbnail_data_uri(*self._frame(image)))
        # Without the percentile window everything but the hot pixel maps to 0.
        assert grey.max() > 200
        assert grey.min() < 40

    def test_a_frame_it_cannot_read_costs_the_picture_only(self):
        header, blob = self._frame(np.zeros((4, 4), np.float32))
        assert thumbnail_data_uri(header, b"too short") is None
        assert thumbnail_data_uri({**header, "dtype": "wat"}, blob) is None
        assert thumbnail_data_uri({**header, "shape": "no"}, blob) is None

    def test_the_opencv_encoder_is_an_equal_fallback(self, monkeypatch):
        monkeypatch.setattr(
            "nimbus.companion.bookmarks._encode_pillow", lambda *_a: None
        )
        image = np.tile(np.linspace(0, 5000, 256, dtype=np.float32), (256, 1))
        uri = thumbnail_data_uri(*self._frame(image))
        blob = base64.b64decode(uri.split(",", 1)[1])
        assert blob.startswith(PNG_MAGIC)
        assert int.from_bytes(blob[16:20], "big") == 128

    def test_a_constant_frame_is_not_a_black_square(self):
        grey = _decode(thumbnail_data_uri(*self._frame(np.full((32, 32), 7.0, np.float32))))
        assert grey.min() == grey.max() == 128


def _decode(uri: str) -> np.ndarray:
    from PIL import Image  # the venv has it; the encoder falls back, this need not
    import io

    return np.asarray(Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1]))))


# -- the REST surface -------------------------------------------------------


class TestBookmarkEndpoints:
    @pytest.fixture(autouse=True)
    def _needs_fastapi(self):
        pytest.importorskip("fastapi", reason="companion extra not installed")

    @pytest.fixture()
    def client(self, tmp_path):
        from fastapi.testclient import TestClient

        from nimbus.companion.server import create_app

        app = create_app(
            frames_address=_free_address(),
            static_dir="/nonexistent-dir",
            bookmarks_file=tmp_path / "bookmarks.json",
        )
        with TestClient(app) as client:
            client.app_ref = app  # type: ignore[attr-defined]
            client.bookmarks_file = tmp_path / "bookmarks.json"  # type: ignore[attr-defined]
            yield client

    @staticmethod
    def _park_stage(app, age: float = 0.0, **overrides) -> None:
        stage = {**POSE, **overrides}
        app.state.hub.last_state = {
            "type": "state", "kind": "stage", "ts": time.time() - age,
            "stage": stage,
        }
        app.state.hub.last_state_mono = time.monotonic() - age

    @staticmethod
    def _park_frame(app, frame_id: int = 1) -> None:
        image = np.tile(np.linspace(0, 1, 64, dtype=np.float32), (64, 1))
        header = {
            "type": "frame", "frame_id": frame_id, "ts": time.time(),
            "dtype": "float32", "shape": [64, 64], "pixel_size_m": 1e-9,
            "unit": "m", "dwell_us": None, "mag_kx": None, "title": None,
            "info": None, "source": "test", "received_at": time.time(),
        }
        app.state.hub.last_frame = (header, image.tobytes())
        app.state.hub.last_frame_mono = time.monotonic()

    def test_crud_over_http(self, client):
        app = client.app_ref
        assert client.get("/api/bookmarks").json() == {"bookmarks": []}

        self._park_stage(app)
        created = client.post("/api/bookmarks", json={"name": "particle 3"})
        assert created.status_code == 200
        record = created.json()
        assert record["name"] == "particle 3"
        assert record["provenance"] == "human"
        assert record["x"] == POSE["x"] and record["beta"] == POSE["beta"]
        assert record["thumbnail"] is None  # no frame cached yet

        listed = client.get("/api/bookmarks").json()["bookmarks"]
        assert [r["id"] for r in listed] == [record["id"]]

        renamed = client.patch(
            f"/api/bookmarks/{record['id']}", json={"name": "particle 4"}
        )
        assert renamed.status_code == 200 and renamed.json()["name"] == "particle 4"
        assert client.patch("/api/bookmarks/bm_nope", json={"name": "x"}).status_code == 404

        # Persisted at every step, not at shutdown.
        on_disk = json.loads(client.bookmarks_file.read_text())["bookmarks"]
        assert on_disk[0]["name"] == "particle 4"

        assert client.delete(f"/api/bookmarks/{record['id']}").json()["ok"] is True
        assert client.delete(f"/api/bookmarks/{record['id']}").status_code == 404
        assert client.get("/api/bookmarks").json() == {"bookmarks": []}

    def test_a_stale_or_missing_stage_state_refuses_the_save(self, client):
        app = client.app_ref
        no_stage = client.post("/api/bookmarks", json={})
        assert no_stage.status_code == 409
        assert "no stage position" in no_stage.json()["reason"]

        self._park_stage(app, age=STAGE_STALE_AFTER + 5)
        stale = client.post("/api/bookmarks", json={})
        assert stale.status_code == 409
        assert "stage state is stale" in stale.json()["reason"]

        # An axis the kernel could not read is not half a bookmark either.
        self._park_stage(app, alpha=None)
        assert client.post("/api/bookmarks", json={}).status_code == 409

        self._park_stage(app, age=1.0)
        assert client.post("/api/bookmarks", json={}).status_code == 200

    def test_freshness_is_monotonic_not_wall_clock(self, client):
        app = client.app_ref
        self._park_stage(app)
        # Wall clock says an hour ago; the monotonic arrival says now, and the
        # monotonic one is the one that decides.
        app.state.hub.last_state["ts"] = time.time() - 3600
        assert client.post("/api/bookmarks", json={}).status_code == 200

    def test_the_thumbnail_comes_from_the_cached_frame(self, client):
        app = client.app_ref
        self._park_stage(app)
        self._park_frame(app)
        record = client.post("/api/bookmarks", json={"provenance": "llm"}).json()
        assert record["provenance"] == "llm"
        assert record["thumbnail"].startswith("data:image/png;base64,")
        blob = base64.b64decode(record["thumbnail"].split(",", 1)[1])
        assert blob.startswith(PNG_MAGIC)

    def test_every_mutation_reaches_the_browser(self, client):
        app = client.app_ref
        self._park_stage(app)
        with client.websocket_connect("/ws") as ws:
            burst = _burst(ws)
            assert burst[-1] == {"type": "bookmarks", "bookmarks": []}
            # …then the post-burst resync re-states it; mutations come after.
            assert _next(ws, "bookmarks")["bookmarks"] == []

            record = client.post("/api/bookmarks", json={"name": "one"}).json()
            assert _next(ws, "bookmarks")["bookmarks"][0]["name"] == "one"

            client.patch(f"/api/bookmarks/{record['id']}", json={"name": "two"})
            assert _next(ws, "bookmarks")["bookmarks"][0]["name"] == "two"

            client.delete(f"/api/bookmarks/{record['id']}")
            assert _next(ws, "bookmarks")["bookmarks"] == []

    def test_a_new_browser_is_told_the_library_in_its_burst(self, client):
        app = client.app_ref
        self._park_stage(app)
        client.post("/api/bookmarks", json={"name": "saved earlier"})
        with client.websocket_connect("/ws") as ws:
            message = _next(ws, "bookmarks")
            assert [r["name"] for r in message["bookmarks"]] == ["saved earlier"]

    def test_the_library_survives_a_companion_restart(self, tmp_path):
        from fastapi.testclient import TestClient

        from nimbus.companion.server import create_app

        path = tmp_path / "bookmarks.json"
        for name in ("first run", None):
            app = create_app(
                frames_address=_free_address(),
                static_dir="/nonexistent-dir",
                bookmarks_file=path,
            )
            with TestClient(app) as client:
                if name is not None:
                    TestBookmarkEndpoints._park_stage(app)
                    client.post("/api/bookmarks", json={"name": name})
                else:
                    listed = client.get("/api/bookmarks").json()["bookmarks"]
                    assert [r["name"] for r in listed] == ["first run"]


# -- restore_bookmark, control plane ----------------------------------------


class TestRestoreCommand:
    @pytest.fixture(autouse=True)
    def _needs_fastapi(self):
        pytest.importorskip("fastapi", reason="companion extra not installed")

    @pytest.fixture()
    def client(self, tmp_path):
        from fastapi.testclient import TestClient

        from nimbus.companion.server import create_app

        app = create_app(
            frames_address=_free_address(),
            static_dir="/nonexistent-dir",
            bookmarks_file=tmp_path / "bookmarks.json",
        )
        with TestClient(app) as client:
            client.app_ref = app  # type: ignore[attr-defined]
            yield client

    def _ready(self, client, frame_id: int = 5):
        """Pen held, kernel attached, a fresh frame and one saved bookmark."""
        app = client.app_ref
        client.post("/api/pen/claim", json=PEN)
        client.get("/api/kernel/commands?kernel_id=k1")
        TestBookmarkEndpoints._park_stage(app)
        TestBookmarkEndpoints._park_frame(app, frame_id=frame_id)
        return client.post("/api/bookmarks", json={"name": "particle 3"}).json()

    def test_the_pose_is_embedded_before_the_command_is_queued(self, client):
        record = self._ready(client)
        posted = client.post(
            "/api/command",
            json={"kind": "restore_bookmark",
                  "params": {"bookmark_id": record["id"]},
                  "frame_id": 5, "client_ref": "card-click"},
        )
        assert posted.status_code == 200

        row = client.get("/api/state").json()["commands"][-1]
        assert row["kind"] == "restore_bookmark"
        assert row["status"] == "queued"
        assert row["params"]["bookmark_id"] == record["id"]
        assert row["params"]["name"] == "particle 3"
        # Bare axis names, metres and radians — the frontend formats these.
        for key, value in POSE.items():
            assert row["params"][key] == pytest.approx(value)

        # …and the kernel is handed the same row, pose included.
        handed = client.get("/api/kernel/commands?kernel_id=k1").json()["commands"]
        assert handed[0]["params"]["alpha"] == pytest.approx(POSE["alpha"])

    def test_an_unknown_id_is_a_409_with_an_audit_row(self, client):
        self._ready(client)
        refused = client.post(
            "/api/command",
            json={"kind": "restore_bookmark", "params": {"bookmark_id": "bm_gone"},
                  "frame_id": 5},
        )
        assert refused.status_code == 409
        assert "unknown bookmark" in refused.json()["reason"]
        row = client.get("/api/state").json()["commands"][-1]
        assert row["status"] == "rejected"
        assert "bm_gone" in row["reason"]

    def test_it_is_gated_like_a_move_not_like_an_acquisition(self, client):
        record = self._ready(client)
        body = {"kind": "restore_bookmark", "params": {"bookmark_id": record["id"]},
                "frame_id": 5}

        # Stale view: a bookmark restore drives the stage, so it waits for a
        # fresh frame exactly as move_stage_by does.
        client.app_ref.state.hub.last_frame_mono = (
            time.monotonic() - (STAGE_STALE_AFTER + 60)
        )
        assert "stale frame" in client.post("/api/command", json=body).json()["reason"]

        TestBookmarkEndpoints._park_frame(client.app_ref, frame_id=5)
        assert client.post("/api/command", json=body).status_code == 200

        client.post("/api/pen/release", json=PEN)
        assert client.post("/api/command", json=body).json()["reason"] == "pen not held"

    def test_the_id_is_validated_at_intake(self):
        assert validate_params("restore_bookmark", {"bookmark_id": "bm_1"}) is None
        assert "bookmark_id" in validate_params("restore_bookmark", {})
        assert "bookmark_id" in validate_params("restore_bookmark", {"bookmark_id": 7})
        assert "bookmark_id" in validate_params("restore_bookmark", {"bookmark_id": " "})
        bad = validate_params(
            "restore_bookmark", {"bookmark_id": "bm_1", "alpha": float("nan")}
        )
        assert "alpha must be a finite number" in bad


# -- restore_bookmark, kernel side ------------------------------------------


class _Scope:
    """A microscope that only knows how to move: enough for restore_state."""

    def __init__(self) -> None:
        self.pos = StagePosition(0.0, 0.0, 0.0, 0.0, 0.0)
        self.moves: list[dict] = []

    def get_stage_position(self) -> StagePosition:
        return self.pos

    def move_stage_by(self, dx=0.0, dy=0.0, dz=0.0, da=0.0, db=0.0, speed=None):
        self.moves.append({"dx": dx, "dy": dy, "dz": dz, "da": da, "db": db})
        self.pos = StagePosition(
            self.pos.x + dx, self.pos.y + dy, self.pos.z + dz,
            self.pos.alpha + da, self.pos.beta + db,
        )
        return self.pos

    def acquire_haadf(self, dwell, shape, offset=(0.0, 0.0), park_beam_at=None):
        return HAADFFrame(
            image=np.zeros(shape, dtype=np.float32), pixel_size_m=1e-9, unit="m"
        )


class TestAttendRestore:
    @staticmethod
    def _row(**params):
        return {"id": "cmd_1", "kind": "restore_bookmark", "params": params}

    def test_the_pose_reaches_restore_state(self, monkeypatch):
        import nimbus.workflows.stage_bookmark as workflow

        attend_module = _attend_module()

        seen: dict = {}

        def _fake_restore(microscope, bookmark, **kw):
            seen["scope"] = microscope
            seen["bookmark"] = bookmark
            seen["kw"] = kw
            return microscope.get_stage_position()

        monkeypatch.setattr(workflow, "restore_state", _fake_restore)
        scope = _Scope()
        status, reason = attend_module._dispatch(
            scope, _DummyView(), _DummyLink(),
            self._row(bookmark_id="bm_1", name="particle 3", **POSE),
            dwell=1e-6, shape=(64, 64), offset=(0.0, 0.0), caps={},
            state=attend_module._LoopState(),
        )
        assert (status, reason) == ("done", None)
        assert seen["scope"] is scope
        bookmark = seen["bookmark"]
        assert (bookmark.x, bookmark.y, bookmark.z) == (POSE["x"], POSE["y"], POSE["z"])
        assert bookmark.alpha == POSE["alpha"] and bookmark.beta == POSE["beta"]
        assert bookmark.beam_shift is None and bookmark.defocus is None
        assert bookmark.label == "particle 3"
        assert seen["kw"] == {
            "restore_xy": True, "restore_z": True, "restore_alpha": True,
            "restore_beta": False, "restore_beam_shift": False,
            "restore_defocus": False, "verbose": False,
        }

    def test_it_actually_drives_the_stage_back(self):
        attend_module = _attend_module()

        scope = _Scope()
        scope.move_stage_by(dx=5e-6, dy=5e-6, dz=1e-6, da=0.5, db=0.3)
        status, _ = attend_module._dispatch(
            scope, _DummyView(), _DummyLink(),
            self._row(bookmark_id="bm_1", **POSE),
            dwell=1e-6, shape=(64, 64), offset=(0.0, 0.0), caps={},
            state=attend_module._LoopState(),
        )
        assert status == "done"
        assert scope.pos.x == pytest.approx(POSE["x"])
        assert scope.pos.y == pytest.approx(POSE["y"])
        assert scope.pos.z == pytest.approx(POSE["z"])
        assert scope.pos.alpha == pytest.approx(POSE["alpha"])
        # Beta is deliberately left alone in v1.
        assert scope.pos.beta == pytest.approx(0.3)

    def test_a_row_without_a_pose_is_rejected_not_guessed(self):
        attend_module = _attend_module()

        status, reason = attend_module._dispatch(
            _Scope(), _DummyView(), _DummyLink(),
            self._row(bookmark_id="bm_1"),
            dwell=1e-6, shape=(64, 64), offset=(0.0, 0.0), caps={},
            state=attend_module._LoopState(),
        )
        assert status == "rejected" and "finite x" in reason

    def test_an_instrument_error_is_an_error_row(self, monkeypatch):
        import nimbus.workflows.stage_bookmark as workflow

        attend_module = _attend_module()

        def _boom(*_a, **_kw):
            raise RuntimeError("stage stuck")

        monkeypatch.setattr(workflow, "restore_state", _boom)

        class _Link:
            def __init__(self):
                self.results = []

            def report(self, cmd_id, status, ms=None, reason=None):
                self.results.append((cmd_id, status, reason))

        link = _Link()
        attend_module._run_one(
            _Scope(), _DummyView(), link,
            self._row(bookmark_id="bm_1", **POSE),
            dwell=1e-6, shape=(64, 64), offset=(0.0, 0.0), caps={},
            state=attend_module._LoopState(),
        )
        assert link.results[0][1] == "error"
        assert "stage stuck" in link.results[0][2]


class _DummyView:
    """Just enough CompanionView for the dispatcher."""

    def __init__(self) -> None:
        self.dwell_us = None
        self.frames: list = []

    def publish_frame(self, frame, *, title=None, info=None, origin=None,
                      client_ref=None) -> None:
        self.frames.append((frame, title, self.dwell_us))


class _DummyLink:
    """Just enough KernelRelay for the dispatcher — the kinds tested here
    never poll it."""
    displaced = False

    def __init__(self) -> None:
        self.results: list[tuple] = []

    def poll(self, wait=0.0) -> list:
        return []

    def report(self, cmd_id, status, ms=None, reason=None) -> None:
        self.results.append((cmd_id, status, reason))


# -- acquire_frame settings -------------------------------------------------


class TestAcquireSettings:
    @pytest.mark.parametrize("params", [
        {}, {"dwell_us": 4.0}, {"size": 1024}, {"dwell_us": 0.1, "size": 256},
        {"dwell_us": 64, "size": 2048},
    ])
    def test_good_settings_pass(self, params):
        assert validate_params("acquire_frame", params) is None

    @pytest.mark.parametrize("params,expect", [
        ({"dwell_us": 0.05}, "between"),
        ({"dwell_us": 6400}, "between"),
        ({"dwell_us": "fast"}, "finite number"),
        ({"dwell_us": None}, "finite number"),
        ({"size": 300}, "must be one of"),
        ({"size": 512.5}, "must be an integer"),
        ({"size": True}, "finite number"),
    ])
    def test_bad_settings_name_the_field(self, params, expect):
        reason = validate_params("acquire_frame", params)
        assert reason is not None and expect in reason

    def test_the_kernel_uses_them_and_labels_the_frame_with_them(self):
        attend_module = _attend_module()

        scope = _Scope()
        view = _DummyView()
        view.dwell_us = 1.0
        status, _ = attend_module._dispatch(
            scope, view, _DummyLink(),
            {"id": "cmd_1", "kind": "acquire_frame",
             "params": {"dwell_us": 8.0, "size": 256}},
            dwell=1e-6, shape=(64, 64), offset=(0.0, 0.0), caps={},
            state=attend_module._LoopState(),
        )
        assert status == "done"
        frame, _title, labelled_dwell = view.frames[0]
        assert frame.image.shape == (256, 256)
        assert labelled_dwell == pytest.approx(8.0)
        # The live view goes back to its own dwell afterwards.
        assert view.dwell_us == 1.0

    def test_absent_settings_fall_back_to_the_loop(self):
        attend_module = _attend_module()

        scope = _Scope()
        view = _DummyView()
        view.dwell_us = 1.0
        attend_module._dispatch(
            scope, view, _DummyLink(),
            {"id": "cmd_1", "kind": "acquire_frame", "params": {}},
            dwell=2e-6, shape=(64, 64), offset=(0.0, 0.0), caps={},
            state=attend_module._LoopState(),
        )
        frame, _title, labelled_dwell = view.frames[0]
        assert frame.image.shape == (64, 64)
        assert labelled_dwell == pytest.approx(2.0)

    def test_the_server_refuses_them_at_intake(self):
        plane = ControlPlane()
        plane.kernel_attached = True
        plane.claim(**PEN)
        status, body = plane.submit(
            "acquire_frame", {"size": 999}, 1,
            latest_frame_id=1, latest_frame_age=1.0,
        )
        assert status == 409 and "size must be one of" in body["reason"]


# -- capabilities without a hello -------------------------------------------


class TestCapabilitiesWithoutHello:
    @pytest.fixture(autouse=True)
    def _needs_fastapi(self):
        pytest.importorskip("fastapi", reason="companion extra not installed")

    def test_a_dropped_hello_does_not_cost_the_session_its_blanker(self):
        """The PUB/SUB slow joiner eats the ``hello``; the capability state
        that follows the first frame has to be believed anyway."""
        from fastapi.testclient import TestClient

        from nimbus.companion.server import _handle, create_app

        app = create_app(frames_address=_free_address(), static_dir="/nonexistent-dir")
        with TestClient(app) as client:
            hub = app.state.hub
            client.post("/api/pen/claim", json=PEN)
            client.get("/api/kernel/commands?kernel_id=k1")

            # No hello at all — straight to a frame and the capability state
            # attend() publishes after it.
            image = np.zeros((2, 2), np.float32)
            header = {"frame_id": 1, "ts": time.time(), "dtype": "float32",
                      "shape": [2, 2], "pixel_size_m": 1e-9, "unit": "m",
                      "dwell_us": None, "mag_kx": None, "title": None,
                      "info": None, "source": "attend"}
            _handle(hub, [b"frame", json.dumps(header).encode(), image.tobytes()])
            _handle(hub, [b"state", json.dumps({
                "kind": "capabilities", "ts": time.time(), "publisher_id": "pub-1",
                "capabilities": {"beam_blank": True, "mag_read": True},
            }).encode()])

            assert hub.control.capabilities == {"beam_blank": True, "mag_read": True}
            blank = client.post(
                "/api/command",
                json={"kind": "set_blank", "params": {"on": True}, "frame_id": 1},
            )
            assert blank.status_code == 200

    def test_a_stranger_still_cannot_rewrite_the_live_publisher(self):
        plane = ControlPlane()
        plane.adopt_publisher("pub-1")
        assert plane.note_publisher("pub-2", adopt_if_unset=True) is False
        assert plane.note_publisher("pub-1", adopt_if_unset=True) is True
        # And a lone ``bye`` from an unknown publisher never adopts.
        fresh = ControlPlane()
        assert fresh.note_publisher("pub-9") is False


class TestAttendRepublishesCapabilities:
    def test_the_first_frame_is_followed_by_a_capability_state(self):
        attend = _attend_module().attend

        published: list[dict] = []

        class _Relay:
            displaced = False
            failures = 0

            def poll(self, wait=0.0):
                return []

            def report(self, *a, **kw):
                return None

        class _View:
            def __init__(self, *a, **kw):
                self.dwell_us = None
                self.mag_kx = None

            def publish_frame(self, *a, **kw):
                published.append({"kind": "frame"})

            def publish_stage(self, *a, **kw):
                pass

            def publish_state(self, kind, **fields):
                published.append({"kind": kind})

            def publish_capabilities(self, caps):
                published.append({"kind": "capabilities", "caps": dict(caps)})

            def close(self):
                pass

        attend_module = _attend_module()
        original = attend_module.CompanionView
        attend_module.CompanionView = _View
        try:
            attend(_Scope(), relay=_Relay(), max_seconds=0.05, poll_wait=0.0,
                   publish_stage=False)
        finally:
            attend_module.CompanionView = original

        kinds = [p["kind"] for p in published]
        assert "capabilities" in kinds
        assert kinds.index("frame") < kinds.index("capabilities")

    def test_a_relay_failure_makes_the_next_good_poll_re_announce(self):
        attend = _attend_module().attend

        published: list[str] = []

        class _FlakyRelay:
            displaced = False

            def __init__(self):
                self.failures = 0
                self.polls = 0

            def poll(self, wait=0.0):
                self.polls += 1
                if self.polls == 1:
                    self.failures += 1  # what KernelRelay does on a dead companion
                return []

            def report(self, *a, **kw):
                return None

        class _View:
            def __init__(self, *a, **kw):
                self.dwell_us = None
                self.mag_kx = None

            def publish_frame(self, *a, **kw):
                published.append("frame")

            def publish_stage(self, *a, **kw):
                pass

            def publish_state(self, kind, **fields):
                published.append(kind)

            def publish_capabilities(self, caps):
                published.append("capabilities")

            def close(self):
                pass

        attend_module = _attend_module()
        original = attend_module.CompanionView
        attend_module.CompanionView = _View
        try:
            attend(_Scope(), relay=_FlakyRelay(), max_seconds=0.15, poll_wait=0.0,
                   publish_stage=False)
        finally:
            attend_module.CompanionView = original

        # One after the first frame, one after the poll that recovered.
        assert published.count("capabilities") >= 2


def _attend_module():
    """The ``attend`` *module*, not the function of the same name that the
    package re-exports (``import a.b as c`` would hand us the function)."""
    import importlib

    return importlib.import_module("nimbus.companion.attend")


def _burst(ws, tries: int = 30) -> list[dict]:
    """The initial burst's text messages, up to and including the bookmarks
    one (which the hub queues last of the stateful set)."""
    out: list[dict] = []
    for _ in range(tries):
        message = ws.receive()
        if message.get("bytes"):
            continue
        payload = json.loads(message["text"])
        out.append(payload)
        if payload["type"] == "bookmarks":
            return out
    raise AssertionError("no bookmarks message in the burst")


def _next(ws, kind: str, tries: int = 30) -> dict:
    for _ in range(tries):
        message = ws.receive()
        if message.get("bytes"):
            continue
        payload = json.loads(message["text"])
        if payload["type"] == kind:
            return payload
    raise AssertionError(f"no {kind!r} message arrived")
