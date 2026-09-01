from __future__ import annotations

import numpy as np

from ..metadata.fields import empty_state
from .types import (
    EDSMapBand,
    DiffractionFrame,
    EDSMap,
    EDSSpectrum,
    HAADFFrame,
    ScreenPosition,
    StagePosition,
)


class MockMicroscope:
    """In-memory microscope for tests and offline development.

    Structurally satisfies the capability ``Protocol``s in ``capabilities.py``
    without inheriting from ``TFSMicroscopeBase`` — demonstrates that the
    abstraction is structural, not nominal.

    Synthetic HAADF: image variance follows a Gaussian peaked at
    ``FOCUS_OPTIMUM`` with width ``FOCUS_SIGMA``. The autofocus workflow
    maximises ``np.var(image) / np.mean(image)**2``, so the mock converges
    to ``FOCUS_OPTIMUM`` under any reasonable optimiser.

    Every call appends ``(name, kwargs)`` to ``self.calls`` for inspection.

    Declares itself as a ``mock`` model so an archive produced in testing says
    so. NXem requires ``fabrication/model``, and a test file that claimed to
    come from a real instrument would be worse than one that admits what it is.
    """

    #: NXem fabrication/model.
    MODEL_NAME: str = "mock"

    #: Declared the way every real client declares them, so an experiment can
    #: ask the instrument what it defaults to instead of carrying a constant
    #: of its own. These match this class's own method signatures; they were
    #: only in those signatures before, which meant the mock could not answer
    #: a question both real vendors can.
    DEFAULT_DISPERSION_INDEX: int = 14
    DEFAULT_STEM_SPOT_SIZE: int = 3

    FOCUS_OPTIMUM: float = 0.0
    FOCUS_SIGMA: float = 2e-7
    NOISE_LEVEL: float = 0.01

    def __init__(self, rng: np.random.Generator | None = None):
        self._stage = StagePosition(0.0, 0.0, 0.0, 0.0, 0.0)
        self._defocus = 5e-7
        self._mag = 10_000.0
        self._screen = ScreenPosition.UP
        self._blanked = False
        self._rng = rng or np.random.default_rng(0)
        self.calls: list[tuple[str, dict]] = []

    def _record(self, name: str, **kwargs):
        self.calls.append((name, kwargs))

    def get_stage_position(self) -> StagePosition:
        self._record("get_stage_position")
        return self._stage

    def move_stage_by(
        self,
        dx: float = 0.0,
        dy: float = 0.0,
        dz: float = 0.0,
        da: float = 0.0,
        db: float = 0.0,
        speed: float | None = None,
    ) -> StagePosition:
        self._record("move_stage_by", dx=dx, dy=dy, dz=dz, da=da, db=db, speed=speed)
        s = self._stage
        self._stage = StagePosition(
            s.x + dx, s.y + dy, s.z + dz, s.alpha + da, s.beta + db
        )
        return self._stage

    def set_defocus(self, df_m: float) -> float:
        self._record("set_defocus", df_m=df_m)
        self._defocus = float(df_m)
        return self._defocus

    def change_defocus(self, df_m: float) -> float:
        self._record("change_defocus", df_m=df_m)
        self._defocus += float(df_m)
        return self._defocus

    def get_defocus(self) -> float:
        self._record("get_defocus")
        return self._defocus

    def get_instrument_state(self) -> dict[str, object]:
        """Every field in the canonical set, in one call.

        The mock supplies plausible values for everything, which makes it the
        *upper bound* on what a snapshot can contain — real instruments will
        return ``None`` for some of these, and that difference is the point of
        the Phase 1 null list. ``eds_*`` stay ``None`` here because the mock has
        no EDS analyser state to report; that models a real partial case rather
        than pretending completeness.
        """
        self._record("get_instrument_state")
        state = empty_state()
        state.update(
            {
                "defocus": self._defocus,
                "magnification": self._mag,
                "camera_length": 0.115,
                "semi_convergence_angle": 0.0177,
                "field_of_view": 1.2e-7,
                "probe": 3,
                "probe_current": 5.0e-11,
                "rotation": 0.0,
                # STEM, because that is what the mock's HAADF and EDS imply.
                # A camera_length above without a mode beside it would be
                # exactly the ambiguity these two fields exist to remove.
                "imaging_mode": "STEM",
                "function_mode": "SM-MAG",
                "high_tension": 300_000.0,
                "screen_current": 1.0e-9,
                "dwell_time": 3e-6,
                "detector_gain": 1000,
                "detector_offset": 2000,
            }
        )
        return state

    def set_stem_magnification(self, mag: float) -> float:
        self._record("set_stem_magnification", mag=mag)
        self._mag = float(mag)
        return self._mag

    def get_stem_magnification(self) -> float:
        self._record("get_stem_magnification")
        return float(self._mag)

    def set_beam_blanked(self, blanked: bool) -> bool:
        # Same fail-closed contract as the real client wrapper: a non-bool
        # (notably None) must not coerce to False and "unblank".
        if not isinstance(blanked, bool):
            raise TypeError(
                f"set_beam_blanked(blanked=...) requires a bool, got {blanked!r} "
                f"({type(blanked).__name__})"
            )
        self._record("set_beam_blanked", blanked=blanked)
        self._blanked = blanked
        return self._blanked

    def get_beam_blanked(self) -> bool:
        self._record("get_beam_blanked")
        return self._blanked

    # Capability probes: the mock implements both routes natively, so these
    # are unconditionally True. They exist so callers can probe uniformly
    # across the mock and the remote TFS wrapper (where availability depends
    # on the server version actually running on the scope PC).
    def probe_beam_blank(self) -> bool:
        self._record("probe_beam_blank")
        return True

    def probe_stem_magnification(self) -> bool:
        self._record("probe_stem_magnification")
        return True

    def _synthetic_focus_quality(self) -> float:
        offset = self._defocus - self.FOCUS_OPTIMUM
        quality = float(np.exp(-0.5 * (offset / self.FOCUS_SIGMA) ** 2))
        noise = self.NOISE_LEVEL * float(self._rng.standard_normal())
        return max(quality + noise * quality, 1e-6)

    def acquire_haadf(
        self,
        dwell: float,
        shape: tuple[int, int],
        offset: tuple[float, float] = (0.0, 0.0),
        park_beam_at: tuple[float, float] | None = None,
    ) -> HAADFFrame:
        self._record(
            "acquire_haadf",
            dwell=dwell,
            shape=shape,
            offset=offset,
            park_beam_at=park_beam_at,
        )
        q = self._synthetic_focus_quality()
        image = (
            1.0
            + 0.5 * np.sqrt(q) * self._rng.standard_normal(shape).astype(np.float32)
        )
        return HAADFFrame(
            image=image,
            pixel_size_m=1e-9,
            unit="m",
            rot90_k=int(getattr(self, "HAADF_ROT90_K", 0)),
        )

    def start_live_scan(
        self,
        dwell: float,
        shape: tuple[int, int],
        offset: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        self._record("start_live_scan", dwell=dwell, shape=shape, offset=offset)

    def stop_live_scan(self) -> None:
        self._record("stop_live_scan")

    def acquire_eds(
        self,
        beam_position: tuple[float, float],
        dwell: float,
        dispersion_index: int = 14,
        spot_size: int = 3,
    ) -> EDSSpectrum:
        self._record(
            "acquire_eds",
            beam_position=beam_position,
            dwell=dwell,
            dispersion_index=dispersion_index,
            spot_size=spot_size,
        )
        counts = self._rng.poisson(50, size=4000).astype(np.float32)
        return EDSSpectrum(counts=counts, dispersion_ev=5.0, offset_ev=0.0)

    def acquire_eds_map(
        self,
        scan_shape: tuple[int, int],
        eds_dwell: float,
        haadf_dwell: float,
        haadf_shape: tuple[int, int] = (512, 512),
        offset: tuple[float, float] = (0.0, 0.0),
        dispersion_index: int = 14,
        spot_size: int = 3,
        dwell_per_pixel: float | None = None,
        sweep_count: int = 1,
        collection_mode: str = "Sweep",
    ) -> EDSMap:
        self._record(
            "acquire_eds_map",
            scan_shape=scan_shape,
            eds_dwell=eds_dwell,
            haadf_dwell=haadf_dwell,
            haadf_shape=haadf_shape,
            offset=offset,
            dispersion_index=dispersion_index,
            spot_size=spot_size,
            dwell_per_pixel=dwell_per_pixel,
            sweep_count=sweep_count,
            collection_mode=collection_mode,
        )
        rows, cols = int(scan_shape[0]), int(scan_shape[1])
        haadf = self.acquire_haadf(haadf_dwell, haadf_shape, offset)
        cube = self._rng.poisson(50, size=(rows, cols, 4000)).astype(np.float32)
        beam_positions = np.zeros((rows, cols, 2), dtype=float)
        return EDSMap(
            cube=cube,
            dispersion_ev=5.0,
            offset_ev=0.0,
            haadf=haadf,
            beam_positions_m=beam_positions,
            scan_shape=(rows, cols),
        )

    def acquire_eds_map_band(
        self,
        scan_shape: tuple[int, int],
        eds_dwell: float,
        haadf_dwell: float,
        haadf_shape: tuple[int, int] = (512, 512),
        row_start: int = 0,
        row_end: int | None = None,
        offset: tuple[float, float] = (0.0, 0.0),
        with_haadf: bool = True,
        dispersion_index: int = 14,
        spot_size: int = 3,
    ) -> EDSMapBand:
        rows, cols = int(scan_shape[0]), int(scan_shape[1])
        row_start = int(row_start)
        row_end = rows if row_end is None else int(row_end)
        self._record(
            "acquire_eds_map_band",
            scan_shape=scan_shape,
            eds_dwell=eds_dwell,
            haadf_dwell=haadf_dwell,
            haadf_shape=haadf_shape,
            row_start=row_start,
            row_end=row_end,
            offset=offset,
            with_haadf=with_haadf,
            dispersion_index=dispersion_index,
            spot_size=spot_size,
        )
        if not (0 <= row_start < row_end <= rows):
            raise ValueError(
                f"row band ({row_start}, {row_end}) is not inside a {rows}-row "
                "map"
            )
        band_rows = row_end - row_start
        haadf = (
            self.acquire_haadf(haadf_dwell, haadf_shape, offset)
            if with_haadf else None
        )
        cube = self._rng.poisson(
            50, size=(band_rows, cols, 4000)
        ).astype(np.float32)
        return EDSMapBand(
            cube=cube,
            dispersion_ev=5.0,
            offset_ev=0.0,
            beam_positions_m=np.zeros((band_rows, cols, 2), dtype=float),
            row_start=row_start,
            row_end=row_end,
            haadf=haadf,
        )

    def acquire_ed(
        self,
        exposure: float,
        image_size: int = 2,
        binning: int = 2,
        spot_size: int = 9,
    ) -> DiffractionFrame:
        self._record(
            "acquire_ed",
            exposure=exposure,
            image_size=image_size,
            binning=binning,
            spot_size=spot_size,
        )
        sizes = {0: 2048, 1: 1024, 2: 512, 3: 256}
        n = sizes.get(image_size, 512) // max(binning, 1)
        image = self._rng.poisson(10, size=(n, n)).astype(np.float32)
        return DiffractionFrame(image=image, pixel_to_inv_nm=0.1, unit="1/nm")

    def get_rotation_center(self) -> dict[str, float]:
        self._record("get_rotation_center")
        return {"X": 0.0, "Y": 0.0}

    def set_rotation_center(self, x: float, y: float) -> dict[str, float]:
        self._record("set_rotation_center", x=x, y=y)
        return {"X": float(x), "Y": float(y)}

    def screen_up(self) -> None:
        self._record("screen_up")
        self._screen = ScreenPosition.UP

    def screen_down(self) -> None:
        self._record("screen_down")
        self._screen = ScreenPosition.DOWN

    def get_screen_position(self) -> ScreenPosition:
        self._record("get_screen_position")
        return self._screen
