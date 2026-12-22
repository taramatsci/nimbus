from __future__ import annotations

import numpy as np

from ..metadata.fields import empty_state
from .types import (
    DiffractionFrame,
    EDSMap,
    EDSSpectrum,
    HAADFFrame,
    ScreenPosition,
    StagePosition,
    TEMCameraFrame,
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

    #: F200 condenser presets, 2026-11-09, raw DAC. ``ALIGN`` is STEM ALIGN at
    #: spot 8; every other mode gets the STEM MAG values (spot 10).
    OPTICS_PRESETS: dict = {
        "ALIGN": {
            "lenses": {
                "CL1": 0xE000, "CL2": 0x6AFA, "CL3": 0xB6C0, "CM": 0x0000,
                "OLc": 0xB7FE, "OLf": 0x8017, "OM1": 0, "OM2": 0,
                "IL1": 0x5297, "IL2": 0x519C, "IL3": 0xDD9A, "IL4": 0,
                "PL1": 0xE234, "PL2": 0, "PL3": 0,
            },
            "deflectors": {
                "CL_STIG": [0x8BE0, 0x80C0],
                "PLA": [0x8000, 0x8000],
                "SPOT_A": [0x93B8, 0x78E9],
            },
            "spot_size_index": 7,
        },
        "MAG": {
            "lenses": {
                "CL1": 0xFFFF, "CL2": 0x68F6, "CL3": 0xAC00, "CM": 0x0000,
                "OLc": 0xB7FE, "OLf": 0x8017, "OM1": 0, "OM2": 0,
                "IL1": 0x5092, "IL2": 0xBAFC, "IL3": 0x8C9C, "IL4": 0,
                "PL1": 0xFA00, "PL2": 0, "PL3": 0,
            },
            "deflectors": {
                "CL_STIG": [0x8BC0, 0x7ED0],
                "PLA": [0x8010, 0x7FB0],
                "SPOT_A": [0x9410, 0x78B0],
            },
            "spot_size_index": 9,
        },
    }
    SHARED_DEFLECTOR_PRESET: dict = {"BA1": [0x7800, 0x7EE0], "BA2": [0x6A90, 0x854C]}
    WRITABLE_LENSES: tuple = ("CL1", "CL2", "CL3", "CM", "OLf")
    WRITABLE_DEFLECTORS: tuple = ("BA1", "BA2", "CL_STIG", "PLA")

    #: STEM function-mode indices, including the names the F200 itself
    #: reports (``Alignment``, ``MAG``).
    _STEM_MODE_INDEX: dict = {
        "ALIGN": 0, "ALIGNMENT": 0, "SMLMAG": 1, "SMMAG": 2, "MAG": 2,
        "AMAG": 3, "UUDIFF": 4, "ROCKING": 5,
    }

    FOCUS_OPTIMUM: float = 0.0
    FOCUS_SIGMA: float = 2e-7
    NOISE_LEVEL: float = 0.01

    def __init__(
        self,
        rng: np.random.Generator | None = None,
        *,
        ed_calibrated: bool = True,
    ):
        self._stage = StagePosition(0.0, 0.0, 0.0, 0.0, 0.0)
        self._defocus = 5e-7
        self._mag = 10_000.0
        self._screen = ScreenPosition.UP
        self._function_mode = "SM-MAG"
        #: Condenser optics, per function mode, created on first visit from
        #: the presets the F200 reported on 2026-11-09: each mode's own
        #: (panel) lens values and its CL stig / PLA. BA1/BA2 are shared
        #: between modes, as on the instrument.
        self._optics_modes: dict[str, dict] = {}
        #: **FLC is global, not per mode** (measured on the F200 2026-11-16,
        #: CM and CL3, then all four condenser lenses in a real alignment):
        #: one switch and one value per lens. Under FLC a lens reads that
        #: value in every mode; released, each mode falls back to its own
        #: value. ``None`` = FLC off.
        self._flc: dict[str, int | None] = {}
        self._shared_deflectors = {
            name: list(xy) for name, xy in self.SHARED_DEFLECTOR_PRESET.items()
        }
        #: Fault injection. A name in ``optics_drop_writes`` accepts a write
        #: and changes nothing -- how a refused PyJEM write presents, since the
        #: setters return ``None`` either way. A name in ``optics_fail_reads``
        #: raises when read.
        self.optics_drop_writes: set[str] = set()
        self.optics_fail_reads: set[str] = set()
        #: What the camera sees in ALIGN and MAG, driven by the optics above.
        #: Its ``aperture_offset`` is the operator's condenser aperture.
        from .probe_sim import ProbeOpticsModel

        self.beam_model = ProbeOpticsModel(rng=np.random.default_rng(1))
        #: A phantom specimen (``specimen_sim.SpecimenPhantom``). When set, the
        #: HAADF survey shows it and ``acquire_ed`` returns the pattern of
        #: whatever is under the parked beam. ``None`` keeps the old synthetic
        #: behaviour every other test relies on.
        self.specimen = None
        #: Where the beam is parked (metres), and the shape/pixel size of the
        #: survey it was parked within -- park_beam refuses without one.
        self.parked_m: tuple[float, float] | None = None
        self._last_survey: tuple[tuple[int, int], float] | None = None
        self._blanked = False
        self._rng = rng or np.random.default_rng(0)
        self.calls: list[tuple[str, dict]] = []
        #: Whether ``acquire_ed`` returns a reciprocal calibration. ``True``
        #: mimics TFS, which reads one from TIA; ``False`` mimics JEOL, where
        #: nothing measures it and the frame carries the inputs instead.
        #: Default ``True`` keeps every existing test's expectations.
        self.ed_calibrated = ed_calibrated

    def _record(self, name: str, /, **kwargs):
        self.calls.append((name, kwargs))
        # Fault injection (H-5): every mock method records itself first, so
        # this is the one place a scheduled fault can fire from.
        faults = self.__dict__.get("_faults")
        if faults:
            counts = self.__dict__.setdefault("_fault_counts", {})
            n = counts.get(name, 0)
            counts[name] = n + 1
            fault = faults.get(name, {}).pop(n, None)
            if fault is not None:
                raise fault

    def inject(self, method: str, fault: BaseException, *, at: int = 0) -> None:
        """Raise ``fault`` from the ``at``-th call (0-based) of ``method``, once.

        ``nimbus.microscopes.faults`` builds the exceptions the real client
        raises. Calls are counted from the first injection onwards, per method.
        """
        faults = self.__dict__.setdefault("_faults", {})
        counts = self.__dict__.setdefault("_fault_counts", {})
        faults.setdefault(method, {})[counts.get(method, 0) + int(at)] = fault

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
                "imaging_mode": getattr(self, "imaging_mode", "STEM"),
                "function_mode": self._function_mode,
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
        self._last_survey = (tuple(shape), 1e-9)
        if park_beam_at is not None:
            self.parked_m = (float(park_beam_at[0]), float(park_beam_at[1]))
        if self.specimen is not None:
            image = self.specimen.haadf(tuple(shape), 1e-9, self._rng)
        else:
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
        if self.specimen is not None:
            if self.parked_m is None:
                raise RuntimeError("the beam is not parked: take a survey or park it first")
            image = self.specimen.pattern(*self.parked_m, n, exposure, self._rng)
        else:
            image = self._rng.poisson(10, size=(n, n)).astype(np.float32)
        if self.ed_calibrated:
            return DiffractionFrame(
                image=image,
                pixel_to_inv_nm=0.1,
                unit="1/nm",
                calibration_source="vendor",
                exposure_s=float(exposure),
            )

        # The JEOL shape: inputs recorded, reciprocal axis absent because
        # nothing measured it. Both branches exist here so the archiving path
        # is exercised for a calibrated *and* an uncalibrated pattern — the
        # uncalibrated one is what the F200 produces today.
        return DiffractionFrame(
            image=image,
            pixel_to_inv_nm=None,
            unit=None,
            sensor_pitch_m=4.6155e-6,
            camera_length_m=1.5,
            high_tension_v=200000.0,
            exposure_s=float(exposure),
            calibration_source=None,
        )

    @staticmethod
    def _fold(name: str) -> str:
        return "".join(ch for ch in str(name).upper() if ch not in " -_")

    def get_function_mode(self) -> dict:
        self._record("get_function_mode")
        # Read directly, not through get_instrument_state: the snapshot's
        # optics read calls this, and the snapshot must read state once.
        return {
            "imaging_mode": getattr(self, "imaging_mode", "STEM"),
            "index": self._STEM_MODE_INDEX.get(self._fold(self._function_mode)),
            "name": self._function_mode,
        }

    # --- condenser optics (OpticsControl) ---------------------------------
    #
    # Same contract as the JEOL server: raw DAC integers, range-checked, every
    # write proven by read-back and a mismatch raised.

    def _optics_here(self) -> dict:
        key = "ALIGN" if self._STEM_MODE_INDEX.get(self._fold(self._function_mode)) == 0 else "MAG"
        mode_key = self._fold(self._function_mode)
        if mode_key not in self._optics_modes:
            preset = self.OPTICS_PRESETS[key]
            self._optics_modes[mode_key] = {
                "preset": preset,
                "lenses": {
                    n: {"value": v, "flc": False} for n, v in preset["lenses"].items()
                },
                "deflectors": {n: list(xy) for n, xy in preset["deflectors"].items()},
            }
        return self._optics_modes[mode_key]

    def _deflector_ref(self, name: str) -> list:
        if name in self._shared_deflectors:
            return self._shared_deflectors[name]
        return self._optics_here()["deflectors"][name]

    def get_optics_state(self) -> dict:
        self._record("get_optics_state")
        here = self._optics_here()
        state = {
            "function_mode": self.get_function_mode(),
            "spot_size_index": here["preset"]["spot_size_index"],
            "spot_size_index_base": 0,
            "lenses": {},
            "deflectors": {},
            "unavailable": {},
        }
        for name in here["lenses"]:
            if name in self.optics_fail_reads:
                state["unavailable"]["lens:" + name] = "TEMError: injected"
            else:
                state["lenses"][name] = self._lens_view(name)
        names = list(self._shared_deflectors) + list(here["deflectors"])
        for name in names:
            if name in self.optics_fail_reads:
                state["unavailable"]["deflector:" + name] = "TEMError: injected"
            else:
                state["deflectors"][name] = list(self._deflector_ref(name))
        return state

    def _lens_view(self, name: str) -> dict:
        """What a lens reads in the current mode: the global FLC value if
        FLC is on, else this mode's own value."""
        flc = self._flc.get(name)
        if flc is not None:
            return {"value": int(flc), "flc": True}
        return {"value": int(self._optics_here()["lenses"][name]["value"]), "flc": False}

    @staticmethod
    def _dac(value, what: str) -> int:
        if isinstance(value, bool) or int(value) != value or not 0 <= int(value) <= 0xFFFF:
            raise ValueError(f"{what}={value!r} is outside the 16-bit DAC range 0..0xFFFF")
        return int(value)

    def set_deflector(self, name: str, x: int, y: int) -> dict:
        self._record("set_deflector", name=name, x=x, y=y)
        if name not in self.WRITABLE_DEFLECTORS:
            raise ValueError(f"{name!r} is not a writable deflector.")
        target = [self._dac(x, name + " x"), self._dac(y, name + " y")]
        ref = self._deflector_ref(name)
        before = list(ref)
        if name not in self.optics_drop_writes:
            ref[:] = target
        after = list(self._deflector_ref(name))
        if after != target:
            raise RuntimeError(f"set_deflector {name} did not take: reads {after}")
        return {"name": name, "before": before, "after": after}

    def set_lens_flc(self, name: str, value: int) -> dict:
        self._record("set_lens_flc", name=name, value=value)
        if name not in self.WRITABLE_LENSES:
            raise ValueError(f"{name!r} is not a lens this microscope writes.")
        value = self._dac(value, name)
        before = self._lens_view(name)
        if name not in self.optics_drop_writes:
            self._flc[name] = value  # one register, every mode
        after = self._lens_view(name)
        if after != {"value": value, "flc": True}:
            raise RuntimeError(f"set_lens_flc {name} did not take: reads {after}")
        return {"name": name, "before": before, "after": after}

    def park_beam(self, position_m: tuple[float, float]) -> dict:
        """Move the parked beam within the last survey's field (BeamParker)."""
        self._record("park_beam", position_m=position_m)
        if self._last_survey is None:
            raise RuntimeError("park_beam needs a survey first: it addresses that survey's field")
        (rows, cols), pixel = self._last_survey
        half_x, half_y = rows * pixel / 2, cols * pixel / 2
        x, y = float(position_m[0]), float(position_m[1])
        if not (-half_x <= x <= half_x and -half_y <= y <= half_y):
            raise ValueError(f"{position_m} is outside the survey field (±{half_x}, ±{half_y} m)")
        self.parked_m = (x, y)
        return {"parked_m": self.parked_m}

    def get_beam_camera_settings(self) -> dict:
        self._record("get_beam_camera_settings")
        n = self.beam_model.frame
        return {"camera_name": "mock-screen-camera", "package": "mock",
                "settings": {"OutputImageInformation": {"DataBits": 16,
                                                        "ImageSize": {"Width": n, "Height": n}},
                             "ExposureTimeValue": 10000.0},
                "insert_state_raw": "'True'"}

    def acquire_beam_image(self, exposure_s: float) -> dict:
        """The camera frame for the current optics (BeamImager)."""
        self._record("acquire_beam_image", exposure_s=exposure_s)
        optics = self.get_optics_state()
        return {
            "image": self.beam_model.render(optics, exposure_s),
            "exposure_s": float(exposure_s),
            "function_mode": optics["function_mode"],
        }

    def set_lens_for_test(self, name: str, value: int) -> None:
        """Set a lens's own value in the current mode, bypassing FLC. **Mock only.**

        The real server never writes OLf (it is on EXCLUDED_CALLS); tests need
        it to reproduce the operator turning a knob by hand. While the lens is
        under FLC the FLC value still wins, as on the instrument.
        """
        self._optics_here()["lenses"][name]["value"] = int(value)

    def set_flc_for_test(self, name: str, value: int | None) -> None:
        """Put a lens under FLC (or release it) without a recorded call. **Mock only.**

        For tests that need a session to *start* with a lens already under
        FLC -- as the F200 did on 2026-11-16, when an alignment was kept.
        """
        self._flc[name] = None if value is None else int(value)

    def release_lens_flc(self, name: str) -> dict:
        self._record("release_lens_flc", name=name)
        if name not in self.WRITABLE_LENSES:
            raise ValueError(f"{name!r} is not a lens this microscope writes.")
        before = self._lens_view(name)
        if name not in self.optics_drop_writes:
            self._flc[name] = None  # released in every mode at once
        after = self._lens_view(name)
        if after["flc"]:
            raise RuntimeError(f"release_lens_flc {name} did not release it: {after}")
        return {"name": name, "before": before, "after": after}

    def select_function_mode(
        self, name: str, settle_s: float = 0.0
    ) -> dict:
        self._record("select_function_mode", name=name, settle_s=settle_s)
        self._function_mode = str(name)
        return self.get_function_mode()

    def acquire_tem_image(
        self,
        exposure: float,
        image_size: int | None = None,
        binning: int | None = None,
    ) -> TEMCameraFrame:
        self._record(
            "acquire_tem_image",
            exposure=exposure,
            image_size=image_size,
            binning=binning,
        )
        # ``None`` means "leave the camera as it is", as on the real client.
        binning = 1 if binning is None else binning
        sizes = {0: 2048, 1: 1024, 2: 512, 3: 256}
        n = sizes.get(image_size, 512) // max(binning, 1)
        return TEMCameraFrame(
            image=self._rng.poisson(10, size=(n, n)).astype(np.uint16),
            sensor_pixel_size_m=4.6155e-6,
            binning=(binning, binning),
            exposure_s=float(exposure),
            camera_name="mock-camera",
        )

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


class DetectorMockMicroscope(MockMicroscope):
    """A ``MockMicroscope`` whose HAADF is in or out of the beam path, as on the F200.

    The plain mock has no detector mechanics, which is how a 4D-STEM scan that
    asked the camera for a pattern with the HAADF still inserted passed every
    test: on the F200 the camera cannot see past an inserted HAADF, and the JEOL
    client refuses. This one enforces both halves -- a camera frame is refused
    while the HAADF is in, and a HAADF frame is blank while it is out -- so a
    workflow has to sequence them, as it will on the column.

    A separate class rather than new methods on ``MockMicroscope``: adding
    ``DetectorMechanics`` there would change what every other experiment does
    in its tests (``single_frame`` inserts the detector when it can).
    """

    #: The MDP survey's pixel size, metres. The real MDP's is an open question
    #: (the 2.5x discrepancy); the LUT route does not need it.
    MDP_PIXEL_M = 1e-9
    #: HAADF counts per unit of phantom signal, and the retracted baseline
    #: (F200 2026-11-16: ~12 000 bright / ~250 dark in, ~93 out).
    MDP_GAIN = 10_000.0
    MDP_BASELINE = 93.0

    def __init__(self, *args, haadf_inserted: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.haadf_inserted = bool(haadf_inserted)
        #: Motorised aperture holes by name (0 = open): a CLA and an OLA in.
        self.aperture_holes: dict[str, int] = {"CLA": 2, "OLA": 1, "HCA": 0, "SAA": 0}
        #: The last MDP survey's (shape, pixel size): the field LUT positions address.
        self._mdp_field: tuple[tuple[int, int], float] | None = None
        #: Fault injection: the beam drifts this far (metres, x/y) off its LUT
        #: position during an exposure -- a beam that does not hold.
        self.lut_hold_offset_m: tuple[float, float] = (0.0, 0.0)
        #: Fault injection: the MDP lands this far (metres) off every target --
        #: a wrong survey-to-beam mapping.
        self.lut_targeting_offset_m: tuple[float, float] = (0.0, 0.0)
        #: A HAADF offset (pedestal) on the probed signal, as on the F200
        #: 2026-11-26 (~12 000-20 000): it defeats a bright/dark ratio.
        self.haadf_point_pedestal = 0.0
        #: An open MDP hold (``held_mdp``), as on the server: other MDP calls end it.
        self.mdp_held = False
        #: False: behave like a server that predates the hold (no route).
        self.supports_mdp_hold = True
        #: False: a server with the hold but older than its point options
        #: (2026-11-26): it ignores them and its reply lacks them.
        self.supports_mdp_hold_options = True
        #: False: a server older than the cached-reads / live-camera options
        #: (2026-11-29): it ignores them and its reply lacks them.
        self.supports_camera_hold_options = True
        #: False: a server older than LUT offset stepping (2026-12-14): it
        #: ignores the option and its reply lacks it.
        self.supports_lut_offset_stepping = True
        #: False: a server older than the per-point SightX camera (2026-12-22):
        #: it ignores ``snapshot_camera`` and its reply lacks it.
        self.supports_sightx_snapshot = True
        #: A reason string: the server refuses offset stepping with it, as one
        #: whose controller reads back no LUTOffset would.
        self.lut_offset_refusal: str | None = None
        #: Fault injection for a live camera: each snapshot returns the frame
        #: exposed this many snapshots earlier (0 = always the current beam).
        #: A lag the per-point discards do not cover is carry-over.
        self.live_camera_lag = 0
        #: A reason string: SightX's live cache is unavailable, as when SightX
        #: is closed or the server predates the option (2026-12-16).
        self.camera_cache_refusal: str | None = None
        #: Fault injection: applied to every frame read from the cache, so it
        #: can differ from the snapshot's (counts, orientation).
        self.camera_cache_transform = None
        #: Fault injection: the cache stops updating at this ``acquire_ed_at``
        #: call number (0-based), as when SightX is closed mid-scan.
        self.camera_cache_freezes_at: int | None = None
        self._live_exposures: list[tuple[float, float]] = []
        #: Fault injection for the camera stall (F200 2026-11-30: ~30 s in
        #: ``camera.snapshot``, then a frame): ``acquire_ed_at`` call number
        #: (0-based) -> the snapshot seconds to report. Reported, not slept.
        self.camera_stall_at: dict[int, float] = {}
        #: Fault injection: call numbers whose frame is the previous call's
        #: (a stale frame, byte for byte).
        self.stale_frame_at: set[int] = set()
        self._ed_at_calls = 0
        self._last_ed_frame = None
        self._held_points = 0

    # --- the MDP lookup-table route (LUTPositioner) -------------------------

    def acquire_haadf_mdp(self, dwell: float, shape: tuple[int, int] = (512, 512)):
        self._end_hold()
        self._record("acquire_haadf_mdp", dwell=dwell, shape=shape)
        frame = self.acquire_haadf(dwell=dwell, shape=shape)
        self.calls.pop()  # recorded as the MDP survey, not a TEM raster
        self._mdp_field = (tuple(int(v) for v in shape), self.MDP_PIXEL_M)
        return frame

    def _lut_to_m(self, position) -> tuple[float, float]:
        """Normalised ``(x, y)`` -> phantom metres. x runs along columns, y along rows."""
        if self._mdp_field is None:
            raise RuntimeError("no MDP survey yet: a LUT position addresses its field")
        (rows, cols), pixel = self._mdp_field
        nx, ny = float(position[0]), float(position[1])
        if not (-4.0 <= nx <= 4.0 and -4.0 <= ny <= 4.0):
            raise ValueError(f"LUT position {position} outside the controller's range")
        return (ny * rows * pixel / 2 + self.lut_targeting_offset_m[0],
                nx * cols * pixel / 2 + self.lut_targeting_offset_m[1])

    def _signal_m(self, x_m: float, y_m: float) -> float:
        if not self.haadf_inserted:
            return float(self.MDP_BASELINE + self._rng.normal(0.0, 3.0))
        level = self.specimen.haadf_at(x_m, y_m) if self.specimen is not None else 1.0
        return float(self.haadf_point_pedestal + self.MDP_GAIN * level
                     + self._rng.normal(0.0, 20.0))

    def mdp_hold_begin(self, lease_s=None, *, point_settle_s=None, setup_once=False,
                       cache_reads=False, camera_live=False, discard_frames=1,
                       lut_offset_stepping=False, camera_cache=False,
                       snapshot_camera="detectorext"):
        import warnings

        from .server_build import StaleServerError

        if not self.supports_mdp_hold:
            raise StaleServerError("the server does not handle 'mdp_hold_begin'")
        self._record("mdp_hold_begin", lease_s=lease_s, point_settle_s=point_settle_s,
                     setup_once=setup_once, cache_reads=cache_reads, camera_live=camera_live,
                     discard_frames=discard_frames, lut_offset_stepping=lut_offset_stepping,
                     camera_cache=camera_cache,
                     **({"snapshot_camera": snapshot_camera}
                        if snapshot_camera != "detectorext" else {}))
        if snapshot_camera not in ("detectorext", "sightx"):
            raise ValueError(f"snapshot_camera must be detectorext or sightx, got {snapshot_camera!r}")
        sightx_snapshot = snapshot_camera == "sightx" and not camera_live
        if sightx_snapshot and self.camera_cache_refusal is not None:
            raise RuntimeError(self.camera_cache_refusal)
        if camera_cache:
            if self.camera_cache_refusal is not None:
                raise RuntimeError(self.camera_cache_refusal)
            if not camera_live or int(discard_frames) < 1:
                raise ValueError("camera_cache needs camera_live and discard_frames >= 1")
        self.mdp_held = True
        live = bool(camera_live) and self.supports_camera_hold_options
        offset = (bool(lut_offset_stepping) and self.supports_lut_offset_stepping
                  and self.lut_offset_refusal is None)
        self.mdp_hold_options = {"camera_live": live,
                                 "discard_frames": int(discard_frames) if live else 0,
                                 "setup_once": bool(setup_once), "lut_offset": offset,
                                 "camera_cache": live and bool(camera_cache),
                                 "snapshot_camera": None if live else snapshot_camera}
        self._live_exposures = []
        self._held_points = 0
        reply = {"held": True, "lease_s": lease_s}
        if self.supports_camera_hold_options:
            reply.update(cache_reads=bool(cache_reads), cache_refresh_points=25,
                         camera_live=live, discard_frames=int(discard_frames) if live else 0,
                         camera_cache=live and bool(camera_cache),
                         sightx_camera_name="bottomCCD" if camera_cache or sightx_snapshot
                         else None)
            if self.supports_sightx_snapshot:
                reply["snapshot_camera"] = None if live else snapshot_camera
        elif cache_reads or camera_live:
            warnings.warn("this server ignored the cached-reads / live-camera options",
                          RuntimeWarning, stacklevel=2)
            reply.update(cache_reads=False, camera_live=False, discard_frames=0,
                         camera_options_ignored=True)
        if self.supports_mdp_hold_options:
            reply.update(point_settle_s=0.5 if point_settle_s is None else float(point_settle_s),
                         setup_once=bool(setup_once))
        elif point_settle_s is not None or setup_once:
            warnings.warn("this server ignored the held-point options", RuntimeWarning,
                          stacklevel=2)
            reply.update(point_settle_s=None, setup_once=False, options_ignored=True)
        if self.supports_lut_offset_stepping:
            if lut_offset_stepping and not offset:
                warnings.warn(f"the server refused LUT offset stepping "
                              f"({self.lut_offset_refusal})", RuntimeWarning, stacklevel=2)
            reply.update(lut_offset_stepping=offset,
                         lut_offset_refused=self.lut_offset_refusal if lut_offset_stepping
                         else None,
                         lut_offset_original=[0.0, 0.0] if offset else None)
        elif lut_offset_stepping:
            warnings.warn("this server ignored LUT offset stepping", RuntimeWarning,
                          stacklevel=2)
            reply.update(lut_offset_stepping=False,
                         lut_offset_refused="the server predates LUT offset stepping")
        self.mdp_hold_reply = reply
        return reply

    def check_camera_cache(self):
        self._record("check_camera_cache")
        refusal = self.camera_cache_refusal
        return {"available": refusal is None, "reason": refusal, "camera_name": "bottomCCD"}

    def mdp_hold_end(self):
        self._record("mdp_hold_end")
        self.mdp_hold_options = {"camera_live": False, "discard_frames": 0}
        self._live_exposures = []
        was, self.mdp_held = self.mdp_held, False
        return {"held": False, "released": was}

    def held_mdp(self, lease_s=None, *, point_settle_s=None, setup_once=False,
                 cache_reads=False, camera_live=False, discard_frames=1,
                 lut_offset_stepping=False, camera_cache=False,
                 snapshot_camera="detectorext"):
        from .jeol.base import JEOLMicroscopeBase

        return JEOLMicroscopeBase.held_mdp(self, lease_s, point_settle_s=point_settle_s,
                                           setup_once=setup_once, cache_reads=cache_reads,
                                           camera_live=camera_live,
                                           discard_frames=discard_frames,
                                           lut_offset_stepping=lut_offset_stepping,
                                           camera_cache=camera_cache,
                                           snapshot_camera=snapshot_camera)

    def _end_hold(self):
        # The server ends a hold before any other MDP instruction.
        if self.mdp_held:
            self.mdp_hold_end()

    def acquire_signal_at(self, positions, dwell: float = 3e-5, samples_per_point: int = 8):
        self._end_hold()
        self._record("acquire_signal_at", positions=list(positions), dwell=dwell,
                     samples_per_point=samples_per_point)
        return [self._signal_m(*self._lut_to_m(p)) for p in positions]

    def acquire_ed_at(self, position, exposure: float, image_size=None, binning=None,
                      camera_name=None, dwell: float = 3e-5, samples: int = 8):
        from .types import HeldBeamPattern

        self._record("acquire_ed_at", position=tuple(position), exposure=exposure,
                     held=self.mdp_held)
        if self.haadf_inserted:
            raise RuntimeError("the HAADF is inserted and the camera cannot see past it "
                               "(as the JEOL client refuses)")
        import dataclasses as _dc
        import time as _time

        # The per-call timing fields the server sends (2026-11-27), measured
        # here for real on the mock's own steps -- not invented numbers.
        t_start = _time.monotonic()
        t = _time.monotonic()
        x_m, y_m = self._lut_to_m(position)
        signal = self._signal_m(x_m, y_m)
        self.parked_m = (x_m + self.lut_hold_offset_m[0], y_m + self.lut_hold_offset_m[1])
        place_s = _time.monotonic() - t
        kwargs = {}
        if image_size is not None:
            kwargs["image_size"] = image_size
        if binning is not None:
            kwargs["binning"] = binning
        t = _time.monotonic()
        options = getattr(self, "mdp_hold_options", None) or {}
        live = bool(self.mdp_held and options.get("camera_live"))
        discards = int(options.get("discard_frames", 0)) if live else 0
        cached = live and bool(options.get("camera_cache"))
        if cached and self.camera_cache_freezes_at is not None \
                and self._ed_at_calls >= self.camera_cache_freezes_at:
            raise RuntimeError("no new frame from SightX's live image")
        if not live:
            self._live_exposures = []          # a camera started afresh holds nothing
        for _ in range(discards + 1):
            self._live_exposures.append(self.parked_m)
        lag = self.live_camera_lag if live else 0
        shown = self._live_exposures[max(0, len(self._live_exposures) - 1 - lag)]
        here, self.parked_m = self.parked_m, shown
        try:
            frame = MockMicroscope.acquire_ed(self, exposure, **kwargs)
        finally:
            self.parked_m = here
        frame_s = _time.monotonic() - t
        self.calls.pop()
        call_no, self._ed_at_calls = self._ed_at_calls, self._ed_at_calls + 1
        if cached and self.camera_cache_transform is not None:
            frame = _dc.replace(frame, image=self.camera_cache_transform(frame.image))
        if call_no in self.stale_frame_at and self._last_ed_frame is not None:
            frame = self._last_ed_frame
        self._last_ed_frame = frame
        calls_s = [["mock.place_beam", place_s], ["mock.frame", frame_s]]
        if call_no in self.camera_stall_at:
            calls_s.append(["camera.snapshot", float(self.camera_stall_at[call_no])])
        point = [[float(position[0]), float(position[1])]] * 2
        by_offset = self.mdp_held and bool(options.get("lut_offset"))
        offset_read = [float(position[0]), float(position[1])] if by_offset else None
        if by_offset:
            point = [[0.0, 0.0]] * 2  # the centre table; the offset says where
        handler_s = _time.monotonic() - t_start
        setup = {}
        if self.mdp_held:
            reuse = self._held_points > 0 and options.get("setup_once")
            setup["point_setup"] = "reused" if reuse else "set"
            self._held_points += 1
        return HeldBeamPattern(frame=frame, beam={**setup,
            "requested": [float(position[0]), float(position[1])], "signal": signal,
            "samples": int(samples), "dwell_us": dwell * 1e6,
            "lut_position_before": point, "lut_position_after": point,
            "positioning": "lut_offset" if by_offset else "lut_table",
            "lut_offset_before": offset_read, "lut_offset_after": offset_read,
            "camera_call_s": float(exposure),
            "calls_s": calls_s,
            "reads_cached": False, "camera_live": live, "frames_discarded": discards,
            "camera_route": "sightx_cache" if cached else "sightx_snapshot"
            if self.mdp_held and options.get("snapshot_camera") == "sightx" else "snapshot",
            "handler_s": handler_s,
            "client_call_s": _time.monotonic() - t_start,
            "client_decode_s": 0.0,
        })

    def get_detector_inserted(self) -> bool:
        self._record("get_detector_inserted")
        return self.haadf_inserted

    def insert_detector(self) -> bool:
        self._record("insert_detector")
        self.haadf_inserted = True
        return self.haadf_inserted

    def retract_detector(self) -> bool:
        self._record("retract_detector")
        self.haadf_inserted = False
        return self.haadf_inserted

    def get_aperture(self, aperture: str) -> dict:
        self._record("get_aperture", aperture=aperture)
        name = str(aperture).upper()
        hole = self.aperture_holes[name]
        return {"aperture": name, "hole": hole, "open": hole == 0}

    def set_aperture_hole(self, aperture: str, hole: int) -> dict:
        self._record("set_aperture_hole", aperture=aperture, hole=hole)
        name = str(aperture).upper()
        if name not in self.aperture_holes or not 0 <= int(hole) <= 4:
            raise ValueError(f"no aperture {aperture!r} hole {hole!r} on this mock")
        before = self.aperture_holes[name]
        self.aperture_holes[name] = int(hole)
        return {**self.get_aperture(name), "hole_before": before, "seconds": 0.0}

    def acquire_ed(self, *args, **kwargs):
        if self.haadf_inserted:
            raise RuntimeError(
                "the HAADF is inserted and the camera cannot see past it "
                "(as the JEOL client refuses)"
            )
        return super().acquire_ed(*args, **kwargs)

    def acquire_haadf(self, *args, **kwargs):
        frame = super().acquire_haadf(*args, **kwargs)
        if not self.haadf_inserted:
            from dataclasses import replace

            blank = self._rng.normal(0.0, 0.01, size=frame.image.shape).astype(np.float32)
            frame = replace(frame, image=blank)
        return frame
