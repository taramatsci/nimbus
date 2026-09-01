"""JEOL client: capability-bound, model-aware, units converted at the boundary.

Sibling to ``microscopes/tfs/base.py`` and deliberately the same shape — a
transport-based client whose subclasses override class constants only. Nothing
above this package learns that JEOL exists; the workflows and experiments keep
binding to the protocols in ``capabilities.py``.

**Units are converted here and nowhere else.** JEOL reports stage position in
nanometres and degrees, exposure in microseconds; nimbus works in metres,
radians and seconds throughout (``microscopes/types.py``). Every conversion in
this file is a boundary conversion. If one leaks upward, a workflow starts
carrying vendor units and the abstraction has failed.

**Beam position is in metres for the TEM raster, and a fraction for the MDP.**
Those are two scan controllers, not one convention with an exception.

The TEM raster takes metres and converts to scan pixels server-side, where the
pixel calibration lives. EDS is scanned by the **MDP controller**, which cannot
run at the same time as the TEM raster and addresses its field as a fraction in
``[-1, 1]`` — so ``acquire_eds_with_survey`` takes a fraction. Metres are not
convertible there: the MDP's pixel calibration is a separate, unmeasured
quantity, and reusing the TEM's would put every spectrum in the wrong place
while looking entirely reasonable.
"""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np

from ...metadata.fields import empty_state
from ..capabilities import (
    CapabilityUnavailableError,
    has_capability,
    require_capability,
)
from ..geometry import normalised_to_pixel, rotate_region_px
from ..transport import Transport
from ..types import (
    EDSMap,
    EDSSpectrum,
    HAADFFrame,
    ScreenPosition,
    StagePosition,
)
from .models import ModelSpec, emitter_type_for, gun_name_for, model_spec

# --- boundary conversions ------------------------------------------------

_NM_PER_M = 1e9
_US_PER_S = 1e6


def nm_to_m(value: float | None) -> float | None:
    return None if value is None else float(value) / _NM_PER_M


def m_to_nm(value: float) -> float:
    return float(value) * _NM_PER_M


def deg_to_rad(value: float | None) -> float | None:
    return None if value is None else math.radians(float(value))


def rad_to_deg(value: float) -> float:
    return math.degrees(float(value))


def us_to_s(value: float | None) -> float | None:
    return None if value is None else float(value) / _US_PER_S


def s_to_us(value: float) -> float:
    return float(value) * _US_PER_S


__all__ = [
    "CapabilityUnavailableError",
    "GunMismatchError",
    "JEOLMicroscopeBase",
    "deg_to_rad",
    "m_to_nm",
    "nm_to_m",
    "rad_to_deg",
    "s_to_us",
    "us_to_s",
]


class GunMismatchError(RuntimeError):
    """The declared model and the instrument's reported gun disagree.

    Raised on connect rather than warned about. A session that believes it is
    on a different instrument writes subtly wrong metadata into every archive
    it produces, and no downstream consumer can detect that afterwards — the
    numbers are all plausible. One restart is the cheaper failure.
    """


class JEOLMicroscopeBase:
    """Base for all JEOL instruments. Subclasses override constants only.

    Behaviour is shared; what differs between a JEM-F200 and an ARM200F is
    declared in ``models.py`` and referenced here through ``MODEL``.
    """

    #: Which declared model this class is. Subclasses set it.
    MODEL: ModelSpec | None = None

    #: Convention block this instrument's archives are written under. Without
    #: it every JEOL acquisition took the ``vendor="tfs"`` default and recorded
    #: TFS sign conventions — measured on a different instrument, in a field no
    #: downstream reader could check.
    VENDOR: str = "jeol"

    #: Screen angle index -> nimbus ScreenPosition. JEOL reports three angles
    #: (0 deg, 7 deg, 90 deg) where nimbus has UP/DOWN, so 7 deg is mapped to
    #: UNKNOWN rather than silently collapsed into DOWN: it is a real,
    #: distinguishable state and calling it DOWN would be a false record.
    SCREEN_POSITIONS: dict[int, ScreenPosition] = {
        0: ScreenPosition.DOWN,
        1: ScreenPosition.UNKNOWN,  # 7 degrees — no nimbus equivalent
        2: ScreenPosition.UP,
    }

    DEFAULT_DISPERSION_INDEX: int = 0
    DEFAULT_STEM_SPOT_SIZE: int = 3

    #: Whether ``acquire_eds_map`` takes a ``region`` and puts the map there.
    #:
    #: Asked as a flag rather than guessed from the signature, because the two
    #: mappers fail differently: TIA has no region at all and centres its grid,
    #: so a caller that sent one and assumed it was honoured would archive a
    #: map of the middle of the field labelled with the operator's box. A
    #: caller that reads False must say the map is centred, not draw the box.
    EDS_MAP_HONOURS_REGION: bool = True

    #: CCW 90-degree rotations applied to a raw frame at acquire time.
    #:
    #: **Derived, not declared.** ``__init_subclass__`` copies it from
    #: ``MODEL.haadf_rot90_k``; writing it in a subclass body raises. The
    #: default here only covers the base class, which has no MODEL.
    HAADF_ROT90_K: int = 0

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Derive ``HAADF_ROT90_K`` from the model registry, and refuse a copy.

        The rotation is a per-model measurement, and it used to live in two
        places: ``ModelSpec.haadf_rot90_k``, which nothing read, and a class
        constant on every client, which is what ``acquire_haadf`` actually
        used. Recording an on-scope measurement in the registry — the obvious
        place, and where every other per-model fact lives — therefore did
        nothing at all.

        Rather than pick one and hope, the wrong home is now a loud import-time
        error. A silent 90-degree error in beam placement is not something a
        later reader could detect from the data.
        """
        super().__init_subclass__(**kwargs)
        if "HAADF_ROT90_K" in cls.__dict__:
            raise TypeError(
                f"{cls.__name__} sets HAADF_ROT90_K in its class body. It is "
                "derived from the model registry — set haadf_rot90_k on the "
                "ModelSpec in models.py instead, so there is one place to "
                "write an on-scope measurement."
            )
        if cls.MODEL is not None:
            cls.HAADF_ROT90_K = int(cls.MODEL.haadf_rot90_k)

    def __init__(self, transport: Transport, *, verify_gun: bool = True):
        self._transport = transport
        self._gun_type: int | None = None
        #: True when the server is running on PyJEM's offline stubs. Recorded
        #: rather than inferred, so anything downstream can tell a rehearsal
        #: from a session on the instrument.
        self.offline = False
        if verify_gun:
            self.verify_model()

    # --- transport ------------------------------------------------------

    def has_capability(self, name: str) -> bool | None:
        """See :func:`nimbus.microscopes.capabilities.has_capability`."""
        return has_capability(self, name)

    def require_capability(self, name: str, what_for: str) -> None:
        """See :func:`nimbus.microscopes.capabilities.require_capability`."""
        require_capability(self, name, what_for)

    def _refuse_unsettable(self, dispersion_index, spot_size) -> None:
        """Refuse an EDS setting this server does not apply.

        The JEOL server accepts ``dispersion_index`` and ``spot_size`` and
        never references either — they are sent, dropped, and the acquisition
        proceeds on whatever FEMTUS was left configured with. An operator who
        changed one would see no error and no effect, which is the failure
        this whole path has spent a session removing.

        Refused rather than warned, because an unattended run cannot read a
        warning and a spectrum taken at the wrong dispersion is not
        distinguishable afterwards from one taken at the right one.

        **This says nimbus does not set them, not that the instrument cannot.**
        Whether PyJEM exposes a setter has not been established; until it has,
        the honest instruction is to set them in FEMTUS.
        """
        for name, value, default in (
            ("dispersion_index", dispersion_index, self.DEFAULT_DISPERSION_INDEX),
            ("spot_size", spot_size, self.DEFAULT_STEM_SPOT_SIZE),
        ):
            if value is not None and int(value) != int(default):
                raise ValueError(
                    f"{name}={value!r} cannot be applied on this instrument: "
                    f"the JEOL server accepts it and never sends it, so the "
                    f"acquisition would run at whatever FEMTUS is configured "
                    f"with ({name} {default}) while the archive claimed "
                    f"{value}. Set it in FEMTUS instead, or pass "
                    f"{name}={default} to accept the configured value."
                )

    def acquire_eds_map(
        self,
        scan_shape: tuple[int, int],
        eds_dwell: float,
        haadf_dwell: float,
        haadf_shape: tuple[int, int],
        offset: tuple[float, float] = (0.0, 0.0),
        dispersion_index: int | None = None,
        spot_size: int | None = None,
        collection_mode: str = "Sweep",
        sweep_count: int = 1,
        dwell_time_raw: int | None = None,
        dwell_per_pixel: float | None = None,
        settings_mode: str | None = None,
        timeout_s: float | None = None,
        region: tuple[int, int, int, int] | None = None,
    ) -> EDSMap:
        """A spectrum image rastered by the external scan controller.

        The alternative to point-by-point mapping, which on this instrument
        costs roughly 0.45 s per sweep and needs many sweeps for usable counts
        — over five hours for a 32x32. Here FEMTUS is handed a rectangle and
        rasters the grid itself.

        ``offset`` is accepted for the ``EDSMapper`` protocol and **ignored**:
        the region is expressed in the controller's own survey pixels, and the
        survey is acquired as part of this call, so there is nothing for a
        field offset to be relative to. Silently honouring it against the TEM
        raster's coordinates would place the map somewhere else entirely.

        ``beam_positions_m`` comes back **empty**. The controller's pixel
        calibration is its own and the map's positions are its grid, not
        metres; fabricating metre coordinates from the TEM raster's scale would
        register the map to the wrong field.

        ``region`` is ``(left, top, width, height)`` in the **raw** MDP
        survey's pixels — before ``HAADF_ROT90_K`` is applied — because that is
        the space FEMTUS addresses. The returned ``region_px`` is rotated to
        match the survey the caller receives, so a caller that wants to check
        what was honoured must rotate its request the same way rather than
        compare the two directly. ``None`` leaves the server to centre the grid.
        Its size must equal ``scan_shape``: FEMTUS collects one spectrum per
        region pixel, so the region is not a crop of the grid, it *is* the grid.

        ``dwell_per_pixel`` is **seconds**, converted on the server. It is the
        operator's number and it bypasses the budget-to-sweeps conversion, so
        ``sweep_count`` passes over the grid at exactly that dwell.
        ``eds_dwell`` is then only the resulting total, recorded rather than
        obeyed. ``dwell_time_raw`` remains the verbatim escape hatch for
        settling what FEMTUS counts DwellTime in.
        """
        self._refuse_unsettable(dispersion_index, spot_size)
        self.require_capability("eds", "EDS mapping")
        self.require_capability("eds_inserted", "EDS mapping")
        self.require_capability("external_scan_controller", "EDS mapping")

        data = self._call(
            "acquire_eds_map",
            scan_shape=(int(scan_shape[0]), int(scan_shape[1])),
            eds_dwell_s=eds_dwell,
            haadf_dwell_us=s_to_us(haadf_dwell),
            haadf_shape=(int(haadf_shape[0]), int(haadf_shape[1])),
            collection_mode=collection_mode,
            sweep_count=sweep_count,
            dwell_time_raw=dwell_time_raw,
            dwell_per_pixel_s=dwell_per_pixel,
            settings_mode=settings_mode,
            timeout_s=timeout_s,
            # FEMTUS's own vocabulary is assembled here rather than in the
            # shared layer: nimbus speaks (left, top, width, height), and the
            # dict with its "Shape" and "Points" members belongs to the vendor
            # boundary this class is.
            region=(
                None if region is None
                else {
                    "Left": int(region[0]),
                    "Top": int(region[1]),
                    "Width": int(region[2]),
                    "Height": int(region[3]),
                    "Points": None,
                    "Shape": "Rectangle",
                }
            ),
        )
        if data is None:
            raise RuntimeError(
                "the EDS map returned no data — check the server console."
            )

        # Tolerate a server that predates the region: an instrument PC is
        # updated by hand and by a different person, so the two halves are
        # routinely out of step. Missing means unknown, not zero.
        region_px = None
        if len(data) >= 7:
            cube, dispersion_ev, offset_ev, survey, survey_pixel_size, ending, \
                region_px = data[:7]
        else:
            cube, dispersion_ev, offset_ev, survey, survey_pixel_size, ending = data
            warnings.warn(
                "this server does not report the map's region, so the result "
                "cannot say where in the survey it was taken. Update the "
                "instrument PC's server.py.",
                RuntimeWarning,
                stacklevel=2,
            )
        if ending == "stopped":
            warnings.warn(
                "the EDS map did not end on its own and was stopped after its "
                "budget elapsed; the cube is what had been collected by then",
                RuntimeWarning,
                stacklevel=2,
            )

        rows, cols = int(scan_shape[0]), int(scan_shape[1])
        return EDSMap(
            cube=np.asarray(cube),
            dispersion_ev=dispersion_ev if dispersion_ev is not None else 0.0,
            offset_ev=offset_ev if offset_ev is not None else 0.0,
            haadf=HAADFFrame(
                image=np.rot90(survey, k=self.HAADF_ROT90_K),
                pixel_size_m=survey_pixel_size,
                unit="m",
                rot90_k=self.HAADF_ROT90_K,
            ),
            # np.full, not np.empty * np.nan: the latter READS UNINITIALISED
            # MEMORY, and if those bytes happen to form a signalling NaN the
            # multiply emits 'invalid value encountered in multiply'. It did,
            # nondeterministically, in the middle of a demonstration run.
            beam_positions_m=np.full((rows, cols, 2), np.nan, dtype=float),
            scan_shape=(rows, cols),
            # Rotated to match the survey the caller receives. The raw region
            # is in the unrotated survey's pixels, and drawing that box on the
            # rotated image would land somewhere else while looking entirely
            # plausible.
            region_px=(
                rotate_region_px(
                    region_px, np.asarray(survey).shape, self.HAADF_ROT90_K
                )
                if region_px is not None
                else None
            ),
        )

    def acquire_haadf_mdp(
        self, dwell: float, shape: tuple[int, int] = (512, 512)
    ) -> HAADFFrame:
        """A HAADF rastered by the external scan controller, not TEM Center.

        Same interface as ``acquire_haadf``, different scan generator. Worth
        having separately rather than behind a flag on one method: they are
        genuinely different acquisitions with their own detector, gain, imaging
        area and pixel calibration, and a caller that does not know which it
        got cannot interpret the result.
        """
        self.require_capability(
            "external_scan_controller", "an MDP-rastered HAADF"
        )
        data = self._call(
            "acquire_haadf_mdp",
            dwell_us=s_to_us(dwell),
            shape=(int(shape[0]), int(shape[1])),
        )
        if data is None:
            raise RuntimeError(
                "the MDP raster returned no data — check the server console."
            )
        image, pixel_size_m = data
        return HAADFFrame(
            image=np.rot90(image, k=self.HAADF_ROT90_K),
            pixel_size_m=pixel_size_m,
            unit="m",
            rot90_k=self.HAADF_ROT90_K,
        )

    def acquire_signal_at(
        self,
        positions: list[tuple[float, float]],
        dwell: float = 3e-5,
        samples_per_point: int = 8,
    ) -> list[float]:
        """Detector signal at each position, given as a fraction of the field.

        ``positions`` are ``(x, y)`` in ``[-1, 1]``. The MDP visits exactly
        those points, in order, and returns one value each — so a reading and
        the position it came from line up by construction, with no image to
        register and no pixel calibration in between.

        This is what makes the beam↔image mapping testable with HAADF alone.
        An EDS-based check would test FEMTUS's ``Region`` space instead, which
        is a different coordinate system on a different controller.
        """
        self.require_capability(
            "external_scan_controller", "probing the detector at a position"
        )
        data = self._call(
            "acquire_signal_at",
            positions=[(float(x), float(y)) for x, y in positions],
            dwell_us=s_to_us(dwell),
            samples_per_point=int(samples_per_point),
        )
        if data is None:
            raise RuntimeError(
                "the instrument returned no signal values. Check the server "
                "console: the MDP scan may not have completed."
            )
        return [float(v) for v in data]

    def release_mdp(self) -> bool:
        """Give the scan back to TEM Center.

        The MDP scan controller and the TEM raster cannot both drive the beam.
        An acquisition that exits without releasing the MDP leaves the next
        TEM-side acquisition blocking forever on an instrument that looks
        healthy — so this exists as a recovery that does not need a server
        restart.

        Normal runs never need it: ``_mdp_session`` releases on every path.
        This is for the state that predates the fix, or a server killed
        mid-acquisition.
        """
        return bool(self._call("release_mdp"))

    def discover_currents(self) -> dict[str, Any]:
        """Which current-like readings PyJEM exposes on this instrument.

        Deliberately not a capability and not part of any snapshot: it answers
        a question *about* the instrument's API rather than reporting the
        instrument's state, and it exists only until ``probe_current`` can be
        read for real. Wiring it into the metadata path would make a diagnostic
        into a permanent field.
        """
        return self._call("discover_currents") or {}

    def _call(self, msg_type: str, **kwargs: Any) -> Any:
        """Send one instruction and return its data, raising on a server error.

        **The reply message used to be discarded.** The server catches every
        exception and answers ``{"reply_message": "error: ...", "reply_data":
        None}``; reading only the data turned any server-side failure into a
        ``None`` that surfaced as ``TypeError: cannot unpack non-iterable
        NoneType`` from whichever line happened to destructure it next. The
        message saying what actually went wrong was already on the wire and was
        thrown away.

        That is the same defect this file warns about elsewhere — an API that
        reports failure as data, and a caller that ignores it — committed by
        nimbus itself rather than by the vendor.
        """
        reply = self._transport.send({"type": msg_type, **kwargs})
        message = str(reply.get("reply_message") or "")
        if message.startswith("error"):
            raise RuntimeError(
                f"{msg_type} failed on the microscope server: "
                f"{message[len('error:'):].strip() or message}"
            )
        return reply.get("reply_data")

    # --- ownership --------------------------------------------------------

    def close(self) -> None:
        """Release the instrument and drop the connection.

        **Not optional in practice.** ``RunLock.require`` claims a free
        instrument implicitly on the first write, and the lease runs for five
        minutes. Nothing released it until 2026-08-19, so every acquisition
        locked the microscope for five minutes after it finished and a second
        run in the same session was refused as an interleaving attempt — by the
        same person, at the same machine, with a different process id.

        Best-effort by way of the transport, which releases before closing the
        socket. Safe to call twice, and safe on a transport that has no lock.
        """
        transport = getattr(self, "_transport", None)
        closer = getattr(transport, "close", None)
        if closer is not None:
            closer()

    def __enter__(self):
        return self

    def __exit__(self, *_exc_info) -> None:
        self.close()

    # --- identity -------------------------------------------------------

    def verify_model(self) -> dict[str, Any]:
        """Check the server's declared model and the instrument's gun agree.

        The model is declared on the server (``--model``) because PyJEM has no
        model getter; the gun is read from the instrument because it does have
        ``GUN3.GetGunTypeEx()``. Both are checked here, on connect, before any
        acquisition can inherit a wrong assumption.
        """
        spec = self.MODEL
        if spec is None:
            raise TypeError(
                f"{type(self).__name__} declares no MODEL; use a model "
                "subclass such as F200Microscope rather than the base class"
            )

        info = self._call("identify") or {}
        server_model = info.get("model")
        gun_type = info.get("gun_type")
        self.offline = bool(info.get("offline"))

        # What the instrument reports it actually has. Structural capability
        # checks cannot see this: the class defines acquire_eds whether or not
        # a spectrometer is fitted, which is how "EDS detector is not ready"
        # reached the middle of an acquisition instead of connect.
        declared = info.get("capabilities") or {}
        self.declared_capabilities = dict(declared.get("present") or {})
        self.undetermined_capabilities = dict(declared.get("undetermined") or {})

        # The model check applies whether or not an instrument is attached:
        # pointing an F200 client at a server started `--model arm200f` is a
        # real mistake either way, and it is the operator's declaration being
        # compared, not a stub's reading.
        if server_model is not None and server_model != spec.name:
            raise GunMismatchError(
                f"this client is {spec.name!r} but the server reports it is "
                f"attached to a {server_model!r}. Start the server with "
                f"--model {spec.name}, or connect with the matching client."
            )

        # The GUN check does not. An offline server's gun is a canned constant,
        # not a reading: PyJEM's stubs report gun 14 (ARM300F CFEG), which no
        # F200 accepts — so verifying against it refused every offline
        # connection and blocked the rehearsal that offline mode exists for.
        # Observed on the JEM-F200 deployment 2026-08-18, whose real gun reads 3.
        #
        # ``_gun_type`` is deliberately left None rather than set to the stub
        # value. It feeds NXem's required ``emitter_type``, and recording
        # "cold_field_emission" because a stub said so would put an unmeasured
        # claim into an archive — the same class of error as a default that
        # reads like a measurement.
        if self.offline:
            return info

        if gun_type is not None:
            self._gun_type = int(gun_type)
            if not spec.supports_gun(self._gun_type):
                raise GunMismatchError(
                    f"declared model {spec.name!r} does not expect gun type "
                    f"{self._gun_type} ({gun_name_for(self._gun_type)}). "
                    f"Expected one of {sorted(spec.expected_gun_types)}. "
                    "Either the wrong model was declared, or this instrument's "
                    "gun is not yet recorded in models.py — do not proceed "
                    "until which it is, is known."
                )
        return info

    @property
    def gun_type(self) -> int | None:
        """Gun index reported by the instrument, or ``None`` if not read."""
        return self._gun_type

    @property
    def emitter_type(self) -> str | None:
        """NXem ``electron_source/emitter_type``, straight from the gun read.

        A required NXem field, sourced from the instrument rather than from
        configuration — so it cannot drift out of step with the hardware.
        """
        return None if self._gun_type is None else emitter_type_for(self._gun_type)

    # --- stage ----------------------------------------------------------

    def get_stage_position(self) -> StagePosition:
        """Stage position in nimbus units: metres and radians.

        JEOL reports nanometres and degrees; the conversion is here.
        """
        data = self._call("get_stage_pos") or []
        x, y, z, tx, ty = (list(data) + [None] * 5)[:5]
        return StagePosition(
            x=nm_to_m(x) or 0.0,
            y=nm_to_m(y) or 0.0,
            z=nm_to_m(z) or 0.0,
            alpha=deg_to_rad(tx) or 0.0,
            beta=deg_to_rad(ty) or 0.0,
        )

    def move_stage_by(
        self,
        dx: float = 0.0,
        dy: float = 0.0,
        dz: float = 0.0,
        da: float = 0.0,
        db: float = 0.0,
        speed: float | None = None,
    ) -> StagePosition:
        """Relative stage move, metres and radians in, converted on the wire.

        JEOL stage setters are non-blocking and ``GetStatus()`` reports a
        per-axis 0=Rest / 1=Moving / 2=hardware-limiter code, so the server
        polls to completion and surfaces a limiter as an error. That failure
        mode has no TFS equivalent and must not be swallowed: a stage stopped
        against a limit mid-series silently invalidates every subsequent step.
        """
        data = self._call(
            "move_stage_delta",
            dX=m_to_nm(dx),
            dY=m_to_nm(dy),
            dZ=m_to_nm(dz),
            dA=rad_to_deg(da),
            dB=rad_to_deg(db),
            speed=speed,
        )
        x, y, z, tx, ty = (list(data or []) + [None] * 5)[:5]
        return StagePosition(
            x=nm_to_m(x) or 0.0,
            y=nm_to_m(y) or 0.0,
            z=nm_to_m(z) or 0.0,
            alpha=deg_to_rad(tx) or 0.0,
            beta=deg_to_rad(ty) or 0.0,
        )

    # --- imaging --------------------------------------------------------

    def acquire_haadf(
        self,
        dwell: float,
        shape: tuple[int, int],
        offset: tuple[float, float] = (0.0, 0.0),
        park_beam_at: tuple[float, float] | None = None,
    ) -> HAADFFrame:
        """Acquire a HAADF frame.

        ``dwell`` is seconds at the protocol and microseconds on the wire.
        ``park_beam_at`` is metres at the protocol and scan pixels on the
        wire — see the module docstring for why the conversion lives here.
        """
        kwargs: dict[str, Any] = {
            "dwell_us": s_to_us(dwell),
            "shape": shape,
            "offset": offset,
        }
        if park_beam_at is not None:
            # Sent in metres. The server resolves metres -> scan pixels because
            # only it knows the current imaging area and pixel calibration.
            # That is a coordinate transform needing instrument state, not a
            # unit conversion of a reported scalar, so it does not breach the
            # rule that the shim reports vendor units verbatim.
            kwargs["beam_m"] = tuple(float(v) for v in park_beam_at)

        data = self._call("acquire_haadf", **kwargs)
        image, pixel_size_m = data

        # Rotate the array, then say so. Doing only the second half is what
        # this code did until 2026-08-16: the frame was *labelled* rotated
        # while the pixels were untouched. Harmless only because the constant
        # was 0 everywhere — and the whole purpose of the on-scope orientation
        # measurement is to make it non-zero.
        #
        # It matters because ``geometry.pixel_to_beam_position_m`` *un-rotates*
        # a displayed pixel to reach server coordinates, so it trusts the
        # label. A label without the rotation parks the beam 90 or 180 degrees
        # away from the feature that was picked, in every experiment that
        # targets anything: particle_loop, point_eds, eds_map_scan.
        #
        # Same order as tfs/base.py::acquire_haadf, deliberately: two vendors
        # disagreeing about whether rot90_k means "applied" or "should be
        # applied" is the kind of difference that survives for years.
        if self.HAADF_ROT90_K:
            image = np.rot90(image, k=self.HAADF_ROT90_K)

        return HAADFFrame(
            image=image,
            pixel_size_m=float(pixel_size_m),
            unit="m",
            rot90_k=int(self.HAADF_ROT90_K),
        )

    def start_live_scan(
        self,
        dwell: float,
        shape: tuple[int, int],
        offset: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        self._call(
            "start_live_scan", dwell_us=s_to_us(dwell), shape=shape, offset=offset
        )

    def stop_live_scan(self) -> None:
        self._call("stop_live_scan")

    # --- state ----------------------------------------------------------

    def get_instrument_state(self) -> dict[str, object]:
        """Full scalar state in one round trip, in nimbus units.

        The server reads PyJEM in vendor units and reports them verbatim; the
        conversion to metres/radians/seconds happens here so the boundary stays
        in one file. Fields the instrument cannot supply arrive as ``None``
        with a reason, per the contract in ``metadata/fields.py``.
        """
        spec = self.MODEL
        state = empty_state()
        reply = self._call("get_instrument_state") or {}
        unavailable = dict(reply.pop("_unavailable", {}) or {})

        state.update({k: v for k, v in reply.items() if k in state})

        # Vendor units -> nimbus units.
        state["camera_length"] = nm_to_m(reply.get("camera_length_nm"))
        state["field_of_view"] = nm_to_m(reply.get("field_of_view_nm"))
        state["dwell_time"] = us_to_s(reply.get("dwell_time_us"))
        state["rotation"] = deg_to_rad(reply.get("rotation_deg"))
        # Emission, not probe. See the server for why these are different
        # quantities and why conflating them put a number six orders of
        # magnitude out into every archive written before 2026-08-19.
        if reply.get("emission_current_ua") is not None:
            state["emission_current"] = float(reply["emission_current_ua"]) * 1e-6

        # Probe current: the model's stated value, when it has one and the
        # instrument did not supply one.
        #
        # The instrument never does on JEOL — there is no accessor — so this is
        # an operator-supplied constant, and it is recorded **with its
        # conditions attached** rather than as a bare number. A reader must be
        # able to tell a stated value from a measurement, which is precisely
        # what the emission-current mistake did not allow.
        if state.get("probe_current") is None and spec is not None:
            stated = getattr(spec, "probe_current_a", None)
            if stated:
                state["probe_current"] = float(stated)
                unavailable.pop("probe_current", None)
                state["probe_current_provenance"] = getattr(
                    spec, "probe_current_conditions", "operator-supplied"
                )

        # Defocus, converted only where the model carries a calibration.
        #
        # PyJEM documents no unit for GetDefocus, so this stayed null with a
        # reason for months rather than write a raw instrument integer into a
        # field NXem types as NX_LENGTH. The F200's factor came from the
        # instrument itself (2026-08-19): GetDefocus -1162 against a displayed
        # -116.2 nm, so one raw unit is one angstrom.
        #
        # A model without a calibration still records the honest null. That is
        # the point of keeping the factor on the ModelSpec rather than as a
        # constant here — an ARM200F is not assumed to share the F200's scale
        # just because both are JEOL.
        raw_defocus = reply.get("defocus_raw")
        if raw_defocus is not None:
            factor = getattr(spec, "defocus_raw_to_m", None) if spec else None
            if factor:
                state["defocus"] = float(raw_defocus) * float(factor)
            else:
                unavailable["defocus"] = (
                    "GetDefocus returned %r and no defocus_raw_to_m is "
                    "calibrated for model %r; NXem defocus is NX_LENGTH and a "
                    "raw instrument integer must not be written into it"
                    % (raw_defocus, getattr(spec, "name", "unknown"))
                )

        if unavailable:
            state["_unavailable"] = unavailable
        return state

    def get_defocus(self) -> float:
        """Defocus in metres, where the model carries a calibration.

        ``EOS3.GetDefocus()`` returns an integer whose unit PyJEM documents
        nowhere. For a long time this refused rather than invent a conversion,
        because ``FocusControl`` is typed in metres and a plausible wrong
        length in every archive is worse than an explicit absence.

        The F200's factor now comes from the instrument itself: GetDefocus read
        -1162 while TEM Center displayed -116.2 nm, so one raw unit is one
        angstrom. Models without that calibration still refuse — the factor
        lives on the ``ModelSpec`` precisely so an ARM200F is not assumed to
        share it.
        """
        spec = self.MODEL
        factor = getattr(spec, "defocus_raw_to_m", None) if spec else None
        if not factor:
            raise NotImplementedError(
                "JEOL defocus is an uncalibrated instrument integer, not "
                "metres, for model %r. Establish the unit on the instrument "
                "and set defocus_raw_to_m on its ModelSpec; the raw value is "
                "in get_instrument_state()." % (getattr(spec, "name", "unknown"),)
            )

        raw = self._call("get_instrument_state") or {}
        value = raw.get("defocus_raw")
        if value is None:
            raise NotImplementedError(
                "the instrument did not report a defocus value to convert"
            )
        return float(value) * float(factor)

    def acquire_eds(
        self,
        beam_position: tuple[float, float],
        dwell: float,
        dispersion_index: int | None = None,
        spot_size: int | None = None,
    ) -> EDSSpectrum:
        """Point EDS at ``beam_position``, as a fraction of the scan field.

        Satisfies ``EDSSpectrometer`` and returns only the spectrum. The MDP
        acquires a HAADF survey as part of the same sequence — FEMTUS positions
        within it — and `acquire_eds_with_survey` returns both. Use that where
        the image matters, which is anywhere the spectrum's position has to be
        defensible later.

        ``dispersion_ev`` and ``offset_ev`` are **real** as of 2026-08-26. This
        said PyJEM exposed no eV-per-channel anywhere, which was an absence of
        evidence written down as evidence of absence — the search had stopped at
        the acquisition API. The calibration is on the worksheet, at
        ``Clump.Information.MeasurementInformation.CalibrationCoefficients``:
        10 eV per channel on the F200, read per acquisition rather than assumed.
        Where an instrument genuinely reports none, these stay ``None`` and the
        writer falls back to channel numbers, because a fabricated dispersion
        would put a plausible, wrong energy axis on every spectrum that no
        downstream consumer could detect.
        """
        spectrum, _survey = self.acquire_eds_with_survey(
            beam_position, dwell, dispersion_index, spot_size
        )
        return spectrum

    def acquire_eds_with_survey(
        self,
        beam_position: tuple[float, float],
        dwell: float,
        dispersion_index: int | None = None,
        spot_size: int | None = None,
        survey_shape: tuple[int, int] = (512, 512),
        survey_dwell: float = 7e-6,
        collection_mode: str = "Sweep",
        sweep_count: int = 1,
        dwell_time_raw: int | None = None,
    ) -> tuple[EDSSpectrum, HAADFFrame]:
        """The spectrum and the survey it was positioned in.

        **``beam_position`` is a fraction of the scan field**, ``(x, y)`` in
        ``[-1, 1]`` — not metres. EDS is scanned by the MDP controller, whose
        field is addressed as a fraction; metres would need a pixel calibration
        that is still open on this instrument, and pixels would tie the caller
        to a survey size it does not choose.

        The survey is not optional and not a convenience: FEMTUS refuses to
        acquire without one, and it is the image the spectrum's position refers
        to. An archive holding the spectrum without it cannot say where the
        spectrum came from.

        **How long to collect for is the caller's decision.** ``collection_mode``
        is FEMTUS's own: "Sweep" repeats the region ``sweep_count`` times at
        ``dwell`` each, "Endless" runs until stopped. A point spectrum wants a
        total duration; a map wants a per-pixel dwell repeated across a field.
        No default is right for both, and choosing one here silently is how a
        map ends up with a point's timing.

        ``dwell_time_raw`` sends FEMTUS's ``DwellTime`` verbatim, bypassing the
        conversion from seconds. The unit is contested — the vendor page says
        microseconds, the operator says milliseconds, and ``get_settings``
        cannot settle it because it reports the UI's conditions rather than what
        was sent. This exists so the question can be answered in one run on the
        instrument instead of a code change per attempt.
        """
        # Asked before the beam is taken. FEMTUS refuses a start with "EDS
        # detector is not ready" only after a survey has been rastered.
        self._refuse_unsettable(dispersion_index, spot_size)
        self.require_capability("eds", "point EDS")
        self.require_capability("eds_inserted", "point EDS")
        self.require_capability("external_scan_controller", "point EDS")

        data = self._call(
            "acquire_eds",
            beam_fraction=tuple(float(v) for v in beam_position),
            dwell_s=dwell,
            dispersion_index=(
                self.DEFAULT_DISPERSION_INDEX
                if dispersion_index is None
                else dispersion_index
            ),
            spot_size=(
                self.DEFAULT_STEM_SPOT_SIZE if spot_size is None else spot_size
            ),
            survey_shape=tuple(int(v) for v in survey_shape),
            survey_dwell_us=s_to_us(survey_dwell),
            collection_mode=collection_mode,
            sweep_count=sweep_count,
            dwell_time_raw=dwell_time_raw,
        )
        if data is None:
            raise RuntimeError(
                "JEOL point EDS returned no data — the acquisition failed on "
                "the instrument. Check the server console and confirm the EDS "
                "detector is inserted and enabled."
            )

        counts, dispersion_ev, offset_ev, survey, survey_pixel_size, ending = data
        if ending == "stopped":
            warnings.warn(
                "the EDS acquisition did not end on its own and was stopped "
                "after its dwell elapsed; the spectrum is what had been "
                "collected by then, not necessarily a full acquisition",
                RuntimeWarning,
                stacklevel=2,
            )
        # The MDP reports its own PixelsPerMeter, so the survey has a real
        # scale rather than a borrowed one. None when the server could not
        # establish it — an honest null, since a frame with an unknown scale is
        # still valid data and the writer omits the axis rather than inventing
        # one.
        frame = HAADFFrame(
            image=np.rot90(survey, k=self.HAADF_ROT90_K),
            pixel_size_m=survey_pixel_size,
            unit="m",
            rot90_k=self.HAADF_ROT90_K,
        )
        # The spectrum carries its own survey and the point within it. The
        # pixel comes from the fraction that was *sent*, so the record follows
        # the number the instrument was given rather than a second calculation
        # that could drift from it.
        spectrum = EDSSpectrum(
            counts=counts,
            dispersion_ev=dispersion_ev if dispersion_ev is not None else 0.0,
            offset_ev=offset_ev if offset_ev is not None else 0.0,
            haadf=frame,
            # ``beam_position`` is the MDP's fraction of the scan field, not
            # metres — see the module docstring. The name is the protocol's.
            beam_fraction=(float(beam_position[0]), float(beam_position[1])),
            point_px=normalised_to_pixel(
                beam_position, frame.image.shape, self.HAADF_ROT90_K
            ),
        )
        return spectrum, frame

    def get_screen_position(self) -> ScreenPosition:
        index = self._call("get_screen_position")
        if index is None:
            return ScreenPosition.UNKNOWN
        return self.SCREEN_POSITIONS.get(int(index), ScreenPosition.UNKNOWN)

    # --- detector mechanics ---------------------------------------------
    #
    # Pass-through: nothing to convert, and no policy. The server does the
    # moving and the logging; the workflow decides when. Deliberately not
    # called from ``acquire_haadf`` or ``acquire_ed`` — sequencing modalities
    # is a workflow concern, and burying a physical motion inside an acquire
    # call is how it stops being visible.

    def get_beam_blanked(self) -> bool:
        """Whether the beam is currently blanked."""
        return bool(self._call("get_beam_blanked"))

    def set_beam_blanked(self, blanked: bool) -> bool:
        """Blank or unblank; returns the state read back afterwards.

        Rarely needed directly — ``acquire_haadf`` already unblanks only if
        blanked and restores what it found, on the server where the scan runs.
        This exists so a workflow can hold the beam blanked across a sequence
        of steps rather than cycling it per acquisition.
        """
        return bool(self._call("set_beam_blanked", blanked=bool(blanked)))

    def get_detector_inserted(self) -> bool:
        """Whether the HAADF is in the beam path."""
        return bool(self._call("get_detector_inserted"))

    def insert_detector(self) -> bool:
        """Insert the HAADF. Returns the state afterwards, not the request status."""
        return bool(self._call("insert_detector"))

    def retract_detector(self) -> bool:
        """Retract the HAADF, which the camera requires before diffraction."""
        return bool(self._call("retract_detector"))
