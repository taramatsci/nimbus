"""JEOL client: capability-bound, model-aware, units converted at the boundary.

Sibling to ``microscopes/tfs/base.py`` and deliberately the same shape — a
transport-based client whose subclasses override class constants only. Nothing
above this package learns that JEOL exists; procedures and experiments keep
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
import time
import contextlib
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
    DiffractionFrame,
    EDSMap,
    EDSSpectrum,
    HAADFFrame,
    HeldBeamPattern,
    ScreenPosition,
    StagePosition,
    TEMCameraFrame,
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


#: Server read name (vendor unit) -> the state field it becomes.
_RAW_STATE_KEYS = {
    "camera_length_nm": "camera_length",
    "field_of_view_nm": "field_of_view",
    "dwell_time_us": "dwell_time",
    "rotation_deg": "rotation",
    "emission_current_ua": "emission_current",
    "defocus_raw": "defocus",
    "probe_mode_raw": "probe_mode",
}


def _interpret_probe_mode(state: dict, reply: dict, unavailable: dict) -> None:
    """Fill ``probe_mode`` only where the reading has an established meaning.

    The server sends ``GetProbeMode()`` verbatim as ``probe_mode_raw``. In TEM
    its name is the illumination (TEM / EDS / NBD / CBD) and is archived. In
    STEM it is not: on the F200 it read ``[0, 'TEM']`` while
    ``GetTemStemMode`` said STEM (2026-08-11), and nothing has established
    whether it describes STEM illumination. So it is recorded as unavailable,
    **with the raw reading in the reason** -- the evidence is kept, labelled,
    and a reader cannot mistake it for a measured value.
    """
    if "probe_mode" in unavailable:
        return  # the read itself failed; that reason stands
    raw = reply.get("probe_mode_raw")
    if raw is None:
        if "probe_mode_raw" not in reply:
            unavailable["probe_mode"] = (
                "the instrument server predates probe-mode reporting; re-stage it"
            )
        return
    name = str(raw[1]) if isinstance(raw, (list, tuple)) and len(raw) > 1 else None
    mode = state.get("imaging_mode")
    if mode == "TEM" and name:
        state["probe_mode"] = name
    elif mode == "STEM":
        unavailable["probe_mode"] = (
            "GetProbeMode() read %r in STEM, where its meaning is unestablished "
            "(it read [0, 'TEM'] in STEM on the F200, 2026-08-11); not archived "
            "as a value" % (raw,)
        )
    else:
        unavailable["probe_mode"] = (
            "GetProbeMode() read %r but the imaging mode is unknown, so it "
            "cannot be interpreted" % (raw,)
        )


def _interpret_spot_size(state: dict, reply: dict, unavailable: dict) -> None:
    """``probe`` (the spot-size index) only where it governs the illumination.

    The spot size picks CL1 and CL2 from the preset table. While either is
    under FLC its value is whatever was typed, not the table's, and pressing
    probe size leaves the FLC values in place (F200, 2026-11-16). The index
    is then a panel setting that describes nothing about the beam, so it is
    recorded as unavailable **with the index and the lens values quoted** --
    kept as evidence, never mistakable for a measured value.

    The server's ``condenser_flc_raw`` is ``{"CL1": [state, value], ...}``.
    Absent (an older server) or unreadable: ``probe`` stands as read.
    """
    unavailable.pop("condenser_flc_raw", None)
    raw = reply.get("condenser_flc_raw")
    if not isinstance(raw, dict) or state.get("probe") is None:
        return
    under = {
        lens: int(info[1]) for lens, info in raw.items()
        if isinstance(info, (list, tuple)) and len(info) >= 2 and int(info[0])
    }
    if not under:
        return
    index = state["probe"]
    state["probe"] = None
    unavailable["probe"] = (
        "spot size index %r does not govern the illumination: %s under FLC "
        "(%s); the condenser lens values describe the probe, not the index"
        % (index, "/".join(sorted(under)),
           ", ".join("%s %#06x" % (k, v) for k, v in sorted(under.items())))
    )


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


#: How nimbus's JEOL server words a refusal under a watchdog stop
#: (``servers/jeol/server.py`` ``serve_one``, and ``WatchdogStop`` raised inside
#: a long handler). Our own reply format, so matching it is not branching on
#: vendor error text.
_SERVER_STOP_PREFIX = "error: WatchdogStop:"


class GunMismatchError(RuntimeError):
    """The declared model and the instrument's reported gun disagree.

    Raised on connect rather than warned about. A session that believes it is
    on a different instrument writes subtly wrong metadata into every archive
    it produces, and no downstream consumer can detect that afterwards — the
    numbers are all plausible. One restart is the cheaper failure.
    """


#: ``JEOLMicroscopeBase._hold_cm`` when no MDP hold is open.
_NOT_HELD = object()


def _vendor_reported(pixel_size_m: float | None) -> str | None:
    """``HAADFFrame.pixel_size_source`` for a scale the server computed.

    ``1 / (PixelsPerMeter x magnification)``: the instrument's own scale, which
    FEMTUS agrees with to every digit, and which nothing has checked against a
    specimen. On the F200 it is 8-10 % off in normal STEM and ignores CM in
    quasi-parallel mode (2026-12-11). ``None`` where there is no scale.
    """
    return None if pixel_size_m is None else "vendor_reported"


class JEOLMicroscopeBase:
    """Base for all JEOL instruments. Subclasses override constants only.

    Behaviour is shared; what differs between a JEM-F200 and an ARM200F is
    declared in ``models.py`` and referenced here through ``MODEL``.
    """

    #: Which declared model this class is. Subclasses set it.
    MODEL: ModelSpec | None = None

    #: The CM read when the current MDP hold opened, for the ED calibration
    #: lookup of every pattern inside it; ``_NOT_HELD`` outside a hold.
    _hold_cm: Any = _NOT_HELD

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
    #: Declared so ``spot_size`` can be refused rather than silently dropped —
    #: same reason as ``DEFAULT_STEM_SPOT_SIZE``. The JEOL server does not set
    #: a spot size for diffraction any more than it does for EDS.
    DEFAULT_ED_SPOT_SIZE: int = 3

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
                pixel_size_source=_vendor_reported(survey_pixel_size),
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
            pixel_size_source=_vendor_reported(pixel_size_m),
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

    def discover_vacuum(self) -> dict[str, Any]:
        """Which vacuum / valve readings PyJEM exposes (``VACUUM3``, ``GUN3``, ...).

        For the watchdog (2026-12-01): a getter confirmed here is declared on
        the server with ``--watch-read Object.GetName`` and sampled from then on.
        """
        return self._call("discover_vacuum") or {}

    #: Seconds the client waits for any reply before raising
    #: ``ServerReplyTimeout``; ``NIMBUS_REPLY_TIMEOUT_S`` overrides it, 0 = no
    #: bound. Ten minutes: far past the slowest single call seen on the F200
    #: (a 2048x2048 survey at 100 us is ~7 min), and far short of "for ever",
    #: which is what a dead server cost before 2026-11-30.
    REPLY_TIMEOUT_S: float = 600.0

    #: Instructions whose length the server bounds itself from the request
    #: (an EDS map's sweeps x pixels): no client deadline unless the caller
    #: passes ``timeout_s``, which is then added to the default.
    _SELF_BOUNDED = frozenset({"acquire_eds_map"})

    def reply_deadline_s(self, msg_type: str, kwargs: dict[str, Any]) -> float | None:
        """How long to wait for this instruction's reply; None = no bound.

        The default plus every duration the request carries (keys ending in
        ``_s``: a dwell, an exposure, a server-side timeout), so a call asked to
        take longer is given longer.
        """
        import os

        override = getattr(self, "reply_timeout_override_s", None)
        if override is not None:
            # ``runs.safe_state.bounded_replies``: the failure path's blank.
            return float(override) if override > 0 else None
        raw = os.environ.get("NIMBUS_REPLY_TIMEOUT_S")
        base = float(raw) if raw not in (None, "") else float(self.REPLY_TIMEOUT_S)
        if base <= 0:
            return None
        if msg_type in self._SELF_BOUNDED and kwargs.get("timeout_s") is None:
            return None
        extra = 0.0
        for key, value in kwargs.items():
            if key.endswith("_s") and isinstance(value, (int, float)) \
                    and not isinstance(value, bool) and math.isfinite(value) and value > 0:
                extra += float(value)
        return base + extra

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
        # A server that does not handle this instruction is older than this
        # client: refused here, before anything reaches the instrument.
        build = getattr(self, "server_build", None)
        if build is not None:
            build.require(msg_type)
        wire = getattr(self, "wire", None)
        if wire is not None:
            wire.check_request(msg_type, kwargs)
        message = {"type": msg_type, **kwargs}
        if getattr(self._transport, "supports_reply_timeout", False):
            reply = self._transport.send(
                message, timeout_s=self.reply_deadline_s(msg_type, kwargs))
        else:
            reply = self._transport.send(message)
        message = str(reply.get("reply_message") or "")
        if message.startswith(_SERVER_STOP_PREFIX):
            # nimbus's own server refusing under a watchdog stop (its own reply
            # format, not vendor text): a stop, not a crash.
            from ...runs.errors import ServerStopped

            raise ServerStopped(
                f"the microscope server is stopped: "
                f"{message[len(_SERVER_STOP_PREFIX):].strip()}"
            )
        if message.startswith("error"):
            raise RuntimeError(
                f"{msg_type} failed on the microscope server: "
                f"{message[len('error:'):].strip() or message}"
            )
        data = reply.get("reply_data")
        if wire is not None:
            wire.check_reply(msg_type, data)
        return data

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
        # Which build the server is, before anything else is believed about it.
        from ..server_build import read_server_build, warn_if_stale

        self.server_build = read_server_build(info)
        warn_if_stale(self.server_build)
        # The message shapes (H-4): checked from here on when the server
        # declares a compatible wire version; a major mismatch refuses.
        from ...wire import WireContract

        self.wire = WireContract(info.get("wire"), vendor="jeol")
        self.wire.check_connect()
        self.wire.check_reply("identify", info)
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
            pixel_size_source="vendor_reported",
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

        # The server keys a failed read by the name it read under, which for
        # these carries a vendor unit. The archive looks reasons up by field
        # name, so without this every failure of these reads was archived as
        # "no reason reported" -- the reason was collected and then lost.
        for raw_key, field in _RAW_STATE_KEYS.items():
            if raw_key in unavailable:
                unavailable.setdefault(field, unavailable.pop(raw_key))

        _interpret_probe_mode(state, reply, unavailable)
        _interpret_spot_size(state, reply, unavailable)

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
            pixel_size_source=_vendor_reported(survey_pixel_size),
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

    # --- diffraction ----------------------------------------------------

    def acquire_ed(
        self,
        exposure: float,
        image_size: int | None = None,
        binning: int | None = None,
        spot_size: int | None = None,
        camera_name: str | None = None,
    ) -> DiffractionFrame:
        """One diffraction pattern. Satisfies ``Diffractor``.

        **The reciprocal calibration comes back ``None`` on this instrument,
        and that is deliberate.** TFS reads one from TIA; JEOL exposes no
        equivalent accessor. The arithmetic that would fill the gap —
        ``sensor_pitch / (camera_length * wavelength)`` — rests on a *nominal*
        camera length, and an axis derived from it would be present, correctly
        typed, plausible and wrong. The inputs are archived instead, so a
        calibration measured against a standard later applies to patterns taken
        today. See ``microscopes.types.DiffractionFrame``.

        **The HAADF must be out of the beam, and this does not move it.**
        Refused rather than retracted: a physical motion buried inside an
        acquire call stops being visible, and on a bottom-mounted camera the
        consequence of getting the sequence wrong is hardware. Same rule the
        detector-mechanics pass-throughs below state.
        """
        self._refuse_unsettable_ed(spot_size)

        self._refuse_camera_behind_haadf()

        data = self._call(
            "acquire_ed",
            exposure_s=float(exposure),
            image_size=None if image_size is None else int(image_size),
            binning=None if binning is None else int(binning),
            camera_name=camera_name,
        )
        return self._diffraction_frame(data)

    def acquire_ed_at(
        self,
        position: tuple[float, float],
        exposure: float,
        image_size: int | None = None,
        binning: int | None = None,
        camera_name: str | None = None,
        dwell: float = 3e-5,
        samples: int = 8,
    ) -> HeldBeamPattern:
        """One pattern with the beam held at ``position`` by the MDP.

        ``position`` is ``(x, y)`` in normalised ``[-1, 1]`` -- an MDP survey
        pixel through ``pixel_to_normalised``. The server places the beam with
        a one-point lookup table and takes the camera frame inside the same MDP
        session, so the controller that put the beam there still holds it
        during the exposure. The 4D-STEM route on the F200 (2026-11-16).

        Refused while the HAADF is in, like ``acquire_ed``; nothing is moved.
        """
        self.require_capability("external_scan_controller", "a pattern at a LUT position")
        self.require_capability("ed_camera", "a pattern at a LUT position")
        self._refuse_camera_behind_haadf()
        x, y = float(position[0]), float(position[1])
        t_call = time.monotonic()
        data = self._call(
            "acquire_ed_at",
            x=x,
            y=y,
            exposure_s=float(exposure),
            image_size=None if image_size is None else int(image_size),
            binning=None if binning is None else int(binning),
            camera_name=camera_name,
            dwell_us=s_to_us(dwell),
            samples=int(samples),
        )
        call_s = time.monotonic() - t_call
        if not data:
            raise RuntimeError("the held-beam pattern returned no data -- check the server console.")
        t_decode = time.monotonic()
        frame = self._diffraction_frame(data)
        beam = dict(data.get("beam") or {})
        # Per-call timing (2026-11-27): the round trip as this client saw it,
        # and its own decode. Round trip minus the server's ``handler_s`` is
        # serialising, the network and deserialising.
        beam["client_call_s"] = float(call_s)
        beam["client_decode_s"] = float(time.monotonic() - t_decode)
        return HeldBeamPattern(frame=frame, beam=beam)

    def mdp_hold_begin(self, lease_s: float | None = None, *,
                       point_settle_s: float | None = None, setup_once: bool = False,
                       cache_reads: bool = False, camera_live: bool = False,
                       discard_frames: int = 1, lut_offset_stepping: bool = False,
                       camera_cache: bool = False,
                       snapshot_camera: str = "detectorext") -> dict:
        """Open one MDP session on the server for the points that follow.

        ``point_settle_s`` (the wait after ``livestart`` at each held point,
        0.5 s when None) and ``setup_once`` (MDP dwell and scan mode set on the
        first point only) are the 2026-11-26 speed-ups. A server older than
        them ignores the fields; its reply then lacks ``setup_once`` and this
        warns, so a run never claims options that were not applied.

        ``cache_reads`` (camera handle, camera length, HT and illumination read
        once per hold, refreshed every few points) and ``camera_live`` (the
        camera started once per hold; ``discard_frames`` thrown away at each
        point before the one kept) are the 2026-11-29 options, off by default
        and checked the same way.

        ``lut_offset_stepping`` (2026-12-14, off by default, run on the F200
        2026-12-15): the point table is loaded once at the centre and each point
        is a ``set_LUT_offset``. The server refuses it, with a reason, when it
        cannot read the offset back; ``lut_offset_stepping`` in the reply is
        what it applied.

        ``camera_cache`` (2026-12-16, off by default; run on the F200 2026-12-17), with
        ``camera_live``: frames from SightX's live image cache instead of
        ``snapshot_rawdata()``. A server that cannot do it raises; see
        ``check_camera_cache`` to ask first.

        ``snapshot_camera`` (2026-12-22): the per-point camera when the camera is
        not live, ``"detectorext"`` (the server's default) or ``"sightx"`` (the
        same sensor through SightX's ``snapshot_rawdata()``, which stalls 5.2 s
        instead of 30 s). Sent only when it is not the default, so an older
        server is unaffected; one that ignores it echoes no ``snapshot_camera``,
        and ``reply["snapshot_camera"]`` is then None.
        """
        self.require_capability("external_scan_controller", "holding the MDP for a scan")
        fields: dict[str, Any] = {"lease_s": None if lease_s is None else float(lease_s)}
        if point_settle_s is not None:
            fields["point_settle_s"] = float(point_settle_s)
        if setup_once:
            fields["setup_once"] = True
        if cache_reads:
            fields["cache_reads"] = True
        if camera_live:
            fields["camera_live"] = True
            fields["discard_frames"] = int(discard_frames)
        if lut_offset_stepping:
            fields["lut_offset_stepping"] = True
        if camera_cache:
            fields["camera_cache"] = True
        if snapshot_camera != "detectorext":
            fields["snapshot_camera"] = str(snapshot_camera)
        # CM is read once here, before the MDP is held, and every pattern in
        # the hold is calibrated at it: one optics read per point would cost a
        # round of lens reads in a scan that runs at ~1 s per point, and
        # nothing changes CM during a held scan.
        self._hold_cm = self._read_cm()
        try:
            reply = dict(self._call("mdp_hold_begin", **fields) or {})
        except BaseException:
            self._hold_cm = _NOT_HELD
            raise
        if (point_settle_s is not None or setup_once) and "setup_once" not in reply:
            warnings.warn("this server ignored the held-point options (point settle, setup "
                          "once): it predates them, so every point keeps the 0.5 s settle and "
                          "sets dwell and scan mode. Re-stage it.", RuntimeWarning, stacklevel=2)
            reply.setdefault("point_settle_s", None)
            reply["setup_once"] = False
            reply["options_ignored"] = True
        if (cache_reads or camera_live) and "camera_live" not in reply:
            warnings.warn("this server ignored the cached-reads / live-camera options: it "
                          "predates them (2026-11-29), so every point opens the camera, "
                          "starts and stops it, and reads the reply values. Re-stage it.",
                          RuntimeWarning, stacklevel=2)
            reply.update(cache_reads=False, camera_live=False, discard_frames=0,
                         camera_options_ignored=True)
        if lut_offset_stepping and "lut_offset_stepping" not in reply:
            warnings.warn("this server ignored LUT offset stepping: it predates it "
                          "(2026-12-14), so every point loads its own table. Re-stage it.",
                          RuntimeWarning, stacklevel=2)
            reply.update(lut_offset_stepping=False,
                         lut_offset_refused="the server predates LUT offset stepping")
        elif lut_offset_stepping and not reply.get("lut_offset_stepping"):
            warnings.warn("the server refused LUT offset stepping "
                          f"({reply.get('lut_offset_refused')}); every point loads its own "
                          "table", RuntimeWarning, stacklevel=2)
        reply.setdefault("lut_offset_stepping", False)
        if camera_cache and not reply.get("camera_cache"):
            warnings.warn("this server ignored the SightX live cache: it predates it "
                          "(2026-12-16). Re-stage it.", RuntimeWarning, stacklevel=2)
        reply.setdefault("camera_cache", False)
        reply.setdefault("snapshot_camera", None)
        self.mdp_hold_reply = reply
        return reply

    def check_camera_cache(self) -> dict:
        """``{"available", "reason", "camera_name"}``: can SightX's live cache be used now?

        Nothing is started. A server older than the route (2026-12-16) is
        reported as unavailable, with that as the reason.
        """
        from ..server_build import StaleServerError

        try:
            return dict(self._call("check_camera_cache") or {"available": False,
                                                            "reason": "no answer",
                                                            "camera_name": None})
        except StaleServerError:
            return {"available": False, "camera_name": None,
                    "reason": "this server predates the SightX live cache; re-stage it"}

    def mdp_hold_end(self) -> dict:
        """Release the server's held MDP session (a no-op if none is open)."""
        self._hold_cm = _NOT_HELD
        return self._call("mdp_hold_end") or {}

    def _read_cm(self) -> int | None:
        """The CM lens's DAC value now, or ``None`` when it cannot be read.

        Through ``get_optics_state``, which every staged server answers, so the
        ED calibration key needs no server change. A failed read is ``None``,
        and a pattern with no CM gets no reciprocal axis.
        """
        try:
            lens = ((self.get_optics_state() or {}).get("lenses") or {}).get("CM")
            return None if lens is None else int(lens["value"])
        except Exception:  # noqa: BLE001 - a lost key costs an axis, never the pattern
            return None

    def _cm_for_calibration(self) -> int | None:
        """CM as read when the hold opened, or read now outside a hold."""
        held = self._hold_cm
        return self._read_cm() if held is _NOT_HELD else held

    @contextlib.contextmanager
    def held_mdp(self, lease_s: float | None = None, *,
                 point_settle_s: float | None = None, setup_once: bool = False,
                 cache_reads: bool = False, camera_live: bool = False,
                 discard_frames: int = 1, lut_offset_stepping: bool = False,
                 camera_cache: bool = False, snapshot_camera: str = "detectorext"):
        """Hold the MDP across a block of ``acquire_ed_at`` calls; always released.

        Yields True when held, False when the server predates the hold -- the
        points then run one MDP session each, as before, with a warning.
        The server releases the hold itself if this process dies (lease).
        What the server applied is in ``self.mdp_hold_reply``.
        """
        from ..server_build import StaleServerError

        self.mdp_hold_reply = None
        try:
            self.mdp_hold_begin(lease_s, point_settle_s=point_settle_s, setup_once=setup_once,
                                cache_reads=cache_reads, camera_live=camera_live,
                                discard_frames=discard_frames,
                                lut_offset_stepping=lut_offset_stepping,
                                **({"camera_cache": True} if camera_cache else {}),
                                **({"snapshot_camera": snapshot_camera}
                                   if snapshot_camera != "detectorext" else {}))
        except StaleServerError:
            warnings.warn("this server has no MDP hold (re-stage it): every point opens and "
                          "releases its own MDP session, ~2.4 s each", RuntimeWarning,
                          stacklevel=3)
            yield False
            return
        try:
            yield True
        finally:
            try:
                self.mdp_hold_end()
            except Exception as exc:  # noqa: BLE001 - the server's lease is the backstop
                warnings.warn(f"could not release the MDP hold ({type(exc).__name__}: {exc}); "
                              "the server releases it when its lease expires", RuntimeWarning,
                              stacklevel=3)

    def _diffraction_frame(self, data: dict) -> DiffractionFrame:
        """A server diffraction reply -> ``DiffractionFrame`` (shared by both routes)."""
        image = data["image"]
        camera = data.get("camera_name")
        raw_binning = data.get("binning")
        binning = tuple(int(v) for v in raw_binning) if raw_binning else None

        # The instrument reports no reciprocal calibration and this does not
        # derive one. FEMTUS draws a scalebar but does not persist the number:
        # measured 2026-09-02, its worksheet gives {Scale: 216663, Unit:
        # Nanometer} in both MAG and DIFF — the sensor's pixels-per-metre, real
        # space, identical in either mode. So the scale comes from the lab's own
        # measurement against a standard, or it stays absent.
        #
        # Resolved on the client rather than the server because the calibration
        # is site data: the file lives with the material list, on a machine
        # nimbus is installed on, and the instrument PC has neither.
        from ...metadata.ed_calibration import illumination_key, lookup

        # Part of the calibration key (2026-11-22): a scale measured under one
        # illumination is not known to hold under another. An older server
        # sends no imaging mode, which keys as "unknown" -- never as a guess.
        illumination = illumination_key(data.get("imaging_mode"), data.get("probe_mode_raw"))
        scale = data.get("pixel_to_inv_nm")
        source = data.get("calibration_source")
        cm = None
        if scale is None:
            # Part of the key since 2.2.1: CM moves the reciprocal scale by
            # 8.5 % at 80 mm between CM 0 and 0x8000 on the F200 (2026-12-11).
            cm = self._cm_for_calibration()
            shape = getattr(image, "shape", None)
            scale, source = lookup(
                camera,
                data.get("camera_length_m"),
                binning=binning,
                illumination=illumination,
                cm=cm,
                sensor_pitch_m=data.get("sensor_pitch_m"),
                image_shape=tuple(shape[:2]) if shape is not None else None,
            )

        return DiffractionFrame(
            image=image,
            pixel_to_inv_nm=scale,
            unit=None if scale is None else "1/nm",
            sensor_pitch_m=data.get("sensor_pitch_m"),
            camera_length_m=data.get("camera_length_m"),
            binning=binning,
            high_tension_v=data.get("high_tension_v"),
            # The read-back, never the request: this camera quantises exposure
            # to ~17.221 ms rungs, so asking for 200 ms yields 206.656 ms.
            exposure_s=data.get("exposure_s"),
            calibration_source=source,
            illumination=illumination,
            # The server resolves the name — it is per-installation and only
            # the instrument PC knows it — and it travels with the pattern so
            # the archive records which camera took it.
            camera_name=camera,
            cm_dac=cm,
        )

    def acquire_tem_image(
        self,
        exposure: float,
        image_size: int | None = None,
        binning: int | None = None,
    ) -> TEMCameraFrame:
        """Acquire one real-space image with the TEM camera.

        The server confirms TEM imaging mode before it activates the camera.
        Sensor pitch is retained as detector metadata, not promoted to a
        specimen-space pixel calibration.
        """
        self.require_capability("ed_camera", "TEM camera imaging")
        self._refuse_camera_behind_haadf()
        data = self._call(
            "acquire_tem_image",
            exposure_s=float(exposure),
            image_size=None if image_size is None else int(image_size),
            binning=None if binning is None else int(binning),
        )
        raw_binning = data.get("binning")
        return TEMCameraFrame(
            image=data["image"],
            sensor_pixel_size_m=data.get("sensor_pitch_m"),
            binning=tuple(int(v) for v in raw_binning) if raw_binning else None,
            exposure_s=data.get("exposure_s"),
            camera_name=data.get("camera_name"),
        )

    def _refuse_camera_behind_haadf(self) -> None:
        """Refuse a camera exposure if the HAADF is known to be inserted."""
        if has_capability(self, "detector_mechanics"):
            try:
                inserted = self.get_detector_inserted()
            except CapabilityUnavailableError:
                inserted = None
            if inserted:
                raise RuntimeError(
                    "the HAADF is inserted and the camera cannot see past it. "
                    "Retract it before camera acquisition — "
                    "`microscope.retract_detector()` — rather than having this "
                    "call move it."
                )

    # --- function mode ---------------------------------------------------
    #
    # The second of the two optics setters here, and admitted for the same
    # reason as the camera length below: a workflow that images a place and then
    # takes a diffraction pattern of it cannot ask an operator to turn a knob in
    # between. TEM/STEM switching is deliberately not exposed -- see
    # `select_function_mode`.

    def get_function_mode(self) -> dict:
        """The column's function mode: ``imaging_mode``, ``index``, ``name``.

        All three, because neither half of the mode stands alone: the index is
        interpreted differently in TEM and in STEM, and the vendor's names are
        not unique across them.
        """
        return self._call("get_function_mode") or {}

    def select_function_mode(self, name: str, settle_s: float = 0.0) -> dict:
        """Switch function mode by name — ``"MAG"``, ``"LowMAG"``, ``"DIFF"``.

        **A name, never an index.** ``SelectFunctionMode`` takes an integer
        whose meaning depends on whether the column is in TEM or STEM — 0 is
        MAG in TEM and *Align* in STEM, 4 is DIFF in TEM and uuDIFF in STEM —
        so the index is resolved on the server, against the imaging mode read
        at the moment of the call. A table living here would be right on one
        column and quietly wrong on the next. Case, spaces and hyphens do not
        matter; a name belonging to the other imaging mode is refused by saying
        so.

        **Confirmed by read-back, and raises if the mode did not take.**
        ``SelectFunctionMode`` returns nothing and PyJEM gives every EOS fault
        the same string, so the read-back is the only evidence there is — and a
        frame acquired in the wrong mode archives exactly like a correct one.

        ``settle_s`` — **seconds to wait after the lens moves, before the mode
        is read back. Deliberately un-tuned**, exactly as for the camera length.
        It confirms the mode, not that the optics have stopped moving: EOS3 has
        no readiness flag. LowMAG and MAG are formed by different lens systems,
        so that is the transition most likely to need a real wait. Recorded in
        the reply.

        Entering a diffraction mode with the HAADF inserted is refused rather
        than retracted — the camera cannot see past it, and when to move a
        detector is the workflow's decision, not this layer's. Switching between
        TEM and STEM is not exposed at all: it changes which lens system forms
        the image and which detectors mean anything, and nothing here has
        measured what that does to the camera-length table or the pixel-size
        calibration.

        **Not restored afterwards**, like the camera length and unlike spot
        size: a workflow that changes mode does so on purpose. ``previous`` in
        the reply is there for one that wants to put it back.
        """
        return self._call(
            "select_function_mode", name=str(name), settle_s=float(settle_s)
        ) or {}

    # --- condenser optics ---------------------------------------------------
    #
    # Primitives for the quasi-parallel alignment. The server range-checks and
    # proves each write by read-back; step limits and restoring the column are
    # ``alignments.optics_session.OpticsSession``'s job, so alignments go through
    # that rather than calling these directly.

    def get_beam_camera_settings(self) -> dict:
        """The screen camera's settings, without starting it (read-only)."""
        self.require_capability("beam_camera", "reading the screen camera")
        return self._call("get_beam_camera_settings") or {}

    def park_beam(self, position_m: tuple[float, float]) -> dict:
        """Move the parked beam within the last survey's field, without a raster.

        Metres from the field centre, like ``acquire_haadf(park_beam_at=...)``;
        the server converts to scan pixels against the last survey's shape.
        """
        return self._call("park_beam", beam_m=tuple(float(v) for v in position_m)) or {}

    def acquire_beam_image(self, exposure_s: float) -> dict:
        """One frame from the screen camera ('Flu Cam'), for the alignment.

        Refused while the server declares no screen camera (``--beam-camera``
        unset): the capability is False then, with the reason.
        """
        self.require_capability("beam_camera", "seeing the beam on the screen camera")
        return self._call("acquire_beam_image", exposure_s=float(exposure_s)) or {}

    def get_optics_state(self) -> dict:
        """Lenses (value + FLC state), alignment deflectors and mode, raw DAC."""
        return self._call("get_optics_state") or {}

    def set_deflector(self, name: str, x: int, y: int) -> dict:
        """Write ``BA1``, ``BA2``, ``CL_STIG`` or ``PLA``; returns before/after."""
        return self._call("set_deflector", name=str(name), x=int(x), y=int(y)) or {}

    def set_lens_flc(self, name: str, value: int) -> dict:
        """Set ``CL1``/``CL2``/``CL3``/``CM`` through FLC (puts it under free control)."""
        return self._call("set_lens_flc", name=str(name), value=int(value)) or {}

    def release_lens_flc(self, name: str) -> dict:
        """The FLC dialogue's Reset: the lens returns to its preset."""
        return self._call("release_lens_flc", name=str(name)) or {}

    # --- camera length ---------------------------------------------------
    #
    # The first optics SETTER in this client, and with `select_function_mode`
    # above still one of only two. Everything else on EOS3 is a getter,
    # deliberately: nimbus reads the column and refuses rather than driving it.
    # This is the exception, and it is one because a camera-length calibration
    # is an experiment whose independent variable IS the camera length -- there
    # is no way to do it by asking an operator to turn a knob between every
    # acquisition.
    #
    # `EOS3.SetSelector` is not on the JEOL exclusion list (`models.py`), which
    # covers high tension, gun and emission, apertures and `Detector3.SetScreen`.

    def discover_camera_lengths(self) -> dict:
        """Walk the selector and report every ``(index, value, unit)`` it offers.

        Returns the table **and** what the selector said at each end. The end of
        the range is only detectable as a step that raises without moving --
        PyJEM reports every EOS fault with the same string -- so a short table
        and a broken one look alike, and the caller needs the messages to tell
        them apart.

        **This drives the lens through every setting it has**, so it is a
        one-time measurement per instrument rather than something a script does
        each run. Store the result with ``nimbus camera-lengths discover``.

        Requires a diffraction mode: ``SetSelector`` changes the magnification
        in MAG, and the server refuses rather than stepping the wrong quantity.
        """
        reply = self._call("discover_camera_lengths") or {}
        return {
            "table": list(reply.get("table") or []),
            "notes": list(reply.get("selector_notes") or []),
            "started_at_index": reply.get("started_at_index"),
        }

    def set_camera_length_index(self, index: int, settle_s: float = 0.0) -> dict:
        """Select a camera length by selector index. Returns what was reached.

        ``settle_s`` is waited **before** the value is read back, so the number
        returned is the one an acquisition will see. Whether the lens needs it
        at all is unmeasured on this instrument, which is why it is a parameter
        with no default rather than a constant somebody would have to discover.

        **Not restored afterwards.** Spot size and dispersion are changed
        incidentally by an acquisition and handed back; the camera length here
        is the experiment's variable, and resetting it after each step would
        undo the sweep.
        """
        return self._call(
            "set_camera_length_index",
            index=int(index),
            settle_s=float(settle_s),
        ) or {}

    def set_camera_length_mm(self, millimetres: float,
                             settle_s: float = 0.0) -> dict:
        """Select a camera length by millimetres, via the measured table.

        The index comes from the site table, which is measured once per
        instrument — nothing on the API reports the mapping. A length the
        instrument does not offer is refused with the list of what it does,
        rather than rounded to a neighbour: they are discrete lens
        configurations and a substituted one would put the pattern at the wrong
        scale with nothing in the archive to say so.

        ``settle_s`` — **seconds to wait after the lens moves, before returning.
        Deliberately un-tuned.** How long a projector lens takes to settle is a
        property of the column and its supply, not of this package, so a
        constant chosen on one instrument would be a guess elsewhere that reads
        like a measurement. It is the caller's to set, and it is recorded in the
        reply so a pattern taken too soon is identifiable afterwards.

        The default of ``0.0`` means *no wait*, which is right for reading back
        a value and wrong for acquiring immediately after a change. If you are
        acquiring, pass one; two seconds is a reasonable place to start on the
        F200 and has not been shown to be necessary or sufficient.

        Verified on the JEM-F200, 2026-09-07: 16 camera lengths from 60 mm to
        2000 mm, index 0 to 15, with the value read back from the instrument
        rather than echoed from the request.
        """
        from ...metadata.camera_lengths import index_for_mm

        model = getattr(self.MODEL, "name", None)
        if not model:
            raise RuntimeError(
                "this client declares no model, so the camera-length table "
                "cannot be looked up. The table is per column."
            )
        return self.set_camera_length_index(
            index_for_mm(model, millimetres), settle_s=settle_s
        )

    def _refuse_unsettable_ed(self, spot_size) -> None:
        """Refuse an ED setting this server does not apply.

        The diffraction twin of ``_refuse_unsettable``, and refused for the
        same reason: accepted-and-dropped means the archive claims a spot size
        the acquisition did not use, and nothing downstream can tell.
        """
        if spot_size is not None and int(spot_size) != int(self.DEFAULT_ED_SPOT_SIZE):
            raise ValueError(
                f"spot_size={spot_size!r} cannot be applied on this instrument: "
                f"the JEOL server does not set a spot size for diffraction, so "
                f"the pattern would be taken at whatever the column is "
                f"configured with while the archive claimed {spot_size}. Set it "
                f"on the instrument, or pass "
                f"spot_size={self.DEFAULT_ED_SPOT_SIZE} to accept the "
                f"configured value."
            )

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

    def get_aperture(self, aperture: str) -> dict:
        """The hole a motorised aperture is on: ``{"aperture", "hole", "open"}``, 0 = open."""
        return dict(self._call("get_aperture", aperture=str(aperture)))

    def set_aperture_hole(self, aperture: str, hole: int) -> dict:
        """Move a motorised aperture to ``hole`` (0 = open, out of the beam).

        Returns what is true afterwards, as :meth:`get_aperture`, plus
        ``hole_before`` and ``seconds``; the server raises if it never arrives.
        """
        return dict(self._call("set_aperture_hole", aperture=str(aperture), hole=int(hole)))
