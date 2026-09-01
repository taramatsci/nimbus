from __future__ import annotations

from typing import Any

import numpy as np

from ...metadata.fields import empty_state
from ..transport import Transport
from ..types import (
    DiffractionFrame,
    EDSMap,
    EDSMapBand,
    EDSSpectrum,
    HAADFFrame,
    ScreenPosition,
    StagePosition,
)


BANDED_EDS_MAP_NO_DATA = (
    "Banded EDS map (server 'eds_map' route with row bounds) returned no "
    "data. Deploy this branch's themis_server.py on the microscope PC and "
    "restart the server process, or turn drift correction off. Check the "
    "server console for an 'Unknown instruction' or 'error:' line."
)


class TFSMicroscopeBase:
    """Base for all TFS instruments (Themis, Spectra, Titan, …).

    Concrete subclasses (``ThemisMicroscope``, …) override class-level
    constants only; the methods dispatch generically through
    ``self._transport``. The wire format stays primitive (tuples / dicts of
    primitives) so the server can target older Python; this class parses the
    wire reply into typed dataclasses.

    Direct instantiation is allowed for tests against ``InProcessTransport``
    and for new TFS instruments where the defaults happen to be correct.
    """

    STEM_MAGNIFICATIONS: tuple[float, ...] = ()
    HAADF_DETECTOR_NAME: str = "HAADF"
    DIFFRACTION_CAMERA_NAME: str = "Ceta"
    HAADF_SIGNAL_NAME: str = "Analog3"
    DEFAULT_DISPERSION_INDEX: int = 14
    DEFAULT_STEM_SPOT_SIZE: int = 3
    DEFAULT_ED_SPOT_SIZE: int = 9

    #: TIA's ``AcquireSet`` maps the positions it is given and has no region
    #: parameter, so a drawn ROI cannot be honoured here — the map covers the
    #: field. Declared False rather than left absent so a caller reads an
    #: answer instead of a missing attribute.
    EDS_MAP_HONOURS_REGION: bool = False

    # Number of CCW 90° rotations applied to raw HAADF images so they
    # display in microscope orientation. The TFS server returns the
    # image in TIA's native orientation, which is rotated relative to
    # the operator's intuitive view. The original codebase noted this
    # in the README ("apply np.rot90 where needed"); we apply it
    # uniformly here so downstream code (particle finding, plotting,
    # pixel→beam mapping) doesn't have to think about it.
    #: Convention block for archives from this vendor.
    VENDOR: str = "tfs"

    HAADF_ROT90_K: int = 0

    def __init__(self, transport: Transport):
        self._transport = transport

    def _call(self, msg_type: str, **kwargs: Any) -> Any:
        reply = self._transport.send({"type": msg_type, **kwargs})
        message = reply.get("reply_message", "")
        # The server wraps any handler exception as {"reply_message": "error: ...",
        # "reply_data": None} and unknown instructions as "Unknown instruction: ...".
        # Surface both instead of silently returning None (which then blows up far
        # from the real cause, e.g. StagePosition(*None)).
        if isinstance(message, str) and (
            message.startswith("error:") or message.startswith("Unknown instruction")
        ):
            raise RuntimeError(f"instrument server rejected {msg_type!r}: {message}")
        return reply.get("reply_data")

    def get_stage_position(self) -> StagePosition:
        data = self._call("get_stage_pos")
        return StagePosition(*data)

    def move_stage_by(
        self,
        dx: float = 0.0,
        dy: float = 0.0,
        dz: float = 0.0,
        da: float = 0.0,
        db: float = 0.0,
        speed: float | None = None,
    ) -> StagePosition:
        """Move the stage by a delta on selected axes.

        ``speed`` (optional, m/s for linear axes, rad/s for tilt) routes the
        move through ``Stage.GotoWithSpeed`` rather than the default
        ``Stage.GoTo``. Lower speeds reduce backlash but increase move time.

        Safety: ``GotoWithSpeed`` was flagged in the COM capability map as
        damage-risk at high speed with tilt axes (pole-piece collision on
        tilt holders). Use modest speeds and keep ``da``/``db`` small until
        you know the safe range for your holder.
        """
        data = self._call(
            "move_stage_delta",
            dX=dx,
            dY=dy,
            dZ=dz,
            dA=da,
            dB=db,
            speed=speed,
        )
        return StagePosition(*data)

    def set_defocus(self, df_m: float) -> float:
        return float(self._call("set_defocus", df=df_m))

    def change_defocus(self, df_m: float) -> float:
        return float(self._call("change_defocus", df=df_m))

    def get_defocus(self) -> float:
        """Current defocus in metres.

        Reads ``Projection.Defocus``, the same COM property the two setters
        already read in order to return their new value — so this path is
        proven against the instrument even though the getter is new.
        """
        return float(self._call("get_defocus"))

    def get_instrument_state(self) -> dict[str, object]:
        """Full scalar state in one round trip.

        One call rather than a dozen: the snapshot must describe a single
        moment, and each round trip is a different moment. The server fills
        what it can read and returns ``None`` for the rest, so the reply always
        carries every key in ``INSTRUMENT_STATE_FIELDS``.
        """
        state = empty_state()
        reply = self._call("get_instrument_state")
        if reply:
            state.update(reply)
        return state

    def set_stem_magnification(self, mag: float) -> float:
        """Set the STEM magnification (server writes ``Illumination.StemMagnification``).

        ``STEM_MAGNIFICATIONS``, when non-empty, is a *known subset* for the
        instrument — not exhaustive (real STEM ranges run to hundreds of kx and
        the full set is instrument-specific; runtime probing is deferred). The
        server accepts any positive value and snaps to its nearest available
        magnification, so a value outside the known set **warns** rather than
        raising — hard-rejecting a real working mag (e.g. 160000x) was worse than
        letting it through. Returns the resulting projection magnification.
        """
        mag = float(mag)
        if not mag > 0:
            raise ValueError(f"STEM magnification must be positive, got {mag}")
        if self.STEM_MAGNIFICATIONS and mag not in self.STEM_MAGNIFICATIONS:
            import warnings

            warnings.warn(
                f"STEM magnification {mag:g}x is not in this instrument's known set "
                f"{self.STEM_MAGNIFICATIONS}; sending anyway (the scope uses its "
                f"nearest available mag).",
                stacklevel=2,
            )
        return float(self._call("set_stem_magnification", magIndex=mag))

    def get_stem_magnification(self) -> float:
        """Read the current STEM magnification (server reads
        ``Illumination.StemMagnification``)."""
        data = self._call("get_stem_magnification")
        # No float() coercion: the wire contract is a plain Python float, and
        # anything else (None from a stale server, a numpy scalar that would
        # not survive the numpy<2/2.x pickle boundary) is a protocol error we
        # must surface rather than launder into a number.
        if type(data) is not float:
            raise RuntimeError(
                f"get_stem_magnification: expected a plain float from the "
                f"server, got {data!r}"
            )
        return data

    def set_beam_blanked(self, blanked: bool) -> bool:
        """Blank (``blanked=True``) or unblank the beam.

        The server writes ``Illumination.BeamBlanked``, reads it back, and
        raises if it cannot confirm the requested state — so a value returned
        here is always a state the column actually reported.

        Dose-safety constraints: ``blanked`` must be a real ``bool`` (``None`` must
        never coerce to ``False`` and silently unblank), and the reply must be
        a plain ``bool`` (also keeps numpy scalars off the pickle wire — the
        scope-side server runs numpy<2; see the numpy-wire-version-mismatch
        note).
        """
        if not isinstance(blanked, bool):
            raise TypeError(
                f"set_beam_blanked(blanked=...) requires a bool, got {blanked!r} "
                f"({type(blanked).__name__})"
            )
        data = self._call("blank_beam", on=blanked)
        if type(data) is not bool:
            raise RuntimeError(
                f"set_beam_blanked: expected a plain bool from the server, got "
                f"{data!r} — beam blank state is UNKNOWN"
            )
        return data

    def get_beam_blanked(self) -> bool:
        """True when the beam is currently blanked (``Illumination.BeamBlanked``).

        Never reports a state it did not read: a non-bool reply (e.g. ``None``
        from a server that predates this route) raises instead of reading as
        "not blanked".
        """
        data = self._call("get_beam_blank")
        if type(data) is not bool:
            raise RuntimeError(
                f"get_beam_blanked: expected a plain bool from the server, got "
                f"{data!r} — beam blank state is UNKNOWN"
            )
        return data

    # ----- remote capability probes ---------------------------------------
    # The Protocols in ``microscopes.capabilities`` only prove this class has
    # the right methods; they pass even when the server on the other end of
    # the socket predates the route. These probes make one cheap real call and
    # report what the *remote* actually supports.

    def probe_beam_blank(self) -> bool:
        """True when the connected server answers the beam-blanker routes.

        One ``get_beam_blanked()`` call — a single ``get_beam_blank`` wire
        round trip (a property read, no column motion).
        Returns ``False`` on any ``RuntimeError`` — an old server replying
        "Unknown instruction", a wrapped COM error, or a state the server
        could not confirm. All of those mean "do not offer blanker control".
        """
        try:
            self.get_beam_blanked()
        except RuntimeError:
            return False
        return True

    def probe_stem_magnification(self) -> bool:
        """True when the connected server answers ``get_stem_magnification``.

        One property-read round trip; ``False`` on any ``RuntimeError`` (see
        :meth:`probe_beam_blank`).
        """
        try:
            self.get_stem_magnification()
        except RuntimeError:
            return False
        return True

    def acquire_haadf(
        self,
        dwell: float,
        shape: tuple[int, int],
        offset: tuple[float, float] = (0.0, 0.0),
        park_beam_at: tuple[float, float] | None = None,
    ) -> HAADFFrame:
        if park_beam_at is None:
            data = self._call("HAADF", dwell=dwell, shape=shape, offset=offset)
        else:
            data = self._call(
                "HAADF_beampos",
                dwell=dwell,
                shape=shape,
                offset=offset,
                x=park_beam_at[0],
                y=park_beam_at[1],
            )
        image, cal_x, _cal_y, unit = data
        if self.HAADF_ROT90_K:
            image = np.rot90(image, k=self.HAADF_ROT90_K)
        # Record the rotation on the frame, not just in the class constant:
        # the array has been rotated, so the frame must be able to say so
        # without anyone having to ask this client afterwards.
        return HAADFFrame(
            image=image,
            pixel_size_m=float(cal_x),
            unit=str(unit),
            rot90_k=int(self.HAADF_ROT90_K),
        )

    def pixel_to_beam_position_m(
        self,
        pixel: tuple[int, int],
        shape: tuple[int, int],
        pixel_size_m: float,
    ) -> tuple[float, float]:
        """Convert a (row, col) pixel coordinate in the **displayed** HAADF
        (post-rotation) to ``(beam_x_m, beam_y_m)`` in the server's
        coordinate system, accounting for ``HAADF_ROT90_K``.

        Server convention (un-rotated frame): ``beam_x_m`` is the row
        direction, ``beam_y_m`` is the col direction; both measured from
        the image centre.

        Use this in any workflow that picks a particle by pixel coordinate
        in a HAADF image and wants to park the beam on it.
        """
        row, col = pixel
        rows_post, cols_post = shape
        k = self.HAADF_ROT90_K % 4

        # Map (row, col) in post-rotation frame back to (row, col) in
        # un-rotated frame, then to centred metres.
        if k == 0:
            row_orig, col_orig = row, col
            rows_orig, cols_orig = rows_post, cols_post
        elif k == 1:
            # np.rot90 CCW 90°: rotated[i,j] = unrotated[j, cols_orig-1-i]
            rows_orig, cols_orig = cols_post, rows_post
            row_orig = col
            col_orig = cols_orig - 1 - row
        elif k == 2:
            rows_orig, cols_orig = rows_post, cols_post
            row_orig = rows_orig - 1 - row
            col_orig = cols_orig - 1 - col
        else:  # k == 3, CCW 270° == CW 90°
            rows_orig, cols_orig = cols_post, rows_post
            row_orig = rows_orig - 1 - col
            col_orig = row

        beam_x_m = (row_orig - rows_orig / 2.0) * pixel_size_m
        beam_y_m = (col_orig - cols_orig / 2.0) * pixel_size_m
        return float(beam_x_m), float(beam_y_m)

    def start_live_scan(
        self,
        dwell: float,
        shape: tuple[int, int],
        offset: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        self._call("acquire_haadf_live_scan", dwell=dwell, shape=shape, offset=offset)

    def stop_live_scan(self) -> None:
        self._call("stop_haadf_live_scan")

    def acquire_eds(
        self,
        beam_position: tuple[float, float],
        dwell: float,
        dispersion_index: int | None = None,
        spot_size: int | None = None,
    ) -> EDSSpectrum:
        if dispersion_index is None:
            dispersion_index = self.DEFAULT_DISPERSION_INDEX
        if spot_size is None:
            spot_size = self.DEFAULT_STEM_SPOT_SIZE
        data = self._call(
            "point_edx",
            beamposition=beam_position,
            eds_dwell=dwell,
            dispersion_number=dispersion_index,
            spotnumber=spot_size,
        )
        if data is None:
            # The server returned no payload — the EDS acquisition raised on the
            # scope side (commonly TIA's "Cannot start with none of the channels
            # selected", i.e. the EDX signal channel was not linked/available).
            # Check the server console for the wrapped 'error:' line. Confirm the
            # EDS detector is inserted/enabled in TIA before retrying.
            raise RuntimeError(
                "Point EDS (server 'point_edx' route) returned no data — the "
                "acquisition failed on the microscope. Check the server console "
                "for the error (often 'Cannot start with none of the channels "
                "selected' = EDX channel not linked/available)."
            )
        counts, dispersion = data
        return EDSSpectrum(
            counts=counts, dispersion_ev=float(dispersion), offset_ev=0.0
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
        dwell_per_pixel: float | None = None,
        sweep_count: int = 1,
    ) -> EDSMap:
        """Native (server-driven) EDS map — one TIA ``AcquireSet`` over a full
        grid of beam positions, plus a companion HAADF survey.

        This is mechanism B: the entire raster runs server-side in a single
        round-trip, in contrast to the client-side ``eds_map_scan`` workflow.
        Both return the same :class:`EDSMap`.

        ``AcquireSet`` already takes a dwell **per position**, so
        ``dwell_per_pixel`` and ``eds_dwell`` mean the same thing here and the
        former simply wins. On the JEOL side they differ: FEMTUS is given a
        region and a number of sweeps, and a total had to be divided into
        them.

        ``sweep_count`` above 1 is **refused rather than ignored**. Whether
        repeated passes over a ``PositionCollection`` accumulate into one
        result has not been tested on this hardware, and a map that silently
        collected a single pass when several were asked for would be wrong in
        exactly the way that is hardest to notice — a plausible cube with the
        wrong statistics.
        """
        if sweep_count != 1:
            raise NotImplementedError(
                f"sweep_count={sweep_count} is not supported on TFS: TIA "
                "AcquireSet performs one pass over the position collection, "
                "and multi-pass accumulation has not been verified on this "
                "hardware. Increase dwell_per_pixel instead, or use "
                "method='rastered'."
            )
        if dwell_per_pixel is not None:
            eds_dwell = float(dwell_per_pixel)
        if dispersion_index is None:
            dispersion_index = self.DEFAULT_DISPERSION_INDEX
        if spot_size is None:
            spot_size = self.DEFAULT_STEM_SPOT_SIZE
        data = self._call(
            "eds_map",
            scan_shape=scan_shape,
            eds_dwell=eds_dwell,
            haadf_dwell=haadf_dwell,
            haadf_shape=haadf_shape,
            offset=offset,
            dispersion_number=dispersion_index,
            spotnumber=spot_size,
        )
        if data is None:
            # The server returned no payload. Most often this means the
            # ``eds_map`` route is missing (an older themis_server.py is still
            # running on the scope PC — it replies "Unknown instruction:
            # eds_map" with reply_data=None) or the server raised a COM error
            # that got wrapped to a null reply. Either way, fail loudly with a
            # pointer rather than an opaque "cannot unpack NoneType".
            raise RuntimeError(
                "Native EDS map (server 'eds_map' route) returned no data. "
                "Deploy this branch's themis_server.py on the microscope PC "
                "and restart the server process, or use the software-rastered "
                "mechanism (eds_map_scan) instead. Check the server console "
                "for an 'Unknown instruction' or 'error:' line."
            )
        cube, dispersion, haadf_image, cal_x, unit, beam_positions = data
        if self.HAADF_ROT90_K:
            haadf_image = np.rot90(haadf_image, k=self.HAADF_ROT90_K)
        haadf = HAADFFrame(
            image=haadf_image, pixel_size_m=float(cal_x), unit=str(unit)
        )
        return EDSMap(
            cube=np.asarray(cube, dtype=np.float32),
            dispersion_ev=float(dispersion),
            offset_ev=0.0,
            haadf=haadf,
            beam_positions_m=np.asarray(beam_positions, dtype=float),
            scan_shape=(int(scan_shape[0]), int(scan_shape[1])),
        )

    def acquire_eds_map_band(
        self,
        scan_shape: tuple[int, int],
        eds_dwell: float,
        haadf_dwell: float,
        haadf_shape: tuple[int, int],
        row_start: int,
        row_end: int,
        offset: tuple[float, float] = (0.0, 0.0),
        with_haadf: bool = True,
        dispersion_index: int | None = None,
        spot_size: int | None = None,
    ) -> EDSMapBand:
        """One row band of the ``scan_shape`` grid — the drift-correctable form
        of :meth:`acquire_eds_map`.

        The band's row coordinates come from the full ``scan_shape``, so the
        bands of one map stitch back into a registered cube. ``with_haadf``
        asks for the companion survey; only the first band of a map needs it.

        Not yet run on hardware: band cycling (one ``AcquireSet`` per band,
        ``ClearSeries`` between) is validated by argument from the single-set
        path, not by a scope session — first hardware validation pending.
        """
        if dispersion_index is None:
            dispersion_index = self.DEFAULT_DISPERSION_INDEX
        if spot_size is None:
            spot_size = self.DEFAULT_STEM_SPOT_SIZE
        rows = int(scan_shape[0])
        row_start, row_end = int(row_start), int(row_end)
        if not (0 <= row_start < row_end <= rows):
            raise ValueError(
                f"row band ({row_start}, {row_end}) is not inside a {rows}-row "
                "map"
            )
        data = self._call(
            "eds_map",
            scan_shape=scan_shape,
            eds_dwell=eds_dwell,
            haadf_dwell=haadf_dwell,
            haadf_shape=haadf_shape,
            offset=offset,
            dispersion_number=dispersion_index,
            spotnumber=spot_size,
            row_start=row_start,
            row_end=row_end,
            with_haadf=bool(with_haadf),
        )
        if data is None:
            raise RuntimeError(BANDED_EDS_MAP_NO_DATA)
        cube, dispersion, haadf_image, cal_x, unit, beam_positions = data
        cube = np.asarray(cube, dtype=np.float32)
        # A server that predates the band arguments ignores them and acquires
        # the whole grid, which would stitch band 2 over band 1 and archive a
        # map of the same rows N times. The shape is the only evidence the
        # client gets, so it is checked rather than trusted.
        if cube.shape[0] != row_end - row_start:
            raise RuntimeError(
                f"asked for rows {row_start}-{row_end} of a {rows}-row map and "
                f"got {cube.shape[0]} rows back — the deployed themis_server.py "
                "does not honour row bands; deploy this branch's server and "
                "restart it, or turn drift correction off"
            )
        haadf = None
        if haadf_image is not None:
            if self.HAADF_ROT90_K:
                haadf_image = np.rot90(haadf_image, k=self.HAADF_ROT90_K)
            haadf = HAADFFrame(
                image=haadf_image, pixel_size_m=float(cal_x), unit=str(unit)
            )
        return EDSMapBand(
            cube=cube,
            dispersion_ev=float(dispersion),
            offset_ev=0.0,
            beam_positions_m=np.asarray(beam_positions, dtype=float),
            row_start=row_start,
            row_end=row_end,
            haadf=haadf,
        )

    def set_drift_rate(self, x: float, y: float) -> Any:
        """Write ``ScanningServer.SetDriftRate`` — units and effect UNKNOWN.

        Exposed for the scope experiment that is meant to settle whether TIA's
        drift compensation reaches spot-mode positions at all. Nothing in the
        map path calls it; do not build on it before that session.
        """
        return self._call("set_drift_rate", x=float(x), y=float(y))

    def get_drift_rate(self) -> Any:
        return self._call("get_drift_rate")

    def acquire_ed(
        self,
        exposure: float,
        image_size: int = 2,
        binning: int = 2,
        spot_size: int | None = None,
    ) -> DiffractionFrame:
        if spot_size is None:
            spot_size = self.DEFAULT_ED_SPOT_SIZE
        data = self._call(
            "point_ed_without_window",
            ExposureTime=exposure,
            ImageSize=image_size,
            binning=binning,
            spotnumber=spot_size,
            camera_name=self.DIFFRACTION_CAMERA_NAME,
        )
        image, pixel_to_inv_nm, unit = data
        return DiffractionFrame(
            image=image, pixel_to_inv_nm=float(pixel_to_inv_nm), unit=str(unit)
        )

    def get_rotation_center(self) -> dict[str, float]:
        return self._call("RotationCenter", new_center=None)

    def set_rotation_center(self, x: float, y: float) -> dict[str, float]:
        return self._call("RotationCenter", new_center=(x, y))

    def get_beam_shift(self) -> dict[str, float]:
        """Read the current STEM beam shift (``Illumination.Shift``), native units."""
        return self._call("BeamShift", new_shift=None)

    def set_beam_shift(self, x: float, y: float) -> dict[str, float]:
        # float() casts strip numpy scalars so the numpy<2 server can unpickle
        # (see the numpy-wire-version-mismatch note).
        return self._call("BeamShift", new_shift=(float(x), float(y)))

    def add_beam_shift(self, dx: float, dy: float) -> dict[str, float]:
        """Increment the beam shift by (dx, dy) in native shift units."""
        cur = self.get_beam_shift()
        return self.set_beam_shift(cur["X"] + float(dx), cur["Y"] + float(dy))

    def screen_up(self) -> None:
        self._call("screen_up")

    def screen_down(self) -> None:
        self._call("screen_down")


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

    def get_screen_position(self) -> ScreenPosition:
        data = self._call("get_screen_position")
        try:
            return ScreenPosition(data)
        except ValueError:
            return ScreenPosition.UNKNOWN
