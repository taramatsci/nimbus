"""AutoScript as a nimbus ``Transport``.

AutoScript (``autoscript_tem_microscope_client``) is TFS's official Python
API. Its client is network-capable, so no per-instrument nimbus server is
needed on this path — the premise ADR-0002 records. It enters as a
``Transport`` rather than a second microscope class so the entire
``TFSMicroscopeBase`` surface, every workflow and experiment, and the
capability protocols work unchanged over either path; the cost is one dict
indirection per call, which is nothing at microscope timescales.

The routes implemented here are written against the AutoScript TEM 1.14
reference manual and await on-scope validation; ``get_stage_pos`` is the only
one that has been round-tripped against the instrument. A route is left as
``_not_implemented`` wherever the vendor call cannot be made to answer the
ZMQ reply shape ``TFSMicroscopeBase`` parses — a wrong-shaped reply is worse
than a missing one, because it fails far from its cause.

Two mismatches between the transports are structural rather than pending, and
this module refuses rather than papering over either:

  - **Beam position.** The ZMQ EDS route parks the beam through TIA's
    ``PositionCollection``. AutoScript's ``analysis.eds.acquire_spectrum``
    takes no position: it acquires wherever the beam already is. A spectrum
    labelled with a position it was not taken at is corrupt data that looks
    like success, so a non-origin beam position is refused here.
  - **STEM magnification.** AutoScript exposes no such property. It exposes
    ``optics.scan_field_of_view``, from which the displayed magnification is
    derived by a UI convention (0.1 / field of view) — a convention, not a
    reading, so this module will not return it as one.
"""

from __future__ import annotations

import warnings
from typing import Any

from ..._optional import missing

# No pip line on purpose: AutoScript is licensed per scope, installed by
# Thermo Fisher, and absent from PyPI — an install hint pointing at an index
# would be a lie.
_INSTALL_HINT = (
    "AutoScript is Thermo Fisher's licensed Python client for the microscope. "
    "It is not published on PyPI and cannot be installed from an index: it "
    "ships with the instrument and is installed by Thermo Fisher on the "
    "machines licensed for it. Run this code on the microscope PC (or the "
    "support PC) where TFS installed it, in the interpreter that installation "
    "targeted."
)


def _require_autoscript():
    # except Exception, not ImportError: a licensed vendor package can fail
    # at import time for licensing or service reasons, not only absence.
    try:
        from autoscript_tem_microscope_client import TemMicroscopeClient
    except Exception as exc:
        raise missing(
            "AutoScript control",
            exc,
            extra="autoscript",
            install_hint=_INSTALL_HINT,
        ) from exc
    return TemMicroscopeClient


def _stage_position(**axes: float):
    """Build a vendor ``StagePosition`` carrying only the named axes.

    Its own function so the SDK import stays lazy — the route table has to be
    readable with no AutoScript installed — and so tests can substitute a
    stand-in. Axes left out are ``None``, which ``relative_move_safe`` reads
    as "do not touch"; that is the only way to keep B out of a move, and B
    must stay out of one on a single-tilt holder (the vendor answers
    "Selected specimen holder doesn't have beta axis").
    """
    try:
        from autoscript_tem_microscope_client.structures import StagePosition
    except Exception as exc:
        raise missing(
            "AutoScript control",
            exc,
            extra="autoscript",
            install_hint=_INSTALL_HINT,
        ) from exc
    return StagePosition(**axes)


def _eds_acquisition_settings():
    """An empty vendor ``EdsAcquisitionSettings``; lazily imported, see above."""
    try:
        from autoscript_tem_microscope_client.structures import (
            EdsAcquisitionSettings,
        )
    except Exception as exc:
        raise missing(
            "AutoScript control",
            exc,
            extra="autoscript",
            install_hint=_INSTALL_HINT,
        ) from exc
    return EdsAcquisitionSettings()


#: ``ExposureTimeType.LIVE_TIME``. Spelled as its string value rather than
#: imported: the vendor's own design principles state that enumerations are a
#: convenience and every API parameter takes the plain string. Live time
#: rather than real time because an EDS exposure is only comparable between
#: acquisitions when dead time is excluded from it.
EDS_LIVE_TIME = "LiveTime"

#: ``ScreenPosition`` values mapped onto the strings the ZMQ servers return
#: and ``nimbus.microscopes.types.ScreenPosition`` parses. AutoScript has no
#: "up"/"down" vocabulary — it says a screen is inserted (its own words:
#: "inserted and blocking the beam", i.e. down) or retracted (up, out of the
#: beam). There is no transitional value, so nothing maps to "moving".
SCREEN_POSITIONS = {"Inserted": "down", "Retracted": "up"}

#: Stage axis attribute names, in the order the wire tuple carries them.
STAGE_AXES = ("x", "y", "z", "a", "b")


# Module-level so the route names are introspectable — and testable — with
# no SDK installed and no connection open. Keys must stay in lockstep with
# the _call sites in base.py; test_spectra.py enforces the equality. The
# lock routes (acquire_lock/release_lock/lock_status) are deliberately
# absent: AutoScript has no ownership model to back them, and "Unknown
# instruction" is the reply callers already treat as "server predates the
# lock" (ZMQTransport.release swallows it) — a stub raise here would turn a
# best-effort release into a crash on shutdown.
ROUTES: dict[str, str] = {
    "ping": "_ping",
    "get_stage_pos": "_get_stage_pos",
    "move_stage_delta": "_move_stage_delta",
    "set_defocus": "_set_defocus",
    "change_defocus": "_change_defocus",
    "get_defocus": "_get_defocus",
    "get_instrument_state": "_not_implemented",
    "set_stem_magnification": "_no_stem_magnification",
    "get_stem_magnification": "_no_stem_magnification",
    "blank_beam": "_blank_beam",
    "get_beam_blank": "_get_beam_blank",
    "HAADF": "_acquire_haadf",
    "HAADF_beampos": "_not_implemented",
    "acquire_haadf_live_scan": "_not_implemented",
    "stop_haadf_live_scan": "_not_implemented",
    "point_edx": "_point_edx",
    "set_drift_rate": "_no_drift_rate",
    "get_drift_rate": "_no_drift_rate",
    "eds_map": "_not_implemented",
    "point_ed_without_window": "_not_implemented",
    "RotationCenter": "_not_implemented",
    "BeamShift": "_not_implemented",
    "screen_up": "_screen_up",
    "screen_down": "_screen_down",
    "get_screen_position": "_get_screen_position",
}


class AutoScriptTransport:
    ROUTES = ROUTES

    def __init__(self, host: str):
        client_class = _require_autoscript()
        self.host = host
        self._client = client_class()
        self._client.connect(host)

    def send(self, message: dict[str, Any]) -> dict[str, Any]:
        instruction = message.get("type")
        handler_name = self.ROUTES.get(instruction)
        if handler_name is None:
            # Wording copied verbatim from themis_server._dispatch:
            # TFSMicroscopeBase._call string-matches this prefix.
            return {
                "reply_message": f"Unknown instruction: {instruction}",
                "reply_data": None,
            }
        return getattr(self, handler_name)(message)

    def _ping(self, message: dict[str, Any]) -> dict[str, Any]:
        # No AutoScript call: the reply mimics the servers' "pinged" so
        # anything that health-checks a transport keeps working.
        return {"reply_message": "pinged", "reply_data": None}

    def _stage_pos(self) -> tuple[float, ...]:
        # Verified on the Talos (survey A3, 2026-08-24): the attribute path is
        # right and x, y, z, a come back as floats — but ``b`` was ``None``.
        # An absent axis is recorded as NaN, not 0.0: zero claims a beta tilt
        # of zero degrees that nothing measured, while NaN says "no such
        # axis" and surfaces immediately if anything does arithmetic with it.
        # The tuple is shaped exactly like themis_server.get_stage_pos so the
        # base class parses it unchanged.
        position = self._client.specimen.stage.position
        return tuple(
            float("nan") if value is None else float(value)
            for value in (getattr(position, axis, None) for axis in STAGE_AXES)
        )

    def _get_stage_pos(self, message: dict[str, Any]) -> dict[str, Any]:
        return {"reply_message": "ok", "reply_data": self._stage_pos()}

    def _move_stage_delta(self, message: dict[str, Any]) -> dict[str, Any]:
        """``specimen.stage.relative_move_safe`` — metres and radians, blocking.

        Only the axes with a non-zero delta are put on the ``StagePosition``.
        That is not tidiness: naming B at all is an error on the single-tilt
        holder this scope reported, and every client call carries ``dB=0.0``.

        ``speed`` has no AutoScript equivalent and is refused rather than
        dropped — it is asked for to control backlash, so honouring the move
        without it would answer a different question than the one put.

        "Safe" means the vendor zeroes the tilt before translating and
        restores it afterwards, to keep the holder off the pole piece. The COM
        path does not do this, so an identical request takes a different route
        through tilt space on the two transports.
        """
        if message.get("speed") is not None:
            raise NotImplementedError(
                "AutoScript's relative_move_safe takes no speed argument, and "
                "a stage move asked for at a chosen speed is asked for that "
                "way to control backlash. Use the ZMQ transport against "
                "spectra_server.py, whose Stage.GotoWithSpeed does take one."
            )
        deltas = {
            axis: float(message[f"d{axis.upper()}"])
            for axis in STAGE_AXES
            if float(message[f"d{axis.upper()}"])
        }
        if deltas:
            self._client.specimen.stage.relative_move_safe(
                _stage_position(**deltas)
            )
        return {"reply_message": "ok", "reply_data": self._stage_pos()}

    # ----- focus ----------------------------------------------------------
    #
    # optics.focusing.tem.defocus, not optics.defocus: the latter is the same
    # quantity but is marked deprecated for removal at AutoScript 1.17, and
    # this scope runs 1.14. Metres, read/write.

    def _get_defocus(self, message: dict[str, Any]) -> dict[str, Any]:
        return {
            "reply_message": "ok",
            "reply_data": float(self._client.optics.focusing.tem.defocus),
        }

    def _set_defocus(self, message: dict[str, Any]) -> dict[str, Any]:
        self._client.optics.focusing.tem.defocus = float(message["df"])
        return self._get_defocus(message)

    def _change_defocus(self, message: dict[str, Any]) -> dict[str, Any]:
        current = float(self._client.optics.focusing.tem.defocus)
        self._client.optics.focusing.tem.defocus = current + float(message["df"])
        return self._get_defocus(message)

    # ----- beam blanker ---------------------------------------------------

    def _read_blanked(self) -> bool:
        value = self._client.optics.blanker.is_beam_blanked
        if value is True or value is False:
            return value
        raise RuntimeError(f"beam blank state unknown (AutoScript returned {value!r})")

    def _write_blanked(self, blanked: bool) -> bool:
        blanker = self._client.optics.blanker
        if blanked:
            blanker.blank()
        else:
            blanker.unblank()
        return self._read_blanked()

    def _force_blank(self) -> str:
        """Best-effort re-blank; never raises. Mirrors the server helper of the
        same name, including its wording, so the two transports report an
        ambiguous dose state in one vocabulary."""
        try:
            if self._write_blanked(True) is True:
                return "beam re-blanked, final state CONFIRMED BLANKED"
            return (
                "re-blank attempted but final state is UNKNOWN "
                "(read-back did not confirm blanked)"
            )
        except Exception as exc:  # noqa: BLE001 — best effort, must not mask
            return (
                f"re-blank attempted but final state is UNKNOWN "
                f"(AutoScript error during re-blank: {exc!r})"
            )

    def _blank_beam(self, message: dict[str, Any]) -> dict[str, Any]:
        """``optics.blanker.blank`` / ``unblank``, verified by read-back.

        Fail-closed on the same terms as the ZMQ route: a state that cannot be
        read back is an error, and an error leaves the beam blanked. Not
        ``optics.blank()``, which is the deprecated spelling.
        """
        on = message["on"]
        if not isinstance(on, bool):
            raise TypeError(f"blank_beam 'on' must be a bool, got {on!r}")
        try:
            actual = self._write_blanked(on)
        except Exception as exc:  # noqa: BLE001 — vendor error or unknown state
            outcome = self._force_blank()
            raise RuntimeError(f"blank_beam({on}) failed: {exc}; {outcome}") from exc
        if actual != on:
            outcome = self._force_blank()
            raise RuntimeError(
                f"blank_beam requested {on} but instrument reads {actual}; {outcome}"
            )
        return {"reply_message": "ok", "reply_data": actual}

    def _get_beam_blank(self, message: dict[str, Any]) -> dict[str, Any]:
        return {"reply_message": "ok", "reply_data": self._read_blanked()}

    # ----- magnification --------------------------------------------------

    def _no_stem_magnification(self, message: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError(
            f"AutoScript route {message.get('type')!r} cannot be served: this "
            "API has no STEM magnification property. It has "
            "optics.scan_field_of_view, and the magnification the operator "
            "reads off the screen is a UI convention over it (0.1 / field of "
            "view) rather than a value the column reports — returning it "
            "would be nimbus inventing a number and calling it a reading. Use "
            "the ZMQ transport against spectra_server.py, whose "
            "Illumination.StemMagnification is the real property."
        )

    # ----- drift compensation ---------------------------------------------

    def _no_drift_rate(self, message: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError(
            f"AutoScript route {message.get('type')!r} cannot be served: the "
            "drift rate is a TIA ScanningServer property (SetDriftRate / "
            "DriftRateX / DriftRateY) and AutoScript does not drive TIA — "
            "there is no equivalent on this API to read or write. Use the ZMQ "
            "transport against themis_server.py or spectra_server.py, which "
            "hold the TIA ScanningServer."
        )

    # ----- HAADF ----------------------------------------------------------

    def _acquire_haadf(self, message: dict[str, Any]) -> dict[str, Any]:
        """``acquisition.acquire_stem_image`` — square, in pixels, seconds.

        The reply is ``(image, pixel_size_x, pixel_size_y, unit)``, the tuple
        ``TFSMicroscopeBase.acquire_haadf`` unpacks from the ZMQ servers.

        The vendor inserts the detector and manages the screen itself, so
        neither is touched here. Pixel size is optional in the metadata, and
        an absent one is an error rather than a NaN: it is what every
        pixel-to-beam conversion downstream multiplies by, so a frame without
        it cannot be targeted from and must not travel as if it could.
        """
        rows, cols = int(message["shape"][0]), int(message["shape"][1])
        if rows != cols:
            raise NotImplementedError(
                f"AutoScript's acquire_stem_image takes one square image size; "
                f"cannot acquire {rows}x{cols}. Use the ZMQ transport for a "
                f"non-square scan."
            )
        offset = message.get("offset") or (0.0, 0.0)
        if float(offset[0]) or float(offset[1]):
            raise NotImplementedError(
                f"AutoScript's acquire_stem_image scans the full field and "
                f"takes no offset; cannot honour offset {tuple(offset)!r}. Use "
                f"the ZMQ transport, whose TIA scan range is settable."
            )
        image = self._client.acquisition.acquire_stem_image(
            "HAADF", rows, float(message["dwell"])
        )
        pixel_size = image.metadata.binary_result.pixel_size
        if pixel_size is None or pixel_size.x is None or pixel_size.y is None:
            raise RuntimeError(
                "the acquired HAADF frame carries no pixel size "
                "(metadata.binary_result.pixel_size), so nothing downstream "
                "can convert a pixel to a beam position"
            )
        return {
            "reply_message": "ok",
            "reply_data": (
                image.data,
                float(pixel_size.x),
                float(pixel_size.y),
                "m",
            ),
        }

    # ----- EDS ------------------------------------------------------------

    def _point_edx(self, message: dict[str, Any]) -> dict[str, Any]:
        """``analysis.eds.acquire_spectrum`` — the ZMQ route's ``(counts,
        dispersion_ev)`` reply, from AutoScript's own detector.

        ``dispersion_number`` indexes **this detector's** ``dispersions``
        list, which is not the index space the ZMQ route uses: TIA enumerates
        the dispersion/shaping-time pairs (9 entries on this scope) where
        AutoScript enumerates the dispersions alone (3). The two agree at 0
        and nowhere else, so an index out of range here is refused with the
        list rather than passed to the vendor.

        The beam is not moved. AutoScript acquires wherever the beam is and
        offers no equivalent of TIA's PositionCollection on this call, so a
        requested position that is not the origin is refused — a spectrum
        labelled with a position it was not taken at is corrupt data that
        looks like a success.
        """
        beamposition = message["beamposition"]
        if float(beamposition[0]) or float(beamposition[1]):
            raise NotImplementedError(
                f"AutoScript's analysis.eds.acquire_spectrum acquires at the "
                f"current beam position and takes no target; cannot honour "
                f"beam position {tuple(beamposition)!r}. Use the ZMQ transport "
                f"against spectra_server.py, whose TIA PositionCollection does "
                f"park the beam."
            )
        detector_name = self._client.detectors.eds_detectors[0]
        detector = self._client.detectors.get_eds_detector(detector_name)
        dispersions = list(detector.dispersions)
        index = int(message["dispersion_number"])
        if not 0 <= index < len(dispersions):
            raise ValueError(
                f"dispersion index {index} is out of range for detector "
                f"{detector_name!r}, which offers {dispersions!r} eV/channel. "
                f"Note this index is not the ZMQ route's: TIA enumerates "
                f"dispersion and shaping time together, AutoScript separately."
            )
        # The spot size the ZMQ route brackets its acquisition with has no
        # AutoScript equivalent, so the acquisition runs at whatever spot the
        # column is on. Warned rather than refused: spot size changes the dose
        # and the count rate, not where the spectrum came from.
        warnings.warn(
            f"AutoScript has no spot-size control; point EDS ran at the "
            f"column's current spot rather than the requested "
            f"{message['spotnumber']!r}.",
            stacklevel=2,
        )
        settings = _eds_acquisition_settings()
        settings.eds_detector = detector_name
        settings.dispersion = dispersions[index]
        settings.shaping_time = list(detector.shaping_times)[0]
        settings.exposure_time = float(message["eds_dwell"])
        settings.exposure_time_type = EDS_LIVE_TIME
        spectrum = self._client.analysis.eds.acquire_spectrum(settings)
        return {
            "reply_message": "ok",
            "reply_data": (spectrum.data, float(settings.dispersion)),
        }

    # ----- screen ---------------------------------------------------------
    #
    # AutoScript inserts a screen into the beam and retracts it out; the ZMQ
    # servers call those down and up. themis_server writes MainScreen =
    # SCREEN_UP for screen_up, and TFS COM means "lifted clear of the beam" by
    # up — so up is retract and down is insert. See SCREEN_POSITIONS.

    def _screen_up(self, message: dict[str, Any]) -> dict[str, Any]:
        self._client.detectors.screen.retract()
        return {"reply_message": "ok", "reply_data": None}

    def _screen_down(self, message: dict[str, Any]) -> dict[str, Any]:
        self._client.detectors.screen.insert()
        return {"reply_message": "ok", "reply_data": None}

    def _get_screen_position(self, message: dict[str, Any]) -> dict[str, Any]:
        position = self._client.detectors.screen.position
        return {
            "reply_message": "ok",
            "reply_data": SCREEN_POSITIONS.get(position, "unknown"),
        }

    def _not_implemented(self, message: dict[str, Any]) -> dict[str, Any]:
        instruction = message.get("type")
        raise NotImplementedError(
            f"AutoScript route {instruction!r} is not implemented yet: the "
            "AutoScript call and its reply shape need on-scope validation on "
            "the Spectra before this route can be trusted. Use the ZMQ "
            "transport against spectra_server.py in the meantime."
        )

    def close(self) -> None:
        client = getattr(self, "_client", None)
        disconnect = getattr(client, "disconnect", None)
        if disconnect is None:
            return
        try:
            disconnect()
        except Exception:
            pass

    def __enter__(self) -> "AutoScriptTransport":
        return self

    def __exit__(self, *_exc_info) -> None:
        self.close()
