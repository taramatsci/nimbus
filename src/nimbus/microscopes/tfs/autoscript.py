"""AutoScript as a nimbus ``Transport`` — scaffold pending on-scope validation.

AutoScript (``autoscript_tem_microscope_client``) is TFS's official Python
API. Its client is network-capable, so no per-instrument nimbus server is
needed on this path — the premise ADR-0002 records. It enters as a
``Transport`` rather than a second microscope class so the entire
``TFSMicroscopeBase`` surface, every workflow and experiment, and the
capability protocols work unchanged over either path; the cost is one dict
indirection per call, which is nothing at microscope timescales.

Almost everything here is a deliberate stub: the wiki's ``autoscript`` page
carries the capture list the Spectra site visit must fill before routes can
be implemented for real.
"""

from __future__ import annotations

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
    "move_stage_delta": "_not_implemented",
    "set_defocus": "_not_implemented",
    "change_defocus": "_not_implemented",
    "get_defocus": "_not_implemented",
    "get_instrument_state": "_not_implemented",
    "set_stem_magnification": "_not_implemented",
    "get_stem_magnification": "_not_implemented",
    "blank_beam": "_not_implemented",
    "get_beam_blank": "_not_implemented",
    "HAADF": "_not_implemented",
    "HAADF_beampos": "_not_implemented",
    "acquire_haadf_live_scan": "_not_implemented",
    "stop_haadf_live_scan": "_not_implemented",
    "point_edx": "_not_implemented",
    "eds_map": "_not_implemented",
    "point_ed_without_window": "_not_implemented",
    "RotationCenter": "_not_implemented",
    "BeamShift": "_not_implemented",
    "screen_up": "_not_implemented",
    "screen_down": "_not_implemented",
    "get_screen_position": "_not_implemented",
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

    def _get_stage_pos(self, message: dict[str, Any]) -> dict[str, Any]:
        # Verified on the Talos (survey A3, 2026-08-24): the attribute path is
        # right and x, y, z, a come back as floats — but ``b`` was ``None``.
        # An absent axis is recorded as NaN, not 0.0: zero claims a beta tilt
        # of zero degrees that nothing measured, while NaN says "no such
        # axis" and surfaces immediately if anything does arithmetic with it.
        # The reply is shaped exactly like themis_server.get_stage_pos so the
        # base class parses it unchanged.
        position = self._client.specimen.stage.position
        axes = (position.x, position.y, position.z, position.a, position.b)
        return {
            "reply_message": "ok",
            "reply_data": tuple(
                float("nan") if value is None else float(value) for value in axes
            ),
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
