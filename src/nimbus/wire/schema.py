"""Load the wire schema and check messages against it. Stdlib + numpy only."""

from __future__ import annotations

import hashlib
import json
import os
import warnings
from pathlib import Path
from typing import Any

import numpy as np

#: The schema the client checks against: the same file the bundle stages.
SCHEMA_PATH = Path(__file__).resolve().parents[1] / "servers" / "wire_schema.json"

CHECK_ENV_VAR = "NIMBUS_WIRE_CHECK"


class WireError(RuntimeError):
    """A message that does not match the wire schema; names the field."""


class WireWarning(UserWarning):
    """A wire mismatch reported but not refused (``NIMBUS_WIRE_CHECK=warn``)."""


def load_schema(path: str | Path = SCHEMA_PATH) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def schema_hash(path: str | Path = SCHEMA_PATH) -> str:
    """The same 16 hex characters the server reports (``runlock.wire_info``)."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def _major(version: str | None) -> int | None:
    try:
        return int(str(version).split(".")[0])
    except (TypeError, ValueError):
        return None


# --- the validator --------------------------------------------------------------------


def _is(kind: str, value: Any) -> bool:
    if kind == "any":
        return True
    if kind == "null":
        return value is None
    if kind == "boolean":
        return isinstance(value, (bool, np.bool_))
    if kind == "integer":
        return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))
    if kind == "number":
        return isinstance(value, (int, float, np.integer, np.floating)) and \
            not isinstance(value, (bool, np.bool_))
    if kind == "string":
        return isinstance(value, str)
    if kind == "array":
        return isinstance(value, (list, tuple))
    if kind == "object":
        return isinstance(value, dict)
    if kind == "ndarray":
        return isinstance(value, np.ndarray)
    raise ValueError(f"unknown wire type {kind!r}")


def validate(spec: dict[str, Any], value: Any, where: str = "reply") -> None:
    """Raise ``WireError`` naming ``where`` (a dotted path) when ``value`` does not fit."""
    kinds = spec.get("type", "any")
    kinds = list(kinds) if isinstance(kinds, (list, tuple)) else [kinds]
    matched = next((k for k in kinds if _is(k, value)), None)
    if matched is None:
        raise WireError(f"{where}: expected {' or '.join(kinds)}, got "
                        f"{type(value).__name__} {_short(value)}")
    if "enum" in spec and value not in spec["enum"]:
        raise WireError(f"{where}: {value!r} is not one of {spec['enum']}")
    if matched == "ndarray" and "ndim" in spec and value.ndim != spec["ndim"]:
        raise WireError(f"{where}: expected a {spec['ndim']}-D array, got {value.ndim}-D")
    if matched == "array":
        if "length" in spec and len(value) != spec["length"]:
            raise WireError(f"{where}: expected {spec['length']} items, got {len(value)}")
        items = spec.get("items")
        if isinstance(items, list):
            for i, (item_spec, item) in enumerate(zip(items, value)):
                validate(item_spec, item, f"{where}[{i}]")
        elif isinstance(items, dict):
            for i, item in enumerate(value):
                validate(items, item, f"{where}[{i}]")
    if matched == "object":
        properties = spec.get("properties", {})
        for name in spec.get("required", ()):
            if name not in value:
                raise WireError(f"{where}: missing required field {name!r}")
        for name, field_spec in properties.items():
            if name in value:
                validate(field_spec, value[name], f"{where}.{name}")
        if spec.get("closed"):
            extra = sorted(set(value) - set(properties))
            if extra:
                raise WireError(f"{where}: undeclared field(s) {extra}")


def _short(value: Any) -> str:
    text = repr(value)
    return text if len(text) <= 60 else text[:57] + "..."


def resolve_route(route: dict[str, Any], vendor: str) -> dict[str, Any]:
    """``route`` as ``vendor`` speaks it: its ``by_vendor`` entry overrides."""
    override = (route.get("by_vendor") or {}).get(vendor) or {}
    return {**{k: v for k, v in route.items() if k != "by_vendor"}, **override}


# --- the contract with one server ---------------------------------------------------------


class WireContract:
    """What this client checks for one connected server.

    ``mode`` is ``refuse``, ``warn`` or ``off`` (``NIMBUS_WIRE_CHECK``).
    ``active`` is False for a server that predates the schema: nothing to check
    against, said once at connect.
    """

    def __init__(self, server_wire: dict[str, Any] | None, *, vendor: str,
                 schema: dict[str, Any] | None = None, mode: str | None = None):
        self.schema = schema if schema is not None else load_schema()
        self.vendor = vendor
        self.mode = (mode or os.environ.get(CHECK_ENV_VAR) or "refuse").strip().lower()
        if self.mode not in ("refuse", "warn", "off"):
            raise ValueError(f"{CHECK_ENV_VAR} must be refuse, warn or off, got {self.mode!r}")
        self.client_version = str(self.schema.get("wire_version"))
        self.server_version = (server_wire or {}).get("version")
        self.server_hash = (server_wire or {}).get("hash")
        self.active = self.mode != "off" and self.server_version is not None

    def check_connect(self) -> None:
        """Refuse a server a major version apart; warn about one with no schema."""
        if self.mode == "off":
            return
        if self.server_version is None:
            warnings.warn("the instrument server predates the wire schema (H-4): its "
                          "messages are not checked. Re-stage it: `nimbus stage-server`.",
                          WireWarning, stacklevel=3)
            return
        if _major(self.server_version) != _major(self.client_version):
            raise WireError(
                f"the server speaks wire version {self.server_version}, this client "
                f"{self.client_version}: incompatible. Re-stage the server from this "
                "checkout (`nimbus stage-server`) or check out the client that matches it.")

    def routes(self) -> dict[str, Any]:
        """The routes this vendor speaks, each with its ``by_vendor`` override applied.

        A route both servers handle has one entry; where their shapes differ
        (``identify``, ``get_screen_position``, ``get_instrument_state``) the
        entry carries ``by_vendor: {vendor: {request?, reply?}}`` (wire 1.2).
        """
        return {name: resolve_route(route, self.vendor)
                for name, route in self.schema.get("routes", {}).items()
                if self.vendor in route.get("vendors", ())}

    def check_request(self, route: str, params: dict[str, Any]) -> None:
        spec = self.routes().get(route)
        if not self.active or spec is None:
            return
        declared = spec.get("request", {})
        try:
            extra = sorted(set(params) - set(declared))
            if extra:
                raise WireError(f"{route} request: undeclared parameter(s) {extra}")
            for name, param in declared.items():
                if name not in params:
                    if param.get("required"):
                        raise WireError(f"{route} request: missing {name!r}")
                    continue
                validate(param, params[name], f"{route} request.{name}")
        except WireError as exc:
            self._fail(exc)

    def check_reply(self, route: str, data: Any) -> None:
        spec = self.routes().get(route)
        if not self.active or spec is None:
            return
        try:
            validate(spec["reply"], data, f"{route} reply")
        except WireError as exc:
            self._fail(exc)

    def _fail(self, exc: WireError) -> None:
        if self.mode == "refuse":
            raise WireError(f"{exc} (wire {self.client_version}; set "
                            f"{CHECK_ENV_VAR}=warn to continue past it)") from None
        warnings.warn(str(exc), WireWarning, stacklevel=4)
