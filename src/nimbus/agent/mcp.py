"""Authenticated loopback transport. No operator actions are registered tools.

Built on the MCP Python SDK v2 (H-3, 2026-12-01): ``FastMCP`` is now
``MCPServer``, and the HTTP transport settings (stateless, JSON replies, DNS
rebinding protection) moved from the server's constructor to
``streamable_http_app``; ``_StrictMCPServer`` keeps them on the server, so
every app it builds is the loopback-only one. v2's silent changes are pinned
by tests: the server's name and version are set (the version is empty unless
given, and decision records name the coordinator), and every tool handler is
``async`` and reaches the coordinator through ``asyncio.to_thread`` -- v2 runs
a sync handler on a worker thread, where there is no running event loop.

No tool takes the request ``Context``: through it a tool could elicit input
from the model's client (v2's multi-round-trip flow), and approval must stay
outside the model's tool surface. A test refuses any tool that asks for it.
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import logging
import os
import stat
from pathlib import Path
from typing import Annotated, Any, Literal

import jsonschema

from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.provider import AccessToken
from mcp.server.auth.settings import AuthSettings
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import Tool
from pydantic import AnyHttpUrl, BaseModel, ConfigDict, Field, create_model

from .control import AgentError, FrameParameters, ModelDeclaration, Principal, SimulatorCoordinator
from .registry import EXPERIMENTS, Experiment, Param

logger = logging.getLogger(__name__)


class DeclaredModel(BaseModel):
    """The operator's statement of which model holds this credential.

    Recorded in every decision record as declared, not verified. All optional:
    an undeclared field is archived as unavailable, never guessed.
    """

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    model_id: str | None = Field(default=None, min_length=1, max_length=256)
    endpoint: str | None = Field(default=None, min_length=1, max_length=512,
                                 pattern=r"^https?://[^\s@?#]+$")
    weights_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    prompt_version: str | None = Field(default=None, min_length=1, max_length=128)


class Credential(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, frozen=True, hide_input_in_errors=True,
    )

    name: str = Field(min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$")
    token: str = Field(min_length=32, max_length=256, pattern=r"^[a-zA-Z0-9_-]+$", repr=False)
    permissions: list[Literal["read", "acquire", "workflow"]] = Field(min_length=1, max_length=3)
    model: DeclaredModel | None = None

    def principal(self) -> Principal:
        declared = ModelDeclaration(**self.model.model_dump()) if self.model else None
        return Principal(self.name, frozenset(self.permissions), declared)


class Credentials(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)

    agents: list[Credential] = Field(min_length=1, max_length=32)


class FrameInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    sample_id: str = Field(max_length=96)
    size: Literal[64, 128, 256] = 128
    dwell_s: float = Field(default=1e-6, ge=1e-7, le=1e-5, allow_inf_nan=False)

    def parameters(self) -> FrameParameters:
        return FrameParameters(self.sample_id, self.size, self.dwell_s)


def _field(param: Param) -> tuple[Any, Any]:
    """One registry parameter as a strict pydantic field, bounds included."""
    if param.kind == "integers":
        bounds: dict[str, Any] = {}
        if param.minimum is not None:
            bounds["ge"] = param.minimum
        if param.maximum is not None:
            bounds["le"] = param.maximum
        items: dict[str, Any] = {"min_length": 1, "json_schema_extra": {"uniqueItems": True}}
        if param.max_items is not None:
            items["max_length"] = param.max_items
        default = ... if param.required else param.default
        return (list[Annotated[int, Field(**bounds)]],
                Field(default, description=param.describe(), **items))
    if param.choices:
        kind: Any = Literal[param.choices]  # type: ignore[valid-type]
    else:
        kind = {"integer": int, "number": float, "string": str}[param.kind]
    constraints: dict[str, Any] = {"description": param.describe()}
    if param.minimum is not None:
        constraints["ge"] = param.minimum
    if param.maximum is not None:
        constraints["le"] = param.maximum
    if param.kind == "number":
        constraints["allow_inf_nan"] = False
    if param.kind == "string":
        constraints["max_length"] = 96
    default = ... if param.required else param.default
    return kind, Field(default, **constraints)


def experiment_input(entry: Experiment) -> type[BaseModel]:
    """The tool's argument model, generated from the registry entry.

    The schema carries the interface's bounds so a malformed call is refused
    at the transport. Instrument ceilings are *not* in it: the coordinator
    applies them, so a refusal names the measurement behind it and is audited.
    """
    name = "".join(part.title() for part in entry.id.split("_")) + "Input"
    return create_model(  # type: ignore[call-overload]
        name,
        __config__=ConfigDict(extra="forbid", strict=True),
        **{param.name: _field(param) for param in entry.params},
    )


def load_credentials(path: Path) -> tuple[Credential, ...]:
    """Only load a small, operator-owned private regular file (POSIX)."""
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(descriptor, "r", encoding="utf-8") as stream:
        info = os.fstat(stream.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                or info.st_mode & 0o077 or info.st_size > 65536):
            raise ValueError("credentials must be an operator-owned private regular file <=64 KiB")
        # JSON mode validates lists without coercing arbitrary Python objects.
        credentials = tuple(Credentials.model_validate_json(stream.read()).agents)
    if len({a.name for a in credentials}) != len(credentials):
        raise ValueError("agent names must be unique")
    if len({a.token for a in credentials}) != len(credentials):
        raise ValueError("each agent needs its own token")
    if any("read" not in a.permissions for a in credentials):
        raise ValueError("every agent needs read permission for action status")
    for credential in credentials:
        credential.principal()
    return credentials


class _Verifier:
    def __init__(self, credentials: tuple[Credential, ...], resource: str):
        self._credentials = credentials
        self._resource = resource

    async def verify_token(self, token: str) -> AccessToken | None:
        for credential in self._credentials:
            if hmac.compare_digest(token.encode(), credential.token.encode()):
                return AccessToken(
                    token=token, client_id=credential.name, scopes=["nimbus"],
                    resource=self._resource,
                )
        logger.warning("Rejected invalid agent bearer token")
        return None


@contextlib.contextmanager
def _refusals():
    """A coordinator refusal reaches the model with its code and reason.

    v1 put any exception's text in the tool result; v2 reports only "Error
    executing tool <name>" for anything but ``ToolError`` (H-3). The model
    must still read *why* it was refused (forbidden, not_found,
    instrument_limit ...), so an ``AgentError`` becomes a ``ToolError``.
    Anything else stays a crash, its text withheld from the model.
    """
    try:
        yield
    except AgentError as exc:
        raise ToolError(str(exc)) from None


#: The server's name in the MCP handshake (v2 changed the default).
SERVER_NAME = "Nimbus simulator"


class _StrictMCPServer(MCPServer):
    """Refuses extra keys (the generated outer argument models ignore them), and
    builds only the loopback app it was configured for."""

    def __init__(self, *args: Any, http: dict[str, Any], **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._http = dict(http)

    def streamable_http_app(self, **overrides: Any):  # type: ignore[override]
        if overrides:
            raise TypeError("the Nimbus MCP app's transport settings are fixed at create_server")
        return super().streamable_http_app(**self._http)

    async def list_tools(self) -> list[Tool]:
        tools = await super().list_tools()
        for tool in tools:
            tool.input_schema["additionalProperties"] = False
        return tools

    async def call_tool(self, name: str, arguments: dict[str, Any], context: Any = None):
        tools = {tool.name: tool for tool in await self.list_tools()}
        if name not in tools:
            raise ToolError("unknown_tool: tool is not exposed")
        try:
            jsonschema.validate(arguments, tools[name].input_schema)
        except jsonschema.ValidationError as exc:
            logger.warning("Rejected invalid arguments for tool %s", name)
            raise ToolError(f"invalid_parameters: {exc.message}") from exc
        return await super().call_tool(name, arguments, context)


def create_server(
    coordinator: SimulatorCoordinator,
    credentials: tuple[Credential, ...],
    *, port: int = 8765,
) -> MCPServer:
    if not credentials or len({c.name for c in credentials}) != len(credentials):
        raise ValueError("configure unique agent credentials")
    if len({c.token for c in credentials}) != len(credentials):
        raise ValueError("agent tokens must be unique")
    principals = {c.name: c.principal() for c in credentials}
    url = AnyHttpUrl(f"http://127.0.0.1:{port}/mcp")
    from .. import __version__

    server = _StrictMCPServer(
        SERVER_NAME,
        version=__version__,
        instructions=coordinator.instructions(),
        token_verifier=_Verifier(credentials, str(url)),
        auth=AuthSettings(
            issuer_url=url, resource_server_url=url, required_scopes=["nimbus"],
            validate_token_resource=True,
        ),
        http=dict(
            host="127.0.0.1", stateless_http=True, json_response=True,
            transport_security=TransportSecuritySettings(
                enable_dns_rebinding_protection=True,
                allowed_hosts=[f"127.0.0.1:{port}"],
                allowed_origins=[],
            ),
        ),
    )

    def principal() -> Principal:
        token = get_access_token()
        if token is None or token.client_id not in principals:
            raise AgentError("unauthorized", "an authenticated agent is required")
        return principals[token.client_id]

    @server.tool()
    async def get_state() -> dict[str, object]:
        """Read fresh simulated state and remaining session scan-time limits."""
        with _refusals():
            return await asyncio.to_thread(coordinator.get_state, principal())

    @server.tool()
    async def acquire_single_frame(parameters: FrameInput) -> dict[str, object]:
        """Request one synthetic frame; requires separate local operator approval."""
        with _refusals():
            return await asyncio.to_thread(coordinator.request, principal(), parameters.parameters())

    @server.tool()
    async def list_approved_workflows() -> list[dict[str, object]]:
        """List fixed simulator workflows and their physical-effect descriptions."""
        with _refusals():
            return await asyncio.to_thread(coordinator.list_workflows, principal())

    @server.tool()
    async def describe_experiment(experiment: str = Field(max_length=64)) -> dict[str, object]:
        """Read one experiment's parameters, bounds, effects and instrument
        ceilings, or why it is withheld from agents."""
        with _refusals():
            return await asyncio.to_thread(coordinator.describe_experiment, principal(), experiment)

    @server.tool()
    async def request_workflow(
        workflow: Literal["single_frame", "preview_pair"], parameters: FrameInput,
    ) -> dict[str, object]:
        """Request a fixed synthetic workflow; requires local operator approval."""
        with _refusals():
            return await asyncio.to_thread(
                coordinator.request, principal(), parameters.parameters(),
                workflow=workflow, as_workflow=True,
            )

    # One tool per registered experiment beyond the fixed frame workflows,
    # generated rather than written, so the tool and the validator cannot
    # disagree about a parameter.
    for entry in EXPERIMENTS.values():
        if entry.id in coordinator.WORKFLOWS:
            continue
        server.add_tool(_experiment_tool(coordinator, entry, principal),
                        name=entry.tool, description=entry.describe(coordinator.profile))

    @server.tool()
    async def describe_survey(survey_id: str = Field(default="", max_length=16)) -> dict[str, object]:
        """Read your particle survey (latest if survey_id is empty): its numbered
        particle table, and whether it is still usable."""
        with _refusals():
            return await asyncio.to_thread(coordinator.describe_survey, principal(), survey_id)

    @server.tool()
    async def get_action_status(action_id: str) -> dict[str, object]:
        """Read only your own action status, the archive URIs of its runs and
        each run's result summary."""
        with _refusals():
            return await asyncio.to_thread(coordinator.get_action, principal(), action_id)

    @server.tool()
    async def cancel_action(action_id: str) -> dict[str, object]:
        """Cancel only your own unstarted action; never interrupts a running scan."""
        with _refusals():
            return await asyncio.to_thread(coordinator.cancel, principal(), action_id)

    return server


def _experiment_tool(coordinator: SimulatorCoordinator, entry: Experiment, principal):
    import inspect

    model = experiment_input(entry)

    async def tool(parameters) -> dict[str, object]:
        with _refusals():
            return await asyncio.to_thread(
                coordinator.request_experiment, principal(), entry.id,
                parameters.model_dump(),
            )

    tool.__name__ = entry.tool
    tool.__signature__ = inspect.Signature(  # type: ignore[attr-defined]
        [inspect.Parameter("parameters", inspect.Parameter.POSITIONAL_OR_KEYWORD,
                           annotation=model)],
        return_annotation=dict[str, object],
    )
    tool.__annotations__ = {"parameters": model, "return": dict[str, object]}
    return tool
