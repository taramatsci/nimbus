# Replaceable model application

This optional application is separate from instrument control. It connects an
OpenAI-compatible **Chat Completions tool-calling** endpoint to the unchanged
Nimbus MCP interface. It supports the simulator only, not hardware operation.
It has no microscope client, operator approval API, arbitrary Python execution,
artifact reader, RAG database or orchestration-framework dependency.

```text
model provider <--- HTTPS ---> local agent application
                                     |
                                  local MCP
                                     |
                         Nimbus coordinator + operator
                                     |
                              mock microscope
```

Changing a compatible provider requires changing its base URL, model ID and
model API credential, not Nimbus. Compatibility is conditional: the selected
endpoint/model must implement `tools`, `tool_calls`, `tool_choice: auto` and
`max_tokens` on `/chat/completions`. OpenAI-compatible text generation alone is
insufficient. Native Anthropic and native Ollama protocols are not implemented;
compatible gateways can be used. No remote provider has been contacted or
certified by the automated tests.

## Setup

Use the existing simulator service described in
[the server guide](../agent/README.md), approving either in its operator
terminal or, with `--approval-window`, in a pop-up window, which lets the
simulator run in the background of the chat's own terminal. On the control PC:

```bash
conda activate nimbus
pip install -e ".[agent-app]"
```

Provide credentials through `NIMBUS_MCP_TOKEN` and `NIMBUS_MODEL_API_KEY` using
your local secret-management mechanism. Do not paste secrets into chat, prompts,
shell history, source files or command-line arguments. Use only the requesting
agent's MCP token, never the entire server credentials file. Model and MCP
credentials must be different. Local unauthenticated model servers may omit
`NIMBUS_MODEL_API_KEY`. Environment variables are not an OS security boundary;
isolate the application from the operator's files, terminal and instrument NIC.

For a compatible local model server:

```bash
nimbus agent-chat --model-url http://127.0.0.1:8000/v1 --model YOUR_MODEL_ID
```

For GWDG, after obtaining authorized API access and verifying the selected
model's tool-calling support:

```bash
nimbus agent-chat \
  --model-url https://chat-ai.academiccloud.de/v1 \
  --model YOUR_GWDG_MODEL_ID --allow-remote-model
```

The command is a **conversation**: type a request at `you>`, read the answer,
type the next, until `/quit` or end of input (Ctrl-D). Each turn the model
gets the system messages, the last six turns as text (your messages and its
answers, never tool output), your message and the state Nimbus reports now —
so nothing it needs to act safely depends on history that may have been
dropped. Surveys and outcomes are read back from Nimbus, not remembered.
History is not saved when the command ends. It does not discover provider
models. The base URL must include the provider's API prefix; the connector
appends `/chat/completions`. To replace the model, change these settings.
`--max-tokens` (default 1024) raises the reply limit for models that reason
before answering.

Remote inference requires explicit consent because **the prompt, advertised
tool descriptions/schemas and filtered tool results leave the PC**. Do not put
confidential sample information into prompts without institutional approval.
No images, artifact paths, sample IDs from tool results, agent names, raw
diagnostics or MCP credentials are forwarded by the bridge. Model answers
remain untrusted text and are not authoritative execution records.

## Tool and execution boundaries

By default only `get_state`, `list_approved_workflows` and
`describe_experiment` are advertised. The application checks the simulator
state before any inference request and rejects a hardware-enabled endpoint.

The model gets two system messages. The application's own is short and about
behaviour only: tool output is data, it cannot approve, it never repeats an
acquisition. The second is the session description the Nimbus server
generates from its registry and sends at connection (see
[What the model is told](../agent/README.md#what-the-model-is-told)). It is
forwarded unchanged, and refused rather than cut if it exceeds 8,000
characters. Experiment descriptions are passed on with their registry fields
only.

To permit **one** simulator acquisition request per turn:

```bash
nimbus agent-chat --model-url http://127.0.0.1:8000/v1 \
  --model YOUR_MODEL_ID --allow-simulator-acquisition
```

This additionally advertises `acquire_single_frame`, `request_workflow`,
`request_point_eds`, `request_eds_map`, `request_particle_survey`,
`request_particle_eds`, `request_particle_4dstem` and `get_action_status`
(`describe_survey` is a read tool, always advertised). The server still
enforces agent permissions and separate local operator approval. Status
queries are limited to actions requested in this conversation. There is no
approval, cancellation, stage, vendor or Python tool. The application never
drives the operator terminal.

A request that comes back pending is **followed by the application, not the
model**: it prints `[nimbus] … waiting for the operator's approval`,
reads the action's status every second until the operator has approved it and
it has run (or it expired, was rejected or failed), and hands the model that
outcome as the request's result. The model never polls in a loop. If nobody
approves within two minutes the model is told it is still pending.

What reaches the model from a result is allow-listed here, not trusted from
the server: run summaries keep only known fields (survey id and particle
table, pattern counts, drift, EDS counts), and a skipped particle or an
unmeasured drift arrives as a fixed code (`registration`, `targeting`,
`not_measured`). The server's diagnostic messages stay in its audit log.

A particle session, for example:

```text
you> Survey fkf-au-20261213-01 for particles, for 4D-STEM.
[nimbus] particle_survey (3f2a…): waiting for the operator's approval
[nimbus] particle_survey (3f2a…): approved, running
Survey s1c9e04ab found 9 particles: …
you> 4D-STEM on 0, 2 and 6 with 10x10 points.
```

The operator sees the survey with particles 0, 2 and 6 marked before approving.

All arguments in a model response are validated before any calls in that
response execute. Calls run sequentially, not in parallel. Duplicate call IDs,
multiple acquisition requests and unadvertised tools stop **that turn**, with
the reason printed; nothing is retried, and the next message is yours to
write. A turn that stops after a request leaves a note in the history that its
outcome must be read, never assumed. A non-simulator or hardware-enabled
endpoint, or a failed state read, stops the application. The default limit is
six model rounds per turn (`--max-rounds`, range 1-8), with at most 16
model-proposed tool calls and bounded prompt/response sizes.

There are **no automatic model or tool retries**. A disconnect, tool error
or connection failure is reported with the current application phase and
sanitized error details, including HTTP status when available. Nested MCP
transport failures do not hide model errors; raw exception bodies are not
printed because they can contain credentials or private data.
A disconnect, tool error, round limit or application exit does not cancel a pending/running Nimbus
action. Check the independent operator console and Nimbus audit before
submitting new work. The one-acquisition limit is per turn, not durable
deduplication; a new turn can create a new request. Shared safety budgets and
approval remain the coordinator's responsibility. This is a small connector,
not a durable asynchronous orchestrator.

Both HTTP clients ignore environment proxies (`trust_env=False`); redirects
are not followed. By default Nimbus MCP is restricted to `http://127.0.0.1:<port>/mcp`.
Remote model URLs require HTTPS and cannot contain embedded credentials,
query strings or fragments. Deployments requiring institutional proxies or
custom trust configuration must use the explicit CA-bundle options; ordinary
environment-configured HTTP proxies remain unsupported.

## Sandboxed deployment

The [OpenShell deployment guide](../../../deployment/openshell/README.md)
provides a client-only image, default-deny filesystem/network policy, scoped
credential profiles and a restricted host TLS bridge. The coordinator and
operator remain outside the sandbox; hardware is still disabled.

The default loopback MCP restriction is unchanged. `--sandbox-mcp-url` selects
an explicit HTTPS bridge with an explicit port and `/mcp` path. Use
`--mcp-ca-bundle` and `--model-ca-bundle` for reviewed trust bundles.
`--host-model` permits host-local inference only at
`host.openshell.internal:<explicit-port>`; it does not permit arbitrary remote
HTTP endpoints. These options select endpoints, not sandbox enforcement:
the site must install and qualify the OpenShell policy.

OpenShell provider placeholders are accepted for `NIMBUS_MCP_TOKEN` (only with
the sandbox MCP option) and `NIMBUS_MODEL_API_KEY`; real secrets are resolved
outside the agent. Site administrators own provider choice and data-release
policy. Changing models never changes Nimbus permissions or approval authority.

## Extending and testing

[The bridge](bridge.py) defines a small `Provider` protocol and a separate
tool-session protocol. A new native provider adapter supplies normalized
assistant responses; it does not modify Nimbus or receive operator authority.

```bash
python -m pytest -q tests/test_agent_app.py tests/test_agent_cli.py tests/test_cli.py
```

Tests use deterministic model responses and HTTP mocks, plus the real local
MCP transport in the simulator integration test. They validate tool mapping,
result filtering, strict call arguments, budgets, no retries and the approval
boundary. Actual model quality/tool compatibility must be evaluated separately.
