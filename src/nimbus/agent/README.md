# Simulator-only agent interface

This first milestone exercises the agent boundary **without connecting to a
microscope**. It is not a hardware safety certification. The existing
companion and vendor RPC surfaces are not reused or exposed.

## Architecture and model independence

Nimbus, the agent application and the model provider have separate roles:

```text
Trusted control PC
+---------------------------------------------------------------+
| Scientist request                                             |
|        |                                                      |
| Agent application / replaceable orchestrator                  |
|   - Model connector <--- HTTPS -------------------------------+---> GWDG /
|   - Planning and tool-call handling                           |     other provider
|        |                                                      |     (inference only)
|        +--- Local MCP ---> Nimbus MCP adapter                  |
|                                  |                            |
|                           Shared coordinator <--- Independent |
|                                  |                operator    |
|                           Approved workflow       approval    |
|                                  |                            |
|                           One mock client                     |
+----------------------------------+----------------------------+
                                   |
                            Mock microscope
                      (real hardware is disabled)
```

A locally hosted model replaces the outbound provider connection. In the GWDG
API arrangement, GWDG performs inference only: it does not run Nimbus, approve
actions or connect to the microscope. The local application forwards permitted
tool proposals to Nimbus and returns filtered results to the model.

| Responsibility | Owner |
|---|---|
| Interpret the scientist's request and propose a plan | Model and agent application |
| Select a provider, manage conversation and handle tool calls | Agent application / orchestrator |
| Authenticate callers and enforce permissions | Nimbus MCP adapter and coordinator |
| Validate parameters, approval, preparation and shared budgets | Nimbus coordinator |
| Execute approved steps, serialize operations, clean up and audit | Nimbus instrument workflow and coordinator |
| Authorize an exact acquisition request | Independent local operator |

An **agent workflow** decides what to propose next. An **instrument workflow**
is deterministic Nimbus code that carries out an approved operation. The model
may select a permitted workflow and propose parameters; it cannot replace the
workflow's internal steps or grant itself execution permission.

Changing a compatible model requires changing the application's model URL,
model ID and provider credential, not Nimbus's MCP interface or safety policy.
Changing the orchestrator requires a compatible MCP client. These are separate
forms of portability: MCP standardizes tool access, but does not guarantee that
every model supports reliable tool calling.

The current [small model application](../agent_app/README.md) provides one
terminal request per invocation, defaults to read-only tools and supports
OpenAI-compatible Chat Completions tool calling. It is not yet a multi-agent
planner or durable orchestrator. Model credentials and Nimbus MCP credentials
remain separate; the MCP token is not sent to the model.

Future planning, analysis and acquisition agents may use different MCP
interfaces, but all instrument-changing interfaces must share one coordinator
and instrument ownership authority. Analysis of saved data can remain separate.
For future hardware support, the mock client would be replaced by an approved
hardware execution path to the vendor control server; that path is not enabled
by this milestone.

## Install and start on the trusted control PC

This milestone supports a macOS/Linux operator terminal. Windows operator
approval and real hardware support are deliberately deferred.

```bash
conda activate nimbus
pip install -e ".[dev,mcp]"     # the MCP Python SDK v2 (mcp>=2.3,<3), Python >= 3.11
pip install -e ".[analysis,plot]"   # particle requests: detection, and the operator's survey image
```

Without `analysis` a particle request is refused with `capability_unavailable`;
without `plot` the console prints the particle table but no image.

Create a private credentials file **outside the repository**. Each agent gets
a separate token generated with `secrets.token_urlsafe(32)`, never a sample
token copied from documentation. Example structure (replace the placeholders):

```json
{
  "agents": [
    {
      "name": "planner",
      "token": "<unique randomly generated token of at least 32 characters>",
      "permissions": ["read", "acquire", "workflow"],
      "model": {
        "model_id": "<the provider's exact model id>",
        "endpoint": "http://127.0.0.1:8080/v1",
        "prompt_version": "<your label for the system prompt in use>"
      }
    },
    {
      "name": "observer",
      "token": "<a different randomly generated token>",
      "permissions": ["read"]
    }
  ]
}
```

Agent names use ASCII letters, digits, `_` or `-`; `operator` is reserved.
Tokens must be URL-safe strings of 32-256 characters. Malformed credential
errors omit input values to keep tokens out of diagnostic logs.

`model` is optional and is the operator's statement of which model holds the
token: `model_id`, `endpoint`, `weights_sha256` (64 hex characters, for a
local model) and `prompt_version`. An MCP server cannot see who is calling
it, so these are archived as *declared, not verified*; anything left out is
archived as unavailable, never guessed.

```bash
chmod 600 /private/path/nimbus-agents.json
nimbus agent-simulator --credentials /private/path/nimbus-agents.json \
    --directory /private/path/new-simulator-session
```

The session directory must not exist. The audit log and the runs are placed
there, under directory permissions `0700`: each approved request runs the real
experiment entry point (`run_single_frame`, `run_point_eds`, `run_lut_4dstem`
…) on the simulated microscope, archived under `<session>/runs/` as a
NeXus/NXem `acquisition.nxs` with its preview and manifest — the same record a
script produces. The simulated microscope is a `DetectorMockMicroscope` (the
HAADF moves in and out, as on the F200) over a phantom of particles, so a
survey finds particles and 4D-STEM has a camera. A simulated run is never
deposited into a catalogue configured on the machine.

Each archive also says **why it exists**: a decision record under
`entry/nimbus/decisions/decision_<action id>` (an `NXcollection`), written
before the frame is acquired, so a failed run carries it too. It holds what
the coordinator observed (the requesting tool and its validated arguments,
the options that principal was offered, the state it last read, by hash and
in full, the registry version, and who approved and when), the declared
model, and an explicit `unavailable` with a reason for what the coordinator
cannot see. The operator's chat message is one of those: it never reaches the
coordinator. There is no rationale field. A workflow writes the same decision
into each of its runs, with the frame index. Read records back with
`nimbus.agent.decision.read_decisions(path)`. Set `NIMBUS_OPERATOR` (or
`nimbus login`) before starting, or the approval is recorded without a name.

Run in a local interactive terminal;
unattended startup is refused. Exit the operator console with `quit` or EOF to
stop the server. Do not pipe LLM output into the operator terminal.

**Or approve in a pop-up window** (`--approval-window`), which frees the
terminal: the server's log goes to `<session>/server.log`, so the simulator
can run in the background of the terminal the chat runs in:

```bash
nimbus agent-simulator --credentials /private/path/nimbus-agents.json \
    --directory /private/path/new-simulator-session --approval-window &
nimbus agent-chat --allow-simulator-acquisition …
```

The window belongs to the simulator process, not the chat: nothing the model
or the chat application can reach can press it. Quit stops the simulator. It
needs a display and Python's tkinter; without one it refuses to start (before
the session directory is created) and the console is the way to approve.

Point each MCP client at `http://127.0.0.1:8765/mcp`, using Streamable HTTP and
`Authorization: Bearer <that agent's token>`. These are pre-provisioned local
bearer credentials, not an OAuth issuance/login service. Clients must support
supplying this header. The service is loopback-only, rejects foreign Host and
Origin headers and does not offer a remote binding option. Do not forward the
port. Restart with new credentials to revoke a token.

Bearer permissions are a transport boundary, not an OS sandbox. A process with
arbitrary code execution under the operator's account may read its files or
interfere with its terminal. Keep agents away from the credentials file,
operator terminal and instrument network; hardware deployment will require
appropriate account/process isolation as well as these policy checks.

**One server process per simulator session.** All agent connections share its
one coordinator and client. Do not start a separate server for every agent:
separate processes have separate simulators and budgets, not shared ownership.
Future adapters must use the same coordinator, not construct instrument clients.

For a small, provider-swappable MCP client application, see
[the model application guide](../agent_app/README.md). It uses this interface
unchanged, defaults to read-only tools and has no operator approval authority.

## Small tool surface

| Tool | Permission | Behavior |
|---|---|---|
| `get_state` | `read` | Fresh scalar simulated state and remaining budget |
| `acquire_single_frame` | `acquire` | Create a pending single-frame request |
| `list_approved_workflows` | `read` | List what this agent may request (parameters, effects, instrument limits, which tool to call) and what is withheld, with the reason |
| `describe_experiment` | `read` | One experiment's full registry entry, or why it is withheld; reads nothing from the instrument |
| `request_workflow` | `workflow` | Create a pending `single_frame` or two-frame `preview_pair` |
| `request_point_eds` | `acquire` | Create a pending point EDS: survey, beam parked, one spectrum |
| `request_eds_map` | `acquire` | Create a pending native EDS map over a rows x cols grid |
| `request_particle_survey` | `acquire` | Create a pending survey that finds particles, for `4dstem` or `eds` |
| `describe_survey` | `read` | Read one of that agent's surveys (the latest by default): its numbered particle table and whether it is still usable |
| `request_particle_eds` | `acquire` | Create a pending EDS spectrum at each chosen particle of an `eds` survey |
| `request_particle_4dstem` | `acquire` | Create a pending 4D-STEM scan over each chosen particle of a `4dstem` survey (simulator only) |
| `get_action_status` | `read` | Read only that agent's action, with each run's result summary |
| `cancel_action` | `read` | Cancel only that agent's unstarted action |

Every agent requires `read` permission. Identity comes from the verified bearer
token, never from tool arguments. There is no approval, takeover, arbitrary
workflow, Python, stage, optics or vendor-call tool.

Frame requests use a single strict `parameters` object:

```json
{
  "parameters": {
    "sample_id": "fkf-au-20261008-01",
    "size": 128,
    "dwell_s": 0.000001
  }
}
```

Shapes are square with sides 64, 128 or 256. Dwell is finite and between
`1e-7` and `1e-5` seconds. Unknown fields, wrong types and invalid sample IDs
are rejected. A workflow additionally supplies its fixed `workflow` ID.
Tools return structured status with `simulation: true`; acquisition requests
return `pending`, **not a successful acquisition**.

### The experiment registry

What an agent may request is `nimbus.agent.registry.EXPERIMENTS`: one entry
per experiment, holding its entry point, parameters with bounds, required
instrument methods, physical effects, reversibility class and permission. The
`request_*` tools are generated from it, so a tool and the validator cannot
disagree about a parameter. Every run goes through `archived_run` and carries
its decision record.

Limits come in two kinds, kept apart:

- **Bounds** are this interface's policy and are in the tool schema, the same
  on every instrument. A 5 s map dwell is refused at the transport.
- **Instrument ceilings** come from the session's limits profile
  (`--profile`, default `jeol-f200`, the instrument the simulator stands in
  for) and name the measurement behind them. On the F200 a map dwell is at
  most 0.09 s, because FEMTUS accepts more and then collects nothing. A
  refusal says so, and is audited with the code `instrument_limit`.

A profile only narrows the bounds. The shared experiment layer still imposes
no vendor ceiling on scripts; this applies to agents only.

Point EDS takes its position as fractions of the survey field from the centre
(`row_fraction`, `col_fraction` in [-0.95, 0.95]). On the simulator they are
converted with the mock's fixed 1 nm pixel; a hardware adapter will need the
survey's real calibration. Diffraction, tilt series, the closed particle loop
and the nanobeam alignment are withheld and listed with their reasons.

### Particle workflows

The particle notebooks (`examples/particle_4dstem.ipynb`,
`examples/particle_eds.ipynb`) as two requests, each approved:

1. **`request_particle_survey`** (`sample_id`, `purpose` = `4dstem` or `eds`,
   survey size and dwell, detection threshold). One archived HAADF survey,
   then particles found on it. `purpose` sets the scan route: a `4dstem`
   survey goes through the external scan controller, whose pixels a 4D-STEM
   scan addresses; an `eds` survey through the microscope's own raster. The
   result is a `survey_id` and a numbered particle table (position as field
   fractions, radius, and for 4D-STEM the largest square scan each box takes).
2. **`request_particle_eds`** (`survey_id`, `particles`, `eds_dwell_s`) or
   **`request_particle_4dstem`** (`survey_id`, `particles`, `scan_points`,
   `ed_exposure_s`): one archived run per chosen particle, at most 10.

The coordinator keeps each survey for the agent that asked for it. A request
naming a survey is refused if it is another agent's (`unknown_survey`), was
taken before an ownership change or more than 30 minutes ago
(`stale_survey`), is for the other purpose (`wrong_survey`), lacks a named
particle (`invalid_parameters`), or a particle's box is smaller than the scan
(`not_scannable`). Each per-particle run archives what the notebook's
`decision` cell does — the survey's own run id, the detection settings, every
particle found, the ones confirmed and its order — under `caller` in
`entry/nimbus/run_parameters`, beside its decision record. A 4D-STEM particle
that cannot be registered to the survey is skipped before any pattern and
reported as `skipped: registration`, not as a failure.

The model is told to show the scientist the table and let them choose; the
operator then checks the choice on the survey image before approving (below).
Particle 4D-STEM is **simulator only** (`hardware_gate`): the camera's safe
dose is not yet checked on hardware.

The session's beam-time budget defaults to 120 simulated seconds: a 16×16 map
at the F200's 90 ms ceiling with four sweeps, plus a survey. Change it with
`--max-scan-seconds`; particle 4D-STEM needs more (a 10×10 particle is about
100 s at the F200's ~1 s per point). It is a scan-time estimate, not a dose.
A request the remaining budget cannot cover is refused when it is made, before
anyone is asked to approve it.

### What the model is told

An MCP client receives the server's `instructions` when it connects. Nimbus
generates them (`nimbus.agent.grounding`) from the same registry entries,
limits profile and session limits the coordinator enforces:

- that the session is a simulation, and how approval, polling and the budget
  work;
- each experiment and the exact tool that requests it;
- each instrument ceiling with the measurement behind it;
- what is withheld, and why;
- the refusal codes and what each means;
- to ask the scientist for a missing required value rather than choose one,
  and to report a refusal rather than work around it.

The text is not written by hand and is not taken from the project's
documentation, which is written for people, changes on its own schedule and
would be sent to the model provider. A changed bound, ceiling or budget
changes the text and the registry version together, and the tests check that
every tool and refusal code it names is real. It describes the controls; it is
not one of them. A model that ignores it is refused the same way.

`describe_experiment` gives one entry in full when the model needs it, so
the description itself stays short (about 4,500 characters).

## Operator approval and deterministic controls

1. Run `pending` in the local operator console.
2. Run `approve <action_id>`. The console displays the exact normalized request.
   For a particle request it also prints the survey's particle table with the
   chosen particles (and their scan boxes at the requested size), and writes
   the survey image with them marked to `<session>/overlays/`. This is where
   the choice is confirmed, as the notebook's `CONFIRMED` cell did.
   `--open-images` opens each image as it is written.
3. Type its full ID again to confirm.
4. The agent polls `get_action_status`; successful completion returns the
   `file://` URIs of the archived `acquisition.nxs` files and each run's result
   summary, never array data in the model context. After a survey completes,
   the console prints its table and image too.

With `--approval-window` each request opens its own window instead: the
exact request, its effects, its runs and beam time against what the session
has left, the seconds before the approval expires, and for a particle request
the survey image and table with the chosen particles marked. **Approve** can
be pressed only after a moment and is never the default button, so a keypress
meant for the chat approves nothing (the console's second typing of the ID
does that job). **Reject** declines it; closing the window does too. After
Approve the window shows the outcome: the runs, or why it did not run. A
rejected request is final, audited as `rejected`, and the model is told so.

Approval is bound to the immutable principal, parameters, workflow and ownership
epoch. It expires 60 seconds after request creation and is consumed once.
`invalidate` advances the ownership epoch and rejects all pending actions.
Capability and prepared-state checks run immediately before execution.
Whole workflows execute on one client thread without interleaving. The
coordinator's lock is not held while a run executes, so status and survey
reads answer during a long run; anything that needs the instrument waits for
the one execution thread.

The shared session permits at most 20 frames and 120 seconds of **simulated scan
time** (each experiment's estimate, e.g. `size * size * dwell_s` for a frame, summed across agents). These are not measured
dose limits or wall-clock deadlines. The full workflow budget is charged before
execution and is not refunded after failure. Up to 32 requests can be pending;
256 action records per session bound memory. An operator intentionally starting
a new session creates fresh simulator budgets.

The beam is simulated; cleanup commands blanking and verifies the mock's
read-back. Unconfirmed cleanup or audit failure disables new actions. Never
automatically retry a failed/uncertain physical action in a future hardware
adapter. Cancellation is only for unstarted work, not an emergency stop.

Audit decisions and outcomes are appended to `audit.jsonl`, flushed and fsynced.
Agent tokens are not written there. The journal is durable but **not
tamper-proof against the local operator**. Protocol/authentication/schema
rejections are reported through MCP/transport errors and server logs; the
coordinator journal records accepted requests and policy/execution decisions.
After interruption, an `execution_started` without a terminal outcome is
uncertain; the service does not resume or retry it. An artifact alone is not
proof of workflow completion. Synthetic arrays are not archived as NXem.

## Verification and next boundary

```bash
pip install -e ".[dev,mcp,agent-app,nxem,analysis,plot]"
python -m pytest -q tests/test_agent*.py
```

Core tests need no MCP SDK; transport tests skip without the optional extra.
**CI does not allow that skip:** `.github/workflows/agent.yml` installs every
extra the agent tests use, checks the SDK is v2, runs the agent suite on
Python 3.14 and fails if any agent test is skipped, so a broken install cannot
pass as green.

**Built on the MCP Python SDK v2** (2026-12-01). Its silent changes are pinned
by `tests/test_agent_mcp_v2.py`: the handshake names the server and its
version; every tool is `async` (v2 runs a sync handler on a worker thread);
**no tool takes the request `Context`**, so a tool cannot elicit input from
the model's client and approval stays outside the model's tool surface; a
coordinator refusal reaches the model with its code (`forbidden`,
`not_found`, `instrument_limit`) because v2 hides the text of any other
exception; and the loopback transport settings cannot be overridden.
The CLI integration test starts a temporary loopback service, verifies it is
responsive, initializes a real MCP client, confirms an action through a local
terminal and stops the service.
They cover authentication, permissions, strict schemas, approval replay and
expiry, stale ownership/prepared state, fail-closed capabilities, cumulative
budgets, cross-agent isolation, workflow serialization, cleanup and audit faults.

Before hardware support, add site-approved workflows and policies, instrument
ownership leases/fencing, independent operator authentication, preparation
fingerprints, verified hardware blanking, calibrated exposure accounting, safe
artifact access and isolation from all alternative instrument-control routes.
Do not substitute the simulator's checks for hardware interlocks.
