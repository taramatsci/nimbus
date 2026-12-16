# Deploying nimbus

Everything a site needs to configure once, and everything that has to happen on
a microscope PC. Split out of `README.md` on 2026-09-27 to keep that file
readable; the content is unchanged.

- **`README.md`** — what the package is, and a first archive in five minutes.
- **`llm.md`** — architecture, the abstractions, and the invariants that must
  not be "simplified". Written for an agent reading the repository cold, and
  equally useful to a person.
- **`SAFETY.md`** — routines needing a scientist present, and the calls the
  abstraction deliberately does not expose.

---

## Site configuration — once per installation

**Nothing is edited in the source tree.** Every site value comes from the
environment or from a file the lab owns. Three institutions run this package
from one `main`, so a site setting committed here is a setting imposed on
everyone else — and a site setting left uncommitted is a working tree that
conflicts on every `git pull`.

### Required

| Variable | What it is |
|---|---|
| `NIMBUS_DATA_ROOT` | Where runs are written. Experiments **refuse to start** without it |
| `NIMBUS_MICROSCOPE_HOST` | The microscope PC's address. `--host` overrides it |
| `NIMBUS_MATERIALS_FILE` | The lab's material vocabulary. See below |

### Who and where

| Variable | What it is |
|---|---|
| `NIMBUS_INSTITUTE_CODE` | Short code for the organisation, e.g. `lbl`. Becomes the first field of every sample identifier it mints. Defaults to `fkf` |
| `NIMBUS_INSTRUMENT_LOCATION` | Where the microscope physically stands, free text. Written to NXem's `NXem_instrument/location` |
| `NIMBUS_OPERATOR` | The person at the microscope, as they would write their name |
| `NIMBUS_OPERATOR_ORCID` | Their ORCID. Preferred over a local id, which no one outside the institute can resolve |
| `NIMBUS_OPERATOR_ID` | A local short id. Setting it groups runs per person under the data root; unset keeps the flat layout |

On a shared control PC the operator is usually set per session rather than in a
profile — `nimbus login` records who is at the microscope, `nimbus logout` ends
it — so the three variables above are the fallback for a single-user machine.
| `NIMBUS_USERS_FILE` | The lab's user list. Defaults beside the material list |

### Measured site files

Written by `nimbus` commands, not by hand. All default to sitting beside the
material list, so a site that set `NIMBUS_MATERIALS_FILE` needs no more:

| Variable | Written by |
|---|---|
| `NIMBUS_ED_CALIBRATION_FILE` | `nimbus ed-calibration` — measured reciprocal calibrations |
| `NIMBUS_CAMERA_LENGTHS_FILE` | `nimbus camera-lengths discover` — the instrument's camera-length table (JEOL) |

### Catalog, when deposition is configured

| Variable | What it is |
|---|---|
| `NIMBUS_CATALOG_HOST` | The catalog instance. Unset means no catalog, and acquisitions still run and archive |
| `NIMBUS_CATALOG_PAT` | Access token |
| `NIMBUS_CATALOG_EXTERNAL_BASE_URI` | Base URI for payloads held outside the catalog |
| `NIMBUS_COMPANION_TOKEN_FILE` | Shared secret for the companion web app |

```bash
export NIMBUS_DATA_ROOT=/scratch/nimbus_data
export NIMBUS_MICROSCOPE_HOST=<the microscope PC on the private link>
export NIMBUS_MATERIALS_FILE=/srv/nimbus/materials.txt
export NIMBUS_INSTITUTE_CODE=lbl
export NIMBUS_INSTRUMENT_LOCATION="Molecular Foundry, LBNL, Berkeley CA"
```

**There is deliberately no default for the data root or the microscope host.**
No address or path is correct at more than one installation, so a baked-in one
is wrong everywhere except the machine it was written on — and it publishes the
network layout of whichever lab shipped it.

The data root refuses rather than falling back for a sharper reason: a wrong
microscope address fails immediately, whereas a wrong or absent data root
*succeeds*. The run completes, the files are written, and the mistake surfaces
when somebody cannot find their data. Refusing is the cheaper failure.

`NIMBUS_INSTITUTE_CODE` does have a default, `fkf`, only so an existing
installation keeps working. Set it. It is validated at import, so a malformed
one fails immediately rather than after a run has minted identifiers the
catalog will refuse.

**Installing a new microscope changes none of this** — that is a new client
subclass (see `microscopes/tfs/themis.py` for the pattern), not configuration.

### Where a sample was prepared, and where it was measured

These are different facts and the archive records both.

| | |
|---|---|
| **Prepared** | the sample id's first field, e.g. `fkf-au-20260903-01` |
| **Measured** | `NIMBUS_INSTITUTE_CODE` at the machine that ran the acquisition |

A specimen prepared at one institute and measured at another is ordinary, so a
sample id whose prefix differs from this site's code is **accepted** — it is
correct, and refusing it would be wrong. nimbus says so once per run:

```
[NOTE] sample id says 'fkf'; this site is 'lbl'. Correct if the specimen was
prepared elsewhere — otherwise the archive will name the wrong institute.
```

which is there to catch the other case: a typo or a copy-pasted identifier
attributing an archive to an institute that does not exist.

In the archive:

```
entry/sample/identifier_sample          fkf-au-20260903-01
entry/nimbus/measured_at_institute      lbl
entry/measurement/instrument/location   Molecular Foundry, LBNL, Berkeley CA
```

Identifiers already minted keep their original code. They were prepared at that
institute; do not retrofit them.

### The material vocabulary

One material per line, as `<token>: <element symbols>`:

```
# nimbus material vocabulary
au: Au
autetorpedos: Au Te
steel:
```

The elements become `sample/atom_types`, which **NXem requires** — nothing else
can supply it, so registering a material without them produces archives that
fail validation days later. Managed with:

```bash
nimbus materials add autetorpedos --elements Au Te
nimbus materials list
```

`--elements` is required. A material with no honest formula — an alloy of
varying grade, a test specimen — takes `--no-elements`, which writes a bare
trailing colon: the record that somebody considered it and decided, as opposed
to an older entry that predates the requirement.

The list lives in a file rather than in this repository because it is
effectively unbounded and belongs to the lab. It used to be a constant here,
and adding a material meant either a dirty working tree that conflicted on
every `git pull` or a commit that made one lab's materials everyone's.

Sample identifiers are `<institute>-<material>-<yyyymmdd>-<nn>`, e.g.
`fkf-tio2-20260808-01`, where the date is the sample's *preparation* date.
Sub-samples append a suffix — `-l3` for a lamella, `-g2` for a grid.

Each run lands at `<NIMBUS_DATA_ROOT>/[<operator>/][<session>/]<sample_id>/<run_id>/`.
After `nimbus login username=<you> walltime=<h>`, `<operator>` is your username
and `<session>` is `session-YYYYMMDDTHHMM`, the login's start time in UTC: one
folder per booking, holding every run of it and the guided-session files
(`nbd-session/`). Without a login there is no session level; with only
`NIMBUS_OPERATOR_ID` set there is an operator folder and no session level.

```
<NIMBUS_DATA_ROOT>/tpm/session-20261120T0931/
    nbd-session/                    session.json, decisions, frames
    fkf-au-20261120-01/
        run-20261120T101500-ab12cd/
```

Each run directory holds:

```
store.zarr/         resumable working store
acquisition.nxs     the archive
preview.png         quick look, with a scale bar where there is a pixel size
run.json            enumerable without opening HDF5
```

One directory per acquisition, not per sample — a run is the unit of
provenance, and appending a second acquisition to the first would leave one
`run.json` describing two different sets of lens conditions.

## Two machines, one isolated link

The reference deployment is a **control PC** bridging an air-gapped microscope
PC to the institute network:

```
  microscope PC  (Windows)                 control PC  (Linux)
  ┌────────────────────────┐               ┌─────────────────────────────┐
  │ vendor stack:          │               │ nimbus (full install)       │
  │   JEOL   PyJEM, FEMTUS │   private     │ experiments, NXem, catalog  │
  │   TFS    TIA via COM   │   ethernet    │                             │
  │                        │◄──────────────┤ NIC 1  static, no gateway   │
  │ server.py + runlock.py │  :7002 JEOL   │                             │
  │ pyzmq, numpy           │  :7001 TFS    │ NIC 2 ──► institute network │
  │                        │               │          Kadi, MinIO        │
  │ NO route to the        │               └─────────────────────────────┘
  │ institute network      │
  └────────────────────────┘
```

Why this shape: the microscope PC keeps a vendor-supported, unpatched software
stack and never sees the institute network, while the control PC — which can be
updated, backed up and reinstalled freely — does the archiving and deposition.
Only the control PC needs a full nimbus install.

### Installing on the microscope PC

Nothing is installed there — not nimbus, and nothing into the vendor's Python.
The server travels as files and runs off `PYTHONPATH`, so the machine is left
exactly as it was and there is nothing to roll back. That matters more than it
sounds: these are machines running an unpatched, vendor-supported stack that
nobody is allowed to disturb.

**The two instruments differ in six details and nothing else.** `stage-server`
knows them; you declare the machine.

| | JEOL (JEM-F200) | TFS (Themis) |
|---|---|---|
| vendor stack | PyJEM, FEMTUS | TIA over COM (`comtypes`) |
| Python | Miniconda env | portable **WinPython** |
| launcher checks | `zmq`, `PyJEM` | `zmq`, `comtypes` |
| launcher | `start-jeol-server.cmd` | `start-themis-server.cmd` |
| port | 7002 | 7001 |
| `--model` | required | not accepted |

**1. Build the bundle** (on any machine with nimbus):

```bash
# JEOL: Miniconda environment holding PyJEM
nimbus stage-server --dest /media/usb --model f200 --ed-camera TVCAM_B
# add --sightx-camera bottomCCD to use `lut-4dstem --camera-cache` (SightX must be open)

# TFS: portable WinPython, no conda anywhere on that machine
nimbus stage-server --dest /media/usb --vendor tfs \
  --python-dir 'C:\WPy64-3890\python-3.8.9.amd64'
```

`--python-dir` puts that interpreter first on `PATH` for the launcher's window
instead of activating conda. Omit it and the launcher assumes you are already
in the WinPython Command Prompt. `--ed-camera` is JEOL-only: the Detector
Service names the diffraction camera per installation and no PyJEM call can
enumerate it, while TFS declares its camera as a class constant.

It copies from the **installed package**, so the bundle can never be older than
the code. A checked-in `deploy/` copy would be a second source of truth and go
stale the first time someone fixed the real file and forgot it.

```
nimbus/
├── deps/                              <- extract the pyzmq wheel here
├── server/
│   └── nimbus/
│       ├── __init__.py
│       ├── servers/
│       │   ├── __init__.py
│       │   ├── runlock.py             <- stdlib only, both vendors
│       │   ├── wirecodec.py           <- the message format, both vendors
│       │   ├── wire_schema.json       <- the message shapes, both vendors
│       │   ├── lutscan.py             <- JEOL only: MDP scan positions
│       │   ├── jeol/server.py         <- with --vendor jeol
│       │   └── tfs/themis_server.py   <- with --vendor tfs
├── start-<instrument>-server.cmd
└── README.txt
```

A handful of Python files; the rest are package markers that import nothing.
**Both servers import only from `servers/`** (`runlock` and `wirecodec`), which
is what makes a copied bundle work at all — and a test stages each bundle and
imports it on its own, because an import that is not staged would break the
deployment silently.
`lutscan` travels with JEOL only: it carries MDP beam positions and the TFS
server has no MDP.

A test also parses every staged file at **Python 3.8**, the oldest interpreter
on either microscope PC. `requires-python = ">=3.10"` governs the pip install
and never applies to a bundle, so nothing else would catch a `match` statement
until it failed on the instrument.

**Wire 2.0 (the release after 2.3.0) needs the whole bundle on every microscope
PC.** Messages are no longer pickles, so an older server and a newer client
refuse each other and say to re-stage. Copying `server.py` alone is not enough:
`wirecodec.py` is new.

**Choose who can reach the server.** It listens on every interface unless it is
started with `--bind <address>` (both vendors). Give the address facing the
control network, and allow the server's ports only from the nimbus PC in the
firewall: the server does not check who is sending an instruction.

**Copying a single file is enough when only that file changed.** `server.py`
alone is the common case, and the bundle is only needed when `SERVER_FILES`
gains a module or a machine is being set up from scratch. Either way, **restart
the server afterwards** — Python will not pick up the new file otherwise, and
that is the easy mistake here.

**2. Fetch the pyzmq wheel matching *that machine's* interpreter.** The
microscope PC has no internet, so download elsewhere and carry it. **The ABI tag
is the part people get wrong** — an `abi3` wheel built for 3.12 will not load on
WinPython 3.8, and the failure is an import error with nothing pointing at the
tag as the cause. Check first:

```cmd
python -c "import sys; print(sys.version)"
```

```bash
# JEOL PC, CPython 3.12 (abi3 is also correct: stable ABI, 3.12 and later)
pip download pyzmq --only-binary=:all: \
  --implementation cp --python-version 312 --abi cp312 \
  --platform win_amd64 --dest ./wheels

# Themis PC, WinPython WPy64-3890 — that is Python 3.8, so cp38
pip download pyzmq --only-binary=:all: \
  --implementation cp --python-version 38 --abi cp38 \
  --platform win_amd64 --dest ./wheels
```

pyzmq has no runtime dependencies on CPython, so it is a single file either way.

**3. Copy the `nimbus` folder onto the microscope PC** and extract the wheel
into its `deps`:

```cmd
:: JEOL — inside the conda environment
conda activate vjem312
python -m zipfile -e D:\wheels\pyzmq-...-cp312-abi3-win_amd64.whl D:\nimbus\deps\

:: TFS — WinPython, nothing to activate
python -m zipfile -e D:\wheels\pyzmq-...-cp38-cp38-win_amd64.whl N:\...\nimbus\deps\
```

**4. Start it from the right prompt** — not plain `cmd.exe`, and not by
double-clicking, since an environment is only set up in a shell that
initialised it:

```cmd
:: JEOL, from the Miniconda Prompt. --offline rehearses against PyJEM's stubs
D:\nimbus\start-jeol-server.cmd --offline

:: TFS, from the WinPython Command Prompt. No stub mode: this talks to the scope
N:\...\nimbus\start-themis-server.cmd
```

The launcher puts the right Python on `PATH`, sets `PYTHONPATH` for that window
only, and runs three import checks — `zmq`, the vendor module (`PyJEM` or
`comtypes`), then the server — **separately**, before starting anything. One
traceback from the server could be any of the three and each is fixed by a
different person.

Nothing is installed and nothing on the machine is modified, so closing the
window undoes everything.

**If you have to skip the launcher**, set the path yourself — but use `-m`, not
the file. Running `python themis_server.py` fails on its relative import of
`runlock`:

```cmd
set PYTHONPATH=N:\...\nimbus\deps;N:\...\nimbus\server
python -m nimbus.servers.tfs.themis_server --port 7001
```

`PYTHONPATH` points at the directory *containing* `nimbus\`, never at `nimbus\`
itself.

**Network.** An isolated segment has no DHCP and no DNS, so give both ends
static addresses on the same subnet and use the **IP address**, not a name.
Windows Firewall blocks the inbound port by default (7002 JEOL, 7001 TFS); add
a rule scoped to the private adapter. Leave the private NIC without a default gateway so the
control PC's default route stays on the institute side.

**Do not enable IP forwarding on the control PC.** With forwarding off it is a
dual-homed host, not a router, and the microscope stays unreachable from the
institute network — which is the entire reason for the arrangement.

**Check the link before anything else:**

```bash
export NIMBUS_MICROSCOPE_HOST=<microscope PC address on the private link>
nimbus check-link --port 7002        # JEOL
nimbus check-link --port 7001        # TFS
```

**The port is the easiest thing to get wrong once two instruments are in play**,
and the wrong one fails as a connection timeout — which reads exactly like the
server being down.

It walks resolve → TCP → RPC ping → identify → run lock → state sweep and
stops at the first failure, naming which layer broke and who fixes it. Five
different faults produce "it didn't connect" — wrong NIC, firewall, server not
running, PyJEM not responding, instrument already held — and they need
different people. It is read-only and safe to run mid-experiment.

Rehearse without the column: `--offline` uses PyJEM's own stubs, so the whole
server can be exercised on the microscope PC with the beam off. `identify`
reports `offline: True` and the link check says so, since a full row of ticks
against stub values would otherwise read as a working instrument.


---

## Camera length (JEOL)

`EOS3.SetSelector` takes an *index*, and nothing on the API reports which index
is which length — so the mapping is walked once per instrument and stored:

```bash
nimbus camera-lengths discover --model f200 --note "TEM DIFF, 200 kV"
nimbus camera-lengths list
```

Run it **in a diffraction mode**, with the instrument free. It steps the lens
through every setting it has, and the server refuses outside DIFF rather than
stepping the magnification instead. On a JEM-F200 this returns 16 lengths from
60 mm to 2000 mm.

Then, from a script:

```python
reached = microscope.set_camera_length_mm(300, settle_s=2.0)
# {'index': 7, 'requested_index': 7, 'value': 300, 'unit': 'mm', 'settle_s': 2.0}
```

The value is **read back from the instrument**, not echoed from the request, so
a setting that did not take is visible rather than assumed. A length the
instrument does not offer is refused with the list of what it does — never
rounded to a neighbour, because they are discrete lens configurations and a
substitution would put the pattern at the wrong scale with nothing in the
archive to say so.

**`settle_s` is deliberately un-tuned.** How long a projector lens takes to
settle belongs to the column and its supply, not to this package; a constant
measured on one instrument would be a guess everywhere else that reads like a
measurement. Set it yourself, and it is recorded in the reply so a pattern
taken too soon can be identified afterwards. The default is `0.0` — right for
reading a value back, wrong if you acquire immediately after the change.

The camera length is **not restored** afterwards. Unlike spot size and
dispersion, which an acquisition changes incidentally and hands back, this is
usually the variable of the experiment.


---

## On-scope discovery — first contact with a new instrument

Before the JEOL path is trusted on hardware, a read-only checklist establishes
what the instrument actually reports — gun type, defocus units, pixel-size
accessor, frame orientation:

```cmd
set NIMBUS_ONSCOPE=1
python tests\test_instrument_discovery.py
```

It writes `nimbus_onscope_report.txt`. Checks that move the stage or acquire
are gated separately behind `NIMBUS_ONSCOPE_ACTIVE=1` and are skipped by
default, so first contact cannot disturb a live session. Without
`NIMBUS_ONSCOPE=1` the whole module skips, so a stray `pytest` on the
microscope PC does nothing.

Three further tools belong to this stage:

| Command | What it is for |
|---|---|
| `nimbus import-capture` | Replay a capture taken on the microscope PC through the real client, snapshot, sink and writer. **The only archiving path where nimbus cannot be installed on the microscope PC**, which is the case on the JEOL |
| `nimbus verify-targeting` | Check the beam lands where the image says it does, by parking it at known points and reading a detector. Establishes the beam↔image mapping rather than assuming it |
| `nimbus probe-currents` | Report which current readings the vendor API actually exposes on this instrument |

