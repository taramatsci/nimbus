# NIMBUS

NIMBUS a package for Next-gen infrastructure for Microscopy and Built-in Unified Solutions for Analysis.

**Original author:** Tara Mishra — t.mishra@fkf.mpg.de
**Core collaborators:** Cedric Lim, Alexander Pattison, Karen Bustillo, Peter Ercius, Mary Scott

Multi-modal acquisition (HAADF, EDS, electron diffraction) and tomography
workflows for TFS (Thermo Fisher / FEI) and JEOL electron microscopes.
Originally written for the FEI Themis at NCEM; refactored into a
vendor-abstracted package layout supporting the full TFS family (Themis,
Spectra, Titan, …) alongside JEOL (JEM-F200, ARM200F) via PyJEM.

Acquisitions are written as [NXem](https://fairmat-nfdi.github.io/nexus_definitions/classes/applications/NXem.html)
— the ratified NeXus application definition for electron microscopy — to a
Zarr store while a run is in flight, then packaged into a single `.nxs` file
for archival. Runs are resumable, and each one can be registered in a
metadata catalog.

**Vendor status:** the TFS path is hardware-validated. The JEOL path is
complete and tested against mocks and `PyJEM.offline`, but has not yet run on
an instrument — see *On-scope discovery* below.

See `SAFETY.md` for routines that require a scientist present and for the
DO NOT TOUCH list of COM operations the abstraction deliberately does not
expose.

---

## Architecture in one paragraph

The package separates **microscope control** (what the instrument *can do*)
from **workflows** (algorithms that compose microscope ops) from
**experiments** (end-to-end science protocols). A per-instrument server
runs on the microscope PC and talks the vendor COM stack; clients on the
analysis PC speak to it over ZMQ. Workflows and experiments bind to
capability `Protocol`s, not concrete instrument classes, so any conforming
microscope can run them. See `docs/adr/0001-microscope-vendor-abstraction.md`
at the workspace level for the full design rationale.

## Package layout

```
src/nimbus/
├── microscopes/
│   ├── capabilities.py      Protocols: STEMImager, EDSSpectrometer,
│   │                                   Diffractor, Tiltable, …
│   ├── transport.py         Transport Protocol + InProcessTransport (for tests)
│   ├── types.py             StagePosition, HAADFFrame, EDSSpectrum,
│   │                        DiffractionFrame, ScreenPosition
│   ├── mock.py              MockMicroscope (no hardware)
│   ├── tfs/
│   │   ├── base.py          TFSMicroscopeBase (concrete, transport-based)
│   │   ├── themis.py        ThemisMicroscope (Themis-specific constants)
│   │   └── transport.py     ZMQTransport
│   └── jeol/
│       ├── models.py        Gun types, per-model specs, excluded calls
│       ├── base.py          JEOLMicroscopeBase (PyJEM unit conversion)
│       ├── f200.py          F200Microscope (5-axis, FEG)
│       └── arm200f.py       ARM200FMicroscope (6-axis, TFEG/CFEG)
├── servers/
│   ├── runlock.py           Session ownership lease (shared by both servers)
│   ├── tfs/themis_server.py Runs on the microscope PC; touches COM
│   └── jeol/server.py       Model-agnostic; --model selects the instrument
├── metadata/
│   ├── conventions.py       SITE CONFIGURATION; sample-id grammar
│   ├── fields.py            Instrument-state schema (NXem names + units)
│   ├── sample.py            SampleSource protocol (ELN lookup seam)
│   └── snapshot.py          One-round-trip acquisition snapshot
├── nxem/
│   ├── tree.py              Backend-neutral IR (Group / Field / nxdata)
│   ├── build.py             Snapshot + data -> NXem tree
│   ├── zarr_store.py        Zarr v3 working store
│   ├── sink.py              ZarrSink (streams during a run)
│   ├── hdf5.py              .nxs writer + pynxtools validation
│   └── package.py           Idempotent store -> .nxs packaging
├── runs/
│   ├── sink.py              Sink protocol; MemorySink, QuantemSink
│   ├── errors.py            Retry / fatal / needs-human taxonomy
│   ├── logging.py           Structured run log
│   ├── teardown.py          run_context: guaranteed close, mark incomplete
│   └── resume.py            Resume state + discontinuity record
├── catalog/
│   ├── record.py            CatalogRecord built by walking the tree
│   ├── config.py            Host, PAT from env, external-payload policy
│   └── backends/            CatalogBackend protocol; MemoryCatalog
├── workflows/
│   ├── autofocus.py         Bayesian optimisation defocus search
│   ├── grid_scan.py         Tiled HAADF mosaic
│   └── stage_alignment.py   Cross-correlation refinement (backlash fix)
├── experiments/
│   ├── point_eds/           Single-position multi-modal
│   ├── multi_modal_particle/ Particle-finding loop with multi-modal acquire
│   └── tomography/          Tilt series with automated alignment
├── processing/
│   └── particle_finding.py  LoG / Hough / threshold / CoM blob detection
├── datasave/
│   └── save.py              quantem (.zip) + HyperSpy (.hspy) writers
└── config/
    └── kfacs_Titan_300_keV.csv
```

## Quick start

### Install

On the **control PC** — the machine that runs experiments and writes archives:

```bash
pip install -e ".[dev,nxem]"      # what an instrument session needs
```

That is the one to use unless you know otherwise. `zarr` and `h5py` are **core
dependencies**, not extras: every experiment archives by default, so a plain
install that could not write NXem would fail on the first acquisition with a
bare `No module named 'zarr'`.

Other combinations:

```bash
pip install -e ".[dev]"           # core + pytest, no NXem validation
pip install -e ".[dev,analysis]"  # + drift correction and particle finding
pip install -e ".[dev,quantem]"   # + quantem support (legacy save_dir)
pip install -e ".[dev,hyperspy]"  # + HyperSpy support
```

`analysis` is for deciding *where to look* — cross-correlating tilts, detecting
blobs. Acquisition and archiving never need it; `tilt_series` and
`particle_loop` do.

**A `git pull` is usually enough.** An editable install picks up source
changes, and there is only one console script — `nimbus` — which dispatches
subcommands from a table at runtime, so a *new subcommand* needs no reinstall
either. Verified: `nimbus materials` ran from a `nimbus` script installed
before that subcommand existed.

**Re-run the install when a change adds a dependency**, which usually means a
new extra: `nimbus check-catalog` needs `kadi-apy`, so it needs
`pip install -e ".[dev,nxem,catalog]"`. The failure names the missing extra
rather than the missing module, so you will know. Do not `pip uninstall`
first: that drops the extras unless you retype them exactly.

`nxem` installs `pynxtools` **bare, and pinned**. Do not change it to
`pynxtools[em]`: that extra pulls `pyxem`, which pins `zarr<3.0.0`, and zarr 2
has no sharding and a different store format — it would silently break the v3
working store the acquisition path writes.

> **Known: the pinned validator reports one false failure.** `pynxtools` 0.15.0
> reports
> `The required attribute .../@AXISNAME_indices hasn't been supplied` for an
> `NXdata` group that supplies it correctly. `AXISNAME_indices` is a NeXus
> *template* — the real attribute is `axis_i_indices` — and the 0.15.0 validator
> matches the template literally.
>
> This is [pynxtools #813](https://github.com/FAIRmat-NFDI/pynxtools/issues/813),
> fixed by [#814](https://github.com/FAIRmat-NFDI/pynxtools/pull/814) on
> 2026-07-17 — after the 0.15.0 release of 29 June. Archives written by nimbus
> validate **`True`** against `master`; confirmed on a real JEM-F200 archive,
> 2026-08-24.
>
> The pin stays at 0.15.0 until a release containing the fix exists, because
> the alternative is depending on a moving branch. To check conformance
> yourself before then:
>
> ```bash
> pip install "git+https://github.com/FAIRmat-NFDI/pynxtools.git@master"
> ```
>
> **Writing a literal `AXISNAME_indices` attribute would make 0.15.0 pass.**
> nimbus deliberately does not: it would corrupt the file to satisfy a broken
> check, and the file is the thing that has to outlive the tool.

PyJEM is **not** a dependency and is never vendored: the JEOL licence forbids
reproduction and bars the software from leaving the country of installation.
Tests import it optionally and skip when it is absent.

### Configure the site (once per installation)

Two values in `src/nimbus/metadata/conventions.py`, under the
`SITE CONFIGURATION` banner at the top of the file:

| Value | What it is |
|---|---|
| `INSTITUTE_CODE` | Short code for the facility, e.g. `"fkf"`. Becomes the first field of every sample identifier. |
| `MATERIAL_VOCABULARY` | The materials this lab works on. Validated at acquisition time, so a typo fails fast instead of silently minting a new material. |

Both are checked when the module is imported, so a malformed edit raises
immediately rather than after a run has produced identifiers the catalog will
later refuse.

Everything else in that module describes how the *code* behaves and is
identical at every site. **Installing a new microscope changes neither** — that
is a new client subclass (see `microscopes/tfs/themis.py` for the pattern),
not an edit here.

Sample identifiers are `<institute>-<material>-<yyyymmdd>-<nn>`, e.g.
`fkf-tio2-20260808-01`, where the date is the sample's *preparation* date.
Sub-samples append a suffix — `-l3` for a lamella, `-g2` for a grid.

#### Environment

Three site facts come from the environment, never from source:

| Variable | What it is |
|---|---|
| `NIMBUS_DATA_ROOT` | Where runs are written. **Required** — experiments refuse to start without it |
| `NIMBUS_MICROSCOPE_HOST` | The microscope PC's address. `--host` overrides it |
| `NIMBUS_CATALOG_PAT` | Catalog token, when deposition is configured |

```bash
export NIMBUS_DATA_ROOT=/scratch/nimbus_data
export NIMBUS_MICROSCOPE_HOST=<the microscope PC on the private link>
```

**There is deliberately no default for any of them.** No address or path is
correct at more than one installation, so a baked-in one is wrong everywhere
except the machine it was written on — and it publishes the network layout of
whichever lab shipped it.

The data root refuses rather than falling back for a sharper reason: a wrong
microscope address fails immediately, whereas a wrong or absent data root
*succeeds*. The run completes, the files are written, and the mistake surfaces
when somebody cannot find their data. Refusing is the cheaper failure.

Each run lands at `<NIMBUS_DATA_ROOT>/<sample_id>/<run_id>/`:

```
store.zarr/         resumable working store
acquisition.nxs     the archive
preview.png         quick look, with a scale bar where there is a pixel size
run.json            enumerable without opening HDF5
```

One directory per acquisition, not per sample — a run is the unit of
provenance, and appending a second acquisition to the first would leave one
`run.json` describing two different sets of lens conditions.

### Deployment: two machines, one isolated link

The reference deployment is a **control PC** bridging an air-gapped microscope
PC to the institute network:

```
  JEOL PC  (Windows)                       control PC  (Linux)
  ┌────────────────────────┐               ┌─────────────────────────────┐
  │ PyJEM, TEM Center      │               │ nimbus (full install)       │
  │ FEMTUS  :49326         │   private     │ experiments, NXem, catalog  │
  │                        │   ethernet    │                             │
  │ server.py + runlock.py │◄──────────────┤ NIC 1  static, no gateway   │
  │ pyzmq, numpy           │   :7002       │                             │
  │                        │               │ NIC 2 ──► institute network │
  │ NO route to the        │               │          Kadi, MinIO        │
  │ institute network      │               └─────────────────────────────┘
  └────────────────────────┘
```

Why this shape: the microscope PC keeps a vendor-supported, unpatched software
stack and never sees the institute network, while the control PC — which can be
updated, backed up and reinstalled freely — does the archiving and deposition.
Only the control PC needs a full nimbus install.

#### Installing on the microscope PC

Nothing is installed there — not nimbus, not into the conda environment. The
server travels as files and runs off `PYTHONPATH`, so the machine is left
exactly as it was and there is nothing to roll back.

**1. Build the bundle** (on any machine with nimbus):

```bash
nimbus stage-server --dest /media/usb --model f200
```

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
│       │   ├── runlock.py             <- stdlib only
│       │   ├── lutscan.py             <- beam positions for the MDP scan
│       │   └── jeol/
│       │       ├── __init__.py
│       │       └── server.py          <- the instrument shim
├── start-jeol-server.cmd
└── README.txt
```

Six Python files; three are code and three are package markers that import
nothing. `server.py`'s internal imports are checked against `SERVER_FILES`, so
an import and the bundle cannot drift apart — importing something unstaged
breaks the deployment, and staging a file for nothing is dead weight nobody
removes.

**Copying a single file is enough when only that file changed.** `server.py`
alone is the common case, and the bundle is only needed when `SERVER_FILES`
gains a module or a machine is being set up from scratch. Either way, **restart
the server afterwards** — Python will not pick up the new file otherwise, and
that is the easy mistake here.

**2. Fetch the pyzmq wheel** matching the microscope PC's interpreter. It has
no internet, so download elsewhere and carry it:

```bash
pip download pyzmq --only-binary=:all: \
  --implementation cp --python-version 312 --abi cp312 \
  --platform win_amd64 --dest ./wheels
```

For CPython 3.12 on 64-bit Windows you want `cp312` — an `abi3` wheel is also
correct and is built against the stable ABI for 3.12 and later. pyzmq has no
runtime dependencies on CPython, so this is a single file.

**3. Copy the `nimbus` folder to `D:\nimbus`** and extract the wheel:

```cmd
conda activate vjem312
python -m zipfile -e D:\wheels\pyzmq-...-cp312-abi3-win_amd64.whl D:\nimbus\deps\
```

**4. Start it from the Miniconda Prompt** — not plain `cmd.exe`, and not by
double-clicking, since `conda activate` only works in a shell conda has
initialised:

```cmd
D:\nimbus\start-jeol-server.cmd --offline
```

The launcher activates the environment, sets `PYTHONPATH` for that window only,
and runs three import checks — `zmq`, `PyJEM`, the server module — separately
before starting anything. One traceback from the server could be any of the
three, and each is fixed by a different person. Drop `--offline` once they pass.

**Network.** An isolated segment has no DHCP and no DNS, so give both ends
static addresses on the same subnet and use the **IP address**, not a name.
Windows Firewall blocks inbound 7002 by default; add a rule scoped to the
private adapter. Leave the private NIC without a default gateway so the
control PC's default route stays on the institute side.

**Do not enable IP forwarding on the control PC.** With forwarding off it is a
dual-homed host, not a router, and the microscope stays unreachable from the
institute network — which is the entire reason for the arrangement.

**Check the link before anything else:**

```bash
export NIMBUS_MICROSCOPE_HOST=<microscope PC address on the private link>
nimbus check-link
```

It walks resolve → TCP → RPC ping → identify → run lock → state sweep and
stops at the first failure, naming which layer broke and who fixes it. Five
different faults produce "it didn't connect" — wrong NIC, firewall, server not
running, PyJEM not responding, instrument already held — and they need
different people. It is read-only and safe to run mid-experiment.

Rehearse without the column: `--offline` uses PyJEM's own stubs, so the whole
server can be exercised on the microscope PC with the beam off. `identify`
reports `offline: True` and the link check says so, since a full row of ticks
against stub values would otherwise read as a working instrument.

### Run the server (microscope PC)

```cmd
:: TFS
python -m nimbus.servers.tfs.themis_server --port 7001

:: JEOL — --model declares the instrument, since PyJEM cannot report it
python -m nimbus.servers.jeol.server --model f200 --port 7002
```

The server imports nothing from `nimbus`, so it runs on the constrained Python
that ships with the microscope PC. `--model` is declared once, on the machine
the instrument is physically attached to; the *gun* is probed at runtime via
`GUN3.GetGunTypeEx()`. If the declared model and the probed gun disagree the
server refuses to start, naming both — a mislabelled session would otherwise
write subtly wrong metadata into every archive it produces.

### Connect from the analysis PC

```python
from nimbus.microscopes.tfs.themis import ThemisMicroscope

mic = ThemisMicroscope.connect('tem-pc.your-lab.example', port=7001)

# atomic ops
pos = mic.get_stage_position()
frame = mic.acquire_haadf(dwell=3e-6, shape=(512, 512))
spectrum = mic.acquire_eds(beam_position=(0.0, 0.0), dwell=5.0)
```

JEOL is the same interface behind a different client:

```python
from nimbus.microscopes.jeol.f200 import F200Microscope

mic = F200Microscope.connect('jeol-pc.your-lab.example', port=7002)
```

Units are SI at this boundary — metres, radians, seconds. The JEOL client
converts PyJEM's nm, degrees and microseconds on the way through, so nothing
above it needs to know which vendor it is talking to.

**With one real exception, and it is not a wart to be tidied away.** On the
F200, EDS is scanned by the **MDP controller**, which cannot run at the same
time as the TEM raster and addresses its field as a fraction in `[-1, 1]`
rather than in metres:

```python
spectrum, survey = mic.acquire_eds_with_survey(
    (0.0, 0.0),      # a FRACTION of the field, not metres
    dwell=45.0,      # a wall-clock budget, spent as sweeps
)
```

Metres are not convertible there: the MDP has its own pixel calibration, and it
is a separate quantity from the TEM raster's. `run_point_eds` therefore
**refuses** metres on such an instrument rather than reinterpreting them — a
value like `1e-7` metres is a perfectly valid fraction meaning "the centre", so
a silent reinterpretation would put every spectrum in the middle of the field
and archive it as the position that was asked for.

The archive records which controller positioned the beam, so the two cases stay
distinguishable after the fact. See Part 10 of the automation brief for how
this was established.

### Run a workflow

```python
from nimbus.workflows.autofocus import bayesian_optimisation

best_df = bayesian_optimisation(
    mic, dwell=1e-6, shape=(256, 256),
    bounds=(current_df - 2e-7, current_df + 2e-7),
    num_iterations=10,
)
```

### Run an experiment

```python
import numpy as np
from nimbus.experiments.tomography import run_tilt_series

result = run_tilt_series(
    mic,
    tilt_steps_radians=np.deg2rad([0, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, -65]),
    haadf_dwell=3e-6,
    align=True,             # cross-correlation alignment after each tilt
    save_dir='./tilt_run',
)
```

### Write a run as NXem

A run streams into a Zarr store as it goes, then is packaged into one `.nxs`
file. `run_context` guarantees the sink is closed even if the acquisition
raises — a crashed store is marked incomplete rather than being left looking
finished, which is what makes it resumable.

```python
from nimbus.metadata.snapshot import acquisition_snapshot
from nimbus.nxem.package import package
from nimbus.nxem.sink import ZarrSink
from nimbus.runs.teardown import run_context

sink = ZarrSink('./run.zarr')
snap = acquisition_snapshot(mic, sample_id='fkf-tio2-20260808-01')

with run_context('tilt_series', sink=sink, snapshot=snap,
                 sample_id='fkf-tio2-20260808-01') as run:
    run.on_teardown('stop_live_scan', mic.stop_live_scan)
    for i, step in enumerate(tilt_steps_radians):
        mic.move_stage_by(da=step)          # tilt steps are relative
        sink.append(i, {'haadf': mic.acquire_haadf(dwell=3e-6, shape=(512, 512))})
        run.step_done()

package('./run.zarr', './run.nxs')      # idempotent; safe to re-run
```

Teardown actions are registered *once, before the loop* — a `stop_live_scan`
registered inside it would only cover the iteration that registered it, and the
failure this guards against is exactly the one at step 40 of 60 with the scan
still running.

Packaging is idempotent, so a run can be repackaged after a schema fix without
producing a second copy. Resuming an interrupted run writes a discontinuity
record into the file rather than pretending the gap did not happen.

### On-scope discovery (first contact with a new instrument)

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

### Tests (no hardware needed)

```bash
pytest tests/ -v
```

Workflows and experiments are exercised against `MockMicroscope`; the ZMQ
transport against a local thread-spawned REP socket; the NXem writer against
`pynxtools`, and the catalog against an in-memory backend. Nothing in the
suite needs an instrument, a licence server, or a network.

## Architecture references

- Vendor-abstraction design: `EDS_tomo_top/docs/adr/0001-microscope-vendor-abstraction.md`
- Phase plan + active sprint state: `EDS_tomo_top/.scratch/microscope-abstraction/sprintboard.md`
- COM surface reference: `EDS_tomo_top/wiki/entities/themis-com-scripting.md`
- Safety constraints: `SAFETY.md`
