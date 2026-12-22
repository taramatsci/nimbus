# NIMBUS

**N**ext-gen **I**nfrastructure for **M**icroscopy and **B**uilt-in **U**nified
**S**olutions for **A**nalysis.

Multi-modal acquisition — HAADF, EDS, electron diffraction, tomography — for
Thermo Fisher and JEOL electron microscopes, which writes each acquisition as a
[NXem](https://fairmat-nfdi.github.io/nexus_definitions/classes/applications/NXem.html)
record **at the moment the measurement is made**.

**Original author:** Tara Mishra — t.mishra@fkf.mpg.de
**Core collaborators:** Cedric Lim, Alexander Pattison, Karen Bustillo,
Peter Ercius, Mary Scott

> **Read `SAFETY.md` before running anything on an instrument.** It lists the
> routines that require a scientist present, and the vendor calls this
> abstraction deliberately does not expose.

---

## Why write the record during the acquisition

An electron microscope is in a given state once. The magnification, dwell time,
detector configuration and probe settings that produced a particular image
exist physically for the duration of the exposure and are then gone. Software
run afterwards can only rearrange whatever the vendor file happened to retain.

So nimbus builds the conformant record inside the acquisition loop, with
ontology concept identifiers bound at write time. Two consequences run through
the whole package:

- **Vendor returns are untrusted.** Instrument interfaces report failure as
  ordinary data — a status dict, a string, a plausible number — rather than by
  raising. A return value that is ignored is an error that is ignored.
- **Absence is recorded, never filled.** A quantity the instrument cannot
  report is written as unavailable *with its reason*. A plausible default is
  worse than a gap, because nothing downstream can tell it was invented.

## Status

| | |
|---|---|
| Deployed at | three institutions, four instruments, two manufacturers, one codebase |
| Vendor interfaces | PyJEM + FEMTUS (JEOL), AutoScript and COM/TIA (Thermo Fisher) |
| Hardware-validated | HAADF, point EDS, EDS mapping, selected-area diffraction, an unattended particle loop, and 4D-STEM on the JEOL MDP lookup table (F200, from 2026-11-20) |
| Run on a microscope, under supervision | the guided JEOL nanobeam session (`nimbus nbd-session`); the alignment itself has so far been done by hand. The JEOL client's wire-schema checks have run against the F200's real replies since 2026-12-04. The automatic choice of discarded frames for `--camera-live` and `--camera-cache` (F200, 2026-12-17). The watchdog's server-side stop mid-scan, the operator's Ctrl-C and a refused resume (F200, 2026-12-18) |
| Built, not yet run on a microscope | the nanobeam alignment as code: the one-step route (default) and the per-CM loop (fallback), and their camera-judged steps — tested on a simulated column |
| Archives | validated against the reference NeXus validator |

Two of the three deployments run with no electronic lab notebook at all, and
produce the same archives. Depositing into one is the last step, not a
precondition.

---

## Install

On the **control PC** — the machine that runs experiments and writes archives:

```bash
pip install -e ".[dev,nxem]"
```

That is the one to use unless you know otherwise. `zarr` and `h5py` are **core
dependencies, not extras**: every experiment archives by default, so an install
that could not write NXem would fail on the first acquisition.

```bash
pip install -e ".[dev,analysis]"   # + drift correction and particle finding
pip install -e ".[dev,catalog]"    # + Kadi4Mat deposition
pip install -e ".[dev,largetier]"  # + upload of large archives (>= 250 MB) to MinIO
```

`analysis` is for deciding *where to look* — cross-correlating tilts, detecting
blobs. Acquisition and archiving never need it.

**PyJEM is never a dependency and is never vendored.** The JEOL licence forbids
reproduction and bars the software from leaving the country of installation.
Tests import it optionally and skip when it is absent.

A `git pull` is usually enough afterwards: an editable install picks up source
changes, and the single `nimbus` console script dispatches subcommands from a
table at runtime, so even a new subcommand needs no reinstall.

**Site configuration, the microscope-PC install and server staging are in
[`DEPLOYMENT.md`](DEPLOYMENT.md).** Do that once per installation.

---

## A first archive

### 1. Start the server, on the microscope PC

```cmd
:: JEOL — --model declares the instrument, since PyJEM cannot report it
python -m nimbus.servers.jeol.server --model f200 --port 7002 --ed-camera TVCAM_B

:: + the camera watching the fluorescent screen, for the nanobeam alignment
::   (expected name on the F200; confirm with one frame before relying on it)
python -m nimbus.servers.jeol.server --model f200 --port 7002 --ed-camera TVCAM_B ^
    --beam-camera "Screen Camera" --beam-camera-package detector

:: Thermo Fisher
python -m nimbus.servers.tfs.themis_server --port 7001
```

The server is a staged copy of a few files with no install, so it runs on the
constrained Python that ships with a microscope PC — back to Python 3.8, the
last that Windows 7 runs, which CI checks. The JEOL server also answers a
watchdog on its own thread, on the next port up (`--watch-port`; `0` turns it
off). If the declared model
and the probed gun disagree it refuses to start, naming both — a mislabelled
session would otherwise write subtly wrong metadata into every archive.

### 2. Check the link before touching the beam

```bash
nimbus check-link --port 7002
```

Walks the layers — NIC, firewall, server responding, capabilities declared, and
whether the server is the same build as this client — so a failure names one
thing rather than "connection refused". A server staged from older code is
reported with both revisions; the client also refuses, before sending, any
instruction the server does not handle. Re-stage with `nimbus stage-server`.

Both halves also share a versioned **wire schema** (`servers/wire_schema.json`):
the JEOL client checks every request it sends and every reply it gets against
it, and names the field when they disagree. Run the first session after a
re-stage with `NIMBUS_WIRE_CHECK=warn`, which reports a mismatch instead of
stopping on it.

### 3. Say who is at the microscope

```bash
nimbus login
```

Shared instrument accounts tell the operating system nothing about who is
present, so `NXuser` is filled from this and from nothing else. Without it the
group is absent rather than guessed.

### 4. Acquire

```python
from nimbus.microscopes.jeol import F200Microscope
from nimbus.experiments.single_frame import run_single_frame

m = F200Microscope.connect()
try:
    r = run_single_frame(m, sample_id="fkf-magical-20260925-01",
                         dwell=3e-5, shape=(512, 512))
    print(r.archive)
finally:
    m.close()
```

That writes a chunked Zarr working store during the run and packages it into a
validated `.nxs` at the end, with a preview and a manifest beside it.

For a real-space camera image, put the JEOL column in TEM mode and retract the
HAADF detector first. The workflow switches the TEM function mode to `MAG`
(and verifies it), but does not cross between TEM and STEM or move detectors:

```python
from nimbus.microscopes.jeol import F200Microscope
from nimbus.experiments.tem_camera import run_tem_camera_image
from nimbus.experiments.saed import run_saed

m = F200Microscope.connect()
try:
    image = run_tem_camera_image(
        m, sample_id="fkf-magical-20260925-01", exposure=0.1
    )
    print(image.archive)
    diffraction = run_saed(
        m, sample_id="fkf-magical-20260925-01", exposure=0.1
    )
    print(diffraction.archive)
finally:
    m.close()
```

The TEM camera workflow switches to `MAG`, and SAED switches to `DIFF`; both
verify the read-back and leave the column in that mode. Neither crosses between
TEM and STEM or moves detectors. Retract the HAADF first. Both acquisitions
require supervision until camera-protector interactions have been verified.
Sensor pixel pitch is recorded separately for real-space images; it is not
treated as a calibrated specimen pixel size. Set `settle_s` when a mode
transition needs time for the optics to settle: read-back confirms selection,
not lens settling.
Deploy the updated JEOL server bundle before using the new TEM-image route.
The automatic function-mode transitions remain unverified on hardware (the mode
read-back is verified; the F200's own names, `Alignment` and `MAG` in STEM, are
accepted).

### Nanobeam alignment and 4D-STEM (JEOL, supervised)

The quasi-parallel STEM alignment takes the **one-step route** by default
(the operator's route of 2026-12-17, made the default on 2026-12-18): from the
regular STEM alignment at CM 0, CM is written straight to the final CM and CL3
to its recorded value, one write each; in ALIGN over vacuum, with the
condenser aperture and HAADF out, the spot is condensed with OLf and Beam
Align 2 (tilt) and Beam Align 1 (centre) are trimmed on it twice; OLf goes
back, the small aperture goes in and is checked by rocking OLf; back on the
specimen, the sample is focused with **stage Z only**, the lens state (OLf
included) staying fixed so the scan scale does, and nimbus records Z.
Without a CL3 value the operator focuses with CL3 first.

The fallback (`route="per_cm"`) is the per-CM loop (the operator's
procedure of 2026-12-11): CM is raised in 0x2000 steps from the regular STEM
alignment at CM 0 up to a final CM (default 0x8000), and at each CM the
HAADF image is focused with CL3 in MAG, then in ALIGN — the beam in reciprocal
space at a very high camera length, over vacuum, with the condenser aperture
and HAADF out — the spot is condensed with OLf, the tilt (Beam Align 2) and
centre (Beam Align 1) are set on it, OLf goes back, the small aperture goes in
and is checked by rocking OLf, and PLA centres the beam. nimbus steps CM,
switches modes, moves the aperture and the HAADF, returns OLf, and can judge
BA2, BA1, the aperture check and PLA on the **screen camera**; the operator
focuses with CL3, moves to vacuum and back, condenses with OLf and sets the
CL stigmator. The tilt is judged the way the operator judges it: the bright
spot centred in the faint halo around it, within a tenth of the halo's width.
OLf has no fixed limit: the operator gives the maximum OLf value at the start
of each run and nimbus writes nothing above it. Without a camera configured,
the operator judges every step by eye. A completed alignment is kept; when a
run stops, the operator chooses to restore the column or keep it as it is.
**Both routes are tested on the simulated column only**; the alignment
used on the instrument so far is done by hand.
The alignment is one call, `align_nanobeam`, and has its own notebook,
[`examples/nanobeam_alignment.ipynb`](examples/nanobeam_alignment.ipynb),
which ends with the way back to normal STEM. It writes a session folder; the
4D-STEM session ([`examples/particle_4dstem.ipynb`](examples/particle_4dstem.ipynb),
`ALIGNMENT_SESSION`) names that folder so every scan records which alignment
it used. The two blocks, alignment then scan, one diffraction pattern per
point on the bottom camera (TVCAM_B):

```python
from nimbus.microscopes.jeol import F200Microscope
from nimbus.alignments.nanobeam.align import align_nanobeam
from nimbus.experiments.lut_4dstem import run_lut_4dstem

m = F200Microscope.connect()
aligned = align_nanobeam(m, ask=input, olf_max=0x9800,   # your maximum OLf
                         final_cm=0x8000, cl3=0xA500,      # CL3 recorded for this column
                         session_dir="nanobeam-session")
assert aligned.completed, aligned.reason
m.select_function_mode("MAG")
scan = run_lut_4dstem(m, sample_id="fkf-au-20261111-01", scan_shape=(32, 32),
                      step_m=5e-9, ed_exposure=0.0517, survey_dwell=3e-6, ed_binning=2,
                      extra_parameters={"alignment": aligned.summary()})
aligned.write_decisions(scan.directory)
```

The scan checks the full datacube size before taking its second pattern,
stops (keeping what it has) if a pattern saturates the camera, and can be
resumed with `resume_from=<store>`. It moves the HAADF itself — in for the
survey, out for the patterns, back where it was at the end — because the
camera cannot see past it. Every alignment decision is written beside the
archive as `alignment_decisions.jsonl`. **Read `SAFETY.md` first** — the
optics setters and step caps are listed there.

On the F200 the beam is placed by the MDP lookup table, held through each
exposure, and the scan also runs on its own:

```bash
nimbus lut-4dstem --sample-id fkf-au-20261120-01 --scan-shape 10x10 \
    --step-m 10e-9 --exposure 3/58
nimbus check-points <run directory>     # the stalled or stale points, against their neighbours
```

Before any pattern, a ladder of 16 points across the survey field is probed and
fitted against the survey (offset- and gain-free), and the scan refuses if the
beam does not land where the survey says: if r stays below the value a beam
landing somewhere unrelated would reach 1 time in 1000 (0.71 for 16 points). Ctrl-C stops after the pattern in hand and keeps the
data.

Three options make each point faster, all off by default. Together they took a
point from 1.64 s to 0.71 s on the F200 (2026-12-15):

- `--lut-offset` loads the lookup table once and moves the beam with an offset,
  read back at every point;
- `--cache-reads` reads the settings that cannot change between points once,
  and again every 25 points;
- `--camera-live` keeps the camera running between points. A check before the
  scan makes sure no frame carries over from the previous point and chooses how
  many frames to discard. (With the SightX cache below, the default, the camera
  is always live; with `--no-camera-cache --camera-live` a failed check goes
  back to the per-point camera.)

The camera frames come from **SightX's live image cache** (`--camera-cache`,
the default since 2026-12-21) instead of PyJEM's snapshot call, which on the
F200 stalls for 30 s about once in 70 points. It needs SightX open on the
microscope PC, and the server staged with `--sightx-camera <name>` (`bottomCCD`
on the F200); if SightX is closed, the scan is refused before anything moves.
The check before the scan compares SightX frames with SightX frames, and there
is no fallback to another camera: frames that lag their point refuse the scan.
`--no-camera-cache` starts and stops the camera at each point, after the beam
is on it, so no frame can hold another point; the picture is SightX's snapshot
(`--snapshot-camera sightx`, the default, ~5 s stalls) or, as a control,
detectorext's (`--snapshot-camera detectorext`, ~30 s stalls). The SightX one
needs a server staged from this version (wire schema 1.5). On the column the
cache ran at 0.4 s per point with no stall (225 patterns, 2/58 s, 2026-12-22);
the per-point SightX camera has run on the simulated microscope only.

`--exposure` is in whole camera steps of 1/58 s (`3/58`, `2/58`, …). Anything
else is refused before the plan: the camera would silently snap it (0.01 s and
0.1 s both exposed 51.7 ms).

To scan a box you draw on a survey image, use the notebook
[`examples/region_4dstem.ipynb`](examples/region_4dstem.ipynb).

To scan particles found in a survey, one 4D-STEM run per particle, use the
notebook [`examples/particle_4dstem.ipynb`](examples/particle_4dstem.ipynb).
The program proposes particles and the operator confirms them. Each run is
registered to the survey the particles were found on
(`run_lut_4dstem(reference_survey=...)`), so drift between the survey and
that scan is corrected. Drift *during* a scan is still not corrected. Tested
on the simulated microscope only.

### Long runs: the watchdog

```bash
nimbus watchdog                 # the archive disk and run progress, every 10 s
nimbus watchdog --server        # + the JEOL server's own watch port
```

A separate process that watches and takes only declared actions: a full or
read-only archive disk writes a stop request, and every long experiment ends
at its next step, marked incomplete with the reason archived. A run that fails
blanks the beam, and a server that stops answering times out
(`NIMBUS_REPLY_TIMEOUT_S`) instead of hanging the client.

### 5. Check it before relying on it

```bash
nimbus check-archive <run directory>
```

Reports the software revision that produced each archive, the validator
findings, and how many fields were declared unavailable.

Two findings are expected and correct: a known defect in the released validator
(pynxtools #813, fixed upstream but unreleased), and `sample/preparation_date`
on a commercially obtained specimen, which has no preparation date to give. A
cleaner report would mean a fabricated value.

---

## Things worth knowing early

**Sample identifiers** are `<institute>-<material>-<yyyymmdd>-<nn>`, and they
are the join key between the run directory, the archive and any catalogue
record. The `<material>` must be registered first:

```bash
nimbus materials add <token> --elements Si Ge
```

The elements become `sample/atom_types`, which NXem requires — a material
registered without them produces archives that fail validation.

**Building blocks in the package, workflows in notebooks.** The package holds
building blocks: an *experiment* is one acquisition (a frame, a point
spectrum, an EDS map, a 4D-STEM scan) with its own safety checks and
archiving; a *procedure* is one closed-loop step (autofocus, eucentric
height, stage alignment); `processing/` decides where to point the beam
(particle finding, drift). A **workflow**, a whole session that puts those
blocks in order with its loops and choices, is a notebook in
[`examples/`](examples/), not a new module. Every user's needs differ
slightly; a copied and edited notebook carries over to the next user, and a
module per user would not. Copy a notebook out of `examples/` before
editing it. A new module is added only when a workflow needs a general block
that does not exist yet, and then it is tested on its own.

The CLI covers bring-up, single frames, single scans and the diagnostics; a
session with branching between steps is a notebook.

Code written before the rule is being brought in line (2026-12-13): the old
`workflows/` package is split into `procedures/` (closed-loop steps) and
`alignments/` (the nanobeam alignment and what it needs), and `nimbus.workflows`
still imports, with a deprecation warning. `alignments.nanobeam.capture` is now
the block `align_nanobeam` plus `examples/nanobeam_alignment.ipynb` and
`examples/particle_4dstem.ipynb`; `particle_loop` is
`examples/particle_eds.ipynb`, and the module goes once that notebook has run
on the column.

**Tests need no hardware.**

```bash
pytest
```

`MockMicroscope` is the contract. Anything requiring a microscope PC, PyJEM,
COM or a live catalogue is skipped and says so.

**On a machine configured to deposit, unset the catalogue first** —
`NIMBUS_CATALOG_HOST` (and `NIMBUS_LARGE_TIER_ENDPOINT`, if set). Runs created
by the tests deposit at teardown like any other run, so with a catalogue
configured they reach the real one.

---

## Where to go next

| | |
|---|---|
| [`examples/`](examples/) | **Notebooks for whole sessions** — copy one, run it on the mock (`MOCK = True`), then at the microscope |
| [`llm.md`](llm.md) | **The package map** — one row per subpackage, so start here for where something lives. Also the architecture, the data path, the four abstractions, and the invariants that must not be "simplified". Written for an agent reading the repo cold, and equally useful to a person |
| [`DEPLOYMENT.md`](DEPLOYMENT.md) | Site configuration, the two-machine install, server staging, on-scope discovery |
| [`SAFETY.md`](SAFETY.md) | What needs a scientist present, and what is deliberately not exposed |
| [`CHANGELOG.md`](CHANGELOG.md) | What changed between releases |

---

## Licence

NIMBUS is free software under the **GNU General Public License v3.0 only**.
See [`LICENSE`](LICENSE) for the full terms.

Copyright © 2026 Tara Mishra and the NIMBUS contributors.

The licence file is the FSF's verbatim text, which may not be modified, so the
copyright notice lives here rather than inside it.
