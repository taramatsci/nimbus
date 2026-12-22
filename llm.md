# nimbus — architecture for machine readers

Orientation for an LLM (or a new developer) working on this package. It is a
map, not a reference: it says what exists, how the pieces fit, and which
decisions look arbitrary but are not. Read it before changing anything; the
docstrings in the code carry the detail and the measurements behind each
choice.

`nimbus` = **N**ext-gen **I**nfrastructure for **M**icroscopy and **B**uilt-in
**U**nified **S**olutions for **A**nalysis. Python ≥ 3.11 (the staged
microscope-PC servers: ≥ 3.8).

---

## 1. What the package does, and the one idea behind it

It drives electron microscopes and writes each acquisition as a
**NeXus/NXem record at the moment the measurement is made**.

The reason it is built this way, and the thing every design decision follows
from: **an electron microscope is in a given state once.** The magnification,
dwell time, detector configuration, stage position and probe settings that
produced a particular image exist physically for the duration of the exposure
and are then gone. A converter run afterwards can only rearrange what the
vendor file happened to retain. So the conformant record is built *inside* the
acquisition loop, not derived from files later.

Two consequences shape the codebase:

- **Vendor returns are untrusted.** Instrument interfaces report failure as
  ordinary data — a status dict, a string, a plausible number — rather than
  by raising. A return value that is ignored is an error that is ignored.
- **Absence is recorded, never filled.** A quantity the instrument cannot
  report is written as unavailable *with its reason*. A plausible default is
  worse than a gap, because nothing downstream can tell it was invented.

---

## 2. Two machines, and why

```
   control workstation                      microscope PC
   (yours to modify)                        (vendor's, often no route off-site)
   ┌───────────────────────────┐            ┌──────────────────────────┐
   │ experiments/              │            │ servers/jeol/server.py   │
   │ procedures/ alignments/   │            │ servers/tfs/themis_...   │
   │ microscopes/<vendor>/     │──ZMQ──────▶│ servers/runlock.py       │
   │ nxem/  metadata/  runs/   │  pickle    │                          │
   │ catalog/  tools/          │            │ + vendor SDK (PyJEM,     │
   └───────────────────────────┘            │   comtypes/TIA)          │
                                            └──────────────────────────┘
```

The instrument computer frequently cannot have this package installed — it is
locked down, offline, or not yours. So the server travels there as **a handful
of copied files** (`nimbus stage-server` builds the bundle from the *installed*
package, never from a checked-in copy). The servers import only from
`servers/`: both use `runlock.py`, and the JEOL server also `lutscan.py` and
`watch.py`; the bundle carries `wire_schema.json` too. `tests/test_stage_server.py`
stages the bundle and imports it on its own, and parses every staged file with
the Python 3.8 grammar (Windows 7 tops out at 3.8); CI runs the JEOL bundle
under 3.8 with numpy 1.24 and pyzmq 22. Everything
else — schema knowledge, unit conversion, experiment logic — lives on the
control side, which is the half you are permitted to change.

The transports are ZMQ REQ/REP with pickled payloads. JEOL defaults to port
7002, TFS to 7001.

**A copied server can go stale**, and until 2026-11-12 nothing noticed: a fix
touching both halves reached the control PC with `git pull` and never reached
the microscope PC. Now `stage-server` writes `BUILD.json` (version, git
revision, time staged) into the bundle; both servers report it with the
instructions they handle (`servers/runlock.py`: `server_build`,
`dispatch_routes`, read from `_dispatch`'s own source so the list cannot be
forgotten), in `identify`. The client (`microscopes/server_build.py`) warns at
connect when the server predates this or runs a different revision, and
**refuses an instruction the server does not handle before sending it**
(`StaleServerError`). `nimbus check-link` shows both revisions. A test asserts
statically that every instruction each client sends is handled by its server.

**The message shapes are a versioned contract (H-4, 2026-12-01).**
`servers/wire_schema.json` describes, per route, the request parameters and
the reply's shape; the server reports its version and hash in `identify`, and
the JEOL client (`wire/`, `WireContract`) checks every request before sending
and every reply, naming the field on a mismatch (`acquire_ed_at
reply.beam.calls_s[1][1]: expected number`). A server a major version apart is
refused at connect; one that predates the schema is warned about once and not
checked. `NIMBUS_WIRE_CHECK=refuse|warn|off`; use `warn` for a first session
against real replies. Editing the schema means bumping its version: the hash
per version is pinned in `tests/wire_schema.sha256`. This exists because of the
`haadf_image` / `_haadf` bug (§5, `Sink`): two halves agreeing on a contract
nothing checked.

**Neither side waits forever.** The client gives every reply a deadline (600 s
plus every duration the request carries, its `*_s` fields) and raises
`ServerReplyTimeout`; a native EDS map is bounded only by its own `timeout_s`. The JEOL server answers a watchdog on a second
thread and port (`servers/watch.py`, `--watch-port`, default port + 1): a stop
there ends any MDP hold, blanks the beam and refuses exposures until cleared.

---

## 3. Package map

| Package | What lives there |
|---|---|
| `microscopes/` | Client side of the instrument. `capabilities.py` (the Protocols), `types.py` (frame/spectrum dataclasses), `jeol/`, `tfs/`, `mock.py`, `faults.py` (the faults the mock can inject: EOS errors, timeouts, a stale server, a full disk), `geometry.py` (pixel ↔ beam), `transport.py`; and two simulators the mock drives, `probe_sim.py` (the probe on the screen, as the condenser optics move it) and `specimen_sim.py` (a phantom specimen: HAADF survey, diffraction pattern under any beam position, drift) |
| `servers/` | What runs on the instrument PC. `jeol/server.py`, `tfs/themis_server.py`, `runlock.py`, `lutscan.py`, `watch.py` (the JEOL watchdog thread), `wire_schema.json`. Copied, never installed |
| `wire/` | The client half of the wire contract: load the schema, validate, `WireContract` (§2) |
| `experiments/` | **Building blocks** (§6, invariant 14): one acquisition each, with its own safety checks and archiving — not a user's session. `single_frame`, `point_eds`, `eds_map`, `saed`, `tem_camera` (real-space TEM camera image), `tomography`, `multi_modal_particle` (the particle loop), `pointwise_4dstem` (one survey, then a parked beam and a pattern per point), `lut_4dstem` (the same with the beam placed and held by the JEOL MDP lookup table; on JEOL `pointwise_4dstem` hands over to it; `take_mdp_survey` and `reference_survey=` register a scan to an earlier survey). `multi_modal_particle` is a pre-rule recipe: its notebook is `examples/particle_eds.ipynb`, and the module is removed once that has run on the column. `point_eds` takes `settle_s` and `extra_parameters` |
| `procedures/` | Closed-loop steps that experiments and notebooks compose: autofocus, beam shift, eucentric height, grid scan, stage alignment, live view, EDS map scan, stage bookmark. Was `workflows/` until 2026-12-13; `nimbus.workflows` still imports, with a deprecation warning |
| `alignments/` | Column alignments (§5a): `optics_session.py` (the only way optics are changed: caps, record, restore), `decision_records.py`, `check_frames.py`; `nanobeam/` holds the nanobeam alignment: `procedure.py` (the per-CM loop as data, `AlignmentEngine`), `controllers.py`, `observers.py`, `normal_stem.py`, and `align.py` (`align_nanobeam`: baseline + per-CM loop + decision log in one call; the block a session calls before a nanobeam acquisition). `simulated.py` (a mock column and operator for it). The alignment alone is `examples/nanobeam_alignment.ipynb`; `particle_4dstem.ipynb` names it by its session folder |
| `nxem/` | The record. `tree.py` (backend-neutral IR), `build.py`, `zarr_store.py`, `hdf5.py`, `sink.py` (Zarr working store), `datacube.py` (a 4D-STEM cube filled pattern by pattern, with a done map), `package.py` (Zarr → `.nxs`), `preview.py` |
| `metadata/` | `snapshot.py` (instrument state per event), `conventions.py` (sample ids, materials), `sample.py`, `operator.py`, `provenance.py`, `fields.py`, `camera_lengths.py`, `ed_calibration.py` |
| `runs/` | Run lifecycle. `teardown.py` (`run_context`), `storage.py` (`archived_run`, `deposit_run`), `sink.py` (the `Sink` protocol), `resume.py`, `errors.py`, `logging.py`, `large_tier.py` (multipart upload of large archives to S3/MinIO), `conditions.py` (each experiment's declared pre- and postconditions), `safe_state.py` (blank the beam when a run fails), `watchdog.py` (`nimbus watchdog`: the stop file, disk and progress checks) |
| `datasave/` | Optional quantem (Zarr) export beside the archive; written to a temporary name and renamed, so a file is never left half-written |
| `catalog/` | ELN/repository deposition. `record.py` (the record and its `instrument:`/`operator:` tags, built from the tree), `backends/base.py` (protocol), `backends/kadi.py` (refuses to update a record another account created), `backends/memory.py`, `config.py` |
| `tools/` | The `nimbus` CLI. One subcommand per module; see §8 |
| `companion/` | Optional browser live view over ZMQ for remote operation |
| `processing/` | Image analysis used to *decide where to point the beam* — particle finding, tilt stacks, `probe_metrics.py` (probe, disc, sharpness, convergence angle; numpy only, each with a confidence), `drift.py` (survey-to-survey shift by low-passed phase correlation, judged by the correlation of the overlap after 2 px smoothing; the best other candidate shift is recorded, and a close one marks the match `ambiguous`, e.g. one period off on a periodic specimen: warned, not refused), `particle_targets.py` (found particles with scan boxes, and their overlay plot), `ed_ring_fit.py` (the reciprocal scale from a gold pattern, behind `nimbus ed-calibration fit`; refuses an ambiguous indexing) `point_timing.py` (where the time of a LUT 4D-STEM point goes, call by call) and `descan.py` (`correct_descan`: a finished 4D-STEM run's descan corrected by quantEM, which does the fitting; nimbus finds the run, feeds it the taken points and archives an `NXprocess` record, as a new file or appended beside the raw cube). Never used to acquire. The arithmetic behind `nimbus verify-targeting` (does the parked beam land where the image says) is the top-level `targeting.py` |
| `examples/` (repo root, not in the wheel) | **Workflows**: notebooks that put the building blocks in order for a whole session — the loop and the choices visible in cells. Each defaults to `MOCK = True`; `tests/test_examples.py` runs every one on the mock |

---

## 4. The data path

```
experiment                                       # experiments/<name>/
  ├─ capability checks + instrument state        # metadata/snapshot.py
  ├─ acquire                                     # microscopes/<vendor>/ → ZMQ → servers/
  └─ sink.append(step, {"metadata": …, "haadf": frame})
                    │
                    ▼
        ZarrSink  (nxem/sink.py)                 # chunked working store, resumable
                    │  run teardown
                    ▼
        package()  (nxem/package.py)             # arrays copied in, not referenced
                    │
                    ▼
        acquisition.nxs  (NeXus/HDF5, NXem)      # the archival record
                    │  optional, last
                    ▼
        CatalogBackend.upsert() + attach()       # catalog/ → Kadi4Mat or memory
                    │  archive >= upload_max_bytes (250 MB)
                    ▼
        LargeTier.upload()  (runs/large_tier.py) # S3/MinIO, multipart; record holds URI+size+SHA-256
```

A 4D-STEM scan does not `append` whole arrays: `nxem/datacube.py` writes one
event (snapshot + survey) and pre-allocates `image_4d/real` inside it, chunked
one pattern per scan point, filling it point by point beside a `points_done`
map. That is what makes a scan larger than memory possible, and an interrupted
one resumable.

**One tree, two serialisations.** `nxem/tree.py` is a backend-neutral
intermediate representation (`Group`, `Field`). The same builder feeds the Zarr
writer and the HDF5 writer, so the two containers cannot describe the
instrument differently. They differ only in that scalars are attributes in Zarr
and datasets in HDF5.

**Why Zarr in flight and HDF5 at rest.** HDF5's single-writer/multiple-reader
mode forbids creating groups once the writer has entered it, and NXem models
acquisitions as one group per event — so HDF5 is ruled out as the live
container by the shape of the application definition, not by preference. Zarr
also fails better: chunks are independent objects, so an interrupted write
loses at most the chunk in flight, where a partially written HDF5 file can be
unreadable entirely. Resume reads the store itself rather than a separate
checkpoint, so the record of what completed cannot disagree with the data.

**Why the upload is a separate step.** Payloads at or above a size threshold
are left outside the catalog, which carries a URI, size and SHA-256 instead —
see `attach(external=True)` and `CatalogConfig.external_base_uri`. The object
store is self-hosted, so *we* are the guarantor that objects do not move, and
that checksum is the only integrity check in the system. What goes up is the
packaged `.nxs`, one object per run, and that is what keeps a single checksum
sufficient: a chunked store uploaded as many objects would need an integrity
story this system does not have.

The alternative was write-through — stream to object storage as the acquisition
runs, and skip the local copy. It was rejected because it puts the network
inside the acquisition path, where a stalled upload becomes a stalled
acquisition on an instrument whose run cannot simply be paused and resumed. So
the order is fixed: acquire to the local Zarr store, `package()` at teardown,
upload once, deposit last. Each step can fail without costing the one before
it, which is the same reason the catalogue record is rebuilt from the archive
on disk rather than from anything held in memory (invariant 9).

**Built 2026-11-11, not yet run against a real MinIO.** The threshold is
`CatalogConfig.upload_max_bytes`, default **250 MB** (`DEFAULT_UPLOAD_MAX_BYTES`;
`is_external` = at or above it). `deposit_run` sends such an archive to the
large tier — `runs/large_tier.py`, configured by `NIMBUS_LARGE_TIER_*`,
`boto3` via the `largetier` extra — and attaches `s3://bucket/<sample>/<run>/acquisition.nxs`
with size and SHA-256; the record and the preview still go to the catalogue.
The upload is **always multipart** (a single PUT caps at 5 GB, and the two only
diverge on real data, so tests assert the mechanism), hashes while reading,
checks the stored length (deleting a wrong object) and aborts on any failure.
With no large tier configured, or if the upload fails, the record references
the local file instead and a warning says so; the run never fails for it.
`external_base_uri` remains unused.

---

## 5. The four abstractions worth knowing

### Capabilities — `microscopes/capabilities.py`

Experiments are written against small `Protocol`s naming one thing an
instrument might do: `STEMImager`, `EDSSpectrometer`, `EDSMapper`,
`Diffractor`, `TEMCameraImager`, `Tiltable`/`DualTiltable`, `FocusControl`, `BeamShiftable`,
`BeamBlanker`, `DetectorMechanics`, `FunctionModeControl`, `LiveScannable`,
`InstrumentState`, `ScreenReadable`/`ScreenControl`, `MagnificationReadable`,
`OpticsControl` (condenser lenses and alignment deflectors), `BeamImager` (the
screen camera), `BeamParker` (move a parked beam without a raster).

No experiment names a manufacturer, so the same acquisition code runs on
instruments whose control surfaces share no call, no transport and no Python
version.

A Protocol only proves the *class* has the method; it passes even when the
server on the other end predates the route or the hardware is not fitted. So
capability is also negotiated **at runtime**, at connection, with three states:
present, absent, or *undetermined with a reason*. The third state is the point
— a timed-out probe means the check failed, not that no spectrometer exists.
Use `has_capability` / `require_capability`; on JEOL the results land in
`declared_capabilities` and `undetermined_capabilities`.

There is deliberately **no configuration file** describing the hardware. A
static description goes stale the first time a detector is swapped or
retracted, and it is wrong for the second instrument of the same model.

**JEOL TEM-camera workflows share hardware, not data semantics.**
`experiments.tem_camera.run_tem_camera_image` selects TEM `MAG` and returns a
`TEMCameraFrame`; `experiments.saed.run_saed` selects TEM `DIFF` and returns a
`DiffractionFrame`. Both verify mode read-back before acquisition, leave the
column in the selected mode, and refuse to cross TEM/STEM. Neither moves
detectors or apertures: the operator must retract the HAADF and prepare the
camera/selected-area aperture. `settle_s` is a caller-supplied wait for a mode
change, not a measured readiness flag. These transitions remain
hardware-unverified; follow `SAFETY.md`.

The server's shared camera capture reads the actual exposure, binning and
camera name. Real-space images travel under the `tem_image` sink payload key
and archive as `image`, not `diffraction` or HAADF. Sensor pixel pitch is
detector metadata, **not specimen-space calibration**: these images have
uncalibrated pixel-index axes and previews without a scale bar. Diffraction
retains its separate reciprocal-calibration path. Deploy the updated JEOL
server bundle before using the new `acquire_tem_image` route.

### 5a. The nanobeam alignment and its capture (JEOL)

The F200 quasi-parallel STEM alignment (the one-step route by default since 2026-12-18; the per-CM loop of 2026-12-11 as the fallback) as code, layered so
that each layer has one job and nothing above the controllers decides by
anything other than a measurement. **Built and tested on the simulated
column; not yet run on the microscope.**

- **Optics primitives** (`servers/jeol/server.py`, client, mock): `get_optics_state`
  (every lens with its value **and FLC state** — FLC is per lens and only
  `Lens3.GetFLCInfo` shows it — plus BA1, BA2, CL stigmator, PLA, Spot A, raw
  16-bit DAC), `set_deflector`, `set_lens_flc`, `release_lens_flc` (the FLC
  dialogue's Reset: the lens returns to its preset). Every setter returns
  `None` on the F200, so each write is proven by read-back. Only knobs
  identified by perturbation on the instrument are writable. Archived per
  event: each lens's DAC count is `power_setting`, never `current`.
- **`OpticsSession`** — the only way a workflow changes optics: per-write step
  caps (tight first-run values; OLf has none), a range warning, a record of every write,
  OLf never written above the operator's maximum (`olf_max`, asked every run; no fixed
  window), held only for the condensed spot (`hold_olf`) and always returned to its start
  (`return_olf`: releases FLC if the run started off FLC), and a
  restore on exit that visits every function mode the run entered (CL stig,
  PLA and FLC values are per mode; BA1/BA2 are shared). `keep()` leaves a
  finished alignment on the column; an exception always restores.
- **Observers** (`alignments/nanobeam/observers.py`) all answer with one `Observation` (values,
  confidence, reasons): `CameraObserver` (the **screen camera** — TEM Center's
  Large Screen Camera, `--beam-camera`; probe in ALIGN, disc in MAG),
  `HaadfObserver` (sharpness, SOP 6.7 only), `OperatorObserver` (y/n). Nothing
  acts below confidence 0.5. TVCAM_B is for the final capture, never the
  alignment.
- **Controllers** (`alignments/nanobeam/controllers.py`): centre (BA1 / PLA), tilt (BA2:
  the bright spot centred in its faint halo, within a tenth of the halo's width,
  on whichever of OLf 0 / ±rock shows the halo most lopsided — or, with `rock=0`, on the
  spot as the operator condensed it with OLf, which is what the per-CM loop does; a ring (the
  saturated rim of a defocused disc) is not a spot; the operator's criterion of
  2026-12-07, which replaced "the probe stays put through focus"), focus (CL3,
  OLf fixed), stigmation, aperture check (follows the bright spot through the
  rock; hands the centring to the operator). Aperture holes
  (`set_aperture_hole`, 0 = open) are a server route since 2026-12-06: the
  procedure opens the CLA at SOP 6.3; centring (`Apt3.SetPosition`) stays
  excluded. Responses measured on the spot, writes clipped to
  the caps (BA2 0x200 since 2026-12-07), fixed tries, then a handover. A
  correction whose frame shows no effect is looked at once more, then flagged
  to the operator as a possibly stale frame.
- **The SOP as data** (`alignments/nanobeam/procedure.py`): `StepSpec`s run by
  `AlignmentEngine`, with handovers, `on_fail` edges and a loop guard.
  `one_step_procedure(final_cm=0x8000, cl3=...)` is the default (SOP §3-short): CM and CL3
  in one `OpticsSession.jump_lens` write each (the named exception to the step caps; only
  CM/CL3), two BA2/BA1 passes on the OLf-condensed spot, the CA out and back in with its
  OLf-rock check, PLA untouched, then `z_focus` in MAG: the operator focuses with stage Z,
  nimbus records Z (`stage_z_um` in the summary) and hands the step back if OLf left its
  reference or CM/CL3 their typed values. `align_nanobeam(route="one_step"|"per_cm")`.
  `per_cm_procedure(final_cm=0x8000)` is the fallback (SOP 3.1–3.14 once per CM,
  0x2000 steps from CM 2000; CM 0 is the regular STEM alignment); `nimbus nbd-session`
  s12 runs it, and `align_nanobeam` (`alignments/nanobeam/align.py`, run alone in `examples/nanobeam_alignment.ipynb`) on `route="per_cm"`. By hand: CL3 focus on the HAADF image (MAG), the moves
  to vacuum and back, the OLf condense, the CL stigmator. **OLf back:** nimbus undoes its
  own OLf writes; if the operator moved the knob it asks them to turn it back (or writes
  the reference under FLC on `write`, and frees the knob before the next by-hand OLf step),
  because the mock models the panel knob as dead while OLf is under FLC — unverified on
  the column. A camera rock that would pass `olf_max` goes to the operator.
  `nanobeam_procedure()` (the old ALIGN-only CM ramp) is **superseded and wrong**, kept
  only as the engine's test fixture. With
  `camera=None` the operator does the judged steps and nimbus the
  deterministic writes. nimbus retracts the HAADF at SOP 6.3 (the operator
  still checks the DF detector); a hand-set aperture is read back; a run that
  stops asks `restore` or `keep`; every judged tilt side and check frame is
  saved as PNG plus raw `.npy`.
- **Decision records** (`alignments/decision_records.py`): one per decision — controller,
  operator or engine — with the optics before and after; JSON lines.
- **Capture**: `experiments/pointwise_4dstem` (survey → `park_beam` + pattern
  per point; size checked before the scan; saturation stops it keeping the
  data; drift re-surveys; `resume_from` re-registers to the original survey
  first; **the HAADF is moved by nimbus** — in for every survey, out for the
  patterns, restored at the end — because the F200 camera cannot see past it.
  Test with `DetectorMockMicroscope`, which enforces that; the plain mock has
  no detector mechanics and let the conflict through). A scan records its
  alignment by the session folder `align_nanobeam` wrote
  (`load_alignment_summary` into `extra_parameters`, `copy_decisions` beside
  the archive), as `examples/particle_4dstem.ipynb` does.
- **On the F200 the capture is `experiments/lut_4dstem`** (`nimbus lut-4dstem`,
  run on the column from 2026-11-20): one MDP survey, then each pattern with
  the beam placed by the MDP lookup table and held through the exposure, in one
  held MDP session. Confirmed three ways, all archived: a **targeting check**
  before the patterns (16 flat points across the whole survey field probed and
  fitted, measured = gain × survey + offset, so a HAADF offset cannot fail it;
  the bar is the r an unrelated beam reaches with probability ≤ 0.001, 0.71 for
  16 rungs, `targeting_min_r`; the old
  bright/dark ratio is recorded beside it), the same check after, and the
  virtual dark field correlated with the survey. Per point it archives the
  timings, camera stalls, byte-identical (stale) frames and peak counts per
  second; `nimbus check-points` judges the stalled points against their
  neighbours. Three opt-in speed options for the held session, 1.64 → 0.71 s
  per point on the column (2026-12-15): `lut_offset_stepping` (one centre table,
  then `set_LUT_offset` per point, read back before every frame; a mismatch ends
  the scan, the original offset is restored on every exit), `cache_reads`, and
  `camera_live` (guarded by the carry-over check, which with
  `discard_frames="auto"` also picks the discard count; the automatic choice
  first ran on the column 2026-12-17). A fourth, `camera_cache` (2026-12-16;
  **run on the F200 2026-12-17 at 51.7 ms only**: 0.45 s/pt, no stall in 64; at
  17.2 and 103.4 ms its counts did not match a snapshot's and it was refused),
  reads the live camera's frames from SightX's raw image cache
  (`sightx.get_image_cache`) because `snapshot_rawdata()` takes four exposures
  and stalls for 30 s about once in 200 calls on the F200 (8 in 1792; cache 0 in
  6003). The cache returns the latest frame with no number, so a frame is new
  when its bytes changed, and at least one new frame is skipped per point.
  **Since 2026-12-21 it is the camera route** (CLI and region notebook default)
  with no fallback: the carry-over check's templates are cache frames too
  (0.5 s settle, 5 discards), lagging frames raise `CameraCarryOverError`, and
  the old counts comparison with a snapshot (which refused the cache at every
  exposure but 3/58) is gone. `ed_exposure_step_s` refuses an exposure that is
  not a whole number of camera steps. SightX closed =
  `CameraCacheUnavailable` before anything moves, never a silent fallback.
  Patterns stay filed under `--ed-camera`'s name (the calibration key);
  `--sightx-camera` is the same camera's name in SightX.
  No drift correction *during* a scan: `drift_every` is refused.
  Before it, `reference_survey=` registers the run's own survey to an earlier
  one (the one a region was picked on), shifts the grid by the measured drift
  and refuses below `drift_min_confidence`; the shift, the confidence (with the
  raw one and the runner-up) and the reference image are archived. A resume
  registers the same way and prints the shift and confidence it used. `extra_parameters=` archives what the caller decided (e.g. a
  particle and its box) under `run_parameters.caller`.

### `Sink` — `runs/sink.py`

Three methods: `open(run_id, snapshot)`, `append(step_index, payload)`,
`close()`. The payload is a plain dict, so a sink never needs to know which
modality it is receiving. Implementations: `MemorySink` (default, test
double), `ZarrSink` (the real working store), `QuantemSink`.

**Payload keys are a contract.** An unknown key is refused rather than silently
dropped — this exists because experiments once wrote `haadf_image` while the
sink read `_haadf`, and every real run archived metadata and no data at all.

### The tree IR — `nxem/tree.py`

`Field` and `Group`, plus `nxdata()` and `collection()` helpers. Build the tree
once; serialise it twice. Any new field goes in here, not into a writer.

### `CatalogBackend` — `catalog/backends/base.py`

`upsert`, `get`, `link`, `relations`, `attach`. **`upsert`, not `create`**: a
repackaged run must update its record, never leave two claiming to describe one
acquisition. Record identifiers derive from the sample and run, never from a
number the catalogue allocates, so moving hosts is a change of configuration
rather than a re-identification of everything.

`relations` exists so `link` has a read path; without it a backend could
implement `link` as `pass` and the provenance chain would silently not exist.

---

## 6. Invariants — do not "simplify" these

Each of these looks like an accident and is a decision. Most cost an on-scope
session to learn.

1. **Never collapse "the caller did not specify" with "use our default."**
   Passing `None` for `dispersion_index` or `spot_size` means *leave the
   instrument as the operator set it*. A shared-layer default once overrode an
   operator's 2 eV/ch with 5 eV/ch, putting every peak at 2.5× its energy; the
   same pattern applied a STEM spot size to a diffraction acquisition and put
   more current on a camera than the vendor's own default allows.

2. **Check every vendor return.** Setters report failure in band —
   `{'status': 'FAILED'}`, the string `'False'` (note `bool('False')` is
   `True`), an error sentence identical for every fault. Dropping a return
   turns a refused setting into a hang several calls later.

   **And where there is no return, read the state back.** Some setters report
   nothing at all: `EOS3.SelectFunctionMode` and `SelectProbMode` return `None`,
   and PyJEM flattens every EOS fault into one identical string, so neither the
   reply nor the exception text can say whether the optics moved. The getter
   afterwards is the only evidence. Where acting on a wrong state would produce
   a file indistinguishable from a correct one, the mismatch **raises** rather
   than warning — see `select_function_mode` in `servers/jeol/server.py`.

3. **Bound every vendor call in time.** Some vendor calls neither succeed nor
   fail: PyJEM reaches TEM Center over HTTP with no socket timeout, so an
   unanswered request blocks forever with nothing to catch. Checking return
   values cannot catch a call that never returns.

4. **Record absence with a reason.** `unavailable_reasons` in the snapshot, and
   a required field is allowed to produce a validation finding rather than be
   filled with something that describes a different quantity.

5. **Never mint an identifier that resolves to nothing.** Where the standard
   defines no term, the value goes into a marked local collection and stays
   unbound. A fabricated IRI would prevent a reader distinguishing local values
   from standard ones, which is the whole purpose of binding them.

6. **Teardown must not raise.** It runs in a `finally`, so an exception there
   would replace the acquisition's. Each step is guarded separately and catches
   `BaseException`, so a second Ctrl-C cannot skip cleanup either. Cleanup that
   fails must not mask the fault that caused it (`runs.teardown.not_masking`).

7. **Nothing upstream of `catalog/` may import a catalogue client.** A lab with
   no ELN must get complete, validated archives. Asserted by
   `test_the_record_module_imports_no_catalog_client` in `tests/test_catalog.py`.

8. **Completion is recorded explicitly**, never inferred from the presence of a
   file or a frame count. An interrupted run still produces an archive, marked
   incomplete; producing no record is not a safe outcome.

9. **The archive is the source of truth for the catalogue record**, rebuilt
   from the store on disk rather than from anything held in memory — which is
   what makes a deposit retryable weeks later.

10. **Square scans only on JEOL.** The vendor reshapes width-first, which for
    an unequal buffer is a transpose relative to the `(rows, cols)` convention
    used everywhere else, and a transposed frame puts the beam on the wrong
    feature.

11. **Optics change only through `OpticsSession`.** It is what enforces the step
    caps, keeps the record of every write, and puts the column back in every
    mode the run touched. A workflow that calls `set_lens_flc` directly
    bypasses all three, and the next user inherits a column nobody can
    reconstruct. OLf is borrowed only in ALIGN (rocked, or held to condense the
    spot), never above the operator's maximum, and always returned to its
    reference; focusing is CL3's job, in MAG. OLc is never written.

12. **Act only on a confident measurement.** Every measurement returns a
    confidence, and every one is tested against pure noise, because a
    correlation scored 1.0 on noise once on this project. A controller below
    0.5 hands over to the operator rather than moving anything.

13. **A failed run leaves the beam blanked; a stopped one says why.** Each
    experiment declares its preconditions (imaging mode, screen position) in
    `runs/conditions.py` and is refused when they do not hold. On failure
    `run_context` blanks the beam (`runs/safe_state.py`), with each reply
    bounded so a dead server cannot hang the cleanup. A stop request (Ctrl-C,
    or the watchdog's stop file) ends a long experiment at its next step, the
    ordinary way; the run is marked incomplete and the reason written to
    `entry/nimbus_events`. Never retake or "fix" a point silently: the
    ~30 s camera stalls are flagged per point, not repeated.
14. **Building blocks in the package, workflows in notebooks** (user,
    2026-12-13). An experiment, procedure or processing function is a
    building block: one acquisition, closed-loop step or analysis, with its
    own safety checks and archiving, tested on its own. A **workflow** — the
    order of blocks for a session, its loop, and the choices (which targets,
    skip or stop when one fails, when to ask the operator) — is a notebook in
    `examples/`, never a new module. Every user's needs differ slightly; an
    edited notebook transfers, a module per user does not. Add to the package
    only a *general* block a workflow lacks. A notebook passes its decisions
    into each run (`extra_parameters`) so the session can be replayed from the
    archive. `particle_loop` predates this rule (`examples/particle_eds.ipynb`
    replaces it after a run on the column); do not copy it. Every archive keeps
    the run's parameters, `caller` included, in `entry/nimbus/run_parameters`.

---

## 7. Conventions

**Sample identifiers** — `<institute>-<material>-<yyyymmdd>-<nn>`, optionally
suffixed `-<letter><digits>`. Lower case, ≤ 32 characters. See
`metadata/conventions.py`. They are the join key between the run directory, the
archive and the catalogue record. `<material>` must be registered in the site
vocabulary (`nimbus materials add <token> --elements <symbols>`), because the
elements become `sample/atom_types`, which NXem requires. These are
locally-scoped identifiers with a documented format, not globally resolvable
PIDs — do not describe them as persistent.

**Environment** — site facts come from the environment, never from source:

| Variable | Purpose |
|---|---|
| `NIMBUS_MICROSCOPE_HOST` | where the server is |
| `NIMBUS_DATA_ROOT` | where runs are written |
| `NIMBUS_INSTITUTE_CODE`, `NIMBUS_INSTRUMENT_LOCATION` | site identity |
| `NIMBUS_OPERATOR`, `NIMBUS_OPERATOR_ID`, `NIMBUS_OPERATOR_ORCID` | who acquired it (`NXuser`) |
| `NIMBUS_MATERIALS_FILE`, `NIMBUS_USERS_FILE` | site vocabularies. **A materials file replaces the built-in list rather than extending it** |
| `NIMBUS_CATALOG_HOST`, `NIMBUS_CATALOG_PAT` | catalogue. **Absence of the host is what turns deposition off** — not a flag. Tests deposit too: unset it before running them on a configured machine |
| `NIMBUS_CATALOG_CA_BUNDLE`, `NIMBUS_CATALOG_INSECURE`, `NIMBUS_CATALOG_EXTERNAL_BASE_URI` | catalogue TLS trust (`INSECURE=1` is demonstration only), and an unused external base URI |
| `NIMBUS_LARGE_TIER_ENDPOINT`, `_BUCKET`, `_ACCESS_KEY`, `_SECRET_KEY` | the S3/MinIO large tier for archives ≥ 250 MB. Either endpoint or bucket unset = no large tier |
| `NIMBUS_CAMERA_LENGTHS_FILE`, `NIMBUS_ED_CALIBRATION_FILE` | operator-supplied calibrations |
| `NIMBUS_COMPANION_TOKEN_FILE` | overrides where the companion keeps its access-token file |
| `NIMBUS_REPLY_TIMEOUT_S` | the base of the client's reply deadline, in place of 600 s (the request's own durations are still added); `0` = no bound |
| `NIMBUS_WIRE_CHECK` | `refuse` (default), `warn` or `off`: what the client does when a message does not match the wire schema |
| `NIMBUS_PYJEM_HTTP_TIMEOUT_S`, `NIMBUS_PYJEM_HTTP_REUSE`, `NIMBUS_SERVER_STACK_DUMP_S` | **server side** (JEOL): the bound on every PyJEM HTTP call, connection reuse (off by default), and a repeating stack dump for diagnosing a hung server (off by default; e.g. `120`) |

**Operator identity comes from the environment, never the OS login.** On a
shared instrument account the login name is wrong for everyone but one person
and undetectable downstream. Where nobody has identified themselves the
`NXuser` group is absent rather than guessed.

**Dependencies.** Core is deliberately small — `numpy`, `pyzmq`, `tqdm`,
`zarr>=3`, `h5py>=3`, `pillow`. The storage libraries and Pillow (the
archive's preview image) are core rather than optional because archiving is
the default path for every experiment, and a package whose default path raises
`ImportError` — or silently skips a step — is broken. Python ≥ 3.11 (zarr 3
requires it); the microscope-PC servers are a staged copy and never install
the package.

**A new runtime dependency** must be used on a path that matters and have no
stdlib/numpy equivalent of reasonable size. It goes in core only if the default
acquisition → archive path needs it; otherwise in an extra, imported lazily,
with the error naming the extra. `tests/test_declared_dependencies.py` fails
on any third-party import in `src/` that pyproject does not declare.

Extras, reported through `_optional.py` when absent: `analysis`
(scikit-image/learn, scipy, opencv-headless, mrcfile — for *deciding where to
point the beam* and for aligned tilt stacks, never for acquiring), `catalog` (kadi-apy), `largetier` (boto3, for the
MinIO upload), `nxem` (pynxtools, pinned, for validation), `companion`
(fastapi/uvicorn), `quantem`, `plot` (matplotlib), `zarr` (a redundant alias
of the core pins), `dev` (pytest). CI pins ruff itself; it is not a dependency.

**Never install `pynxtools[em]` into an environment that runs the Zarr sink.**
The `em` extra pulls `pyxem`, which pins `zarr<3`. The failure is not an import
error but a silently downgraded zarr, and a store `package()` cannot read. Bare
`pynxtools` (the `nxem` extra) has no zarr dependency and carries the NXem
definition and the validator.

The acquisition half must stay importable without any extra, because it runs
where installing things may be impossible. `opencv-python-headless`
specifically: the GUI build additionally needs GTK/glib shared objects, which
a locked-down instrument PC does not have and cannot easily be given.

---

## 8. The CLI

`nimbus <subcommand>`, one entry point (`tools/__main__.py`), each subcommand a
module in `tools/` imported lazily.

`acquire`, `check-archive`, `check-catalog`, `check-link`, `check-points`,
`stage-server`, `login`, `logout`, `preview`, `plot-4d`, `deposit`, `package`,
`materials`, `camera-lengths`, `ed-calibration`, `import-capture`,
`verify-targeting`, `probe-currents`, `nbd-session`, `lut-4dstem`, `watchdog`,
`correct-descan` (quantEM, after the scan), `companion`.

**The command line is not the main interface and should not become one.** A
session that finds targets and points the beam has parameters, branching and
analysis between steps — none of which a flag expresses well. Those are
notebooks in `examples/` (invariant 14). The CLI covers bring-up, single
frames, single scans, and the diagnostics.

---

## 9. How this package is tested

~120 test modules under `tests/`, run by CI (`.github/workflows/ci.yml`) on a
bare install, with every extra, and on the staged server bundles. Three habits matter more than coverage:

**Validate generated artifacts, not writer functions.** A unit test asserts
what the code *builds*; only running the reference validator against a written
file asserts what the file *is*. Defects have survived a full suite and been
caught only this way — including one where the direct build→HDF5 path was
correct and the path through the Zarr working store was not, because Zarr
attributes are JSON and numpy dtypes do not survive the round trip.

**Doubles must model the real service, not its documentation.**
`tests/fake_kadi.py` models measured behaviour, including behaviour that is
inconvenient — e.g. that `add_metadata(force=True)` replaces a flat metadatum
and silently does *not* replace a nested one. Green tests against a wrong
double are worse than no tests. `tools/check_catalog.py` exists to settle what
a double cannot, against a live instance.

**Contract suites over shared protocols.** `tests/test_catalog_contract.py`
runs every backend through the same behavioural requirements — idempotency,
independence from service-assigned identifiers, links readable after writing —
because a method signature cannot express any of them.

Instrument-dependent behaviour is exercised through `MockMicroscope` and, for
JEOL, the vendor's offline stubs. **Failure is tested too:** `microscopes/faults.py`
injects the faults seen on the instruments (an EOS error at any call, a PyJEM
timeout, a stale server, a disconnect, a full or read-only disk) into the mock,
and each long experiment is checked to end safe — beam blanked, hold released,
data kept, the real fault reported rather than a cleanup error. When a stub cannot supply a value honestly,
the client declines to record it rather than archiving the stub's canned
answer.

**Examples are tested like code.** `tests/test_examples.py` runs every notebook
in `examples/` top to bottom on the mock, and fails one saved with outputs, one
not defaulting to `MOCK = True`, or one leaving catalogue deposit on in mock
mode (a mock run once tried to deposit into the real catalogue).

---

## 10. Where to start, by task

| Task | Start here |
|---|---|
| Build a session for a user | Copy the nearest notebook in `examples/` and edit it; add to the package only a general block it lacks (invariant 14). Never a new `experiments/` module per workflow |
| Add a modality | `microscopes/capabilities.py` for the Protocol, then a client method per vendor, then the server route, then an experiment |
| Support another instrument | A client subclass in `microscopes/<vendor>/` and a server module. Nothing above them changes |
| Add a metadata field | `nxem/tree.py` / `build.py`, and `metadata/snapshot.py` if it comes from the instrument. Never in a writer |
| Add an ELN or repository | Implement `CatalogBackend` (five operations), register the backend, and pass the contract suite |
| Change what a run writes | `runs/storage.py` (`archived_run`, `_finish_run`) and `nxem/sink.py` |
| Understand a failure mid-run | `runs/errors.py` for classification and retry, `runs/teardown.py` for what is guaranteed |
| Diagnose an instrument link | `nimbus check-link`, then the server console. The client stack only ever says "no reply yet" — **instrument the server** |
| Change the nanobeam alignment | `alignments/nanobeam/procedure.py` (the steps), `alignments/nanobeam/controllers.py` (how a step converges), `alignments/optics_session.py` (caps, restore). Test on `MockMicroscope`, whose `beam_model` reproduces the logged F200 behaviour |
| Change the 4D-STEM capture | `experiments/lut_4dstem` (the F200 route) or `experiments/pointwise_4dstem`, and `nxem/datacube.py`; the mock's `specimen` (a `SpecimenPhantom`) gives position-dependent patterns and drift |
| Add or change a server route | the server's `_dispatch`, the client call, **and** the route in `servers/wire_schema.json` (bump `wire_version`, record the hash in `tests/wire_schema.sha256`); `tests/test_wire_schema.py` fails on a served route that is not described |

---

## 11. Reading the code

The docstrings are unusually long on purpose. Where a comment explains why
something is not written the obvious way, it is normally recording a
measurement made on a real instrument, and the obvious way was tried first.
Prefer reading the docstring over inferring intent from the code, and preserve
that reasoning when editing — a decision whose justification is deleted gets
re-litigated, usually at an instrument.
