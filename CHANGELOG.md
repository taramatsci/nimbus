# Changelog

## Unreleased

The nanobeam alignment takes the operator's **one-step route** by default
(user decision 2026-12-18). The scan scale reached by that route was the same
on two days (1.72× nominal at CM 8000, CL3 A500, 100k). **`align_nanobeam`'s
default changes**: pass `route="per_cm"` for the per-CM loop. Mock only: neither
route has run on the column. The JEOL server is unchanged.

### Added

- **`one_step_procedure`** (SOP §3-short). CM goes straight to the final CM,
  and CL3 to the value you give (`cl3=`), in one write each; without `cl3` you
  focus with CL3. In ALIGN over vacuum, with the CA and HAADF out, you condense
  with OLf and BA2/BA1 are trimmed twice (`passes=`). The CA goes back in and is
  checked by an OLf rock. PLA is not touched.
- **Focus by stage Z, Z recorded.** On the specimen you focus with stage Z only,
  and nimbus reads Z (`stage_z_um` in the alignment summary). If OLf has left
  the value the run started with, or CM/CL3 their typed values, the step is
  handed back until they are restored. An OLf refocus moved the scale by +2.3 %
  on 2026-12-18.
- **`OpticsSession.jump_lens`**: CM or CL3 in one FLC write to a recorded
  target, past the step cap. This is the one named exception to the caps: only
  CM and CL3, each jump recorded and restored like any FLC write.
- `align_nanobeam(route=..., cl3=..., passes=...)`. The summary carries
  `route`, `cl3`, `olf_reference` and `stage_z_um`. Both example notebooks
  have `ROUTE` and `CL3`.
- **`nimbus correct-descan <run>`** and `nimbus.processing.descan.correct_descan`:
  the descan of a 4D-STEM run corrected by quantEM, after the scan. quantEM's
  `CenterOfMassOriginModel` measures each pattern's centre of mass, fits it over
  the scan (a plane by default, user 2026-12-22; `--fit parabola|bezier_two|constant`)
  and resamples every pattern so its fitted origin sits at one place. The run is
  a run id, a run directory or its `acquisition.nxs`. By default a new file,
  `acquisition_descan_corrected.nxs`, is written beside the archive: a copy with
  the corrected cube in the raw one's place, so `plot-4d` and quantEM's
  `read_nxem` read it unchanged. `--append` adds the corrected cube to the
  archive itself instead, beside the raw cube, which is never changed. Each
  output carries an `NXprocess` record: quantEM's version and commit, the fit,
  the residual, the measured and fitted origins, the plane in px per step and
  px per nm. `--max-residual` refuses, writing nothing. Needs `nimbus[quantem]`
  (torch), never on the instrument PC.
  - **The background comes off before the centre of mass is measured** (each
    pattern's median subtracted, pixels under 5 % of its peak zeroed:
    `--background median`, `--threshold`; for measuring only, the shifted
    patterns are unaltered). Measured on the whole frame, two 20x20
    cross-grating runs on the F200 (2026-12-22, ~1000 px frames) gave about half
    the expected descan and 1.6-5.1 px rms scatter; on a synthetic run with a
    camera offset, 5 % of it. `--background none` keeps the whole frame.
  - **`--method brightest`**: the direct beam's brightest spot, refined to a
    centroid (`--beam-window`), instead of quantEM's centre of mass; quantEM
    still fits and shifts.
  - **Every correction is checked**: the direct beam is found by its brightest
    spot in the raw and corrected patterns, and its spread across the scan
    printed before and after, with `removed` or `NOT removed` (over 2 px left;
    exit code 1, the file is still written).
  - torch's CUDA probe warnings are silenced (pcstem44 has no usable GPU driver).

  Tested on synthetic and simulated runs; the two F200 runs were corrected
  before these changes.

### Changed — SightX is the camera route of a 4D-STEM scan (user decision 2026-12-21)

On the F200 on 2026-12-21 the SightX cache was refused at 2/58 s (counts
x0.655 of a snapshot's) and at 3/58 s. The scan then fell back to the
per-point snapshot camera, and with `point_settle_s=0` (safe only on the
cache route) the patterns overlapped. Where the cache was not used, 30 s
snapshot stalls came back.

- **`nimbus lut-4dstem`, `examples/region_4dstem.ipynb` and
  `examples/particle_4dstem.ipynb` start and stop the camera at each point
  through SightX by default** (user decision 2026-12-22; `--camera-cache` is
  off, `CAMERA_CACHE = False`, as `run_lut_4dstem`'s own default). On the F200
  (same carbon box, 15×15, 2/58 s) it ran at 0.70 s per point with no 30 s
  stall, and its descan-corrected average showed no halo. The SightX cache
  (`--camera-cache` / `CAMERA_CACHE = True`) ran at 0.58 s per point, but even
  at 5 discards its descan-corrected average kept a faint halo of the previous
  point. SightX must be open on the microscope PC either way.
- **The SightX cache discards 5 frames per point** (`discard_frames="auto"`,
  2026-12-22), checked by the carry-over check at that count instead of the
  check choosing 1, 2 or 3. On the F200 (2/58 s, 15×15, the same box) the
  frames held a faint ghost of the beam near the previous point: clearly at 1
  discard, slightly at 2, not by eye at 5, which matched the per-point camera
  (hold correlation BF −0.54/−0.62, −0.57, −0.67; per point −0.67). The check
  passed at 1 every time: a ghost of a few percent is inside its pass mark.
  0.57 s per point at 5 against 0.42 at 1. 3 and 4 are untested. Runs taken
  with fewer discards carry the ghost.
- **The per-point camera goes through SightX too** (2026-12-22). When the camera
  is not live across the hold, the picture at each point is SightX's
  `snapshot_rawdata()` (5.2 s stalls on 12-17 instead of detectorext's 30 s, at
  about the same rate). The camera starts only after the beam is on the point,
  so no frame can hold another point. `run_lut_4dstem(snapshot_camera=...)` and
  `nimbus lut-4dstem --snapshot-camera`: `"sightx"` (default) or `"detectorext"`,
  which is kept as a control. `"sightx"` needs the MDP hold and SightX open;
  otherwise it is refused before anything moves. The reply still names
  `TVCAM_B`, so the ED calibration key is unchanged. In `region_4dstem.ipynb`,
  `CAMERA_CACHE = False` no longer turns on the detectorext live camera.
  **Server change: wire schema 1.5** (`mdp_hold_begin` takes `snapshot_camera`).
  Re-stage the JEOL server, or a per-point SightX scan is refused at the hold
  before any pattern.
- **No fallback to another camera.** The counts comparison with the snapshot
  (`CACHE_COUNTS_RATIO`, `counts_ratio`) is removed. The carry-over check's
  templates now come from the cache too (0.5 s settle, 5 discards), so it
  judges lag only. Frames that lag at every discard count raise
  `CameraCarryOverError` before any pattern. An inconclusive check (no
  contrast between its two points) runs with 3 discards and says it is not
  verified. The 0.1 s point settle stays the default.
- **The exposure is given in camera steps.** `--exposure 3/58` is accepted;
  `--exposure` and `ED_EXPOSURE` values that are not a whole number of 1/58 s
  steps (to 0.5 %) are refused before anything moves, instead of being snapped
  by the camera. `run_lut_4dstem(ed_exposure_step_s=...)` and
  `exposure_in_steps()`; the step is archived (`ed_exposure_steps`). Exact
  steps such as 2/58 are taken as asked (checked in the SightX GUI,
  2026-12-21).
- The cache route ran on the column on 2026-12-22: 225 patterns at 0.4 s/pt,
  no stall, carry-over clean at 1 and 2 discards. The per-point SightX camera
  is mock only.

### Fixed

- **A resume no longer refuses a survey of the same field.** On the F200 on
  2026-12-18 a resume after Ctrl-C refused with confidence 0.37 (< 0.5). Offline,
  every pair of that session's surveys scored 0.31–0.38, also two taken minutes
  apart, while the shifts found agreed to ±0.3 px: the confidence compared raw
  pixels, and survey noise dominates single pixels. It is now judged on the
  overlap after 2 px smoothing: the same surveys score 0.87–0.92, pure noise
  stays below 0.25. This applies to every user of `measure_drift`: resume,
  `reference_survey=` registration (region and particle 4D-STEM), drift
  correction during point-by-point 4D-STEM and particle EDS drift. The raw value
  is kept as `raw_confidence`.
- **The shift is found on the phase correlation low-passed at the same scale.**
  On a sparse field under survey noise the plain phase correlation found a wrong
  shift 17 times in 20 (synthetic); now 0 in 20. On a clean field it is also
  more precise (0.03 px median, was 0.14). The 12-18 shifts moved by at most
  0.4 px.
- **A periodic specimen is flagged, not refused.** On the cross-grating a shift
  one lattice vector off matched almost as well (0.82 vs 0.91). The best other
  candidate shift is now recorded (`runner_up_shift`, `runner_up_confidence`),
  and when it comes within 0.2 the match is `ambiguous`: nimbus prints a
  `[WARN]` and registers anyway. A resume now also prints the shift and
  confidence it used. Every 12-18 grating pair is flagged.

### Documentation

- SAFETY.md: the jump exception, and focus by Z with the lens state fixed. The
  README and llm.md describe the one-step route as the default and the per-CM
  loop as the fallback. `nimbus nbd-session` s12 still runs the per-CM loop.

## 2.5.2 — 2026-12-18

The 4D-STEM targeting check refused scans whose beam was landing correctly. On
the F200 on 2026-12-18 it (6 grid points, r ≥ 0.9) failed 6 of its 10 checks
before a scan although, pooled over all eight archived ladders, the beam landed
within one survey pixel (7.8 nm) of where it was sent. **The check's default
changes:** it now draws its ladder from the whole survey field and sets its bar
from the number of points it probed. Client only: the servers are unchanged.

### Fixed

- **The ladder: 16 points across the survey field, not 6 on the scan grid.**
  Each is the flattest point near its level, 10 % inside the field's edges and
  at least 8 survey pixels from the others. A small grid had no contrast to
  test: a 4×4 grid at 30 nm spanned 11 survey pixels of gold texture. The
  mapping from survey pixel to beam is one map for the field, so the field tests
  the grid's points too. The grid's brightest and darkest points are still
  probed (the ratio test and the carry-over check use them).
- **The bar is derived, not fixed.** By default the ladder must reach the r that
  a beam landing somewhere unrelated reaches with probability ≤ 0.001
  (Student's t, n − 2 degrees of freedom): 0.71 for 16 points, higher if fewer
  points could be placed (`targeting_min_r`). `--min-targeting-r` /
  `min_targeting_r` still set it by hand; the record says which
  (`min_r_source`), with `n_rungs` and `ladder_source`.
- A failed check's table names each rung's survey position and the bar.

### Known limitation

- On a periodic specimen a beam off by exactly one period reads the same levels
  and passes. The grid-only ladder had the same blind spot.

## 2.5.1 — 2026-12-18

Found on the F200 on 2026-12-18, in the first column test of the watchdog's
server stop, a resume and the targeting check. **The JEOL server changed: re-stage it.**

### Fixed

- **A watchdog server stop no longer ends `nimbus lut-4dstem` in a traceback.**
  The client recognises its own server's stop (`ServerStopped`, a
  `RuntimeError`, disposition `NEEDS_HUMAN`) and prints `stopped: <reason>`, the
  patterns kept, how to resume once the stop is cleared, and that the HAADF was
  left out. Exit code 3.
- **A failed targeting check or a refused resume prints one `refused:` line**
  (exit code 2) instead of a traceback. A resume refused because the surveys do
  not register now says that no command-line override exists.
- **The server answers `get_detector_inserted` during a stop.** It is a read
  and was missing from the read-only set, so the stop refused it. Detector
  moves stay refused.
- **The HAADF restore is tried once.** A refused restore warned twice; it now
  warns once, and says to insert the HAADF by hand when the server is stopped.
- **A refused resume no longer says "Nothing was acquired"** of a run that
  keeps its earlier patterns. A run refused before any survey no longer says
  its survey and targeting readings were saved.

### Documentation

- The README's status table: the watchdog's server stop (stop mid-scan, refusal
  while stopped, clear) and the automatic discard count have run on the F200.

## 2.5.0 — 2026-12-18

Held 4D-STEM scans on the F200 take 0.45 s per point instead of 0.53 s and,
over 64 points, never stalled, with the new SightX camera cache at a 51.7 ms
exposure. **The JEOL server changed: re-stage it** (wire schema 1.4) to use
the new option. Nothing changes without it. The TFS server is unchanged.

### Added

- **SightX's live image cache as a camera route for held 4D-STEM scans
  (`nimbus lut-4dstem --camera-cache`, `run_lut_4dstem(camera_cache=True)`), off
  by default.** PyJEM's `snapshot_rawdata()` takes four
  exposures per frame and, on the F200, stalled for 30 s in 8 of 1792 calls
  (2026-12-16, a standalone script without nimbus or the MDP). SightX's cache
  delivered 6003 frames without a stall, one per exposure.
  - SightX must be open and the server started with `--sightx-camera`
    (`nimbus stage-server --sightx-camera bottomCCD`). Otherwise the scan is
    refused before anything moves (`CameraCacheUnavailable`).
  - The cache gives the latest frame, without a number or timestamp. At each
    point nimbus skips at least one new frame and keeps a later one. The
    carry-over check chooses 1, 2 or 3, and also compares the counts with a
    snapshot's. If it fails, the scan uses the per-point snapshot camera.
  - If no new frame arrives within 3 s plus ten exposures, the scan ends, the
    patterns taken are kept and the run can be resumed.
  - Patterns are still filed under the `--ed-camera` name, so diffraction
    calibrations apply. The archive records the route.
  - **Run on the F200 on 2026-12-17** (8x8 on a cross-grating, CM 8000,
    200 mm, with `--lut-offset --cache-reads`): at 51.7 ms (3/58 s) the cache
    took **0.45 s per point with no stall in 64 points**, against 0.53 s and one
    30 s stall for `--camera-live` on the same area. The carry-over check
    passed and the automatic discard count chose 1 (0 for `--camera-live`), the
    first column run of the automatic choice.
  - **At 17.2 ms (1/58 s) and 103.4 ms (6/58 s) the cache was refused:** its
    frames were of the right point but had 0.32x and 6.2x the counts of a
    snapshot at the same exposure, while the snapshot's counts followed the
    exposure. The cause is not known. Both scans fell back to the per-point
    camera, as designed, and each stalled once. Until the cause is found, use
    the cache at 51.7 ms.

## 2.4.0 — 2026-12-17

Catalog deposits only. Neither microscope server changed, so nothing needs
re-staging.

### Added

- **Every catalog record is tagged with its instrument and operator:**
  `instrument:<site>-<model>` and `operator:<username>`, so "every F200 run"
  and "every run of mine" are searches in Kadi. A tag is left out when the
  model or username is unknown. Two instruments of one model at one site share
  a tag. Records already in Kadi gain the tags when they are deposited again;
  the operator tag needs an archive written from this version on.
- **The archive records the operator's username** in NXem's own field,
  `NXuser/facility_user_id`, from `nimbus login` or `NIMBUS_OPERATOR_ID`.

### Fixed

- **A deposit no longer overwrites a Kadi record another account created.**
  Identifiers are shared across the whole Kadi instance, and an existing record
  the token could edit was updated whoever owned it. It is now refused before
  anything is written (`CatalogOwnershipError`), and the run stays archived
  locally with the refusal in its manifest. A record whose creator Kadi does
  not report is refused too. `nimbus check-catalog --write` has a fifth probe
  that checks the creator is reported; **it has not been run on a live
  instance.**

## 2.3.0 — 2026-12-16

Held 4D-STEM scans on the F200 take 0.71 s per point instead of 1.64 s, with
three opt-in options on. **The JEOL server changed: re-stage it** (wire schema
1.3). With an older server the client warns and the scan loads a table per
point, as before. The TFS server is unchanged.

### Added

- **LUT offset stepping for held 4D-STEM scans (`nimbus lut-4dstem
  --lut-offset`, `run_lut_4dstem(lut_offset_stepping=True)`), off by
  default.** Loading a one-point table per point (`set_LUTscansetting`) took
  ~300 ms of every point. With the option, the table is loaded once at the
  centre and each point moves it with PyJEM's `set_LUT_offset` (~23 ms). The
  server reads the offset back at every point, before the frame; a mismatch
  ends the hold and the scan. A controller whose read-back has no `LUTOffset`
  refuses the mode with a reason and the scan loads a table per point. The
  offset found when the hold opened is restored on every exit path. Each
  pattern records how the beam was placed (`positioning`) and the offset read
  before and after the frame; a change counts as a beam that moved. The run
  archives `mdp_beam_positioning`, and `mdp_lut_offset_refused` when refused.
  The carry-over check's live hold runs with offset stepping too, so a beam
  the offset failed to move fails it.

  Run on the F200 on 2026-12-15, the same 8x8 grid on the same spot (median
  per point):

  | Options | s/point |
  |---|---|
  | none (a table per point) | 1.64 |
  | `--lut-offset` | 1.37 |
  | `--lut-offset --cache-reads --camera-live` | 0.71 |

  The beam went to the same places: the correlation of the virtual images with
  the survey matches the table-per-point run (dark field -0.82 and -0.85,
  against -0.89), and no offset read back wrong. The virtual images of the
  three runs have not been compared directly. The camera's known ~30 s stalls
  hit 8 of the 353 patterns taken with offset stepping and none of the 64
  without; they were seen before this option existed, and these are too few to
  say whether it matters.
- **`examples/region_4dstem.ipynb`:** one HAADF survey, a box typed or drawn on
  it, and one 4D-STEM scan of that box, registered to the survey so drift since
  then is corrected. Used on the F200 on 2026-12-15.

### Changed

- **With `--camera-live`, nimbus chooses how many frames to discard after each
  beam move.** `--discard-frames` (`discard_frames=`) now defaults to `auto`
  instead of 1: the carry-over check tries 0, 1 and 2 and the scan uses the
  first that passes. If none does, the camera is started and stopped per point,
  as before. A number is still accepted and is checked alone. Every attempt is
  archived in `carry_over_check.attempts`, with its scores and a residual ratio
  (how far a frame is from its own point's templates, about 1 when clean).
  **Mock-tested only:** the F200 runs above discarded 1 frame.

## 2.2.1 — 2026-12-14

A calibration fix: the archive no longer passes off a scale measured under one
condenser setting as true under another. The JEOL and TFS servers are
unchanged (no re-stage). Mock-tested only.

### Fixed

- **Diffraction calibrations are keyed by CM.** CM changes the reciprocal
  scale at a fixed camera length: 8.5 % at 80 mm on the F200 between CM 0 and
  0x8000 (2026-12-11). Until now one entry was applied at every CM. An entry
  now names the CM it was measured at (`ed-calibration add --cm 8000`, in
  hexadecimal as the FLC dialogue shows it), and the JEOL client reads CM
  through `get_optics_state` to look a pattern up. It reads once per held
  4D-STEM scan and once per pattern otherwise. A pattern whose CM cannot be
  read gets no reciprocal axis. Each pattern archives the CM it was matched at
  (`cm_dac`). `ed-calibration fit` and `plot-4d` take the CM from the archive:
  from the pattern geometry, or for older scans from the event's `lens_cm`.
  `--cm` gives it when the archive has neither. CL3 is not in the key: after
  the alignment it stays fixed for that CM, and focusing goes back to OLf.
- **Entries recorded before 2.2.1 apply to nothing until given their CM.**
  `nimbus ed-calibration migrate` shows each one with its note and asks for its
  CM, after copying the file aside (`ed_calibration.json.before-cm-<time>`).
  `--camera … --camera-length … --binning … --illumination … --cm …` migrates
  one entry without asking. `ed-calibration list` shows the CM and flags
  entries without one. **On the F200, run `nimbus ed-calibration migrate` once
  after pulling:** the 80 mm and 120 mm STEM entries were measured at CM 0x8000.
- **Real-space scales say where they came from.** A HAADF frame carries
  `pixel_size_source`: `vendor_reported` on JEOL and TFS (the instrument's own
  scale for the magnification, never checked against a specimen). The archive
  writes it beside each image (`image/acquisition/pixel_size_source`). When CM
  is under free lens control, it also writes `pixel_size_caveat`. There the
  instrument's scale is not a specimen distance: on the F200 at 600k the true
  scale goes from 0.59 to 1.02 nm/px between CM 0 and 0x8000, while the
  instrument reports 0.65 throughout, and the scan rotates −4.42° per 0x1000.
  A LUT 4D-STEM archive's `scan_axes_note` says the same, and
  `scan_axes_scale_source` names the source. The metres themselves, and where
  the beam goes, are unchanged. A scan-calibration store that measures the
  scale and moves the beam by it is planned for 2.4.0.

## 2.2.0 — 2026-12-13

The JEOL and TFS servers behave as in 2.1.0: only their comments changed.
A server staged for 2.1.0 still works, but the client warns at connect that
its revision differs; re-stage to clear the warning. Nothing new in this
version has run on an instrument yet.

### Changed

- **`nimbus.workflows` is split** into `nimbus.procedures` (autofocus, beam
  shift, eucentric height, grid scan, stage alignment, live view, EDS map
  scan, stage bookmark) and `nimbus.alignments` (`optics_session`,
  `decision_records`, `check_frames`, and `nanobeam/`: `procedure` (was
  `nanobeam_procedure`), `controllers` (was `alignment_controllers`),
  `observers`, `normal_stem`). "Workflow"
  now means a session in an `examples/` notebook. `nimbus.workflows` still
  imports, with a `DeprecationWarning`: every old submodule path resolves to the
  same module object at its new path, so private names and `mock.patch`
  targets keep working. It will be removed in a later release. The JEOL
  server's comments changed; its behaviour did not.

### Added

- **`alignments.nanobeam.align.align_nanobeam`**: the nanobeam alignment as one
  call — it saves the normal-STEM baseline (for `return_to_normal_stem`), runs
  the per-CM loop, and writes every decision to the session folder, also when
  the run fails. It returns `completed`, who judged each step, and a
  `summary()` for an acquisition's `extra_parameters`; `write_decisions(dir)`
  copies the log beside an archive. Who judges a step is a parameter
  (`camera`, `camera_for`), so the same call runs with fewer answers as the
  camera controllers are settled. `olf_max` is required. It also saves
  `alignment_summary.json`, so a later session names the alignment by its
  folder (`load_alignment_summary`, `copy_decisions`). `alignments.nanobeam.
  simulated` gives the mock a motorised CA and a simulated operator for it.
  Mock only; the algorithm itself is unchanged and still being worked on.
- **`examples/nanobeam_alignment.ipynb`**: the alignment alone — the starting
  state, `align_nanobeam`, what it did (who judged each step, the decisions,
  the check frames), and, as a separate cell for the end of the day, the
  return to normal STEM from the saved baseline.
- **`examples/particle_4dstem.ipynb` records the alignment its scans use**:
  `ALIGNMENT_SESSION` names an alignment already done, or `ALIGN = True`
  aligns first. Its summary is archived with every particle's run and its
  decision log copied beside each archive.
- **`examples/particle_eds.ipynb`**: the session `particle_loop` runs as one
  function, as cells — survey, particles found, the operator confirms, then
  `run_point_eds` (or `run_point_multimodal` for a pattern too) at each
  particle, one run per particle, with the particle and how it was chosen
  archived. Each particle's HAADF is registered to the survey afterwards and
  the drift reported (not corrected). Mock only; `particle_loop` stays until
  this notebook has run on the column.
- **`run_point_eds` / `run_point_multimodal`: `settle_s`** (wait between
  parking the beam and the spectrum, TEM-raster route; default 0, as before)
  and **`extra_parameters`** (the caller's decisions, archived under
  `run_parameters.caller`; refused before the column if not JSON).
- **`find_particle_targets(image, None)`**: particles as points, without scan
  boxes, for a workflow that takes one acquisition per particle.

### Removed

- **`nanobeam_capture.align_and_scan`** (align, ask the operator, scan): it is a
  session, not a building block. The alignment is now the block
  `align_nanobeam` (run alone in `examples/nanobeam_alignment.ipynb`), and a
  scan after it is `particle_4dstem.ipynb` with the alignment's session
  folder, or `nimbus lut-4dstem` for a plain grid.
  `nimbus.workflows.nanobeam_capture` no longer imports. Run on the mock only.

### Fixed

- **A run's parameters are archived** (`entry/nimbus/run_parameters`, JSON).
  Until now the snapshot's `parameters` — dwell, settle, beam position, what
  was asked — reached no field in any archive except the 4D-STEM datacube, so
  a point-EDS or particle run could not be replayed from its archive. Written
  once per run, from the run's first snapshot (so a `particle_loop` archive
  holds the first particle's). The validator reports nothing new.
- The 2.1.0 changelog listed a known limitation that is not one:
  `nanobeam_capture` does capture on the F200, because `run_pointwise_4dstem`
  hands over to the LUT route on JEOL. The entry is corrected in place.

## 2.1.0 — 2026-12-13

Entries marked **mock only** have run on the simulated microscope only.
Re-stage the JEOL server: the wire schema, the watchdog thread, the unsigned
HAADF read and the per-call timing are server changes.

### Added

- **CI** (`.github/workflows/ci.yml`): lint; the suite on a bare install
  (Python 3.11 and 3.14) and with every extra the tests use (3.14, where NXem
  validation may not skip); the staged servers under the microscope PCs' own
  Python, NumPy and pyzmq on Windows; and a weekly non-blocking run against
  the newest numpy, zarr, h5py and pynxtools.
- **`tests/test_declared_dependencies.py`**: every third-party import in `src/`
  is declared in the group the table says, vendor modules stay in the
  servers, and every declared dependency is used.
- **JEOL function-mode switching by name.** `select_function_mode("MAG")`
  drives `EOS3.SelectFunctionMode` within the current imaging mode — MAG /
  MAG2 / LowMAG / SAMAG / DIFF in TEM, Align / SM-LMAG / SM-MAG / AMAG /
  uuDIFF / Rocking in STEM. The name is resolved against `GetTemStemMode()` at
  the moment of the call, because the index means different things on either
  side, and the result is confirmed by read-back: a mismatch raises. Entering
  diffraction with the HAADF inserted is refused. TEM ↔ STEM switching is
  deliberately not exposed. The names the F200 itself reports in STEM,
  `Alignment` and `MAG`, are accepted alongside the reference names. The
  mode read-back is verified on the F200; the switch itself is not yet.
- **Real-space TEM camera imaging** (`experiments.tem_camera.run_tem_camera_image`),
  archived as an NXem record. It switches to MAG and refuses any mode that is
  not TEM real-space. `run_saed` now switches to DIFF the same way.
- **Condenser optics, read and set (JEOL).** `get_optics_state` returns every
  lens with its value and free-lens-control (FLC) state, the alignment
  deflectors, spot size and function mode, as raw DAC integers.
  `set_deflector` (Beam Align 1/2, CL stigmator, PLA), `set_lens_flc` (CL1–3,
  CM) and `release_lens_flc` (the FLC dialogue's Reset) prove every write by
  read-back, because the PyJEM setters return nothing. Each knob was
  identified on the F200 by perturbation against the panel.
- **`workflows.optics_session.OpticsSession`**, the only way a workflow changes
  optics: a step cap per write (deliberately tight first-run values), a range
  warning for Beam Align 1/2, a record of every write with its reason, and a
  restore on exit — including after an error — that visits every function
  mode the run entered, because CL stigmator, PLA and FLC values are stored
  per mode while Beam Align 1/2 are shared.
- **`processing.probe_metrics`** (numpy only): probe centre, size and
  ellipticity; probe movement through focus; transmitted-disc centre and
  diameter; noise-corrected sharpness; convergence semi-angle from disc
  diameter over disc spacing. Every result carries a confidence and its
  reasons; pure noise stays below 0.03 for spot and disc and below 0.3 for
  sharpness.
- **Every lens and alignment deflector setting is archived with each event**,
  in NXem `ebeam_column`: 15 lens groups with the raw DAC count in
  `power_setting` (units `counts`) and `mode` (`free lens control` /
  `preset`), deflector groups with their names, their `[x, y]` counts in an
  `NXcollection`, and `operation_mode`. `current` is deliberately left empty:
  the count is not a calibrated current.

- **The nanobeam alignment, end to end on a simulated column** (not yet run on
  a microscope): `workflows.observers` (screen camera, HAADF sharpness, the
  operator; one `Observation` type with a confidence), `alignment_controllers`
  (centring, tilt via an OLf rock, CL3 focus, stigmation, aperture check),
  `nanobeam_procedure` (SOP 6.2–6.6 as data, run by `AlignmentEngine`, with an
  operator-only mode when no camera is configured) and `decision_records` (one
  JSON-lines record per decision). `OpticsSession.keep()` leaves a completed
  alignment on the column; an abort still restores.
- **The screen camera** as the alignment's eyes: `acquire_beam_image`, opened by
  name from `--beam-camera` / `--beam-camera-package` on the JEOL server (expected
  `'Screen Camera'` in `PyJEM.detector`). The `beam_camera` capability is False
  until one is declared; the screen position is recorded before and after each
  frame, because selecting this camera in TEM Center lowers the screen.
- **Point-by-point 4D-STEM** (`experiments.pointwise_4dstem`): one survey, then
  `park_beam` (no raster per point) and a bottom-camera pattern per point into an
  `image_4d` datacube written pattern by pattern (`nxem.datacube`), with a size
  check before the scan, a saturation stop that keeps the data, drift
  re-surveys (`processing.drift`) and `resume_from`, which re-registers to the
  original survey first. The HAADF is moved by the scan — in for every survey,
  out for the patterns, restored at the end — because the camera cannot see past
  it; every move is read back and logged. `workflows.nanobeam_capture.align_and_scan`
  joins the alignment and the scan.
- **The large tier** (`runs.large_tier`, extra `largetier`): archives at or above
  the catalog threshold go to S3/MinIO as a multipart upload, hashed while
  read, length-checked and aborted on failure; the record carries the URI,
  size and SHA-256. Never yet run against a real MinIO.
- **A stale instrument server is detected.** `stage-server` stamps the bundle
  (`BUILD.json`: version, revision, time); both servers report it and the
  instructions they handle in `identify` (the TFS server gains an `identify`
  route). The client warns at connect when the server is older or a different
  revision, and refuses an instruction the server does not handle before it is
  sent (`StaleServerError`). `nimbus check-link` reports both revisions.
- Simulators for the mock: `microscopes.probe_sim` (the probe as the optics move
  it) and `microscopes.specimen_sim` (a phantom specimen).
- **Building blocks in the package, workflows in notebooks.** A session (the
  order of steps, the loop, which targets, skip or stop on a failure) is a
  notebook in the new `examples/` folder, copied and edited per user, never a
  new module; README and `llm.md` (invariant 14) state the rule.
  `tests/test_examples.py` runs every example on the mock and refuses one saved
  with outputs, not defaulting to `MOCK = True`, or leaving catalogue deposit
  on. The older recipe modules (`multi_modal_particle`,
  `workflows.nanobeam_capture`) predate the rule and will be broken up.
- **Particle-targeted 4D-STEM** (**mock only**):
  `examples/particle_4dstem.ipynb` takes one MDP survey, finds particles, lets
  the operator confirm them, and runs one LUT 4D-STEM scan per particle. New
  blocks: `lut_4dstem.take_mdp_survey` (HAADF in, read back, then one MDP
  survey); `processing.particle_targets` (particles with scan boxes sized from
  each particle, the proposal, a table and an overlay plot).
- **A LUT 4D-STEM run can be registered to an earlier survey**
  (`run_lut_4dstem(reference_survey=...)`, **mock only**). The run's own survey
  is matched to the one its region was picked on, the grid shifted by the
  measured drift, and the run refused before any pattern
  (`RegistrationError`) below `drift_min_confidence`, when the two surveys are
  not comparable, or when the region would leave the field. The shift, its
  confidence and the reference image are archived; a resumed scan keeps the
  shift. Drift *during* a scan is still not corrected (`drift_every` refused).
  `extra_parameters=` archives what the caller decided under
  `run_parameters.caller`.
- **`--max-gb`** sets a 4D-STEM scan's size limit (default 4 GB; was fixed).
  The free space on the archive disk is checked against the cube's size after
  the first pattern, and a scan the disk cannot hold stops there, keeping that
  pattern.
- **The nanobeam alignment runs the operator's per-CM loop**
  (`per_cm_procedure`, revised by the operator 2026-12-11; **mock only**, the
  alignment on the column is still done by hand). CM is raised in 0x2000 steps
  from the regular STEM alignment at CM 0 to a final CM (default 0x8000); at
  each CM, CL3 focus on the HAADF image in MAG, then in ALIGN (the beam in
  reciprocal space at a very high camera length, in vacuum) OLf condense, BA2
  and BA1 on the condensed spot, the aperture check and PLA. nimbus steps CM,
  switches modes, moves the condenser aperture and the HAADF and returns OLf;
  the camera may judge BA2, BA1, the aperture check and PLA. This replaces the
  ALIGN-only CM ramp with CL3 focus in a hole, which was wrong.
- **The alignment's tilt is judged the way the operator judges it**: the
  saturated spot centred in the faint halo, within a tenth of the halo's
  width, on the side where the halo is largest; a defocused disc's rim is not
  taken for a spot. The operator sets the move limits (BA2 default 0x200) and
  checks each correction on a saved frame (PNG and raw `.npy`); a correction
  with no visible effect is flagged as a possibly stale frame. A hand-set
  aperture is read back, the HAADF and condenser aperture are taken out by
  nimbus, a failed camera frame hands that step to the operator instead of
  restoring the column, and a stopped run asks whether to restore or keep the
  column. The JEOL server retries a refused screen-camera frame once.
- **A watchdog** (`nimbus watchdog`, `runs.watchdog`): in its own process,
  it writes a stop file when the archive disk drops under 5 GB free or stops
  being writable, or a scan stops progressing. A long experiment honours it
  like a Ctrl-C between steps; the run is marked incomplete with the reason
  archived. The JEOL server answers a watchdog on a second thread
  (`--watch-port`, never calling PyJEM); a server stop ends the MDP hold,
  blanks the beam and refuses exposures until cleared.
- **A versioned wire schema** (`servers/wire_schema.json`) describes every
  JEOL route. Both servers report its version and hash in `identify()`; the
  JEOL client checks every request and reply against it, refuses a server a
  major version apart and names the field on a mismatch
  (`NIMBUS_WIRE_CHECK=warn` reports without refusing).
- **Experiments declare their conditions** (`runs.conditions`): a
  reversibility class, the state required before (STEM, TEM, screen up) and
  after. An experiment whose preconditions do not hold is refused.
- **A failed run leaves the beam blanked** (`runs.safe_state`), each cleanup
  reply bounded so a dead server cannot hang it. Every JEOL reply is bounded
  (600 s plus the durations asked for; `NIMBUS_REPLY_TIMEOUT_S`), and saved
  archives are written to a temporary name and renamed, never left half-written.
- **Fault injection on the mock** (`MockMicroscope.inject`,
  `microscopes.faults`): EOS errors, PyJEM timeouts, a stale server, a
  disconnect, a full or read-only disk, raised in the real client's own form.
  The LUT scan, the EDS map and the particle loop are tested to end safe and
  report the real fault; a failed EDS map keeps the spectra it took.
- **Camera stalls and stale frames are recorded per LUT 4D point**: the
  server's camera time, a stall flag (the ~30 s `snapshot` stalls of
  2026-11-30) and whether a pattern is byte-identical to the previous one.
  `nimbus check-points` judges stalled points against their neighbours
  (beyond 5 robust sigma) and says what each one holds.

### Changed

- **Python 3.11 or later is required** (was 3.10). zarr 3, a core dependency,
  already required 3.11, so 3.10 could never install the package; 3.10 also
  reached end of life in October 2026. The staged microscope-PC servers are
  unaffected: they never install nimbus (Python 3.8 on the Themis, 3.12 on the
  F200), and CI now runs them under those versions.
- **Pillow is a core dependency.** It draws the archive's preview image, which
  every run writes by default, yet it was declared nowhere: an install without
  it silently wrote no preview. A missing Pillow is now reported.
- **`mrcfile` joins the `analysis` extra**, for `save_aligned_stack(...,
  "x.mrc")`; it was imported but undeclared.
- **The HyperSpy savers are removed** (`save_hyperspy`, `load_hyperspy`, the
  `hyperspy` extra). The NXem `acquisition.nxs` is the archive of every run;
  `save_quantem` stays.
- **The LUT 4D-STEM scan no longer needs scipy.** The survey smoothing that
  picks the targeting points was the one scipy call on that acquisition path,
  so a bare install could not take a 4D scan. It is now numpy, the same filter
  as `scipy.ndimage.gaussian_filter` (checked against it in the tests).
- Tilt-stack alignment, eucentric height and ED ring fitting now name the
  `analysis` extra when it is missing, instead of a bare `ModuleNotFoundError`.

- **Archives of 250 MB and more are no longer uploaded into the catalog.**
  `CatalogConfig.upload_max_bytes` now defaults to 250 MB (was unset, so
  everything was uploaded). Such an archive goes to the large tier when one is
  configured, and is otherwise referenced by local path, size and SHA-256 with
  a warning. The record and the preview are deposited either way.
- **OLf is changed through FLC up to the operator's maximum.** The operator
  gives the maximum OLf value at the start of each alignment run and nimbus
  writes nothing above it (2026-12-12). This replaces the fixed
  `OLF_ROCK_WINDOW` (0x300) and `MAX_OLF_ROCK`, which were removed. The direct
  `SetOLf`/`SetOLc` stay excluded.
- **The nanobeam procedure follows the operator's SOP corrections.** Probe size
  1 and the condenser aperture out come first, before the centring and tilt.
  The CM ramp always ends at the chosen target CM, including one that is not
  a multiple of the step. At the target, a refinement pass adds "condense a
  little more" (CL3) and a re-centre; that step is always the operator's,
  because no stopping rule for it is known. The aperture check rocks OLf
  instead of CL3, and the probe simulator shows an off-centre aperture
  through OLf defocus.
- **Judged steps are assigned per step.** `AlignmentEngine(camera_for=...)`
  gives the camera the step kinds (or step names) it judges, and the operator
  does the rest by hand. `supervise="step"` asks before each camera step, and
  the operator may take that step by hand instead. `supervise="move"` also
  proposes every correction before it is written: knob, delta and expected
  result. Each answer is a decision record, and the run's first record says
  who judges each step. `nbd-session` s12 offers the camera centring, tilt
  and the aperture check by default, under `move` supervision; focus and
  stigmation stay by hand, because they rest on the probe's size, which the
  12-bit Screen Camera clips.
- **Focus by V-curve, stigmation off focus.** The probe's focus step no longer
  minimises the size of the focused probe, which the 12-bit Screen Camera
  clips. It scans CL3 and fits σ_major² + σ_minor² = a(x − f)² + c to the
  frames whose size can be trusted, on both sides of focus. It moves to f and
  checks that the probe is the same size either side. When the frames lie on
  one arm only, it follows the fit (or that arm's line) to a new scan, within
  `max_travel` of the start. Stigmation measures the probe's shape at CL3
  focus ± d, where an astigmatic probe is stretched one way and then the
  perpendicular way, and uses half the difference. d is where the last focus
  fit says the probe's area has doubled, its most sensitive point. The probe
  simulator now models astigmatism physically: round at best focus, the long
  axis turning 90° through it. `SpotMeasurement.size_valid` (and the camera
  observer's `size_valid` value) says when a size can be trusted.
- **Per-call timing of LUT 4D-STEM points.** The JEOL server times each PyJEM
  call of an `acquire_ed_at` point on its own. That covers the LUT load, the
  MDP setters, livestart, the wait, `get_selectdata`, both LUT-position reads,
  each camera call, the camera-length, high-tension and illumination reads,
  opening the camera handle and the blanker read. The reply carries them in
  order (`beam.calls_s`), with the server's whole time (`beam.handler_s`). The
  client adds its round trip and decode. `lut-4dstem` stores per point the
  server time, the transport (round trip minus server), the write and the wall
  period, plus a per-call summary (median / p90 / max). It prints the table at
  the end of a scan. A server staged before this sends no per-call timing, and
  the summary says so. The existing phase timings are unchanged. Server
  change: re-stage.
- **Two opt-in speed-ups for held LUT 4D points, off by default and not yet
  run on the column.**
  - `--cache-reads` opens the camera handle and reads camera length, HT and
    illumination once per MDP hold instead of at every point. They are read
    again every 25 points, so a panel change shows within 25 patterns.
  - `--camera-live` keeps the camera live across the hold, sets binning, area
    and exposure once, and throws away `--discard-frames` (default 1, at most
    5) frames per point before keeping one. It is stopped when the hold is
    released, on every path. The registration stays one request per point.
  - A **carry-over check** runs before a live scan. Two templates each at the
    bright and dark targeting points are taken with the camera started per
    point. Then frames alternating between the two points are taken live. Each
    frame is scored between its own point's template (+0.5) and the other's
    (-0.5), and the scan uses the live camera only if every frame scores at
    least 0.25. Otherwise it falls back to the per-point camera and says why.
  - The archive records `camera_mode`, `mdp_reads`, `carry_over_check` and the
    run's `synchronisation` ("per-point request (software) ... no hardware
    trigger"). Each point's reply says whether its reads were cached and how
    many frames were discarded.
  - A server older than the options ignores them; the client warns and
    archives the run as it actually ran. The mock can inject a live-camera lag
    (`live_camera_lag`). Server change: re-stage.
- **Session guards.**
  - `nbd-session` s00/n00 stops when the client reports no git revision. That
    was the tell of the stale site-packages snapshot on pcstem44 (2026-11-26),
    and the build check had stayed silent because the comparison needed both
    revisions. The build check now names a client with no revision too.
  - n04 does not finish until the spot size reads back as it started. It asks
    again up to three times, then stops and says the condenser is not as it
    was.
  - `nimbus stage-server` prints the package it copies the server from and its
    revision. It refuses a package with no git revision (a non-editable
    install that `git pull` never reaches) unless given `--allow-no-revision`.
- `test_cli`: `ed_calibration_fit.py` is named as a helper of
  `nimbus ed-calibration fit`, and checked to have no `main()`, instead of
  failing as a tool missing from the command table.
- **The first LUT 4D point's time no longer includes the cube setup.** It was
  taken after the size check, disc measurement, metadata read and datacube
  creation, which put ~0.4 s into `seconds_per_point[0]`. It is now taken at
  the call, like every other point. Earlier archives keep the inflated value.
- **The LUT targeting check fits a ladder of survey levels** (measured = gain
  × survey + offset, passing on a positive slope with r ≥ 0.9), so a HAADF
  pedestal no longer fails a well-targeted scan; on 2026-11-26 a 12 000–20 000
  offset made bright/dark ≤ 1.03 on a field with clear contrast. The old ratio
  is archived beside the fit (`--targeting-test ratio` restores it). A failed
  check prints every rung and saves the readings and survey beside the run.
- **The 4D-STEM hold check follows the beam.** The bright-field circle follows
  each pattern's brightest disc (the direct beam moved ~33 px across a 20×20
  scan, 2026-12-10), and the check passes when either the dark field follows
  the survey or the bright field mirrors it. The circle centres and r(BF) are
  archived.
- **The camera's own exposure is archived** (`exposure_s`, with the request as
  `exposure_requested_s`) and used for peak counts per second: TVCAM_B exposed
  51.7 ms for a 0.01 s request. The difference is warned. A failed run says
  why.
- `SAFETY.md` documents the condenser setters; `EXCLUDED_CALLS` now also
  covers `Def3.SetScan1/2`, `Def3.SetStemIS`, `Lens3.SetOLc/SetOLf` and the
  bulk calls `SetFLCSwAllLens`, `SetStdFocus` and `SetNtrl`.

### Fixed

- **Spot size is 0-indexed on JEOL, and archives did not say so.**
  `GetSpotSize()` reports panel spot 10 as 9. Earlier JEOL archives carry the
  raw index in `probe` with nothing stating the base; the base (0) is now
  archived beside it, and applies to those archives too.
- `MockMicroscope._record` takes the call name positionally, so a mocked call
  can record its own `name=` argument.
- The mock `acquire_tem_image` accepts `image_size=None` / `binning=None`, as
  the JEOL client does.
- **The JEOL server reads HAADF and MDP samples as unsigned**, so a pixel past
  32767 no longer wraps negative. Server change: re-stage.

### Known limitations

- ~~`workflows.nanobeam_capture.align_and_scan` cannot capture on the F200.~~
  **Wrong, corrected after release:** it calls `run_pointwise_4dstem`, which on
  JEOL hands over to `run_lut_4dstem` (`routed_from="run_pointwise_4dstem"`), so
  it never reaches `park_beam`. It works on the F200.
- The per-CM alignment loop, the survey registration and the particle example
  have run on the simulated microscope only.

## 2.0.1 — not released on its own; included in 2.1.0

### Fixed

- **A refused run is not a run.** A run refused because another client holds
  the run lock (`InstrumentBusyError`), before any step was written, is no
  longer packaged, previewed, deposited or described. Its working store stays,
  marked incomplete; the refusal is reported to whoever asked. A lock lost
  after steps were written is still archived as an interrupted run.
- **The test suite no longer deposits into a real catalogue.** Tests clear
  `NIMBUS_CATALOG_*`, so a shell configured for a live instance cannot receive
  a record per test.
- A failed deposit's warning no longer says the run "completed": it also fires
  for interrupted runs.

## 2.0.0 — 2026-10-27

The package was renamed from `fourdstem_eds` to `nimbus`, and the thing it
produces changed. Version 1.0.0 saved vendor-shaped files and left the
metadata to a converter; 2.0.0 writes a NeXus/NXem record inside the
acquisition loop, because an electron microscope is in a given state once and
a converter run afterwards can only rearrange what the vendor file happened to
retain.

**Breaking.** The import root is `nimbus`, not `fourdstem_eds`. Every
experiment archives by default to `NIMBUS_DATA_ROOT`; the former `save_dir`
output is deprecated and emits a `DeprecationWarning`. Site facts — host,
data root, institute code, operator identity, calibration files — come from
the environment rather than from source.

### Added

- **A `LICENSE` file** — GNU General Public License v3.0 only. The licence
  itself is unchanged: v1.0.0 was published under GPL-3.0. But no licence text
  had ever been committed to this repository, so until now the declared
  licence and the distributed source disagreed.
- **The NXem record.** A backend-neutral tree intermediate representation
  serialised twice: a Zarr working store during the run, and a validated
  NeXus/HDF5 `acquisition.nxs` at the end. HDF5 cannot be the live container
  because its single-writer mode forbids creating groups once the writer has
  entered, and NXem models acquisitions as one group per event.
- **Unavailable fields with their reasons.** Every quantity the instrument or
  sample source could not supply is listed in `nimbus/unavailable_fields`, and
  `nimbus/unavailable_reasons` gives the reason for each, in the same order.
- **JEOL JEM-F200 support**, over PyJEM and the FEMTUS REST interface,
  alongside the existing Thermo Fisher path over TIA/COM. No experiment names
  a manufacturer.
- **Capability negotiation at connection**, with three states — present,
  absent, or undetermined with a reason. There is deliberately no
  configuration file describing the hardware.
- **Electron diffraction**: point ED on the F200, and SAED. Defaults to off
  and requires a scientist present.
- **EDS**: point spectra and native mapping, with the point and mapped
  acquisition paths split.
- **Catalogue deposition** to Kadi4Mat behind a backend protocol, with a
  contract suite every backend must pass. Nothing upstream of `catalog/`
  imports a catalogue client, so a lab with no ELN still gets complete
  archives.
- **Run lifecycle**: guaranteed teardown that cannot raise, crash-safe
  archiving, resume driven by reading the store rather than a checkpoint, and
  explicitly recorded completion — an interrupted run still produces an
  archive, marked incomplete.
- **Operator identity from a session** (`nimbus login`) rather than the OS
  login, which is wrong for everyone but one person on a shared instrument
  account. Where nobody has identified themselves, the `NXuser` group is
  absent rather than guessed.
- **The `nimbus` CLI**: `acquire`, `check-archive`, `check-catalog`,
  `check-link`, `stage-server`, `login`, `logout`, `preview`, `deposit`,
  `package`, `materials`, `camera-lengths`, `ed-calibration`,
  `import-capture`, `verify-targeting`, `probe-currents`, `companion`.
- **`nimbus stage-server`**, which builds the instrument-PC bundle from the
  installed package rather than a checked-in copy. Each server imports exactly
  one internal module, asserted by a test. Supports WinPython and a Python 3.8
  floor, because the two microscope PCs run different interpreters.
- **Streaming packaging** with spectrum-image chunking, so a large EDS map no
  longer has to be materialised whole.
- **The companion**: an optional browser live view and control plane for
  remote operation, with command validation, staleness checks, an operator
  interlock and an audit ring.
- **Targeting and the particle loop**: classical particle finding drives an
  unattended survey-then-visit acquisition, recording the detection method and
  its parameters so a beam position is reproducible from the archive.
- **Provenance**: archive provenance, institute code and measured-at fields,
  sample provenance for commercial specimens, and material atom types, which
  NXem requires.
- **A material vocabulary in a file the lab owns**, rather than a tracked
  module that left a dirty working tree on every editable install.

### Changed

- Every vendor return is checked. Instrument interfaces report failure as
  ordinary data — a status dict, the string `'False'`, a plausible number — so
  a dropped return turns a refused setting into a hang several calls later.
- Every PyJEM call is bounded in time (`NIMBUS_PYJEM_HTTP_TIMEOUT_S`). PyJEM
  reaches TEM Center over HTTP with no socket timeout, so an unanswered
  request blocks forever with nothing to catch.
- "The caller did not specify" is no longer collapsed with "use our default".
  An unspecified detector dispersion or spot size now means *leave the
  instrument as the operator set it*. A shared-layer default once overrode an
  operator's 2 eV/ch with 5 eV/ch, putting every peak at 2.5× its energy.
- Scans are restricted to square shapes on JEOL: the vendor reshapes
  width-first, which for an unequal buffer is a transpose relative to the
  `(rows, cols)` convention used everywhere else.
- Payload keys into a sink are a contract, and an unknown key is refused
  rather than silently dropped.
- `opencv-python-headless` replaces the GUI build, which needs GTK/glib shared
  objects a locked-down instrument PC does not have.
- `zarr>=3` and `h5py>=3` moved into the core dependencies, because archiving
  is now the default path for every experiment.

### Fixed

- Scale bars in micrometres; ED binning; the camera-length selector's limit
  detection; the ED spot size; the TFS dispersion; the particle-loop beam
  fraction; EDS completion debounce; a zero-chunk packaging case; and beam
  settling after parking.

### Removed

- The quarantined `legacy/` tree — BEACON, the raw vendor test scripts, the
  batch EDS analysis scripts, and the ported twins of both. Recoverable at the
  `legacy-archive-20261026` tag.

### Known issues

- A run refused because another client holds the run lock still writes
  `acquisition.nxs` into the run directory.
- `pynxtools` 0.15.0 reports `AXISNAME_indices` as missing for correctly named
  attributes (upstream, fixed but unreleased). NIMBUS does not write a
  placeholder attribute to satisfy it.
- `sample/preparation_date` is reported as a validation finding for commercial
  specimens. This is a declared absence and is intended: a cleaner validator
  report would mean a fabricated date.

## 1.0.0 — 2026-05-31

Initial tagged release, under the earlier `fourdstem_eds` name.
