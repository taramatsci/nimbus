# Safety notes

Operational constraints for both instrument families this package drives.
Where a constraint came from live testing, the instrument is named — a limit
measured on one column is not automatically a limit on another, and several
of these were found the expensive way.

Adding a vendor does not create an exception to anything here.

## Agent interface

The `nimbus agent-simulator` command is **simulation only**. It constructs a
mock client internally; it accepts no instrument address, vendor method,
hardware client, Python expression or stage-movement parameter. Its archives
are NXem runs of a simulated microscope, never acquisitions from an instrument.
An experiment that uses the camera (particle 4D-STEM) is marked simulator-only
in the agent registry (`hardware_gate`); a hardware adapter must refuse it
until the camera's safe dose is known and checked.

Agents authenticate independently but share one coordinator, execution thread
and session scan-time budget. Acquisition requires a separate local operator
approval. No approval or ownership-override tool is exposed to agents.

This milestone is **not a certification of unattended microscope control**.
Before enabling hardware, require positive capability and prepared-state
checks, authenticated instrument ownership with lease renewal/fencing,
execution-time approval/state checks, measured exposure limits, verified beam
cleanup and review of alternative network/control paths. The existing
companion pen and vendor RPC interfaces must not be exposed as agent tools.

See [the simulator guide](src/nimbus/agent/README.md) for the current boundary.

## Routines that require a scientist present

The following are not to be run unsupervised — operate them only with a
scientist nearby who can confirm hardware state and intervene if needed.

### Real autofocus (`procedures/autofocus.py::bayesian_optimisation`)

Drives `set_defocus` over the search range. A wide `bounds` parameter
allows the algorithm to probe very out-of-focus regions, which can stress
the C1 lens loop and waste session time. Always:

- Keep `bounds` tight (±100–300 nm around current defocus typically).
- Verify the search range is acceptable for the current alignment.
- Restore the original defocus afterwards if not satisfied with the result.

### JEOL TEM-camera acquisitions (real-space imaging and electron diffraction)

Engages a bottom-mount camera — the Ceta on the Thermo Fisher columns,
`TVCAM_B` on the JEM-F200. CMOS protector and shutter sequencing must be
correct, and that sequencing is **not verified end to end on this stack**.
Until it is, operate camera acquisitions only with supervision:

- `experiments.point_eds.run_point_eds(..., run_ed=False)` by default
- `experiments.multi_modal_particle.run_particle_loop(..., run_ed=False)` by
  default
- `experiments.tem_camera.run_tem_camera_image` switches TEM function mode to
  MAG and leaves it there, but does not cross TEM/STEM or move detectors;
  retract the HAADF first
- `experiments.saed.run_saed` engages the camera whenever it is called, and
  switches TEM function mode to DIFF and leaves it there, but does not cross
  TEM/STEM or move detectors; retract the HAADF first

When enabling these flags, confirm the holder / aperture / spot-size
combination does not put excess flux on the sensor. On Thermo Fisher columns
note that a *lower* spot number is *more* current, which is why the
diffraction default is spot 9 rather than the spot 3 used for STEM and
spectroscopy. For any camera acquisition, confirm the beam and exposure are
appropriate for the specimen and sensor.

### Point-by-point 4D-STEM (`experiments.pointwise_4dstem`, `experiments.lut_4dstem`, `examples/particle_4dstem.ipynb`)

Fires the bottom camera (TVCAM_B on the F200) at every scan point with a parked
beam, and **moves the HAADF detector** (user decision 2026-11-11): in for the
survey and for every drift re-survey, out for the patterns, and back to where it
was found at the end, including after a stop. That is
`2 + 2 × (points / drift_every)` motions per scan. Each is checked by read-back
(a move that does not take stops the scan before any pattern), logged in the
archive with its reason and time, and done through the existing
`insert_detector` / `retract_detector`. Keep the path below the specimen clear,
and stay with the instrument: no safe exposure for TVCAM_B under a parked
quasi-parallel beam has been measured yet. The scan stops on saturation, keeping
what it took. `move_haadf=False` leaves the detector to the operator.

## Operations the abstraction never performs

### Thermo Fisher — COM calls not exposed

This list is the authority for the TFS side; it is not mirrored by a constant
in the code.

- `Gun.HTValue` / `HTState` setters
- `BlankerShutter.ShutterOverrideOn` setter
- `Vacuum.RunBufferCycle()`
- `AutoLoader.*` movement commands
- `TemperatureControl.ForceRefill()`
- `ApertureMechanism.Retract / Enable / Disable`, aperture absolute position
- `Stage.GotoWithSpeed` at extreme speeds (the API accepts `speed` but the
  caller is responsible for picking sane values; tilt speeds in particular
  carry pole-piece-collision risk on tilt holders)
- `Illumination.Normalize(nmAll)` / `Projection.Normalize(pnmAll)` /
  `NormalizeAll()` mid-experiment
- `InstrumentModeControl.InstrumentMode` setter mid-acquisition
- `tia.XrayServer().Insert(...)` (SuperX physical insertion)
- `tia.XrayServer().Dxp().SetParameter(...)` (DPP firmware parameters)
- `tia.XrayServer().CreateDispersion / DeleteDispersion / ChangeDispersion`
- `tia.XrayServer().SegmentSelection` setter (disabling SuperX segments)
- `Camera.MainScreen` setter during high beam current (phosphor damage)

### JEOL — PyJEM calls not exposed

Enforced in code as `EXCLUDED_CALLS` in `microscopes/jeol/models.py`, which
is the authoritative list. By area: high tension; gun and emission, including
`GUN3.SetBeamSw`, which **initiates filament heating**; aperture centring
(`Apt3.SetPosition`), the ARM-only aperture expansion and the Cryo ARM phase
plate; `Detector3.SetScreen` and `SetPosition`; the `VACUUM3` monitor
switches (every other `VACUUM3` method is read-only and *is* exposed); and
`Nitrogen3` entirely.

**Aperture holes are exposed** (since 2026-12-06): `Apt3.SelectKind` and
`Apt3.SetSize` move a motorised aperture to a hole or open it (hole 0, out of
the beam), for the condenser, objective, HC and selected-area apertures only.
The server reads the hole back until it arrives, puts the panel's aperture
selection back, and logs every move. The nanobeam alignment uses it to take
the condenser aperture out (SOP 6.3). Never on an instrument whose apertures
are not motorised.

Two have no Thermo Fisher analogue, so they would be missed by anyone porting
the TFS list across:

- **`Stage3.SetOrg()`** drives *all five* axes to origin, tilts included — one
  call producing a large uncommanded move with a specimen and inserted
  detectors in the path.
- **`detector.AutoFocus`, `AutoZ`, `AutoStigmator`, `AutoOrientation`,
  `AutoContrastBrightness`** are instrument-side routines that move the stage
  and lenses outside this package's control and outside its logging; `AutoZ`
  moves stage Z. Excluded not because they are unsafe in an operator's hands,
  but because an unlogged instrument-initiated move breaks the provenance
  claim.

Anything PyJEM exposes that is **not documented** is out of scope by default —
add it to that list rather than to the abstraction.

### JEOL — the optics setters that are used

On `EOS3`, everything except the two setters below is a getter: the package
reads the column and refuses rather than driving it. The condenser setters for
the quasi-parallel alignment follow after them.

**`EOS3.SetSelector`** selects the camera length, and the server refuses it
outside a diffraction mode. PyJEM documents the call as "Mag or camera length
or rocking angle number value": in DIFF it is the camera length, in MAG it is
the magnification, so a sweep run in the wrong mode would step the
magnification and archive images that are not diffraction patterns. The guard
matches on the mode name from `GetFunctionMode()`.

**`EOS3.SelectFunctionMode`** switches function mode *within* the current
imaging mode — MAG / MAG2 / LowMAG / SAMAG / DIFF in TEM, Align / SM-LMAG /
SM-MAG / AMAG / uuDIFF / Rocking in STEM. **The setter is unverified on
hardware as of 2026-11-09**; the mode read-back it relies on is verified. It takes a name, never an index, because the index means
different things in TEM and STEM (0 is MAG in TEM and Align in STEM). The mode
is confirmed by read-back and a mismatch raises, so an unconfirmed mode stops
the run rather than acquiring. Entering a diffraction mode with the HAADF
inserted is refused rather than corrected automatically.

Both take a `settle_s` the caller supplies, deliberately un-tuned. The read-back
confirms the index, **not** that the optics have stopped moving — `EOS3` has
no readiness flag, and how long a lens takes to settle is a property of the
column, so a constant measured on the F200 would be a guess elsewhere that
read like a measurement. It is recorded in the reply, so a frame taken too
soon is identifiable afterwards.

A LowMAG ↔ MAG transition crosses lens systems and is the one most likely to
need a real wait.

In STEM the F200 reports its modes as `[0, 'Alignment']` and `[2, 'MAG']`
(measured 2026-11-09), not the reference's `Align` and `SM-MAG`; both
spellings are accepted.

**Condenser lenses and alignment deflectors** (quasi-parallel / nanobeam
alignment), approved for nimbus to set on 2026-11-09. Every name was identified
on the F200 that day by perturbation against the panel, and the first writes
were run with the operator at the console:

| Knob | Call | Note |
|---|---|---|
| Beam Align 1 (shift), Beam Align 2 (tilt) | `Def3.SetCLA1`, `SetCLA2` | shared between MAG and ALIGN |
| CL stigmator, PLA | `Def3.SetCLs`, `SetPLA` | stored per function mode |
| CL1, CL2, CL3, CM | `Lens3.SetFLCAbs(id, value)` | puts the lens under free control, as typing in the FLC dialogue does |
| OLf (ALIGN only: rock, condense, return) | `Lens3.SetFLCAbs(7, value)` | never above the operator's maximum OLf; always returned to its session-start value |
| release a lens | `Lens3.SetFLCSw(id, 0)` | the FLC dialogue's Reset: the lens returns to its preset |

- **Every one of these returns `None`.** The server reads each value back and
  raises on a mismatch; there is no other evidence a write landed.
- **Step caps per write** live in `alignments/optics_session.py`
  (`STEP_CAPS`). The current values are deliberately tight first-run caps,
  one tenth of the largest step made by hand on 2026-11-05, to be revised
  after the first runs. CM went to 0x8000 by hand without reaching a limit,
  so the caps limit the size of each write, not where a lens may end up.
- **Workflows change optics only through `OpticsSession`**, which records
  every write and restores the column on exit, including on an exception:
  lenses are released from FLC, deflectors written back, in every function
  mode the run entered, and the result compared with the starting state. An
  incomplete restore warns, and says what to reset by hand.
- **OLf is borrowed only in ALIGN** (per-CM loop, operator's procedure of
  2026-12-11): rocked for the symmetry and aperture checks, held where the
  operator condensed the spot for the tilt and centring, and always returned to
  its value at the start of the session — released from FLC if it started off
  FLC, written back otherwise. Through FLC (`SetFLCAbs(7, …)`). **No fixed
  window** (the earlier 0x300 window and 0x2000 ceiling were removed,
  2026-12-12): the operator gives the maximum OLf value at the start of every
  run and `OpticsSession` refuses any write above it; a camera rock that would
  pass it is handed to the operator. Never to focus: the image is focused with
  CL3 in MAG, and chasing focus with OLf dragged the objective off its
  reference on 2026-11-05. Unverified on the column: whether the panel's OLf
  knob acts while OLf is under FLC (the simulator assumes not).
- **Never written:** OLc, and the direct `Lens3.SetOLf`/`SetOLc`; probe size (it overwrites CL1/CL2); `Def3.SetScan1/2` and
  `SetStemIS` (they read identical to CLA1/2 even while scanning, so what
  writing them does is unknown); `SetSpotA` (never perturbed);
  `Lens3.SetFLCSwAllLens`, `SetStdFocus` and `SetNtrl`, which move many
  lenses at once.

Lens currents decide how much current reaches the specimen and any camera
below it. Run these with a scientist present until the alignment workflow has
been exercised on the instrument.

### JEOL — deliberately not exposed, and not on the exclusion list either

- **`EOS3.SelectTemStem`** — crossing TEM/STEM changes which lens system forms
  the image and which detectors mean anything, and nothing here has measured
  what it does to the stored camera-length table or the pixel-size
  calibration.
- **`EOS3.SelectProbMode`** (TEM / EDS / NBD / CBD) — **the open safety
  question.** NBD and CBD concentrate the beam into a few nanometres, raising
  dose rate by orders of magnitude against parallel illumination, and
  `probe_current` has no PyJEM accessor — so this package cannot estimate the
  dose it would be delivering to a specimen. Surface it to a scientist before
  it is exposed, not after.

Note also that `GetEmissionCurrentValue()` reports **gun emission**, around
120 µA, and is *not* the dose figure. Condenser apertures, spot size and the
objective aperture sit between gun and specimen, so emission exceeds the beam
current at the specimen by roughly six orders of magnitude. Any dose statement
resting on it is wrong by about that much.

---

If you need one of these operations for an experiment, surface it explicitly
to a scientist first.
