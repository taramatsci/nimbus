# Examples

Notebooks that put nimbus's building blocks together into a whole session.
Each one is a **workflow**: the order of the steps, the loop, and the choices
(which targets, what to do when one fails) are in the notebook, where you can
see and change them. The acquisitions themselves, with their safety checks
and archiving, are in the package.

**Copy a notebook out of this folder before you use it**, then edit your
copy. That way `git pull` never conflicts with your changes, and the example
stays a clean starting point for the next person.

Every notebook starts with `MOCK = True`: it runs on the simulated
microscope, writes to a temporary folder and deposits nothing. Run it like
that first, then set `MOCK = False` at the microscope. Cells that touch the
column are marked 🔬 COLUMN. Read [SAFETY.md](../SAFETY.md) before running
anything that fires a camera.

| Notebook | What it does | Instrument |
|---|---|---|
| [`region_4dstem.ipynb`](region_4dstem.ipynb) | HAADF survey → you draw or type a box on it → the grid is shown on the survey → one 4D-STEM scan of that box, registered to the survey so drift since is corrected | JEOL F200 (MDP lookup table) |
| [`particle_4dstem.ipynb`](particle_4dstem.ipynb) | MDP survey → particles found → you confirm → one 4D-STEM scan per particle, each registered to the survey so drift since is corrected; the alignment used (`ALIGNMENT_SESSION`, or `ALIGN = True`) is archived with every scan | JEOL F200 (MDP lookup table) |
| [`particle_eds.ipynb`](particle_eds.ipynb) | HAADF survey → particles found → you confirm → an EDS spectrum (optionally with a diffraction pattern from the same parking) at each, one run per particle; the drift since the survey is measured and reported | JEOL F200, TFS |
| [`nanobeam_alignment.ipynb`](nanobeam_alignment.ipynb) | The nanobeam alignment alone: `align_nanobeam` (the per-CM loop; you and, optionally, the screen camera judge each step) into a session folder, what it did, and the way back to normal STEM. Give the folder to the 4D-STEM notebook | JEOL F200 |

The examples are run on the mock by the test suite (`tests/test_examples.py`),
so one that no longer matches the package fails there first.
