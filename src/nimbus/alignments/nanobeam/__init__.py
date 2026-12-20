"""The nanobeam (quasi-parallel STEM) alignment on JEOL.

``procedure`` (the one-step route and the per-CM loop as data, run by
``AlignmentEngine``),
``controllers`` (measure, correct, measure again), ``observers`` (screen
camera, HAADF sharpness, the operator) and ``normal_stem`` (back to normal
STEM, SOP 6.11). ``align`` puts them together as one call,
``align_nanobeam``: baseline, the route (one-step by default, the per-CM
loop as the fallback), the decision log. Aligning and
then acquiring is a session: ``examples/nanobeam_alignment.ipynb`` aligns,
and ``examples/particle_4dstem.ipynb`` names that alignment with every scan.
"""
