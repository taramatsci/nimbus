"""The nanobeam (quasi-parallel STEM) alignment on JEOL.

``procedure`` (the per-CM loop as data, run by ``AlignmentEngine``),
``controllers`` (measure, correct, measure again), ``observers`` (screen
camera, HAADF sharpness, the operator) and ``normal_stem`` (back to normal
STEM, SOP 6.11). ``align`` puts them together as one call,
``align_nanobeam``: baseline, the per-CM loop, the decision log. Aligning and
then acquiring is a session, so it is a notebook:
``examples/nanobeam_4dstem.ipynb``.
"""
