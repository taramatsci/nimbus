"""The nanobeam (quasi-parallel STEM) alignment on JEOL.

``procedure`` (the per-CM loop as data, run by ``AlignmentEngine``),
``controllers`` (measure, correct, measure again), ``observers`` (screen
camera, HAADF sharpness, the operator) and ``normal_stem`` (back to normal
STEM, SOP 6.11). ``capture`` (align, then scan) is a recipe from before the
building-blocks rule and is being replaced by an ``examples/`` notebook.
"""
