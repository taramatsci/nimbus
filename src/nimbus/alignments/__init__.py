"""Column alignments: each runs as measured steps, with every decision recorded.

An alignment is a building block like a procedure, with two things of its own:
it changes the column's optics (only through ``optics_session.OpticsSession``:
step caps, a record of every write, restore on exit), and every decision --
a controller's, the operator's or the engine's -- is written as a record
(``decision_records``), with the frame it was judged on (``check_frames``).

- ``nanobeam/`` -- the quasi-parallel STEM (nanobeam diffraction) alignment on
  JEOL: the operator's per-CM loop as data (``procedure``), how each step
  converges (``controllers``), how the beam is looked at (``observers``), and
  the return to normal STEM (``normal_stem``).

Until 2.1 these lived in ``nimbus.workflows``; that name still imports, with a
deprecation warning (2026-12-13).
"""
