"""Versions of SPHERA's physics, used to recognise models and tables made by older code.

``PHYSICS_VERSION``: change it (date of the change) whenever a change of the physics, the opacity data or the numerics
alters computed models. It is written to every run log, example_grid.py and batch_compare_models.py recompute models of
another version instead of skipping them, and it is part of the file names (keys) of the 3D code's cached 1D reference
models and opacity tables.

``EOS_TABLE_VERSION``: the same for the 3D code's tabulated equation of state (sphera.eos_chemistry), kept separate
because those tables do not depend on the opacities.
"""

PHYSICS_VERSION = "2026-12-25b"         # microturbulence in the ExoMolOP molecule tables (exomol_opacity)
EOS_TABLE_VERSION = "eos3d_v7"
