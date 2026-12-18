"""SPHERA-3D: 3D LTE radiation hydrodynamics (box in a star, or star in a box) using SPHERA's EOS and opacities.

Separate from the 1D code (``sphera``), which it imports but never modifies. See README.md in this folder.
"""

from .config import MM, RunConfig
from .run import run_3d

__all__ = ["MM", "RunConfig", "run_3d"]
