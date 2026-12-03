"""SPHERA: 1D Spherical Opacity-Sampling Stellar Model Atmosphere Program.

Main entry script. Run directly with ``python sphera.py`` or import
``calculate_model_atmosphere`` from ``sphera``.
"""

from sphera.runner import calculate_model_atmosphere, main

__all__ = ["calculate_model_atmosphere", "main"]


if __name__ == "__main__":
    main()
