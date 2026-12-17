"""Physical constants in CGS units and package metadata."""

__all__ = [
    "C_LIGHT",
    "H_PLANCK",
    "K_BOLTZ",
    "SIGMA_SB",
    "G_GRAV",
    "M_ELECTRON",
    "E_CHARGE",
    "M_U",
    "M_SUN",
    "R_SUN",
    "C2_CM_K",
    "EV_TO_ERG",
    "EV_TO_CM1",
    "SIGMA_THOMSON",
    "A0_BOHR",
    "RYD_EV",
    "RYD_H_EV",
    "PI",
]

import math

PI = math.pi
C_LIGHT = 2.99792458e10         # cm / s
H_PLANCK = 6.62607015e-27       # erg * s
K_BOLTZ = 1.380649e-16          # erg / K
SIGMA_SB = 5.670374419e-5       # erg / (cm^2 * s * K^4)
G_GRAV = 6.67430e-8             # cm^3 / (g * s^2)
M_ELECTRON = 9.1093837015e-28   # g
E_CHARGE = 4.80320471257e-10    # esu
M_U = 1.66053906660e-24         # g (atomic mass unit)
M_SUN = 1.98847e33              # g
R_SUN = 6.957e10                # cm

C2_CM_K = H_PLANCK * C_LIGHT / K_BOLTZ  # 1.438776877... cm * K
EV_TO_ERG = 1.602176634e-12             # erg / eV
EV_TO_CM1 = 1.0 / 1.239841984e-4        # cm^-1 / eV

SIGMA_THOMSON = 6.6524587321e-25        # cm^2
A0_BOHR = 5.29177210903e-9              # cm
RYD_EV = 13.605693122994                # eV
RYD_H_EV = RYD_EV / (1.0 + M_ELECTRON / (1.007276466621 * M_U))  # reduced-mass H I Rydberg [eV]

# Geometry switch: models with log g >= this value are computed plane-parallel (constant gravity, no
# sphericity), lower-gravity models in full spherical geometry (geometry="auto" in solve_model_atmosphere).
PLANE_PARALLEL_LOGG_MIN = 4.0
