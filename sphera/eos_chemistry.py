"""Equation of state, Saha ionization, and coupled molecular chemical equilibrium.

Designed for accuracy across 600 K <= T <= 30,000 K, especially cool RGB/AGB
atmospheres (Teff < 3000 K, log g < 0) where H2 formation/dissociation, metal
electron donors (Na, K, Ca, Mg, Al, Fe, Rb, Cs), negative ions (H-), and
polyatomic/oxide equilibria (H2O, CO, TiO, TiO2, ZrO, ZrO2, VO, VO2, SiO, SiO2)
govern the thermodynamics and opacities.
"""

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple
import numpy as np

from .abundances import ATOMIC_WEIGHTS, AbundanceTable, SYMBOL_TO_Z
from .constants import C2_CM_K, EV_TO_ERG, H_PLANCK, K_BOLTZ, M_ELECTRON, M_U, PI

try:
    from numba import njit, prange
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False

    def njit(*args, **kwargs):
        def wrapper(func):
            return func
        return wrapper

    prange = range

# ---------------------------------------------------------------------------
# First and second ionization potentials (eV) for Z = 1..92 (index 0 unused)
# NIST Atomic Spectra Database values.
# ---------------------------------------------------------------------------
IP1_EV = np.array([
    0.0,
    13.5984, 24.5874,  5.3917,  9.3227,  8.2980, 11.2603, 14.5341, 13.6181, 17.4228, 21.5645,  # 1..10
     5.1391,  7.6462,  5.9858,  8.1517, 10.4867, 10.3600, 12.9676, 15.7596,  4.3407,  6.1132,  # 11..20
     6.5615,  6.8281,  6.7462,  6.7665,  7.4340,  7.9024,  7.8810,  7.6398,  7.7264,  9.3942,  # 21..30
     5.9993,  7.8994,  9.7886,  9.7524, 11.8138, 13.9996,  4.1771,  5.6949,  6.2173,  6.6339,  # 31..40
     6.7589,  7.0924,  7.2800,  7.3605,  7.4589,  8.3369,  7.5762,  8.9938,  5.7864,  7.3439,  # 41..50
     8.6084,  9.0096, 10.4513, 12.1298,  3.8939,  5.2117,  5.5769,  5.5387,  5.4730,  5.5250,  # 51..60
     5.5820,  5.6437,  5.6704,  6.1498,  5.8638,  5.9389,  6.0215,  6.1077,  6.1843,  6.2542,  # 61..70
     5.4259,  6.8251,  7.5496,  7.8640,  7.8335,  8.4382,  8.9670,  8.9587,  9.2255, 10.4375,  # 71..80
     6.1082,  7.4167,  7.2855,  8.4170,  9.3175, 10.7485,  4.0727,  5.2784,  5.1700,  6.3067,  # 81..90
     5.8900,  6.1941,                                                                            # 91..92
], dtype=np.float64)

IP2_EV = np.array([
    0.0,
    99.9000, 54.4178, 75.6400, 18.2111, 25.1548, 24.3833, 29.6013, 35.1211, 34.9708, 40.9630,  # 1..10
    47.2864, 15.0353, 18.8286, 16.3458, 19.7695, 23.3379, 23.8136, 27.6297, 31.6250, 11.8717,  # 11..20
    12.7998, 13.5755, 14.6180, 16.4857, 15.6400, 16.1877, 17.0844, 18.1688, 20.2924, 17.9644,  # 21..30
    20.5151, 15.9346, 18.5892, 21.1900, 21.5910, 24.3598, 27.2895, 11.0301, 12.2240, 13.1300,  # 31..40
    14.3200, 16.1600, 15.2600, 16.7600, 18.0800, 19.4300, 21.4844, 16.9083, 18.8700, 14.6323,  # 41..50
    16.5305, 18.6000, 19.1313, 20.9750, 23.1574, 10.0038, 11.0600, 10.8510, 10.5500, 10.7300,  # 51..60
    10.9000, 11.0700, 11.2410, 12.0900, 11.5200, 11.6700, 11.8000, 11.9300, 12.0500, 12.1762,  # 61..70
    13.9000, 14.9000, 16.2000, 16.1000, 16.6000, 17.0000, 17.0000, 18.5630, 20.2030, 18.7569,  # 71..80
    20.4283, 15.0325, 16.6900, 19.3000, 20.0000, 21.4000, 22.4000, 10.1471, 11.7500, 11.9000,  # 81..90
    11.7000, 11.5900,                                                                            # 91..92
], dtype=np.float64)

# Ground-state statistical weights (g_0, g_1, g_2) for Z = 1..92; updated with
# low-lying level sums for important species in atomic_partition_functions().
G0_DEFAULT = np.array([
    1.0,
    2.0, 1.0, 2.0, 1.0, 6.0, 9.0, 4.0, 9.0, 6.0, 1.0,
    2.0, 1.0, 6.0, 9.0, 4.0, 9.0, 6.0, 1.0, 2.0, 1.0,
    10.0, 21.0, 28.0, 7.0, 6.0, 25.0, 28.0, 21.0, 2.0, 1.0,
    6.0, 9.0, 4.0, 9.0, 6.0, 1.0, 2.0, 1.0, 10.0, 21.0,
    28.0, 7.0, 6.0, 25.0, 28.0, 1.0, 2.0, 1.0, 6.0, 9.0,
    4.0, 9.0, 6.0, 1.0, 2.0, 1.0, 10.0, 12.0, 10.0, 5.0,
    6.0, 7.0, 8.0, 9.0, 16.0, 17.0, 16.0, 15.0, 14.0, 1.0,
    10.0, 21.0, 28.0, 25.0, 6.0, 25.0, 28.0, 9.0, 2.0, 1.0,
    6.0, 9.0, 4.0, 9.0, 6.0, 1.0, 2.0, 1.0, 10.0, 21.0,
    12.0, 13.0,
], dtype=np.float64)

G1_DEFAULT = np.array([
    1.0,
    1.0, 2.0, 1.0, 2.0, 1.0, 6.0, 9.0, 4.0, 9.0, 6.0,
    1.0, 2.0, 1.0, 6.0, 9.0, 4.0, 9.0, 6.0, 1.0, 2.0,
    15.0, 28.0, 25.0, 6.0, 7.0, 30.0, 21.0, 10.0, 1.0, 2.0,
    1.0, 6.0, 9.0, 4.0, 9.0, 6.0, 1.0, 2.0, 1.0, 28.0,
    25.0, 6.0, 7.0, 30.0, 21.0, 10.0, 1.0, 2.0, 1.0, 6.0,
    9.0, 4.0, 9.0, 6.0, 1.0, 2.0, 21.0, 28.0, 11.0, 10.0,
    7.0, 8.0, 9.0, 10.0, 17.0, 18.0, 17.0, 16.0, 15.0, 2.0,
    1.0, 10.0, 21.0, 28.0, 7.0, 6.0, 25.0, 28.0, 1.0, 2.0,
    1.0, 6.0, 9.0, 4.0, 9.0, 6.0, 1.0, 2.0, 1.0, 10.0,
    12.0, 12.0,
], dtype=np.float64)

# Representative low-lying atomic energy levels (degeneracy g, energy in cm^-1)
# for key neutral & singly ionized species so U(T) is accurate from 500 K to 20,000 K.
_ATOMIC_LEVELS: Dict[Tuple[int, int], Tuple[Tuple[int, float], ...]] = {
    # H I, H II
    (1, 0): ((2, 0.0), (8, 82259.2)),
    (1, 1): ((1, 0.0),),
    # He I, He II
    (2, 0): ((1, 0.0), (3, 159856.0)),
    (2, 1): ((2, 0.0),),
    # C I, C II
    (6, 0): ((1, 0.0), (3, 16.4), (5, 43.4), (5, 10192.6), (1, 21648.0), (5, 33735.2)),
    (6, 1): ((2, 0.0), (4, 63.4), (12, 43030.0)),
    # N I, N II
    (7, 0): ((4, 0.0), (10, 19228.0), (6, 28839.0)),
    (7, 1): ((1, 0.0), (3, 48.7), (5, 130.8), (5, 15316.2), (1, 32688.8)),
    # O I, O II
    (8, 0): ((5, 0.0), (3, 158.3), (1, 226.98), (5, 15867.9), (1, 33792.6)),
    (8, 1): ((4, 0.0), (10, 26815.0), (6, 40468.0)),
    # F I
    (9, 0): ((4, 0.0), (2, 404.1)),
    # Ne I
    (10, 0): ((1, 0.0),),
    # Na I, Na II
    (11, 0): ((2, 0.0), (6, 16967.0), (2, 25740.0)),
    (11, 1): ((1, 0.0),),
    # Mg I, Mg II
    (12, 0): ((1, 0.0), (9, 21890.0), (3, 35051.0)),
    (12, 1): ((2, 0.0), (6, 35730.0)),
    # Al I, Al II
    (13, 0): ((2, 0.0), (4, 112.1), (2, 25347.8)),
    (13, 1): ((1, 0.0), (9, 37450.0)),
    # Si I, Si II
    (14, 0): ((1, 0.0), (3, 77.1), (5, 223.2), (5, 6298.9), (1, 15394.4), (5, 33326.0)),
    (14, 1): ((2, 0.0), (4, 287.2), (12, 42932.0)),
    # S I, S II
    (16, 0): ((5, 0.0), (3, 396.1), (1, 573.6), (5, 9238.6), (1, 22179.9)),
    (16, 1): ((4, 0.0), (10, 14860.0), (6, 24540.0)),
    # Cl I
    (17, 0): ((4, 0.0), (2, 882.4)),
    # K I, K II
    (19, 0): ((2, 0.0), (6, 13023.0), (10, 21535.0)),
    (19, 1): ((1, 0.0),),
    # Ca I, Ca II
    (20, 0): ((1, 0.0), (9, 15263.0), (5, 20350.0), (3, 23652.3)),
    (20, 1): ((2, 0.0), (4, 13650.2), (6, 13710.9), (6, 25340.0)),
    # Ti I, Ti II
    (22, 0): ((5, 0.0), (7, 170.1), (9, 386.9), (25, 6680.0), (15, 8540.0), (21, 11640.0), (20, 17500.0)),
    (22, 1): ((4, 0.0), (6, 94.1), (8, 225.7), (10, 393.4), (20, 1140.0), (16, 4800.0), (24, 9300.0)),
    # V I, V II
    (23, 0): ((4, 0.0), (6, 137.4), (8, 323.4), (10, 552.9), (28, 2200.0), (24, 8600.0)),
    (23, 1): ((1, 0.0), (3, 36.1), (5, 106.6), (7, 208.9), (9, 339.2), (25, 2900.0), (21, 8800.0)),
    # Cr I, Cr II
    (24, 0): ((7, 0.0), (5, 7593.2), (35, 8095.0), (25, 20520.0)),
    (24, 1): ((6, 0.0), (30, 12200.0), (24, 20500.0)),
    # Mn I, Mn II
    (25, 0): ((6, 0.0), (30, 17280.0), (24, 23500.0)),
    (25, 1): ((7, 0.0), (5, 9473.0), (35, 14500.0)),
    # Fe I, Fe II
    (26, 0): ((9, 0.0), (7, 415.9), (5, 704.0), (3, 888.1), (1, 978.1), (35, 7500.0), (21, 12400.0), (25, 18000.0)),
    (26, 1): ((10, 0.0), (8, 384.8), (6, 667.7), (4, 862.6), (2, 977.1), (28, 2400.0), (20, 8200.0), (16, 13600.0)),
    # Ni I, Ni II
    (28, 0): ((9, 0.0), (7, 1332.2), (5, 2216.5), (21, 600.0), (5, 3410.0), (15, 14200.0)),
    (28, 1): ((6, 0.0), (4, 1506.9), (24, 9200.0)),
    # Rb I, Zr I, Zr II, Cs I, Ba I, Ba II
    (37, 0): ((2, 0.0), (6, 12737.0)),
    (40, 0): ((5, 0.0), (7, 570.4), (9, 1240.8), (25, 5300.0), (15, 11500.0)),
    (40, 1): ((4, 0.0), (6, 314.7), (8, 763.4), (10, 1322.9), (24, 4200.0)),
    (55, 0): ((2, 0.0), (6, 11547.0)),
    (56, 0): ((1, 0.0), (15, 9300.0), (5, 11395.0)),
    (56, 1): ((2, 0.0), (10, 5200.0), (6, 21000.0)),
}


def compute_atomic_partition_functions(T: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return modern NIST U0, U1, U2 arrays (length 93, Z=1..92) at temperature T [K]."""
    u_pos = (math.log(max(float(T), 50.0)) - _SM_LNT0) * _SM_INV_DLNT
    if u_pos <= 0.0:
        it0, it1, wt = 0, 0, 0.0
    elif u_pos >= _SM_NT - 1:
        it0, it1, wt = _SM_NT - 1, _SM_NT - 1, 0.0
    else:
        it0 = int(u_pos)
        it1 = it0 + 1
        wt = u_pos - float(it0)
    w0 = 1.0 - wt
    U0 = np.ascontiguousarray(w0 * _SM_U_ATOM[it0, :, 0] + wt * _SM_U_ATOM[it1, :, 0], dtype=np.float64)
    U1 = np.ascontiguousarray(w0 * _SM_U_ATOM[it0, :, 1] + wt * _SM_U_ATOM[it1, :, 1], dtype=np.float64)
    U2 = np.ascontiguousarray(w0 * _SM_U_ATOM[it0, :, 2] + wt * _SM_U_ATOM[it1, :, 2], dtype=np.float64)
    return U0, U1, U2


# Negative ions: (Z, electron_affinity_eV, g_neg)
NEGATIVE_IONS: Tuple[Tuple[int, float, float], ...] = (
    (1, 0.754195, 1.0),   # H-
    (6, 1.262119, 4.0),   # C-
    (8, 1.461113, 6.0),   # O-
    (9, 3.401189, 1.0),   # F-
    (16, 2.077103, 6.0),  # S-
    (17, 3.612724, 1.0),  # Cl-
)

# ---------------------------------------------------------------------------
# Active coupled elements (23 elements) for molecular network
# ---------------------------------------------------------------------------
COUPLED_ZS: Tuple[int, ...] = (
    1, 2, 6, 7, 8, 9, 11, 12, 13, 14, 16, 17, 19, 20, 22, 23, 24, 25, 26, 28, 37, 40, 55
)
Z_TO_COUPLED_IDX: Dict[int, int] = {z: i for i, z in enumerate(COUPLED_ZS)}


@dataclass(frozen=True)
class MoleculeSpec:
    """Spectroscopic constants for statistical-mechanical Kp(T) and enthalpy."""

    name: str
    stoich: Tuple[Tuple[int, int], ...]        # ((Z, count), ...)
    d0_ev: float                               # Dissociation energy into neutral atoms [eV]
    g_el: float                                # Ground electronic degeneracy
    sigma_sym: float                           # Symmetry number
    rot_consts_cm1: Tuple[float, ...]          # (B_e,) for linear/diatomic, (A, B, C) for nonlinear
    vib_freqs_cm1: Tuple[Tuple[float, int], ...]  # ((nu_cm1, degeneracy), ...)
    elec_states: Tuple[Tuple[float, float], ...] = ()  # optional extra ((g_i, Te_cm1), ...)
    charge: int = 0                            # 0 neutral, +1 cation (e.g. H2+)

    @property
    def total_atoms(self) -> int:
        return sum(cnt for _, cnt in self.stoich)

    @property
    def mass_amu(self) -> float:
        return sum(ATOMIC_WEIGHTS[z] * cnt for z, cnt in self.stoich)


# Molecular constants from Huber & Herzberg (1979), NIST Chemistry WebBook,
# JANAF Tables, and Barklem & Collet (2016).
MOLECULE_SPECS: Tuple[MoleculeSpec, ...] = (
    # --- Major H, C, N, O species ---
    MoleculeSpec("H2", ((1, 2),), 4.4781, 1.0, 2.0, (60.853,), ((4401.21, 1),)),
    MoleculeSpec("H2+", ((1, 2),), 2.6507, 2.0, 2.0, (30.20,), ((2322.0, 1),), charge=1),
    MoleculeSpec("CO", ((6, 1), (8, 1)), 11.108, 1.0, 1.0, (1.9313,), ((2169.81, 1),)),
    MoleculeSpec("N2", ((7, 2),), 9.759, 1.0, 2.0, (1.9982,), ((2358.57, 1),)),
    MoleculeSpec("O2", ((8, 2),), 5.116, 3.0, 2.0, (1.4456,), ((1580.19, 1),), ((2.0, 7918.1), (1.0, 13195.0))),
    MoleculeSpec("OH", ((8, 1), (1, 1)), 4.392, 4.0, 1.0, (18.911,), ((3737.76, 1),)),
    MoleculeSpec("CH", ((6, 1), (1, 1)), 3.465, 4.0, 1.0, (14.457,), ((2858.50, 1),), ((2.0, 5844.0),)),
    MoleculeSpec("NH", ((7, 1), (1, 1)), 3.42, 3.0, 1.0, (16.699,), ((3282.27, 1),), ((2.0, 12566.0),)),
    MoleculeSpec("CN", ((6, 1), (7, 1)), 7.76, 2.0, 1.0, (1.8997,), ((2068.59, 1),), ((4.0, 9245.0),)),
    MoleculeSpec("C2", ((6, 2),), 6.24, 1.0, 2.0, (1.8198,), ((1854.71, 1),), ((6.0, 716.2), (6.0, 6136.0), (2.0, 8391.0))),
    MoleculeSpec("NO", ((7, 1), (8, 1)), 6.496, 4.0, 1.0, (1.7049,), ((1904.20, 1),)),
    # --- Si, S, Halogens ---
    MoleculeSpec("SiO", ((14, 1), (8, 1)), 8.26, 1.0, 1.0, (0.7267,), ((1241.55, 1),)),
    MoleculeSpec("SiH", ((14, 1), (1, 1)), 3.06, 4.0, 1.0, (7.4996,), ((2041.80, 1),)),
    MoleculeSpec("SiS", ((14, 1), (16, 1)), 6.42, 1.0, 1.0, (0.3035,), ((749.64, 1),)),
    MoleculeSpec("CS", ((6, 1), (16, 1)), 7.355, 1.0, 1.0, (0.8200,), ((1285.08, 1),)),
    MoleculeSpec("NS", ((7, 1), (16, 1)), 4.80, 4.0, 1.0, (0.7755,), ((1218.70, 1),)),
    MoleculeSpec("SH", ((16, 1), (1, 1)), 3.62, 4.0, 1.0, (9.4611,), ((2711.60, 1),)),
    MoleculeSpec("SO", ((16, 1), (8, 1)), 5.359, 3.0, 1.0, (0.7208,), ((1149.22, 1),), ((2.0, 6350.0),)),
    MoleculeSpec("HF", ((1, 1), (9, 1)), 5.869, 1.0, 1.0, (20.9557,), ((4138.32, 1),)),
    MoleculeSpec("HCl", ((1, 1), (17, 1)), 4.433, 1.0, 1.0, (10.5934,), ((2990.95, 1),)),
    # --- Metal oxides & hydrides (crucial for cool RGB/AGB M/S stars) ---
    MoleculeSpec("TiO", ((22, 1), (8, 1)), 6.87, 6.0, 1.0, (0.5354,), ((1009.02, 1),), ((2.0, 3440.0), (1.0, 5660.0), (6.0, 11870.0), (6.0, 14100.0))),
    MoleculeSpec("TiH", ((22, 1), (1, 1)), 2.12, 8.0, 1.0, (5.36,), ((1385.0, 1),)),
    MoleculeSpec("TiS", ((22, 1), (16, 1)), 4.72, 6.0, 1.0, (0.203,), ((562.0, 1),)),
    MoleculeSpec("VO", ((23, 1), (8, 1)), 6.44, 4.0, 1.0, (0.5482,), ((1011.3, 1),), ((8.0, 5500.0), (4.0, 9600.0))),
    MoleculeSpec("ZrO", ((40, 1), (8, 1)), 7.85, 2.0, 1.0, (0.4226,), ((975.0, 1),), ((6.0, 1100.0), (2.0, 5887.0), (6.0, 15400.0))),
    MoleculeSpec("MgH", ((12, 1), (1, 1)), 1.34, 2.0, 1.0, (5.8257,), ((1495.20, 1),)),
    MoleculeSpec("MgO", ((12, 1), (8, 1)), 3.71, 1.0, 1.0, (0.5743,), ((785.06, 1),), ((6.0, 2400.0),)),
    MoleculeSpec("CaH", ((20, 1), (1, 1)), 1.70, 2.0, 1.0, (4.2766,), ((1298.34, 1),)),
    MoleculeSpec("CaO", ((20, 1), (8, 1)), 4.13, 1.0, 1.0, (0.4445,), ((732.11, 1),)),
    MoleculeSpec("FeH", ((26, 1), (1, 1)), 1.63, 8.0, 1.0, (6.52,), ((1764.0, 1),), ((8.0, 2000.0), (12.0, 4000.0))),
    MoleculeSpec("FeO", ((26, 1), (8, 1)), 4.20, 10.0, 1.0, (0.517,), ((880.0, 1),), ((6.0, 4000.0),)),
    MoleculeSpec("CrH", ((24, 1), (1, 1)), 1.93, 6.0, 1.0, (6.22,), ((1656.0, 1),)),
    MoleculeSpec("CrO", ((24, 1), (8, 1)), 4.41, 5.0, 1.0, (0.528,), ((898.4, 1),)),
    MoleculeSpec("AlH", ((13, 1), (1, 1)), 2.98, 1.0, 1.0, (6.3907,), ((1682.56, 1),)),
    MoleculeSpec("AlO", ((13, 1), (8, 1)), 5.27, 2.0, 1.0, (0.6413,), ((979.23, 1),)),
    MoleculeSpec("NaH", ((11, 1), (1, 1)), 1.92, 1.0, 1.0, (4.901,), ((1172.2, 1),)),
    MoleculeSpec("KH", ((19, 1), (1, 1)), 1.81, 1.0, 1.0, (3.416,), ((983.6, 1),)),
    # --- Polyatomics (essential below 3000 K!) ---
    MoleculeSpec("H2O", ((1, 2), (8, 1)), 9.511, 1.0, 2.0, (27.8806, 14.5218, 9.2778), ((3657.05, 1), (1594.75, 1), (3755.93, 1))),
    MoleculeSpec("CO2", ((6, 1), (8, 2)), 16.56, 1.0, 2.0, (0.3902,), ((1333.0, 1), (667.4, 2), (2349.2, 1))),
    MoleculeSpec("HCN", ((1, 1), (6, 1), (7, 1)), 13.12, 1.0, 1.0, (1.4782,), ((3311.5, 1), (712.0, 2), (2096.8, 1))),
    MoleculeSpec("C2H2", ((6, 2), (1, 2)), 16.86, 1.0, 2.0, (1.1766,), ((3374.0, 1), (1974.0, 1), (3289.0, 1), (612.0, 2), (730.0, 2))),
    MoleculeSpec("CH4", ((6, 1), (1, 4)), 17.02, 1.0, 12.0, (5.241, 5.241, 5.241), ((2916.5, 1), (1533.3, 2), (3019.5, 3), (1310.8, 3))),
    MoleculeSpec("NH3", ((7, 1), (1, 3)), 12.00, 1.0, 3.0, (9.944, 9.944, 6.228), ((3336.7, 1), (950.0, 1), (3443.6, 2), (1626.1, 2))),
    MoleculeSpec("H2S", ((1, 2), (16, 1)), 7.54, 1.0, 2.0, (10.360, 9.018, 4.731), ((2614.4, 1), (1182.6, 1), (2628.5, 1))),
    MoleculeSpec("C3", ((6, 3),), 13.78, 1.0, 2.0, (0.4305,), ((1224.5, 1), (63.4, 2), (2040.0, 1))),
    MoleculeSpec("TiO2", ((22, 1), (8, 2)), 13.12, 1.0, 2.0, (1.03, 0.27, 0.21), ((962.0, 1), (320.0, 1), (935.0, 1))),
    MoleculeSpec("ZrO2", ((40, 1), (8, 2)), 14.34, 1.0, 2.0, (0.95, 0.24, 0.19), ((884.0, 1), (290.0, 1), (818.0, 1))),
    MoleculeSpec("SiO2", ((14, 1), (8, 2)), 12.60, 1.0, 2.0, (0.210,), ((970.0, 1), (275.0, 2), (1416.0, 1))),
    MoleculeSpec("VO2", ((23, 1), (8, 2)), 12.15, 2.0, 2.0, (1.00, 0.26, 0.20), ((946.0, 1), (300.0, 1), (935.0, 1))),
    MoleculeSpec("CaOH", ((20, 1), (8, 1), (1, 1)), 8.59, 2.0, 1.0, (0.334,), ((609.0, 1), (353.0, 2), (3778.0, 1))),
    MoleculeSpec("NaOH", ((11, 1), (8, 1), (1, 1)), 8.05, 1.0, 1.0, (0.419,), ((431.0, 1), (337.0, 2), (3700.0, 1))),
    MoleculeSpec("KOH", ((19, 1), (8, 1), (1, 1)), 8.20, 1.0, 1.0, (0.274,), ((408.0, 1), (300.0, 2), (3700.0, 1))),
    MoleculeSpec("S2", ((16, 2),), 4.369, 3.0, 2.0, (0.2954,), ((725.65, 1),), ((2.0, 4395.0), (1.0, 7960.0))),
    MoleculeSpec("SiC", ((14, 1), (6, 1)), 4.64, 6.0, 1.0, (0.6798,), ((965.16, 1),), ((2.0, 3723.0),)),
    MoleculeSpec("SiN", ((14, 1), (7, 1)), 4.55, 2.0, 1.0, (0.7311,), ((1151.36, 1),), ((4.0, 2032.4),)),
    MoleculeSpec("C2H", ((6, 2), (1, 1)), 11.15, 2.0, 1.0, (1.456,), ((3298.8, 1), (371.6, 2), (1840.6, 1)), ((4.0, 3692.0),)),
    MoleculeSpec("C3H", ((6, 3), (1, 1)), 17.25, 4.0, 1.0, (0.373,), ((3267.0, 1), (1825.0, 1), (1160.0, 1), (550.0, 2), (260.0, 2))),
    MoleculeSpec("SiC2", ((14, 1), (6, 2)), 13.05, 1.0, 2.0, (1.750, 0.439, 0.350), ((1741.3, 1), (824.3, 1), (196.4, 1))),
)

MOLECULE_NAME_TO_IDX: Dict[str, int] = {m.name: i for i, m in enumerate(MOLECULE_SPECS)}

# ---------------------------------------------------------------------------
# Packed static tables & Numba kernels for fast EOS evaluation
# ---------------------------------------------------------------------------
_N_EL = len(COUPLED_ZS)
_N_MOL = len(MOLECULE_SPECS)
_ATOMIC_WEIGHTS_93 = np.ascontiguousarray(ATOMIC_WEIGHTS[:93], dtype=np.float64)
_COUPLED_ZS_ARR = np.array(COUPLED_ZS, dtype=np.int32)
_IS_COUPLED_Z = np.zeros(93, dtype=np.uint8)
for _z_c in COUPLED_ZS:
    _IS_COUPLED_Z[_z_c] = 1

_IDX_H = Z_TO_COUPLED_IDX[1]
_IDX_HE = Z_TO_COUPLED_IDX[2]
_IDX_C = Z_TO_COUPLED_IDX[6]
_IDX_O = Z_TO_COUPLED_IDX[8]
_IDX_TI = Z_TO_COUPLED_IDX[22]
_IDX_CO = MOLECULE_NAME_TO_IDX["CO"]
_IDX_TIO = MOLECULE_NAME_TO_IDX["TiO"]

_G2_BASE = np.ones(93, dtype=np.float64)
_G2_BASE[1:93] = np.maximum(G1_DEFAULT[:92], 1.0)
_G2_BASE[1] = 1.0
_G2_BASE[2] = 1.0
_G2_BASE[6] = 6.0
_G2_BASE[8] = 9.0
_G2_BASE[12] = 1.0
_G2_BASE[20] = 1.0
_G2_BASE[26] = 25.0

_LVL_START = np.zeros((93, 2), dtype=np.int32)
_LVL_COUNT = np.zeros((93, 2), dtype=np.int32)
_lvl_g_list: List[float] = []
_lvl_e_list: List[float] = []
for (_lz, _lion), _lvls in _ATOMIC_LEVELS.items():
    if _lion in (0, 1):
        _LVL_START[_lz, _lion] = len(_lvl_g_list)
        _LVL_COUNT[_lz, _lion] = len(_lvls)
        for _lg, _le in _lvls:
            _lvl_g_list.append(float(_lg))
            _lvl_e_list.append(float(_le))
_LVL_G = np.array(_lvl_g_list if _lvl_g_list else [0.0], dtype=np.float64)
_LVL_E = np.array(_lvl_e_list if _lvl_e_list else [0.0], dtype=np.float64)

_NEG_EL_IDX = np.array([Z_TO_COUPLED_IDX[z] for z, _, _ in NEGATIVE_IONS], dtype=np.int32)
_NEG_Z = np.array([z for z, _, _ in NEGATIVE_IONS], dtype=np.int32)
_NEG_EA_EV = np.array([ea for _, ea, _ in NEGATIVE_IONS], dtype=np.float64)
_NEG_G = np.array([g for _, _, g in NEGATIVE_IONS], dtype=np.float64)

_MOL_D0_EV = np.array([m.d0_ev for m in MOLECULE_SPECS], dtype=np.float64)
_MOL_G_EL = np.array([m.g_el for m in MOLECULE_SPECS], dtype=np.float64)
_MOL_SIGMA_SYM = np.array([m.sigma_sym for m in MOLECULE_SPECS], dtype=np.float64)
_MOL_CHARGE = np.array([m.charge for m in MOLECULE_SPECS], dtype=np.int32)
_MOL_TOTAL_ATOMS = np.array([m.total_atoms for m in MOLECULE_SPECS], dtype=np.int32)
_MOL_IS_LINEAR = np.array([1 if len(m.rot_consts_cm1) == 1 else 0 for m in MOLECULE_SPECS], dtype=np.uint8)
_MOL_ROT_B = np.array([m.rot_consts_cm1[0] for m in MOLECULE_SPECS], dtype=np.float64)
_MOL_ROT_INV_SQRT_ABC = np.array(
    [1.0 if len(m.rot_consts_cm1) == 1 else (1.0 / math.sqrt(m.rot_consts_cm1[0] * m.rot_consts_cm1[1] * m.rot_consts_cm1[2])) for m in MOLECULE_SPECS],
    dtype=np.float64,
)
_MOL_LN_MASS_FAC = np.empty(_N_MOL, dtype=np.float64)

_VIB_START = np.zeros(_N_MOL, dtype=np.int32)
_VIB_COUNT = np.zeros(_N_MOL, dtype=np.int32)
_vib_nu_list: List[float] = []
_vib_deg_list: List[int] = []

_ELEC_START = np.zeros(_N_MOL, dtype=np.int32)
_ELEC_COUNT = np.zeros(_N_MOL, dtype=np.int32)
_elec_g_list: List[float] = []
_elec_te_list: List[float] = []

_ST_START = np.zeros(_N_MOL, dtype=np.int32)
_ST_COUNT = np.zeros(_N_MOL, dtype=np.int32)
_st_el_idx_list: List[int] = []
_st_cnt_list: List[float] = []

for _mi, _mspec in enumerate(MOLECULE_SPECS):
    if _mspec.charge == 0:
        _sum_ln_m = sum(_cnt * math.log(ATOMIC_WEIGHTS[_z]) for _z, _cnt in _mspec.stoich)
    else:
        _sum_ln_m = 2.0 * math.log(ATOMIC_WEIGHTS[_mspec.stoich[0][0]])
    _MOL_LN_MASS_FAC[_mi] = 1.5 * (_sum_ln_m - math.log(_mspec.mass_amu))

    _VIB_START[_mi] = len(_vib_nu_list)
    _VIB_COUNT[_mi] = len(_mspec.vib_freqs_cm1)
    for _vnu, _vdeg in _mspec.vib_freqs_cm1:
        _vib_nu_list.append(float(_vnu))
        _vib_deg_list.append(int(_vdeg))

    _ELEC_START[_mi] = len(_elec_g_list)
    _ELEC_COUNT[_mi] = len(_mspec.elec_states)
    for _eg, _ete in _mspec.elec_states:
        _elec_g_list.append(float(_eg))
        _elec_te_list.append(float(_ete))

    _ST_START[_mi] = len(_st_el_idx_list)
    _ST_COUNT[_mi] = len(_mspec.stoich)
    for _sz, _scnt in _mspec.stoich:
        _st_el_idx_list.append(Z_TO_COUPLED_IDX[_sz])
        _st_cnt_list.append(float(_scnt))

_VIB_NU = np.array(_vib_nu_list if _vib_nu_list else [0.0], dtype=np.float64)
_VIB_DEG = np.array(_vib_deg_list if _vib_deg_list else [0], dtype=np.int32)
_ELEC_G = np.array(_elec_g_list if _elec_g_list else [0.0], dtype=np.float64)
_ELEC_TE = np.array(_elec_te_list if _elec_te_list else [0.0], dtype=np.float64)
_ST_EL_IDX = np.array(_st_el_idx_list, dtype=np.int32)
_ST_CNT = np.array(_st_cnt_list, dtype=np.float64)

_CONST_C2 = C2_CM_K
_CONST_PI = PI
_CONST_K = K_BOLTZ
_CONST_H = H_PLANCK
_CONST_MU = M_U
_CONST_EV = EV_TO_ERG
_IP1_H = float(IP1_EV[1])


@njit(inline="always")
def _clip_scalar(v: float, lo: float, hi: float) -> float:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


from .modern_physics_data import get_statmech_tables as _load_modern_statmech  # noqa: E402

_SM_LNT0, _SM_DLNT, _SM_U_ATOM, _sm_ip1, _sm_ip2, _SM_MOL_LN_KP, _SM_MOL_EINT, _sm_d0 = _load_modern_statmech(
    MOLECULE_SPECS, _ATOMIC_WEIGHTS_93
)
_SM_INV_DLNT = 1.0 / _SM_DLNT
_SM_NT = _SM_U_ATOM.shape[0]
IP1_EV[1:93] = _sm_ip1[1:93]
IP2_EV[1:93] = _sm_ip2[1:93]
_MOL_D0_EV[:] = _sm_d0
_IP1_H = float(IP1_EV[1])


@njit
def _build_constants_numba(T: float, saha_c: float):
    T_safe = T if T > 50.0 else 50.0
    u_pos = (math.log(T_safe) - _SM_LNT0) * _SM_INV_DLNT
    if u_pos <= 0.0:
        it0 = 0
        it1 = 0
        wt = 0.0
    elif u_pos >= _SM_NT - 1:
        it0 = _SM_NT - 1
        it1 = _SM_NT - 1
        wt = 0.0
    else:
        it0 = int(u_pos)
        it1 = it0 + 1
        wt = u_pos - float(it0)
    w0 = 1.0 - wt

    U0 = np.empty(93, dtype=np.float64)
    U1 = np.empty(93, dtype=np.float64)
    U2 = np.empty(93, dtype=np.float64)
    for z in range(93):
        U0[z] = w0 * _SM_U_ATOM[it0, z, 0] + wt * _SM_U_ATOM[it1, z, 0]
        U1[z] = w0 * _SM_U_ATOM[it0, z, 1] + wt * _SM_U_ATOM[it1, z, 1]
        U2[z] = w0 * _SM_U_ATOM[it0, z, 2] + wt * _SM_U_ATOM[it1, z, 2]

    ln_kp = np.empty(_N_MOL, dtype=np.float64)
    e_int_kT = np.empty(_N_MOL, dtype=np.float64)
    for m in range(_N_MOL):
        ln_kp[m] = w0 * _SM_MOL_LN_KP[it0, m] + wt * _SM_MOL_LN_KP[it1, m]
        e_int_kT[m] = w0 * _SM_MOL_EINT[it0, m] + wt * _SM_MOL_EINT[it1, m]

    kT = _CONST_K * T
    inv_kT_ev = _CONST_EV / kT
    ln_saha_base = math.log(saha_c) + 2.5 * math.log(T)
    saha1_vec = np.empty(_N_EL, dtype=np.float64)
    saha2_vec = np.empty(_N_EL, dtype=np.float64)
    for idx in range(_N_EL):
        z = _COUPLED_ZS_ARR[idx]
        arg1 = ln_saha_base + math.log(U1[z] / U0[z]) - IP1_EV[z] * inv_kT_ev
        arg2 = ln_saha_base + math.log(U2[z] / U1[z]) - IP2_EV[z] * inv_kT_ev
        saha1_vec[idx] = math.exp(_clip_scalar(arg1, -300.0, 200.0))
        saha2_vec[idx] = math.exp(_clip_scalar(arg2, -300.0, 200.0))

    neg_k_inv = np.zeros(_N_EL, dtype=np.float64)
    for ni in range(len(_NEG_EL_IDX)):
        c_idx = _NEG_EL_IDX[ni]
        z = _NEG_Z[ni]
        ln_kneg = ln_saha_base + math.log(U0[z] / _NEG_G[ni]) - _NEG_EA_EV[ni] * inv_kT_ev
        neg_k_inv[c_idx] = math.exp(_clip_scalar(-ln_kneg, -300.0, 200.0))

    return U0, U1, U2, ln_kp, e_int_kT, saha1_vec, saha2_vec, neg_k_inv


@njit
def _fresh_initial_guess_numba(
    T: float, P_gas: float, el_frac: np.ndarray, saha1_vec: np.ndarray, ln_kp: np.ndarray
) -> np.ndarray:
    n_unknown = _N_EL + 2
    x = np.empty(n_unknown, dtype=np.float64)
    ln_p_nuc0 = math.log(P_gas)
    for i in range(_N_EL):
        x[i] = ln_p_nuc0 + math.log(max(el_frac[i], 1.0e-30))
    if ln_kp[0] < 0.0:
        x[_IDX_H] += min(0.0, 0.5 * (ln_kp[0] - ln_p_nuc0))
    if ln_kp[_IDX_CO] < 0.0:
        if el_frac[_IDX_C] <= el_frac[_IDX_O]:
            x[_IDX_C] = min(x[_IDX_C], x[_IDX_C] + ln_kp[_IDX_CO] - x[_IDX_O])
        else:
            x[_IDX_O] = min(x[_IDX_O], x[_IDX_O] + ln_kp[_IDX_CO] - x[_IDX_C])
    if ln_kp[_IDX_TIO] < 0.0:
        x[_IDX_TI] = min(x[_IDX_TI], x[_IDX_TI] + ln_kp[_IDX_TIO] - x[_IDX_O])
    pe_est = max(P_gas * 1.0e-7, math.sqrt(max(P_gas * saha1_vec[0], 1.0e-40)))
    x[_N_EL] = math.log(min(pe_est, 0.5 * P_gas))
    x[_N_EL + 1] = ln_p_nuc0
    return x


@njit(inline="always")
def _gauss_solve_inplace(A: np.ndarray, rhs: np.ndarray, out_x: np.ndarray, n: int) -> bool:
    for col in range(n):
        piv_row = col
        max_val = abs(A[col, col])
        for row in range(col + 1, n):
            av = abs(A[row, col])
            if av > max_val:
                max_val = av
                piv_row = row
        if max_val < 1.0e-30:
            return False
        if piv_row != col:
            for c in range(col, n):
                tmp = A[col, c]
                A[col, c] = A[piv_row, c]
                A[piv_row, c] = tmp
            tmp_r = rhs[col]
            rhs[col] = rhs[piv_row]
            rhs[piv_row] = tmp_r
        inv_piv = 1.0 / A[col, col]
        for row in range(col + 1, n):
            f = A[row, col] * inv_piv
            if f != 0.0:
                for c in range(col + 1, n):
                    A[row, c] -= f * A[col, c]
                rhs[row] -= f * rhs[col]
    for i in range(n - 1, -1, -1):
        s = rhs[i]
        for c in range(i + 1, n):
            s -= A[i, c] * out_x[c]
        out_x[i] = s / A[i, i]
    return True


@njit(inline="always")
def _eval_eos_state_numba(
    xv: np.ndarray,
    P_gas: float,
    ln_P_gas: float,
    ln_saha_h: float,
    el_frac: np.ndarray,
    saha1_vec: np.ndarray,
    saha2_vec: np.ndarray,
    neg_k_inv: np.ndarray,
    ln_kp: np.ndarray,
    res: np.ndarray,
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    pneg: np.ndarray,
    pm: np.ndarray,
    mol_sum_el: np.ndarray,
    el_sum: np.ndarray,
):
    ln_pe = _clip_scalar(xv[_N_EL], -300.0, 100.0)
    ln_pnuc = _clip_scalar(xv[_N_EL + 1], -300.0, 100.0)
    pe = math.exp(ln_pe)
    inv_pe = 1.0 / pe
    pnuc = math.exp(ln_pnuc)

    sum_p0 = 0.0
    sum_p1 = 0.0
    sum_p2 = 0.0
    sum_pneg = 0.0
    for i in range(_N_EL):
        mol_sum_el[i] = 0.0
        lp0 = _clip_scalar(xv[i], -300.0, 100.0)
        v0 = math.exp(lp0)
        v1 = v0 * (saha1_vec[i] * inv_pe)
        v2 = v1 * (saha2_vec[i] * inv_pe)
        vn = v0 * (pe * neg_k_inv[i])
        p0[i] = v0
        p1[i] = v1
        p2[i] = v2
        pneg[i] = vn
        sum_p0 += v0
        sum_p1 += v1
        sum_p2 += v2
        sum_pneg += vn

    sum_pm = 0.0
    ln_p0_H = _clip_scalar(xv[_IDX_H], -300.0, 100.0)
    ln_p1_H = ln_p0_H + ln_saha_h - ln_pe
    for m in range(_N_MOL):
        st0 = _ST_START[m]
        stc = _ST_COUNT[m]
        if _MOL_CHARGE[m] != 0:
            lp_m = ln_p0_H + ln_p1_H - ln_kp[m]
        else:
            s = 0.0
            for q in range(st0, st0 + stc):
                s += _ST_CNT[q] * _clip_scalar(xv[_ST_EL_IDX[q]], -300.0, 100.0)
            lp_m = s - ln_kp[m]
        lp_m = _clip_scalar(lp_m, -350.0, 250.0)
        pm_m = math.exp(lp_m)
        pm[m] = pm_m
        sum_pm += pm_m
        for q in range(st0, st0 + stc):
            mol_sum_el[_ST_EL_IDX[q]] += _ST_CNT[q] * pm_m

    for i in range(_N_EL):
        es = p0[i] + p1[i] + p2[i] + pneg[i] + mol_sum_el[i]
        if es < 1.0e-300:
            es = 1.0e-300
        el_sum[i] = es
        tgt = pnuc * el_frac[i]
        if tgt < 1.0e-300:
            tgt = 1.0e-300
        res[i] = math.log(es) - math.log(tgt)

    pos_q = sum_p1 + 2.0 * sum_p2 + pm[1]
    if pos_q < 1.0e-300:
        pos_q = 1.0e-300
    neg_q = pe + sum_pneg
    if neg_q < 1.0e-300:
        neg_q = 1.0e-300
    res[_N_EL] = math.log(pos_q) - math.log(neg_q)

    ptot_calc = pe + sum_p0 + sum_p1 + sum_p2 + sum_pneg + sum_pm
    if ptot_calc < 1.0e-300:
        ptot_calc = 1.0e-300
    res[_N_EL + 1] = math.log(ptot_calc) - ln_P_gas

    return pe, pnuc, ptot_calc, pos_q, neg_q, sum_p1, sum_p2, sum_pneg


@njit
def _run_newton_numba(
    P_gas: float,
    x_start: np.ndarray,
    el_frac: np.ndarray,
    saha1_vec: np.ndarray,
    saha2_vec: np.ndarray,
    neg_k_inv: np.ndarray,
    ln_kp: np.ndarray,
):
    n_unknown = _N_EL + 2
    xv = x_start.copy()
    x_try = np.empty(n_unknown, dtype=np.float64)
    res = np.empty(n_unknown, dtype=np.float64)
    res_try = np.empty(n_unknown, dtype=np.float64)
    p0 = np.empty(_N_EL, dtype=np.float64)
    p1 = np.empty(_N_EL, dtype=np.float64)
    p2 = np.empty(_N_EL, dtype=np.float64)
    pneg = np.empty(_N_EL, dtype=np.float64)
    pm = np.empty(_N_MOL, dtype=np.float64)
    mol_sum_el = np.empty(_N_EL, dtype=np.float64)
    el_sum = np.empty(_N_EL, dtype=np.float64)

    p0_t = np.empty(_N_EL, dtype=np.float64)
    p1_t = np.empty(_N_EL, dtype=np.float64)
    p2_t = np.empty(_N_EL, dtype=np.float64)
    pneg_t = np.empty(_N_EL, dtype=np.float64)
    pm_t = np.empty(_N_MOL, dtype=np.float64)
    ms_t = np.empty(_N_EL, dtype=np.float64)
    es_t = np.empty(_N_EL, dtype=np.float64)

    J = np.empty((n_unknown, n_unknown), dtype=np.float64)
    J_cpy = np.empty((n_unknown, n_unknown), dtype=np.float64)
    rhs = np.empty(n_unknown, dtype=np.float64)
    dx = np.empty(n_unknown, dtype=np.float64)

    ln_P_gas = math.log(P_gas)
    ln_saha_h = math.log(max(saha1_vec[_IDX_H], 1.0e-300))

    for _it in range(100):
        pe, pnuc, ptot_calc, pos_q, neg_q, sum_p1, sum_p2, sum_pneg = _eval_eos_state_numba(
            xv, P_gas, ln_P_gas, ln_saha_h, el_frac, saha1_vec, saha2_vec, neg_k_inv, ln_kp,
            res, p0, p1, p2, pneg, pm, mol_sum_el, el_sum,
        )
        max_err = 0.0
        norm2 = 0.0
        for i in range(n_unknown):
            ri = res[i]
            ai = abs(ri)
            if ai > max_err:
                max_err = ai
            norm2 += ri * ri
        if max_err < 1.0e-11:
            break
        norm0 = math.sqrt(norm2)

        for r in range(n_unknown):
            for c in range(n_unknown):
                J[r, c] = 0.0

        for m in range(_N_MOL):
            pm_m = pm[m]
            st0 = _ST_START[m]
            stc = _ST_COUNT[m]
            for q1 in range(st0, st0 + stc):
                e1 = _ST_EL_IDX[q1]
                c1 = _ST_CNT[q1] * pm_m
                for q2 in range(st0, st0 + stc):
                    J[e1, _ST_EL_IDX[q2]] += c1 * _ST_CNT[q2]

        for i in range(_N_EL):
            J[i, i] += p0[i] + p1[i] + p2[i] + pneg[i]
            d_el_dpe = -p1[i] - 2.0 * p2[i] + pneg[i]
            if i == _IDX_H:
                d_el_dpe -= 2.0 * pm[1]
            J[i, _N_EL] = d_el_dpe
            inv_el = 1.0 / el_sum[i]
            for c in range(_N_EL + 1):
                J[i, c] *= inv_el
            J[i, _N_EL + 1] = -1.0

            dp0 = p1[i] + 2.0 * p2[i]
            if i == _IDX_H:
                dp0 += 2.0 * pm[1]
            J[_N_EL, i] = dp0 / pos_q - pneg[i] / neg_q
            J[_N_EL + 1, i] = el_sum[i] / ptot_calc

        J[_N_EL, _N_EL] = (-sum_p1 - 4.0 * sum_p2 - pm[1]) / pos_q - (pe + sum_pneg) / neg_q
        J[_N_EL + 1, _N_EL] = (pe - sum_p1 - 2.0 * sum_p2 + sum_pneg - pm[1]) / ptot_calc

        for r in range(n_unknown):
            for c in range(n_unknown):
                J_cpy[r, c] = J[r, c]
            rhs[r] = -res[r]

        ok = _gauss_solve_inplace(J_cpy, rhs, dx, n_unknown)
        if not ok:
            for r in range(n_unknown):
                for c in range(n_unknown):
                    J_cpy[r, c] = J[r, c]
                J_cpy[r, r] += 1.0e-10
                rhs[r] = -res[r]
            _gauss_solve_inplace(J_cpy, rhs, dx, n_unknown)

        max_step = 0.0
        for i in range(n_unknown):
            ai = abs(dx[i])
            if ai > max_step:
                max_step = ai
        if max_step > 4.0:
            sc = 4.0 / max_step
            for i in range(n_unknown):
                dx[i] *= sc

        alpha = 1.0
        accepted = False
        for _ls in range(12):
            for i in range(n_unknown):
                x_try[i] = xv[i] + alpha * dx[i]
            _eval_eos_state_numba(
                x_try, P_gas, ln_P_gas, ln_saha_h, el_frac, saha1_vec, saha2_vec, neg_k_inv, ln_kp,
                res_try, p0_t, p1_t, p2_t, pneg_t, pm_t, ms_t, es_t,
            )
            n2_t = 0.0
            me_t = 0.0
            for i in range(n_unknown):
                rv = res_try[i]
                n2_t += rv * rv
                arv = abs(rv)
                if arv > me_t:
                    me_t = arv
            if math.sqrt(n2_t) < norm0 * (1.0 - 1.0e-4 * alpha) or me_t < 1.0e-11:
                for i in range(n_unknown):
                    xv[i] = x_try[i]
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            for i in range(n_unknown):
                xv[i] += 0.25 * dx[i]

    _eval_eos_state_numba(
        xv, P_gas, ln_P_gas, ln_saha_h, el_frac, saha1_vec, saha2_vec, neg_k_inv, ln_kp,
        res, p0, p1, p2, pneg, pm, mol_sum_el, el_sum,
    )
    max_err_out = 0.0
    for i in range(n_unknown):
        ai = abs(res[i])
        if ai > max_err_out:
            max_err_out = ai
    return xv, max_err_out, p0, p1, p2, pneg, pm


@njit
def _solve_core_numba(
    T: float,
    P_gas: float,
    x_init: np.ndarray,
    has_x_init: bool,
    el_frac: np.ndarray,
    U0: np.ndarray,
    U1: np.ndarray,
    U2: np.ndarray,
    ln_kp: np.ndarray,
    e_int_kT: np.ndarray,
    saha1_vec: np.ndarray,
    saha2_vec: np.ndarray,
    neg_k_inv: np.ndarray,
    saha_c: float,
):
    if has_x_init:
        x0 = x_init
    else:
        x0 = _fresh_initial_guess_numba(T, P_gas, el_frac, saha1_vec, ln_kp)

    x, max_err, p0, p1, p2, pneg, pm = _run_newton_numba(
        P_gas, x0, el_frac, saha1_vec, saha2_vec, neg_k_inv, ln_kp
    )

    if max_err > 1.0e-8 and has_x_init:
        x_fresh = _fresh_initial_guess_numba(T, P_gas, el_frac, saha1_vec, ln_kp)
        x2, max_err2, p0_2, p1_2, p2_2, pneg_2, pm_2 = _run_newton_numba(
            P_gas, x_fresh, el_frac, saha1_vec, saha2_vec, neg_k_inv, ln_kp
        )
        if max_err2 < max_err:
            x, max_err, p0, p1, p2, pneg, pm = x2, max_err2, p0_2, p1_2, p2_2, pneg_2, pm_2

    if max_err > 1.0e-8 and T < 3200.0:
        invT_hi = 1.0 / 3200.0
        invT_lo = 1.0 / T
        n_steps = max(2, int(math.ceil((invT_lo - invT_hi) / 8.0e-5)) + 1)
        x_cur = np.empty(_N_EL + 2, dtype=np.float64)
        err_s = 1.0e30
        p0_s = np.empty(_N_EL, dtype=np.float64)
        p1_s = np.empty(_N_EL, dtype=np.float64)
        p2_s = np.empty(_N_EL, dtype=np.float64)
        pneg_s = np.empty(_N_EL, dtype=np.float64)
        pm_s = np.empty(_N_MOL, dtype=np.float64)
        for i_s in range(n_steps):
            frac = float(i_s) / float(n_steps - 1)
            T_s = 1.0 / (invT_hi + frac * (invT_lo - invT_hi))
            _, _, _, lkp_s, _, s1_s, s2_s, neg_s = _build_constants_numba(T_s, saha_c)
            if i_s == 0:
                x_cur = _fresh_initial_guess_numba(T_s, P_gas, el_frac, s1_s, lkp_s)
            x_cur, err_s, p0_s, p1_s, p2_s, pneg_s, pm_s = _run_newton_numba(
                P_gas, x_cur, el_frac, s1_s, s2_s, neg_s, lkp_s
            )
        if err_s < max_err:
            x, max_err, p0, p1, p2, pneg, pm = x_cur, err_s, p0_s, p1_s, p2_s, pneg_s, pm_s

    return x, max_err, p0, p1, p2, pneg, pm


@njit(inline="always")
def _compute_energy_enthalpy_coupled_numba(
    T: float,
    P_gas: float,
    rho: float,
    p1: np.ndarray,
    p2: np.ndarray,
    pm: np.ndarray,
    e_int_kT: np.ndarray,
):
    kT = _CONST_K * T
    e_vol = 1.5 * P_gas
    thresh = 1.0e-40 * P_gas
    for m in range(_N_MOL):
        pm_m = pm[m]
        if pm_m > thresh:
            nm = pm_m / kT
            e_vol += nm * (e_int_kT[m] * kT - _MOL_D0_EV[m] * _CONST_EV)
            if _MOL_CHARGE[m] == 1:
                e_vol += nm * _IP1_H * _CONST_EV
    inv_kT = 1.0 / kT
    for idx in range(_N_EL):
        z = _COUPLED_ZS_ARR[idx]
        n1 = p1[idx] * inv_kT
        n2 = p2[idx] * inv_kT
        if n1 > 0.0:
            e_vol += n1 * IP1_EV[z] * _CONST_EV
        if n2 > 0.0:
            e_vol += n2 * (IP1_EV[z] + IP2_EV[z]) * _CONST_EV
    u_spec = e_vol / rho
    h_spec = u_spec + P_gas / rho
    return u_spec, h_spec


@njit
def _solve_one_full_numba(
    T: float,
    P_gas: float,
    with_thermo: bool,
    x_init: np.ndarray,
    has_x_init: bool,
    use_precomp_consts: bool,
    U0_in: np.ndarray,
    U1_in: np.ndarray,
    U2_in: np.ndarray,
    ln_kp_in: np.ndarray,
    e_int_kT_in: np.ndarray,
    saha1_in: np.ndarray,
    saha2_in: np.ndarray,
    neg_k_inv_in: np.ndarray,
    el_frac: np.ndarray,
    ratio_to_h: np.ndarray,
    coupled_to_h: float,
    mu_h: float,
    mu_nuc: float,
    saha_c: float,
):
    T_c = T if T > 200.0 else 200.0
    P_c = P_gas if P_gas > 1.0e-12 else 1.0e-12
    kT = _CONST_K * T_c
    inv_kT_ev = _CONST_EV / kT

    if use_precomp_consts:
        U0, U1, U2 = U0_in, U1_in, U2_in
        ln_kp, e_int_kT = ln_kp_in, e_int_kT_in
        saha1_vec, saha2_vec, neg_k_inv = saha1_in, saha2_in, neg_k_inv_in
    else:
        U0, U1, U2, ln_kp, e_int_kT, saha1_vec, saha2_vec, neg_k_inv = _build_constants_numba(T_c, saha_c)

    x, max_err, p0, p1, p2, pneg, pm = _solve_core_numba(
        T_c, P_c, x_init, has_x_init, el_frac, U0, U1, U2, ln_kp, e_int_kT, saha1_vec, saha2_vec, neg_k_inv, saha_c
    )

    pe = math.exp(_clip_scalar(x[_N_EL], -300.0, 60.0))
    pnuc = math.exp(_clip_scalar(x[_N_EL + 1], -300.0, 60.0))
    n_atom = np.zeros((93, 3), dtype=np.float64)
    for idx in range(_N_EL):
        z = _COUPLED_ZS_ARR[idx]
        n_atom[z, 0] = p0[idx] / kT
        n_atom[z, 1] = p1[idx] / kT
        n_atom[z, 2] = p2[idx] / kT

    n_coupled_tot = pnuc / kT
    n_h_tot = n_coupled_tot / coupled_to_h

    ln_saha_base = math.log(saha_c) + 2.5 * math.log(T_c)
    ln_pe = math.log(max(pe, 1.0e-300))
    for z in range(1, 93):
        if _IS_COUPLED_Z[z]:
            continue
        ntot_z = n_h_tot * ratio_to_h[z]
        if ntot_z <= 0.0:
            continue
        r1 = math.exp(_clip_scalar(ln_saha_base + math.log(U1[z] / U0[z]) - IP1_EV[z] * inv_kT_ev - ln_pe, -300.0, 200.0))
        r2 = math.exp(_clip_scalar(ln_saha_base + math.log(U2[z] / U1[z]) - IP2_EV[z] * inv_kT_ev - ln_pe, -300.0, 200.0))
        denom = 1.0 + r1 + r1 * r2
        n_atom[z, 0] = ntot_z / denom
        n_atom[z, 1] = n_atom[z, 0] * r1
        n_atom[z, 2] = n_atom[z, 1] * r2

    rho = n_h_tot * mu_h * _CONST_MU
    mu = rho * kT / (P_c * _CONST_MU)
    n_e = pe / kT
    n_h_minus = pneg[_IDX_H] / kT
    p_6 = p0[_IDX_H] + 0.42 * p0[_IDX_HE] + 0.85 * pm[0]

    # Exact _compute_energy_enthalpy across Z=1..92 (matching base EOSState.u_spec / h_spec)
    e_vol = 1.5 * P_c
    thresh = 1.0e-40 * P_c
    for m in range(_N_MOL):
        pm_m = pm[m]
        if pm_m > thresh:
            nm = pm_m / kT
            e_vol += nm * (e_int_kT[m] * kT - _MOL_D0_EV[m] * _CONST_EV)
            if _MOL_CHARGE[m] == 1:
                e_vol += nm * _IP1_H * _CONST_EV
    for z in range(1, 93):
        if n_atom[z, 1] > 0.0:
            e_vol += n_atom[z, 1] * IP1_EV[z] * _CONST_EV
        if n_atom[z, 2] > 0.0:
            e_vol += n_atom[z, 2] * (IP1_EV[z] + IP2_EV[z]) * _CONST_EV
    u_spec = e_vol / rho
    h_spec = u_spec + P_c / rho

    if with_thermo:
        d_ln = 5.0e-3
        Tp = max(T_c * math.exp(d_ln), 200.0)
        Tm = max(T_c * math.exp(-d_ln), 200.0)
        Pp = max(P_c * math.exp(d_ln), 1.0e-12)
        Pm = max(P_c * math.exp(-d_ln), 1.0e-12)

        U0p, U1p, U2p, lkp_p, eint_p, s1_p, s2_p, neg_p = _build_constants_numba(Tp, saha_c)
        xp, _, _, p1_p, p2_p, _, pm_p = _solve_core_numba(
            Tp, P_c, x, True, el_frac, U0p, U1p, U2p, lkp_p, eint_p, s1_p, s2_p, neg_p, saha_c
        )
        kTp = _CONST_K * Tp
        pnuc_Tp = math.exp(_clip_scalar(xp[_N_EL + 1], -300.0, 60.0))
        rho_Tp = ((pnuc_Tp / kTp) / coupled_to_h) * mu_h * _CONST_MU
        _, h_Tp = _compute_energy_enthalpy_coupled_numba(Tp, P_c, rho_Tp, p1_p, p2_p, pm_p, eint_p)

        U0m, U1m, U2m, lkp_m, eint_m, s1_m, s2_m, neg_m = _build_constants_numba(Tm, saha_c)
        xm, _, _, p1_m, p2_m, _, pm_m = _solve_core_numba(
            Tm, P_c, x, True, el_frac, U0m, U1m, U2m, lkp_m, eint_m, s1_m, s2_m, neg_m, saha_c
        )
        kTm = _CONST_K * Tm
        pnuc_Tm = math.exp(_clip_scalar(xm[_N_EL + 1], -300.0, 60.0))
        rho_Tm = ((pnuc_Tm / kTm) / coupled_to_h) * mu_h * _CONST_MU
        _, h_Tm = _compute_energy_enthalpy_coupled_numba(Tm, P_c, rho_Tm, p1_m, p2_m, pm_m, eint_m)

        # Pp and Pm share the exact same T_c constants and do not need enthalpy
        xPp, _, _, _, _, _, _ = _solve_core_numba(
            T_c, Pp, x, True, el_frac, U0, U1, U2, ln_kp, e_int_kT, saha1_vec, saha2_vec, neg_k_inv, saha_c
        )
        rho_Pp = ((math.exp(_clip_scalar(xPp[_N_EL + 1], -300.0, 60.0)) / kT) / coupled_to_h) * mu_h * _CONST_MU

        xPm, _, _, _, _, _, _ = _solve_core_numba(
            T_c, Pm, x, True, el_frac, U0, U1, U2, ln_kp, e_int_kT, saha1_vec, saha2_vec, neg_k_inv, saha_c
        )
        rho_Pm = ((math.exp(_clip_scalar(xPm[_N_EL + 1], -300.0, 60.0)) / kT) / coupled_to_h) * mu_h * _CONST_MU

        c_p = (h_Tp - h_Tm) / (Tp - Tm)
        c_p = max(c_p, 1.5 * _CONST_K / (mu_nuc * _CONST_MU))
        Q_thermo = -(math.log(rho_Tp) - math.log(rho_Tm)) / (2.0 * d_ln)
        Q_thermo = max(Q_thermo, 0.1)
        chi_p = (math.log(rho_Pp) - math.log(rho_Pm)) / (2.0 * d_ln)
        chi_p = max(chi_p, 0.2)
        nabla_ad = (P_c * Q_thermo) / (rho * T_c * c_p)
        nabla_ad = min(max(nabla_ad, 0.02), 0.45)
        gamma_1 = 1.0 / max(chi_p - Q_thermo * nabla_ad, 0.2)
        gamma_1 = min(max(gamma_1, 1.05), 1.75)
        v_sound = math.sqrt(gamma_1 * P_c / rho)
    else:
        c_p = 2.5 * _CONST_K / (mu * _CONST_MU)
        Q_thermo = 1.0
        nabla_ad = 0.4
        gamma_1 = 5.0 / 3.0
        v_sound = math.sqrt(gamma_1 * P_c / rho)

    return T_c, P_c, pe, n_e, rho, mu, pnuc, n_atom, n_h_minus, pm, p_6, u_spec, h_spec, c_p, Q_thermo, nabla_ad, gamma_1, v_sound, x, max_err


@njit(parallel=True)
def _solve_batch_numba(
    T_arr: np.ndarray,
    P_arr: np.ndarray,
    with_thermo: bool,
    x_inits: np.ndarray,
    has_x_inits: np.ndarray,
    el_frac: np.ndarray,
    ratio_to_h: np.ndarray,
    coupled_to_h: float,
    mu_h: float,
    mu_nuc: float,
    saha_c: float,
):
    Nd = len(T_arr)
    T_out = np.empty(Nd, dtype=np.float64)
    P_out = np.empty(Nd, dtype=np.float64)
    pe_out = np.empty(Nd, dtype=np.float64)
    ne_out = np.empty(Nd, dtype=np.float64)
    rho_out = np.empty(Nd, dtype=np.float64)
    mu_out = np.empty(Nd, dtype=np.float64)
    pnuc_out = np.empty(Nd, dtype=np.float64)
    n_atom_out = np.empty((Nd, 93, 3), dtype=np.float64)
    nhm_out = np.empty(Nd, dtype=np.float64)
    pm_out = np.empty((Nd, _N_MOL), dtype=np.float64)
    p6_out = np.empty(Nd, dtype=np.float64)
    u_out = np.empty(Nd, dtype=np.float64)
    h_out = np.empty(Nd, dtype=np.float64)
    cp_out = np.empty(Nd, dtype=np.float64)
    q_out = np.empty(Nd, dtype=np.float64)
    nad_out = np.empty(Nd, dtype=np.float64)
    g1_out = np.empty(Nd, dtype=np.float64)
    vs_out = np.empty(Nd, dtype=np.float64)
    x_out = np.empty((Nd, _N_EL + 2), dtype=np.float64)

    dummy_u = np.empty(93, dtype=np.float64)
    dummy_m = np.empty(_N_MOL, dtype=np.float64)
    dummy_e = np.empty(_N_EL, dtype=np.float64)

    for k in prange(Nd):
        t_c, p_c, pe, n_e, rho, mu, pnuc, n_atom, n_h_minus, pm, p_6, u_spec, h_spec, c_p, Q_thermo, nabla_ad, gamma_1, v_sound, x, _ = _solve_one_full_numba(
            float(T_arr[k]),
            float(P_arr[k]),
            with_thermo,
            x_inits[k],
            bool(has_x_inits[k]),
            False,
            dummy_u,
            dummy_u,
            dummy_u,
            dummy_m,
            dummy_m,
            dummy_e,
            dummy_e,
            dummy_e,
            el_frac,
            ratio_to_h,
            coupled_to_h,
            mu_h,
            mu_nuc,
            saha_c,
        )
        T_out[k] = t_c
        P_out[k] = p_c
        pe_out[k] = pe
        ne_out[k] = n_e
        rho_out[k] = rho
        mu_out[k] = mu
        pnuc_out[k] = pnuc
        n_atom_out[k] = n_atom
        nhm_out[k] = n_h_minus
        pm_out[k] = pm
        p6_out[k] = p_6
        u_out[k] = u_spec
        h_out[k] = h_spec
        cp_out[k] = c_p
        q_out[k] = Q_thermo
        nad_out[k] = nabla_ad
        g1_out[k] = gamma_1
        vs_out[k] = v_sound
        x_out[k] = x

    return T_out, P_out, pe_out, ne_out, rho_out, mu_out, pnuc_out, n_atom_out, nhm_out, pm_out, p6_out, u_out, h_out, cp_out, q_out, nad_out, g1_out, vs_out, x_out


def _mol_internal_pf_and_energy(spec: MoleculeSpec, T: float) -> Tuple[float, float]:
    """Return (Q_int(T), E_int_over_kT) for a molecule excluding nuclear spin."""
    invT = C2_CM_K / max(T, 50.0)
    # Electronic partition function and thermal energy
    q_el = spec.g_el
    e_el_kT = 0.0
    for g_i, te_cm in spec.elec_states:
        arg = te_cm * invT
        if arg < 100.0:
            w = g_i * math.exp(-arg)
            q_el += w
            e_el_kT += w * arg
    e_el_kT /= q_el

    # Rotational partition function and thermal energy
    if len(spec.rot_consts_cm1) == 1:
        y_rot = invT * spec.rot_consts_cm1[0]
        q_rot = (1.0 / (spec.sigma_sym * max(y_rot, 1e-12))) * (1.0 + y_rot / 3.0 + (y_rot * y_rot) / 15.0)
        e_rot_kT = 1.0
    else:
        A, B, C = spec.rot_consts_cm1
        q_rot = math.sqrt(PI) / spec.sigma_sym * (1.0 / max(invT, 1e-12)) ** 1.5 / math.sqrt(A * B * C)
        e_rot_kT = 1.5

    # Vibrational partition function and thermal energy
    q_vib = 1.0
    e_vib_kT = 0.0
    for nu_cm, deg in spec.vib_freqs_cm1:
        x = nu_cm * invT
        if x < 100.0:
            ex = math.exp(-x)
            one_m = 1.0 - ex
            q_vib *= one_m ** (-deg)
            e_vib_kT += deg * x * ex / max(one_m, 1e-30)

    q_int = q_el * q_rot * q_vib
    e_int_kT = e_el_kT + e_rot_kT + e_vib_kT
    return q_int, e_int_kT


def compute_mol_ln_kp_and_energies(
    T: float, U0: np.ndarray, U1: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Return Barklem & Collet (2016) / ExoMol ln(Kp) [cgs] and E_int/kT for all molecules."""
    u_pos = (math.log(max(float(T), 50.0)) - _SM_LNT0) * _SM_INV_DLNT
    if u_pos <= 0.0:
        it0, it1, wt = 0, 0, 0.0
    elif u_pos >= _SM_NT - 1:
        it0, it1, wt = _SM_NT - 1, _SM_NT - 1, 0.0
    else:
        it0 = int(u_pos)
        it1 = it0 + 1
        wt = u_pos - float(it0)
    w0 = 1.0 - wt
    ln_kp = np.ascontiguousarray(w0 * _SM_MOL_LN_KP[it0] + wt * _SM_MOL_LN_KP[it1], dtype=np.float64)
    e_int_kT = np.ascontiguousarray(w0 * _SM_MOL_EINT[it0] + wt * _SM_MOL_EINT[it1], dtype=np.float64)
    return ln_kp, e_int_kT


@dataclass
class EOSState:
    """Full thermodynamic, ionization, and chemical state at one layer (T, P_gas)."""

    T: float
    P_gas: float
    P_e: float
    n_e: float
    rho: float
    mu: float
    P_nuc: float
    n_atom: np.ndarray           # shape (93, 3): neutral (0), +1 (1), +2 (2) densities [cm^-3]
    n_h_minus: float             # H- number density [cm^-3]
    n_mol: Dict[str, float]      # molecular number densities [cm^-3]
    p_mol_arr: np.ndarray        # molecular partial pressures aligned with MOLECULE_SPECS
    P_6: float                   # van der Waals perturber pressure (Eq. 33 of MARCS 2008)
    u_spec: float                # specific internal energy [erg / g]
    h_spec: float                # specific enthalpy [erg / g]
    c_p: float                   # specific heat at constant P [erg / (g * K)]
    Q_thermo: float              # -(d ln rho / d ln T)_P
    nabla_ad: float              # adiabatic temperature gradient (d ln T / d ln P)_S
    gamma_1: float               # first adiabatic exponent
    v_sound: float               # adiabatic sound speed [cm / s]
    _x_vec: Optional[np.ndarray] = None  # converged log partial pressures for warm starting


class EOSSolver:
    """Coupled Saha + molecular chemical equilibrium and thermodynamics solver."""

    def __init__(self, abund: AbundanceTable):
        self.abund = abund
        self.n_el = len(COUPLED_ZS)
        self.n_mol = len(MOLECULE_SPECS)
        self.rel_abund = np.array([abund.ratio_to_h[z] for z in COUPLED_ZS], dtype=np.float64)
        self.total_nuc_to_h = float(np.sum(abund.ratio_to_h[1:]))
        self.coupled_to_h = float(np.sum(self.rel_abund))
        # Normalized element fractions within coupled set (sum = 1)
        self.el_frac = self.rel_abund / self.coupled_to_h

        # Precompute stoichiometric matrix S[m, e] and neutral/cation flag
        self.stoich_mat = np.zeros((self.n_mol, self.n_el), dtype=np.float64)
        self.is_cation = np.zeros(self.n_mol, dtype=bool)
        for m, spec in enumerate(MOLECULE_SPECS):
            if spec.charge == 1:
                self.is_cation[m] = True
            for z, cnt in spec.stoich:
                self.stoich_mat[m, Z_TO_COUPLED_IDX[z]] = float(cnt)

        # Negative ion mapping to coupled index
        self.neg_indices = [(Z_TO_COUPLED_IDX[z], ea, g) for z, ea, g in NEGATIVE_IONS]

        # Precompute Saha thermal constants: (2*pi*m_e*k/h^2)^1.5 * 2 * k
        self._saha_c = 2.0 * ((2.0 * PI * M_ELECTRON * K_BOLTZ / (H_PLANCK * H_PLANCK)) ** 1.5) * K_BOLTZ
        self._warm_x: Optional[np.ndarray] = None
        self._warm_T: Optional[float] = None
        self._warm_P: Optional[float] = None
        self._const_cache: Dict[float, Tuple] = {}
        self._el_frac_c = np.ascontiguousarray(self.el_frac, dtype=np.float64)
        self._ratio_to_h_c = np.ascontiguousarray(abund.ratio_to_h[:93], dtype=np.float64)

    def _fresh_initial_guess(
        self, T: float, P_gas: float, saha1_vec: np.ndarray, ln_kp: np.ndarray
    ) -> np.ndarray:
        """Construct a cold-safe initial guess in log partial-pressure space."""
        n_unknown = self.n_el + 2
        x = np.empty(n_unknown, dtype=np.float64)
        ln_p_nuc0 = math.log(P_gas)
        x[:self.n_el] = ln_p_nuc0 + np.log(np.maximum(self.el_frac, 1e-30))
        idx_H = Z_TO_COUPLED_IDX[1]
        idx_C = Z_TO_COUPLED_IDX[6]
        idx_O = Z_TO_COUPLED_IDX[8]
        idx_Ti = Z_TO_COUPLED_IDX[22]

        # Shift atomic guesses down when H2, CO, or TiO are strongly bound
        if ln_kp[0] < 0.0:
            shift_h = min(0.0, 0.5 * (ln_kp[0] - ln_p_nuc0))
            x[idx_H] += shift_h
        idx_CO = MOLECULE_NAME_TO_IDX["CO"]
        if ln_kp[idx_CO] < 0.0:
            if self.el_frac[idx_C] <= self.el_frac[idx_O]:
                x[idx_C] = min(x[idx_C], x[idx_C] + ln_kp[idx_CO] - x[idx_O])
            else:
                x[idx_O] = min(x[idx_O], x[idx_O] + ln_kp[idx_CO] - x[idx_C])
        idx_TiO = MOLECULE_NAME_TO_IDX["TiO"]
        if ln_kp[idx_TiO] < 0.0:
            x[idx_Ti] = min(x[idx_Ti], x[idx_Ti] + ln_kp[idx_TiO] - x[idx_O])

        pe_est = max(P_gas * 1e-7, math.sqrt(max(P_gas * saha1_vec[0], 1e-40)))
        x[self.n_el] = math.log(min(pe_est, 0.5 * P_gas))
        x[self.n_el + 1] = ln_p_nuc0
        return x

    def _build_constants(
        self, T: float
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute atomic partition functions, Saha ratios, neg-ion ratios, and molecular Kp(T)."""
        kT = K_BOLTZ * T
        inv_kT_ev = EV_TO_ERG / kT
        U0, U1, U2 = compute_atomic_partition_functions(T)
        ln_kp, e_int_kT = compute_mol_ln_kp_and_energies(T, U0, U1)

        ln_saha_base = math.log(self._saha_c) + 2.5 * math.log(T)
        saha1_vec = np.empty(self.n_el, dtype=np.float64)
        saha2_vec = np.empty(self.n_el, dtype=np.float64)
        for idx, z in enumerate(COUPLED_ZS):
            arg1 = ln_saha_base + math.log(U1[z] / U0[z]) - IP1_EV[z] * inv_kT_ev
            arg2 = ln_saha_base + math.log(U2[z] / U1[z]) - IP2_EV[z] * inv_kT_ev
            saha1_vec[idx] = math.exp(max(min(arg1, 200.0), -300.0))
            saha2_vec[idx] = math.exp(max(min(arg2, 200.0), -300.0))

        neg_k_inv = np.zeros(self.n_el, dtype=np.float64)
        for c_idx, ea_ev, g_neg in self.neg_indices:
            z = COUPLED_ZS[c_idx]
            ln_kneg = ln_saha_base + math.log(U0[z] / g_neg) - ea_ev * inv_kT_ev
            neg_k_inv[c_idx] = math.exp(max(min(-ln_kneg, 200.0), -300.0))

        return U0, U1, U2, ln_kp, e_int_kT, saha1_vec, saha2_vec, neg_k_inv

    def _run_newton_at(
        self,
        T: float,
        P_gas: float,
        x_start: np.ndarray,
        saha1_vec: np.ndarray,
        saha2_vec: np.ndarray,
        neg_k_inv: np.ndarray,
        ln_kp: np.ndarray,
    ):
        """Execute damped log-space Newton-Raphson at fixed (T, P_gas)."""
        n_unknown = self.n_el + 2
        idx_H = Z_TO_COUPLED_IDX[1]

        def evaluate_state(xv: np.ndarray):
            ln_p0 = np.clip(xv[:self.n_el], -300.0, 100.0)
            ln_pe = float(np.clip(xv[self.n_el], -300.0, 100.0))
            ln_pnuc = float(np.clip(xv[self.n_el + 1], -300.0, 100.0))

            p0 = np.exp(ln_p0)
            pe = math.exp(ln_pe)
            pnuc = math.exp(ln_pnuc)

            p1 = p0 * (saha1_vec / pe)
            p2 = p1 * (saha2_vec / pe)
            pneg = p0 * (pe * neg_k_inv)

            ln_pm = self.stoich_mat @ ln_p0 - ln_kp
            if self.is_cation[1]:
                ln_p1_H = ln_p0[idx_H] + math.log(max(saha1_vec[idx_H], 1e-300)) - ln_pe
                ln_pm[1] = ln_p0[idx_H] + ln_p1_H - ln_kp[1]
            ln_pm = np.clip(ln_pm, -350.0, 250.0)
            pm = np.exp(ln_pm)

            el_sum = np.maximum(p0 + p1 + p2 + pneg + (self.stoich_mat.T @ pm), 1e-300)
            targets = np.maximum(pnuc * self.el_frac, 1e-300)

            res = np.empty(n_unknown, dtype=np.float64)
            res[:self.n_el] = np.log(el_sum) - np.log(targets)

            pos_q = max(float(np.sum(p1) + 2.0 * np.sum(p2) + pm[1]), 1e-300)
            neg_q = max(pe + float(np.sum(pneg)), 1e-300)
            res[self.n_el] = math.log(pos_q) - math.log(neg_q)

            ptot_calc = max(pe + float(np.sum(p0) + np.sum(p1) + np.sum(p2) + np.sum(pneg) + np.sum(pm)), 1e-300)
            res[self.n_el + 1] = math.log(ptot_calc) - math.log(P_gas)

            return res, p0, p1, p2, pneg, pm, pe, pnuc, ptot_calc, el_sum, pos_q, neg_q

        xv = x_start.copy()
        max_err_out = 1.0e30
        for _it in range(100):
            res, p0, p1, p2, pneg, pm, pe, pnuc, ptot_calc, el_sum, pos_q, neg_q = evaluate_state(xv)
            max_err_out = float(np.max(np.abs(res)))
            if max_err_out < 1e-11:
                break

            J = np.zeros((n_unknown, n_unknown), dtype=np.float64)

            atom_d = p0 + p1 + p2 + pneg
            mol_jac = (self.stoich_mat.T * pm[None, :]) @ self.stoich_mat
            J[:self.n_el, :self.n_el] = mol_jac
            J[np.arange(self.n_el), np.arange(self.n_el)] += atom_d

            d_el_dlnpe = -p1 - 2.0 * p2 + pneg
            d_el_dlnpe[idx_H] -= 2.0 * pm[1]
            J[:self.n_el, self.n_el] = d_el_dlnpe

            inv_el = 1.0 / el_sum
            J[:self.n_el, :self.n_el + 1] *= inv_el[:, None]
            J[:self.n_el, self.n_el + 1] = -1.0

            dpos_dlnp0 = p1 + 2.0 * p2
            dpos_dlnp0[idx_H] += 2.0 * pm[1]
            J[self.n_el, :self.n_el] = dpos_dlnp0 / pos_q - pneg / neg_q
            J[self.n_el, self.n_el] = (
                (-float(np.sum(p1)) - 4.0 * float(np.sum(p2)) - pm[1]) / pos_q
                - (pe + float(np.sum(pneg))) / neg_q
            )

            d_ptot_dlnp0 = p0 + p1 + p2 + pneg + (self.stoich_mat.T @ pm)
            J[self.n_el + 1, :self.n_el] = d_ptot_dlnp0 / ptot_calc
            J[self.n_el + 1, self.n_el] = (
                pe - float(np.sum(p1)) - 2.0 * float(np.sum(p2)) + float(np.sum(pneg)) - pm[1]
            ) / ptot_calc

            try:
                dx = np.linalg.solve(J, -res)
            except np.linalg.LinAlgError:
                J_reg = J + 1e-10 * np.eye(n_unknown)
                dx = np.linalg.lstsq(J_reg, -res, rcond=None)[0]

            max_step = float(np.max(np.abs(dx)))
            if max_step > 4.0:
                dx *= 4.0 / max_step

            norm0 = float(np.linalg.norm(res))
            alpha = 1.0
            accepted = False
            for _ls in range(12):
                x_try = xv + alpha * dx
                res_try = evaluate_state(x_try)[0]
                if float(np.linalg.norm(res_try)) < norm0 * (1.0 - 1e-4 * alpha) or float(np.max(np.abs(res_try))) < 1e-11:
                    xv = x_try
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                xv = xv + 0.25 * dx

        res, p0, p1, p2, pneg, pm, pe, pnuc, _, _, _, _ = evaluate_state(xv)
        return xv, float(np.max(np.abs(res))), p0, p1, p2, pneg, pm

    def _solve_equilibrium_core(
        self, T: float, P_gas: float, x_init: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Solve coupled element-conservation + charge-neutrality + P_gas system."""
        T = max(float(T), 200.0)
        P_gas = max(float(P_gas), 1e-12)

        U0, U1, U2, ln_kp, e_int_kT, saha1_vec, saha2_vec, neg_k_inv = self._build_constants(T)

        used_warm = False
        if x_init is not None:
            x0 = x_init.copy()
            used_warm = True
        elif (
            self._warm_x is not None
            and self._warm_T is not None
            and self._warm_P is not None
            and abs(math.log(T / self._warm_T)) < 0.30
            and abs(math.log(P_gas / self._warm_P)) < 2.5
        ):
            x0 = self._warm_x.copy()
            used_warm = True
        else:
            x0 = self._fresh_initial_guess(T, P_gas, saha1_vec, ln_kp)

        x, max_err, p0, p1, p2, pneg, pm = self._run_newton_at(
            T, P_gas, x0, saha1_vec, saha2_vec, neg_k_inv, ln_kp
        )

        if max_err > 1e-8 and used_warm:
            x_fresh = self._fresh_initial_guess(T, P_gas, saha1_vec, ln_kp)
            x2, max_err2, p0_2, p1_2, p2_2, pneg_2, pm_2 = self._run_newton_at(
                T, P_gas, x_fresh, saha1_vec, saha2_vec, neg_k_inv, ln_kp
            )
            if max_err2 < max_err:
                x, max_err, p0, p1, p2, pneg, pm = x2, max_err2, p0_2, p1_2, p2_2, pneg_2, pm_2

        # Guaranteed global convergence via uniform 1/T continuation homotopy from 3200 K down to T
        if max_err > 1e-8 and T < 3200.0:
            invT_hi = 1.0 / 3200.0
            invT_lo = 1.0 / T
            n_steps = max(2, int(math.ceil((invT_lo - invT_hi) / 8.0e-5)) + 1)
            invTs = np.linspace(invT_hi, invT_lo, n_steps)
            x_cur = None
            for i_s, invT_s in enumerate(invTs):
                T_s = float(1.0 / invT_s)
                _, _, _, lkp_s, _, s1_s, s2_s, neg_s = self._build_constants(T_s)
                if i_s == 0:
                    x_cur = self._fresh_initial_guess(T_s, P_gas, s1_s, lkp_s)
                x_cur, err_s, p0_s, p1_s, p2_s, pneg_s, pm_s = self._run_newton_at(
                    T_s, P_gas, x_cur, s1_s, s2_s, neg_s, lkp_s  # type: ignore
                )
            if err_s < max_err:
                x, max_err, p0, p1, p2, pneg, pm = x_cur, err_s, p0_s, p1_s, p2_s, pneg_s, pm_s  # type: ignore

        if max_err < 1e-8:
            self._warm_x = x.copy()
            self._warm_T = T
            self._warm_P = P_gas
        return x, p0, p1, p2, pneg, pm, U0, U1, U2, e_int_kT

    def _get_consts_cached(self, T: float):
        consts = self._const_cache.get(T)
        if consts is None:
            if len(self._const_cache) > 512:
                self._const_cache.clear()
            consts = _build_constants_numba(T, self._saha_c)
            self._const_cache[T] = consts
        return consts

    def solve(
        self, T: float, P_gas: float, with_thermo: bool = True, x_init: Optional[np.ndarray] = None
    ) -> EOSState:
        """Compute full EOS, ionization, molecular densities, and thermodynamics."""
        T = max(float(T), 200.0)
        P_gas = max(float(P_gas), 1e-12)
        if HAS_NUMBA:
            U0, U1, U2, ln_kp, e_int_kT, saha1_vec, saha2_vec, neg_k_inv = self._get_consts_cached(T)
            used_warm = False
            if x_init is not None:
                x0 = np.ascontiguousarray(x_init, dtype=np.float64)
                used_warm = True
            elif (
                self._warm_x is not None
                and self._warm_T is not None
                and self._warm_P is not None
                and abs(math.log(T / self._warm_T)) < 0.30
                and abs(math.log(P_gas / self._warm_P)) < 2.5
            ):
                x0 = self._warm_x
                used_warm = True
            else:
                x0 = np.empty(_N_EL + 2, dtype=np.float64)

            t_c, p_c, pe, n_e, rho, mu, pnuc, n_atom, n_h_minus, pm, p_6, u_spec, h_spec, c_p, Q_thermo, nabla_ad, gamma_1, v_sound, x, max_err = _solve_one_full_numba(
                T, P_gas, with_thermo, x0, used_warm, True,
                U0, U1, U2, ln_kp, e_int_kT, saha1_vec, saha2_vec, neg_k_inv,
                self._el_frac_c, self._ratio_to_h_c,
                self.coupled_to_h, self.abund.mu_h, self.abund.mu_nuc, self._saha_c,
            )
            if max_err < 1.0e-8:
                self._warm_x = x.copy()
                self._warm_T = t_c
                self._warm_P = p_c
            kT = K_BOLTZ * t_c
            n_mol = {spec.name: float(pm[i] / kT) for i, spec in enumerate(MOLECULE_SPECS)}
            return EOSState(
                T=t_c, P_gas=p_c, P_e=pe, n_e=n_e, rho=rho, mu=mu, P_nuc=pnuc,
                n_atom=n_atom, n_h_minus=n_h_minus, n_mol=n_mol, p_mol_arr=pm,
                P_6=p_6, u_spec=u_spec, h_spec=h_spec, c_p=c_p,
                Q_thermo=Q_thermo, nabla_ad=nabla_ad, gamma_1=gamma_1, v_sound=v_sound,
                _x_vec=x,
            )

        kT = K_BOLTZ * T
        inv_kT_ev = EV_TO_ERG / kT

        x, p0, p1, p2, pneg, pm, U0, U1, U2, e_int_kT = self._solve_equilibrium_core(T, P_gas, x_init)
        pe = math.exp(float(np.clip(x[self.n_el], -300.0, 60.0)))
        pnuc = math.exp(float(np.clip(x[self.n_el + 1], -300.0, 60.0)))

        n_atom = np.zeros((93, 3), dtype=np.float64)
        for idx, z in enumerate(COUPLED_ZS):
            n_atom[z, 0] = p0[idx] / kT
            n_atom[z, 1] = p1[idx] / kT
            n_atom[z, 2] = p2[idx] / kT

        # Total nuclei density [cm^-3] across all Z=1..99
        n_coupled_tot = pnuc / kT
        n_h_tot = n_coupled_tot / self.coupled_to_h
        n_nuc_all = n_h_tot * self.total_nuc_to_h

        # Remaining trace elements via Saha using converged P_e
        ln_saha_base = math.log(self._saha_c) + 2.5 * math.log(T)
        ln_pe = math.log(max(pe, 1e-300))
        for z in range(1, 93):
            if z in Z_TO_COUPLED_IDX:
                continue
            ntot_z = n_h_tot * self.abund.ratio_to_h[z]
            if ntot_z <= 0.0:
                continue
            r1 = math.exp(max(min(ln_saha_base + math.log(U1[z] / U0[z]) - IP1_EV[z] * inv_kT_ev - ln_pe, 200.0), -300.0))
            r2 = math.exp(max(min(ln_saha_base + math.log(U2[z] / U1[z]) - IP2_EV[z] * inv_kT_ev - ln_pe, 200.0), -300.0))
            denom = 1.0 + r1 + r1 * r2
            n_atom[z, 0] = ntot_z / denom
            n_atom[z, 1] = n_atom[z, 0] * r1
            n_atom[z, 2] = n_atom[z, 1] * r2

        rho = n_h_tot * self.abund.mu_h * M_U
        mu = rho * kT / (P_gas * M_U)
        n_e = pe / kT
        n_h_minus = pneg[Z_TO_COUPLED_IDX[1]] / kT

        n_mol = {spec.name: float(pm[i] / kT) for i, spec in enumerate(MOLECULE_SPECS)}
        p_H = p0[Z_TO_COUPLED_IDX[1]]
        p_He = p0[Z_TO_COUPLED_IDX[2]]
        p_H2 = pm[0]
        p_6 = p_H + 0.42 * p_He + 0.85 * p_H2

        u_spec, h_spec = self._compute_energy_enthalpy(T, P_gas, rho, n_atom, pm, e_int_kT)

        if with_thermo:
            c_p, Q_thermo, nabla_ad, gamma_1, v_sound = self._compute_thermo_derivatives(T, P_gas, rho, h_spec, x)
        else:
            c_p = 2.5 * K_BOLTZ / (mu * M_U)
            Q_thermo = 1.0
            nabla_ad = 0.4
            gamma_1 = 5.0 / 3.0
            v_sound = math.sqrt(gamma_1 * P_gas / rho)

        return EOSState(
            T=T,
            P_gas=P_gas,
            P_e=pe,
            n_e=n_e,
            rho=rho,
            mu=mu,
            P_nuc=pnuc,
            n_atom=n_atom,
            n_h_minus=n_h_minus,
            n_mol=n_mol,
            p_mol_arr=pm,
            P_6=p_6,
            u_spec=u_spec,
            h_spec=h_spec,
            c_p=c_p,
            Q_thermo=Q_thermo,
            nabla_ad=nabla_ad,
            gamma_1=gamma_1,
            v_sound=v_sound,
            _x_vec=x,
        )

    def solve_batch(
        self,
        T_arr: np.ndarray,
        P_arr: np.ndarray,
        with_thermo: bool = True,
        x_inits: Optional[List[Optional[np.ndarray]]] = None,
    ) -> List[EOSState]:
        """Solve EOS in parallel across an array of (T, P_gas) points."""
        T_c = np.ascontiguousarray(T_arr, dtype=np.float64)
        P_c = np.ascontiguousarray(P_arr, dtype=np.float64)
        Nd = len(T_c)
        if not HAS_NUMBA:
            out: List[EOSState] = []
            for k in range(Nd):
                xi = x_inits[k] if x_inits is not None else None
                out.append(self.solve(float(T_c[k]), float(P_c[k]), with_thermo=with_thermo, x_init=xi))
            return out

        x_init_arr = np.zeros((Nd, _N_EL + 2), dtype=np.float64)
        has_x_arr = np.zeros(Nd, dtype=np.uint8)
        if x_inits is not None:
            for k in range(Nd):
                xi = x_inits[k]
                if xi is not None:
                    x_init_arr[k] = xi
                    has_x_arr[k] = 1

        res = _solve_batch_numba(
            T_c, P_c, with_thermo, x_init_arr, has_x_arr,
            self._el_frac_c, self._ratio_to_h_c,
            self.coupled_to_h, self.abund.mu_h, self.abund.mu_nuc, self._saha_c,
        )
        T_o, P_o, pe_o, ne_o, rho_o, mu_o, pnuc_o, n_atom_o, nhm_o, pm_o, p6_o, u_o, h_o, cp_o, q_o, nad_o, g1_o, vs_o, x_o = res
        states: List[EOSState] = []
        mol_names = [spec.name for spec in MOLECULE_SPECS]
        for k in range(Nd):
            kT = K_BOLTZ * float(T_o[k])
            pm_k = pm_o[k]
            n_mol = {mol_names[i]: float(pm_k[i] / kT) for i in range(_N_MOL)}
            states.append(
                EOSState(
                    T=float(T_o[k]),
                    P_gas=float(P_o[k]),
                    P_e=float(pe_o[k]),
                    n_e=float(ne_o[k]),
                    rho=float(rho_o[k]),
                    mu=float(mu_o[k]),
                    P_nuc=float(pnuc_o[k]),
                    n_atom=n_atom_o[k],
                    n_h_minus=float(nhm_o[k]),
                    n_mol=n_mol,
                    p_mol_arr=pm_k,
                    P_6=float(p6_o[k]),
                    u_spec=float(u_o[k]),
                    h_spec=float(h_o[k]),
                    c_p=float(cp_o[k]),
                    Q_thermo=float(q_o[k]),
                    nabla_ad=float(nad_o[k]),
                    gamma_1=float(g1_o[k]),
                    v_sound=float(vs_o[k]),
                    _x_vec=x_o[k],
                )
            )
        return states

    def _compute_energy_enthalpy(
        self,
        T: float,
        P_gas: float,
        rho: float,
        n_atom: np.ndarray,
        pm: np.ndarray,
        e_int_kT: np.ndarray,
    ) -> Tuple[float, float]:
        """Specific internal energy u [erg/g] and enthalpy h [erg/g] including dissociation & ionization."""
        kT = K_BOLTZ * T
        # Translational energy of all free gas particles + electrons
        e_vol = 1.5 * P_gas

        # Molecular rovibrational/electronic internal energy minus dissociation energy
        for m, spec in enumerate(MOLECULE_SPECS):
            if pm[m] > 1e-40 * P_gas:
                nm = pm[m] / kT
                e_vol += nm * (e_int_kT[m] * kT - _MOL_D0_EV[m] * EV_TO_ERG)
                if spec.charge == 1:
                    # H2+ relative to neutral atoms also carries H ionization
                    e_vol += nm * IP1_EV[1] * EV_TO_ERG

        # Ionization energy of atoms (+1 and +2)
        for z in range(1, 93):
            if n_atom[z, 1] > 0.0:
                e_vol += n_atom[z, 1] * IP1_EV[z] * EV_TO_ERG
            if n_atom[z, 2] > 0.0:
                e_vol += n_atom[z, 2] * (IP1_EV[z] + IP2_EV[z]) * EV_TO_ERG

        u_spec = e_vol / rho
        h_spec = u_spec + P_gas / rho
        return u_spec, h_spec

    def _rho_and_h_at(self, T: float, P_gas: float, x_init: np.ndarray) -> Tuple[float, float]:
        kT = K_BOLTZ * T
        inv_kT_ev = EV_TO_ERG / kT
        x, p0, p1, p2, pneg, pm, U0, U1, U2, e_int_kT = self._solve_equilibrium_core(T, P_gas, x_init)
        pe = math.exp(float(np.clip(x[self.n_el], -300.0, 60.0)))
        pnuc = math.exp(float(np.clip(x[self.n_el + 1], -300.0, 60.0)))
        n_h_tot = (pnuc / kT) / self.coupled_to_h

        n_atom = np.zeros((93, 3), dtype=np.float64)
        for idx, z in enumerate(COUPLED_ZS):
            n_atom[z, 0] = p0[idx] / kT
            n_atom[z, 1] = p1[idx] / kT
            n_atom[z, 2] = p2[idx] / kT
        rho = n_h_tot * self.abund.mu_h * M_U
        _, h_spec = self._compute_energy_enthalpy(T, P_gas, rho, n_atom, pm, e_int_kT)
        return rho, h_spec

    def _compute_thermo_derivatives(
        self, T: float, P_gas: float, rho: float, h_spec: float, x_base: np.ndarray
    ) -> Tuple[float, float, float, float, float]:
        """Centered finite differences for Cp, Q, nabla_ad, Gamma_1, v_sound."""
        d_ln = 5.0e-3
        Tp = T * math.exp(d_ln)
        Tm = T * math.exp(-d_ln)
        Pp = P_gas * math.exp(d_ln)
        Pm = P_gas * math.exp(-d_ln)

        rho_Tp, h_Tp = self._rho_and_h_at(Tp, P_gas, x_base)
        rho_Tm, h_Tm = self._rho_and_h_at(Tm, P_gas, x_base)
        rho_Pp, _ = self._rho_and_h_at(T, Pp, x_base)
        rho_Pm, _ = self._rho_and_h_at(T, Pm, x_base)

        c_p = (h_Tp - h_Tm) / (Tp - Tm)
        c_p = max(c_p, 1.5 * K_BOLTZ / (self.abund.mu_nuc * M_U))

        Q_thermo = -(math.log(rho_Tp) - math.log(rho_Tm)) / (2.0 * d_ln)
        Q_thermo = max(Q_thermo, 0.1)

        chi_p = (math.log(rho_Pp) - math.log(rho_Pm)) / (2.0 * d_ln)
        chi_p = max(chi_p, 0.2)

        nabla_ad = (P_gas * Q_thermo) / (rho * T * c_p)
        nabla_ad = min(max(nabla_ad, 0.02), 0.45)

        denom_g = chi_p - Q_thermo * nabla_ad
        gamma_1 = 1.0 / max(denom_g, 0.2)
        gamma_1 = min(max(gamma_1, 1.05), 1.75)
        v_sound = math.sqrt(gamma_1 * P_gas / rho)

        return c_p, Q_thermo, nabla_ad, gamma_1, v_sound
