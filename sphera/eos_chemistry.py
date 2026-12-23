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
import warnings
import numpy as np

from .abundances import ATOMIC_WEIGHTS, AbundanceTable
from .constants import EV_TO_ERG, H_PLANCK, K_BOLTZ, M_ELECTRON, M_U, PI

EOS_CONVERGENCE_TOL = 1.0e-6

try:
    from numba import njit, prange
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False

    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        def wrapper(func):
            return func
        return wrapper

    prange = range


def compute_atomic_partition_functions(T: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return modern NIST U0, U1, U2 arrays (length 93, Z=1..92) at temperature T [K]."""
    ensure_statmech_loaded()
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
    MoleculeSpec("NaCl", ((11, 1), (17, 1)), 4.233, 1.0, 1.0, (0.2181,), ((364.6, 1),)),
    MoleculeSpec("KCl", ((19, 1), (17, 1)), 4.450, 1.0, 1.0, (0.1286,), ((279.8, 1),)),
    # --- Metal oxides & hydrides (crucial for cool RGB/AGB M/S stars) ---
    MoleculeSpec("TiO", ((22, 1), (8, 1)), 6.87, 6.0, 1.0, (0.5354,), ((1009.02, 1),), ((2.0, 3440.0), (1.0, 5660.0), (6.0, 11870.0), (6.0, 14100.0))),
    MoleculeSpec("TiH", ((22, 1), (1, 1)), 2.12, 8.0, 1.0, (5.36,), ((1385.0, 1),)),
    MoleculeSpec("TiS", ((22, 1), (16, 1)), 4.72, 6.0, 1.0, (0.203,), ((562.0, 1),)),
    MoleculeSpec("VO", ((23, 1), (8, 1)), 6.44, 4.0, 1.0, (0.5482,), ((1011.3, 1),), ((8.0, 5500.0), (4.0, 9600.0))),
    MoleculeSpec("ZrO", ((40, 1), (8, 1)), 7.904, 1.0, 1.0, (0.4226,), ((975.0, 1),), ((6.0, 1100.0), (2.0, 5887.0), (6.0, 15400.0))),
    MoleculeSpec("MgH", ((12, 1), (1, 1)), 1.34, 2.0, 1.0, (5.8257,), ((1495.20, 1),)),
    MoleculeSpec("MgO", ((12, 1), (8, 1)), 2.567, 1.0, 1.0, (0.5743,), ((785.06, 1),), ((6.0, 2400.0),)),
    MoleculeSpec("CaH", ((20, 1), (1, 1)), 1.716, 2.0, 1.0, (4.2766,), ((1298.34, 1),)),
    MoleculeSpec("CaO", ((20, 1), (8, 1)), 4.13, 1.0, 1.0, (0.4445,), ((732.11, 1),)),
    MoleculeSpec("FeH", ((26, 1), (1, 1)), 1.63, 8.0, 1.0, (6.52,), ((1764.0, 1),), ((8.0, 2000.0), (12.0, 4000.0))),
    MoleculeSpec("FeO", ((26, 1), (8, 1)), 4.20, 10.0, 1.0, (0.517,), ((880.0, 1),), ((6.0, 4000.0),)),
    MoleculeSpec("CrH", ((24, 1), (1, 1)), 1.93, 6.0, 1.0, (6.22,), ((1656.0, 1),)),
    MoleculeSpec("CrO", ((24, 1), (8, 1)), 4.740, 10.0, 1.0, (0.528,), ((898.4, 1),)),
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
    MoleculeSpec("C3", ((6, 3),), 13.678, 1.0, 2.0, (0.4305,), ((1224.5, 1), (63.4, 2), (2040.0, 1))),
    MoleculeSpec("TiO2", ((22, 1), (8, 2)), 13.12, 1.0, 2.0, (1.03, 0.27, 0.21), ((962.0, 1), (320.0, 1), (935.0, 1))),
    MoleculeSpec("ZrO2", ((40, 1), (8, 2)), 14.34, 1.0, 2.0, (0.95, 0.24, 0.19), ((884.0, 1), (290.0, 1), (818.0, 1))),
    MoleculeSpec("SiO2", ((14, 1), (8, 2)), 12.60, 1.0, 2.0, (0.210,), ((970.0, 1), (275.0, 2), (1416.0, 1))),
    MoleculeSpec("VO2", ((23, 1), (8, 2)), 12.15, 2.0, 2.0, (1.00, 0.26, 0.20), ((946.0, 1), (300.0, 1), (935.0, 1))),
    MoleculeSpec("CaOH", ((20, 1), (8, 1), (1, 1)), 8.59, 2.0, 1.0, (0.334,), ((609.0, 1), (353.0, 2), (3778.0, 1))),
    MoleculeSpec("NaOH", ((11, 1), (8, 1), (1, 1)), 7.856, 1.0, 1.0, (0.419,), ((431.0, 1), (337.0, 2), (3700.0, 1))),
    MoleculeSpec("KOH", ((19, 1), (8, 1), (1, 1)), 8.096, 1.0, 1.0, (0.274,), ((408.0, 1), (300.0, 2), (3700.0, 1))),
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
_TRACE_ZS = tuple(z for z in range(1, 93) if not _IS_COUPLED_Z[z])
_TRACE_ZS_ARR = np.array(_TRACE_ZS, dtype=np.int32)
_N_TRACE = len(_TRACE_ZS)

_IDX_H = Z_TO_COUPLED_IDX[1]
_IDX_HE = Z_TO_COUPLED_IDX[2]
_IDX_C = Z_TO_COUPLED_IDX[6]
_IDX_O = Z_TO_COUPLED_IDX[8]
_IDX_TI = Z_TO_COUPLED_IDX[22]
_IDX_CO = MOLECULE_NAME_TO_IDX["CO"]
_IDX_TIO = MOLECULE_NAME_TO_IDX["TiO"]
_IDX_H2 = MOLECULE_NAME_TO_IDX["H2"]
_IDX_H2P = MOLECULE_NAME_TO_IDX["H2+"]

_NEG_EL_IDX = np.array([Z_TO_COUPLED_IDX[z] for z, _, _ in NEGATIVE_IONS], dtype=np.int32)
_NEG_Z = np.array([z for z, _, _ in NEGATIVE_IONS], dtype=np.int32)
_NEG_EA_EV = np.array([ea for _, ea, _ in NEGATIVE_IONS], dtype=np.float64)
_NEG_G = np.array([g for _, _, g in NEGATIVE_IONS], dtype=np.float64)

_MOL_CHARGE = np.array([m.charge for m in MOLECULE_SPECS], dtype=np.int32)
_CHARGED_MOL_IDXS = tuple(i for i, m in enumerate(MOLECULE_SPECS) if m.charge != 0)
if (
    _CHARGED_MOL_IDXS != (_IDX_H2P,)
    or MOLECULE_SPECS[_IDX_H2P].charge != 1
    or MOLECULE_SPECS[_IDX_H2P].stoich != ((1, 2),)
):
    raise ValueError(
        "EOS solver requires H2+ (charge=+1, stoich=((1, 2),)) to be the sole charged molecule in MOLECULE_SPECS."
    )
if MOLECULE_SPECS[_IDX_H2].charge != 0 or MOLECULE_SPECS[_IDX_H2].stoich != ((1, 2),):
    raise ValueError("EOS solver requires H2 (charge=0, stoich=((1, 2),)) in MOLECULE_SPECS.")

_ST_START = np.zeros(_N_MOL, dtype=np.int32)
_ST_COUNT = np.zeros(_N_MOL, dtype=np.int32)
_st_el_idx_list: List[int] = []
_st_cnt_list: List[float] = []

for _mi, _mspec in enumerate(MOLECULE_SPECS):
    _ST_START[_mi] = len(_st_el_idx_list)
    _ST_COUNT[_mi] = len(_mspec.stoich)
    for _sz, _scnt in _mspec.stoich:
        _st_el_idx_list.append(Z_TO_COUPLED_IDX[_sz])
        _st_cnt_list.append(float(_scnt))

_ST_EL_IDX = np.array(_st_el_idx_list, dtype=np.int32)
_ST_CNT = np.array(_st_cnt_list, dtype=np.float64)

_CONST_K = K_BOLTZ
_CONST_MU = M_U
_CONST_EV = EV_TO_ERG


@njit(inline="always", cache=True)
def _clip_scalar(v: float, lo: float, hi: float) -> float:
    if math.isnan(v) or v < lo:
        return lo
    if v > hi:
        return hi
    return v


from .modern_physics_data import get_statmech_cache_sig, get_statmech_tables as _load_modern_statmech  # noqa: E402

_STATMECH_LOADED = False
_STATMECH_CACHE_SIG = ""
_SM_LNT0 = 0.0
_SM_DLNT = 1.0
_SM_INV_DLNT = 1.0
_SM_NT = 0
_SM_U_ATOM = np.ones((1, 93, 4), dtype=np.float64)
IP1_EV = np.zeros(93, dtype=np.float64)
IP2_EV = np.zeros(93, dtype=np.float64)
IP3_EV = np.zeros(93, dtype=np.float64)
_MOL_D0_EV = np.zeros(_N_MOL, dtype=np.float64)
_IP1_H = 13.5984346
_SM_T_GRID = np.ones(1, dtype=np.float64)
_SM_DLNU_DLNT = np.zeros((1, 93, 4), dtype=np.float64)
_SM_MOL_LN_KP = np.zeros((1, _N_MOL), dtype=np.float64)
_SM_MOL_EINT = np.zeros((1, _N_MOL), dtype=np.float64)
_SM_MOL_LN_KP_RED = np.zeros((1, _N_MOL), dtype=np.float64)


def ensure_statmech_loaded() -> str:
    """Lazily load compiled statistical-mechanics tables without touching disk or network at import."""
    global _STATMECH_LOADED, _STATMECH_CACHE_SIG
    global _SM_LNT0, _SM_DLNT, _SM_INV_DLNT, _SM_NT
    global _SM_U_ATOM, _SM_MOL_LN_KP, _SM_MOL_EINT, _MOL_D0_EV
    global _IP1_H, _SM_T_GRID, _SM_DLNU_DLNT, _SM_MOL_LN_KP_RED
    if _STATMECH_LOADED:
        return _STATMECH_CACHE_SIG

    lnt0, dlnt, u_atom, ip1, ip2, ip3, mol_ln_kp, mol_eint, d0 = _load_modern_statmech(
        MOLECULE_SPECS, _ATOMIC_WEIGHTS_93
    )
    sig = get_statmech_cache_sig(MOLECULE_SPECS, _ATOMIC_WEIGHTS_93)
    _SM_LNT0 = float(lnt0)
    _SM_DLNT = float(dlnt)
    _SM_INV_DLNT = 1.0 / _SM_DLNT
    _SM_NT = int(u_atom.shape[0])
    _SM_U_ATOM = np.ascontiguousarray(u_atom, dtype=np.float64)
    IP1_EV[1:93] = ip1[1:93]
    IP2_EV[1:93] = ip2[1:93]
    IP3_EV[1:93] = ip3[1:93]
    _IP1_H = float(IP1_EV[1])
    _MOL_D0_EV = np.ascontiguousarray(d0, dtype=np.float64)
    _SM_MOL_LN_KP = np.ascontiguousarray(mol_ln_kp, dtype=np.float64)
    _SM_MOL_EINT = np.ascontiguousarray(mol_eint, dtype=np.float64)
    _SM_T_GRID = np.exp(_SM_LNT0 + np.arange(_SM_NT, dtype=np.float64) * _SM_DLNT)
    _SM_DLNU_DLNT = np.ascontiguousarray(
        np.gradient(np.log(np.maximum(_SM_U_ATOM, 1.0)), _SM_DLNT, axis=0),
        dtype=np.float64,
    )
    _SM_MOL_LN_KP_RED = np.ascontiguousarray(
        _SM_MOL_LN_KP + (EV_TO_ERG / (K_BOLTZ * _SM_T_GRID))[:, None] * _MOL_D0_EV[None, :],
        dtype=np.float64,
    )
    _STATMECH_CACHE_SIG = sig
    _STATMECH_LOADED = True
    return sig


def _get_statmech_numba_args():
    ensure_statmech_loaded()
    return (
        _SM_LNT0,
        _SM_INV_DLNT,
        _SM_U_ATOM,
        _SM_DLNU_DLNT,
        _SM_MOL_LN_KP_RED,
        _SM_MOL_EINT,
        _MOL_D0_EV,
        IP1_EV,
        IP2_EV,
        IP3_EV,
    )


@njit(cache=True)
def _build_constants_numba(
    T: float,
    saha_c: float,
    sm_lnt0: float,
    sm_inv_dlnt: float,
    sm_u_atom: np.ndarray,
    sm_mol_ln_kp_red: np.ndarray,
    sm_mol_eint: np.ndarray,
    mol_d0_ev: np.ndarray,
    ip1_ev: np.ndarray,
    ip2_ev: np.ndarray,
    ip3_ev: np.ndarray,
):
    T_safe = T if T > 50.0 else 50.0
    sm_nt = sm_u_atom.shape[0]
    u_pos = (math.log(T_safe) - sm_lnt0) * sm_inv_dlnt
    if u_pos <= 0.0:
        it0 = 0
        it1 = 0
        wt = 0.0
    elif u_pos >= sm_nt - 1:
        it0 = sm_nt - 1
        it1 = sm_nt - 1
        wt = 0.0
    else:
        it0 = int(u_pos)
        it1 = it0 + 1
        wt = u_pos - float(it0)
    w0 = 1.0 - wt

    U0 = np.empty(93, dtype=np.float64)
    U1 = np.empty(93, dtype=np.float64)
    U2 = np.empty(93, dtype=np.float64)
    U3 = np.empty(93, dtype=np.float64)
    for z in range(93):
        U0[z] = w0 * sm_u_atom[it0, z, 0] + wt * sm_u_atom[it1, z, 0]
        U1[z] = w0 * sm_u_atom[it0, z, 1] + wt * sm_u_atom[it1, z, 1]
        U2[z] = w0 * sm_u_atom[it0, z, 2] + wt * sm_u_atom[it1, z, 2]
        U3[z] = w0 * sm_u_atom[it0, z, 3] + wt * sm_u_atom[it1, z, 3]

    kT = _CONST_K * T_safe
    inv_kT_ev = _CONST_EV / kT

    ln_kp = np.empty(_N_MOL, dtype=np.float64)
    e_int_kT = np.empty(_N_MOL, dtype=np.float64)
    for m in range(_N_MOL):
        ln_kp[m] = (w0 * sm_mol_ln_kp_red[it0, m] + wt * sm_mol_ln_kp_red[it1, m]) - mol_d0_ev[m] * inv_kT_ev
        e_int_kT[m] = w0 * sm_mol_eint[it0, m] + wt * sm_mol_eint[it1, m]

    ln_saha_base = math.log(saha_c) + 2.5 * math.log(T_safe)
    saha1_vec = np.empty(_N_EL, dtype=np.float64)
    saha2_vec = np.empty(_N_EL, dtype=np.float64)
    saha3_vec = np.empty(_N_EL, dtype=np.float64)
    for idx in range(_N_EL):
        z = _COUPLED_ZS_ARR[idx]
        arg1 = ln_saha_base + math.log(U1[z] / U0[z]) - ip1_ev[z] * inv_kT_ev
        saha1_vec[idx] = math.exp(_clip_scalar(arg1, -600.0, 200.0))
        if z <= 1:
            saha2_vec[idx] = 0.0
            saha3_vec[idx] = 0.0
        elif z == 2:
            arg2 = ln_saha_base + math.log(U2[z] / U1[z]) - ip2_ev[z] * inv_kT_ev
            saha2_vec[idx] = math.exp(_clip_scalar(arg2, -600.0, 200.0))
            saha3_vec[idx] = 0.0
        else:
            arg2 = ln_saha_base + math.log(U2[z] / U1[z]) - ip2_ev[z] * inv_kT_ev
            saha2_vec[idx] = math.exp(_clip_scalar(arg2, -600.0, 200.0))
            arg3 = ln_saha_base + math.log(U3[z] / U2[z]) - ip3_ev[z] * inv_kT_ev
            saha3_vec[idx] = math.exp(_clip_scalar(arg3, -600.0, 200.0))

    neg_k_inv = np.zeros(_N_EL, dtype=np.float64)
    for ni in range(len(_NEG_EL_IDX)):
        c_idx = _NEG_EL_IDX[ni]
        z = _NEG_Z[ni]
        ln_kneg = ln_saha_base + math.log(U0[z] / _NEG_G[ni]) - _NEG_EA_EV[ni] * inv_kT_ev
        neg_k_inv[c_idx] = math.exp(_clip_scalar(-ln_kneg, -600.0, 200.0))

    saha1_tr = np.empty(_N_TRACE, dtype=np.float64)
    saha2_tr = np.empty(_N_TRACE, dtype=np.float64)
    saha3_tr = np.empty(_N_TRACE, dtype=np.float64)
    for itr in range(_N_TRACE):
        z = _TRACE_ZS_ARR[itr]
        arg1_t = ln_saha_base + math.log(U1[z] / U0[z]) - ip1_ev[z] * inv_kT_ev
        saha1_tr[itr] = math.exp(_clip_scalar(arg1_t, -600.0, 200.0))
        arg2_t = ln_saha_base + math.log(U2[z] / U1[z]) - ip2_ev[z] * inv_kT_ev
        saha2_tr[itr] = math.exp(_clip_scalar(arg2_t, -600.0, 200.0))
        arg3_t = ln_saha_base + math.log(U3[z] / U2[z]) - ip3_ev[z] * inv_kT_ev
        saha3_tr[itr] = math.exp(_clip_scalar(arg3_t, -600.0, 200.0))

    return U0, U1, U2, U3, ln_kp, e_int_kT, saha1_vec, saha2_vec, saha3_vec, neg_k_inv, saha1_tr, saha2_tr, saha3_tr


@njit(cache=True)
def _fresh_initial_guess_numba(
    T: float, P_gas: float, el_frac: np.ndarray, saha1_vec: np.ndarray, ln_kp: np.ndarray
) -> np.ndarray:
    n_unknown = _N_EL + 2
    x = np.empty(n_unknown, dtype=np.float64)
    ln_p_nuc0 = math.log(P_gas)
    for i in range(_N_EL):
        if el_frac[i] <= 0.0:
            x[i] = -600.0
        else:
            x[i] = ln_p_nuc0 + math.log(max(el_frac[i], 1.0e-30))
    if ln_kp[_IDX_H2] < 0.0:
        x[_IDX_H] += min(0.0, 0.5 * (ln_kp[_IDX_H2] - ln_p_nuc0))
    if ln_kp[_IDX_CO] < 0.0:
        if el_frac[_IDX_C] <= el_frac[_IDX_O]:
            x[_IDX_C] = min(x[_IDX_C], x[_IDX_C] + ln_kp[_IDX_CO] - x[_IDX_O])
        else:
            x[_IDX_O] = min(x[_IDX_O], x[_IDX_O] + ln_kp[_IDX_CO] - x[_IDX_C])
    if ln_kp[_IDX_TIO] < 0.0:
        x[_IDX_TI] = min(x[_IDX_TI], x[_IDX_TI] + ln_kp[_IDX_TIO] - x[_IDX_O])
    pe_est = max(P_gas * 1.0e-7, math.sqrt(max(P_gas * saha1_vec[_IDX_H], 1.0e-40)))
    x[_N_EL] = math.log(min(pe_est, 0.5 * P_gas))
    x[_N_EL + 1] = ln_p_nuc0
    return x


@njit(inline="always", cache=True)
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


@njit(inline="always", cache=True)
def _eval_eos_state_numba(
    xv: np.ndarray,
    P_gas: float,
    ln_P_gas: float,
    ln_saha_h: float,
    el_frac: np.ndarray,
    trace_frac: np.ndarray,
    saha1_vec: np.ndarray,
    saha2_vec: np.ndarray,
    saha3_vec: np.ndarray,
    neg_k_inv: np.ndarray,
    saha1_tr: np.ndarray,
    saha2_tr: np.ndarray,
    saha3_tr: np.ndarray,
    ln_kp: np.ndarray,
    res: np.ndarray,
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    p3: np.ndarray,
    pneg: np.ndarray,
    pm: np.ndarray,
    mol_sum_el: np.ndarray,
    el_sum: np.ndarray,
):
    ln_pe = _clip_scalar(xv[_N_EL], -600.0, 100.0)
    ln_pnuc = _clip_scalar(xv[_N_EL + 1], -600.0, 100.0)
    pe = math.exp(ln_pe)
    inv_pe = 1.0 / pe
    pnuc = math.exp(ln_pnuc)

    sum_p0 = 0.0
    sum_p1 = 0.0
    sum_p2 = 0.0
    sum_p3 = 0.0
    sum_pneg = 0.0
    for i in range(_N_EL):
        mol_sum_el[i] = 0.0
        if el_frac[i] <= 0.0:
            p0[i] = 0.0
            p1[i] = 0.0
            p2[i] = 0.0
            p3[i] = 0.0
            pneg[i] = 0.0
            continue
        lp0 = _clip_scalar(xv[i], -600.0, 100.0)
        v0 = math.exp(lp0)
        v1 = v0 * (saha1_vec[i] * inv_pe)
        v2 = v1 * (saha2_vec[i] * inv_pe)
        v3 = v2 * (saha3_vec[i] * inv_pe)
        vn = v0 * (pe * neg_k_inv[i])
        p0[i] = v0
        p1[i] = v1
        p2[i] = v2
        p3[i] = v3
        pneg[i] = vn
        sum_p0 += v0
        sum_p1 += v1
        sum_p2 += v2
        sum_p3 += v3
        sum_pneg += vn

    sum_pm = 0.0
    ln_p0_H = _clip_scalar(xv[_IDX_H], -600.0, 100.0)
    ln_p1_H = ln_p0_H + ln_saha_h - ln_pe
    for m in range(_N_MOL):
        st0 = _ST_START[m]
        stc = _ST_COUNT[m]
        zero_el = False
        for q in range(st0, st0 + stc):
            if el_frac[_ST_EL_IDX[q]] <= 0.0:
                zero_el = True
                break
        if zero_el:
            pm[m] = 0.0
            continue
        if _MOL_CHARGE[m] != 0:
            lp_m = ln_p0_H + ln_p1_H - ln_kp[m]
        else:
            s = 0.0
            for q in range(st0, st0 + stc):
                s += _ST_CNT[q] * _clip_scalar(xv[_ST_EL_IDX[q]], -600.0, 100.0)
            lp_m = s - ln_kp[m]
        lp_m = _clip_scalar(lp_m, -700.0, 250.0)
        pm_m = math.exp(lp_m)
        pm[m] = pm_m
        sum_pm += pm_m
        for q in range(st0, st0 + stc):
            mol_sum_el[_ST_EL_IDX[q]] += _ST_CNT[q] * pm_m

    for i in range(_N_EL):
        if el_frac[i] <= 0.0:
            el_sum[i] = 1.0
            res[i] = 0.0
            continue
        es = p0[i] + p1[i] + p2[i] + p3[i] + pneg[i] + mol_sum_el[i]
        if es < 1.0e-300:
            es = 1.0e-300
        el_sum[i] = es
        tgt = pnuc * el_frac[i]
        if tgt < 1.0e-300:
            tgt = 1.0e-300
        res[i] = math.log(es) - math.log(tgt)

    trace_ptot = 0.0
    trace_pos_q = 0.0
    trace_dpos_dlnpe = 0.0
    for itr in range(_N_TRACE):
        tf = trace_frac[itr]
        if tf <= 0.0:
            continue
        pnuc_z = pnuc * tf
        trace_ptot += pnuc_z
        r1 = saha1_tr[itr] * inv_pe
        r2 = saha2_tr[itr] * inv_pe
        r3 = saha3_tr[itr] * inv_pe
        n1 = r1
        n2 = n1 * r2
        n3 = n2 * r3
        denom = 1.0 + n1 + n2 + n3
        f1 = n1 / denom
        f2 = n2 / denom
        f3 = n3 / denom
        q_bar = f1 + 2.0 * f2 + 3.0 * f3
        dq_dlnpe = -(f1 + 4.0 * f2 + 9.0 * f3 - q_bar * q_bar)
        trace_pos_q += pnuc_z * q_bar
        trace_dpos_dlnpe += pnuc_z * dq_dlnpe

    pos_q = sum_p1 + 2.0 * sum_p2 + 3.0 * sum_p3 + pm[_IDX_H2P] + trace_pos_q
    if pos_q < 1.0e-300:
        pos_q = 1.0e-300
    neg_q = pe + sum_pneg
    if neg_q < 1.0e-300:
        neg_q = 1.0e-300
    res[_N_EL] = math.log(pos_q) - math.log(neg_q)

    ptot_calc = pe + sum_p0 + sum_p1 + sum_p2 + sum_p3 + sum_pneg + sum_pm + trace_ptot
    if ptot_calc < 1.0e-300:
        ptot_calc = 1.0e-300
    res[_N_EL + 1] = math.log(ptot_calc) - ln_P_gas

    return pe, pnuc, ptot_calc, pos_q, neg_q, sum_p1, sum_p2, sum_p3, sum_pneg, trace_ptot, trace_pos_q, trace_dpos_dlnpe


@njit(inline="always", cache=True)
def _combine_err(a: float, b: float) -> float:
    if (not math.isfinite(a)) or (not math.isfinite(b)):
        return math.inf
    return a if a >= b else b


@njit(cache=True)
def _run_newton_numba(
    P_gas: float,
    x_start: np.ndarray,
    el_frac: np.ndarray,
    trace_frac: np.ndarray,
    saha1_vec: np.ndarray,
    saha2_vec: np.ndarray,
    saha3_vec: np.ndarray,
    neg_k_inv: np.ndarray,
    saha1_tr: np.ndarray,
    saha2_tr: np.ndarray,
    saha3_tr: np.ndarray,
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
    p3 = np.empty(_N_EL, dtype=np.float64)
    pneg = np.empty(_N_EL, dtype=np.float64)
    pm = np.empty(_N_MOL, dtype=np.float64)
    mol_sum_el = np.empty(_N_EL, dtype=np.float64)
    el_sum = np.empty(_N_EL, dtype=np.float64)

    p0_t = np.empty(_N_EL, dtype=np.float64)
    p1_t = np.empty(_N_EL, dtype=np.float64)
    p2_t = np.empty(_N_EL, dtype=np.float64)
    p3_t = np.empty(_N_EL, dtype=np.float64)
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
        pe, _pnuc, ptot_calc, pos_q, neg_q, sum_p1, sum_p2, sum_p3, sum_pneg, trace_ptot, trace_pos_q, trace_dpos_dlnpe = _eval_eos_state_numba(
            xv, P_gas, ln_P_gas, ln_saha_h, el_frac, trace_frac, saha1_vec, saha2_vec, saha3_vec, neg_k_inv, saha1_tr, saha2_tr, saha3_tr, ln_kp,
            res, p0, p1, p2, p3, pneg, pm, mol_sum_el, el_sum,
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
            if el_frac[i] <= 0.0:
                for c in range(n_unknown):
                    J[i, c] = 0.0
                    J[c, i] = 0.0
                J[i, i] = 1.0
                continue
            J[i, i] += p0[i] + p1[i] + p2[i] + p3[i] + pneg[i]
            d_el_dpe = -p1[i] - 2.0 * p2[i] - 3.0 * p3[i] + pneg[i]
            if i == _IDX_H:
                d_el_dpe -= 2.0 * pm[_IDX_H2P]
            J[i, _N_EL] = d_el_dpe
            inv_el = 1.0 / el_sum[i]
            for c in range(_N_EL + 1):
                J[i, c] *= inv_el
            J[i, _N_EL + 1] = -1.0

            dp0 = p1[i] + 2.0 * p2[i] + 3.0 * p3[i]
            if i == _IDX_H:
                dp0 += 2.0 * pm[_IDX_H2P]
            J[_N_EL, i] = dp0 / pos_q - pneg[i] / neg_q
            J[_N_EL + 1, i] = el_sum[i] / ptot_calc

        J[_N_EL, _N_EL] = (-sum_p1 - 4.0 * sum_p2 - 9.0 * sum_p3 - pm[_IDX_H2P] + trace_dpos_dlnpe) / pos_q - (pe + sum_pneg) / neg_q
        J[_N_EL, _N_EL + 1] = trace_pos_q / pos_q
        J[_N_EL + 1, _N_EL] = (pe - sum_p1 - 2.0 * sum_p2 - 3.0 * sum_p3 + sum_pneg - pm[_IDX_H2P]) / ptot_calc
        J[_N_EL + 1, _N_EL + 1] = trace_ptot / ptot_calc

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
            ok2 = _gauss_solve_inplace(J_cpy, rhs, dx, n_unknown)
            if not ok2:
                for i in range(n_unknown):
                    dx[i] = 0.0
                break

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
        best_n2 = 1.0e300
        best_alpha = 0.0
        for _ls in range(12):
            for i in range(n_unknown):
                x_try[i] = _clip_scalar(xv[i] + alpha * dx[i], -600.0, 100.0)
            _eval_eos_state_numba(
                x_try, P_gas, ln_P_gas, ln_saha_h, el_frac, trace_frac, saha1_vec, saha2_vec, saha3_vec, neg_k_inv, saha1_tr, saha2_tr, saha3_tr, ln_kp,
                res_try, p0_t, p1_t, p2_t, p3_t, pneg_t, pm_t, ms_t, es_t,
            )
            n2_t = 0.0
            me_t = 0.0
            for i in range(n_unknown):
                rv = res_try[i]
                n2_t += rv * rv
                arv = abs(rv)
                if arv > me_t:
                    me_t = arv
            if math.isfinite(n2_t) and n2_t < best_n2:
                best_n2 = n2_t
                best_alpha = alpha
            if math.sqrt(n2_t) < norm0 * (1.0 - 1.0e-4 * alpha) or me_t < 1.0e-11:
                for i in range(n_unknown):
                    xv[i] = x_try[i]
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            if best_alpha > 0.0 and math.sqrt(best_n2) <= 2.0 * norm0:
                for i in range(n_unknown):
                    xv[i] = _clip_scalar(xv[i] + best_alpha * dx[i], -600.0, 100.0)
            else:
                break

    _eval_eos_state_numba(
        xv, P_gas, ln_P_gas, ln_saha_h, el_frac, trace_frac, saha1_vec, saha2_vec, saha3_vec, neg_k_inv, saha1_tr, saha2_tr, saha3_tr, ln_kp,
        res, p0, p1, p2, p3, pneg, pm, mol_sum_el, el_sum,
    )
    max_err_out = 0.0
    for i in range(n_unknown):
        ai = abs(res[i])
        if not math.isfinite(ai):
            max_err_out = math.inf
            break
        if ai > max_err_out:
            max_err_out = ai
    return xv, max_err_out, p0, p1, p2, p3, pneg, pm


@njit(cache=True)
def _solve_core_numba(
    T: float,
    P_gas: float,
    x_init: np.ndarray,
    has_x_init: bool,
    el_frac: np.ndarray,
    trace_frac: np.ndarray,
    ln_kp: np.ndarray,
    saha1_vec: np.ndarray,
    saha2_vec: np.ndarray,
    saha3_vec: np.ndarray,
    neg_k_inv: np.ndarray,
    saha1_tr: np.ndarray,
    saha2_tr: np.ndarray,
    saha3_tr: np.ndarray,
    saha_c: float,
    sm_lnt0: float,
    sm_inv_dlnt: float,
    sm_u_atom: np.ndarray,
    sm_mol_ln_kp_red: np.ndarray,
    sm_mol_eint: np.ndarray,
    mol_d0_ev: np.ndarray,
    ip1_ev: np.ndarray,
    ip2_ev: np.ndarray,
    ip3_ev: np.ndarray,
):
    if has_x_init:
        x0 = x_init
    else:
        x0 = _fresh_initial_guess_numba(T, P_gas, el_frac, saha1_vec, ln_kp)

    x, max_err, p0, p1, p2, p3, pneg, pm = _run_newton_numba(
        P_gas, x0, el_frac, trace_frac, saha1_vec, saha2_vec, saha3_vec, neg_k_inv, saha1_tr, saha2_tr, saha3_tr, ln_kp
    )

    if ((not math.isfinite(max_err)) or max_err > 1.0e-8) and has_x_init:
        x_fresh = _fresh_initial_guess_numba(T, P_gas, el_frac, saha1_vec, ln_kp)
        x2, max_err2, p0_2, p1_2, p2_2, p3_2, pneg_2, pm_2 = _run_newton_numba(
            P_gas, x_fresh, el_frac, trace_frac, saha1_vec, saha2_vec, saha3_vec, neg_k_inv, saha1_tr, saha2_tr, saha3_tr, ln_kp
        )
        if math.isfinite(max_err2) and ((not math.isfinite(max_err)) or max_err2 < max_err):
            x, max_err, p0, p1, p2, p3, pneg, pm = x2, max_err2, p0_2, p1_2, p2_2, p3_2, pneg_2, pm_2

    if ((not math.isfinite(max_err)) or max_err > 1.0e-8) and T < 3200.0:
        T_eff_lo = max(T, 200.0)
        invT_hi = 1.0 / 3200.0
        invT_lo = 1.0 / T_eff_lo
        n_steps = max(4, int(math.ceil((invT_lo - invT_hi) / 5.0e-5)) + 1)
        x_cur = np.empty(_N_EL + 2, dtype=np.float64)
        err_s = 1.0e30
        p0_s = np.empty(_N_EL, dtype=np.float64)
        p1_s = np.empty(_N_EL, dtype=np.float64)
        p2_s = np.empty(_N_EL, dtype=np.float64)
        p3_s = np.empty(_N_EL, dtype=np.float64)
        pneg_s = np.empty(_N_EL, dtype=np.float64)
        pm_s = np.empty(_N_MOL, dtype=np.float64)
        for i_s in range(n_steps):
            frac = float(i_s) / float(n_steps - 1)
            T_s = 1.0 / (invT_hi + frac * (invT_lo - invT_hi))
            _, _, _, _, lkp_s, _, s1_s, s2_s, s3_s, neg_s, s1_tr_s, s2_tr_s, s3_tr_s = _build_constants_numba(
                T_s, saha_c, sm_lnt0, sm_inv_dlnt, sm_u_atom, sm_mol_ln_kp_red, sm_mol_eint, mol_d0_ev, ip1_ev, ip2_ev, ip3_ev
            )
            if i_s == 0:
                x_cur = _fresh_initial_guess_numba(T_s, P_gas, el_frac, s1_s, lkp_s)
            x_cur, err_s, p0_s, p1_s, p2_s, p3_s, pneg_s, pm_s = _run_newton_numba(
                P_gas, x_cur, el_frac, trace_frac, s1_s, s2_s, s3_s, neg_s, s1_tr_s, s2_tr_s, s3_tr_s, lkp_s
            )
        if math.isfinite(err_s) and ((not math.isfinite(max_err)) or err_s < max_err):
            x, max_err, p0, p1, p2, p3, pneg, pm = x_cur, err_s, p0_s, p1_s, p2_s, p3_s, pneg_s, pm_s

    return x, max_err, p0, p1, p2, p3, pneg, pm


@njit(inline="always", cache=True)
def _compute_energy_enthalpy_coupled_numba(
    T: float,
    P_gas: float,
    rho: float,
    pe: float,
    pnuc: float,
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    p3: np.ndarray,
    pneg: np.ndarray,
    pm: np.ndarray,
    trace_frac: np.ndarray,
    saha1_tr: np.ndarray,
    saha2_tr: np.ndarray,
    saha3_tr: np.ndarray,
    e_int_kT: np.ndarray,
    sm_lnt0: float,
    sm_inv_dlnt: float,
    sm_dlnu_dlnt: np.ndarray,
    mol_d0_ev: np.ndarray,
    ip1_ev: np.ndarray,
    ip2_ev: np.ndarray,
    ip3_ev: np.ndarray,
):
    kT = _CONST_K * T
    T_safe = T if T > 50.0 else 50.0
    sm_nt = sm_dlnu_dlnt.shape[0]
    u_pos = (math.log(T_safe) - sm_lnt0) * sm_inv_dlnt
    if u_pos <= 0.0:
        it0 = 0
        it1 = 0
        wt = 0.0
    elif u_pos >= sm_nt - 1:
        it0 = sm_nt - 1
        it1 = sm_nt - 1
        wt = 0.0
    else:
        it0 = int(u_pos)
        it1 = it0 + 1
        wt = u_pos - float(it0)
    w0 = 1.0 - wt
    ip1_h = ip1_ev[1]

    e_vol = 1.5 * P_gas
    thresh = 1.0e-40 * P_gas
    for m in range(_N_MOL):
        pm_m = pm[m]
        if pm_m > thresh:
            nm = pm_m / kT
            e_vol += nm * (e_int_kT[m] * kT - mol_d0_ev[m] * _CONST_EV)
            if _MOL_CHARGE[m] == 1:
                e_vol += nm * ip1_h * _CONST_EV
    inv_kT = 1.0 / kT
    for idx in range(_N_EL):
        z = _COUPLED_ZS_ARR[idx]
        n0 = p0[idx] * inv_kT
        n1 = p1[idx] * inv_kT
        n2 = p2[idx] * inv_kT
        n3 = p3[idx] * inv_kT
        if n0 > 0.0:
            d0 = w0 * sm_dlnu_dlnt[it0, z, 0] + wt * sm_dlnu_dlnt[it1, z, 0]
            e_vol += n0 * kT * d0
        if n1 > 0.0:
            d1 = w0 * sm_dlnu_dlnt[it0, z, 1] + wt * sm_dlnu_dlnt[it1, z, 1]
            e_vol += n1 * (ip1_ev[z] * _CONST_EV + kT * d1)
        if n2 > 0.0:
            d2 = w0 * sm_dlnu_dlnt[it0, z, 2] + wt * sm_dlnu_dlnt[it1, z, 2]
            e_vol += n2 * ((ip1_ev[z] + ip2_ev[z]) * _CONST_EV + kT * d2)
        if n3 > 0.0:
            d3 = w0 * sm_dlnu_dlnt[it0, z, 3] + wt * sm_dlnu_dlnt[it1, z, 3]
            e_vol += n3 * ((ip1_ev[z] + ip2_ev[z] + ip3_ev[z]) * _CONST_EV + kT * d3)
    for ni in range(len(_NEG_EL_IDX)):
        c_idx = _NEG_EL_IDX[ni]
        n_ng = pneg[c_idx] * inv_kT
        if n_ng > 0.0:
            e_vol -= n_ng * _NEG_EA_EV[ni] * _CONST_EV
    inv_pe = 1.0 / max(pe, 1.0e-300)
    for itr in range(_N_TRACE):
        tf = trace_frac[itr]
        if tf <= 0.0:
            continue
        z = _TRACE_ZS_ARR[itr]
        ntot_z = (pnuc * tf) * inv_kT
        r1 = saha1_tr[itr] * inv_pe
        r2 = saha2_tr[itr] * inv_pe
        r3 = saha3_tr[itr] * inv_pe
        denom = 1.0 + r1 + r1 * r2 + r1 * r2 * r3
        n0z = ntot_z / denom
        n1z = n0z * r1
        n2z = n1z * r2
        n3z = n2z * r3
        if n0z > 0.0:
            d0 = w0 * sm_dlnu_dlnt[it0, z, 0] + wt * sm_dlnu_dlnt[it1, z, 0]
            e_vol += n0z * kT * d0
        if n1z > 0.0:
            d1 = w0 * sm_dlnu_dlnt[it0, z, 1] + wt * sm_dlnu_dlnt[it1, z, 1]
            e_vol += n1z * (ip1_ev[z] * _CONST_EV + kT * d1)
        if n2z > 0.0:
            d2 = w0 * sm_dlnu_dlnt[it0, z, 2] + wt * sm_dlnu_dlnt[it1, z, 2]
            e_vol += n2z * ((ip1_ev[z] + ip2_ev[z]) * _CONST_EV + kT * d2)
        if n3z > 0.0:
            d3 = w0 * sm_dlnu_dlnt[it0, z, 3] + wt * sm_dlnu_dlnt[it1, z, 3]
            e_vol += n3z * ((ip1_ev[z] + ip2_ev[z] + ip3_ev[z]) * _CONST_EV + kT * d3)
    u_spec = e_vol / rho
    h_spec = u_spec + P_gas / rho
    return u_spec, h_spec


@njit(cache=True)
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
    U3_in: np.ndarray,
    ln_kp_in: np.ndarray,
    e_int_kT_in: np.ndarray,
    saha1_in: np.ndarray,
    saha2_in: np.ndarray,
    saha3_in: np.ndarray,
    neg_k_inv_in: np.ndarray,
    saha1_tr_in: np.ndarray,
    saha2_tr_in: np.ndarray,
    saha3_tr_in: np.ndarray,
    el_frac: np.ndarray,
    trace_frac: np.ndarray,
    ratio_to_h: np.ndarray,
    all_to_h: float,
    mu_h: float,
    mu_nuc: float,
    saha_c: float,
    sm_lnt0: float,
    sm_inv_dlnt: float,
    sm_u_atom: np.ndarray,
    sm_dlnu_dlnt: np.ndarray,
    sm_mol_ln_kp_red: np.ndarray,
    sm_mol_eint: np.ndarray,
    mol_d0_ev: np.ndarray,
    ip1_ev: np.ndarray,
    ip2_ev: np.ndarray,
    ip3_ev: np.ndarray,
):
    T_c = T if T > 200.0 else 200.0
    P_c = P_gas if P_gas > 1.0e-12 else 1.0e-12
    kT = _CONST_K * T_c
    inv_kT_ev = _CONST_EV / kT
    sm_nt = sm_dlnu_dlnt.shape[0]
    ip1_h = ip1_ev[1]

    if use_precomp_consts:
        U0, U1, U2, U3 = U0_in, U1_in, U2_in, U3_in
        ln_kp, e_int_kT = ln_kp_in, e_int_kT_in
        saha1_vec, saha2_vec, saha3_vec, neg_k_inv = saha1_in, saha2_in, saha3_in, neg_k_inv_in
        saha1_tr, saha2_tr, saha3_tr = saha1_tr_in, saha2_tr_in, saha3_tr_in
    else:
        U0, U1, U2, U3, ln_kp, e_int_kT, saha1_vec, saha2_vec, saha3_vec, neg_k_inv, saha1_tr, saha2_tr, saha3_tr = _build_constants_numba(
            T_c, saha_c, sm_lnt0, sm_inv_dlnt, sm_u_atom, sm_mol_ln_kp_red, sm_mol_eint, mol_d0_ev, ip1_ev, ip2_ev, ip3_ev
        )

    x, max_err, p0, p1, p2, p3, pneg, pm = _solve_core_numba(
        T_c, P_c, x_init, has_x_init, el_frac, trace_frac, ln_kp, saha1_vec, saha2_vec, saha3_vec, neg_k_inv, saha1_tr, saha2_tr, saha3_tr,
        saha_c, sm_lnt0, sm_inv_dlnt, sm_u_atom, sm_mol_ln_kp_red, sm_mol_eint, mol_d0_ev, ip1_ev, ip2_ev, ip3_ev,
    )

    pe = math.exp(_clip_scalar(x[_N_EL], -600.0, 60.0))
    pnuc = math.exp(_clip_scalar(x[_N_EL + 1], -600.0, 60.0))
    n_atom = np.zeros((93, 4), dtype=np.float64)
    for idx in range(_N_EL):
        z = _COUPLED_ZS_ARR[idx]
        n_atom[z, 0] = p0[idx] / kT
        n_atom[z, 1] = p1[idx] / kT
        n_atom[z, 2] = p2[idx] / kT
        n_atom[z, 3] = p3[idx] / kT

    n_all_tot = pnuc / kT
    n_h_tot = n_all_tot / all_to_h

    ln_saha_base = math.log(saha_c) + 2.5 * math.log(T_c)
    ln_pe = math.log(max(pe, 1.0e-300))
    for z in range(1, 93):
        if _IS_COUPLED_Z[z]:
            continue
        ntot_z = n_h_tot * ratio_to_h[z]
        if ntot_z <= 0.0:
            continue
        r1 = math.exp(_clip_scalar(ln_saha_base + math.log(U1[z] / U0[z]) - ip1_ev[z] * inv_kT_ev - ln_pe, -600.0, 200.0))
        r2 = 0.0 if z == 1 else math.exp(_clip_scalar(ln_saha_base + math.log(U2[z] / U1[z]) - ip2_ev[z] * inv_kT_ev - ln_pe, -600.0, 200.0))
        r3 = 0.0 if z <= 2 else math.exp(_clip_scalar(ln_saha_base + math.log(U3[z] / U2[z]) - ip3_ev[z] * inv_kT_ev - ln_pe, -600.0, 200.0))
        denom = 1.0 + r1 + r1 * r2 + r1 * r2 * r3
        n_atom[z, 0] = ntot_z / denom
        n_atom[z, 1] = n_atom[z, 0] * r1
        n_atom[z, 2] = n_atom[z, 1] * r2
        n_atom[z, 3] = n_atom[z, 2] * r3

    rho = n_h_tot * mu_h * _CONST_MU
    mu = rho * kT / (P_c * _CONST_MU)
    n_e = pe / kT
    n_h_minus = pneg[_IDX_H] / kT
    p_6 = p0[_IDX_H] + 0.42 * p0[_IDX_HE] + 0.85 * pm[_IDX_H2]

    # Exact _compute_energy_enthalpy across Z=1..92 (matching base EOSState.u_spec / h_spec)
    u_pos = (math.log(T_c) - sm_lnt0) * sm_inv_dlnt
    if u_pos <= 0.0:
        it0, it1, wt = 0, 0, 0.0
    elif u_pos >= sm_nt - 1:
        it0, it1, wt = sm_nt - 1, sm_nt - 1, 0.0
    else:
        it0 = int(u_pos)
        it1 = it0 + 1
        wt = u_pos - float(it0)
    w0 = 1.0 - wt

    e_vol = 1.5 * P_c
    thresh = 1.0e-40 * P_c
    for m in range(_N_MOL):
        pm_m = pm[m]
        if pm_m > thresh:
            nm = pm_m / kT
            e_vol += nm * (e_int_kT[m] * kT - mol_d0_ev[m] * _CONST_EV)
            if _MOL_CHARGE[m] == 1:
                e_vol += nm * ip1_h * _CONST_EV
    for z in range(1, 93):
        n0z = n_atom[z, 0]
        n1z = n_atom[z, 1]
        n2z = n_atom[z, 2]
        n3z = n_atom[z, 3]
        if n0z > 0.0:
            e_vol += n0z * kT * (w0 * sm_dlnu_dlnt[it0, z, 0] + wt * sm_dlnu_dlnt[it1, z, 0])
        if n1z > 0.0:
            d1z = w0 * sm_dlnu_dlnt[it0, z, 1] + wt * sm_dlnu_dlnt[it1, z, 1]
            e_vol += n1z * (ip1_ev[z] * _CONST_EV + kT * d1z)
        if n2z > 0.0:
            d2z = w0 * sm_dlnu_dlnt[it0, z, 2] + wt * sm_dlnu_dlnt[it1, z, 2]
            e_vol += n2z * ((ip1_ev[z] + ip2_ev[z]) * _CONST_EV + kT * d2z)
        if n3z > 0.0:
            d3z = w0 * sm_dlnu_dlnt[it0, z, 3] + wt * sm_dlnu_dlnt[it1, z, 3]
            e_vol += n3z * ((ip1_ev[z] + ip2_ev[z] + ip3_ev[z]) * _CONST_EV + kT * d3z)
    for ni in range(len(_NEG_EL_IDX)):
        c_idx = _NEG_EL_IDX[ni]
        n_ng = pneg[c_idx] / kT
        if n_ng > 0.0:
            e_vol -= n_ng * _NEG_EA_EV[ni] * _CONST_EV
    u_spec = e_vol / rho
    h_spec = u_spec + P_c / rho

    worst_err = max_err if math.isfinite(max_err) else math.inf
    if (
        (not math.isfinite(pe))
        or (not math.isfinite(pnuc))
        or (not math.isfinite(rho))
        or rho <= 0.0
        or (not math.isfinite(u_spec))
        or (not math.isfinite(h_spec))
    ):
        worst_err = math.inf
    thermo_clamped = False

    if with_thermo:
        d_ln = 5.0e-3
        Tp = T_c * math.exp(d_ln)
        U0p, U1p, U2p, U3p, lkp_p, eint_p, s1_p, s2_p, s3_p, neg_p, s1_tr_p, s2_tr_p, s3_tr_p = _build_constants_numba(
            Tp, saha_c, sm_lnt0, sm_inv_dlnt, sm_u_atom, sm_mol_ln_kp_red, sm_mol_eint, mol_d0_ev, ip1_ev, ip2_ev, ip3_ev
        )
        xp, err_Tp, p0_p, p1_p, p2_p, p3_p, pneg_p, pm_p = _solve_core_numba(
            Tp, P_c, x, True, el_frac, trace_frac, lkp_p, s1_p, s2_p, s3_p, neg_p, s1_tr_p, s2_tr_p, s3_tr_p,
            saha_c, sm_lnt0, sm_inv_dlnt, sm_u_atom, sm_mol_ln_kp_red, sm_mol_eint, mol_d0_ev, ip1_ev, ip2_ev, ip3_ev,
        )
        worst_err = _combine_err(worst_err, err_Tp)
        kTp = _CONST_K * Tp
        pe_Tp = math.exp(_clip_scalar(xp[_N_EL], -600.0, 60.0))
        pnuc_Tp = math.exp(_clip_scalar(xp[_N_EL + 1], -600.0, 60.0))
        rho_Tp = ((pnuc_Tp / kTp) / all_to_h) * mu_h * _CONST_MU
        _, h_Tp = _compute_energy_enthalpy_coupled_numba(
            Tp, P_c, rho_Tp, pe_Tp, pnuc_Tp, p0_p, p1_p, p2_p, p3_p, pneg_p, pm_p, trace_frac, s1_tr_p, s2_tr_p, s3_tr_p, eint_p,
            sm_lnt0, sm_inv_dlnt, sm_dlnu_dlnt, mol_d0_ev, ip1_ev, ip2_ev, ip3_ev,
        )

        Tm_raw = T_c * math.exp(-d_ln)
        if Tm_raw >= 200.0:
            Tm = Tm_raw
            U0m, U1m, U2m, U3m, lkp_m, eint_m, s1_m, s2_m, s3_m, neg_m, s1_tr_m, s2_tr_m, s3_tr_m = _build_constants_numba(
                Tm, saha_c, sm_lnt0, sm_inv_dlnt, sm_u_atom, sm_mol_ln_kp_red, sm_mol_eint, mol_d0_ev, ip1_ev, ip2_ev, ip3_ev
            )
            xm, err_Tm, p0_m, p1_m, p2_m, p3_m, pneg_m, pm_m = _solve_core_numba(
                Tm, P_c, x, True, el_frac, trace_frac, lkp_m, s1_m, s2_m, s3_m, neg_m, s1_tr_m, s2_tr_m, s3_tr_m,
                saha_c, sm_lnt0, sm_inv_dlnt, sm_u_atom, sm_mol_ln_kp_red, sm_mol_eint, mol_d0_ev, ip1_ev, ip2_ev, ip3_ev,
            )
            worst_err = _combine_err(worst_err, err_Tm)
            kTm = _CONST_K * Tm
            pe_Tm = math.exp(_clip_scalar(xm[_N_EL], -600.0, 60.0))
            pnuc_Tm = math.exp(_clip_scalar(xm[_N_EL + 1], -600.0, 60.0))
            rho_Tm = ((pnuc_Tm / kTm) / all_to_h) * mu_h * _CONST_MU
            _, h_Tm = _compute_energy_enthalpy_coupled_numba(
                Tm, P_c, rho_Tm, pe_Tm, pnuc_Tm, p0_m, p1_m, p2_m, p3_m, pneg_m, pm_m, trace_frac, s1_tr_m, s2_tr_m, s3_tr_m, eint_m,
                sm_lnt0, sm_inv_dlnt, sm_dlnu_dlnt, mol_d0_ev, ip1_ev, ip2_ev, ip3_ev,
            )
        else:
            Tm = T_c
            rho_Tm = rho
            _, h_Tm = _compute_energy_enthalpy_coupled_numba(
                T_c, P_c, rho, pe, pnuc, p0, p1, p2, p3, pneg, pm, trace_frac, saha1_tr, saha2_tr, saha3_tr, e_int_kT,
                sm_lnt0, sm_inv_dlnt, sm_dlnu_dlnt, mol_d0_ev, ip1_ev, ip2_ev, ip3_ev,
            )

        # Pp and Pm share the exact same T_c constants and do not need enthalpy
        Pp = P_c * math.exp(d_ln)
        xPp, err_Pp, _, _, _, _, _, _ = _solve_core_numba(
            T_c, Pp, x, True, el_frac, trace_frac, ln_kp, saha1_vec, saha2_vec, saha3_vec, neg_k_inv, saha1_tr, saha2_tr, saha3_tr,
            saha_c, sm_lnt0, sm_inv_dlnt, sm_u_atom, sm_mol_ln_kp_red, sm_mol_eint, mol_d0_ev, ip1_ev, ip2_ev, ip3_ev,
        )
        worst_err = _combine_err(worst_err, err_Pp)
        rho_Pp = ((math.exp(_clip_scalar(xPp[_N_EL + 1], -600.0, 60.0)) / kT) / all_to_h) * mu_h * _CONST_MU

        Pm_raw = P_c * math.exp(-d_ln)
        if Pm_raw >= 1.0e-12:
            Pm = Pm_raw
            xPm, err_Pm, _, _, _, _, _, _ = _solve_core_numba(
                T_c, Pm, x, True, el_frac, trace_frac, ln_kp, saha1_vec, saha2_vec, saha3_vec, neg_k_inv, saha1_tr, saha2_tr, saha3_tr,
                saha_c, sm_lnt0, sm_inv_dlnt, sm_u_atom, sm_mol_ln_kp_red, sm_mol_eint, mol_d0_ev, ip1_ev, ip2_ev, ip3_ev,
            )
            worst_err = _combine_err(worst_err, err_Pm)
            rho_Pm = ((math.exp(_clip_scalar(xPm[_N_EL + 1], -600.0, 60.0)) / kT) / all_to_h) * mu_h * _CONST_MU
        else:
            Pm = P_c
            rho_Pm = rho

        dln_T_span = math.log(Tp / Tm)
        dln_P_span = math.log(Pp / Pm)
        cp_floor = 1.5 * _CONST_K / (mu_nuc * _CONST_MU)
        c_p_raw = (h_Tp - h_Tm) / (Tp - Tm)
        if (not math.isfinite(c_p_raw)) or c_p_raw < cp_floor:
            thermo_clamped = True
            c_p = cp_floor
        else:
            c_p = c_p_raw

        Q_raw = -(math.log(rho_Tp) - math.log(rho_Tm)) / dln_T_span if (rho_Tp > 0.0 and rho_Tm > 0.0) else math.nan
        if (not math.isfinite(Q_raw)) or Q_raw < 0.1:
            thermo_clamped = True
            Q_thermo = 0.1
        else:
            Q_thermo = Q_raw

        chi_p_raw = (math.log(rho_Pp) - math.log(rho_Pm)) / dln_P_span if (rho_Pp > 0.0 and rho_Pm > 0.0) else math.nan
        if (not math.isfinite(chi_p_raw)) or chi_p_raw < 0.2:
            thermo_clamped = True
            chi_p = 0.2
        else:
            chi_p = chi_p_raw

        nabla_ad_raw = (P_c * Q_thermo) / (rho * T_c * c_p) if (rho > 0.0 and c_p > 0.0) else math.nan
        if (not math.isfinite(nabla_ad_raw)) or nabla_ad_raw < 0.02 or nabla_ad_raw > 0.45:
            thermo_clamped = True
            nabla_ad = 0.4 if (not math.isfinite(nabla_ad_raw)) else min(max(nabla_ad_raw, 0.02), 0.45)
        else:
            nabla_ad = nabla_ad_raw

        denom_g = chi_p - Q_thermo * nabla_ad
        if (not math.isfinite(denom_g)) or denom_g < 0.2:
            thermo_clamped = True
            denom_g = 0.2

        gamma_1_raw = 1.0 / denom_g
        if (not math.isfinite(gamma_1_raw)) or gamma_1_raw < 1.05 or gamma_1_raw > 1.75:
            thermo_clamped = True
            gamma_1 = (5.0 / 3.0) if (not math.isfinite(gamma_1_raw)) else min(max(gamma_1_raw, 1.05), 1.75)
        else:
            gamma_1 = gamma_1_raw
        v_sound = math.sqrt(gamma_1 * P_c / rho) if (math.isfinite(rho) and rho > 0.0) else 0.0
    else:
        c_p = 2.5 * _CONST_K / (mu * _CONST_MU)
        Q_thermo = 1.0
        nabla_ad = 0.4
        gamma_1 = 5.0 / 3.0
        v_sound = math.sqrt(gamma_1 * P_c / rho) if (math.isfinite(rho) and rho > 0.0) else 0.0

    return T_c, P_c, pe, n_e, rho, mu, pnuc, n_atom, n_h_minus, pm, p_6, u_spec, h_spec, c_p, Q_thermo, nabla_ad, gamma_1, v_sound, x, worst_err, thermo_clamped


@njit(parallel=True, cache=True)
def _solve_batch_numba(
    T_arr: np.ndarray,
    P_arr: np.ndarray,
    with_thermo: bool,
    x_inits: np.ndarray,
    has_x_inits: np.ndarray,
    el_frac: np.ndarray,
    trace_frac: np.ndarray,
    ratio_to_h: np.ndarray,
    all_to_h: float,
    mu_h: float,
    mu_nuc: float,
    saha_c: float,
    sm_lnt0: float,
    sm_inv_dlnt: float,
    sm_u_atom: np.ndarray,
    sm_dlnu_dlnt: np.ndarray,
    sm_mol_ln_kp_red: np.ndarray,
    sm_mol_eint: np.ndarray,
    mol_d0_ev: np.ndarray,
    ip1_ev: np.ndarray,
    ip2_ev: np.ndarray,
    ip3_ev: np.ndarray,
):
    Nd = len(T_arr)
    T_out = np.empty(Nd, dtype=np.float64)
    P_out = np.empty(Nd, dtype=np.float64)
    pe_out = np.empty(Nd, dtype=np.float64)
    ne_out = np.empty(Nd, dtype=np.float64)
    rho_out = np.empty(Nd, dtype=np.float64)
    mu_out = np.empty(Nd, dtype=np.float64)
    pnuc_out = np.empty(Nd, dtype=np.float64)
    n_atom_out = np.empty((Nd, 93, 4), dtype=np.float64)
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
    max_err_out = np.empty(Nd, dtype=np.float64)
    clamped_out = np.empty(Nd, dtype=np.uint8)

    dummy_u = np.empty(93, dtype=np.float64)
    dummy_m = np.empty(_N_MOL, dtype=np.float64)
    dummy_e = np.empty(_N_EL, dtype=np.float64)
    dummy_tr = np.empty(_N_TRACE, dtype=np.float64)

    for k in prange(Nd):
        t_c, p_c, pe, n_e, rho, mu, pnuc, n_atom, n_h_minus, pm, p_6, u_spec, h_spec, c_p, Q_thermo, nabla_ad, gamma_1, v_sound, x, worst_err, thermo_clamped = _solve_one_full_numba(
            float(T_arr[k]),
            float(P_arr[k]),
            with_thermo,
            x_inits[k],
            bool(has_x_inits[k]),
            False,
            dummy_u,
            dummy_u,
            dummy_u,
            dummy_u,
            dummy_m,
            dummy_m,
            dummy_e,
            dummy_e,
            dummy_e,
            dummy_e,
            dummy_tr,
            dummy_tr,
            dummy_tr,
            el_frac,
            trace_frac,
            ratio_to_h,
            all_to_h,
            mu_h,
            mu_nuc,
            saha_c,
            sm_lnt0,
            sm_inv_dlnt,
            sm_u_atom,
            sm_dlnu_dlnt,
            sm_mol_ln_kp_red,
            sm_mol_eint,
            mol_d0_ev,
            ip1_ev,
            ip2_ev,
            ip3_ev,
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
        max_err_out[k] = worst_err
        clamped_out[k] = np.uint8(1 if thermo_clamped else 0)

    return T_out, P_out, pe_out, ne_out, rho_out, mu_out, pnuc_out, n_atom_out, nhm_out, pm_out, p6_out, u_out, h_out, cp_out, q_out, nad_out, g1_out, vs_out, x_out, max_err_out, clamped_out


def compute_mol_ln_kp_and_energies(
    T: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return Barklem & Collet (2016) / ExoMol ln(Kp) [cgs] and E_int/kT for all molecules."""
    ensure_statmech_loaded()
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
    inv_kT_ev = EV_TO_ERG / (K_BOLTZ * max(float(T), 50.0))
    ln_kp = np.ascontiguousarray(
        (w0 * _SM_MOL_LN_KP_RED[it0] + wt * _SM_MOL_LN_KP_RED[it1]) - _MOL_D0_EV * inv_kT_ev,
        dtype=np.float64,
    )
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
    n_atom: np.ndarray           # shape (93, 4): neutral (0), +1 (1), +2 (2), +3 (3) densities [cm^-3]
    n_h_minus: float             # H- number density [cm^-3]
    n_mol: Dict[str, float]      # molecular number densities [cm^-3]
    P_6: float                   # van der Waals perturber pressure (Eq. 33 of MARCS 2008)
    u_spec: float                # specific internal energy [erg / g]
    h_spec: float                # specific enthalpy [erg / g]
    c_p: float                   # specific heat at constant P [erg / (g * K)]
    Q_thermo: float              # -(d ln rho / d ln T)_P
    nabla_ad: float              # adiabatic temperature gradient (d ln T / d ln P)_S
    gamma_1: float               # first adiabatic exponent
    v_sound: float               # adiabatic sound speed [cm / s]
    _x_vec: Optional[np.ndarray] = None  # converged log partial pressures for warm starting
    max_err: float = 0.0         # worst coupled equilibrium residual across base & perturbed solves
    converged: bool = True       # True iff worst residual <= EOS_CONVERGENCE_TOL and not clamped
    thermo_clamped: bool = False # True if any thermodynamic derivative hit safety clamps or was non-finite


class EOSSolver:
    """Coupled Saha + molecular chemical equilibrium and thermodynamics solver."""

    def __init__(self, abund: AbundanceTable, raise_on_fail: bool = False):
        ensure_statmech_loaded()
        self.abund = abund
        self.raise_on_fail = bool(raise_on_fail)
        self.n_el = len(COUPLED_ZS)
        self.n_mol = len(MOLECULE_SPECS)
        self.rel_abund = np.array([abund.ratio_to_h[z] for z in COUPLED_ZS], dtype=np.float64)
        self.coupled_to_h = float(np.sum(self.rel_abund))
        self.trace_rel_abund = np.array([abund.ratio_to_h[z] for z in _TRACE_ZS], dtype=np.float64)
        self.all_to_h = float(np.sum(abund.ratio_to_h[1:93]))
        # Normalized element fractions across all 92 elements (sum(el_frac) + sum(trace_frac) = 1)
        self.el_frac = self.rel_abund / self.all_to_h
        self.trace_frac = self.trace_rel_abund / self.all_to_h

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
        self._trace_frac_c = np.ascontiguousarray(self.trace_frac, dtype=np.float64)
        self._ratio_to_h_c = np.ascontiguousarray(abund.ratio_to_h[:93], dtype=np.float64)

    def __setstate__(self, state):
        self.__dict__.update(state)
        ensure_statmech_loaded()
        if hasattr(self, "_const_cache") and self._const_cache is not None:
            self._const_cache.clear()

    def _fresh_initial_guess(
        self, T: float, P_gas: float, saha1_vec: np.ndarray, ln_kp: np.ndarray
    ) -> np.ndarray:
        """Construct a cold-safe initial guess in log partial-pressure space."""
        n_unknown = self.n_el + 2
        x = np.empty(n_unknown, dtype=np.float64)
        ln_p_nuc0 = math.log(P_gas)
        zero_el = self.el_frac <= 0.0
        x[:self.n_el] = np.where(zero_el, -600.0, ln_p_nuc0 + np.log(np.maximum(self.el_frac, 1e-30)))
        idx_H = Z_TO_COUPLED_IDX[1]
        idx_C = Z_TO_COUPLED_IDX[6]
        idx_O = Z_TO_COUPLED_IDX[8]
        idx_Ti = Z_TO_COUPLED_IDX[22]

        # Shift atomic guesses down when H2, CO, or TiO are strongly bound
        if ln_kp[_IDX_H2] < 0.0:
            shift_h = min(0.0, 0.5 * (ln_kp[_IDX_H2] - ln_p_nuc0))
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

        pe_est = max(P_gas * 1e-7, math.sqrt(max(P_gas * saha1_vec[idx_H], 1e-40)))
        x[self.n_el] = math.log(min(pe_est, 0.5 * P_gas))
        x[self.n_el + 1] = ln_p_nuc0
        return x

    def _build_constants(
        self, T: float
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute atomic partition functions, Saha ratios, neg-ion ratios, and molecular Kp(T)."""
        T = max(float(T), 50.0)
        kT = K_BOLTZ * T
        inv_kT_ev = EV_TO_ERG / kT
        ensure_statmech_loaded()
        u_pos = (math.log(T) - _SM_LNT0) * _SM_INV_DLNT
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
        U3 = np.ascontiguousarray(w0 * _SM_U_ATOM[it0, :, 3] + wt * _SM_U_ATOM[it1, :, 3], dtype=np.float64)
        ln_kp, e_int_kT = compute_mol_ln_kp_and_energies(T)

        ln_saha_base = math.log(self._saha_c) + 2.5 * math.log(T)
        saha1_vec = np.empty(self.n_el, dtype=np.float64)
        saha2_vec = np.empty(self.n_el, dtype=np.float64)
        saha3_vec = np.empty(self.n_el, dtype=np.float64)
        for idx, z in enumerate(COUPLED_ZS):
            arg1 = ln_saha_base + math.log(U1[z] / U0[z]) - IP1_EV[z] * inv_kT_ev
            saha1_vec[idx] = math.exp(max(min(arg1, 200.0), -600.0))
            if z <= 1:
                saha2_vec[idx] = 0.0
                saha3_vec[idx] = 0.0
            elif z == 2:
                arg2 = ln_saha_base + math.log(U2[z] / U1[z]) - IP2_EV[z] * inv_kT_ev
                saha2_vec[idx] = math.exp(max(min(arg2, 200.0), -600.0))
                saha3_vec[idx] = 0.0
            else:
                arg2 = ln_saha_base + math.log(U2[z] / U1[z]) - IP2_EV[z] * inv_kT_ev
                saha2_vec[idx] = math.exp(max(min(arg2, 200.0), -600.0))
                arg3 = ln_saha_base + math.log(U3[z] / U2[z]) - IP3_EV[z] * inv_kT_ev
                saha3_vec[idx] = math.exp(max(min(arg3, 200.0), -600.0))

        neg_k_inv = np.zeros(self.n_el, dtype=np.float64)
        for c_idx, ea_ev, g_neg in self.neg_indices:
            z = COUPLED_ZS[c_idx]
            ln_kneg = ln_saha_base + math.log(U0[z] / g_neg) - ea_ev * inv_kT_ev
            neg_k_inv[c_idx] = math.exp(max(min(-ln_kneg, 200.0), -600.0))

        saha1_tr = np.empty(_N_TRACE, dtype=np.float64)
        saha2_tr = np.empty(_N_TRACE, dtype=np.float64)
        saha3_tr = np.empty(_N_TRACE, dtype=np.float64)
        for itr, z in enumerate(_TRACE_ZS):
            arg1_t = ln_saha_base + math.log(U1[z] / U0[z]) - IP1_EV[z] * inv_kT_ev
            saha1_tr[itr] = math.exp(max(min(arg1_t, 200.0), -600.0))
            arg2_t = ln_saha_base + math.log(U2[z] / U1[z]) - IP2_EV[z] * inv_kT_ev
            saha2_tr[itr] = math.exp(max(min(arg2_t, 200.0), -600.0))
            arg3_t = ln_saha_base + math.log(U3[z] / U2[z]) - IP3_EV[z] * inv_kT_ev
            saha3_tr[itr] = math.exp(max(min(arg3_t, 200.0), -600.0))

        return U0, U1, U2, U3, ln_kp, e_int_kT, saha1_vec, saha2_vec, saha3_vec, neg_k_inv, saha1_tr, saha2_tr, saha3_tr

    def _run_newton_at(
        self,
        P_gas: float,
        x_start: np.ndarray,
        saha1_vec: np.ndarray,
        saha2_vec: np.ndarray,
        saha3_vec: np.ndarray,
        neg_k_inv: np.ndarray,
        saha1_tr: np.ndarray,
        saha2_tr: np.ndarray,
        saha3_tr: np.ndarray,
        ln_kp: np.ndarray,
    ):
        """Execute damped log-space Newton-Raphson at fixed (T, P_gas)."""
        n_unknown = self.n_el + 2
        idx_H = Z_TO_COUPLED_IDX[1]
        zero_el = self.el_frac <= 0.0
        has_zero = bool(np.any(zero_el))
        mol_zero = (self.stoich_mat @ zero_el.astype(np.int32)) > 0 if has_zero else None

        def evaluate_state(xv: np.ndarray):
            ln_p0 = np.clip(xv[:self.n_el], -600.0, 100.0)
            ln_pe = float(np.clip(xv[self.n_el], -600.0, 100.0))
            ln_pnuc = float(np.clip(xv[self.n_el + 1], -600.0, 100.0))

            p0 = np.exp(ln_p0)
            pe = math.exp(ln_pe)
            pnuc = math.exp(ln_pnuc)

            p1 = p0 * (saha1_vec / pe)
            p2 = p1 * (saha2_vec / pe)
            p3 = p2 * (saha3_vec / pe)
            pneg = p0 * (pe * neg_k_inv)
            if has_zero:
                p0 = np.where(zero_el, 0.0, p0)
                p1 = np.where(zero_el, 0.0, p1)
                p2 = np.where(zero_el, 0.0, p2)
                p3 = np.where(zero_el, 0.0, p3)
                pneg = np.where(zero_el, 0.0, pneg)

            ln_pm = self.stoich_mat @ ln_p0 - ln_kp
            if self.is_cation[_IDX_H2P]:
                ln_p1_H = ln_p0[idx_H] + math.log(max(saha1_vec[idx_H], 1e-300)) - ln_pe
                ln_pm[_IDX_H2P] = ln_p0[idx_H] + ln_p1_H - ln_kp[_IDX_H2P]
            ln_pm = np.clip(ln_pm, -700.0, 250.0)
            pm = np.exp(ln_pm)
            if mol_zero is not None:
                pm = np.where(mol_zero, 0.0, pm)

            el_sum = np.maximum(p0 + p1 + p2 + p3 + pneg + (self.stoich_mat.T @ pm), 1e-300)
            targets = np.maximum(pnuc * self.el_frac, 1e-300)

            res = np.empty(n_unknown, dtype=np.float64)
            res[:self.n_el] = np.log(el_sum) - np.log(targets)
            if has_zero:
                el_sum = np.where(zero_el, 1.0, el_sum)
                res[:self.n_el] = np.where(zero_el, 0.0, res[:self.n_el])

            pnuc_tr = pnuc * self.trace_frac
            r1_tr = saha1_tr / pe
            r2_tr = saha2_tr / pe
            r3_tr = saha3_tr / pe
            n1_tr = r1_tr
            n2_tr = n1_tr * r2_tr
            n3_tr = n2_tr * r3_tr
            denom_tr = 1.0 + n1_tr + n2_tr + n3_tr
            f1_tr = n1_tr / denom_tr
            f2_tr = n2_tr / denom_tr
            f3_tr = n3_tr / denom_tr
            q_bar_tr = f1_tr + 2.0 * f2_tr + 3.0 * f3_tr
            trace_ptot = float(np.sum(pnuc_tr))
            trace_pos_q = float(np.sum(pnuc_tr * q_bar_tr))
            trace_dpos_dlnpe = float(-np.sum(pnuc_tr * (f1_tr + 4.0 * f2_tr + 9.0 * f3_tr - q_bar_tr * q_bar_tr)))

            pos_q = max(float(np.sum(p1) + 2.0 * np.sum(p2) + 3.0 * np.sum(p3) + pm[_IDX_H2P] + trace_pos_q), 1e-300)
            neg_q = max(pe + float(np.sum(pneg)), 1e-300)
            res[self.n_el] = math.log(pos_q) - math.log(neg_q)

            ptot_calc = max(
                pe + float(np.sum(p0) + np.sum(p1) + np.sum(p2) + np.sum(p3) + np.sum(pneg) + np.sum(pm) + trace_ptot),
                1e-300,
            )
            res[self.n_el + 1] = math.log(ptot_calc) - math.log(P_gas)

            return res, p0, p1, p2, p3, pneg, pm, pe, pnuc, ptot_calc, el_sum, pos_q, neg_q, trace_ptot, trace_pos_q, trace_dpos_dlnpe

        xv = x_start.copy()
        max_err_out = 1.0e30
        for _it in range(100):
            res, p0, p1, p2, p3, pneg, pm, pe, pnuc, ptot_calc, el_sum, pos_q, neg_q, trace_ptot, trace_pos_q, trace_dpos_dlnpe = evaluate_state(xv)
            max_err_out = float(np.max(np.abs(res)))
            if max_err_out < 1e-11:
                break

            J = np.zeros((n_unknown, n_unknown), dtype=np.float64)

            atom_d = p0 + p1 + p2 + p3 + pneg
            mol_jac = (self.stoich_mat.T * pm[None, :]) @ self.stoich_mat
            J[:self.n_el, :self.n_el] = mol_jac
            J[np.arange(self.n_el), np.arange(self.n_el)] += atom_d

            d_el_dlnpe = -p1 - 2.0 * p2 - 3.0 * p3 + pneg
            d_el_dlnpe[idx_H] -= 2.0 * pm[_IDX_H2P]
            J[:self.n_el, self.n_el] = d_el_dlnpe

            inv_el = 1.0 / el_sum
            J[:self.n_el, :self.n_el + 1] *= inv_el[:, None]
            J[:self.n_el, self.n_el + 1] = -1.0

            dpos_dlnp0 = p1 + 2.0 * p2 + 3.0 * p3
            dpos_dlnp0[idx_H] += 2.0 * pm[_IDX_H2P]
            J[self.n_el, :self.n_el] = dpos_dlnp0 / pos_q - pneg / neg_q
            J[self.n_el, self.n_el] = (
                (-float(np.sum(p1)) - 4.0 * float(np.sum(p2)) - 9.0 * float(np.sum(p3)) - pm[_IDX_H2P] + trace_dpos_dlnpe) / pos_q
                - (pe + float(np.sum(pneg))) / neg_q
            )
            J[self.n_el, self.n_el + 1] = trace_pos_q / pos_q

            d_ptot_dlnp0 = p0 + p1 + p2 + p3 + pneg + (self.stoich_mat.T @ pm)
            J[self.n_el + 1, :self.n_el] = d_ptot_dlnp0 / ptot_calc
            J[self.n_el + 1, self.n_el] = (
                pe - float(np.sum(p1)) - 2.0 * float(np.sum(p2)) - 3.0 * float(np.sum(p3)) + float(np.sum(pneg)) - pm[_IDX_H2P]
            ) / ptot_calc
            J[self.n_el + 1, self.n_el + 1] = trace_ptot / ptot_calc

            if has_zero:
                for zi in np.flatnonzero(zero_el):
                    J[zi, :] = 0.0
                    J[:, zi] = 0.0
                    J[zi, zi] = 1.0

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
            best_norm = float("inf")
            best_x = None
            for _ls in range(12):
                x_try = np.clip(xv + alpha * dx, -600.0, 100.0)
                res_try = evaluate_state(x_try)[0]
                n_try = float(np.linalg.norm(res_try))
                if math.isfinite(n_try) and n_try < best_norm:
                    best_norm = n_try
                    best_x = x_try
                if n_try < norm0 * (1.0 - 1e-4 * alpha) or float(np.max(np.abs(res_try))) < 1e-11:
                    xv = x_try
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                if best_x is not None and best_norm <= 2.0 * norm0:
                    xv = best_x
                else:
                    break

        res, p0, p1, p2, p3, pneg, pm, pe, pnuc, _, _, _, _, _, _, _ = evaluate_state(xv)
        res_max = float(np.max(np.abs(res)))
        if not math.isfinite(res_max):
            res_max = math.inf
        return xv, res_max, p0, p1, p2, p3, pneg, pm

    def _solve_equilibrium_core(
        self, T: float, P_gas: float, x_init: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """Solve coupled element-conservation + charge-neutrality + P_gas system."""
        ensure_statmech_loaded()
        T = max(float(T), 200.0)
        P_gas = max(float(P_gas), 1e-12)

        U0, U1, U2, U3, ln_kp, e_int_kT, saha1_vec, saha2_vec, saha3_vec, neg_k_inv, saha1_tr, saha2_tr, saha3_tr = self._build_constants(T)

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

        x, max_err, p0, p1, p2, p3, pneg, pm = self._run_newton_at(
            P_gas, x0, saha1_vec, saha2_vec, saha3_vec, neg_k_inv, saha1_tr, saha2_tr, saha3_tr, ln_kp
        )

        if ((not math.isfinite(max_err)) or max_err > 1e-8) and used_warm:
            x_fresh = self._fresh_initial_guess(T, P_gas, saha1_vec, ln_kp)
            x2, max_err2, p0_2, p1_2, p2_2, p3_2, pneg_2, pm_2 = self._run_newton_at(
                P_gas, x_fresh, saha1_vec, saha2_vec, saha3_vec, neg_k_inv, saha1_tr, saha2_tr, saha3_tr, ln_kp
            )
            if math.isfinite(max_err2) and ((not math.isfinite(max_err)) or max_err2 < max_err):
                x, max_err, p0, p1, p2, p3, pneg, pm = x2, max_err2, p0_2, p1_2, p2_2, p3_2, pneg_2, pm_2

        # Guaranteed global convergence via uniform 1/T continuation homotopy from 3200 K down to T
        if ((not math.isfinite(max_err)) or max_err > 1e-8) and T < 3200.0:
            T_eff_lo = max(T, 200.0)
            invT_hi = 1.0 / 3200.0
            invT_lo = 1.0 / T_eff_lo
            n_steps = max(4, int(math.ceil((invT_lo - invT_hi) / 5.0e-5)) + 1)
            invTs = np.linspace(invT_hi, invT_lo, n_steps)
            x_cur = None
            err_s = math.inf
            for i_s, invT_s in enumerate(invTs):
                T_s = float(1.0 / invT_s)
                _, _, _, _, lkp_s, _, s1_s, s2_s, s3_s, neg_s, s1_tr_s, s2_tr_s, s3_tr_s = self._build_constants(T_s)
                if i_s == 0:
                    x_cur = self._fresh_initial_guess(T_s, P_gas, s1_s, lkp_s)
                x_cur, err_s, p0_s, p1_s, p2_s, p3_s, pneg_s, pm_s = self._run_newton_at(
                    P_gas, x_cur, s1_s, s2_s, s3_s, neg_s, s1_tr_s, s2_tr_s, s3_tr_s, lkp_s  # type: ignore
                )
            if math.isfinite(err_s) and ((not math.isfinite(max_err)) or err_s < max_err):
                x, max_err, p0, p1, p2, p3, pneg, pm = x_cur, err_s, p0_s, p1_s, p2_s, p3_s, pneg_s, pm_s  # type: ignore

        if math.isfinite(max_err) and max_err < 1e-8:
            self._warm_x = x.copy()
            self._warm_T = T
            self._warm_P = P_gas
        return x, p0, p1, p2, p3, pneg, pm, U0, U1, U2, U3, e_int_kT, float(max_err)

    def _get_consts_cached(self, T: float):
        consts = self._const_cache.get(T)
        if consts is None:
            if len(self._const_cache) > 512:
                self._const_cache.clear()
            sm_lnt0, sm_inv_dlnt, sm_u_atom, _, sm_mol_ln_kp_red, sm_mol_eint, mol_d0_ev, ip1_ev, ip2_ev, ip3_ev = (
                _get_statmech_numba_args()
            )
            consts = _build_constants_numba(
                T, self._saha_c, sm_lnt0, sm_inv_dlnt, sm_u_atom, sm_mol_ln_kp_red, sm_mol_eint, mol_d0_ev, ip1_ev, ip2_ev, ip3_ev
            )
            self._const_cache[T] = consts
        return consts

    def solve(
        self,
        T: float,
        P_gas: float,
        with_thermo: bool = True,
        x_init: Optional[np.ndarray] = None,
        raise_on_fail: Optional[bool] = None,
        _warn: bool = True,
    ) -> EOSState:
        """Compute full EOS, ionization, molecular densities, and thermodynamics."""
        ensure_statmech_loaded()
        T = max(float(T), 200.0)
        P_gas = max(float(P_gas), 1e-12)
        should_raise = self.raise_on_fail if raise_on_fail is None else bool(raise_on_fail)
        if HAS_NUMBA:
            sm_args = _get_statmech_numba_args()
            U0, U1, U2, U3, ln_kp, e_int_kT, saha1_vec, saha2_vec, saha3_vec, neg_k_inv, saha1_tr, saha2_tr, saha3_tr = self._get_consts_cached(T)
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

            t_c, p_c, pe, n_e, rho, mu, pnuc, n_atom, n_h_minus, pm, p_6, u_spec, h_spec, c_p, Q_thermo, nabla_ad, gamma_1, v_sound, x, worst_err, thermo_clamped = _solve_one_full_numba(
                T, P_gas, with_thermo, x0, used_warm, True,
                U0, U1, U2, U3, ln_kp, e_int_kT, saha1_vec, saha2_vec, saha3_vec, neg_k_inv, saha1_tr, saha2_tr, saha3_tr,
                self._el_frac_c, self._trace_frac_c, self._ratio_to_h_c,
                self.all_to_h, self.abund.mu_h, self.abund.mu_nuc, self._saha_c,
                *sm_args,
            )
            converged = bool(
                math.isfinite(worst_err)
                and worst_err <= EOS_CONVERGENCE_TOL
                and (not thermo_clamped)
            )
            if math.isfinite(worst_err) and worst_err < 1.0e-8 and (not thermo_clamped):
                self._warm_x = x.copy()
                self._warm_T = t_c
                self._warm_P = p_c
            kT = K_BOLTZ * t_c
            n_mol = {spec.name: float(pm[i] / kT) for i, spec in enumerate(MOLECULE_SPECS)}
            state = EOSState(
                T=t_c, P_gas=p_c, P_e=pe, n_e=n_e, rho=rho, mu=mu, P_nuc=pnuc,
                n_atom=n_atom, n_h_minus=n_h_minus, n_mol=n_mol,
                P_6=p_6, u_spec=u_spec, h_spec=h_spec, c_p=c_p,
                Q_thermo=Q_thermo, nabla_ad=nabla_ad, gamma_1=gamma_1, v_sound=v_sound,
                _x_vec=x,
                max_err=float(worst_err),
                converged=converged,
                thermo_clamped=bool(thermo_clamped),
            )
            if not converged:
                msg = (
                    f"[EOS] solve failed at T={t_c:.2f} K, P_gas={p_c:.3e} dyn/cm^2 "
                    f"(max_err={worst_err:.3e}, thermo_clamped={bool(thermo_clamped)})"
                )
                if should_raise:
                    raise RuntimeError(msg)
                if _warn:
                    warnings.warn(msg, RuntimeWarning, stacklevel=2)
            return state

        kT = K_BOLTZ * T
        inv_kT_ev = EV_TO_ERG / kT

        x, p0, p1, p2, p3, pneg, pm, U0, U1, U2, U3, e_int_kT, base_err = self._solve_equilibrium_core(T, P_gas, x_init)
        pe = math.exp(float(np.clip(x[self.n_el], -600.0, 60.0)))
        pnuc = math.exp(float(np.clip(x[self.n_el + 1], -600.0, 60.0)))

        n_atom = np.zeros((93, 4), dtype=np.float64)
        for idx, z in enumerate(COUPLED_ZS):
            n_atom[z, 0] = p0[idx] / kT
            n_atom[z, 1] = p1[idx] / kT
            n_atom[z, 2] = p2[idx] / kT
            n_atom[z, 3] = p3[idx] / kT

        # Total nuclei density [cm^-3] across all 92 elements
        n_all_tot = pnuc / kT
        n_h_tot = n_all_tot / self.all_to_h

        # Remaining trace elements via Saha using converged P_e
        ln_saha_base = math.log(self._saha_c) + 2.5 * math.log(T)
        ln_pe = math.log(max(pe, 1e-300))
        for z in range(1, 93):
            if z in Z_TO_COUPLED_IDX:
                continue
            ntot_z = n_h_tot * self.abund.ratio_to_h[z]
            if ntot_z <= 0.0:
                continue
            r1 = math.exp(max(min(ln_saha_base + math.log(U1[z] / U0[z]) - IP1_EV[z] * inv_kT_ev - ln_pe, 200.0), -600.0))
            r2 = 0.0 if z == 1 else math.exp(max(min(ln_saha_base + math.log(U2[z] / U1[z]) - IP2_EV[z] * inv_kT_ev - ln_pe, 200.0), -600.0))
            r3 = 0.0 if z <= 2 else math.exp(max(min(ln_saha_base + math.log(U3[z] / U2[z]) - IP3_EV[z] * inv_kT_ev - ln_pe, 200.0), -600.0))
            denom = 1.0 + r1 + r1 * r2 + r1 * r2 * r3
            n_atom[z, 0] = ntot_z / denom
            n_atom[z, 1] = n_atom[z, 0] * r1
            n_atom[z, 2] = n_atom[z, 1] * r2
            n_atom[z, 3] = n_atom[z, 2] * r3

        rho = n_h_tot * self.abund.mu_h * M_U
        mu = rho * kT / (P_gas * M_U)
        n_e = pe / kT
        n_h_minus = pneg[Z_TO_COUPLED_IDX[1]] / kT

        n_mol = {spec.name: float(pm[i] / kT) for i, spec in enumerate(MOLECULE_SPECS)}
        p_H = p0[Z_TO_COUPLED_IDX[1]]
        p_He = p0[Z_TO_COUPLED_IDX[2]]
        p_H2 = pm[_IDX_H2]
        p_6 = p_H + 0.42 * p_He + 0.85 * p_H2

        u_spec, h_spec = self._compute_energy_enthalpy(T, P_gas, rho, n_atom, pm, e_int_kT, pneg=pneg)

        worst_err = base_err if math.isfinite(base_err) else math.inf
        if (
            (not math.isfinite(pe))
            or (not math.isfinite(pnuc))
            or (not math.isfinite(rho))
            or rho <= 0.0
            or (not math.isfinite(u_spec))
            or (not math.isfinite(h_spec))
        ):
            worst_err = math.inf
        thermo_clamped = False

        if with_thermo:
            c_p, Q_thermo, nabla_ad, gamma_1, v_sound, worst_fd_err, thermo_clamped = self._compute_thermo_derivatives(
                T, P_gas, rho, h_spec, x
            )
            worst_err = _combine_err(worst_err, worst_fd_err)
        else:
            c_p = 2.5 * K_BOLTZ / (mu * M_U)
            Q_thermo = 1.0
            nabla_ad = 0.4
            gamma_1 = 5.0 / 3.0
            v_sound = math.sqrt(gamma_1 * P_gas / rho) if (math.isfinite(rho) and rho > 0.0) else 0.0

        converged = bool(
            math.isfinite(worst_err)
            and worst_err <= EOS_CONVERGENCE_TOL
            and (not thermo_clamped)
        )
        if (not converged) and self._warm_T == T and self._warm_P == P_gas:
            self._warm_x = None
            self._warm_T = None
            self._warm_P = None

        state = EOSState(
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
            P_6=p_6,
            u_spec=u_spec,
            h_spec=h_spec,
            c_p=c_p,
            Q_thermo=Q_thermo,
            nabla_ad=nabla_ad,
            gamma_1=gamma_1,
            v_sound=v_sound,
            _x_vec=x,
            max_err=float(worst_err),
            converged=converged,
            thermo_clamped=bool(thermo_clamped),
        )
        if not converged:
            msg = (
                f"[EOS] solve failed at T={T:.2f} K, P_gas={P_gas:.3e} dyn/cm^2 "
                f"(max_err={worst_err:.3e}, thermo_clamped={bool(thermo_clamped)})"
            )
            if should_raise:
                raise RuntimeError(msg)
            if _warn:
                warnings.warn(msg, RuntimeWarning, stacklevel=2)
        return state

    def solve_batch(
        self,
        T_arr: np.ndarray,
        P_arr: np.ndarray,
        with_thermo: bool = True,
        x_inits: Optional[List[Optional[np.ndarray]]] = None,
        raise_on_fail: Optional[bool] = None,
    ) -> List[EOSState]:
        """Solve EOS in parallel across an array of (T, P_gas) points."""
        T_c = np.ascontiguousarray(T_arr, dtype=np.float64)
        P_c = np.ascontiguousarray(P_arr, dtype=np.float64)
        Nd = len(T_c)
        should_raise = self.raise_on_fail if raise_on_fail is None else bool(raise_on_fail)
        if not HAS_NUMBA:
            saved_warm = (self._warm_x, self._warm_T, self._warm_P)
            self._warm_x = None
            self._warm_T = None
            self._warm_P = None
            states: List[EOSState] = []
            try:
                for k in range(Nd):
                    xi = x_inits[k] if x_inits is not None else None
                    states.append(
                        self.solve(
                            float(T_c[k]),
                            float(P_c[k]),
                            with_thermo=with_thermo,
                            x_init=xi,
                            raise_on_fail=False,
                            _warn=False,
                        )
                    )
            finally:
                self._warm_x, self._warm_T, self._warm_P = saved_warm
        else:
            sm_args = _get_statmech_numba_args()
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
                self._el_frac_c, self._trace_frac_c, self._ratio_to_h_c,
                self.all_to_h, self.abund.mu_h, self.abund.mu_nuc, self._saha_c,
                *sm_args,
            )
            T_o, P_o, pe_o, ne_o, rho_o, mu_o, pnuc_o, n_atom_o, nhm_o, pm_o, p6_o, u_o, h_o, cp_o, q_o, nad_o, g1_o, vs_o, x_o, err_o, cl_o = res
            states = []
            mol_names = [spec.name for spec in MOLECULE_SPECS]
            for k in range(Nd):
                kT = K_BOLTZ * float(T_o[k])
                pm_k = pm_o[k]
                n_mol = {mol_names[i]: float(pm_k[i] / kT) for i in range(_N_MOL)}
                err_k = float(err_o[k])
                cl_k = bool(cl_o[k])
                conv_k = bool(math.isfinite(err_k) and err_k <= EOS_CONVERGENCE_TOL and (not cl_k))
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
                        P_6=float(p6_o[k]),
                        u_spec=float(u_o[k]),
                        h_spec=float(h_o[k]),
                        c_p=float(cp_o[k]),
                        Q_thermo=float(q_o[k]),
                        nabla_ad=float(nad_o[k]),
                        gamma_1=float(g1_o[k]),
                        v_sound=float(vs_o[k]),
                        _x_vec=x_o[k],
                        max_err=err_k,
                        converged=conv_k,
                        thermo_clamped=cl_k,
                    )
                )

        failed = [(k, st) for k, st in enumerate(states) if (not st.converged) or st.thermo_clamped]
        if failed:
            k0, st0 = failed[0]
            n_clamped = sum(1 for _, st in failed if st.thermo_clamped)
            worst_batch_err = 0.0
            for _, st in failed:
                if not math.isfinite(st.max_err):
                    worst_batch_err = math.inf
                    break
                if st.max_err > worst_batch_err:
                    worst_batch_err = st.max_err
            msg = (
                f"[EOS] solve_batch failed in {len(failed)}/{Nd} layer(s) "
                f"(first at k={k0}, T={st0.T:.2f} K, P_gas={st0.P_gas:.3e} dyn/cm^2, "
                f"max_err={worst_batch_err:.3e}, clamped={n_clamped})"
            )
            if should_raise:
                raise RuntimeError(msg)
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
        return states

    def _compute_energy_enthalpy(
        self,
        T: float,
        P_gas: float,
        rho: float,
        n_atom: np.ndarray,
        pm: np.ndarray,
        e_int_kT: np.ndarray,
        pneg: Optional[np.ndarray] = None,
    ) -> Tuple[float, float]:
        """Specific internal energy u [erg/g] and enthalpy h [erg/g] including dissociation & ionization."""
        ensure_statmech_loaded()
        kT = K_BOLTZ * T
        u_pos = (math.log(max(float(T), 50.0)) - _SM_LNT0) * _SM_INV_DLNT
        if u_pos <= 0.0:
            it0, it1, wt = 0, 0, 0.0
        elif u_pos >= _SM_NT - 1:
            it0, it1, wt = _SM_NT - 1, _SM_NT - 1, 0.0
        else:
            it0 = int(u_pos)
            it1 = it0 + 1
            wt = u_pos - float(it0)
        dlnU_T = (1.0 - wt) * _SM_DLNU_DLNT[it0] + wt * _SM_DLNU_DLNT[it1]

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

        # Ionization + atomic internal excitation energy (0, +1, +2, +3)
        for z in range(1, 93):
            if n_atom[z, 0] > 0.0:
                e_vol += n_atom[z, 0] * kT * float(dlnU_T[z, 0])
            if n_atom[z, 1] > 0.0:
                e_vol += n_atom[z, 1] * (IP1_EV[z] * EV_TO_ERG + kT * float(dlnU_T[z, 1]))
            if n_atom[z, 2] > 0.0:
                e_vol += n_atom[z, 2] * ((IP1_EV[z] + IP2_EV[z]) * EV_TO_ERG + kT * float(dlnU_T[z, 2]))
            if n_atom[z, 3] > 0.0:
                e_vol += n_atom[z, 3] * ((IP1_EV[z] + IP2_EV[z] + IP3_EV[z]) * EV_TO_ERG + kT * float(dlnU_T[z, 3]))

        # Negative ion electron-affinity binding energy
        if pneg is not None:
            for ni in range(len(_NEG_EL_IDX)):
                c_idx = int(_NEG_EL_IDX[ni])
                n_ng = float(pneg[c_idx]) / kT
                if n_ng > 0.0:
                    e_vol -= n_ng * float(_NEG_EA_EV[ni]) * EV_TO_ERG

        u_spec = e_vol / rho
        h_spec = u_spec + P_gas / rho
        return u_spec, h_spec

    def _rho_and_h_at(self, T: float, P_gas: float, x_init: np.ndarray) -> Tuple[float, float, float]:
        T_c = max(float(T), 200.0)
        P_c = max(float(P_gas), 1e-12)
        kT = K_BOLTZ * T_c
        inv_kT_ev = EV_TO_ERG / kT
        x, p0, p1, p2, p3, pneg, pm, U0, U1, U2, U3, e_int_kT, err = self._solve_equilibrium_core(T_c, P_c, x_init)
        pe = math.exp(float(np.clip(x[self.n_el], -600.0, 60.0)))
        pnuc = math.exp(float(np.clip(x[self.n_el + 1], -600.0, 60.0)))
        n_h_tot = (pnuc / kT) / self.all_to_h

        n_atom = np.zeros((93, 4), dtype=np.float64)
        for idx, z in enumerate(COUPLED_ZS):
            n_atom[z, 0] = p0[idx] / kT
            n_atom[z, 1] = p1[idx] / kT
            n_atom[z, 2] = p2[idx] / kT
            n_atom[z, 3] = p3[idx] / kT

        ln_saha_base = math.log(self._saha_c) + 2.5 * math.log(T_c)
        ln_pe = math.log(max(pe, 1e-300))
        for z in _TRACE_ZS:
            ntot_z = n_h_tot * self.abund.ratio_to_h[z]
            if ntot_z <= 0.0:
                continue
            r1 = math.exp(max(min(ln_saha_base + math.log(U1[z] / U0[z]) - IP1_EV[z] * inv_kT_ev - ln_pe, 200.0), -600.0))
            r2 = math.exp(max(min(ln_saha_base + math.log(U2[z] / U1[z]) - IP2_EV[z] * inv_kT_ev - ln_pe, 200.0), -600.0))
            r3 = 0.0 if z <= 2 else math.exp(max(min(ln_saha_base + math.log(U3[z] / U2[z]) - IP3_EV[z] * inv_kT_ev - ln_pe, 200.0), -600.0))
            denom = 1.0 + r1 + r1 * r2 + r1 * r2 * r3
            n_atom[z, 0] = ntot_z / denom
            n_atom[z, 1] = n_atom[z, 0] * r1
            n_atom[z, 2] = n_atom[z, 1] * r2
            n_atom[z, 3] = n_atom[z, 2] * r3

        rho = n_h_tot * self.abund.mu_h * M_U
        _, h_spec = self._compute_energy_enthalpy(T_c, P_c, rho, n_atom, pm, e_int_kT, pneg=pneg)
        return rho, h_spec, err

    def _compute_thermo_derivatives(
        self, T: float, P_gas: float, rho: float, h_spec: float, x_base: np.ndarray
    ) -> Tuple[float, float, float, float, float, float, bool]:
        """Centered (or one-sided at domain floors) finite differences for Cp, Q, nabla_ad, Gamma_1, v_sound."""
        d_ln = 5.0e-3
        worst_fd_err = 0.0
        thermo_clamped = False
        saved_warm = (self._warm_x, self._warm_T, self._warm_P)
        try:
            Tp = T * math.exp(d_ln)
            rho_Tp, h_Tp, err_Tp = self._rho_and_h_at(Tp, P_gas, x_base)
            worst_fd_err = _combine_err(worst_fd_err, err_Tp)
            Tm_raw = T * math.exp(-d_ln)
            if Tm_raw >= 200.0:
                Tm = Tm_raw
                rho_Tm, h_Tm, err_Tm = self._rho_and_h_at(Tm, P_gas, x_base)
                worst_fd_err = _combine_err(worst_fd_err, err_Tm)
            else:
                Tm = T
                rho_Tm, h_Tm, err_Tm = self._rho_and_h_at(T, P_gas, x_base)
                worst_fd_err = _combine_err(worst_fd_err, err_Tm)

            Pp = P_gas * math.exp(d_ln)
            rho_Pp, _, err_Pp = self._rho_and_h_at(T, Pp, x_base)
            worst_fd_err = _combine_err(worst_fd_err, err_Pp)
            Pm_raw = P_gas * math.exp(-d_ln)
            if Pm_raw >= 1.0e-12:
                Pm = Pm_raw
                rho_Pm, _, err_Pm = self._rho_and_h_at(T, Pm, x_base)
                worst_fd_err = _combine_err(worst_fd_err, err_Pm)
            else:
                Pm = P_gas
                rho_Pm = rho
        finally:
            self._warm_x, self._warm_T, self._warm_P = saved_warm

        dln_T_span = math.log(Tp / Tm)
        dln_P_span = math.log(Pp / Pm)
        cp_floor = 1.5 * K_BOLTZ / (self.abund.mu_nuc * M_U)
        c_p_raw = (h_Tp - h_Tm) / (Tp - Tm)
        if (not math.isfinite(c_p_raw)) or c_p_raw < cp_floor:
            thermo_clamped = True
            c_p = cp_floor
        else:
            c_p = c_p_raw

        Q_raw = -(math.log(rho_Tp) - math.log(rho_Tm)) / dln_T_span if (rho_Tp > 0.0 and rho_Tm > 0.0) else math.nan
        if (not math.isfinite(Q_raw)) or Q_raw < 0.1:
            thermo_clamped = True
            Q_thermo = 0.1
        else:
            Q_thermo = Q_raw

        chi_p_raw = (math.log(rho_Pp) - math.log(rho_Pm)) / dln_P_span if (rho_Pp > 0.0 and rho_Pm > 0.0) else math.nan
        if (not math.isfinite(chi_p_raw)) or chi_p_raw < 0.2:
            thermo_clamped = True
            chi_p = 0.2
        else:
            chi_p = chi_p_raw

        nabla_ad_raw = (P_gas * Q_thermo) / (rho * T * c_p) if (rho > 0.0 and c_p > 0.0) else math.nan
        if (not math.isfinite(nabla_ad_raw)) or nabla_ad_raw < 0.02 or nabla_ad_raw > 0.45:
            thermo_clamped = True
            nabla_ad = 0.4 if (not math.isfinite(nabla_ad_raw)) else min(max(nabla_ad_raw, 0.02), 0.45)
        else:
            nabla_ad = nabla_ad_raw

        denom_g = chi_p - Q_thermo * nabla_ad
        if (not math.isfinite(denom_g)) or denom_g < 0.2:
            thermo_clamped = True
            denom_g = 0.2

        gamma_1_raw = 1.0 / denom_g
        if (not math.isfinite(gamma_1_raw)) or gamma_1_raw < 1.05 or gamma_1_raw > 1.75:
            thermo_clamped = True
            gamma_1 = (5.0 / 3.0) if (not math.isfinite(gamma_1_raw)) else min(max(gamma_1_raw, 1.05), 1.75)
        else:
            gamma_1 = gamma_1_raw
        v_sound = math.sqrt(gamma_1 * P_gas / rho) if (math.isfinite(rho) and rho > 0.0) else 0.0

        return c_p, Q_thermo, nabla_ad, gamma_1, v_sound, worst_fd_err, thermo_clamped
