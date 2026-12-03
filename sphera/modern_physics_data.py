"""Modern astrophysical data manager and pre-tabulated opacity/EOS builders.

Sources integrated (all MIT/public astronomical archives, cached locally under
``physics_data/`` on first use with zero network calls afterward):
  - NIST Atomic Partition Functions & Barklem & Collet (2016) molecular Kp / U
    with Visser+ (2019) / Aquilina+ (2024) C2 D0 correction.
  - ExoMol polyatomic partition functions (12C3 AtLast + Korg polyatomics) and
    NIST CCCBDB / ATcT 0 K atomization energies.
  - Stehle & Hutcheon (1999) Model Microfield Method (MMM) hydrogen Stark+Doppler
    line tables (Lyman, Balmer, Paschen).
  - Nahar (2021) H I bound-free cross-sections (n = 1..40).
  - McLaughlin et al. (2017) H- R-matrix bound-free cross-sections.
  - NORAD (Fe I, C I, Si I) + NIST-shifted TOPbase (Na I, Mg I, Al I, S I, Ca I)
    autoionizing metal photoionization cross-sections.
  - Verner et al. (1996, phfit2) + low-lying excited edges for He I, N I, O I,
    K I, Ni I, Ca II, Fe II.
  - van Hoof et al. (2014) exact non-relativistic free-free Gaunt factors.
  - Stancil (1994) H2+ bound-free and free-free cross-sections.
  - HITRAN (Abel+ 2011, Gustafsson & Frommhold 2011) + Borysow (1997, 2002)
    collision-induced absorption (H2-H2, H2-He, H2-H, He-H).
"""

import hashlib
import math
import os
import re
from typing import Dict, List, Optional, Tuple
import numpy as np
import requests

from .constants import C2_CM_K, C_LIGHT, EV_TO_CM1, EV_TO_ERG, H_PLANCK, K_BOLTZ, M_U, PI, RYD_EV

try:
    import h5py
    HAS_H5PY = True
except ImportError:
    HAS_H5PY = False

DEFAULT_PHYSICS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "physics_data"))

_KORG_RAW = "https://raw.githubusercontent.com/ajwheeler/Korg.jl/main/"
_FAC_PHFIT2_URL = "https://raw.githubusercontent.com/flexible-atomic-code/fac/master/ionis/phfit2.f"
_EXOMOL_C3_PF_URL = "https://www.exomol.com/db/C3/12C3/AtLast/12C3__AtLast.pf"
_HITRAN_CIA_BASE = "https://hitran.org/data/CIA/main/"

_REQUIRED_FILES: Dict[str, str] = {
    "partition_funcs.h5": _KORG_RAW + "data/atomic_partition_funcs/partition_funcs.h5",
    "BarklemCollet2016-equilibrium_constants.dat": _KORG_RAW + "data/barklem_collet_2016/BarklemCollet2016-equilibrium_constants.dat",
    "BarklemCollet2016-molecular_partition.dat": _KORG_RAW + "data/barklem_collet_2016/BarklemCollet2016-molecular_partition.dat",
    "BarklemCollet2016-ionization_energies.dat": _KORG_RAW + "data/barklem_collet_2016/BarklemCollet2016-ionization_energies.dat",
    "polyatomic_partition_funcs.h5": _KORG_RAW + "data/polyatomic_partition_funcs/polyatomic_partition_funcs.h5",
    "atomization_energies.csv": _KORG_RAW + "data/polyatomic_partition_funcs/atomization_energies.csv",
    "McLaughlin2017Hminusbf.h5": _KORG_RAW + "data/McLaughlin2017Hminusbf.h5",
    "individual_H_cross-sections.h5": _KORG_RAW + "data/bf_cross-sections/individual_H_cross-sections.h5",
    "bf_cross-sections.h5": _KORG_RAW + "data/bf_cross-sections/bf_cross-sections.h5",
    "Stehle-Hutchson-hydrogen-profiles.h5": _KORG_RAW + "data/Stehle-Hutchson-hydrogen-profiles.h5",
    "vanHoof2014-nr-gauntff.dat": _KORG_RAW + "data/vanHoof2014-nr-gauntff.dat",
    "absorption_H2_CIA.jl": _KORG_RAW + "src/ContinuumAbsorption/absorption_H2_CIA.jl",
    "Stancil1994.jl": _KORG_RAW + "src/ContinuumAbsorption/Stancil1994.jl",
    "phfit2.f": _FAC_PHFIT2_URL,
    "12C3__AtLast.pf": _EXOMOL_C3_PF_URL,
    "H2-H2_2011.cia": _HITRAN_CIA_BASE + "H2-H2_2011.cia",
    "H2-H_2011.cia": _HITRAN_CIA_BASE + "H2-H_2011.cia",
    "He-H_2011.cia": _HITRAN_CIA_BASE + "He-H_2011.cia",
}

_SYMBOLS = [
    "", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U",
]

# ExoMol polyatomic mapping: mol_name -> (korg_h5_key, total_nuclear_spin_g)
# Nuclear spin degeneracies of most-abundant isotopes: H:2, C12:1, N14:3, O16:1,
# Na23:4, Si28:1, S32:1, K39:4, Ca40:1
_POLY_MAP: Dict[str, Tuple[str, float]] = {
    "H2O": ("HHO", 4.0),
    "CO2": ("COO", 1.0),
    "HCN": ("HCN", 6.0),
    "C2H2": ("HHCC", 4.0),
    "CH4": ("HHHHC", 16.0),
    "NH3": ("HHHN", 24.0),
    "H2S": ("HHS", 4.0),
    "SiO2": ("OOSi", 1.0),
    "CaOH": ("HOCa", 2.0),
    "NaOH": ("HONa", 8.0),
    "KOH": ("HOK", 8.0),
}

# NORAD / NIST-shifted TOPbase species in bf_cross-sections.h5 (channels 8..15)
TOPBASE_SPECS: Tuple[Tuple[int, str], ...] = (
    (6, "C I"),
    (11, "Na I"),
    (12, "Mg I"),
    (13, "Al I"),
    (14, "Si I"),
    (16, "S I"),
    (20, "Ca I"),
    (26, "Fe I"),
)

# Verner (1996) phfit2 + low-lying excited edge species (channels 16..22)
# Each entry: (Z, ion_stage, ne_elec, g_ground, ((edge_eV, exc_eV, g_exc, sig0_Mb, pwr), ...))
VERNER_SPECS = (
    (2, 0, 2, 1.0, ((4.769, 19.819, 3.0, 12.0, 2.5), (3.970, 20.616, 1.0, 16.0, 2.5))),  # He I
    (7, 0, 7, 4.0, ((12.150, 2.384, 10.0, 9.0, 2.5), (10.958, 3.576, 6.0, 8.0, 2.5))),   # N I
    (8, 0, 8, 9.0, ((11.651, 1.967, 5.0, 6.0, 2.5), (9.428, 4.190, 1.0, 6.0, 2.5))),     # O I
    (19, 0, 19, 2.0, ((2.731, 1.610, 6.0, 8.0, 2.5),)),                                   # K I
    (28, 0, 28, 21.0, ((7.214, 0.426, 15.0, 14.0, 2.5),)),                                # Ni I
    (20, 1, 19, 2.0, ((10.179, 1.693, 10.0, 6.0, 2.5),)),                                 # Ca II
    (26, 1, 25, 30.0, ((15.887, 0.300, 28.0, 7.0, 2.5), (15.140, 1.047, 24.0, 6.0, 2.5))), # Fe II
)

N_CONT_CHANNELS = 29
CONT_LOGT_GRID = np.linspace(2.3, 4.7, 33, dtype=np.float64)  # ~199.5 K .. 50,119 K (step 0.075 dex)

_ROMAN = ("I", "II", "III")
_STATMECH_CACHE = None
_SH_CACHE = None
_CONT_MASTER_CACHE = None
_CONT_GRID_CACHE: Dict[Tuple[int, float, float], Tuple[np.ndarray, np.ndarray]] = {}


def ensure_physics_files(data_dir: str = DEFAULT_PHYSICS_DIR) -> str:
    """Download any missing reference physics files atomically into ``data_dir``."""
    os.makedirs(data_dir, exist_ok=True)
    missing = [
        (fn, url)
        for fn, url in _REQUIRED_FILES.items()
        if not (os.path.exists(os.path.join(data_dir, fn)) and os.path.getsize(os.path.join(data_dir, fn)) > 0)
    ]
    if not missing:
        return data_dir

    sess = requests.Session()
    sess.headers["User-Agent"] = "Mozilla/5.0 (compatible; SPHERA/2.0)"
    for fn, url in missing:
        dest = os.path.join(data_dir, fn)
        part = dest + ".part"
        print(f"[Physics] Downloading {fn} -> {dest}")
        with sess.get(url, stream=True, timeout=180) as r:
            r.raise_for_status()
            with open(part, "wb") as fh:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        fh.write(chunk)
        os.replace(part, dest)
    return data_dir


def _interp_1d_clamped(x: float, x0: float, inv_dx: float, arr: np.ndarray) -> float:
    """Scalar linear interpolation on uniform grid with flat boundary clamping."""
    n = arr.shape[0]
    u = (x - x0) * inv_dx
    if u <= 0.0:
        return float(arr[0])
    if u >= n - 1:
        return float(arr[n - 1])
    i = int(u)
    w = u - i
    return float((1.0 - w) * arr[i] + w * arr[i + 1])


# ---------------------------------------------------------------------------
# 1. Statistical mechanics: NIST U_atom, Barklem & Collet (2016), ExoMol polyatomics
# ---------------------------------------------------------------------------
def _parse_bc_table(path: str, transform_fn=None) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    temps: Optional[np.ndarray] = None
    data: Dict[str, np.ndarray] = {}
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                if "T [K]" in s:
                    idx = s.find("T [K]") + 5
                    temps = np.array([float(tok) for tok in s[idx:].split()], dtype=np.float64)
                continue
            parts = s.split()
            name = parts[0]
            vals = np.array([float(x) for x in parts[1:]], dtype=np.float64)
            if transform_fn is not None:
                vals = transform_fn(vals)
            data[name] = vals
    assert temps is not None and len(data) > 0, f"Failed to parse BC table: {path}"
    return temps, data


def _mol_internal_rrho(spec, T: float) -> Tuple[float, float]:
    """Fallback RRHO + electronic partition function and E_int/kT for trace species."""
    invT = C2_CM_K / max(T, 50.0)
    q_el = spec.g_el
    e_el = 0.0
    for g_i, te_cm in spec.elec_states:
        arg = te_cm * invT
        if arg < 100.0:
            w = g_i * math.exp(-arg)
            q_el += w
            e_el += w * arg
    e_el /= q_el
    if len(spec.rot_consts_cm1) == 1:
        yr = max(invT * spec.rot_consts_cm1[0], 1e-12)
        q_rot = (1.0 / (spec.sigma_sym * yr)) * (1.0 + yr / 3.0 + yr * yr / 15.0)
        e_rot = 1.0
    else:
        A, B, C = spec.rot_consts_cm1
        q_rot = math.sqrt(PI) / spec.sigma_sym * (1.0 / max(invT, 1e-12)) ** 1.5 / math.sqrt(A * B * C)
        e_rot = 1.5
    q_vib = 1.0
    e_vib = 0.0
    for nu_cm, deg in spec.vib_freqs_cm1:
        x = nu_cm * invT
        if x < 100.0:
            ex = math.exp(-x)
            one_m = 1.0 - ex
            q_vib *= one_m ** (-deg)
            e_vib += deg * x * ex / max(one_m, 1e-30)
    return q_el * q_rot * q_vib, e_el + e_rot + e_vib


def _build_statmech_cache(cache_path: str, molecule_specs, atomic_weights: np.ndarray, data_dir: str) -> None:
    if not HAS_H5PY:
        raise ImportError("h5py is required to load modern atomic/molecular partition functions.")
    ensure_physics_files(data_dir)

    lnT_grid = np.linspace(math.log(50.0), math.log(100000.0), 301, dtype=np.float64)
    T_grid = np.exp(lnT_grid)
    lnT_min = float(lnT_grid[0])
    lnT_step = float(lnT_grid[1] - lnT_grid[0])

    # 1) Atomic partition functions (ln(T) knots in partition_funcs.h5)
    U_atom = np.ones((len(lnT_grid), 93, 3), dtype=np.float64)
    with h5py.File(os.path.join(data_dir, "partition_funcs.h5"), "r") as pf_h5:
        pf_lnT0 = float(pf_h5["logT_min"][()])
        pf_dlnT = float(pf_h5["logT_step"][()])
        pf_lnT1 = float(pf_h5["logT_max"][()])
        sample = pf_h5["Fe I"][()]
        pf_lnTs = np.linspace(pf_lnT0, pf_lnT1, len(sample), dtype=np.float64)
        for z in range(1, 93):
            sym = _SYMBOLS[z]
            for ion in range(3):
                key = f"{sym} {_ROMAN[ion]}"
                if key in pf_h5:
                    vals = np.asarray(pf_h5[key][()], dtype=np.float64)
                    U_atom[:, z, ion] = np.maximum(np.interp(lnT_grid, pf_lnTs, vals), 1.0)
                elif (z == 1 and ion == 1) or (z == 2 and ion == 2):
                    U_atom[:, z, ion] = 1.0
                elif (z == 1 and ion == 2) or (z == 2 and ion == 2):
                    U_atom[:, z, ion] = 1.0

    # 2) Ionization potentials from BarklemCollet2016-ionization_energies.dat
    ip1_ev = np.full(93, 15.0, dtype=np.float64)
    ip2_ev = np.full(93, 99.9, dtype=np.float64)
    with open(os.path.join(data_dir, "BarklemCollet2016-ionization_energies.dat"), "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            toks = s.split()
            z = int(toks[0])
            if 1 <= z <= 92:
                e1 = float(toks[2])
                e2 = float(toks[3])
                if e1 > 0.0:
                    ip1_ev[z] = e1
                if e2 > 0.0:
                    ip2_ev[z] = e2

    # 3) Barklem & Collet (2016) diatomic Kp (Pa -> +1.0 for dyn/cm^2) & Q_int
    temps_bc, bc_logKp = _parse_bc_table(
        os.path.join(data_dir, "BarklemCollet2016-equilibrium_constants.dat"),
        transform_fn=lambda x: x + 1.0,
    )
    temps_qbc, bc_Q = _parse_bc_table(os.path.join(data_dir, "BarklemCollet2016-molecular_partition.dat"))

    # Apply Visser+ (2019) / Aquilina+ (2024) C2 dissociation energy correction (6.371 -> 6.240 eV)
    k_ev_k = K_BOLTZ / EV_TO_ERG
    ln10 = math.log(10.0)
    if "C2" in bc_logKp:
        bc_logKp["C2"] = bc_logKp["C2"] + (math.log10(math.e) / (k_ev_k * temps_bc)) * (6.371 - 6.240)

    # Mask valid T >= 10 K for interpolation (column 0 at T = 1e-5 K gives exact D0)
    mask_bc = temps_bc >= 10.0
    lnT_bc = np.log(temps_bc[mask_bc])
    mask_qbc = temps_qbc >= 10.0
    lnT_qbc = np.log(temps_qbc[mask_qbc])

    # 4) Polyatomic partition functions & atomization energies
    atom_e_ev: Dict[str, float] = {}
    with open(os.path.join(data_dir, "atomization_energies.csv"), "r", encoding="utf-8") as f:
        header = f.readline()
        for line in f:
            s = line.strip()
            if not s:
                continue
            sp, val = s.split(",", 1)
            # 1 kJ/mol -> 0.0103642697 eV (exact CODATA N_A * 1e10 / e_erg)
            atom_e_ev[sp.strip()] = float(val) * 0.0103642697

    poly_Q: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    with h5py.File(os.path.join(data_dir, "polyatomic_partition_funcs.h5"), "r") as ph5:
        for k in ph5.keys():
            t_arr = np.asarray(ph5[k]["temp"][()], dtype=np.float64)
            q_arr = np.asarray(ph5[k]["partition_function"][()], dtype=np.float64)
            m_pos = (t_arr > 0.0) & (q_arr > 0.0)
            poly_Q[k] = (t_arr[m_pos], q_arr[m_pos])

    # ExoMol 12C3__AtLast.pf (AtLast state-sum Q(T) up to 5000 K; g_ns = 1)
    c3_t_list: List[float] = []
    c3_q_list: List[float] = []
    with open(os.path.join(data_dir, "12C3__AtLast.pf"), "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2:
                c3_t_list.append(float(parts[0]))
                c3_q_list.append(float(parts[1]))
    c3_T = np.array(c3_t_list, dtype=np.float64)
    c3_Q = np.array(c3_q_list, dtype=np.float64)

    n_mol = len(molecule_specs)
    mol_ln_kp = np.empty((len(lnT_grid), n_mol), dtype=np.float64)
    mol_eint = np.empty((len(lnT_grid), n_mol), dtype=np.float64)
    mol_d0 = np.empty(n_mol, dtype=np.float64)

    kT_vec = K_BOLTZ * T_grid
    prefac_trans = 1.5 * np.log(2.0 * PI * M_U * kT_vec / (H_PLANCK * H_PLANCK)) + np.log(kT_vec)
    inv_kT_ev = EV_TO_ERG / kT_vec

    def _interp_lnQ_extrap(T_src: np.ndarray, Q_src: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        lnT_s = np.log(T_src)
        lnQ_s = np.log(Q_src)
        lnQ_out = np.interp(lnT_grid, lnT_s, lnQ_s)
        # Power-law continuation above T_max of ExoMol .pf
        if lnT_grid[-1] > lnT_s[-1]:
            i_lo = max(0, len(lnT_s) - max(10, len(lnT_s) // 10))
            slope = (lnQ_s[-1] - lnQ_s[i_lo]) / max(lnT_s[-1] - lnT_s[i_lo], 1e-6)
            slope = max(1.5, min(slope, 12.0))
            hi = lnT_grid > lnT_s[-1]
            lnQ_out[hi] = lnQ_s[-1] + slope * (lnT_grid[hi] - lnT_s[-1])
        e_int = np.gradient(lnQ_out, lnT_grid)
        e_int = np.clip(e_int, 1.0, 25.0)
        return lnQ_out, e_int

    for mi, spec in enumerate(molecule_specs):
        mol_d0[mi] = spec.d0_ev
        bc_name = "HS" if spec.name == "SH" else spec.name
        if spec.total_atoms == 2 and bc_name in bc_logKp:
            # Barklem & Collet (2016) diatomic equilibrium constant
            d0_val = -float(bc_logKp[bc_name][0]) * k_ev_k * float(temps_bc[0]) * ln10
            if spec.name == "C2":
                d0_val = 6.240
            mol_d0[mi] = d0_val

            lnK_src = bc_logKp[bc_name][mask_bc] * ln10
            lnK_out = np.interp(lnT_grid, lnT_bc, lnK_src)
            if lnT_grid[-1] > lnT_bc[-1]:
                # High-T extrapolation smoothly via (T_end / T) for -D0/kT behavior
                slope_hi = (lnK_src[-1] - lnK_src[-2]) / (lnT_bc[-1] - lnT_bc[-2])
                hi = lnT_grid > lnT_bc[-1]
                lnK_out[hi] = lnK_src[-1] + slope_hi * (lnT_grid[hi] - lnT_bc[-1])
            mol_ln_kp[:, mi] = lnK_out

            if bc_name in bc_Q:
                lnQ_out, e_int = _interp_lnQ_extrap(temps_qbc[mask_qbc], bc_Q[bc_name][mask_qbc])
                mol_eint[:, mi] = np.clip(e_int, 1.0, 15.0)
            else:
                for it, Tval in enumerate(T_grid):
                    _, eint = _mol_internal_rrho(spec, float(Tval))
                    mol_eint[it, mi] = eint
        elif spec.name in _POLY_MAP and _POLY_MAP[spec.name][0] in poly_Q:
            korg_key, g_ns = _POLY_MAP[spec.name]
            t_s, q_s = poly_Q[korg_key]
            lnQ_out, e_int = _interp_lnQ_extrap(t_s, q_s / g_ns)
            d0_ev = atom_e_ev.get(korg_key, spec.d0_ev)
            mol_d0[mi] = d0_ev
            mol_eint[:, mi] = e_int

            sum_ln_m = sum(cnt * math.log(float(atomic_weights[z])) for z, cnt in spec.stoich)
            ln_mass_fac = 1.5 * (sum_ln_m - math.log(spec.mass_amu))
            sum_ln_U = np.zeros(len(lnT_grid), dtype=np.float64)
            for z, cnt in spec.stoich:
                sum_ln_U += cnt * np.log(U_atom[:, z, 0])
            mol_ln_kp[:, mi] = (
                (spec.total_atoms - 1) * prefac_trans
                + ln_mass_fac
                + sum_ln_U
                - lnQ_out
                - d0_ev * inv_kT_ev
            )
        elif spec.name == "C3":
            # Exact ExoMol AtLast state sum (g_ns = 1) + ATcT D0 = 13.652 eV
            lnQ_out, e_int = _interp_lnQ_extrap(c3_T, c3_Q)
            d0_ev = 13.652
            mol_d0[mi] = d0_ev
            mol_eint[:, mi] = e_int
            sum_ln_m = 3.0 * math.log(float(atomic_weights[6]))
            ln_mass_fac = 1.5 * (sum_ln_m - math.log(spec.mass_amu))
            sum_ln_U = 3.0 * np.log(U_atom[:, 6, 0])
            mol_ln_kp[:, mi] = (
                2.0 * prefac_trans + ln_mass_fac + sum_ln_U - lnQ_out - d0_ev * inv_kT_ev
            )
        else:
            # Trace polyatomic / oxide not in ExoMol polyatomic archive: RRHO + NIST U_atom
            sum_ln_m = sum(cnt * math.log(float(atomic_weights[z])) for z, cnt in spec.stoich)
            ln_mass_fac = 1.5 * (sum_ln_m - math.log(spec.mass_amu))
            for it, Tval in enumerate(T_grid):
                q_int, eint = _mol_internal_rrho(spec, float(Tval))
                mol_eint[it, mi] = eint
                if spec.charge == 0:
                    sum_ln_U = sum(cnt * math.log(float(U_atom[it, z, 0])) for z, cnt in spec.stoich)
                else:
                    z0 = spec.stoich[0][0]
                    sum_ln_U = math.log(float(U_atom[it, z0, 0])) + math.log(float(U_atom[it, z0, 1]))
                mol_ln_kp[it, mi] = (
                    (spec.total_atoms - 1) * prefac_trans[it]
                    + ln_mass_fac
                    + sum_ln_U
                    - math.log(q_int)
                    - spec.d0_ev * inv_kT_ev[it]
                )

    tmp = cache_path + ".tmp.npz"
    np.savez(
        tmp,
        lnT_min=np.array(lnT_min, dtype=np.float64),
        lnT_step=np.array(lnT_step, dtype=np.float64),
        U_atom=U_atom,
        ip1_ev=ip1_ev,
        ip2_ev=ip2_ev,
        mol_ln_kp=mol_ln_kp,
        mol_eint=mol_eint,
        mol_d0=mol_d0,
        n_mol=np.array(n_mol, dtype=np.int32),
    )
    os.replace(tmp, cache_path)
    print(f"[Physics] Built modern statmech cache -> {cache_path}")


def get_statmech_tables(molecule_specs, atomic_weights: np.ndarray, data_dir: str = DEFAULT_PHYSICS_DIR):
    """Return compiled modern statmech tables: ``(lnT_min, lnT_step, U_atom, ip1, ip2, mol_ln_kp, mol_eint, mol_d0)``."""
    global _STATMECH_CACHE
    if _STATMECH_CACHE is not None:
        return _STATMECH_CACHE

    cache_path = os.path.join(data_dir, "compiled_statmech_v1.npz")
    need_build = not os.path.exists(cache_path)
    if not need_build:
        try:
            with np.load(cache_path) as npz:
                if int(npz["n_mol"]) != len(molecule_specs):
                    need_build = True
        except Exception:
            need_build = True

    if need_build:
        _build_statmech_cache(cache_path, molecule_specs, atomic_weights, data_dir)

    with np.load(cache_path) as npz:
        _STATMECH_CACHE = (
            float(npz["lnT_min"]),
            float(npz["lnT_step"]),
            np.ascontiguousarray(npz["U_atom"], dtype=np.float64),
            np.ascontiguousarray(npz["ip1_ev"], dtype=np.float64),
            np.ascontiguousarray(npz["ip2_ev"], dtype=np.float64),
            np.ascontiguousarray(npz["mol_ln_kp"], dtype=np.float64),
            np.ascontiguousarray(npz["mol_eint"], dtype=np.float64),
            np.ascontiguousarray(npz["mol_d0"], dtype=np.float64),
        )
    return _STATMECH_CACHE


# ---------------------------------------------------------------------------
# 2. Stehle & Hutcheon (1999) Hydrogen Stark+Doppler Profile Tables
# ---------------------------------------------------------------------------
def get_stehle_hutcheon_tables(data_dir: str = DEFAULT_PHYSICS_DIR) -> Dict[str, np.ndarray]:
    """Load and pack Stehle & Hutcheon (1999) Lyman/Balmer/Paschen tables for Numba."""
    global _SH_CACHE
    if _SH_CACHE is not None:
        return _SH_CACHE
    if not HAS_H5PY:
        raise ImportError("h5py is required to load Stehle-Hutchson hydrogen profiles.")

    cache_path = os.path.join(data_dir, "compiled_stehle_hutcheon_v1.npz")
    if not os.path.exists(cache_path):
        ensure_physics_files(data_dir)
        h5_path = os.path.join(data_dir, "Stehle-Hutchson-hydrogen-profiles.h5")

        n_lo_list: List[int] = []
        n_up_list: List[int] = []
        log_gf_list: List[float] = []
        temps_off: List[int] = []
        temps_len: List[int] = []
        nes_off: List[int] = []
        nes_len: List[int] = []
        dnu_off: List[int] = []
        dnu_len: List[int] = []
        lam_off: List[int] = []
        prof_off: List[int] = []

        temps_chunks: List[np.ndarray] = []
        nes_chunks: List[np.ndarray] = []
        dnu_chunks: List[np.ndarray] = []
        lam_chunks: List[np.ndarray] = []
        prof_chunks: List[np.ndarray] = []

        t_cur = ne_cur = x_cur = l_cur = p_cur = 0
        with h5py.File(h5_path, "r") as f:
            keys = sorted(f.keys(), key=lambda s: tuple(int(p) for p in s.split("_")))
            for k in keys:
                g = f[k]
                n_lo_list.append(int(g.attrs["lower"]))
                n_up_list.append(int(g.attrs["upper"]))
                log_gf_list.append(float(g.attrs["log_gf"]))

                temps = np.ascontiguousarray(g["temps"][()], dtype=np.float64)
                nes = np.ascontiguousarray(g["electron_number_densities"][()], dtype=np.float64)
                dnu = np.ascontiguousarray(g["delta_nu_over_F0"][()], dtype=np.float64)
                # HDF5 shapes: lambda0 (n_ne, n_T) [Angstrom], profile (n_dnu, n_ne, n_T)
                lam_nm = np.ascontiguousarray(np.asarray(g["lambda0"][()], dtype=np.float64) * 0.1)
                prof = np.asarray(g["profile"][()], dtype=np.float64)
                ln_prof = np.ascontiguousarray(np.maximum(np.log(np.maximum(prof, 1.0e-300)), -700.0))

                ln_dnu = np.empty(len(dnu), dtype=np.float64)
                ln_dnu[0] = -80.0
                ln_dnu[1:] = np.log(np.maximum(dnu[1:], 1.0e-30))

                temps_off.append(t_cur)
                temps_len.append(len(temps))
                t_cur += len(temps)
                temps_chunks.append(temps)

                nes_off.append(ne_cur)
                nes_len.append(len(nes))
                ne_cur += len(nes)
                nes_chunks.append(nes)

                dnu_off.append(x_cur)
                dnu_len.append(len(ln_dnu))
                x_cur += len(ln_dnu)
                dnu_chunks.append(ln_dnu)

                lam_off.append(l_cur)
                l_cur += lam_nm.size
                lam_chunks.append(lam_nm.ravel())

                prof_off.append(p_cur)
                p_cur += ln_prof.size
                prof_chunks.append(ln_prof.ravel())

        tmp = cache_path + ".tmp.npz"
        np.savez(
            tmp,
            n_lo=np.array(n_lo_list, dtype=np.int32),
            n_up=np.array(n_up_list, dtype=np.int32),
            log_gf=np.array(log_gf_list, dtype=np.float64),
            temps_off=np.array(temps_off, dtype=np.int32),
            temps_len=np.array(temps_len, dtype=np.int32),
            nes_off=np.array(nes_off, dtype=np.int32),
            nes_len=np.array(nes_len, dtype=np.int32),
            dnu_off=np.array(dnu_off, dtype=np.int32),
            dnu_len=np.array(dnu_len, dtype=np.int32),
            lam_off=np.array(lam_off, dtype=np.int64),
            prof_off=np.array(prof_off, dtype=np.int64),
            temps_flat=np.concatenate(temps_chunks),
            ln_nes_flat=np.log(np.concatenate(nes_chunks)),
            ln_dnu_flat=np.concatenate(dnu_chunks),
            lam_nm_flat=np.concatenate(lam_chunks),
            ln_prof_flat=np.concatenate(prof_chunks),
        )
        os.replace(tmp, cache_path)
        print(f"[Physics] Packed Stehle & Hutcheon (1999) H-line cache -> {cache_path}")

    with np.load(cache_path) as npz:
        _SH_CACHE = {k: np.ascontiguousarray(npz[k]) for k in npz.files}
    return _SH_CACHE


# ---------------------------------------------------------------------------
# 3. Continuum Master Evaluator (NORAD/TOPbase, Verner, Nahar H, McLaughlin H-,
#    van Hoof ff, Stancil H2+, HITRAN + Borysow CIA)
# ---------------------------------------------------------------------------
def _parse_phfit2(path: str):
    """Parse Verner (1996) phfit2.f DATA blocks into numpy arrays."""
    with open(path, "r", encoding="ascii", errors="replace") as f:
        lines = f.readlines()

    # Join Fortran fixed-form continuation lines
    joined: List[str] = []
    for raw in lines:
        s = raw.rstrip("\r\n")
        if not s or s[0] in ("*", "c", "C"):
            continue
        if len(s) > 5 and s[:5] == "     " and s[5] != " ":
            if joined:
                joined[-1] += " " + s[6:].strip()
                continue
        joined.append(s.strip())

    l_sh = np.array([0, 0, 1, 0, 1, 2, 0], dtype=np.int32)
    ninn = np.zeros(31, dtype=np.int32)
    ntot = np.zeros(31, dtype=np.int32)
    ph1 = np.zeros((7, 31, 31, 8), dtype=np.float64)
    ph2 = np.zeros((8, 31, 31), dtype=np.float64)

    for stmt in joined:
        up = stmt.upper()
        if not up.startswith("DATA"):
            continue
        m_ninn = re.search(r"NINN\(I\)\s*,I=1,30\)\s*/([^/]+)/", up)
        if m_ninn:
            ninn[1:31] = [int(x) for x in m_ninn.group(1).split(",")]
            continue
        m_ntot = re.search(r"NTOT\(I\)\s*,I=1,30\)\s*/([^/]+)/", up)
        if m_ntot:
            ntot[1:31] = [int(x) for x in m_ntot.group(1).split(",")]
            continue
        m_ph1 = re.search(r"PH1\(I,\s*(\d+),\s*(\d+),\s*(\d+)\)\s*,I=1,6\)\s*/([^/]+)/", up)
        if m_ph1:
            nz, ne, sh = int(m_ph1.group(1)), int(m_ph1.group(2)), int(m_ph1.group(3))
            vals = [float(x.replace("D", "E")) for x in m_ph1.group(4).split(",")]
            ph1[1:7, nz, ne, sh] = vals
            continue
        m_ph2 = re.search(r"PH2\(I,\s*(\d+),\s*(\d+)\)\s*,I=1,7\)\s*/([^/]+)/", up)
        if m_ph2:
            nz, ne = int(m_ph2.group(1)), int(m_ph2.group(2))
            vals = [float(x.replace("D", "E")) for x in m_ph2.group(3).split(",")]
            ph2[1:8, nz, ne] = vals
    return l_sh, ninn, ntot, ph1, ph2


def _eval_phfit2_sigma_mb(nz: int, ne: int, e_ev: np.ndarray, ph_data) -> np.ndarray:
    """Vectorized evaluation of Verner (1996) total ground-state cross-section [Mb]."""
    l_sh, ninn, ntot, ph1, ph2 = ph_data
    nout = int(ntot[ne])
    if nz == ne and nz > 18:
        nout = 7
    if nz == ne + 1 and nz in (20, 21, 22, 25, 26):
        nout = 7

    tot = np.zeros_like(e_ev, dtype=np.float64)
    for is_sh in range(1, nout + 1):
        e0 = ph1[1, nz, ne, is_sh]
        if e0 <= 0.0:
            continue
        m = e_ev >= e0
        if not np.any(m):
            continue
        em = e_ev[m]
        p1 = -ph1[5, nz, ne, is_sh]
        y = em / ph1[2, nz, ne, is_sh]
        q = -0.5 * p1 - float(l_sh[is_sh - 1]) - 5.5
        a = ph1[3, nz, ne, is_sh] * ((y - 1.0) ** 2 + ph1[6, nz, ne, is_sh] ** 2)
        b = np.sqrt(y / ph1[4, nz, ne, is_sh]) + 1.0
        s1 = a * (y ** q) * (b ** p1)

        do_ph2 = (is_sh >= nout) or (
            is_sh >= nout - 1 and (5 <= ne <= 10 or 13 <= ne <= 18)
        )
        if do_ph2 and ph2[1, nz, ne] >= 1.0e-30:
            p2_4 = -ph2[4, nz, ne]
            q2 = -0.5 * p2_4 - 5.5
            x = em / ph2[1, nz, ne] - ph2[6, nz, ne]
            z = np.sqrt(x * x + ph2[7, nz, ne] ** 2)
            a2 = ph2[2, nz, ne] * ((x - 1.0) ** 2 + ph2[5, nz, ne] ** 2)
            b2 = 1.0 + np.sqrt(z / ph2[3, nz, ne])
            ln_s = np.log(np.maximum(a2, 1.0e-300)) + q2 * np.log(np.maximum(z, 1.0e-300)) + p2_4 * np.log(np.maximum(b2, 1.0e-300))
            s = np.where(ln_s < -100.0, 0.0, np.exp(np.minimum(ln_s, 100.0)))

            if 5 <= ne <= 10 and is_sh in (2, 3):
                other = 3 if is_sh == 2 else 2
                s2 = np.zeros_like(em)
                m2 = em >= ph1[1, nz, ne, other]
                if np.any(m2):
                    y2 = em[m2] / ph1[2, nz, ne, other]
                    po = -ph1[5, nz, ne, other]
                    qo = -0.5 * po - float(l_sh[other - 1]) - 5.5
                    s2[m2] = (
                        ph1[3, nz, ne, other]
                        * ((y2 - 1.0) ** 2 + ph1[6, nz, ne, other] ** 2)
                        * (y2 ** qo)
                        * ((np.sqrt(y2 / ph1[4, nz, ne, other]) + 1.0) ** po)
                    )
                s = s * s1 / np.maximum(s1 + s2, 1.0e-300)
            elif 13 <= ne <= 18 and is_sh in (4, 5):
                other = 5 if is_sh == 4 else 4
                s2 = np.zeros_like(em)
                m2 = em >= ph1[1, nz, ne, other]
                if np.any(m2):
                    y2 = em[m2] / ph1[2, nz, ne, other]
                    po = -ph1[5, nz, ne, other]
                    qo = -0.5 * po - float(l_sh[other - 1]) - 5.5
                    s2[m2] = (
                        ph1[3, nz, ne, other]
                        * ((y2 - 1.0) ** 2 + ph1[6, nz, ne, other] ** 2)
                        * (y2 ** qo)
                        * ((np.sqrt(y2 / ph1[4, nz, ne, other]) + 1.0) ** po)
                    )
                s = s * s1 / np.maximum(s1 + s2, 1.0e-300)
            tot[m] += s
        else:
            tot[m] += s1
    return np.maximum(tot, 0.0)


def _parse_vanhoof_gauntff(path: str):
    """Load van Hoof et al. (2014) non-relativistic thermally-averaged free-free Gaunt factor table."""
    with open(path, "r", encoding="ascii") as f:
        lines = f.readlines()
    i = 0
    while i < len(lines) and lines[i].lstrip().startswith("#"):
        i += 1
    def _hdr_vals(idx: int, tp=float):
        s = lines[idx].split("#", 1)[0]
        return [tp(tok) for tok in s.split()]

    magic = _hdr_vals(i, int)[0]
    assert magic == 20140210, f"Unexpected vanHoof magic {magic}"
    num_g2, num_u = _hdr_vals(i + 1, int)[:2]
    g2_0 = _hdr_vals(i + 2, float)[0]
    u_0 = _hdr_vals(i + 3, float)[0]
    step = _hdr_vals(i + 4, float)[0]
    i += 5
    while i < len(lines) and (not lines[i].strip() or lines[i].lstrip().startswith("#")):
        i += 1
    rows = []
    for r in range(num_u):
        rows.append([float(x) for x in lines[i + r].split()])
    table = np.array(rows, dtype=np.float64)  # shape (num_u, num_g2)
    log10_g2 = g2_0 + step * np.arange(num_g2, dtype=np.float64)
    log10_u = u_0 + step * np.arange(num_u, dtype=np.float64)
    return log10_u, log10_g2, table


def _parse_julia_matrix(text: str, name: str) -> np.ndarray:
    m = re.search(rf"{re.escape(name)}\s*=\s*(?:permutedims\s*\(\s*)?\[([^\]]+)\]", text, re.S)
    assert m is not None, f"Missing matrix {name}"
    rows = []
    for row_str in m.group(1).strip().splitlines():
        rs = row_str.split("#", 1)[0].replace(";", "").strip()
        if rs:
            rows.append([float(x) for x in rs.split()])
    return np.array(rows, dtype=np.float64)


def _parse_julia_vec(text: str, name: str) -> np.ndarray:
    m = re.search(rf"{re.escape(name)}\s*=\s*(?:10\.0\s*\.\*\s*|1e\d+\s*\.\*\s*)?\[([^\]]+)\]", text, re.S)
    assert m is not None, f"Missing vector {name}"
    s = re.sub(r"#.*", "", m.group(1)).replace("\n", " ").replace(",", " ")
    vals = [float(x) for x in s.split() if x]
    arr = np.array(vals, dtype=np.float64)
    if "10.0 .*" in m.group(0):
        arr *= 10.0
    elif "1e19 .*" in m.group(0):
        arr *= 1.0e19
    elif "1e21 .*" in m.group(0):
        arr *= 1.0e21
    return arr


def _parse_borysow_cia(path: str):
    """Load Borysow (1997, 2002) H2-H2 and H2-He CIA log10(cm^5) tables from absorption_H2_CIA.jl."""
    with open(path, "r", encoding="utf-8") as f:
        txt = f.read()
    t_grid = np.arange(1000.0, 7000.1, 1000.0, dtype=np.float64)
    wn_grid = np.arange(0.0, 20000.1, 250.0, dtype=np.float64)
    # Note Korg stores permutedims(matrix) -> shape (7, 81) after transpose; raw matrix is (81, 7)
    h2he_raw = _parse_julia_matrix(txt, "H2HE_table")
    h2h2_raw = _parse_julia_matrix(txt, "H2H2_table")
    # Fix typo in Borysow H2-He row 2 col 5 (-44.9 -> -43.901 average if < -44.5 while neighbors > -44.0)
    if h2he_raw[2, 5] < -44.5 and h2he_raw[2, 4] > -44.0:
        h2he_raw[2, 5] = 0.5 * (h2he_raw[2, 4] + h2he_raw[2, 6])
    return wn_grid, t_grid, 10.0 ** h2h2_raw, 10.0 ** h2he_raw


def _parse_hitran_cia(path: str):
    """Parse HITRAN .cia blocks into a sorted temperature grid + common wavenumber evaluator."""
    blocks = []
    with open(path, "r", encoding="ascii", errors="replace") as f:
        lines = f.readlines()
    i = 0
    n_lines = len(lines)
    while i < n_lines:
        hdr = lines[i]
        if len(hdr.strip()) < 20:
            i += 1
            continue
        # HITRAN fixed-header: pair[0:20], nu_min[20:30], nu_max[30:40], n_pts[40:47], T_K[47:54]
        toks = hdr[20:].split()
        nu_min = float(toks[0])
        nu_max = float(toks[1])
        n_pts = int(toks[2])
        T_k = float(toks[3])
        wn = np.empty(n_pts, dtype=np.float64)
        ab = np.empty(n_pts, dtype=np.float64)
        for j in range(n_pts):
            p = lines[i + 1 + j].split()
            wn[j] = float(p[0])
            ab[j] = max(float(p[1]), 0.0)
        blocks.append((T_k, nu_min, nu_max, wn, ab))
        i += 1 + n_pts

    # Merge duplicate/contiguous wavenumber sub-bands at identical temperature
    by_T: Dict[float, List[Tuple[np.ndarray, np.ndarray]]] = {}
    for T_k, _, _, wn, ab in blocks:
        by_T.setdefault(round(T_k, 3), []).append((wn, ab))

    temps = sorted(by_T.keys())
    return [(t, by_T[t]) for t in temps]


def _eval_hitran_cia_blocks(wn_query: np.ndarray, T: float, temp_blocks) -> np.ndarray:
    """Evaluate HITRAN CIA coefficient [cm^5] at wavenumber array wn_query [cm^-1] and T [K]."""
    ts = np.array([tb[0] for tb in temp_blocks], dtype=np.float64)
    i0 = int(np.searchsorted(ts, T)) - 1
    i0 = max(0, min(i0, len(ts) - 2))
    wT = (T - ts[i0]) / max(ts[i0 + 1] - ts[i0], 1.0e-6)
    wT = max(0.0, min(1.0, wT))

    def _eval_T(idx: int) -> np.ndarray:
        out = np.zeros_like(wn_query, dtype=np.float64)
        for wn_b, ab_b in temp_blocks[idx][1]:
            m = (wn_query >= wn_b[0]) & (wn_query <= wn_b[-1])
            if np.any(m):
                out[m] = np.maximum(out[m], np.interp(wn_query[m], wn_b, ab_b))
        return out

    v0 = _eval_T(i0)
    if wT == 0.0 or i0 + 1 >= len(ts):
        return v0
    v1 = _eval_T(i0 + 1)
    # Linear in log-space if both positive, else linear
    both = (v0 > 1.0e-60) & (v1 > 1.0e-60)
    out = (1.0 - wT) * v0 + wT * v1
    out[both] = np.exp((1.0 - wT) * np.log(v0[both]) + wT * np.log(v1[both]))
    return out


def _bilinear_interp_grid(
    x_query: np.ndarray,
    y_query: float,
    x_axis: np.ndarray,
    y_axis: np.ndarray,
    grid_xy: np.ndarray,
    clamp_y: bool = True,
    zero_outside_x: bool = True,
) -> np.ndarray:
    """Fast vectorized 2D bilinear interpolation on sorted (x_axis, y_axis) -> (len(x), len(y))."""
    if clamp_y:
        yc = max(float(y_axis[0]), min(float(y_axis[-1]), float(y_query)))
    else:
        yc = float(y_query)
    iy = int(np.searchsorted(y_axis, yc)) - 1
    iy = max(0, min(iy, len(y_axis) - 2))
    wy = (yc - float(y_axis[iy])) / max(float(y_axis[iy + 1] - y_axis[iy]), 1.0e-30)

    if wy <= 0.0:
        col = grid_xy[:, iy]
    elif wy >= 1.0:
        col = grid_xy[:, iy + 1]
    else:
        col = (1.0 - wy) * grid_xy[:, iy] + wy * grid_xy[:, iy + 1]
    if not zero_outside_x:
        return np.interp(np.clip(x_query, x_axis[0], x_axis[-1]), x_axis, col)
    out = np.zeros_like(x_query, dtype=np.float64)
    valid = (x_query >= x_axis[0]) & (x_query <= x_axis[-1])
    if np.any(valid):
        out[valid] = np.interp(x_query[valid], x_axis, col)
    return out


class ModernContinuumMaster:
    """In-memory modern continuum cross-section evaluator (29 independent physical channels)."""

    def __init__(self, data_dir: str = DEFAULT_PHYSICS_DIR):
        if not HAS_H5PY:
            raise ImportError("h5py is required to load modern continuum tables.")
        ensure_physics_files(data_dir)
        self.data_dir = data_dir

        # 1) McLaughlin (2017) H- bf: nu [Hz], sigma [cm^2]
        with h5py.File(os.path.join(data_dir, "McLaughlin2017Hminusbf.h5"), "r") as f:
            self.hm_nu = np.ascontiguousarray(f["nu"][()], dtype=np.float64)
            self.hm_sig_cm2 = np.ascontiguousarray(f["sigma"][()], dtype=np.float64)
        self.hm_nu0 = 0.754204 * EV_TO_ERG / H_PLANCK

        # 2) Nahar (2021) H I bf n=1..40: E [eV], sigma [Mb] (2n^2 included)
        with h5py.File(os.path.join(data_dir, "individual_H_cross-sections.h5"), "r") as f:
            self.hi_n = np.ascontiguousarray(f["n"][()], dtype=np.int32)
            self.hi_E = np.ascontiguousarray(f["E"][()], dtype=np.float64)
            self.hi_sig_mb = np.ascontiguousarray(f["sigma"][()], dtype=np.float64)

        # 3) NORAD + TOPbase metal bf: log10T (31,), nu (60185,), ln(sigma_Mb) (60185, 31)
        self.tb_ln_sig: Dict[str, np.ndarray] = {}
        with h5py.File(os.path.join(data_dir, "bf_cross-sections.h5"), "r") as f:
            lT0 = float(f["logT_min"][()])
            dlT = float(f["logT_step"][()])
            lT1 = float(f["logT_max"][()])
            nu0 = float(f["nu_min"][()])
            dnu = float(f["nu_step"][()])
            nu1 = float(f["nu_max"][()])
            cs = f["cross-sections"]
            sample_sp = cs[TOPBASE_SPECS[0][1]]
            nT_tb, nNu_tb = sample_sp.shape
            self.tb_logT = np.linspace(lT0, lT1, nT_tb, dtype=np.float64)
            self.tb_nu = np.linspace(nu0, nu1, nNu_tb, dtype=np.float64)
            for _, sp in TOPBASE_SPECS:
                # Store transposed (nNu, nT) for contiguous wavelength interpolation; clamp -Inf -> -300
                raw_tb = np.asarray(cs[sp][()], dtype=np.float64).T
                raw_tb = np.where(np.isfinite(raw_tb), np.maximum(raw_tb, -300.0), -300.0)
                self.tb_ln_sig[sp] = np.ascontiguousarray(raw_tb)

        # 4) Verner (1996) phfit2
        self.ph_data = _parse_phfit2(os.path.join(data_dir, "phfit2.f"))
        # Atomic partition function interpolator from partition_funcs.h5 for Verner species
        self.verner_U: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
        with h5py.File(os.path.join(data_dir, "partition_funcs.h5"), "r") as pf:
            pf_lnTs = np.linspace(float(pf["logT_min"][()]), float(pf["logT_max"][()]), len(pf["Fe I"][()]), dtype=np.float64)
            for z, ion, *_ in VERNER_SPECS:
                key = f"{_SYMBOLS[z]} {_ROMAN[ion]}"
                self.verner_U[(z, ion)] = (pf_lnTs, np.asarray(pf[key][()], dtype=np.float64))

        # 5) van Hoof et al. (2014) nr free-free Gaunt factors
        self.vh_log10_u, self.vh_log10_g2, self.vh_gff = _parse_vanhoof_gauntff(
            os.path.join(data_dir, "vanHoof2014-nr-gauntff.dat")
        )

        # 6) Stancil (1994) H2+ bf + ff
        with open(os.path.join(data_dir, "Stancil1994.jl"), "r", encoding="utf-8") as f:
            st_txt = f.read()
        self.st_T = np.array([3150.0, 4200.0, 5040.0, 6300.0, 8400.0, 12600.0, 16800.0, 25200.0], dtype=np.float64)
        self.st_K = 1.0e19 * np.array([0.9600, 9.7683, 29.997, 89.599, 265.32, 845.01, 1685.3, 4289.5], dtype=np.float64)
        self.st_lam_ff_A = _parse_julia_vec(st_txt, "λs_H2plus_ff")
        self.st_lam_bf_A = _parse_julia_vec(st_txt, "λs_bf")
        self.st_sig_ff = _parse_julia_matrix(st_txt, "σ_H2plus_ff_table") * 1.0e-39  # cm^5
        self.st_sig_bf = _parse_julia_matrix(st_txt, "σ_H2plus_bf_table") * 1.0e-18  # cm^2

        # 7) HITRAN + Borysow CIA
        self.bor_wn, self.bor_T, self.bor_h2h2, self.bor_h2he = _parse_borysow_cia(
            os.path.join(data_dir, "absorption_H2_CIA.jl")
        )
        self.hit_h2h2 = _parse_hitran_cia(os.path.join(data_dir, "H2-H2_2011.cia"))
        self.hit_h2h = _parse_hitran_cia(os.path.join(data_dir, "H2-H_2011.cia"))
        self.hit_heh = _parse_hitran_cia(os.path.join(data_dir, "He-H_2011.cia"))

    def eval_channels(self, wl_nm: np.ndarray, T: float) -> np.ndarray:
        """Evaluate all 29 continuum channels at temperature ``T`` [K] on ``wl_nm`` [nm]."""
        wl = np.asarray(wl_nm, dtype=np.float64)
        nLam = len(wl)
        out = np.zeros((N_CONT_CHANNELS, nLam), dtype=np.float64)

        T_c = max(float(T), 100.0)
        wl_cm = np.maximum(wl * 1.0e-7, 1.0e-10)
        wl_A = wl * 10.0
        nu = C_LIGHT / wl_cm
        e_ev = (H_PLANCK * nu) / EV_TO_ERG
        wn_cm1 = 1.0 / wl_cm
        hnu_kT = np.minimum(H_PLANCK * nu / (K_BOLTZ * T_c), 500.0)
        stim = 1.0 - np.exp(-hnu_kT)
        kT_ev = (K_BOLTZ * T_c) / EV_TO_ERG

        # Channel 0: McLaughlin (2017) H- bf (1e18 * cm^2 * stim = Mb * stim)
        hm = np.zeros(nLam, dtype=np.float64)
        m_main = (nu >= self.hm_nu[0]) & (nu <= self.hm_nu[-1])
        if np.any(m_main):
            hm[m_main] = np.interp(nu[m_main], self.hm_nu, self.hm_sig_cm2)
        m_thr = (nu > self.hm_nu0) & (nu < self.hm_nu[0])
        if np.any(m_thr):
            hm[m_thr] = self.hm_sig_cm2[0] * ((nu[m_thr] - self.hm_nu0) / (self.hm_nu[0] - self.hm_nu0)) ** 1.5
        m_hi = nu > self.hm_nu[-1]
        if np.any(m_hi):
            hm[m_hi] = self.hm_sig_cm2[-1] * (self.hm_nu[-1] / nu[m_hi]) ** 3
        out[0] = hm * 1.0e18 * stim

        # Channels 1..6: Nahar (2021) H I bf n=1..6 [Mb * stim]
        for idx_n in range(6):
            En = self.hi_E[idx_n]
            sn = self.hi_sig_mb[idx_n]
            sig = np.zeros(nLam, dtype=np.float64)
            m_in = (e_ev >= En[0]) & (e_ev <= En[-1])
            if np.any(m_in):
                sig[m_in] = np.interp(e_ev[m_in], En, sn)
            m_uv = e_ev > En[-1]
            if np.any(m_uv):
                sig[m_uv] = sn[-1] * (En[-1] / e_ev[m_uv]) ** 3
            out[1 + idx_n] = sig * stim

        # Channel 7: Nahar (2021) H I bf n=7..40 grouped relative to n=7 Boltzmann weight
        E_7 = RYD_EV * (1.0 - 1.0 / 49.0)
        hi_high = np.zeros(nLam, dtype=np.float64)
        for idx_n in range(6, len(self.hi_n)):
            n_val = int(self.hi_n[idx_n])
            E_n = RYD_EV * (1.0 - 1.0 / (n_val * n_val))
            dE = E_n - E_7
            bfac = math.exp(-min(dE / kT_ev, 500.0))
            if bfac < 1.0e-35:
                continue
            En = self.hi_E[idx_n]
            sn = self.hi_sig_mb[idx_n]
            sig = np.zeros(nLam, dtype=np.float64)
            m_in = (e_ev >= En[0]) & (e_ev <= En[-1])
            if np.any(m_in):
                sig[m_in] = np.interp(e_ev[m_in], En, sn)
            m_uv = e_ev > En[-1]
            if np.any(m_uv):
                sig[m_uv] = sn[-1] * (En[-1] / e_ev[m_uv]) ** 3
            hi_high += sig * bfac
        out[7] = hi_high * stim

        # Channels 8..15: NORAD / NIST-shifted TOPbase metal bf (already LTE-weighted & stim-corrected)
        logT10 = math.log10(T_c)
        for j, (_, sp) in enumerate(TOPBASE_SPECS):
            ln_s = _bilinear_interp_grid(
                nu, logT10, self.tb_nu, self.tb_logT, self.tb_ln_sig[sp], clamp_y=True, zero_outside_x=True
            )
            # Inside bf_cross-sections.h5, invalid/zero entries are -Inf / < -80; outside [nu_min, nu_max], ln_s = 0 -> zero explicitly!
            in_band = (nu >= self.tb_nu[0]) & (nu <= self.tb_nu[-1]) & (ln_s > -80.0) & np.isfinite(ln_s)
            res = np.zeros(nLam, dtype=np.float64)
            res[in_band] = np.exp(np.minimum(ln_s[in_band], 80.0))
            out[8 + j] = res

        # Channels 16..22: Verner (1996) phfit2 ground state + low-lying NIST excited edges
        lnT_c = math.log(T_c)
        for j, (z, ion, ne_el, g_gd, exc_edges) in enumerate(VERNER_SPECS):
            u_x, u_y = self.verner_U[(z, ion)]
            U_val = max(float(np.interp(lnT_c, u_x, u_y)), 1.0)
            sig_gd = _eval_phfit2_sigma_mb(z, ne_el, e_ev, self.ph_data) * (g_gd / U_val)
            sig_ex = np.zeros(nLam, dtype=np.float64)
            for edge_ev, exc_ev, g_exc, sig0_mb, pwr in exc_edges:
                m = e_ev >= edge_ev
                if np.any(m):
                    pop = (g_exc / U_val) * math.exp(-min(exc_ev / kT_ev, 500.0))
                    sig_ex[m] += pop * sig0_mb * ((edge_ev / e_ev[m]) ** pwr)
            out[16 + j] = (sig_gd + sig_ex) * stim

        # Channel 23: van Hoof et al. (2014) positive-ion free-free Z=1 (1e38 * cm^5 * stim)
        log10_g2 = math.log10(RYD_EV / kT_ev)
        log10_u = np.log10(np.maximum(H_PLANCK * nu / (K_BOLTZ * T_c), 1.0e-30))
        gff = _bilinear_interp_grid(
            log10_u, log10_g2, self.vh_log10_u, self.vh_log10_g2, self.vh_gff, clamp_y=True, zero_outside_x=False
        )
        gff = np.maximum(gff, 0.1)
        out[23] = 1.0e38 * 3.6919e8 * (T_c ** -0.5) * (nu ** -3) * gff * stim

        # Channel 24: Stancil (1994) H2+ bf+ff (1e39 * cm^5 * stim)
        if T_c >= 1200.0:
            T_st = max(min(T_c, float(self.st_T[-1])), float(self.st_T[0]))
            sig_bf = _bilinear_interp_grid(wl_A, T_st, self.st_lam_bf_A, self.st_T, self.st_sig_bf, clamp_y=True, zero_outside_x=True)
            sig_ff = _bilinear_interp_grid(wl_A, T_st, self.st_lam_ff_A, self.st_T, self.st_sig_ff, clamp_y=True, zero_outside_x=True)
            # Smoothly extend K_H2+ for T < 3150 K using e^(-2.65 eV / kT) Boltzmann scaling
            if T_c >= float(self.st_T[0]):
                K_st = float(np.interp(T_c, self.st_T, self.st_K))
            else:
                K_st = float(self.st_K[0]) * ((T_c / self.st_T[0]) ** 1.5) * math.exp(-2.65 / kT_ev + 2.65 / (K_BOLTZ * self.st_T[0] / EV_TO_ERG))
            out[24] = 1.0e39 * (sig_bf / max(K_st, 1.0e-30) + sig_ff) * stim

        # Channels 25..28: HITRAN + Borysow CIA (1e45 * cm^5)
        if T_c <= 8000.0:
            # 25: H2-H2 (HITRAN Abel+2011 for T<=3000K, wn in 20..10000; Borysow 2002 elsewhere)
            bor_22 = _bilinear_interp_grid(wn_cm1, min(max(T_c, 1000.0), 7000.0), self.bor_wn, self.bor_T, self.bor_h2h2, True, True) * stim
            if T_c <= 3000.0:
                hit_22 = _eval_hitran_cia_blocks(wn_cm1, T_c, self.hit_h2h2)
                c22 = np.where((wn_cm1 >= 20.0) & (wn_cm1 <= 10000.0) & (hit_22 > 0.0), hit_22, bor_22)
            else:
                c22 = bor_22
            out[25] = 1.0e45 * c22

            # 26: H2-He (Borysow+ 1997)
            c2he = _bilinear_interp_grid(wn_cm1, min(max(T_c, 1000.0), 7000.0), self.bor_wn, self.bor_T, self.bor_h2he, True, True) * stim
            if T_c < 1000.0:
                c2he *= (T_c / 1000.0) ** 0.5
            out[26] = 1.0e45 * c2he

            # 27: H2-H (HITRAN Gustafsson & Frommhold 2011, T=1000..10000 K)
            out[27] = 1.0e45 * _eval_hitran_cia_blocks(wn_cm1, T_c, self.hit_h2h)

            # 28: He-H (HITRAN Gustafsson & Frommhold 2011, T=1500..11000 K)
            out[28] = 1.0e45 * _eval_hitran_cia_blocks(wn_cm1, T_c, self.hit_heh)

        return out


def _get_continuum_master(data_dir: str = DEFAULT_PHYSICS_DIR) -> ModernContinuumMaster:
    global _CONT_MASTER_CACHE
    if _CONT_MASTER_CACHE is None:
        _CONT_MASTER_CACHE = ModernContinuumMaster(data_dir)
    return _CONT_MASTER_CACHE


def evaluate_continuum_channels_at_wl(wl_nm: np.ndarray, T: float, data_dir: str = DEFAULT_PHYSICS_DIR) -> np.ndarray:
    """Evaluate 29 modern continuum channels at arbitrary wavelength array ``wl_nm`` and ``T``."""
    return _get_continuum_master(data_dir).eval_channels(wl_nm, T)


def get_continuum_grid_table(
    wl_full_nm: np.ndarray, data_dir: str = DEFAULT_PHYSICS_DIR
) -> Tuple[np.ndarray, np.ndarray]:
    """Return cached ``(CONT_LOGT_GRID, cont_table)`` of shape ``(33, 29, N_lam)`` float32."""
    wl_arr = np.ascontiguousarray(wl_full_nm, dtype=np.float64)
    key = (len(wl_arr), float(wl_arr[0]), float(wl_arr[-1]))
    if key in _CONT_GRID_CACHE:
        return _CONT_GRID_CACHE[key]

    h = hashlib.sha256()
    h.update(b"cont_v2")
    h.update(f"{len(wl_arr)}".encode("ascii"))
    h.update(wl_arr.tobytes())
    cache_path = os.path.join(data_dir, f"cont_grid_{h.hexdigest()[:16]}.npz")

    if os.path.exists(cache_path):
        try:
            with np.load(cache_path) as npz:
                lT = np.ascontiguousarray(npz["logT_grid"], dtype=np.float64)
                tbl = np.ascontiguousarray(npz["cont_table"], dtype=np.float32)
                if tbl.shape == (len(CONT_LOGT_GRID), N_CONT_CHANNELS, len(wl_arr)):
                    _CONT_GRID_CACHE[key] = (lT, tbl)
                    return lT, tbl
        except Exception:
            pass

    master = _get_continuum_master(data_dir)
    nT = len(CONT_LOGT_GRID)
    tbl = np.empty((nT, N_CONT_CHANNELS, len(wl_arr)), dtype=np.float32)
    for iT, lT in enumerate(CONT_LOGT_GRID):
        tbl[iT] = master.eval_channels(wl_arr, 10.0 ** float(lT)).astype(np.float32)

    os.makedirs(data_dir, exist_ok=True)
    tmp = cache_path + ".tmp.npz"
    np.savez(tmp, logT_grid=CONT_LOGT_GRID, cont_table=tbl)
    os.replace(tmp, cache_path)
    print(f"[Physics] Built modern continuum grid cache ({tbl.nbytes / 1e6:.1f} MB) -> {os.path.basename(cache_path)}")
    _CONT_GRID_CACHE[key] = (CONT_LOGT_GRID, tbl)
    return CONT_LOGT_GRID, tbl


if __name__ == "__main__":
    from .abundances import ATOMIC_WEIGHTS
    from .eos_chemistry import MOLECULE_SPECS

    d = ensure_physics_files()
    lt0, dlt, Ua, ip1, ip2, lkp, eint, d0 = get_statmech_tables(MOLECULE_SPECS, ATOMIC_WEIGHTS, d)
    sh = get_stehle_hutcheon_tables(d)
    master = _get_continuum_master(d)
    wl_probe = np.array([121.567, 210.0, 251.5, 486.1, 656.3, 1650.0, 2200.0, 5000.0], dtype=np.float64)
    ch_5000 = master.eval_channels(wl_probe, 5000.0)
    ch_2800 = master.eval_channels(wl_probe, 2800.0)
    idx_c3 = [m.name for m in MOLECULE_SPECS].index("C3")
    i3000 = int(round((math.log(3000.0) - lt0) / dlt))
    print(f"[Verify] Statmech loaded: U_atom{Ua.shape}, mols={lkp.shape[1]}, C3 lnKp(3000K)={lkp[i3000, idx_c3]:.3f}, D0(C3)={d0[idx_c3]:.3f} eV")
    print(f"[Verify] SH99 loaded: {len(sh['n_lo'])} transitions, flat profile len={len(sh['ln_prof_flat']):,}")
    print(f"[Verify] Metal bf at 210 nm, 5000 K (FeI, AlI, MgI, SiI): {ch_5000[15,1]:.3e}, {ch_5000[11,1]:.3e}, {ch_5000[10,1]:.3e}, {ch_5000[12,1]:.3e} Mb")
    print(f"[Verify] H- bf at 500 nm, 5000 K: {ch_5000[0,4]:.2f} Mb | CIA H2-H2 at 2200 nm, 2800 K: {ch_2800[25,6]:.3e} e-45 cm^5")
