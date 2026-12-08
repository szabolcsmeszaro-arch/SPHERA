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
  - HITRAN (Abel+ 2011, 2012; Gustafsson & Frommhold 2011) + Borysow (2002)
    collision-induced absorption (H2-H2, H2-He, H2-H, He-H).
  - ExoPhoto (MYTHOS OH, SBYT CH, 2kNigHt NH) & Leiden (H2O) molecular UV
    photodissociation continua.
  - Allard et al. (2016, 2019) / ExoMolOP (Chubb et al. 2021) unified alkali
    resonance doublet wings (Na I D, K I) broadened by H2/He collisions.
  - Barklem, Piskunov & O'Mara (2000a) & Barklem & Aspelund-Johansson (2005)
    ABO neutral-H van der Waals broadening cross-sections (neutral Li-Ni + Fe II / Cr II).
"""

import bz2
import gzip
import hashlib
import math
import os
import re
import shutil
import tempfile
from typing import Dict, List, Optional, Tuple
import numpy as np
import requests

from .constants import C2_CM_K, C_LIGHT, EV_TO_ERG, H_PLANCK, K_BOLTZ, M_U, PI, RYD_EV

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
_LEIDEN_H2O_URL = "https://home.strw.leidenuniv.nl/~ewine/photo/data/photo_data/cross_sections/H2O/H2O_0.1nm.txt"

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
    "H2-He_2011.cia": _HITRAN_CIA_BASE + "H2-He_2011.cia",
    "H2-H_2011.cia": _HITRAN_CIA_BASE + "H2-H_2011.cia",
    "He-H_2011.cia": _HITRAN_CIA_BASE + "He-H_2011.cia",
    "H2O_0.1nm.txt": _LEIDEN_H2O_URL,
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
    (28, 0, 28, 21.0, ((7.214, 0.426, 5.0, 14.0, 2.5),)),                                 # Ni I a^1D g=5
    (20, 1, 19, 2.0, ((10.179, 1.693, 10.0, 6.0, 2.5),)),                                 # Ca II
    (26, 1, 25, 30.0, ((15.887, 0.300, 28.0, 7.0, 2.5), (15.140, 1.047, 20.0, 6.0, 2.5))), # Fe II a^4D g=20
)

N_CONT_CHANNELS = 33
CONT_LOGT_GRID = np.linspace(2.3, 4.7, 33, dtype=np.float64)  # ~199.5 K .. 50,119 K (step 0.075 dex)

_EXOPHOTO_WL_MAX_NM = 2000.0
_EXOPHOTO_OH_TEMPS: Tuple[int, ...] = (
    100, 300, 600, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 6000, 7000, 7900
)
_EXOPHOTO_CH_TEMPS: Tuple[int, ...] = (
    100, 300, 600, 1000, 1500, 2000, 2400, 2800, 3200, 3600, 4000, 4500, 5000, 5500, 10000
)
_EXOPHOTO_NH_TEMPS: Tuple[int, ...] = (
    100, 300, 600, 1000, 1500, 2000, 2400, 2800, 3200, 3600, 4000, 4500, 5000, 6000, 8000, 10000
)

_EXOMOL_ALLARD_NA_URL = (
    "https://www.exomol.com/db/Na/23Na/Kurucz-Na/"
    "23Na__Kurucz-Na.R15000_0.3-50mu.xsec.TauREx.h5.gz"
)
_EXOMOL_ALLARD_K_URL = (
    "https://www.exomol.com/db/K/39K/Kurucz-K/"
    "39K__Kurucz-K.R15000_0.3-50mu.xsec.TauREx.h5.gz"
)
# Intact Allard (2016) K-H2 temperature knots in ExoMolOP 39K__Kurucz-K
# (excludes intermediate rows 1100-1400, 1600-1900, 2200-2800 K where the blue wing drops by ~1e5).
_ALLARD_K_CLEAN_TEMPS: Tuple[float, ...] = (
    100.0, 200.0, 300.0, 400.0, 500.0, 600.0,
    1000.0, 1500.0, 2000.0, 3000.0, 3200.0, 3400.0,
)

_BARKLEM_PUBLIC_RAW = "https://raw.githubusercontent.com/barklem/public-data/master/"
_BARKLEM_ABO_FILES: Tuple[Tuple[str, str, str], ...] = (
    ("barklem2000_hlist.dat", _BARKLEM_PUBLIC_RAW + "broadening-neutrals/hlist", "Barklem+ (2000) ABO neutral lines"),
    ("barklem2005_fe2_vdw.dat", _BARKLEM_PUBLIC_RAW + "broadening-ionised/fe2_vdw_vald", "Barklem & Aspelund-Johansson (2005) ABO Fe II"),
    ("barklem2007_cr2_vdw.dat", _BARKLEM_PUBLIC_RAW + "broadening-ionised/cr2_vdw_vald", "Barklem (2007) ABO Cr II"),
)

_ROMAN = ("I", "II", "III")
_STATMECH_CACHE = None
_SH_CACHE = None
_MOL_PHOTO_CACHE = None
_ALLARD_ALKALI_CACHE = None
_BARKLEM_ABO_CACHE = None
_CONT_MASTER_CACHE = None
_CONT_GRID_CACHE: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray]] = {}
_CONT_GRID_WL_CACHE: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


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
    lnT_grid = np.linspace(math.log(50.0), math.log(100000.0), 301, dtype=np.float64)
    T_grid = np.exp(lnT_grid)
    lnT_min = float(lnT_grid[0])
    lnT_step = float(lnT_grid[1] - lnT_grid[0])
    kT_vec = K_BOLTZ * T_grid
    inv_kT_ev = EV_TO_ERG / kT_vec
    k_ev_k = K_BOLTZ / EV_TO_ERG
    ln10 = math.log(10.0)
    n_mol = len(molecule_specs)

    v2_path = os.path.join(data_dir, "compiled_statmech_v2.npz")
    if not HAS_H5PY and os.path.exists(v2_path):
        with np.load(v2_path) as npz:
            if int(npz["n_mol"]) != n_mol:
                raise ImportError("h5py is required to rebuild modern atomic/molecular partition functions.")
            U_atom = np.ascontiguousarray(npz["U_atom"], dtype=np.float64)
            ip1_ev = np.ascontiguousarray(npz["ip1_ev"], dtype=np.float64)
            ip2_ev = np.ascontiguousarray(npz["ip2_ev"], dtype=np.float64)
            mol_ln_kp = np.ascontiguousarray(npz["mol_ln_kp"], dtype=np.float64)
            mol_eint = np.ascontiguousarray(npz["mol_eint"], dtype=np.float64)
            mol_d0 = np.ascontiguousarray(npz["mol_d0"], dtype=np.float64)
        temps_bc, bc_logKp = _parse_bc_table(
            os.path.join(data_dir, "BarklemCollet2016-equilibrium_constants.dat"),
            transform_fn=lambda x: x + 1.0,
        )
        if "C2" in bc_logKp:
            bc_logKp["C2"] = bc_logKp["C2"] + (math.log10(math.e) / (k_ev_k * temps_bc)) * (6.371 - 6.240)
            for mi, spec in enumerate(molecule_specs):
                if spec.name == "C2":
                    mol_d0[mi] = 6.240
        mask_bc = temps_bc >= 10.0
        T_bc = temps_bc[mask_bc]
        lnT_bc = np.log(T_bc)
        for mi, spec in enumerate(molecule_specs):
            bc_name = "HS" if spec.name == "SH" else spec.name
            if spec.total_atoms == 2 and bc_name in bc_logKp:
                d0_val = float(mol_d0[mi])
                lnK_src = bc_logKp[bc_name][mask_bc] * ln10
                lnK_red_bc = lnK_src + d0_val / (k_ev_k * T_bc)
                lnK_red_out = np.interp(lnT_grid, lnT_bc, lnK_red_bc)
                if lnT_grid[-1] > lnT_bc[-1]:
                    slope_hi = (lnK_red_bc[-1] - lnK_red_bc[-2]) / (lnT_bc[-1] - lnT_bc[-2])
                    hi = lnT_grid > lnT_bc[-1]
                    lnK_red_out[hi] = lnK_red_bc[-1] + slope_hi * (lnT_grid[hi] - lnT_bc[-1])
                mol_ln_kp[:, mi] = lnK_red_out - d0_val * inv_kT_ev
        h_spec = hashlib.sha1()
        h_spec.update(",".join(s.name for s in molecule_specs).encode("ascii"))
        h_spec.update(np.ascontiguousarray(atomic_weights[:93], dtype=np.float64).tobytes())
        spec_sig = h_spec.hexdigest()[:16]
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
            spec_sig=np.array(spec_sig),
        )
        os.replace(tmp, cache_path)
        print(f"[Physics] Upgraded modern statmech cache -> {cache_path}")
        return

    if not HAS_H5PY:
        raise ImportError("h5py is required to load modern atomic/molecular partition functions.")
    ensure_physics_files(data_dir)

    # 1) Atomic partition functions (ln(T) knots in partition_funcs.h5)
    U_atom = np.ones((len(lnT_grid), 93, 3), dtype=np.float64)
    with h5py.File(os.path.join(data_dir, "partition_funcs.h5"), "r") as pf_h5:
        pf_lnT0 = float(pf_h5["logT_min"][()])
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
    if "C2" in bc_logKp:
        bc_logKp["C2"] = bc_logKp["C2"] + (math.log10(math.e) / (k_ev_k * temps_bc)) * (6.371 - 6.240)

    # Mask valid T >= 10 K for interpolation (column 0 at T = 1e-5 K gives exact D0)
    mask_bc = temps_bc >= 10.0
    T_bc = temps_bc[mask_bc]
    lnT_bc = np.log(T_bc)
    mask_qbc = temps_qbc >= 10.0

    # 4) Polyatomic partition functions & atomization energies
    atom_e_ev: Dict[str, float] = {}
    with open(os.path.join(data_dir, "atomization_energies.csv"), "r", encoding="utf-8") as f:
        f.readline()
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

    mol_ln_kp = np.empty((len(lnT_grid), n_mol), dtype=np.float64)
    mol_eint = np.empty((len(lnT_grid), n_mol), dtype=np.float64)
    mol_d0 = np.empty(n_mol, dtype=np.float64)

    prefac_trans = 1.5 * np.log(2.0 * PI * M_U * kT_vec / (H_PLANCK * H_PLANCK)) + np.log(kT_vec)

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
            lnK_red_bc = lnK_src + d0_val / (k_ev_k * T_bc)
            lnK_red_out = np.interp(lnT_grid, lnT_bc, lnK_red_bc)
            if lnT_grid[-1] > lnT_bc[-1]:
                # High-T extrapolation smoothly on reduced lnKp(T) + D0/(kT)
                slope_hi = (lnK_red_bc[-1] - lnK_red_bc[-2]) / (lnT_bc[-1] - lnT_bc[-2])
                hi = lnT_grid > lnT_bc[-1]
                lnK_red_out[hi] = lnK_red_bc[-1] + slope_hi * (lnT_grid[hi] - lnT_bc[-1])
            mol_ln_kp[:, mi] = lnK_red_out - d0_val * inv_kT_ev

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
            # Exact ExoMol AtLast state sum (g_ns = 1) + ATcT v1.228 D0 = 13.678452 eV
            lnQ_out, e_int = _interp_lnQ_extrap(c3_T, c3_Q)
            d0_ev = (3.0 * 711.370 - 814.34) / 96.48533212331002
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

    h_spec = hashlib.sha1()
    h_spec.update(",".join(s.name for s in molecule_specs).encode("ascii"))
    h_spec.update(np.ascontiguousarray(atomic_weights[:93], dtype=np.float64).tobytes())
    spec_sig = h_spec.hexdigest()[:16]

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
        spec_sig=np.array(spec_sig),
    )
    os.replace(tmp, cache_path)
    print(f"[Physics] Built modern statmech cache -> {cache_path}")


def get_statmech_tables(molecule_specs, atomic_weights: np.ndarray, data_dir: str = DEFAULT_PHYSICS_DIR):
    """Return compiled modern statmech tables: ``(lnT_min, lnT_step, U_atom, ip1, ip2, mol_ln_kp, mol_eint, mol_d0)``."""
    global _STATMECH_CACHE
    if _STATMECH_CACHE is not None:
        return _STATMECH_CACHE

    h_spec = hashlib.sha1()
    h_spec.update(",".join(s.name for s in molecule_specs).encode("ascii"))
    h_spec.update(np.ascontiguousarray(atomic_weights[:93], dtype=np.float64).tobytes())
    spec_sig = h_spec.hexdigest()[:16]

    cache_path = os.path.join(data_dir, "compiled_statmech_v3.npz")
    need_build = not os.path.exists(cache_path)
    if not need_build:
        try:
            with np.load(cache_path) as npz:
                if "spec_sig" in npz:
                    if str(npz["spec_sig"].item()) != spec_sig:
                        need_build = True
                elif HAS_H5PY or int(npz["n_mol"]) != len(molecule_specs):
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
def _fill_sh99_missing_cells(data: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Fill missing (ln_prof <= -690 or lam <= 0) (ne, T) cells in SH99 tables via nearest valid neighbor."""
    n_trans = len(data["n_lo"])
    ln_prof_flat = np.array(data["ln_prof_flat"], dtype=np.float64, copy=True)
    lam_nm_flat = np.array(data["lam_nm_flat"], dtype=np.float64, copy=True)
    for it in range(n_trans):
        nT = int(data["temps_len"][it])
        nNe = int(data["nes_len"][it])
        nX = int(data["dnu_len"][it])
        l_off = int(data["lam_off"][it])
        p_off = int(data["prof_off"][it])
        sub_lam = lam_nm_flat[l_off : l_off + nNe * nT].reshape(nNe, nT)
        sub_p = ln_prof_flat[p_off : p_off + nX * nNe * nT].reshape(nX, nNe, nT)
        valid = (sub_lam > 0.0) & (np.max(sub_p, axis=0) > -690.0) & np.all(np.isfinite(sub_p), axis=0)
        if np.all(valid):
            continue
        vj, vi = np.nonzero(valid)
        if len(vj) == 0:
            continue
        bj, bi = np.nonzero(~valid)
        scale_j = max(float(nNe - 1), 1.0)
        scale_i = max(float(nT - 1), 1.0)
        for j, i in zip(bj, bi):
            d2 = ((vj - j) / scale_j) ** 2 + ((vi - i) / scale_i) ** 2
            best = int(np.argmin(d2))
            sj, si = int(vj[best]), int(vi[best])
            sub_p[:, j, i] = sub_p[:, sj, si]
            if sub_lam[j, i] <= 0.0:
                sub_lam[j, i] = sub_lam[sj, si]
    out = dict(data)
    out["ln_prof_flat"] = np.ascontiguousarray(ln_prof_flat)
    out["lam_nm_flat"] = np.ascontiguousarray(lam_nm_flat)
    return out


def get_stehle_hutcheon_tables(data_dir: str = DEFAULT_PHYSICS_DIR) -> Dict[str, np.ndarray]:
    """Load and pack Stehle & Hutcheon (1999) Lyman/Balmer/Paschen tables for Numba."""
    global _SH_CACHE
    if _SH_CACHE is not None:
        return _SH_CACHE

    cache_v2 = os.path.join(data_dir, "compiled_stehle_hutcheon_v2.npz")
    cache_v1 = os.path.join(data_dir, "compiled_stehle_hutcheon_v1.npz")
    if not os.path.exists(cache_v2):
        if os.path.exists(cache_v1):
            with np.load(cache_v1) as npz:
                raw_v1 = {k: np.ascontiguousarray(npz[k]) for k in npz.files}
            packed = _fill_sh99_missing_cells(raw_v1)
            tmp = cache_v2 + ".tmp.npz"
            np.savez(tmp, **packed)
            os.replace(tmp, cache_v2)
            print(f"[Physics] Upgraded Stehle & Hutcheon (1999) H-line cache -> {cache_v2}")
            _SH_CACHE = packed
            return _SH_CACHE

        if not HAS_H5PY:
            raise ImportError("h5py is required to load Stehle-Hutchson hydrogen profiles.")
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

        raw_dict = {
            "n_lo": np.array(n_lo_list, dtype=np.int32),
            "n_up": np.array(n_up_list, dtype=np.int32),
            "log_gf": np.array(log_gf_list, dtype=np.float64),
            "temps_off": np.array(temps_off, dtype=np.int32),
            "temps_len": np.array(temps_len, dtype=np.int32),
            "nes_off": np.array(nes_off, dtype=np.int32),
            "nes_len": np.array(nes_len, dtype=np.int32),
            "dnu_off": np.array(dnu_off, dtype=np.int32),
            "dnu_len": np.array(dnu_len, dtype=np.int32),
            "lam_off": np.array(lam_off, dtype=np.int64),
            "prof_off": np.array(prof_off, dtype=np.int64),
            "temps_flat": np.concatenate(temps_chunks),
            "ln_nes_flat": np.log(np.concatenate(nes_chunks)),
            "ln_dnu_flat": np.concatenate(dnu_chunks),
            "lam_nm_flat": np.concatenate(lam_chunks),
            "ln_prof_flat": np.concatenate(prof_chunks),
        }
        packed = _fill_sh99_missing_cells(raw_dict)
        tmp = cache_v2 + ".tmp.npz"
        np.savez(tmp, **packed)
        os.replace(tmp, cache_v2)
        print(f"[Physics] Packed Stehle & Hutcheon (1999) H-line cache -> {cache_v2}")

    with np.load(cache_v2) as npz:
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
    ntot = np.zeros(31, dtype=np.int32)
    ph1 = np.zeros((7, 31, 31, 8), dtype=np.float64)
    ph2 = np.zeros((8, 31, 31), dtype=np.float64)

    for stmt in joined:
        up = stmt.upper()
        if not up.startswith("DATA"):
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
    return l_sh, ntot, ph1, ph2


def _eval_phfit2_sigma_mb(nz: int, ne: int, e_ev: np.ndarray, ph_data) -> np.ndarray:
    """Vectorized evaluation of Verner (1996) total ground-state cross-section [Mb]."""
    l_sh, ntot, ph1, ph2 = ph_data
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
    return arr


def _parse_borysow_cia(path: str):
    """Load Borysow (2002) H2-H2 CIA log10(cm^5) table from absorption_H2_CIA.jl."""
    with open(path, "r", encoding="utf-8") as f:
        txt = f.read()
    t_grid = np.arange(1000.0, 7000.1, 1000.0, dtype=np.float64)
    wn_grid = np.arange(0.0, 20000.1, 250.0, dtype=np.float64)
    # Return log10(cm^5) for smooth log-linear temperature/wavenumber interpolation
    h2h2_raw = _parse_julia_matrix(txt, "H2H2_table")
    return wn_grid, t_grid, h2h2_raw


def _parse_hitran_cia(path: str):
    """Parse HITRAN .cia blocks with binary float64 .npz caching into sorted temperature blocks."""
    src_size = int(os.path.getsize(path))
    cache_npz = path + ".cache_v1.npz"
    if os.path.exists(cache_npz):
        try:
            with np.load(cache_npz) as npz:
                if int(npz["src_size"]) == src_size:
                    temps = np.ascontiguousarray(npz["temps"], dtype=np.float64)
                    blk_t = np.ascontiguousarray(npz["block_t_idx"], dtype=np.int32)
                    blk_wid = np.ascontiguousarray(npz["block_wn_id"], dtype=np.int32)
                    blk_aoff = np.ascontiguousarray(npz["block_ab_off"], dtype=np.int64)
                    blk_len = np.ascontiguousarray(npz["block_len"], dtype=np.int32)
                    wn_offs = np.ascontiguousarray(npz["wn_offs"], dtype=np.int64)
                    wn_lens = np.ascontiguousarray(npz["wn_lens"], dtype=np.int32)
                    wn_pool = np.ascontiguousarray(npz["wn_pool"], dtype=np.float64)
                    ab_pool = np.ascontiguousarray(npz["ab_pool"], dtype=np.float64)
                    out_list: List[Tuple[float, List[Tuple[np.ndarray, np.ndarray]]]] = [
                        (float(t), []) for t in temps
                    ]
                    for bi in range(len(blk_t)):
                        ti = int(blk_t[bi])
                        wi = int(blk_wid[bi])
                        wo = int(wn_offs[wi])
                        wl = int(wn_lens[wi])
                        ao = int(blk_aoff[bi])
                        al = int(blk_len[bi])
                        out_list[ti][1].append((wn_pool[wo : wo + wl], ab_pool[ao : ao + al]))
                    return out_list
        except Exception:
            pass

    by_T: Dict[float, List[Tuple[np.ndarray, np.ndarray]]] = {}
    with open(path, "r", encoding="ascii", errors="replace") as f:
        while True:
            hdr = f.readline()
            if not hdr:
                break
            if len(hdr.strip()) < 20:
                continue
            # HITRAN fixed-header: pair[0:20], nu_min[20:30], nu_max[30:40], n_pts[40:47], T_K[47:54]
            toks = hdr[20:].split()
            n_pts = int(toks[2])
            T_k = float(toks[3])
            chunk = [f.readline() for _ in range(n_pts)]
            vals = np.fromstring("".join(chunk), dtype=np.float64, sep=" ")
            if vals.size == 2 * n_pts:
                wn = np.ascontiguousarray(vals[0::2], dtype=np.float64)
                ab = np.maximum(vals[1::2], 0.0)
            else:
                wn = np.empty(n_pts, dtype=np.float64)
                ab = np.empty(n_pts, dtype=np.float64)
                for j, ln in enumerate(chunk):
                    p = ln.split()
                    wn[j] = float(p[0])
                    ab[j] = max(float(p[1]), 0.0)
            by_T.setdefault(round(T_k, 3), []).append((wn, ab))

    temps_sorted = sorted(by_T.keys())
    wn_map: Dict[Tuple[int, float, float, bytes], int] = {}
    wn_chunks: List[np.ndarray] = []
    wn_offs_l: List[int] = []
    wn_lens_l: List[int] = []
    wn_cur = 0

    ab_chunks: List[np.ndarray] = []
    blk_t_l: List[int] = []
    blk_wid_l: List[int] = []
    blk_aoff_l: List[int] = []
    blk_len_l: List[int] = []
    ab_cur = 0

    result: List[Tuple[float, List[Tuple[np.ndarray, np.ndarray]]]] = []
    for ti, t_val in enumerate(temps_sorted):
        b_list = by_T[t_val]
        result.append((t_val, b_list))
        for wn, ab in b_list:
            w_key = (len(wn), float(wn[0]), float(wn[-1]), wn.tobytes() if len(wn) <= 64 else wn[::max(1, len(wn)//32)].tobytes())
            wid = wn_map.get(w_key)
            if wid is not None:
                # Confirm exact match against stored chunk to guard against hash collisions
                wo = wn_offs_l[wid]
                if len(wn_chunks[wid]) != len(wn) or not np.array_equal(wn_chunks[wid], wn):
                    wid = None
            if wid is None:
                wid = len(wn_chunks)
                wn_map[w_key] = wid
                wn_chunks.append(wn)
                wn_offs_l.append(wn_cur)
                wn_lens_l.append(len(wn))
                wn_cur += len(wn)
            blk_t_l.append(ti)
            blk_wid_l.append(wid)
            blk_aoff_l.append(ab_cur)
            blk_len_l.append(len(ab))
            ab_chunks.append(ab)
            ab_cur += len(ab)

    tmp = cache_npz + ".tmp.npz"
    np.savez(
        tmp,
        src_size=np.array(src_size, dtype=np.int64),
        temps=np.array(temps_sorted, dtype=np.float64),
        block_t_idx=np.array(blk_t_l, dtype=np.int32),
        block_wn_id=np.array(blk_wid_l, dtype=np.int32),
        block_ab_off=np.array(blk_aoff_l, dtype=np.int64),
        block_len=np.array(blk_len_l, dtype=np.int32),
        wn_offs=np.array(wn_offs_l, dtype=np.int64),
        wn_lens=np.array(wn_lens_l, dtype=np.int32),
        wn_pool=np.concatenate(wn_chunks) if wn_chunks else np.zeros(0, dtype=np.float64),
        ab_pool=np.concatenate(ab_chunks) if ab_chunks else np.zeros(0, dtype=np.float64),
    )
    os.replace(tmp, cache_npz)
    return result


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


def _stream_exophoto_slice(
    session: requests.Session,
    url: str,
    wl_max_nm: float = _EXOPHOTO_WL_MAX_NM,
) -> Tuple[np.ndarray, np.ndarray]:
    """Stream an ExoPhoto .photo or .photo.bz2 slice up to ``wl_max_nm`` [nm]."""
    wls: List[float] = []
    sigs: List[float] = []
    is_bz2 = url.endswith(".bz2")
    with session.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        if not is_bz2:
            for ln in r.iter_lines(decode_unicode=True):
                if not ln:
                    continue
                p = ln.split()
                if len(p) >= 2:
                    try:
                        w = float(p[0])
                        sg = float(p[1])
                    except ValueError:
                        continue
                    wls.append(w)
                    sigs.append(sg)
                    if w > wl_max_nm:
                        break
        else:
            dec = bz2.BZ2Decompressor()
            rem = ""
            done = False
            for chunk in r.iter_content(chunk_size=65536):
                if not chunk:
                    continue
                txt = rem + dec.decompress(chunk).decode("ascii", errors="replace")
                lns = txt.split("\n")
                rem = lns[-1]
                for ln in lns[:-1]:
                    p = ln.split()
                    if len(p) >= 2:
                        try:
                            w = float(p[0])
                            sg = float(p[1])
                        except ValueError:
                            continue
                        wls.append(w)
                        sigs.append(sg)
                        if w > wl_max_nm:
                            done = True
                            break
                if done:
                    break
            if not done and rem:
                p = rem.split()
                if len(p) >= 2:
                    try:
                        w = float(p[0])
                        sg = float(p[1])
                        if w <= wl_max_nm + 1.0:
                            wls.append(w)
                            sigs.append(sg)
                    except ValueError:
                        pass
    return np.asarray(wls, dtype=np.float64), np.asarray(sigs, dtype=np.float64)


def _parse_leiden_photo_txt(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Parse Leiden 0.1 nm photoabsorption text table -> (wl_nm, sigma_cm2)."""
    wls: List[float] = []
    sigs: List[float] = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for ln in f:
            s = ln.strip()
            if not s or s.startswith("#"):
                continue
            p = s.split()
            if len(p) >= 2:
                try:
                    wls.append(float(p[0]))
                    sigs.append(max(float(p[1]), 0.0))
                except ValueError:
                    continue
    wl_arr = np.asarray(wls, dtype=np.float64)
    sig_arr = np.asarray(sigs, dtype=np.float64)
    ord_i = np.argsort(wl_arr)
    return wl_arr[ord_i], sig_arr[ord_i]


def get_mol_photodiss_tables(data_dir: str = DEFAULT_PHYSICS_DIR) -> Dict[str, np.ndarray]:
    """Load or compile ExoPhoto (OH, CH, NH) + Leiden (H2O) UV photodissociation tables."""
    global _MOL_PHOTO_CACHE
    if _MOL_PHOTO_CACHE is not None:
        return _MOL_PHOTO_CACHE

    cache_path = os.path.join(data_dir, "compiled_mol_photodiss_v1.npz")
    if os.path.exists(cache_path):
        try:
            with np.load(cache_path) as npz:
                out = {k: np.ascontiguousarray(npz[k]) for k in npz.files}
            if all(k in out for k in ("wl_nm", "T_oh", "ln_oh", "T_ch", "ln_ch", "T_nh", "ln_nh", "h2o_wl", "h2o_sig_mb")):
                _MOL_PHOTO_CACHE = out
                return out
        except Exception:
            pass

    ensure_physics_files(data_dir)
    wl_grid = np.round(np.arange(82.8, _EXOPHOTO_WL_MAX_NM + 1.0e-6, 0.1), 1).astype(np.float64)
    n_wl = len(wl_grid)
    ln_floor = math.log(1.0e-35)

    sess = requests.Session()
    sess.headers["User-Agent"] = "Mozilla/5.0 (compatible; SPHERA/2.0; +https://www.exomol.com)"

    def _compile_exophoto(
        mol_label: str,
        temps: Tuple[int, ...],
        url_tmpl: str,
    ) -> Tuple[np.ndarray, np.ndarray]:
        t_arr = np.asarray(temps, dtype=np.float64)
        ln_grid = np.full((n_wl, len(temps)), ln_floor, dtype=np.float32)
        for j, t_val in enumerate(temps):
            w_s, sg_cm2 = _stream_exophoto_slice(sess, url_tmpl.format(T=t_val), wl_max_nm=_EXOPHOTO_WL_MAX_NM)
            sig_interp = np.zeros(n_wl, dtype=np.float64)
            valid = (wl_grid >= w_s[0]) & (wl_grid <= w_s[-1])
            if np.any(valid):
                sig_interp[valid] = np.interp(wl_grid[valid], w_s, np.maximum(sg_cm2, 0.0))
            sig_mb = sig_interp * 1.0e18
            ln_grid[:, j] = np.log(np.maximum(sig_mb, 1.0e-35)).astype(np.float32)
        print(f"[Physics] Compiled ExoPhoto {mol_label} ({len(temps)} T knots, {wl_grid[0]:.1f}-{wl_grid[-1]:.1f} nm).")
        return t_arr, np.ascontiguousarray(ln_grid)

    t_oh, ln_oh = _compile_exophoto(
        "OH (MYTHOS)",
        _EXOPHOTO_OH_TEMPS,
        "https://www.exomol.com/db/OH/16O-1H/photo-MYTHOS/16O-1H__photo-MYTHOS__82.8-2000.0__{T:04d}__0__0.1.photo",
    )
    t_ch, ln_ch = _compile_exophoto(
        "CH (SBYT)",
        _EXOPHOTO_CH_TEMPS,
        "https://www.exomol.com/db/CH/12C-1H/photo-SBYT/12C-1H__photo-SBYT__90.0-1000000.0__{T:05d}__0__0.1.photo.bz2",
    )
    t_nh, ln_nh = _compile_exophoto(
        "NH (2kNigHt)",
        _EXOPHOTO_NH_TEMPS,
        "https://www.exomol.com/db/NH/14N-1H/photo-2kNigHt/14N-1H__photo-2kNigHt__91.2-1000000__{T:05d}K__0bar__0.1.photo.bz2",
    )

    h2o_wl, h2o_sig_cm2 = _parse_leiden_photo_txt(os.path.join(data_dir, "H2O_0.1nm.txt"))
    h2o_sig_mb = np.ascontiguousarray(h2o_sig_cm2 * 1.0e18, dtype=np.float64)
    print(f"[Physics] Loaded Leiden H2O UV photoabsorption ({len(h2o_wl)} pts, {h2o_wl[0]:.1f}-{h2o_wl[-1]:.1f} nm).")

    out = {
        "wl_nm": wl_grid,
        "T_oh": t_oh,
        "ln_oh": ln_oh,
        "T_ch": t_ch,
        "ln_ch": ln_ch,
        "T_nh": t_nh,
        "ln_nh": ln_nh,
        "h2o_wl": np.ascontiguousarray(h2o_wl, dtype=np.float64),
        "h2o_sig_mb": h2o_sig_mb,
    }
    os.makedirs(data_dir, exist_ok=True)
    tmp = cache_path + ".tmp.npz"
    np.savez(tmp, **out)
    os.replace(tmp, cache_path)
    _MOL_PHOTO_CACHE = out
    return out


def _download_atomic_file(url: str, dest: str, label: str) -> None:
    """Download a remote physics file atomically if missing or empty."""
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    part = dest + ".part"
    sess = requests.Session()
    sess.headers["User-Agent"] = "Mozilla/5.0 (compatible; SPHERA/2.0)"
    print(f"[Physics] Downloading {label} -> {dest}")
    with sess.get(url, stream=True, timeout=300) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        dl = 0
        last_pct = -20
        with open(part, "wb") as fh:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                fh.write(chunk)
                dl += len(chunk)
                if total > 0:
                    pct = int(100 * dl / total)
                    if pct >= last_pct + 20:
                        last_pct = pct
                        print(f"[Physics]   {os.path.basename(dest)}: {pct}% ({dl / 1e6:.1f}/{total / 1e6:.1f} MB)")
    os.replace(part, dest)


def _strip_excited_alkali_spikes(
    wl_nm: np.ndarray,
    ln_xsec: np.ndarray,
    core_lo: float,
    core_hi: float,
    win_pix: int = 221,
) -> np.ndarray:
    """Strip narrow excited Kurucz lines outside the resonance core while preserving Allard wings/satellites."""
    try:
        from scipy.ndimage import median_filter

        ln_med = median_filter(ln_xsec, size=(1, 1, win_pix), mode="nearest")
    except ImportError:
        pad = win_pix // 2
        padded = np.pad(ln_xsec, ((0, 0), (0, 0), (pad, pad)), mode="edge")
        views = np.lib.stride_tricks.sliding_window_view(padded, win_pix, axis=2)
        ln_med = np.median(views, axis=-1).astype(ln_xsec.dtype)

    ramp_nm = 1.0
    blend = np.ones_like(wl_nm, dtype=np.float64)
    in_core = (wl_nm >= core_lo) & (wl_nm <= core_hi)
    blend[in_core] = 0.0
    m_lo = (wl_nm >= core_lo - ramp_nm) & (wl_nm < core_lo)
    if np.any(m_lo):
        u = (core_lo - wl_nm[m_lo]) / ramp_nm
        blend[m_lo] = 0.5 * (1.0 - np.cos(math.pi * u))
    m_hi = (wl_nm > core_hi) & (wl_nm <= core_hi + ramp_nm)
    if np.any(m_hi):
        u = (wl_nm[m_hi] - core_hi) / ramp_nm
        blend[m_hi] = 0.5 * (1.0 - np.cos(math.pi * u))

    clipped = np.minimum(ln_xsec, ln_med)
    b3 = blend[None, None, :].astype(np.float32)
    return ((1.0 - b3) * ln_xsec + b3 * clipped).astype(np.float32)


def _extract_allard_alkali_h5(
    gz_path: str,
    wl_lo: float,
    wl_hi: float,
    core_lo: float,
    core_hi: float,
    keep_temps: Optional[Tuple[float, ...]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unpack an ExoMolOP TauREx .h5.gz slice, isolate resonance profile, and return (T, logP_cgs, wl_nm, ln_xsec)."""
    if not HAS_H5PY:
        raise ImportError("h5py is required to unpack ExoMolOP alkali .h5.gz files.")
    data_dir = os.path.dirname(os.path.abspath(gz_path))
    fd, tmp_h5 = tempfile.mkstemp(suffix=".h5", dir=data_dir)
    os.close(fd)
    try:
        with gzip.open(gz_path, "rb") as gz_in, open(tmp_h5, "wb") as out_f:
            shutil.copyfileobj(gz_in, out_f, length=4 * 1024 * 1024)
        with h5py.File(tmp_h5, "r") as f:
            p_raw = np.array(f["p"][:], dtype=np.float64)
            p_units = str(f["p"].attrs.get("units", "bar")).lower()
            t_arr = np.array(f["t"][:], dtype=np.float64)
            xsec_ds = f["xsecarr"]
            if "bin_edges" in f:
                edges = np.array(f["bin_edges"][:], dtype=np.float64)
                nu_cm1 = 0.5 * (edges[:-1] + edges[1:]) if len(edges) == xsec_ds.shape[2] + 1 else edges
            elif "wavenumber" in f:
                nu_cm1 = np.array(f["wavenumber"][:], dtype=np.float64)
            else:
                raise KeyError(f"Unknown wavenumber grid key in {gz_path}: {list(f.keys())}")

            p_cgs = p_raw * (10.0 if ("pa" in p_units and "bar" not in p_units) else 1.0e6)
            wl_nm = 1.0e7 / nu_cm1
            rev = wl_nm[0] > wl_nm[-1]
            wl_sorted = wl_nm[::-1] if rev else wl_nm
            mask_wl = (wl_sorted >= wl_lo) & (wl_sorted <= wl_hi)
            sorted_idx = np.flatnonzero(mask_wl)
            if len(sorted_idx) == 0:
                raise ValueError(f"Empty wavelength window [{wl_lo}, {wl_hi}] nm in {gz_path}")
            orig_idx = (len(wl_nm) - 1 - sorted_idx) if rev else sorted_idx
            i0, i1 = int(orig_idx.min()), int(orig_idx.max()) + 1
            raw_slice = np.array(xsec_ds[:, :, i0:i1], dtype=np.float64)
            if rev:
                raw_slice = raw_slice[:, :, ::-1]
                wl_sub = wl_nm[i0:i1][::-1]
            else:
                wl_sub = wl_nm[i0:i1]

        p_ord = np.argsort(p_cgs)
        t_ord = np.argsort(t_arr)
        p_sorted = p_cgs[p_ord]
        t_sorted = t_arr[t_ord]
        data = np.nan_to_num(raw_slice[p_ord][:, t_ord, :], nan=0.0, posinf=0.0, neginf=0.0)

        if keep_temps is not None:
            kt = np.asarray(keep_temps, dtype=np.float64)
            t_keep = np.array([bool(np.min(np.abs(kt - tv)) < 0.5) for tv in t_sorted], dtype=bool)
            t_sorted = t_sorted[t_keep]
            data = data[:, t_keep, :]

        ln_xsec = np.log(np.maximum(data, 1.0e-38)).astype(np.float32)
        ln_xsec = _strip_excited_alkali_spikes(wl_sub, ln_xsec, core_lo, core_hi, win_pix=221)
        logP = np.log10(np.maximum(p_sorted, 1.0e-30)).astype(np.float64)
        return (
            np.ascontiguousarray(t_sorted, dtype=np.float64),
            np.ascontiguousarray(logP, dtype=np.float64),
            np.ascontiguousarray(wl_sub, dtype=np.float64),
            np.ascontiguousarray(ln_xsec, dtype=np.float32),
        )
    finally:
        if os.path.exists(tmp_h5):
            try:
                os.remove(tmp_h5)
            except OSError:
                pass


def get_allard_alkali_tables(data_dir: str = DEFAULT_PHYSICS_DIR) -> Dict[str, np.ndarray]:
    """Load or compile Allard (2016, 2019) / ExoMolOP Na I D and K I unified resonance wing tables."""
    global _ALLARD_ALKALI_CACHE
    if _ALLARD_ALKALI_CACHE is not None:
        return _ALLARD_ALKALI_CACHE

    cache_path = os.path.join(data_dir, "compiled_allard_alkali_v2.npz")
    req_keys = ("na_T", "na_logP", "na_wl_nm", "na_ln_xsec", "k_T", "k_logP", "k_wl_nm", "k_ln_xsec")
    if os.path.exists(cache_path):
        try:
            with np.load(cache_path) as npz:
                out = {k: np.ascontiguousarray(npz[k]) for k in req_keys if k in npz.files}
            if len(out) == len(req_keys):
                _ALLARD_ALKALI_CACHE = out
                return out
        except Exception:
            pass

    na_gz = os.path.join(data_dir, "23Na__Kurucz-Na.R15000_0.3-50mu.xsec.TauREx.h5.gz")
    k_gz = os.path.join(data_dir, "39K__Kurucz-K.R15000_0.3-50mu.xsec.TauREx.h5.gz")
    _download_atomic_file(_EXOMOL_ALLARD_NA_URL, na_gz, "ExoMolOP 23Na (Allard 2019 wings)")
    _download_atomic_file(_EXOMOL_ALLARD_K_URL, k_gz, "ExoMolOP 39K (Allard 2016 wings)")

    na_T, na_logP, na_wl, na_ln = _extract_allard_alkali_h5(
        na_gz, wl_lo=450.0, wl_hi=1150.0, core_lo=586.5, core_hi=592.3, keep_temps=None
    )
    k_T, k_logP, k_wl, k_ln = _extract_allard_alkali_h5(
        k_gz, wl_lo=600.0, wl_hi=1500.0, core_lo=764.2, core_hi=772.6, keep_temps=_ALLARD_K_CLEAN_TEMPS
    )

    out = {
        "na_T": na_T,
        "na_logP": na_logP,
        "na_wl_nm": na_wl,
        "na_ln_xsec": na_ln,
        "k_T": k_T,
        "k_logP": k_logP,
        "k_wl_nm": k_wl,
        "k_ln_xsec": k_ln,
    }
    os.makedirs(data_dir, exist_ok=True)
    tmp = cache_path + ".tmp.npz"
    np.savez(tmp, **out)
    os.replace(tmp, cache_path)
    print(
        f"[Physics] Compiled Allard alkali wings: Na{na_ln.shape} ({na_wl[0]:.0f}-{na_wl[-1]:.0f} nm), "
        f"K{k_ln.shape} ({k_wl[0]:.0f}-{k_wl[-1]:.0f} nm) -> {os.path.basename(cache_path)}"
    )
    _ALLARD_ALKALI_CACHE = out
    return out


def _abo_air_to_vacuum_nm(wl_air_nm: np.ndarray) -> np.ndarray:
    """Convert air wavelengths (> 200 nm) to vacuum using Birch & Downs (1994)."""
    wl_vac = wl_air_nm.copy()
    m = wl_air_nm > 200.0
    if not np.any(m):
        return wl_vac
    lam = wl_air_nm[m]
    s = 1.0e3 / lam
    s2 = s * s
    n_m1 = 1.0e-8 * (8342.54 + 2406147.0 / (130.0 - s2) + 15998.0 / (38.9 - s2))
    s_vac = 1.0e3 / (lam * (1.0 + n_m1))
    s2_v = s_vac * s_vac
    n_m1 = 1.0e-8 * (8342.54 + 2406147.0 / (130.0 - s2_v) + 15998.0 / (38.9 - s2_v))
    wl_vac[m] = lam * (1.0 + n_m1)
    return wl_vac


def get_barklem_abo_tables(data_dir: str = DEFAULT_PHYSICS_DIR) -> Optional[Dict[str, np.ndarray]]:
    """Load or compile Barklem (2000a, 2005, 2007) ABO neutral-H broadening tables.

    Returns dict with ``(z, ion, wl_vac_nm, e_low_cm1, sigma_a02, alpha)`` or ``None`` if unavailable offline.
    """
    global _BARKLEM_ABO_CACHE
    if _BARKLEM_ABO_CACHE is not None:
        return _BARKLEM_ABO_CACHE

    cache_path = os.path.join(data_dir, "compiled_barklem_abo_v1.npz")
    req_keys = ("z", "ion", "wl_vac_nm", "e_low_cm1", "sigma_a02", "alpha")
    if os.path.exists(cache_path):
        try:
            with np.load(cache_path) as npz:
                out = {k: np.ascontiguousarray(npz[k]) for k in req_keys if k in npz.files}
            if len(out) == len(req_keys) and len(out["wl_vac_nm"]) > 0:
                _BARKLEM_ABO_CACHE = out
                return out
        except Exception:
            pass

    os.makedirs(data_dir, exist_ok=True)
    for fn, url, label in _BARKLEM_ABO_FILES:
        dest = os.path.join(data_dir, fn)
        try:
            _download_atomic_file(url, dest, label)
        except Exception as exc:
            print(f"[Physics] WARNING: Could not obtain {fn} ({exc}); falling back to Kurucz/Unsöld vdW.")
            return None

    z_list: List[int] = []
    ion_list: List[int] = []
    wl_air_list: List[float] = []
    elow_list: List[float] = []
    sig_list: List[float] = []
    alp_list: List[float] = []

    for fn, _, _ in _BARKLEM_ABO_FILES:
        path = os.path.join(data_dir, fn)
        is_hlist = fn == "barklem2000_hlist.dat"
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                parts = s.split()
                try:
                    if is_hlist:
                        sp = float(parts[0])
                        wl_a = float(parts[1])
                        elow = float(parts[6])
                        sig = float(parts[12])
                        alp = float(parts[13])
                    else:
                        sp = float(parts[0])
                        wl_a = float(parts[1])
                        elow = float(parts[4])
                        sig = float(parts[6])
                        alp = float(parts[7])
                except (ValueError, IndexError):
                    continue
                z = int(sp)
                ion = int(round((sp - z) * 100.0))
                if 1 <= z <= 92 and 0 <= ion <= 2 and wl_a > 0.0 and sig > 0.0 and 0.0 <= alp < 1.0:
                    z_list.append(z)
                    ion_list.append(ion)
                    wl_air_list.append(wl_a * 0.1)  # A -> nm
                    elow_list.append(elow)
                    sig_list.append(sig)
                    alp_list.append(alp)

    if not wl_air_list:
        return None

    wl_vac_nm = _abo_air_to_vacuum_nm(np.asarray(wl_air_list, dtype=np.float64))
    out = {
        "z": np.ascontiguousarray(z_list, dtype=np.uint8),
        "ion": np.ascontiguousarray(ion_list, dtype=np.uint8),
        "wl_vac_nm": np.ascontiguousarray(wl_vac_nm, dtype=np.float64),
        "e_low_cm1": np.ascontiguousarray(elow_list, dtype=np.float64),
        "sigma_a02": np.ascontiguousarray(sig_list, dtype=np.float32),
        "alpha": np.ascontiguousarray(alp_list, dtype=np.float32),
    }
    tmp = cache_path + ".tmp.npz"
    np.savez(tmp, **out)
    os.replace(tmp, cache_path)
    print(f"[Physics] Compiled Barklem ABO tables ({len(wl_vac_nm):,} lines) -> {os.path.basename(cache_path)}")
    _BARKLEM_ABO_CACHE = out
    return out


class ModernContinuumMaster:
    """In-memory modern continuum cross-section evaluator (33 independent physical channels)."""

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
            lT1 = float(f["logT_max"][()])
            nu0 = float(f["nu_min"][()])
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
        self.bor_wn, self.bor_T, self.bor_h2h2 = _parse_borysow_cia(
            os.path.join(data_dir, "absorption_H2_CIA.jl")
        )
        self.hit_h2h2 = _parse_hitran_cia(os.path.join(data_dir, "H2-H2_2011.cia"))
        self.hit_h2he = _parse_hitran_cia(os.path.join(data_dir, "H2-He_2011.cia"))
        self.hit_h2h = _parse_hitran_cia(os.path.join(data_dir, "H2-H_2011.cia"))
        self.hit_heh = _parse_hitran_cia(os.path.join(data_dir, "He-H_2011.cia"))

        # 8) ExoPhoto (OH, CH, NH) + Leiden (H2O) UV photodissociation continua
        mp = get_mol_photodiss_tables(data_dir)
        self.mp_wl = mp["wl_nm"]
        self.mp_T_oh = mp["T_oh"]
        self.mp_ln_oh = mp["ln_oh"]
        self.mp_T_ch = mp["T_ch"]
        self.mp_ln_ch = mp["ln_ch"]
        self.mp_T_nh = mp["T_nh"]
        self.mp_ln_nh = mp["ln_nh"]
        self.mp_h2o_wl = mp["h2o_wl"]
        self.mp_h2o_sig_mb = mp["h2o_sig_mb"]

    def eval_channels(self, wl_nm: np.ndarray, T: float) -> np.ndarray:
        """Evaluate all 33 continuum channels at temperature ``T`` [K] on ``wl_nm`` [nm]."""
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

        # Channel 7 intentionally left zero: H I n=7..40 is computed with per-level HM88 w(n) in continuum.py/kernels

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
            pop_gd = min(g_gd / U_val, 1.0)
            pop_exs = [(g_exc / U_val) * math.exp(-min(exc_ev / kT_ev, 500.0)) for _, exc_ev, g_exc, _, _ in exc_edges]
            pop_sum = pop_gd + sum(pop_exs)
            if pop_sum > 1.0:
                renorm = 1.0 / pop_sum
                pop_gd *= renorm
                pop_exs = [p * renorm for p in pop_exs]
            sig_gd = _eval_phfit2_sigma_mb(z, ne_el, e_ev, self.ph_data) * pop_gd
            sig_ex = np.zeros(nLam, dtype=np.float64)
            for (edge_ev, _, _, sig0_mb, pwr), pop in zip(exc_edges, pop_exs):
                m = e_ev >= edge_ev
                if np.any(m):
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
        if T_c >= 500.0:
            T_st = max(min(T_c, float(self.st_T[-1])), float(self.st_T[0]))
            sig_bf = _bilinear_interp_grid(wl_A, T_st, self.st_lam_bf_A, self.st_T, self.st_sig_bf, clamp_y=True, zero_outside_x=True)
            sig_ff = _bilinear_interp_grid(wl_A, T_st, self.st_lam_ff_A, self.st_T, self.st_sig_ff, clamp_y=True, zero_outside_x=True)
            # Log-linear Arrhenius interpolation in 1/T inside Stancil grid; Boltzmann extension below 3150 K
            if T_c >= float(self.st_T[0]):
                inv_T_rev = 1.0 / self.st_T[::-1]
                ln_K_rev = np.log(self.st_K[::-1])
                K_st = math.exp(float(np.interp(1.0 / T_c, inv_T_rev, ln_K_rev)))
            else:
                K_st = float(self.st_K[0]) * ((T_c / self.st_T[0]) ** 1.5) * math.exp(-2.65 / kT_ev + 2.65 / (K_BOLTZ * self.st_T[0] / EV_TO_ERG))
            out[24] = 1.0e39 * (sig_bf / max(K_st, 1.0e-12) + sig_ff) * stim

        # Channels 25..28: HITRAN (Abel+ 2011, 2012; Gustafsson & Frommhold 2011) + Borysow (2002) CIA (1e45 * cm^5)
        if T_c <= 11500.0:
            # 25: H2-H2 (HITRAN Abel+2011 for T<=2500 K, smoothly cosine-blended to log10 Borysow 2002 over 2500..3000 K)
            if T_c <= 8000.0:
                if T_c >= 1000.0:
                    bor_log = _bilinear_interp_grid(
                        wn_cm1, min(T_c, 7000.0), self.bor_wn, self.bor_T, self.bor_h2h2, True, True
                    )
                    in_bor = (wn_cm1 >= self.bor_wn[0]) & (wn_cm1 <= self.bor_wn[-1])
                    bor_22 = np.where(in_bor, (10.0 ** bor_log) * stim, 0.0)
                else:
                    bor_22 = np.zeros(nLam, dtype=np.float64)
                if T_c <= 3000.0:
                    hit_22 = _eval_hitran_cia_blocks(wn_cm1, T_c, self.hit_h2h2)
                    if T_c < 200.0:
                        hit_22 = hit_22 * ((T_c / 200.0) ** 0.5)
                    if T_c <= 2500.0:
                        c22 = np.where((wn_cm1 >= 20.0) & (wn_cm1 <= 10000.0) & (hit_22 > 0.0), hit_22, bor_22)
                    else:
                        w_bor = 0.5 * (1.0 - math.cos(math.pi * (T_c - 2500.0) / 500.0))
                        blend_22 = (1.0 - w_bor) * hit_22 + w_bor * bor_22
                        c22 = np.where((wn_cm1 >= 20.0) & (wn_cm1 <= 10000.0) & (hit_22 > 0.0), blend_22, bor_22)
                else:
                    c22 = bor_22
                out[25] = 1.0e45 * c22

            # 26: H2-He (HITRAN Abel+ 2012, T=200..9900 K, wn=20..20000 cm^-1)
            if T_c <= 10500.0:
                c2he = _eval_hitran_cia_blocks(wn_cm1, T_c, self.hit_h2he)
                if T_c < 200.0:
                    c2he = c2he * ((T_c / 200.0) ** 0.5)
                out[26] = 1.0e45 * c2he

            # 27: H2-H (HITRAN Gustafsson & Frommhold 2011; smoothly taper above max table T ~ 2500 K)
            if T_c <= 10500.0:
                t_max_h2h = float(self.hit_h2h[-1][0]) if self.hit_h2h else 2500.0
                c2h = _eval_hitran_cia_blocks(wn_cm1, min(T_c, t_max_h2h), self.hit_h2h)
                if T_c < 1000.0:
                    c2h = c2h * ((T_c / 1000.0) ** 0.5)
                elif T_c > t_max_h2h:
                    c2h = c2h * ((t_max_h2h / T_c) ** 1.5)
                out[27] = 1.0e45 * c2h

            # 28: He-H (HITRAN Gustafsson & Frommhold 2011, T=1500..11000 K)
            cheh = _eval_hitran_cia_blocks(wn_cm1, T_c, self.hit_heh)
            if T_c < 1500.0:
                cheh = cheh * ((T_c / 1500.0) ** 0.5)
            out[28] = 1.0e45 * cheh

        # Channels 29..32: Molecular UV photodissociation continua (OH, CH, NH, H2O) [Mb * stim]
        if T_c <= 15000.0:
            mp_w_lo = float(self.mp_wl[0])
            mp_w_hi = float(self.mp_wl[-1])
            for ch_idx, t_ax, ln_tbl in (
                (29, self.mp_T_oh, self.mp_ln_oh),
                (30, self.mp_T_ch, self.mp_ln_ch),
                (31, self.mp_T_nh, self.mp_ln_nh),
            ):
                ln_s = _bilinear_interp_grid(
                    wl, T_c, self.mp_wl, t_ax, ln_tbl, clamp_y=True, zero_outside_x=True
                )
                in_b = (wl >= mp_w_lo) & (wl <= mp_w_hi) & (ln_s > -75.0) & np.isfinite(ln_s)
                if np.any(in_b):
                    res_mp = np.zeros(nLam, dtype=np.float64)
                    res_mp[in_b] = np.exp(np.minimum(ln_s[in_b], 80.0)) * stim[in_b]
                    out[ch_idx] = res_mp

            m_w = (wl >= float(self.mp_h2o_wl[0])) & (wl <= float(self.mp_h2o_wl[-1]))
            if np.any(m_w):
                res_w = np.zeros(nLam, dtype=np.float64)
                res_w[m_w] = np.interp(wl[m_w], self.mp_h2o_wl, self.mp_h2o_sig_mb) * stim[m_w]
                out[32] = res_w

        return out


def _get_continuum_master(data_dir: str = DEFAULT_PHYSICS_DIR) -> ModernContinuumMaster:
    global _CONT_MASTER_CACHE
    if _CONT_MASTER_CACHE is None:
        _CONT_MASTER_CACHE = ModernContinuumMaster(data_dir)
    return _CONT_MASTER_CACHE


def evaluate_continuum_channels_from_grid(
    wl_nm: np.ndarray,
    T: float,
    wl_grid_nm: np.ndarray,
    cont_logT_grid: np.ndarray,
    cont_table: np.ndarray,
) -> np.ndarray:
    """Interpolate 33 continuum channels at ``wl_nm`` and ``T`` from a pre-tabulated continuum grid."""
    wl = np.asarray(wl_nm, dtype=np.float64)
    lT_c = math.log10(max(float(T), 100.0))
    nTc = len(cont_logT_grid)
    if nTc <= 1 or lT_c <= cont_logT_grid[0]:
        c0, c1, wT = 0, 0, 0.0
    elif lT_c >= cont_logT_grid[-1]:
        c0, c1, wT = nTc - 1, nTc - 1, 0.0
    else:
        idx = int(np.searchsorted(cont_logT_grid, lT_c)) - 1
        c0 = max(0, min(idx, nTc - 2))
        c1 = c0 + 1
        wT = (lT_c - cont_logT_grid[c0]) / max(cont_logT_grid[c1] - cont_logT_grid[c0], 1.0e-12)
        wT = max(0.0, min(1.0, wT))
    w0 = 1.0 - wT

    if len(wl) == len(wl_grid_nm) and np.allclose(wl, wl_grid_nm, rtol=0.0, atol=1.0e-10):
        v0 = cont_table[c0].astype(np.float64)
        v1 = cont_table[c1].astype(np.float64)
    else:
        n_g = len(wl_grid_nm)
        hi = np.clip(np.searchsorted(wl_grid_nm, wl), 1, max(n_g - 1, 1))
        lo = np.maximum(hi - 1, 0)
        denom = np.where(hi > lo, np.maximum(wl_grid_nm[hi] - wl_grid_nm[lo], 1.0e-12), 1.0)
        fw = np.where(hi > lo, np.clip((wl - wl_grid_nm[lo]) / denom, 0.0, 1.0), 0.0)
        v0 = (1.0 - fw) * cont_table[c0][:, lo].astype(np.float64) + fw * cont_table[c0][:, hi].astype(np.float64)
        v1 = (1.0 - fw) * cont_table[c1][:, lo].astype(np.float64) + fw * cont_table[c1][:, hi].astype(np.float64)

    if c0 == c1:
        return np.ascontiguousarray(v0, dtype=np.float64)
    use_log = (v0 > 0.0) & (v1 > 0.0) & ((v1 > 1.5 * v0) | (v0 > 1.5 * v1))
    out = w0 * v0 + wT * v1
    if np.any(use_log):
        out[use_log] = np.exp(w0 * np.log(v0[use_log]) + wT * np.log(v1[use_log]))
    return np.ascontiguousarray(out, dtype=np.float64)


def _find_cached_continuum_grid(data_dir: str) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Return in-memory or disk-cached ``(wl_grid_nm, cont_logT_grid, cont_table)`` when available."""
    abs_dir = os.path.abspath(data_dir)
    if abs_dir in _CONT_GRID_WL_CACHE:
        return _CONT_GRID_WL_CACHE[abs_dir]
    if not os.path.isdir(abs_dir):
        return None
    cands = [
        os.path.join(abs_dir, fn)
        for fn in os.listdir(abs_dir)
        if fn.startswith("cont_grid_") and fn.endswith(".npz")
    ]
    cands.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    for cand in cands:
        try:
            with np.load(cand) as npz:
                if "wl_grid_nm" in npz.files:
                    wl_g = np.ascontiguousarray(npz["wl_grid_nm"], dtype=np.float64)
                    lT = np.ascontiguousarray(npz["logT_grid"], dtype=np.float64)
                    tbl = np.ascontiguousarray(npz["cont_table"], dtype=np.float32)
                    if tbl.shape == (len(lT), N_CONT_CHANNELS, len(wl_g)):
                        res = (wl_g, lT, tbl)
                        _CONT_GRID_WL_CACHE[abs_dir] = res
                        return res
        except Exception:
            pass
    return None


def evaluate_continuum_channels_at_wl(wl_nm: np.ndarray, T: float, data_dir: str = DEFAULT_PHYSICS_DIR) -> np.ndarray:
    """Evaluate 33 modern continuum channels at arbitrary wavelength array ``wl_nm`` and ``T``."""
    if HAS_H5PY:
        return _get_continuum_master(data_dir).eval_channels(wl_nm, T)
    cached = _find_cached_continuum_grid(data_dir)
    if cached is not None:
        wl_g, lT, tbl = cached
        return evaluate_continuum_channels_from_grid(wl_nm, T, wl_g, lT, tbl)
    return _get_continuum_master(data_dir).eval_channels(wl_nm, T)


def get_continuum_grid_table(
    wl_full_nm: np.ndarray, data_dir: str = DEFAULT_PHYSICS_DIR
) -> Tuple[np.ndarray, np.ndarray]:
    """Return cached ``(CONT_LOGT_GRID, cont_table)`` of shape ``(33, 33, N_lam)`` float32."""
    wl_arr = np.ascontiguousarray(wl_full_nm, dtype=np.float64)
    if len(wl_arr) == 0:
        raise ValueError("wl_full_nm must be non-empty.")
    wl_hash = hashlib.sha1(wl_arr.tobytes()).hexdigest()
    abs_dir = os.path.abspath(data_dir)
    key = (abs_dir, wl_hash)
    if key in _CONT_GRID_CACHE:
        lT_c, tbl_c = _CONT_GRID_CACHE[key]
        _CONT_GRID_WL_CACHE[abs_dir] = (wl_arr, lT_c, tbl_c)
        return lT_c, tbl_c

    def _cont_cache_path(tag: bytes) -> str:
        h = hashlib.sha256()
        h.update(tag)
        h.update(f"{len(wl_arr)}".encode("ascii"))
        h.update(wl_arr.tobytes())
        return os.path.join(data_dir, f"cont_grid_{h.hexdigest()[:16]}.npz")

    cache_path = _cont_cache_path(b"cont_v6")
    legacy_v5_path = _cont_cache_path(b"cont_v5")
    legacy_v4_path = _cont_cache_path(b"cont_v4")

    for cand in (cache_path,) if HAS_H5PY else (cache_path, legacy_v5_path, legacy_v4_path):
        if os.path.exists(cand):
            try:
                with np.load(cand) as npz:
                    lT = np.ascontiguousarray(npz["logT_grid"], dtype=np.float64)
                    tbl = np.ascontiguousarray(npz["cont_table"], dtype=np.float32)
                    if tbl.shape == (len(CONT_LOGT_GRID), N_CONT_CHANNELS, len(wl_arr)):
                        _CONT_GRID_CACHE[key] = (lT, tbl)
                        _CONT_GRID_WL_CACHE[abs_dir] = (wl_arr, lT, tbl)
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
    np.savez(tmp, logT_grid=CONT_LOGT_GRID, cont_table=tbl, wl_grid_nm=wl_arr)
    os.replace(tmp, cache_path)
    print(f"[Physics] Built modern continuum grid cache ({tbl.nbytes / 1e6:.1f} MB) -> {os.path.basename(cache_path)}")
    _CONT_GRID_CACHE[key] = (CONT_LOGT_GRID, tbl)
    _CONT_GRID_WL_CACHE[abs_dir] = (wl_arr, CONT_LOGT_GRID, tbl)
    return CONT_LOGT_GRID, tbl


if __name__ == "__main__":
    from .abundances import ATOMIC_WEIGHTS
    from .eos_chemistry import MOLECULE_SPECS

    d = ensure_physics_files()
    lt0, dlt, Ua, ip1, ip2, lkp, eint, d0 = get_statmech_tables(MOLECULE_SPECS, ATOMIC_WEIGHTS, d)
    sh = get_stehle_hutcheon_tables(d)
    master = _get_continuum_master(d)
    wl_probe = np.array([121.567, 150.0, 210.0, 300.0, 486.1, 656.3, 1650.0, 2200.0], dtype=np.float64)
    ch_5000 = master.eval_channels(wl_probe, 5000.0)
    ch_2800 = master.eval_channels(wl_probe, 2800.0)
    idx_c3 = [m.name for m in MOLECULE_SPECS].index("C3")
    i3000 = int(round((math.log(3000.0) - lt0) / dlt))
    print(f"[Verify] Statmech loaded: U_atom{Ua.shape}, mols={lkp.shape[1]}, C3 lnKp(3000K)={lkp[i3000, idx_c3]:.3f}, D0(C3)={d0[idx_c3]:.3f} eV")
    print(f"[Verify] SH99 loaded: {len(sh['n_lo'])} transitions, flat profile len={len(sh['ln_prof_flat']):,}")
    print(f"[Verify] Metal bf at 210 nm, 5000 K (FeI, AlI, MgI, SiI): {ch_5000[15,2]:.3e}, {ch_5000[11,2]:.3e}, {ch_5000[10,2]:.3e}, {ch_5000[12,2]:.3e} Mb")
    print(f"[Verify] Mol UV pdiss at 150/300 nm, 2800 K (OH, CH, NH, H2O@121.6): {ch_2800[29,1]:.2f}/{ch_2800[29,3]:.2f}, {ch_2800[30,1]:.2f}/{ch_2800[30,3]:.2f}, {ch_2800[31,1]:.2f}/{ch_2800[31,3]:.2f}, {ch_2800[32,0]:.2f} Mb")
    print(f"[Verify] H- bf at 486 nm, 5000 K: {ch_5000[0,4]:.2f} Mb | CIA H2-H2 at 2200 nm, 2800 K: {ch_2800[25,7]:.3e} | CIA H2-He: {ch_2800[26,7]:.3e} e-45 cm^5")
