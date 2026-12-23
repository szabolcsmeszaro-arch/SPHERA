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
import time
from typing import Dict, List, Optional, Tuple
import uuid
import zipfile
import numpy as np
from numpy.lib import format as _np_format
import requests
from scipy.interpolate import CubicSpline

from .constants import C2_CM_K, C_LIGHT, EV_TO_ERG, H_PLANCK, K_BOLTZ, M_U, PI, RYD_EV

# np.trapezoid is NumPy >= 2.0; NumPy 1.x only has np.trapz (deprecated in 2.x), so pick whichever exists
_trapezoid = getattr(np, "trapezoid", None) or np.trapz

try:
    import h5py
    HAS_H5PY = True
except ImportError:
    HAS_H5PY = False

DEFAULT_PHYSICS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "physics_data"))

_KORG_COMMIT = "1b6ba0c196e6e7ff97f34fbb4810f98b31157031"
_KORG_DATA_COMMIT = "333cccbc90fb2874c3867d62007e6ddd754e0e37"
_FAC_COMMIT = "484cfafa9aa2ed11cb6df7cf150c088a64ca62e4"
_BARKLEM_COMMIT = "cd2f54ed46687659017b343763e95478ed93653e"

_KORG_RAW = f"https://raw.githubusercontent.com/ajwheeler/Korg.jl/{_KORG_COMMIT}/"
_TOPBASE_MG1_URL = (
    f"https://raw.githubusercontent.com/ajwheeler/Korg_data/{_KORG_DATA_COMMIT}/bf_cross_sections/TOPBase/p12.12.dat"
)
_FAC_PHFIT2_URL = f"https://raw.githubusercontent.com/flexible-atomic-code/fac/{_FAC_COMMIT}/ionis/phfit2.f"
_EXOMOL_C3_PF_URL = "https://www.exomol.com/db/C3/12C3/AtLast/12C3__AtLast.pf"
_SYNPLE_TB09_URL = "https://raw.githubusercontent.com/callendeprieto/synple/ebdc088f030a0267369b4bd559428e3069e26a5f/data/tremblay.dat"
_HITRAN_CIA_BASE = "https://hitran.org/data/CIA/main/"
_LEIDEN_H2O_URL = "https://home.strw.leidenuniv.nl/~ewine/photo/data/photo_data/cross_sections/H2O/H2O_0.1nm.txt"

def save_npz_atomic(
    dest_path: str,
    compressed: bool = False,
    compresslevel: int = 1,
    **arrays,
) -> None:
    """Write a ``.npz`` archive to a unique PID/UUID temp file and atomically replace ``dest_path``."""
    parent = os.path.dirname(os.path.abspath(dest_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{dest_path}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp.npz"
    try:
        if compressed:
            with zipfile.ZipFile(
                tmp_path,
                "w",
                compression=zipfile.ZIP_DEFLATED,
                compresslevel=int(compresslevel),
                allowZip64=True,
            ) as zf:
                for key, val in arrays.items():
                    with zf.open(f"{key}.npy", "w", force_zip64=True) as fh:
                        _np_format.write_array(fh, np.asanyarray(val), allow_pickle=False)
        else:
            np.savez(tmp_path, **arrays)
        os.replace(tmp_path, dest_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def is_stale_tmp_file(path: str, stale_age_s: float = 3600.0) -> bool:
    """Return True only if ``path`` is a file older than ``stale_age_s`` seconds."""
    try:
        if not os.path.isfile(path):
            return False
        return (time.time() - os.path.getmtime(path)) > float(stale_age_s)
    except OSError:
        return False


def read_npz_member_shape(npz_path: str, member_name: str) -> Optional[Tuple[int, ...]]:
    """Read only the NPY header of ``member_name`` inside ``npz_path`` without decompressing array data."""
    target = member_name if member_name.endswith(".npy") else f"{member_name}.npy"
    try:
        with zipfile.ZipFile(npz_path, "r") as zf:
            if target not in zf.namelist():
                return None
            with zf.open(target, "r") as fh:
                ver = _np_format.read_magic(fh)
                if ver == (1, 0):
                    shape, _, _ = _np_format.read_array_header_1_0(fh)
                elif ver == (2, 0):
                    shape, _, _ = _np_format.read_array_header_2_0(fh)
                else:
                    shape, _, _ = _np_format._read_array_header(fh, ver)
            return tuple(int(d) for d in shape)
    except Exception:
        return None


def _env_max_cache_bytes(env_var: str) -> Optional[int]:
    """Parse an optional cache budget in GB from environment variable ``env_var``."""
    raw = os.environ.get(env_var, "").strip()
    if not raw:
        return None
    try:
        gb = float(raw)
        if math.isfinite(gb) and gb > 0.0:
            return int(gb * 1.0e9)
    except ValueError:
        pass
    return None


def prune_lru_by_budget(
    file_paths: List[str],
    max_bytes: Optional[int],
    keep_paths: Optional[set] = None,
) -> Tuple[int, int]:
    """Evict least-recently-used files from ``file_paths`` until total size <= ``max_bytes``."""
    if max_bytes is None or max_bytes <= 0 or not file_paths:
        return 0, 0
    keep = {os.path.abspath(p) for p in keep_paths} if keep_paths else set()
    entries = []
    seen = set()
    total = 0
    for fp in file_paths:
        ap = os.path.abspath(fp)
        if ap in seen or not os.path.isfile(ap):
            continue
        seen.add(ap)
        try:
            st = os.stat(ap)
            sz = int(st.st_size)
            entries.append((float(st.st_mtime), sz, ap))
            total += sz
        except OSError:
            pass
    if total <= max_bytes:
        return 0, 0
    entries.sort(key=lambda item: item[0])
    removed = 0
    freed = 0
    for _, sz, ap in entries:
        if total <= max_bytes:
            break
        if ap in keep:
            continue
        try:
            os.remove(ap)
            total -= sz
            removed += 1
            freed += sz
        except OSError:
            pass
    return removed, freed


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
    "topbase_mg1_p12.12.dat": _TOPBASE_MG1_URL,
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

_STATMECH_FILES: Tuple[str, ...] = (
    "partition_funcs.h5",
    "BarklemCollet2016-equilibrium_constants.dat",
    "BarklemCollet2016-molecular_partition.dat",
    "BarklemCollet2016-ionization_energies.dat",
    "polyatomic_partition_funcs.h5",
    "atomization_energies.csv",
    "12C3__AtLast.pf",
)
_SH99_FILES: Tuple[str, ...] = ("Stehle-Hutchson-hydrogen-profiles.h5",)
_LEIDEN_PHOTO_FILES: Tuple[str, ...] = ("H2O_0.1nm.txt",)
_CONTINUUM_FILES: Tuple[str, ...] = tuple(
    k for k in _REQUIRED_FILES if k != "Stehle-Hutchson-hydrogen-profiles.h5"
)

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

# Known upstream Korg.jl atomization_energies.csv underestimates (~0.64 eV for HCN; ~0.19 eV for CaOH):
# retain verified MoleculeSpec.d0_ev values (HCN: 13.12 eV, CaOH: 8.59 eV); HONa (758.0 kJ/mol = 7.856 eV) matches NIST-JANAF.
_POLY_D0_USE_SPEC: Tuple[str, ...] = ("HCN", "CaOH")

# Diatomic dissociation energies D0 [eV] that replace the Barklem & Collet (2016) values (the partition functions stay):
#   C2:  6.371 -> 6.240 (Visser+ 2019; Aquilina+ 2024).
#   CaH: 2.281 -> 1.716. A 2Pi_1/2 (v=0) lies 556 cm^-1 above the Ca(1S) + H(2S) limit (Sun+ 2023, Phys. Rev. Research
#        5, 043070) and 14394 cm^-1 above X (v=0) (ExoMol XAB), so D0 = 13838 cm^-1; Owens+ (2022) give ~13700 cm^-1.
_BC_D0_OVERRIDE_EV: Dict[str, float] = {"C2": 6.240, "CaH": 1.716}

# Cosine blend windows (T_lo, T_hi) [K] transitioning ExoMol polyatomic state sums smoothly
# onto RRHO (or 2D quartic-bend for C3) slopes before energy-cutoff incompleteness sets in.
_POLY_RRHO_BLEND_T: Dict[str, Tuple[float, float]] = {
    "H2O": (8000.0, 10000.0),
    "CO2": (3200.0, 4400.0),
    "HCN": (2500.0, 3500.0),
    "C2H2": (1500.0, 2400.0),
    "CH4": (1500.0, 2300.0),
    "NH3": (1500.0, 2000.0),
    "H2S": (2200.0, 3000.0),
    "SiO2": (2200.0, 3000.0),
    "CaOH": (1300.0, 2200.0),
    "NaOH": (2500.0, 3600.0),
    "KOH": (2200.0, 3200.0),
    "C3": (2200.0, 3400.0),
}

# NORAD / NIST-shifted TOPbase species in bf_cross-sections.h5 (channels CH_TOPBASE_0 .. CH_TOPBASE_0 + 8)
TOPBASE_SPECS: Tuple[Tuple[int, int, str], ...] = (
    (6, 0, "C I"),
    (11, 0, "Na I"),
    (12, 0, "Mg I"),
    (13, 0, "Al I"),
    (14, 0, "Si I"),
    (16, 0, "S I"),
    (20, 0, "Ca I"),
    (26, 0, "Fe I"),
    (2, 1, "He II"),
)

# Mg I: every level header of the TOPbase file has zero binding energy, so Korg.jl's bf_cross-sections.h5 has almost all
# Mg I edges at about half their wavelength (3P^o at 126 instead of 251 nm). The Mg I table is therefore rebuilt here from
# the TOPbase level cross-sections (_build_mg1_ln_sigma), with each threshold shifted to the NIST level energy.
# Keys: (2S+1, L, odd parity); values: NIST term energies [eV above the ground state] in TOPbase's level order.
# Bound TOPbase levels without a NIST energy here keep TOPbase's own binding energy.
_MG1_IP_EV = 7.646236
_MG1_NIST_LEVELS_EV: Dict[Tuple[int, int, int], Tuple[float, ...]] = {
    (1, 0, 0): (0.0, 5.3937, 6.5161, 6.9663, 7.1922, 7.3217, 7.4027, 7.4568),
    (1, 1, 1): (4.3458, 6.1182, 6.7827, 7.0938, 7.2630, 7.3651, 7.4312, 7.4765),
    (1, 2, 0): (5.7532, 6.5879, 6.9813, 7.1940, 7.3202, 7.4006, 7.4548, 7.4930),
    (1, 3, 1): (6.7790, 7.0924, 7.2624, 7.3648, 7.4310, 7.4764),
    (1, 4, 0): (7.0997, 7.2668, 7.3676, 7.4330),
    (3, 0, 0): (5.1078, 6.4314, 6.9297, 7.1731, 7.3104, 7.3956, 7.4519, 7.4912),
    (3, 1, 0): (7.1729,),
    (3, 1, 1): (2.7141, 5.9324, 6.7263, 7.0694, 7.2503, 7.3575, 7.4264),
    (3, 2, 0): (5.9459, 6.7190, 7.0632, 7.2460, 7.3546, 7.4243, 7.4717, 7.5054),
    (3, 3, 1): (6.7790, 7.0924, 7.2624, 7.3648, 7.4310, 7.4764),
    (3, 4, 0): (7.0997, 7.2668, 7.3676, 7.4330),
}

# Unshifted ground-state edge in Korg.jl bf_cross-sections.h5 supplemented via Verner (1996) phfit2 strictly redward of
# bf_cross-sections.h5's drop so there is zero double-counting:
#   Al I: ground edge 3s^2 3p ^2P^o (207.12 nm) is unshifted at 192.773 nm in bf_cross-sections.h5 -> supplement > 192.773 nm.
_TOPBASE_VERNER_GROUND_SUPPLEMENTS: Dict[str, Tuple[int, int, int, object, float]] = {
    "Al I": (13, 0, 13, ((2.0, 0.0), (4.0, 0.013894)), 192.773),
}

# Verner (1996) phfit2 ground state + low-lying NIST excited edge species (channels CH_VERNER_0 .. CH_VERNER_0 + 12)
# Each entry: (Z, ion_stage, ne_elec, g_ground_or_sublevels, ((edge_eV, exc_eV, g_exc, sig0_Mb, pwr), ...))
# where g_ground_or_sublevels is either a scalar statistical weight or ((g_j, E_j_eV), ...) fine-structure multiplet.
VERNER_SPECS = (
    (
        2,
        0,
        2,
        1.0,
        (
            (4.768, 19.820, 3.0, 5.46, 2.0),   # He I 2^3S (Norcross 1971 / Stebbings+ 1973 threshold)
            (3.972, 20.616, 1.0, 9.54, 2.5),   # He I 2^1S (Norcross 1971 / Stebbings+ 1973 threshold)
            (3.623, 20.964, 9.0, 16.0, 3.0),   # He I 2^3P (approximate, near-hydrogenic n=2 p)
            (3.369, 21.218, 3.0, 13.5, 3.0),   # He I 2^1P (approximate, near-hydrogenic n=2 p)
        ),
    ),  # He I
    (7, 0, 7, 4.0, ((12.150, 2.384, 10.0, 9.0, 2.5), (10.958, 3.576, 6.0, 8.0, 2.5))),   # N I
    (8, 0, 8, 9.0, ((11.651, 1.967, 5.0, 6.0, 2.5), (9.428, 4.190, 1.0, 6.0, 2.5))),     # O I
    (19, 0, 19, 2.0, ((2.731, 1.610, 6.0, 8.0, 2.5),)),                                   # K I
    # Ni I: NIST a^3F (3d^8 4s^2: J=4,3,2) + low-lying a^3D (3d^9 4s: J=3,2,1), plus a^1D excited edge
    (
        28,
        0,
        28,
        ((9.0, 0.000), (7.0, 0.165), (5.0, 0.275), (7.0, 0.025), (5.0, 0.109), (3.0, 0.212)),
        ((7.217, 0.423, 5.0, 14.0, 2.5),),
    ),
    (20, 1, 19, 2.0, ((10.179, 1.693, 10.0, 6.0, 2.5),)),                                 # Ca II
    (
        26,
        1,
        25,
        ((10.0, 0.000), (8.0, 0.048), (6.0, 0.083), (4.0, 0.107), (2.0, 0.121)),         # Fe II a^6D fine-structure sublevels
        (
            (15.887, 0.300, 28.0, 7.0, 2.5),   # Fe II a^4F
            (15.140, 1.047, 20.0, 6.0, 2.5),   # Fe II a^4D
            (13.488, 2.700, 12.0, 6.0, 2.5),   # Fe II b^4P (91.9 nm)
            (13.358, 2.830, 28.0, 6.0, 2.5),   # Fe II b^4F (92.8 nm)
            (13.297, 2.891, 6.0, 6.0, 2.5),    # Fe II a^6S (93.2 nm)
            (12.968, 3.220, 58.0, 6.0, 2.5),   # Fe II a^4G + b^2H (95.6 nm)
            (12.288, 3.900, 52.0, 5.5, 2.5),   # Fe II b^4D + a^2F + c^2G (100.9 nm)
            (11.368, 4.820, 30.0, 8.0, 2.5),   # Fe II z^6D^o (109.1 nm)
            (10.918, 5.270, 60.0, 8.0, 2.5),   # Fe II z^6F^o + z^6P^o (113.6 nm)
            (10.628, 5.560, 60.0, 8.0, 2.5),   # Fe II z^4F^o + z^4D^o + z^4P^o (116.7 nm)
            (6.488, 9.700, 48.0, 6.0, 2.5),    # Fe II e^6D / 4p-5s (191.1 nm)
        ),
    ),
    (
        6,
        1,
        5,
        6.0,
        (
            (12.419, 11.964, 2.0, 4.5, 2.5),   # C II 2s^2 3s
            (10.664, 13.719, 6.0, 5.0, 2.5),   # C II 2s 2p^2 ^2P
            (9.934, 14.449, 2.0, 2.5, 2.5),    # C II 2s^2 3p ^2P^o
            (8.050, 16.333, 6.0, 6.0, 2.5),    # C II 2s^2 3p/3d
            (6.337, 18.046, 10.0, 10.0, 2.5),  # C II 2s^2 3d ^2D
            (3.883, 20.500, 32.0, 8.0, 2.5),   # C II n=4
        ),
    ),
    (
        7,
        1,
        6,
        9.0,
        (
            (11.724, 17.877, 5.0, 6.0, 2.5),   # N II 2s^2 2p 3s ^3P^o / ^1P^o
            (11.121, 18.480, 12.0, 4.0, 2.5),  # N II 3s
            (10.377, 19.224, 3.0, 5.0, 2.5),   # N II 2s 2p^3
            (8.651, 20.950, 36.0, 6.5, 2.5),   # N II 3p
            (6.351, 23.250, 60.0, 10.0, 2.5),  # N II 3d
        ),
    ),
    (
        8,
        1,
        7,
        4.0,
        (
            (11.971, 23.150, 18.0, 4.5, 2.5),  # O II 2s^2 2p^2 3s
            (9.321, 25.800, 54.0, 6.5, 2.5),   # O II 3p
            (6.321, 28.800, 90.0, 10.0, 2.5),  # O II 3d
        ),
    ),
    (
        12,
        1,
        11,
        2.0,
        (
            (10.605, 4.430, 6.0, 5.5, 2.5),    # Mg II 3p ^2P^o
            (6.380, 8.655, 2.0, 2.2, 2.5),     # Mg II 4s ^2S
            (6.171, 8.864, 10.0, 11.0, 2.5),   # Mg II 3d ^2D
            (5.036, 9.999, 6.0, 7.5, 2.5),     # Mg II 4p ^2P^o
        ),
    ),
    (
        13,
        1,
        12,
        1.0,
        (
            (11.408, 7.421, 3.0, 6.0, 2.5),    # Al II 3s 3p ^1P^o
            (7.629, 11.200, 9.0, 4.0, 2.5),    # Al II 3s 4s/3p^2
            (6.729, 12.100, 20.0, 10.0, 2.5),  # Al II 3s 3d/4p
        ),
    ),
    (
        14,
        1,
        13,
        6.0,
        (
            (11.016, 5.330, 12.0, 5.0, 2.5),   # Si II 3s 3p^2 ^4P
            (9.487, 6.859, 10.0, 8.0, 2.5),    # Si II 3s 3p^2 ^2D
            (8.225, 8.121, 2.0, 2.5, 2.5),     # Si II 3s^2 4s ^2S
            (6.507, 9.839, 10.0, 11.0, 2.5),   # Si II 3s^2 3d ^2D
            (6.274, 10.072, 6.0, 7.0, 2.5),    # Si II 3s^2 4p ^2P^o
        ),
    ),
)

CH_HM_BF = 0
CH_HI_BF_0 = 1
CH_HEM_FF = 7
CH_TOPBASE_0 = 8
CH_VERNER_0 = CH_TOPBASE_0 + len(TOPBASE_SPECS)   # 17
CH_FF_Z1 = CH_VERNER_0 + len(VERNER_SPECS)        # 30
CH_FF_Z2 = CH_FF_Z1 + 1                           # 31
CH_H2P = CH_FF_Z2 + 1                             # 32
CH_CIA_H2H2 = CH_H2P + 1                          # 33
CH_CIA_H2HE = CH_CIA_H2H2 + 1                     # 34
CH_CIA_H2H = CH_CIA_H2HE + 1                      # 35
CH_CIA_HEH = CH_CIA_H2H + 1                       # 36
CH_UV_OH = CH_CIA_HEH + 1                         # 37
CH_UV_CH = CH_UV_OH + 1                           # 38
CH_UV_NH = CH_UV_CH + 1                           # 39
CH_UV_H2O = CH_UV_NH + 1                          # 40
N_CONT_CHANNELS = CH_UV_H2O + 1                   # 41
CONT_LOGT_GRID = np.linspace(2.3, 5.0, 55, dtype=np.float64)  # ~199.5 K .. 100,000 K (step 0.05 dex; exact superset of 0.1-dex TOPbase/NORAD knots)

# Exact John (1994, MNRAS, 269, 871, Table 1) He- free-free absorption [1e-26 cm^4/dyn, includes stimulated emission]
_HE_MINUS_FF_THETA = np.array(
    [0.5, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.8, 3.6], dtype=np.float64
)
_HE_MINUS_FF_LAM_UM = np.array(
    [
        0.5063, 0.5695, 0.6509, 0.7594, 0.9113, 1.1391, 1.5188, 1.8225,
        2.2782, 3.0376, 3.6451, 4.5564, 6.0751, 9.1127, 11.390, 15.1878,
    ],
    dtype=np.float64,
)
_HE_MINUS_FF_TABLE = np.array(
    [
        [0.033, 0.036, 0.043, 0.049, 0.055, 0.061, 0.066, 0.072, 0.078, 0.100, 0.121],
        [0.041, 0.045, 0.053, 0.061, 0.067, 0.074, 0.081, 0.087, 0.094, 0.120, 0.145],
        [0.053, 0.059, 0.069, 0.077, 0.086, 0.094, 0.102, 0.109, 0.117, 0.148, 0.178],
        [0.072, 0.079, 0.092, 0.103, 0.114, 0.124, 0.133, 0.143, 0.152, 0.190, 0.227],
        [0.102, 0.113, 0.131, 0.147, 0.160, 0.173, 0.186, 0.198, 0.210, 0.258, 0.305],
        [0.159, 0.176, 0.204, 0.227, 0.247, 0.266, 0.283, 0.300, 0.316, 0.380, 0.444],
        [0.282, 0.311, 0.360, 0.400, 0.435, 0.466, 0.495, 0.522, 0.547, 0.643, 0.737],
        [0.405, 0.447, 0.518, 0.576, 0.625, 0.670, 0.710, 0.747, 0.782, 0.910, 1.030],
        [0.632, 0.698, 0.808, 0.899, 0.977, 1.045, 1.108, 1.165, 1.218, 1.405, 1.574],
        [1.121, 1.239, 1.435, 1.597, 1.737, 1.860, 1.971, 2.073, 2.167, 2.490, 2.765],
        [1.614, 1.783, 2.065, 2.299, 2.502, 2.681, 2.842, 2.990, 3.126, 3.592, 3.979],
        [2.520, 2.784, 3.226, 3.593, 3.910, 4.193, 4.448, 4.681, 4.897, 5.632, 6.234],
        [4.479, 4.947, 5.733, 6.387, 6.955, 7.460, 7.918, 8.338, 8.728, 10.059, 11.147],
        [10.074, 11.128, 12.897, 14.372, 15.653, 16.798, 17.838, 18.795, 19.685, 22.747, 25.268],
        [15.739, 17.386, 20.151, 22.456, 24.461, 26.252, 27.882, 29.384, 30.782, 35.606, 39.598],
        [27.979, 30.907, 35.822, 39.921, 43.488, 46.678, 49.583, 52.262, 54.757, 63.395, 70.580],
    ],
    dtype=np.float64,
)
_HE_MINUS_FF_LN_LAM = np.log(_HE_MINUS_FF_LAM_UM)
_HE_MINUS_FF_LN_THETA = np.log(_HE_MINUS_FF_THETA)
_HE_MINUS_FF_F_NORM = np.ascontiguousarray(
    _HE_MINUS_FF_TABLE / ((_HE_MINUS_FF_LAM_UM[:, None] ** 2) * np.sqrt(_HE_MINUS_FF_THETA[None, :])),
    dtype=np.float64,
)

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

_BARKLEM_PUBLIC_RAW = f"https://raw.githubusercontent.com/barklem/public-data/{_BARKLEM_COMMIT}/"
_BARKLEM_ABO_FILES: Tuple[Tuple[str, str, str], ...] = (
    ("barklem2000_hlist.dat", _BARKLEM_PUBLIC_RAW + "broadening-neutrals/hlist", "Barklem+ (2000) ABO neutral lines"),
    ("barklem2005_fe2_vdw.dat", _BARKLEM_PUBLIC_RAW + "broadening-ionised/fe2_vdw_vald", "Barklem & Aspelund-Johansson (2005) ABO Fe II"),
    ("barklem2007_cr2_vdw.dat", _BARKLEM_PUBLIC_RAW + "broadening-ionised/cr2_vdw_vald", "Barklem (2007) ABO Cr II"),
)

# Verified SHA-256 checksums for pinned integrity of downloaded reference physics files
_EXPECTED_SHA256: Dict[str, str] = {
    "partition_funcs.h5": "2e246dade62ac5c1550c6761955f25e0ab397ee154f814946937ece078c850cc",
    "BarklemCollet2016-equilibrium_constants.dat": "5282b947328269d1936844ed5b088c3f7f9d56a1c45af8ce242992f86f2b9d5c",
    "BarklemCollet2016-molecular_partition.dat": "d37f8956a9623ab5446dc033bf4a0875304a137a02f5149057ec0aa234012adf",
    "BarklemCollet2016-ionization_energies.dat": "345e285c9aa1650ad85e43ba66d1a57d9a06a45291f55783badb57f77bbaff73",
    "polyatomic_partition_funcs.h5": "2a0e7c047a8eec3672b10cd359ab1f93642e844a52738ecc1ecfa770985c8362",
    "atomization_energies.csv": "d20e4e6539d7d88b00eecb922c1bdd6e042bd5340c4cbf79615aab8e0d1c3dcd",
    "McLaughlin2017Hminusbf.h5": "8d500128f540455d5e548c83c39659ce58f3722901caf6e5b9a3eebc07e7813c",
    "individual_H_cross-sections.h5": "31f56a746c16ff6fa85e14e917913c88e150be0125ad5e206459a47a74abf774",
    "bf_cross-sections.h5": "6c123beccbcbe6f5de3a8c32200edb2b94382a80032459e53d62376f4b09e386",
    "topbase_mg1_p12.12.dat": "20e61cf5faa63187259a954e2874d88e3877f58ee38a6ce3a2f4a2d61c4642bd",
    "Stehle-Hutchson-hydrogen-profiles.h5": "95b0de9cf662d6a6b3868827ed8d6cb8184f4cec282b6b382f5bc0b8ccce1469",
    "vanHoof2014-nr-gauntff.dat": "07312b2068393c39acac6fb7478003060210b936b0547e8569749a792b851cf7",
    "absorption_H2_CIA.jl": "1bf9e555101915838eed1210bab4cab5f75b9d3fd2bd8eab85bc2dce097c25ae",
    "Stancil1994.jl": "e760f57baf1766f09cc68367fe1cf0ed8accb51558ffed9cb43a071114cad291",
    "phfit2.f": "ce95cee4442406ff8df8ce8e31969871c7240131d3e64802c089e9883d2fff6a",
    "12C3__AtLast.pf": "c03455acab83c2e8dc2919a9803445510f1af79bcdb0f52ceb9df63885f9f629",
    "tremblay.dat": "d30bbfb565e5bdebd84314ef2b4ca840a580de09dd88e8d903a7df805b7b6a96",
    "H2-H2_2011.cia": "14f56ff889a474402136be721fcc286921a1b47ce5f7c3dff90af2d4c74b20e5",
    "H2-He_2011.cia": "4f0eb9cd69a1c383f53a1431495bae0c01a30a41cc1b8433c2d726763ff45431",
    "H2-H_2011.cia": "0f68b263e20d99e25704a95eac489c1b58b37984974638fc8bcf9bfe86fe9f18",
    "He-H_2011.cia": "67cbb47603d2782a3669374ff06afc2aa5031699629f249581ecd5f1c468cb7e",
    "H2O_0.1nm.txt": "2235528e90ca8da07a2682fc6a191b07112560fe681329f2fdf13a43f195da29",
    "barklem2000_hlist.dat": "4c2476f94f63970d01986c0e68ab0b0a1148b37e9a4311ab9e115f9f75a992ad",
    "barklem2005_fe2_vdw.dat": "56579827d6f65ee8e2e08090ca4a1500050f3d321d188ccccc75923825fa86ba",
    "barklem2007_cr2_vdw.dat": "74afd9a83694ed3b43e06c76afd97a24436dea9ab35d09c97d11c1b62e6f33e2",
    "23Na__Kurucz-Na.R15000_0.3-50mu.xsec.TauREx.h5.gz": "ac675afceefa6db1f01244b2f5330b94cbaeeddf6ae8837ccee3516373ab4a1c",
    "39K__Kurucz-K.R15000_0.3-50mu.xsec.TauREx.h5.gz": "41378c55890e9eb400242b829464c44537f3b6a4ff902ea7cb7930efa640133c",
}
_EXPECTED_EXOPHOTO_SHA256: Dict[str, str] = {
    "ln_oh": "48493078e839e3863ca5a76a84336ec006c6e4ec85ed5b99163a74c06e591feb",
    "ln_ch": "958b1b26386c9b6a2057af83cbe4888354a0fe4cfa7ff31a2df110f75246a6b4",
    "ln_nh": "6a23e1995f5fedf257f5728a1c7fa48983bee4ab11bae21714e6c3c82bc824b8",
}


def _validate_downloaded_file(
    part_path: str,
    final_name: str,
    content_type: str = "",
    expected_sha256: Optional[str] = None,
) -> None:
    """Reject HTML error pages, wrong binary magic headers, or SHA-256 mismatches before caching."""
    low_name = final_name.lower()
    if "text/html" in (content_type or "").lower():
        raise IOError(f"Refusing HTML response (Content-Type: {content_type}) while downloading {final_name}")
    if not os.path.exists(part_path) or os.path.getsize(part_path) <= 0:
        raise IOError(f"Empty download for {final_name}")

    with open(part_path, "rb") as fh:
        head = fh.read(512)
    head_l = head.lstrip().lower()
    if head_l.startswith((b"<!doctype html", b"<html", b"<head", b"<title")):
        raise IOError(f"Refusing HTML error page saved as {final_name}")
    if low_name.endswith(".h5") and not head.startswith(b"\x89HDF\r\n\x1a\n"):
        raise IOError(f"Invalid HDF5 header in downloaded file {final_name}")
    if low_name.endswith(".gz") and not head.startswith(b"\x1f\x8b"):
        raise IOError(f"Invalid gzip header in downloaded file {final_name}")
    if low_name.endswith(".bz2") and not head.startswith(b"BZh"):
        raise IOError(f"Invalid bzip2 header in downloaded file {final_name}")

    if expected_sha256:
        h = hashlib.sha256()
        with open(part_path, "rb") as fh:
            for blk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(blk)
        got = h.hexdigest().lower()
        if got != expected_sha256.lower():
            raise IOError(
                f"SHA-256 mismatch for {final_name}: expected {expected_sha256[:16]}..., got {got[:16]}..."
            )

_ROMAN = ("I", "II", "III")
# Exact NIST ground-term degeneracies for triply ionized stage IV (Z=3..30, isoelectronic with Z-3)
_STAGE4_G0_Z3_TO_30: Dict[int, float] = {
    3: 1.0, 4: 2.0, 5: 1.0, 6: 2.0, 7: 1.0, 8: 6.0, 9: 9.0, 10: 4.0,
    11: 9.0, 12: 6.0, 13: 1.0, 14: 2.0, 15: 1.0, 16: 6.0, 17: 9.0, 18: 4.0,
    19: 9.0, 20: 6.0, 21: 1.0, 22: 10.0, 23: 21.0, 24: 28.0, 25: 25.0, 26: 6.0,
    27: 25.0, 28: 28.0, 29: 21.0, 30: 10.0,
}
_STATMECH_CACHE = None
_STATMECH_ACTIVE_SIG: Dict[str, str] = {}
_SH_CACHE = None
_MOL_PHOTO_CACHE: Dict[str, Dict[str, np.ndarray]] = {}
_ALLARD_ALKALI_CACHE = None
_BARKLEM_ABO_CACHE: Dict[str, Optional[Dict[str, np.ndarray]]] = {}
_CONT_MASTER_CACHE: Dict[str, "ModernContinuumMaster"] = {}
_CONT_GRID_CACHE: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray]] = {}
_CONT_GRID_WL_CACHE: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
_CONT_GRID_VER = "cont_v19"


def ensure_physics_files(
    data_dir: str = DEFAULT_PHYSICS_DIR,
    files: Optional[Tuple[str, ...]] = None,
) -> str:
    """Download any missing reference physics files atomically into ``data_dir``."""
    os.makedirs(data_dir, exist_ok=True)
    target_names = tuple(_REQUIRED_FILES.keys()) if files is None else tuple(files)
    missing = [
        (fn, _REQUIRED_FILES[fn])
        for fn in target_names
        if fn in _REQUIRED_FILES
        and not (os.path.exists(os.path.join(data_dir, fn)) and os.path.getsize(os.path.join(data_dir, fn)) > 0)
    ]
    if not missing:
        return data_dir

    sess = requests.Session()
    sess.headers["User-Agent"] = "Mozilla/5.0 (compatible; SPHERA/2.0)"
    for fn, url in missing:
        dest = os.path.join(data_dir, fn)
        part = dest + ".part"
        print(f"[Physics] Downloading {fn} -> {dest}")
        try:
            with sess.get(url, stream=True, timeout=180) as r:
                r.raise_for_status()
                ctype = r.headers.get("content-type", "")
                total = int(r.headers.get("content-length", 0))
                dl = 0
                with open(part, "wb") as fh:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            fh.write(chunk)
                            dl += len(chunk)
                if total > 0 and not r.headers.get("content-encoding") and dl != total:
                    raise IOError(f"Incomplete download for {fn}: got {dl} of {total} bytes")
            _validate_downloaded_file(part, fn, content_type=ctype, expected_sha256=_EXPECTED_SHA256.get(fn))
            os.replace(part, dest)
        except Exception:
            if os.path.exists(part):
                try:
                    os.remove(part)
                except OSError:
                    pass
            raise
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


def _mol_ref_eint(spec, T: float) -> float:
    """High-T reference E_int/kT for polyatomic partition-function completion."""
    if spec.name == "C3":
        invT = C2_CM_K / max(T, 50.0)
        e = 1.0
        for nu_cm, deg in spec.vib_freqs_cm1:
            x = nu_cm * invT
            if x < 100.0:
                ex = math.exp(-x)
                ev = deg * x * ex / max(1.0 - ex, 1.0e-30)
                if nu_cm < 100.0:
                    # Linear-carbon 2D quartic bend approaches 1.5 kT virial limit vs 2.0 kT harmonic
                    ev *= 0.75
                e += ev
        return e
    return _mol_internal_rrho(spec, T)[1]


def _compute_statmech_spec_sig(molecule_specs, atomic_weights: np.ndarray) -> str:
    """Compute a complete hash of all molecular specs, constants, and atomic weights."""
    h = hashlib.sha1()
    h.update(b"statmech_v7_stage4_nacl_kcl_koh:")
    h.update((",".join(_POLY_D0_USE_SPEC) + ":").encode("ascii"))
    h.update((repr(sorted(_BC_D0_OVERRIDE_EV.items())) + ":").encode("ascii"))
    for s in molecule_specs:
        h.update(
            repr((
                str(s.name),
                tuple((int(z), int(c)) for z, c in s.stoich),
                float(s.d0_ev),
                float(s.g_el),
                float(s.sigma_sym),
                tuple(float(v) for v in s.rot_consts_cm1),
                tuple((float(nu), int(deg)) for nu, deg in s.vib_freqs_cm1),
                tuple((float(g), float(te)) for g, te in getattr(s, "elec_states", ())),
                int(getattr(s, "charge", 0)),
            )).encode("utf-8")
        )
    h.update(np.ascontiguousarray(atomic_weights[:93], dtype=np.float64).tobytes())
    return h.hexdigest()[:16]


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
    prefac_trans = 1.5 * np.log(2.0 * PI * M_U * kT_vec / (H_PLANCK * H_PLANCK)) + np.log(kT_vec)

    def _interp_lnQ_extrap(T_src: np.ndarray, Q_src: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        t_arr = np.asarray(T_src, dtype=np.float64)
        q_arr = np.asarray(Q_src, dtype=np.float64)
        valid = np.isfinite(t_arr) & np.isfinite(q_arr) & (t_arr > 0.0) & (q_arr > 0.0)
        lnT_s = np.log(t_arr[valid])
        lnQ_s = np.log(q_arr[valid])
        lnT_s, uniq_idx = np.unique(lnT_s, return_index=True)
        lnQ_s = lnQ_s[uniq_idx]
        if len(lnT_s) >= 3:
            # Dense 1-3 K ExoMol tables have 4-5 digit rounding steps whose 1 K derivative oscillates:
            # resample onto smooth ~0.05-dex log-T knots before fitting the cubic spline.
            if len(lnT_s) > 150:
                n_sub = max(25, int(round((lnT_s[-1] - lnT_s[0]) / 0.05)) + 1)
                lnT_fit = np.linspace(lnT_s[0], lnT_s[-1], n_sub, dtype=np.float64)
                lnQ_fit = np.interp(lnT_fit, lnT_s, lnQ_s)
            else:
                lnT_fit = lnT_s
                lnQ_fit = lnQ_s
            cs = CubicSpline(lnT_fit, lnQ_fit, bc_type="not-a-knot")
            lnQ_out = cs(lnT_grid)
            e_int = cs(lnT_grid, 1)
            if lnT_grid[-1] > lnT_fit[-1]:
                slope = max(1.5, min(float(cs(lnT_fit[-1], 1)), 12.0))
                hi = lnT_grid > lnT_fit[-1]
                lnQ_out[hi] = lnQ_fit[-1] + slope * (lnT_grid[hi] - lnT_fit[-1])
                e_int[hi] = slope
            if lnT_grid[0] < lnT_fit[0]:
                slope_lo = max(0.0, min(float(cs(lnT_fit[0], 1)), 12.0))
                lo = lnT_grid < lnT_fit[0]
                lnQ_out[lo] = lnQ_fit[0] + slope_lo * (lnT_grid[lo] - lnT_fit[0])
                e_int[lo] = slope_lo
        else:
            lnQ_out = np.interp(lnT_grid, lnT_s, lnQ_s)
            e_int = np.gradient(lnQ_out, lnT_grid)
        e_int = np.clip(e_int, 0.0, 25.0)
        return lnQ_out, e_int

    def _complete_lnQ_with_rrho(spec, lnQ_exo: np.ndarray, e_exo: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        t_lo, t_hi = _POLY_RRHO_BLEND_T.get(spec.name, (3000.0, 4500.0))
        lt_lo = math.log(t_lo)
        lt_hi = math.log(t_hi)
        e_ref = np.array([_mol_ref_eint(spec, float(Tv)) for Tv in T_grid], dtype=np.float64)
        u = np.clip((lnT_grid - lt_lo) / max(lt_hi - lt_lo, 1.0e-12), 0.0, 1.0)
        w = 0.5 * (1.0 - np.cos(math.pi * u))
        e_comp = np.clip((1.0 - w) * e_exo + w * e_ref, 0.0, 25.0)
        lnQ_comp = lnQ_exo.copy()
        k0 = int(np.searchsorted(lnT_grid, lt_lo))
        for k in range(max(k0, 1), len(lnT_grid)):
            lnQ_comp[k] = lnQ_comp[k - 1] + 0.5 * (e_comp[k - 1] + e_comp[k]) * lnT_step
        return lnQ_comp, e_comp

    def _interp_lnK_red(T_src: np.ndarray, lnK_red_src: np.ndarray) -> np.ndarray:
        t_arr = np.asarray(T_src, dtype=np.float64)
        lnk_arr = np.asarray(lnK_red_src, dtype=np.float64)
        valid = np.isfinite(t_arr) & np.isfinite(lnk_arr) & (t_arr > 0.0)
        lnT_s = np.log(t_arr[valid])
        lnK_s = lnk_arr[valid]
        lnT_s, uniq_idx = np.unique(lnT_s, return_index=True)
        lnK_s = lnK_s[uniq_idx]
        if len(lnT_s) >= 3:
            cs = CubicSpline(lnT_s, lnK_s, bc_type="not-a-knot")
            out = cs(lnT_grid)
            if lnT_grid[-1] > lnT_s[-1]:
                slope_hi = float(cs(lnT_s[-1], 1))
                hi = lnT_grid > lnT_s[-1]
                out[hi] = lnK_s[-1] + slope_hi * (lnT_grid[hi] - lnT_s[-1])
            if lnT_grid[0] < lnT_s[0]:
                slope_lo = float(cs(lnT_s[0], 1))
                lo = lnT_grid < lnT_s[0]
                out[lo] = lnK_s[0] + slope_lo * (lnT_grid[lo] - lnT_s[0])
            return out
        return np.interp(lnT_grid, lnT_s, lnK_s)

    if not HAS_H5PY:
        raise ImportError(
            "h5py is required to build or upgrade compiled_statmech_v5.npz from raw HDF5 partition functions; "
            "install h5py or restore a matching compiled_statmech_v5.npz."
        )
    ensure_physics_files(data_dir, files=_STATMECH_FILES)

    # 1) Atomic partition functions (ln(T) knots in partition_funcs.h5 for I..III; NIST ground term for IV)
    U_atom = np.ones((len(lnT_grid), 93, 4), dtype=np.float64)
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
    for z in range(3, 93):
        U_atom[:, z, 3] = _STAGE4_G0_Z3_TO_30[z] if z in _STAGE4_G0_Z3_TO_30 else max(float(U_atom[0, z - 3, 0]), 1.0)

    # 2) Ionization potentials from BarklemCollet2016-ionization_energies.dat
    ip1_ev = np.full(93, 15.0, dtype=np.float64)
    ip2_ev = np.full(93, 99.9, dtype=np.float64)
    ip3_ev = np.full(93, 999.0, dtype=np.float64)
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
                e3 = float(toks[4]) if len(toks) >= 5 else -1.0
                if e1 > 0.0:
                    ip1_ev[z] = e1
                if e2 > 0.0:
                    ip2_ev[z] = e2
                if e3 > 0.0:
                    ip3_ev[z] = e3

    # 3) Barklem & Collet (2016) diatomic Kp (Pa -> +1.0 for dyn/cm^2) & Q_int
    temps_bc, bc_logKp = _parse_bc_table(
        os.path.join(data_dir, "BarklemCollet2016-equilibrium_constants.dat"),
        transform_fn=lambda x: x + 1.0,
    )
    temps_qbc, bc_Q = _parse_bc_table(os.path.join(data_dir, "BarklemCollet2016-molecular_partition.dat"))

    # Mask valid T >= 10 K for interpolation (column 0 at T = 1e-5 K gives exact D0)
    mask_bc = temps_bc >= 10.0
    T_bc = temps_bc[mask_bc]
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

    for mi, spec in enumerate(molecule_specs):
        mol_d0[mi] = spec.d0_ev
        bc_name = "HS" if spec.name == "SH" else spec.name
        if spec.total_atoms == 2 and bc_name in bc_logKp:
            # Barklem & Collet (2016) diatomic equilibrium constant
            d0_bc = -float(bc_logKp[bc_name][0]) * k_ev_k * float(temps_bc[0]) * ln10
            d0_val = _BC_D0_OVERRIDE_EV.get(spec.name, d0_bc)
            mol_d0[mi] = d0_val

            lnK_src = bc_logKp[bc_name][mask_bc] * ln10
            lnK_red_bc = lnK_src + d0_bc / (k_ev_k * T_bc)  # exp(-D0/kT) removed with the table's own D0
            lnK_red_out = _interp_lnK_red(T_bc, lnK_red_bc)
            mol_ln_kp[:, mi] = lnK_red_out - d0_val * inv_kT_ev

            if bc_name in bc_Q:
                lnQ_out, e_int = _interp_lnQ_extrap(temps_qbc[mask_qbc], bc_Q[bc_name][mask_qbc])
                mol_eint[:, mi] = np.clip(e_int, 0.0, 15.0)
            else:
                for it, Tval in enumerate(T_grid):
                    _, eint = _mol_internal_rrho(spec, float(Tval))
                    mol_eint[it, mi] = eint
        elif spec.name in _POLY_MAP and _POLY_MAP[spec.name][0] in poly_Q:
            korg_key, g_ns = _POLY_MAP[spec.name]
            t_s, q_s = poly_Q[korg_key]
            lnQ_exo, e_exo = _interp_lnQ_extrap(t_s, q_s / g_ns)
            lnQ_out, e_int = _complete_lnQ_with_rrho(spec, lnQ_exo, e_exo)
            d0_ev = spec.d0_ev if spec.name in _POLY_D0_USE_SPEC else atom_e_ev.get(korg_key, spec.d0_ev)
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
            # Exact ExoMol AtLast state sum (g_ns = 1) blended to 2D quartic-bend + stretch above 2200 K,
            # with ATcT v1.228 D0 = 13.678452 eV
            lnQ_exo, e_exo = _interp_lnQ_extrap(c3_T, c3_Q)
            lnQ_out, e_int = _complete_lnQ_with_rrho(spec, lnQ_exo, e_exo)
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

    spec_sig = _compute_statmech_spec_sig(molecule_specs, atomic_weights)

    save_npz_atomic(
        cache_path,
        compressed=False,
        lnT_min=np.array(lnT_min, dtype=np.float64),
        lnT_step=np.array(lnT_step, dtype=np.float64),
        U_atom=U_atom,
        ip1_ev=ip1_ev,
        ip2_ev=ip2_ev,
        ip3_ev=ip3_ev,
        mol_ln_kp=mol_ln_kp,
        mol_eint=mol_eint,
        mol_d0=mol_d0,
        n_mol=np.array(n_mol, dtype=np.int32),
        spec_sig=np.array(spec_sig),
        full_h5py=np.array(1, dtype=np.int32),
    )
    print(f"[Physics] Built modern statmech cache -> {cache_path}")


def get_statmech_tables(molecule_specs, atomic_weights: np.ndarray, data_dir: str = DEFAULT_PHYSICS_DIR):
    """Return compiled modern statmech tables: ``(lnT_min, lnT_step, U_atom, ip1, ip2, ip3, mol_ln_kp, mol_eint, mol_d0)``."""
    global _STATMECH_CACHE
    abs_dir = os.path.abspath(data_dir)
    spec_sig = _compute_statmech_spec_sig(molecule_specs, atomic_weights)
    cache_key = (abs_dir, spec_sig, int(HAS_H5PY))
    if _STATMECH_CACHE is not None and _STATMECH_CACHE[0] == cache_key:
        return _STATMECH_CACHE[1]

    cache_path = os.path.join(data_dir, "compiled_statmech_v5.npz")
    need_build = not os.path.exists(cache_path)
    if not need_build:
        try:
            with np.load(cache_path) as npz:
                if "spec_sig" in npz:
                    if str(npz["spec_sig"].item()) != spec_sig:
                        need_build = True
                elif HAS_H5PY or int(npz["n_mol"]) != len(molecule_specs):
                    need_build = True
                if HAS_H5PY and (("full_h5py" not in npz) or int(npz["full_h5py"]) != 1):
                    need_build = True
                if ("ip3_ev" not in npz) or (npz["U_atom"].ndim != 3) or (npz["U_atom"].shape[2] != 4):
                    need_build = True
        except Exception:
            need_build = True

    if need_build:
        _build_statmech_cache(cache_path, molecule_specs, atomic_weights, data_dir)

    with np.load(cache_path) as npz:
        full_flag = int(npz["full_h5py"]) if "full_h5py" in npz else 0
        tables = (
            float(npz["lnT_min"]),
            float(npz["lnT_step"]),
            np.ascontiguousarray(npz["U_atom"], dtype=np.float64),
            np.ascontiguousarray(npz["ip1_ev"], dtype=np.float64),
            np.ascontiguousarray(npz["ip2_ev"], dtype=np.float64),
            np.ascontiguousarray(npz["ip3_ev"], dtype=np.float64),
            np.ascontiguousarray(npz["mol_ln_kp"], dtype=np.float64),
            np.ascontiguousarray(npz["mol_eint"], dtype=np.float64),
            np.ascontiguousarray(npz["mol_d0"], dtype=np.float64),
        )
    _STATMECH_ACTIVE_SIG[abs_dir] = f"{spec_sig}:h5={full_flag}"
    _STATMECH_CACHE = (cache_key, tables)
    return tables


def get_statmech_cache_sig(molecule_specs, atomic_weights: np.ndarray, data_dir: str = DEFAULT_PHYSICS_DIR) -> str:
    """Return the active statmech table signature (spec hash + full_h5py build flag)."""
    abs_dir = os.path.abspath(data_dir)
    if abs_dir not in _STATMECH_ACTIVE_SIG:
        get_statmech_tables(molecule_specs, atomic_weights, data_dir)
    return _STATMECH_ACTIVE_SIG[abs_dir]


# ---------------------------------------------------------------------------
# 2. Stehle & Hutcheon (1999) Hydrogen Stark+Doppler Profile Tables
# ---------------------------------------------------------------------------
def _sh99_cell_integral(ln_prof_col: np.ndarray, dnu_scaled: np.ndarray, ne: float) -> float:
    """Return 2 * int phi_nu d(Delta_nu) of one SH99/TB09 cell (trapezoid + Delta_nu^-5/2 Holtsmark tail)."""
    F0 = 1.25e-9 * (ne ** (2.0 / 3.0))
    x = dnu_scaled * F0
    x[0] = 0.0
    y = np.exp(np.minimum(ln_prof_col, 700.0))
    return 2.0 * (float(_trapezoid(y, x)) + float(y[-1] * x[-1] / 1.5))


def _fill_sh99_missing_cells(data: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Fill missing/corrupted (ne, T) cells in H Stark tables with F0 ~ ne^(2/3) rescaling, then
    renormalize high-ne (ne >= 1e17 cm^-3) cells to unit area.

    Cells whose tabulated profile integrates to < 0.05 (e.g. two corrupted raw SH99 H(3->4) cells at
    ne = 1e12, T = 3.2e5 / 6.3e5 K) are treated as missing. At ne >= 1e17 the Stark width is resolved by
    the Delta_nu / F0 grid, so the trapezoid + Holtsmark-tail area is accurate to ~1%; cells there whose
    area deviates by > 2% (Paschen tables fall to 0.45-0.89) are rescaled to unit area.
    """
    n_trans = len(data["n_lo"])
    ln_prof_flat = np.array(data["ln_prof_flat"], dtype=np.float64, copy=True)
    lam_nm_flat = np.array(data["lam_nm_flat"], dtype=np.float64, copy=True)
    ln_nes_flat = np.asarray(data["ln_nes_flat"], dtype=np.float64)
    ln_dnu_flat = np.asarray(data["ln_dnu_flat"], dtype=np.float64)
    for it in range(n_trans):
        nT = int(data["temps_len"][it])
        nNe = int(data["nes_len"][it])
        nX = int(data["dnu_len"][it])
        ne_off = int(data["nes_off"][it])
        x_off = int(data["dnu_off"][it])
        l_off = int(data["lam_off"][it])
        p_off = int(data["prof_off"][it])
        sub_ln_ne = ln_nes_flat[ne_off : ne_off + nNe]
        sub_nes = np.exp(sub_ln_ne)
        sub_dnu_sc = np.exp(ln_dnu_flat[x_off : x_off + nX])
        sub_lam = lam_nm_flat[l_off : l_off + nNe * nT].reshape(nNe, nT)
        sub_p = ln_prof_flat[p_off : p_off + nX * nNe * nT].reshape(nX, nNe, nT)
        valid = (sub_lam > 0.0) & (np.max(sub_p, axis=0) > -690.0) & np.all(np.isfinite(sub_p), axis=0)
        for j in range(nNe):
            for i in range(nT):
                if valid[j, i] and _sh99_cell_integral(sub_p[:, j, i], sub_dnu_sc.copy(), float(sub_nes[j])) < 0.05:
                    valid[j, i] = False
        if not np.all(valid):
            vj, vi = np.nonzero(valid)
            if len(vj) > 0:
                bj, bi = np.nonzero(~valid)
                scale_j = max(float(nNe - 1), 1.0)
                scale_i = max(float(nT - 1), 1.0)
                for j, i in zip(bj, bi):
                    d2 = ((vj - j) / scale_j) ** 2 + ((vi - i) / scale_i) ** 2
                    best = int(np.argmin(d2))
                    sj, si = int(vj[best]), int(vi[best])
                    # Tables store ln(phi_nu [Hz^-1]) vs Delta_nu / F0 with F0 ~ ne^(2/3);
                    # rescale by F0(ne_donor) / F0(ne_target) so 2 * int phi_nu d(Delta_nu) = 1.
                    dln_f0 = (2.0 / 3.0) * (float(sub_ln_ne[j]) - float(sub_ln_ne[sj]))
                    sub_p[:, j, i] = np.maximum(sub_p[:, sj, si] - dln_f0, -700.0)
                    if sub_lam[j, i] <= 0.0:
                        sub_lam[j, i] = sub_lam[sj, si]
        for j in range(nNe):
            if sub_nes[j] < 1.0e17:
                continue
            for i in range(nT):
                integ = _sh99_cell_integral(sub_p[:, j, i], sub_dnu_sc.copy(), float(sub_nes[j]))
                if 0.15 < integ < 5.0 and abs(integ - 1.0) > 0.02:
                    sub_p[:, j, i] = np.maximum(sub_p[:, j, i] - math.log(integ), -700.0)
    out = dict(data)
    out["ln_prof_flat"] = np.ascontiguousarray(ln_prof_flat)
    out["lam_nm_flat"] = np.ascontiguousarray(lam_nm_flat)
    return out


def _hydrogen_hlinop_gf(n_lo: int, n_up: int) -> float:
    """Accurate Goldwire/HLINOP oscillator strength g_lo * f_{n_lo, n_up} for H I."""
    nf = float(n_lo)
    mf = float(n_up)
    ginf = 0.2027 / (nf ** 0.71)
    gca = 0.124 / nf
    fkn = 1.9603 * nf
    wtc = 0.45 - 2.4 / (nf ** 3) * (nf - 1.0)
    fk = fkn * ((mf / ((mf - nf) * (mf + nf))) ** 3)
    xmn12 = (mf - nf) ** 1.2
    wt_f = (xmn12 - 1.0) / (xmn12 + wtc)
    f_nm = fk * (1.0 - wt_f * ginf - (0.222 + gca / mf) * (1.0 - wt_f))
    return (2.0 * nf * nf) * f_nm


def _parse_tb09_series_entries(
    tb09_path: str, n_lo_keep: Tuple[int, ...] = (4,)
) -> List[Tuple[int, int, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Parse Tremblay & Bergeron (2009) ``tremblay.dat`` (SYNSPEC 54) into SH99-compatible line tuples.

    Returns a list of ``(n_lo, n_up, log_gf, temps, nes, ln_dnu, lam_nm, ln_prof)`` where:
      - ``ln_dnu`` has index 0 = -80.0 (line center) and ``1..N`` = ``ln(Delta_nu [Hz] / F0 [esu])``
      - ``lam_nm`` has shape ``(n_ne, n_T)`` [nm]
      - ``ln_prof`` has shape ``(n_dnu, n_ne, n_T)`` storing ``ln(phi_nu [Hz^-1])``
    """
    with open(tb09_path, "r", encoding="ascii", errors="replace") as f:
        raw_lines = f.readlines()

    idx = 0

    def _next_tokens() -> List[str]:
        nonlocal idx
        while idx < len(raw_lines):
            s = raw_lines[idx].strip()
            idx += 1
            if s:
                return s.split()
        return []

    tok0 = _next_tokens()
    if not tok0:
        raise ValueError(f"Empty Tremblay & Bergeron (2009) table: {tb09_path}")
    ntab = int(tok0[0])
    keep_set = set(n_lo_keep)
    c_ang = C_LIGHT * 1.0e8
    ryd_h_ev = RYD_EV * (1.0 / (1.0 + 5.44617021487e-4))
    ln10 = math.log(10.0)

    entries: List[Tuple[int, int, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for _ in range(ntab):
        nlly = int(_next_tokens()[0])
        headers = []
        for _ in range(nlly):
            vals: List[str] = []
            while len(vals) < 11:
                vals.extend(_next_tokens())
            headers.append(
                (
                    int(vals[0]),
                    int(vals[1]),
                    float(vals[2]),
                    float(vals[3]),
                    float(vals[4]),
                    float(vals[5]),
                    float(vals[6]),
                    float(vals[7]),
                    int(vals[8]),
                    int(vals[9]),
                    int(vals[10]),
                )
            )
        for i_lo, j_up, almin, anemin, tmin, dla, dle, dlt, nwl, nne, nt in headers:
            # Skip per-transition header line (e.g. 'nl= 4 nu= 5')
            while idx < len(raw_lines) and not raw_lines[idx].strip():
                idx += 1
            if idx >= len(raw_lines):
                raise ValueError(f"Truncated tremblay.dat before nl={i_lo} nu={j_up}")
            idx += 1
            prof_log10 = np.empty((nne, nt, nwl), dtype=np.float64)
            for ine in range(nne):
                for it in range(nt):
                    row_vals: List[float] = []
                    while len(row_vals) < nwl + 1:
                        row_vals.extend(float(x) for x in _next_tokens())
                    prof_log10[ine, it, :] = row_vals[1 : nwl + 1]
            if i_lo not in keep_set:
                continue

            temps = np.ascontiguousarray(10.0 ** (tmin + np.arange(nt, dtype=np.float64) * dlt), dtype=np.float64)
            nes = np.ascontiguousarray(10.0 ** (anemin + np.arange(nne, dtype=np.float64) * dle), dtype=np.float64)
            alpha = 10.0 ** (almin + np.arange(nwl, dtype=np.float64) * dla)  # Angstrom / esu

            dE_ev = ryd_h_ev * (1.0 / float(i_lo * i_lo) - 1.0 / float(j_up * j_up))
            wl0_nm = 1239.8419842 / dE_ev
            wl0_A = wl0_nm * 10.0
            scale_nu_over_alpha = c_ang / (wl0_A * wl0_A)  # (Delta_nu / F0) / alpha [Hz / Angstrom]

            ln_dnu = np.empty(nwl + 1, dtype=np.float64)
            ln_dnu[0] = -80.0
            ln_dnu[1:] = np.log(np.maximum(alpha * scale_nu_over_alpha, 1.0e-30))

            lam_nm = np.full((nne, nt), wl0_nm, dtype=np.float64)
            F0_arr = 1.25e-9 * (nes ** (2.0 / 3.0))
            # Convert log10(S(alpha)) [Angstrom^-1 * esu] -> ln(phi_nu) [Hz^-1]
            # phi_nu = S(alpha) * (wl0_A^2 / c_ang) / F0
            ln_conv = np.log((wl0_A * wl0_A) / (c_ang * F0_arr))  # shape (nne,)
            # Transpose (nne, nt, nwl) -> (nwl, nne, nt) and prepend alpha=0 plateau at index 0
            valid_mask = (prof_log10 > -99.0) & np.isfinite(prof_log10)
            ln_s_grid = np.where(valid_mask, ln10 * prof_log10 + ln_conv[:, None, None], -700.0)
            ln_s_grid = np.maximum(ln_s_grid, -700.0)
            ln_prof = np.empty((nwl + 1, nne, nt), dtype=np.float64)
            ln_prof[1:, :, :] = np.transpose(ln_s_grid, (2, 0, 1))
            ln_prof[0, :, :] = ln_prof[1, :, :]

            log_gf = math.log10(_hydrogen_hlinop_gf(i_lo, j_up))
            entries.append((i_lo, j_up, log_gf, temps, nes, ln_dnu, lam_nm, np.ascontiguousarray(ln_prof)))
    return entries


def _append_packed_h_entries(
    base_data: Dict[str, np.ndarray],
    extra_entries: List[Tuple[int, int, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> Dict[str, np.ndarray]:
    """Append additional (n_lo, n_up, ...) Stark profile transitions onto a packed SH99 dictionary."""
    if not extra_entries:
        return base_data
    existing = set(zip(base_data["n_lo"].tolist(), base_data["n_up"].tolist()))
    to_add = [e for e in extra_entries if (e[0], e[1]) not in existing]
    if not to_add:
        return base_data

    n_lo_list = base_data["n_lo"].tolist()
    n_up_list = base_data["n_up"].tolist()
    log_gf_list = base_data["log_gf"].tolist()
    temps_off = base_data["temps_off"].tolist()
    temps_len = base_data["temps_len"].tolist()
    nes_off = base_data["nes_off"].tolist()
    nes_len = base_data["nes_len"].tolist()
    dnu_off = base_data["dnu_off"].tolist()
    dnu_len = base_data["dnu_len"].tolist()
    lam_off = base_data["lam_off"].tolist()
    prof_off = base_data["prof_off"].tolist()

    temps_chunks = [np.ascontiguousarray(base_data["temps_flat"], dtype=np.float64)]
    ln_nes_chunks = [np.ascontiguousarray(base_data["ln_nes_flat"], dtype=np.float64)]
    dnu_chunks = [np.ascontiguousarray(base_data["ln_dnu_flat"], dtype=np.float64)]
    lam_chunks = [np.ascontiguousarray(base_data["lam_nm_flat"], dtype=np.float64)]
    prof_chunks = [np.ascontiguousarray(base_data["ln_prof_flat"], dtype=np.float64)]

    t_cur = len(temps_chunks[0])
    ne_cur = len(ln_nes_chunks[0])
    x_cur = len(dnu_chunks[0])
    l_cur = len(lam_chunks[0])
    p_cur = len(prof_chunks[0])

    for i_lo, j_up, log_gf, temps, nes, ln_dnu, lam_nm, ln_prof in to_add:
        n_lo_list.append(int(i_lo))
        n_up_list.append(int(j_up))
        log_gf_list.append(float(log_gf))

        temps_off.append(t_cur)
        temps_len.append(len(temps))
        t_cur += len(temps)
        temps_chunks.append(temps)

        nes_off.append(ne_cur)
        nes_len.append(len(nes))
        ne_cur += len(nes)
        ln_nes_chunks.append(np.log(nes))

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

    return {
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
        "temps_flat": np.ascontiguousarray(np.concatenate(temps_chunks)),
        "ln_nes_flat": np.ascontiguousarray(np.concatenate(ln_nes_chunks)),
        "ln_dnu_flat": np.ascontiguousarray(np.concatenate(dnu_chunks)),
        "lam_nm_flat": np.ascontiguousarray(np.concatenate(lam_chunks)),
        "ln_prof_flat": np.ascontiguousarray(np.concatenate(prof_chunks)),
    }


def get_stehle_hutcheon_tables(data_dir: str = DEFAULT_PHYSICS_DIR) -> Dict[str, np.ndarray]:
    """Load and pack Stehle & Hutcheon (1999) Lyman/Balmer/Paschen + Tremblay & Bergeron (2009) Brackett tables."""
    global _SH_CACHE
    if _SH_CACHE is not None:
        return _SH_CACHE

    cache_v5 = os.path.join(data_dir, "compiled_stehle_hutcheon_v5.npz")
    cache_v4 = os.path.join(data_dir, "compiled_stehle_hutcheon_v4.npz")
    cache_v3 = os.path.join(data_dir, "compiled_stehle_hutcheon_v3.npz")
    cache_v2 = os.path.join(data_dir, "compiled_stehle_hutcheon_v2.npz")
    cache_v1 = os.path.join(data_dir, "compiled_stehle_hutcheon_v1.npz")
    if not os.path.exists(cache_v5):
        base_packed: Optional[Dict[str, np.ndarray]] = None
        built_clean = False
        if HAS_H5PY:
            ensure_physics_files(data_dir, files=_SH99_FILES)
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
            base_packed = _fill_sh99_missing_cells(raw_dict)
            built_clean = True
        else:
            for legacy_path in (cache_v4, cache_v3, cache_v2, cache_v1):
                if os.path.exists(legacy_path):
                    print(
                        f"[Physics] WARNING: h5py unavailable; falling back to legacy {os.path.basename(legacy_path)} "
                        "(install h5py and rebuild compiled_stehle_hutcheon_v5.npz for F0-rescaled, renormalized cells)."
                    )
                    with np.load(legacy_path) as npz:
                        base_packed = _fill_sh99_missing_cells({k: np.ascontiguousarray(npz[k]) for k in npz.files})
                    break
            if base_packed is None:
                raise ImportError("h5py is required to load Stehle-Hutchson hydrogen profiles.")

        tb09_path = os.path.join(data_dir, "tremblay.dat")
        if not (os.path.exists(tb09_path) and os.path.getsize(tb09_path) > 0):
            try:
                _download_atomic_file(
                    _SYNPLE_TB09_URL,
                    tb09_path,
                    "Tremblay & Bergeron (2009) H I Stark tables",
                    timeout=(15.0, 30.0),
                )
            except Exception as exc:
                print(f"[Physics] WARNING: Could not download tremblay.dat ({exc}); Brackett lines will use Hooper/Griem fallback.")
        if os.path.exists(tb09_path) and os.path.getsize(tb09_path) > 0:
            tb_entries = _parse_tb09_series_entries(tb09_path, n_lo_keep=(4,))
            packed = _fill_sh99_missing_cells(_append_packed_h_entries(base_packed, tb_entries))
            if built_clean:
                save_npz_atomic(cache_v5, compressed=False, **packed)
                print(
                    f"[Physics] Packed Stehle-Hutcheon (1999) + Tremblay-Bergeron (2009) Brackett "
                    f"({len(packed['n_lo'])} transitions) -> {cache_v5}"
                )
            _SH_CACHE = packed
            return _SH_CACHE

        _SH_CACHE = base_packed
        return _SH_CACHE

    with np.load(cache_v5) as npz:
        _SH_CACHE = {k: np.ascontiguousarray(npz[k]) for k in npz.files}
    return _SH_CACHE


def get_sh99_cache_sig(sh_data: Dict[str, np.ndarray]) -> str:
    """Return deterministic SHA-1 signature of the active SH99/TB09 hydrogen profile table."""
    h = hashlib.sha1()
    h.update(b"shv5:")
    for key in ("n_lo", "n_up", "log_gf"):
        arr = np.ascontiguousarray(sh_data[key])
        h.update(arr.tobytes())
    prof = np.ascontiguousarray(sh_data["ln_prof_flat"], dtype=np.float64)
    h.update(f"{prof.shape}".encode("ascii"))
    h.update(np.ascontiguousarray(prof[::997]).tobytes())
    return h.hexdigest()[:12]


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
    return l_sh, ntot, ninn, ph1, ph2


def _eval_phfit2_sigma_mb(nz: int, ne: int, e_ev: np.ndarray, ph_data) -> np.ndarray:
    """Vectorized evaluation of Verner (1996) total ground-state cross-section [Mb]."""
    l_sh, ntot, ninn, ph1, ph2 = ph_data
    nout = int(ntot[ne])
    if nz == ne and nz > 18:
        nout = 7
    if nz == ne + 1 and nz in (20, 21, 22, 25, 26):
        nout = 7

    nint = int(ninn[ne])
    if nz in (15, 17, 19) or (nz > 20 and nz != 26):
        einn = 0.0
    elif ne < 3:
        einn = 1.0e30
    else:
        einn = float(ph1[1, nz, ne, nint])
    has_ph2 = ph2[1, nz, ne] >= 1.0e-30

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

        do_ph2 = has_ph2 and (
            (is_sh >= nout) or (is_sh >= nout - 1 and (5 <= ne <= 10 or 13 <= ne <= 18))
        )
        if do_ph2:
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
                tot[m] += s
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
            elif ne > 18:
                # For 3d transition metals (e.g. Fe II, nz=26, ne=25), ph2 covers the combined outer
                # shells (is_sh > nint, i.e. 3d + 4s) below einn, while ph1(3d) + ph1(4s) take over >= einn.
                tot[m] += np.where(em < einn, s, s1)
            else:
                tot[m] += s
        elif has_ph2 and is_sh > nint and is_sh < nout and not (5 <= ne <= 10 or 13 <= ne <= 18):
            # Below einn, outer-shell cross-section is already included in ph2 (avoids 3d double counting < 56 nm).
            tot[m] += np.where(em >= einn, s1, 0.0)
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
    # Repair known upstream 1-digit typo in Korg's Borysow (2002) H2-H2 table at 500 cm^-1 (20 um),
    # where 6000 K and 7000 K are listed as -45.85 instead of -44.85 (a spurious 10x drop from 5000 K).
    i_500 = np.where(np.isclose(wn_grid, 500.0, atol=1.0e-6))[0]
    i_6k7k = np.where(t_grid >= 5999.0)[0]
    for r_idx in i_500:
        for c_idx in i_6k7k:
            if abs(float(h2h2_raw[r_idx, c_idx]) - (-45.85)) < 1.0e-3:
                h2h2_raw[r_idx, c_idx] = -44.85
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

    save_npz_atomic(
        cache_npz,
        compressed=False,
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
    """Stream an ExoPhoto .photo or .photo.bz2 slice up to ``wl_max_nm`` [nm], rejecting truncated streams."""
    wls: List[float] = []
    sigs: List[float] = []
    is_bz2 = url.endswith(".bz2")

    def _consume_line(ln: str) -> bool:
        p = ln.split()
        if len(p) >= 2:
            try:
                w = float(p[0])
                sg = float(p[1])
            except ValueError:
                return False
            wls.append(w)
            sigs.append(sg)
            return w > wl_max_nm
        return False

    reached_max = False
    dl_bytes = 0
    total_bytes = 0
    has_ce = False
    dec = bz2.BZ2Decompressor() if is_bz2 else None

    with session.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        ctype = (r.headers.get("content-type") or "").lower()
        if "text/html" in ctype:
            raise IOError(f"Refusing HTML response (Content-Type: {ctype}) for ExoPhoto {url}")
        total_bytes = int(r.headers.get("content-length", 0) or 0)
        has_ce = bool(r.headers.get("content-encoding"))
        rem = ""
        for chunk in r.iter_content(chunk_size=65536):
            if not chunk:
                continue
            dl_bytes += len(chunk)
            raw_bytes = dec.decompress(chunk) if dec is not None else chunk
            if not raw_bytes:
                continue
            txt = rem + raw_bytes.decode("ascii", errors="replace")
            lns = txt.split("\n")
            rem = lns[-1]
            for ln in lns[:-1]:
                if _consume_line(ln):
                    reached_max = True
                    break
            if reached_max:
                break
        if (not reached_max) and rem:
            p = rem.split()
            if len(p) >= 2:
                try:
                    w = float(p[0])
                    sg = float(p[1])
                    if w <= wl_max_nm + 1.0:
                        wls.append(w)
                        sigs.append(sg)
                        if w > wl_max_nm:
                            reached_max = True
                except ValueError:
                    pass

    if len(wls) < 100 or wls[-1] < wl_max_nm - 1.0:
        end_w = wls[-1] if wls else -1.0
        raise IOError(
            f"Truncated ExoPhoto data for {url}: got {len(wls)} points ending at {end_w:.2f} nm (< {wl_max_nm - 1.0:.1f} nm)"
        )
    if not reached_max:
        if dec is not None:
            if not dec.eof:
                raise IOError(f"Truncated bz2 ExoPhoto stream for {url}")
        elif total_bytes > 0 and (not has_ce) and dl_bytes != total_bytes:
            raise IOError(f"Truncated ExoPhoto stream for {url}: got {dl_bytes} of {total_bytes} bytes")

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
    abs_dir = os.path.abspath(data_dir)
    if abs_dir in _MOL_PHOTO_CACHE:
        return _MOL_PHOTO_CACHE[abs_dir]

    cache_path = os.path.join(data_dir, "compiled_mol_photodiss_v1.npz")
    if os.path.exists(cache_path):
        try:
            with np.load(cache_path) as npz:
                out = {k: np.ascontiguousarray(npz[k]) for k in npz.files}
            req_keys = ("wl_nm", "T_oh", "ln_oh", "T_ch", "ln_ch", "T_nh", "ln_nh", "h2o_wl", "h2o_sig_mb")
            if not all(k in out for k in req_keys):
                raise IOError("missing required arrays")
            if "mol_photo_complete" in out and not bool(np.asarray(out["mol_photo_complete"]).item()):
                raise IOError("marked incomplete")
            for arr_key, exp_sha in _EXPECTED_EXOPHOTO_SHA256.items():
                arr_bytes = np.ascontiguousarray(out[arr_key], dtype=np.float32).tobytes()
                got_sha = hashlib.sha256(arr_bytes).hexdigest().lower()
                if got_sha != exp_sha.lower():
                    raise IOError(
                        f"SHA-256 mismatch for {arr_key}: expected {exp_sha[:16]}..., got {got_sha[:16]}..."
                    )
            if not (len(out["h2o_wl"]) > 2 and float(np.max(out["h2o_sig_mb"])) > 0.0):
                raise IOError("empty Leiden H2O UV table")
            out["mol_photo_complete"] = np.bool_(True)
            _MOL_PHOTO_CACHE[abs_dir] = out
            return out
        except Exception as exc:
            print(f"[Physics] WARNING: Cached compiled_mol_photodiss_v1.npz failed integrity check ({exc}); rebuilding.")

    wl_grid = np.round(np.arange(82.8, _EXOPHOTO_WL_MAX_NM + 1.0e-6, 0.1), 1).astype(np.float64)
    n_wl = len(wl_grid)
    ln_floor = math.log(1.0e-35)

    sess = requests.Session()
    sess.headers["User-Agent"] = "Mozilla/5.0 (compatible; SPHERA/2.0; +https://www.exomol.com)"
    all_complete = True

    def _compile_exophoto(
        mol_label: str,
        arr_key: str,
        temps: Tuple[int, ...],
        url_tmpl: str,
    ) -> Tuple[np.ndarray, np.ndarray]:
        nonlocal all_complete
        t_arr = np.asarray(temps, dtype=np.float64)
        ln_grid = np.full((n_wl, len(temps)), ln_floor, dtype=np.float32)
        try:
            for j, t_val in enumerate(temps):
                w_s, sg_cm2 = _stream_exophoto_slice(sess, url_tmpl.format(T=t_val), wl_max_nm=_EXOPHOTO_WL_MAX_NM)
                sig_interp = np.zeros(n_wl, dtype=np.float64)
                valid = (wl_grid >= w_s[0]) & (wl_grid <= w_s[-1])
                if np.any(valid):
                    sig_interp[valid] = np.interp(wl_grid[valid], w_s, np.maximum(sg_cm2, 0.0))
                sig_mb = sig_interp * 1.0e18
                ln_grid[:, j] = np.log(np.maximum(sig_mb, 1.0e-35)).astype(np.float32)
            ln_grid = np.ascontiguousarray(ln_grid, dtype=np.float32)
            exp_sha = _EXPECTED_EXOPHOTO_SHA256.get(arr_key)
            if exp_sha:
                got_sha = hashlib.sha256(ln_grid.tobytes()).hexdigest().lower()
                if got_sha != exp_sha.lower():
                    raise IOError(
                        f"SHA-256 mismatch for compiled ExoPhoto {arr_key}: expected {exp_sha[:16]}..., got {got_sha[:16]}..."
                    )
            print(f"[Physics] Compiled ExoPhoto {mol_label} ({len(temps)} T knots, {wl_grid[0]:.1f}-{wl_grid[-1]:.1f} nm).")
        except Exception as exc:
            all_complete = False
            ln_grid.fill(np.float32(ln_floor))
            print(f"[Physics] WARNING: Could not fetch ExoPhoto {mol_label} ({exc}); continuing with zero UV photodissociation for this species.")
        return t_arr, ln_grid

    t_oh, ln_oh = _compile_exophoto(
        "OH (MYTHOS)",
        "ln_oh",
        _EXOPHOTO_OH_TEMPS,
        "https://www.exomol.com/db/OH/16O-1H/photo-MYTHOS/16O-1H__photo-MYTHOS__82.8-2000.0__{T:04d}__0__0.1.photo",
    )
    t_ch, ln_ch = _compile_exophoto(
        "CH (SBYT)",
        "ln_ch",
        _EXOPHOTO_CH_TEMPS,
        "https://www.exomol.com/db/CH/12C-1H/photo-SBYT/12C-1H__photo-SBYT__90.0-1000000.0__{T:05d}__0__0.1.photo.bz2",
    )
    t_nh, ln_nh = _compile_exophoto(
        "NH (2kNigHt)",
        "ln_nh",
        _EXOPHOTO_NH_TEMPS,
        "https://www.exomol.com/db/NH/14N-1H/photo-2kNigHt/14N-1H__photo-2kNigHt__91.2-1000000__{T:05d}K__0bar__0.1.photo.bz2",
    )

    try:
        ensure_physics_files(data_dir, files=_LEIDEN_PHOTO_FILES)
        h2o_wl, h2o_sig_cm2 = _parse_leiden_photo_txt(os.path.join(data_dir, "H2O_0.1nm.txt"))
        h2o_sig_mb = np.ascontiguousarray(h2o_sig_cm2 * 1.0e18, dtype=np.float64)
        print(f"[Physics] Loaded Leiden H2O UV photoabsorption ({len(h2o_wl)} pts, {h2o_wl[0]:.1f}-{h2o_wl[-1]:.1f} nm).")
    except Exception as exc:
        all_complete = False
        h2o_wl = np.array([100.0, 200.0], dtype=np.float64)
        h2o_sig_mb = np.zeros(2, dtype=np.float64)
        print(f"[Physics] WARNING: Could not load Leiden H2O_0.1nm.txt ({exc}); continuing with zero H2O UV photodissociation.")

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
        "mol_photo_complete": np.bool_(all_complete),
    }
    if all_complete:
        os.makedirs(data_dir, exist_ok=True)
        save_npz_atomic(cache_path, compressed=False, **out)
        _MOL_PHOTO_CACHE[abs_dir] = out
    return out


def _download_atomic_file(
    url: str,
    dest: str,
    label: str,
    timeout: Tuple[float, float] = (15.0, 60.0),
) -> None:
    """Download a remote physics file atomically if missing or empty."""
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    part = dest + ".part"
    sess = requests.Session()
    sess.headers["User-Agent"] = "Mozilla/5.0 (compatible; SPHERA/2.0)"
    print(f"[Physics] Downloading {label} -> {dest}")
    fn = os.path.basename(dest)
    try:
        with sess.get(url, stream=True, timeout=timeout) as r:
            r.raise_for_status()
            ctype = r.headers.get("content-type", "")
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
                            print(f"[Physics]   {fn}: {pct}% ({dl / 1e6:.1f}/{total / 1e6:.1f} MB)")
            if total > 0 and not r.headers.get("content-encoding") and dl != total:
                raise IOError(f"Incomplete download for {fn}: got {dl} of {total} bytes")
        _validate_downloaded_file(part, fn, content_type=ctype, expected_sha256=_EXPECTED_SHA256.get(fn))
        os.replace(part, dest)
    except Exception:
        if os.path.exists(part):
            try:
                os.remove(part)
            except OSError:
                pass
        raise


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
    _download_atomic_file(_EXOMOL_ALLARD_NA_URL, na_gz, "ExoMolOP 23Na (Allard 2019 wings)", timeout=(15.0, 180.0))
    _download_atomic_file(_EXOMOL_ALLARD_K_URL, k_gz, "ExoMolOP 39K (Allard 2016 wings)", timeout=(15.0, 180.0))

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
    save_npz_atomic(cache_path, compressed=False, **out)
    print(
        f"[Physics] Compiled Allard alkali wings: Na{na_ln.shape} ({na_wl[0]:.0f}-{na_wl[-1]:.0f} nm), "
        f"K{k_ln.shape} ({k_wl[0]:.0f}-{k_wl[-1]:.0f} nm) -> {os.path.basename(cache_path)}"
    )
    _ALLARD_ALKALI_CACHE = out
    return out


def get_allard_cache_sig(allard_data: Dict[str, np.ndarray]) -> str:
    """Return deterministic SHA-1 signature of the active Allard (2016, 2019) alkali wing tables."""
    h = hashlib.sha1()
    h.update(b"allard_v2:")
    for key in ("na_T", "na_logP", "na_wl_nm", "k_T", "k_logP", "k_wl_nm"):
        h.update(np.ascontiguousarray(allard_data[key]).tobytes())
    for key in ("na_ln_xsec", "k_ln_xsec"):
        arr = np.ascontiguousarray(allard_data[key], dtype=np.float32)
        h.update(f"{arr.shape}".encode("ascii"))
        h.update(np.ascontiguousarray(arr.ravel()[::997]).tobytes())
    return h.hexdigest()[:12]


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
    abs_dir = os.path.abspath(data_dir)
    if abs_dir in _BARKLEM_ABO_CACHE:
        return _BARKLEM_ABO_CACHE[abs_dir]

    cache_path = os.path.join(data_dir, "compiled_barklem_abo_v1.npz")
    req_keys = ("z", "ion", "wl_vac_nm", "e_low_cm1", "sigma_a02", "alpha")
    if os.path.exists(cache_path):
        try:
            with np.load(cache_path) as npz:
                out = {k: np.ascontiguousarray(npz[k]) for k in req_keys if k in npz.files}
            if len(out) == len(req_keys) and len(out["wl_vac_nm"]) > 0:
                _BARKLEM_ABO_CACHE[abs_dir] = out
                return out
        except Exception:
            pass

    os.makedirs(data_dir, exist_ok=True)
    for fn, url, label in _BARKLEM_ABO_FILES:
        dest = os.path.join(data_dir, fn)
        try:
            _download_atomic_file(url, dest, label, timeout=(15.0, 30.0))
        except Exception as exc:
            print(f"[Physics] WARNING: Could not obtain {fn} ({exc}); falling back to Kurucz/Unsöld vdW.")
            _BARKLEM_ABO_CACHE[abs_dir] = None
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
        _BARKLEM_ABO_CACHE[abs_dir] = None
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
    save_npz_atomic(cache_path, compressed=False, **out)
    print(f"[Physics] Compiled Barklem ABO tables ({len(wl_vac_nm):,} lines) -> {os.path.basename(cache_path)}")
    _BARKLEM_ABO_CACHE[abs_dir] = out
    return out


def _build_mg1_ln_sigma(
    path: str, nu_hz: np.ndarray, T_grid: np.ndarray, lnT_U: np.ndarray, U: np.ndarray
) -> np.ndarray:
    """Return ln(sigma [Mb]) of Mg I bound-free absorption, shape ``(len(nu_hz), len(T_grid))``.

    LTE sum over the TOPbase levels per neutral Mg atom, including stimulated emission, in the layout of
    ``bf_cross-sections.h5``. TOPbase tabulates each level from its own threshold upwards; the threshold is moved to
    the NIST binding energy (``_MG1_NIST_LEVELS_EV``).
    """
    with open(path, "r", encoding="ascii") as f:
        lines = f.read().splitlines()
    e_ph = H_PLANCK * np.asarray(nu_hz, dtype=np.float64) / EV_TO_ERG
    kT = K_BOLTZ * np.asarray(T_grid, dtype=np.float64) / EV_TO_ERG
    U_T = np.maximum(np.interp(np.log(T_grid), lnT_U, U), 1.0)
    sig = np.zeros((len(e_ph), len(kT)), dtype=np.float64)
    i = 1  # line 0: nuclear charge and electron number
    while True:
        mult, L, parity, idx = (int(v) for v in lines[i].split())
        if mult == 0:
            break
        n = int(lines[i + 1].split()[1])
        tab = np.array([ln.split() for ln in lines[i + 3 : i + 3 + n]], dtype=np.float64)
        i += 3 + n
        e_ev = tab[:, 0] * RYD_EV
        nist = _MG1_NIST_LEVELS_EV.get((mult, L, parity), ())
        binding = _MG1_IP_EV - nist[idx - 1] if idx <= len(nist) else float(e_ev[0])
        sig_level = np.interp(e_ph, e_ev - e_ev[0] + binding, tab[:, 1], left=0.0, right=0.0)
        pop = mult * (2 * L + 1) * np.exp(-np.minimum((_MG1_IP_EV - binding) / kT, 600.0)) / U_T
        sig += sig_level[:, None] * pop[None, :]
    sig *= -np.expm1(-e_ph[:, None] / kT[None, :])
    with np.errstate(divide="ignore"):
        return np.maximum(np.log(sig), -300.0)


class ModernContinuumMaster:
    """In-memory modern continuum cross-section evaluator (41 independent physical channels)."""

    def __init__(self, data_dir: str = DEFAULT_PHYSICS_DIR):
        if not HAS_H5PY:
            raise ImportError("h5py is required to load modern continuum tables.")
        ensure_physics_files(data_dir, files=_CONTINUUM_FILES)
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

        # 3) NORAD + TOPbase metal/He II bf: log10T (31,), nu (60185,), ln(sigma_Mb) (60185, 31)
        self.tb_ln_sig: Dict[str, np.ndarray] = {}
        with h5py.File(os.path.join(data_dir, "bf_cross-sections.h5"), "r") as f:
            lT0 = float(f["logT_min"][()])
            lT1 = float(f["logT_max"][()])
            nu0 = float(f["nu_min"][()])
            nu1 = float(f["nu_max"][()])
            cs = f["cross-sections"]
            sample_sp = cs[TOPBASE_SPECS[0][2]]
            nT_tb, nNu_tb = sample_sp.shape
            self.tb_logT = np.linspace(lT0, lT1, nT_tb, dtype=np.float64)
            self.tb_nu = np.linspace(nu0, nu1, nNu_tb, dtype=np.float64)
            for _, _, sp in TOPBASE_SPECS:
                # Store transposed (nNu, nT) for contiguous wavelength interpolation; clamp -Inf -> -300
                raw_tb = np.asarray(cs[sp][()], dtype=np.float64).T
                raw_tb = np.where(np.isfinite(raw_tb), np.maximum(raw_tb, -300.0), -300.0)
                self.tb_ln_sig[sp] = np.ascontiguousarray(raw_tb)
        # Mg I: the edges in bf_cross-sections.h5 are misplaced; rebuild the table from the TOPbase levels
        with h5py.File(os.path.join(data_dir, "partition_funcs.h5"), "r") as pf:
            u_mg1 = np.asarray(pf["Mg I"][()], dtype=np.float64)
            pf_lnT = np.linspace(float(pf["logT_min"][()]), float(pf["logT_max"][()]), len(u_mg1), dtype=np.float64)
        self.tb_ln_sig["Mg I"] = np.ascontiguousarray(
            _build_mg1_ln_sigma(
                os.path.join(data_dir, "topbase_mg1_p12.12.dat"), self.tb_nu, 10.0 ** self.tb_logT, pf_lnT, u_mg1
            )
        )
        # LTE-weighted excited-edge cross-sections scale as exp(-E_exc / kT): interpolate ln(sigma)
        # linearly in 1/T (ascending axis = reversed log10 T knots) instead of in log10 T.
        self.tb_invT_rev = np.ascontiguousarray((1.0 / (10.0 ** self.tb_logT))[::-1], dtype=np.float64)
        self.tb_ln_sig_rev: Dict[str, np.ndarray] = {
            sp: np.ascontiguousarray(arr[:, ::-1], dtype=np.float64) for sp, arr in self.tb_ln_sig.items()
        }

        # 4) Verner (1996) phfit2
        self.ph_data = _parse_phfit2(os.path.join(data_dir, "phfit2.f"))
        # Atomic partition function interpolator from partition_funcs.h5 for Verner species
        self.verner_U: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
        with h5py.File(os.path.join(data_dir, "partition_funcs.h5"), "r") as pf:
            pf_lnTs = np.linspace(float(pf["logT_min"][()]), float(pf["logT_max"][()]), len(pf["Fe I"][()]), dtype=np.float64)
            verner_species = [(z, ion) for z, ion, *_ in VERNER_SPECS] + [
                (z, ion) for z, ion, *_ in _TOPBASE_VERNER_GROUND_SUPPLEMENTS.values()
            ]
            for z, ion in verner_species:
                if (z, ion) in self.verner_U:
                    continue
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
        self.refresh_mol_photodiss()

    def refresh_mol_photodiss(self) -> None:
        """Load or retry ExoPhoto (OH, CH, NH) + Leiden (H2O) UV photodissociation tables."""
        mp = get_mol_photodiss_tables(self.data_dir)
        self.mp_wl = mp["wl_nm"]
        self.mp_T_oh = mp["T_oh"]
        self.mp_ln_oh = mp["ln_oh"]
        self.mp_T_ch = mp["T_ch"]
        self.mp_ln_ch = mp["ln_ch"]
        self.mp_T_nh = mp["T_nh"]
        self.mp_ln_nh = mp["ln_nh"]
        self.mp_h2o_wl = mp["h2o_wl"]
        self.mp_h2o_sig_mb = mp["h2o_sig_mb"]
        self.mol_photo_complete = bool(np.asarray(mp.get("mol_photo_complete", False)).item())

    def eval_channels(self, wl_nm: np.ndarray, T: float) -> np.ndarray:
        """Evaluate all continuum channels at temperature ``T`` [K] on ``wl_nm`` [nm]."""
        wl = np.asarray(wl_nm, dtype=np.float64)
        nLam = len(wl)
        out = np.zeros((N_CONT_CHANNELS, nLam), dtype=np.float64)

        T_c = max(float(T), 100.0)
        wl_cm = np.maximum(wl * 1.0e-7, 1.0e-10)
        wl_um = np.maximum(wl * 1.0e-3, 1.0e-4)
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
        out[CH_HM_BF] = hm * 1.0e18 * stim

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
            out[CH_HI_BF_0 + idx_n] = sig * stim

        # Channel 7: John (1994) He- free-free [1e-26 cm^4/dyn, includes stimulated emission]
        theta_he = 5040.0 / T_c
        f_he = _bilinear_interp_grid(
            np.log(wl_um),
            math.log(theta_he),
            _HE_MINUS_FF_LN_LAM,
            _HE_MINUS_FF_LN_THETA,
            _HE_MINUS_FF_F_NORM,
            clamp_y=True,
            zero_outside_x=False,
        )
        out[CH_HEM_FF] = np.maximum(f_he, 0.0) * (wl_um * wl_um) * math.sqrt(theta_he)

        # Channels 8..16: NORAD / NIST-shifted TOPbase metal + He II bf (already LTE-weighted & stim-corrected),
        # plus Verner (1996) phfit2 ground-state supplementation strictly redward of the unshifted Al I edge.
        logT10 = math.log10(T_c)
        lnT_c = math.log(T_c)

        def _ground_pop(z_val: int, ion_val: int, g_ground: object) -> Tuple[float, float]:
            u_x, u_y = self.verner_U[(z_val, ion_val)]
            u_val = max(float(np.interp(lnT_c, u_x, u_y)), 1.0)
            if isinstance(g_ground, tuple):
                g_eff = sum(gj * math.exp(-min(ej / kT_ev, 500.0)) for gj, ej in g_ground)
            else:
                g_eff = float(g_ground)
            return u_val, min(g_eff / u_val, 1.0)

        for j, (_, _, sp) in enumerate(TOPBASE_SPECS):
            ln_s = _bilinear_interp_grid(
                nu, 1.0 / T_c, self.tb_nu, self.tb_invT_rev, self.tb_ln_sig_rev[sp], clamp_y=True, zero_outside_x=True
            )
            # Inside bf_cross-sections.h5, invalid/zero entries are -Inf / < -80; outside [nu_min, nu_max], ln_s = 0 -> zero explicitly!
            in_band = (nu >= self.tb_nu[0]) & (nu <= self.tb_nu[-1]) & (ln_s > -80.0) & np.isfinite(ln_s)
            res = np.zeros(nLam, dtype=np.float64)
            res[in_band] = np.exp(np.minimum(ln_s[in_band], 80.0))
            sup = _TOPBASE_VERNER_GROUND_SUPPLEMENTS.get(sp)
            if sup is not None:
                z_s, ion_s, ne_s, g_gd_s, wl_h5_drop_nm = sup
                m_gap = wl_nm > wl_h5_drop_nm
                if np.any(m_gap):
                    _, pop_gd_s = _ground_pop(z_s, ion_s, g_gd_s)
                    res[m_gap] += _eval_phfit2_sigma_mb(z_s, ne_s, e_ev[m_gap], self.ph_data) * pop_gd_s * stim[m_gap]
            out[CH_TOPBASE_0 + j] = res

        # Channels 17..29: Verner (1996) phfit2 ground state + low-lying NIST excited edges (neutrals + ions)
        for j, (z, ion, ne_el, g_gd, exc_edges) in enumerate(VERNER_SPECS):
            U_val, pop_gd = _ground_pop(z, ion, g_gd)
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
            out[CH_VERNER_0 + j] = (sig_gd + sig_ex) * stim

        # Channels 30..31: van Hoof et al. (2014) positive-ion free-free Z=1 and Z=2 (1e38 * cm^5 * stim)
        log10_u = np.log10(np.maximum(H_PLANCK * nu / (K_BOLTZ * T_c), 1.0e-30))
        ff_prefac = 1.0e38 * 3.6919e8 * (T_c ** -0.5) * (nu ** -3) * stim
        gff_z1 = np.maximum(
            _bilinear_interp_grid(
                log10_u, math.log10(RYD_EV / kT_ev), self.vh_log10_u, self.vh_log10_g2, self.vh_gff, clamp_y=True, zero_outside_x=False
            ),
            0.1,
        )
        out[CH_FF_Z1] = ff_prefac * gff_z1
        gff_z2 = np.maximum(
            _bilinear_interp_grid(
                log10_u, math.log10(4.0 * RYD_EV / kT_ev), self.vh_log10_u, self.vh_log10_g2, self.vh_gff, clamp_y=True, zero_outside_x=False
            ),
            0.1,
        )
        out[CH_FF_Z2] = ff_prefac * gff_z2

        # Channel 32: Stancil (1994) H2+ bf+ff (1e39 * cm^5 * stim)
        if T_c >= 500.0:
            T_st = max(min(T_c, float(self.st_T[-1])), float(self.st_T[0]))
            sig_ff = _bilinear_interp_grid(wl_A, T_st, self.st_lam_ff_A, self.st_T, self.st_sig_ff, clamp_y=True, zero_outside_x=True)
            # Log-linear Arrhenius interpolation in 1/T inside Stancil grid; Boltzmann + bf excitation extension below 3150 K
            if T_c >= float(self.st_T[0]):
                sig_bf = _bilinear_interp_grid(wl_A, T_st, self.st_lam_bf_A, self.st_T, self.st_sig_bf, clamp_y=True, zero_outside_x=True)
                inv_T_rev = 1.0 / self.st_T[::-1]
                ln_K_rev = np.log(self.st_K[::-1])
                K_st = math.exp(float(np.interp(1.0 / T_c, inv_T_rev, ln_K_rev)))
            else:
                T_s0 = float(self.st_T[0])
                T_s1 = float(self.st_T[1])
                s_bf0 = _bilinear_interp_grid(wl_A, T_s0, self.st_lam_bf_A, self.st_T, self.st_sig_bf, clamp_y=True, zero_outside_x=True)
                s_bf1 = _bilinear_interp_grid(wl_A, T_s1, self.st_lam_bf_A, self.st_T, self.st_sig_bf, clamp_y=True, zero_outside_x=True)
                db_st = (1.0 / T_s0) - (1.0 / T_s1)
                c2_e_st = np.where(
                    (s_bf0 > 1.0e-40) & (s_bf1 > s_bf0),
                    np.log(np.maximum(s_bf1, 1.0e-40) / np.maximum(s_bf0, 1.0e-40)) / db_st,
                    0.0,
                )
                sig_bf = s_bf0 * np.exp(-np.minimum(c2_e_st * ((1.0 / T_c) - (1.0 / T_s0)), 500.0))
                # Reduced-Arrhenius extension: strip exp(-D0/kT) from Stancil K(T) at the two lowest knots and
                # extrapolate the remaining power law T^p_k (p_k ~ -0.42) instead of an ad hoc T^1.5.
                d0_h2p_ev = 2.6507
                kT_s0_ev = K_BOLTZ * T_s0 / EV_TO_ERG
                kT_s1_ev = K_BOLTZ * T_s1 / EV_TO_ERG
                p_k = (
                    (math.log(float(self.st_K[1])) + d0_h2p_ev / kT_s1_ev)
                    - (math.log(float(self.st_K[0])) + d0_h2p_ev / kT_s0_ev)
                ) / math.log(T_s1 / T_s0)
                K_st = (
                    float(self.st_K[0])
                    * ((T_c / T_s0) ** p_k)
                    * math.exp(min(-d0_h2p_ev / kT_ev + d0_h2p_ev / kT_s0_ev, 0.0))
                )
            out[CH_H2P] = 1.0e39 * (sig_bf / max(K_st, 1.0e-12) + sig_ff) * stim

        # Channels 33..36: HITRAN (Abel+ 2011, 2012; Gustafsson & Frommhold 2011) + Borysow (2002) CIA (1e45 * cm^5)
        if T_c <= 11500.0:
            # 33: H2-H2 (HITRAN Abel+2011 over its full T<=3000 K, 20..10000 cm^-1 domain;
            # Borysow 2002 ratio-anchored at wn=10000 cm^-1 for wn>10000 cm^-1 and at T=3000 K for T>3000 K)
            if T_c <= 8000.0:
                def _eval_bor_h2h2(wn_q: np.ndarray, T_eval: float) -> np.ndarray:
                    T_tbl = max(1000.0, min(T_eval, 7000.0))
                    b_log = _bilinear_interp_grid(
                        wn_q, T_tbl, self.bor_wn, self.bor_T, self.bor_h2h2, True, True
                    )
                    in_b = (wn_q >= self.bor_wn[0]) & (wn_q <= self.bor_wn[-1])
                    st_b = 1.0 - np.exp(-np.minimum(C2_CM_K * wn_q / T_eval, 500.0))
                    return np.where(in_b, (10.0 ** b_log) * st_b, 0.0)

                bor_T = _eval_bor_h2h2(wn_cm1, T_c)
                wn_seam_arr = np.array([10000.0], dtype=np.float64)
                in_hit_wn = (wn_cm1 >= 20.0) & (wn_cm1 <= 10000.0)
                hi_wn = wn_cm1 > 10000.0

                if T_c <= 3000.0:
                    hit_22 = _eval_hitran_cia_blocks(wn_cm1, T_c, self.hit_h2h2)
                    hit_seam = float(_eval_hitran_cia_blocks(wn_seam_arr, T_c, self.hit_h2h2)[0])
                    if T_c < 200.0:
                        t_sc = (T_c / 200.0) ** 0.5
                        hit_22 = hit_22 * t_sc
                        hit_seam *= t_sc
                    bor_seam = float(_eval_bor_h2h2(wn_seam_arr, T_c)[0])
                    r_uv = (hit_seam / bor_seam) if bor_seam > 1.0e-60 else 0.0
                    c22 = np.where(in_hit_wn & (hit_22 > 0.0), hit_22, 0.0)
                    c22 = np.where(hi_wn, bor_T * r_uv, c22)
                else:
                    hit_3000 = _eval_hitran_cia_blocks(wn_cm1, 3000.0, self.hit_h2h2)
                    bor_3000 = _eval_bor_h2h2(wn_cm1, 3000.0)
                    hit_seam_3k = float(_eval_hitran_cia_blocks(wn_seam_arr, 3000.0, self.hit_h2h2)[0])
                    bor_seam_3k = float(_eval_bor_h2h2(wn_seam_arr, 3000.0)[0])
                    r_uv_3k = (hit_seam_3k / bor_seam_3k) if bor_seam_3k > 1.0e-60 else 0.0
                    ext_in = np.where(bor_3000 > 1.0e-60, hit_3000 * (bor_T / np.maximum(bor_3000, 1.0e-60)), 0.0)
                    c22 = np.where(in_hit_wn & (hit_3000 > 0.0), ext_in, 0.0)
                    c22 = np.where(hi_wn, bor_T * r_uv_3k, c22)
                out[CH_CIA_H2H2] = 1.0e45 * c22

            # 34: H2-He (HITRAN Abel+ 2012, T=200..9900 K, wn=20..20000 cm^-1)
            if T_c <= 10500.0:
                c2he = _eval_hitran_cia_blocks(wn_cm1, T_c, self.hit_h2he)
                if T_c < 200.0:
                    c2he = c2he * ((T_c / 200.0) ** 0.5)
                out[CH_CIA_H2HE] = 1.0e45 * c2he

            # 35: H2-H (HITRAN Gustafsson & Frommhold 2011, T=1000..2500 K; extrapolate rising power law above T_max)
            if T_c <= 10500.0:
                t_max_h2h = float(self.hit_h2h[-1][0]) if self.hit_h2h else 2500.0
                c2h = _eval_hitran_cia_blocks(wn_cm1, min(T_c, t_max_h2h), self.hit_h2h)
                if T_c < 1000.0:
                    c2h = c2h * ((T_c / 1000.0) ** 0.5)
                elif T_c > t_max_h2h:
                    if len(self.hit_h2h) >= 2 and float(self.hit_h2h[-2][0]) < t_max_h2h:
                        t_prev_h2h = float(self.hit_h2h[-2][0])
                        c2h_prev = _eval_hitran_cia_blocks(wn_cm1, t_prev_h2h, self.hit_h2h)
                        ok_h2h = (c2h > 0.0) & (c2h_prev > 0.0)
                        pwr = np.full_like(c2h, 1.3)
                        if np.any(ok_h2h):
                            pwr[ok_h2h] = np.clip(
                                np.log(c2h[ok_h2h] / c2h_prev[ok_h2h]) / math.log(t_max_h2h / t_prev_h2h),
                                0.0,
                                2.2,
                            )
                        c2h = c2h * ((T_c / t_max_h2h) ** pwr)
                    else:
                        c2h = c2h * ((T_c / t_max_h2h) ** 1.3)
                out[CH_CIA_H2H] = 1.0e45 * c2h

            # 36: He-H (HITRAN Gustafsson & Frommhold 2011, T=1500..11000 K)
            cheh = _eval_hitran_cia_blocks(wn_cm1, T_c, self.hit_heh)
            if T_c < 1500.0:
                cheh = cheh * ((T_c / 1500.0) ** 0.5)
            out[CH_CIA_HEH] = 1.0e45 * cheh

        # Channels 37..40: Molecular UV photodissociation continua (OH, CH, NH, H2O) [Mb * stim]
        if T_c <= 15000.0:
            mp_w_lo = float(self.mp_wl[0])
            mp_w_hi = float(self.mp_wl[-1])
            for ch_idx, t_ax, ln_tbl in (
                (CH_UV_OH, self.mp_T_oh, self.mp_ln_oh),
                (CH_UV_CH, self.mp_T_ch, self.mp_ln_ch),
                (CH_UV_NH, self.mp_T_nh, self.mp_ln_nh),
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
                out[CH_UV_H2O] = res_w

        return out


def _get_continuum_master(
    data_dir: str = DEFAULT_PHYSICS_DIR,
    retry_incomplete: bool = False,
) -> ModernContinuumMaster:
    abs_dir = os.path.abspath(data_dir)
    if abs_dir not in _CONT_MASTER_CACHE:
        _CONT_MASTER_CACHE[abs_dir] = ModernContinuumMaster(data_dir)
        return _CONT_MASTER_CACHE[abs_dir]
    master = _CONT_MASTER_CACHE[abs_dir]
    if not master.mol_photo_complete and (
        retry_incomplete or os.path.exists(os.path.join(data_dir, "compiled_mol_photodiss_v1.npz"))
    ):
        master.refresh_mol_photodiss()
    return master


def evaluate_continuum_channels_from_grid(
    wl_nm: np.ndarray,
    T: float,
    wl_grid_nm: np.ndarray,
    cont_logT_grid: np.ndarray,
    cont_table: np.ndarray,
) -> np.ndarray:
    """Interpolate continuum channels at ``wl_nm`` and ``T`` from a pre-tabulated continuum grid."""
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
    use_log = (v0 > 0.0) & (v1 > 0.0)
    out = w0 * v0 + wT * v1
    if np.any(use_log):
        out[use_log] = np.exp(w0 * np.log(v0[use_log]) + wT * np.log(v1[use_log]))
    return np.ascontiguousarray(out, dtype=np.float64)


def _find_cached_continuum_grid(data_dir: str) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Return in-memory or current-version disk-cached ``(wl_grid_nm, cont_logT_grid, cont_table)``."""
    abs_dir = os.path.abspath(data_dir)
    if abs_dir in _CONT_GRID_WL_CACHE:
        return _CONT_GRID_WL_CACHE[abs_dir]
    if not os.path.isdir(abs_dir):
        return None
    best_res: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None
    best_rank = (-1, -1.0)
    for fn in os.listdir(abs_dir):
        if not (fn.startswith("cont_grid_") and fn.endswith(".npz")):
            continue
        cand = os.path.join(abs_dir, fn)
        try:
            mtime = os.path.getmtime(cand)
            with np.load(cand) as npz:
                if "cache_ver" not in npz.files or str(npz["cache_ver"].item()) != _CONT_GRID_VER:
                    continue
                if not ("mol_photo_complete" in npz.files and bool(npz["mol_photo_complete"].item())):
                    continue
                if "wl_grid_nm" not in npz.files:
                    continue
                wl_g = np.ascontiguousarray(npz["wl_grid_nm"], dtype=np.float64)
                lT = np.ascontiguousarray(npz["logT_grid"], dtype=np.float64)
                tbl = np.ascontiguousarray(npz["cont_table"], dtype=np.float32)
                if (
                    len(lT) == len(CONT_LOGT_GRID)
                    and np.allclose(lT, CONT_LOGT_GRID, rtol=0.0, atol=1.0e-9)
                    and tbl.shape == (len(CONT_LOGT_GRID), N_CONT_CHANNELS, len(wl_g))
                ):
                    rank = (len(wl_g), mtime)
                    if rank > best_rank:
                        best_rank = rank
                        best_res = (wl_g, lT, tbl)
        except Exception:
            pass
    if best_res is not None:
        _CONT_GRID_WL_CACHE[abs_dir] = best_res
    return best_res


def evaluate_continuum_channels_at_wl(wl_nm: np.ndarray, T: float, data_dir: str = DEFAULT_PHYSICS_DIR) -> np.ndarray:
    """Evaluate all 41 modern continuum channels at arbitrary wavelength array ``wl_nm`` and ``T``."""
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
    """Return cached ``(CONT_LOGT_GRID, cont_table)`` of shape ``(55, 41, N_lam)`` float32.

    The table is intentionally stored in float32 (halves RAM/disk/VRAM; ~1e-6 relative rounding,
    far below the interpolation error). CPU and GPU kernels widen each value to float64 before the
    log-linear temperature interpolation, so no arithmetic is performed in single precision.
    """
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

    def _cont_cache_path(tag: bytes, include_grid: bool = False) -> str:
        h = hashlib.sha256()
        h.update(tag)
        if include_grid:
            h.update(f":nch{N_CONT_CHANNELS}:mol_photo_complete=1:".encode("ascii"))
            h.update(CONT_LOGT_GRID.tobytes())
        h.update(f"{len(wl_arr)}".encode("ascii"))
        h.update(wl_arr.tobytes())
        return os.path.join(data_dir, f"cont_grid_{h.hexdigest()[:16]}.npz")

    cache_path = _cont_cache_path(_CONT_GRID_VER.encode("ascii"), include_grid=True)
    if os.path.exists(cache_path):
        try:
            with np.load(cache_path) as npz:
                ver_ok = ("cache_ver" in npz.files) and (str(npz["cache_ver"].item()) == _CONT_GRID_VER)
                mol_photo_ok = ("mol_photo_complete" in npz.files) and bool(npz["mol_photo_complete"].item())
                lT = np.ascontiguousarray(npz["logT_grid"], dtype=np.float64)
                tbl = np.ascontiguousarray(npz["cont_table"], dtype=np.float32)
                shape_ok = tbl.shape == (len(lT), N_CONT_CHANNELS, len(wl_arr))
                grid_ok = len(lT) == len(CONT_LOGT_GRID) and np.allclose(lT, CONT_LOGT_GRID, rtol=0.0, atol=1.0e-9)
                if ver_ok and mol_photo_ok and shape_ok and grid_ok:
                    try:
                        os.utime(cache_path, None)
                    except OSError:
                        pass
                    _CONT_GRID_CACHE[key] = (lT, tbl)
                    _CONT_GRID_WL_CACHE[abs_dir] = (wl_arr, lT, tbl)
                    return lT, tbl
        except Exception:
            pass

    master = _get_continuum_master(data_dir, retry_incomplete=True)
    nT = len(CONT_LOGT_GRID)
    tbl = np.empty((nT, N_CONT_CHANNELS, len(wl_arr)), dtype=np.float32)
    for iT, lT in enumerate(CONT_LOGT_GRID):
        tbl[iT] = master.eval_channels(wl_arr, 10.0 ** float(lT)).astype(np.float32)

    if not master.mol_photo_complete:
        print(
            "[Physics] WARNING: ExoPhoto/Leiden UV photodissociation data incomplete; "
            "keeping continuum grid in memory only (not cached to disk) so future runs will retry."
        )
        return CONT_LOGT_GRID, tbl

    save_npz_atomic(
        cache_path,
        compressed=True,
        compresslevel=1,
        logT_grid=CONT_LOGT_GRID,
        cont_table=tbl,
        wl_grid_nm=wl_arr,
        cache_ver=np.array(_CONT_GRID_VER),
        mol_photo_complete=np.bool_(True),
    )
    saved_sz = os.path.getsize(cache_path) if os.path.exists(cache_path) else tbl.nbytes
    print(
        f"[Physics] Built modern continuum grid cache "
        f"({saved_sz / 1e6:.1f} MB on disk, {tbl.nbytes / 1e6:.1f} MB raw) -> {os.path.basename(cache_path)}"
    )
    _CONT_GRID_CACHE[key] = (CONT_LOGT_GRID, tbl)
    _CONT_GRID_WL_CACHE[abs_dir] = (wl_arr, CONT_LOGT_GRID, tbl)
    prune_stale_continuum_caches(data_dir, keep_paths={os.path.abspath(cache_path)})
    return CONT_LOGT_GRID, tbl


def prune_stale_continuum_caches(
    data_dir: str = DEFAULT_PHYSICS_DIR,
    stale_tmp_age_s: float = 3600.0,
    max_bytes: Optional[int] = None,
    keep_paths: Optional[set] = None,
) -> Tuple[int, int]:
    """Remove obsolete continuum grid versions, stale temp files, and optional LRU excess from ``data_dir``."""
    if not data_dir or not os.path.isdir(data_dir):
        return 0, 0
    keep = {os.path.abspath(p) for p in keep_paths} if keep_paths else set()
    obsolete_compiled = {
        "compiled_statmech_v1.npz",
        "compiled_statmech_v2.npz",
        "compiled_statmech_v3.npz",
        "compiled_statmech_v4.npz",
        "compiled_stehle_hutcheon_v1.npz",
        "compiled_stehle_hutcheon_v2.npz",
        "compiled_stehle_hutcheon_v3.npz",
        "compiled_allard_alkali_v1.npz",
    }
    removed = 0
    freed = 0
    valid_cont_paths: List[str] = []
    for fn in os.listdir(data_dir):
        fp = os.path.join(data_dir, fn)
        if not os.path.isfile(fp):
            continue
        ap = os.path.abspath(fp)
        remove = False
        if fn in obsolete_compiled:
            remove = True
        elif fn.endswith(".tmp.npz"):
            remove = is_stale_tmp_file(fp, stale_tmp_age_s)
        elif fn.startswith("cont_grid_") and fn.endswith(".npz"):
            if ap in keep:
                valid_cont_paths.append(ap)
                continue
            try:
                with np.load(fp) as npz:
                    ver = str(npz["cache_ver"].item()) if "cache_ver" in npz.files else ""
                    mol_ok = ("mol_photo_complete" in npz.files) and bool(npz["mol_photo_complete"].item())
                if ver != _CONT_GRID_VER or not mol_ok:
                    remove = True
                else:
                    valid_cont_paths.append(ap)
            except Exception:
                remove = True
        if remove:
            try:
                sz = int(os.path.getsize(fp))
                os.remove(fp)
                removed += 1
                freed += sz
            except OSError:
                pass
    budget = _env_max_cache_bytes("SPHERA_MAX_CONT_CACHE_GB") if max_bytes is None else max_bytes
    lru_rem, lru_freed = prune_lru_by_budget(valid_cont_paths, budget, keep_paths=keep)
    return removed + lru_rem, freed + lru_freed


def cleanup_stale_caches(
    work_dir: Optional[str] = None,
    stale_tmp_age_s: float = 3600.0,
    max_atomic_gb: Optional[float] = None,
    max_exomol_gb: Optional[float] = None,
    max_continuum_gb: Optional[float] = None,
) -> Dict[str, Tuple[int, int]]:
    """Prune superseded continuum, atomic, and ExoMol cache files under ``work_dir`` (default repo root)."""
    root = os.path.abspath(work_dir if work_dir is not None else os.path.join(os.path.dirname(__file__), ".."))
    pdir = os.path.join(root, "physics_data")
    adir = os.path.join(root, "atomic_cache")
    edir = os.path.join(root, "exomol_data")

    from .atomic_opacity import _prune_stale_atomic_caches
    from .exomol_opacity import prune_stale_exomol_caches

    return {
        "continuum": prune_stale_continuum_caches(
            pdir,
            stale_tmp_age_s=stale_tmp_age_s,
            max_bytes=(int(max_continuum_gb * 1.0e9) if max_continuum_gb is not None else None),
        ),
        "atomic": _prune_stale_atomic_caches(
            adir,
            stale_tmp_age_s=stale_tmp_age_s,
            max_bytes=(int(max_atomic_gb * 1.0e9) if max_atomic_gb is not None else None),
        ),
        "exomol": prune_stale_exomol_caches(
            edir,
            stale_tmp_age_s=stale_tmp_age_s,
            max_bytes=(int(max_exomol_gb * 1.0e9) if max_exomol_gb is not None else None),
        ),
    }


if __name__ == "__main__":
    from .abundances import ATOMIC_WEIGHTS
    from .eos_chemistry import MOLECULE_SPECS

    d = ensure_physics_files()
    lt0, dlt, Ua, ip1, ip2, ip3, lkp, eint, d0 = get_statmech_tables(MOLECULE_SPECS, ATOMIC_WEIGHTS, d)
    sh = get_stehle_hutcheon_tables(d)
    master = _get_continuum_master(d)
    wl_probe = np.array([121.567, 150.0, 210.0, 300.0, 486.1, 656.3, 1650.0, 2200.0], dtype=np.float64)
    ch_5000 = master.eval_channels(wl_probe, 5000.0)
    ch_2800 = master.eval_channels(wl_probe, 2800.0)
    idx_c3 = [m.name for m in MOLECULE_SPECS].index("C3")
    i3000 = int(round((math.log(3000.0) - lt0) / dlt))
    print(f"[Verify] Statmech loaded: U_atom{Ua.shape}, mols={lkp.shape[1]}, C3 lnKp(3000K)={lkp[i3000, idx_c3]:.3f}, D0(C3)={d0[idx_c3]:.3f} eV")
    print(f"[Verify] SH99 loaded: {len(sh['n_lo'])} transitions, flat profile len={len(sh['ln_prof_flat']):,}")
    print(f"[Verify] Metal bf at 210 nm, 5000 K (FeI, AlI, MgI, SiI): {ch_5000[CH_TOPBASE_0 + 7, 2]:.3e}, {ch_5000[CH_TOPBASE_0 + 3, 2]:.3e}, {ch_5000[CH_TOPBASE_0 + 2, 2]:.3e}, {ch_5000[CH_TOPBASE_0 + 4, 2]:.3e} Mb")
    print(f"[Verify] Mol UV pdiss at 150/300 nm, 2800 K (OH, CH, NH, H2O@121.6): {ch_2800[CH_UV_OH, 1]:.2f}/{ch_2800[CH_UV_OH, 3]:.2f}, {ch_2800[CH_UV_CH, 1]:.2f}/{ch_2800[CH_UV_CH, 3]:.2f}, {ch_2800[CH_UV_NH, 1]:.2f}/{ch_2800[CH_UV_NH, 3]:.2f}, {ch_2800[CH_UV_H2O, 0]:.2f} Mb")
    print(f"[Verify] H- bf at 486 nm, 5000 K: {ch_5000[CH_HM_BF, 4]:.2f} Mb | CIA H2-H2 at 2200 nm, 2800 K: {ch_2800[CH_CIA_H2H2, 7]:.3e} | CIA H2-He: {ch_2800[CH_CIA_H2HE, 7]:.3e} e-45 cm^5")
