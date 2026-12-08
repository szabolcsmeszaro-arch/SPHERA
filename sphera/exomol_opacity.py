"""ExoMol molecular opacity downloader, parser, and OS cross-section engine."""

import bz2
import gzip
import hashlib
import json
import math
import os
import re
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import requests

from .abundances import SOLAR_C12_C13, SOLAR_O16_O18, SOLAR_TI_ISOTOPES
from .atomic_opacity import _voigt_humlicek
from .constants import C2_CM_K, C_LIGHT, M_U, PI

try:
    import h5py
    HAS_H5PY = True
except ImportError:
    HAS_H5PY = False

try:
    from numba import njit, prange
except ImportError:
    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        def wrapper(func):
            return func
        return wrapper

    prange = range

# Curated ExoMol registry: mol -> (exomol_slug, iso_slug, dataset_candidates, prefer_xsec_h5, mass_amu)
EXOMOL_REGISTRY: Dict[str, Tuple[str, str, Tuple[str, ...], bool, float]] = {
    "H2O": ("H2O", "1H2-16O", ("POKAZATEL", "BT2"), True, 18.01056),
    "TiO": ("TiO", "48Ti-16O", ("Toto",), True, 63.866),
    "CO": ("CO", "12C-16O", ("Li2015",), False, 27.99491),
    "OH": ("OH", "16O-1H", ("MYTHOS", "MoLLIST-OH"), False, 17.00274),
    "CN": ("CN", "12C-14N", ("KTPSYT", "Trihybrid", "MoLLIST"), False, 26.00307),
    "CH": ("CH", "12C-1H", ("MoLLIST",), False, 13.00783),
    "NH": ("NH", "14N-1H", ("2kNigHt", "kNigHt", "MoLLIST-NH"), False, 15.01090),
    "SiO": ("SiO", "28Si-16O", ("SiOUVenIR", "EBJT"), False, 43.97184),
    "SiH": ("SiH", "28Si-1H", ("SiGHTLY",), False, 28.98475),
    "MgH": ("MgH", "24Mg-1H", ("XAB", "MoLLIST"), False, 24.99287),
    "CaH": ("CaH", "40Ca-1H", ("XAB", "MoLLIST"), False, 40.97042),
    "FeH": ("FeH", "56Fe-1H", ("MoLLIST",), False, 56.94276),
    "VO": ("VO", "51V-16O", ("HyVO", "VOMYT"), True, 66.93900),
    "ZrO": ("ZrO", "90Zr-16O", ("ZorrO", "SB"), False, 105.899),
    "C2": ("C2", "12C2", ("8states", "Yueqi"), False, 24.00000),
    "HCN": ("HCN", "1H-12C-14N", ("Harris",), True, 27.01090),
    "C2H2": ("C2H2", "12C2-1H2", ("aCeTY",), True, 26.01565),
    "CH4": ("CH4", "12C-1H4", ("MM", "YT34to10"), True, 16.03130),
    "NH3": ("NH3", "14N-1H3", ("CoYuTe",), True, 17.02655),
    "CO2": ("CO2", "12C-16O2", ("UCL-4000",), True, 43.98983),
    "H2S": ("H2S", "1H2-32S", ("AYT2",), True, 33.98772),
    "AlO": ("AlO", "27Al-16O", ("ATP",), True, 42.97645),
    "CrH": ("CrH", "52Cr-1H", ("MoLLIST",), False, 52.94834),
    "TiH": ("TiH", "48Ti-1H", ("MoLLIST",), False, 48.95577),
    "NaH": ("NaH", "23Na-1H", ("Rivlin",), False, 23.99759),
    "SH": ("SH", "32S-1H", ("GYT",), False, 32.97990),
    "CS": ("CS", "12C-32S", ("JnK",), False, 43.97207),
    "HF": ("HF", "1H-19F", ("Coxon-Hajig",), False, 20.00623),
    "HCl": ("HCl", "1H-35Cl", ("HITRAN-HCl",), False, 35.97668),
    "CaOH": ("CaOH", "40Ca-16O-1H", ("OYT6",), True, 56.9652),
    "C3": ("C3", "12C3", ("AtLast",), True, 36.0000),
}

# Multi-isotopologue registry for 13C, 18O, and Ti (46,47,48,49,50) isotopologues.
# Index 0 MUST remain the primary isotopologue (stored in exomol_data/<mol>/).
# Entries: (mol_slug, iso_formula, iso_slug, dataset_candidates, prefer_xsec_h5, mass_amu)
EXOMOL_ISOTOPOLOGUES: Dict[str, Tuple[Tuple[str, str, str, Tuple[str, ...], bool, float], ...]] = {
    "CO": (
        ("CO", "(12C)(16O)", "12C-16O", ("Li2015",), False, 27.994915),
        ("CO", "(13C)(16O)", "13C-16O", ("Li2015",), False, 28.998270),
        ("CO", "(12C)(18O)", "12C-18O", ("Li2015",), False, 29.999160),
        ("CO", "(13C)(18O)", "13C-18O", ("Li2015",), False, 31.002515),
    ),
    "CN": (
        ("CN", "(12C)(14N)", "12C-14N", ("KTPSYT", "Trihybrid", "MoLLIST"), False, 26.003074),
        ("CN", "(13C)(14N)", "13C-14N", ("KTPSYT", "Trihybrid"), False, 27.006429),
    ),
    "CH": (
        ("CH", "(12C)(1H)", "12C-1H", ("MoLLIST",), False, 13.007825),
        ("CH", "(13C)(1H)", "13C-1H", ("MoLLIST",), False, 14.011180),
    ),
    "C2": (
        ("C2", "(12C)2", "12C2", ("8states", "Yueqi"), False, 24.000000),
        ("C2", "(12C)(13C)", "12C-13C", ("8states",), False, 25.003355),
        ("C2", "(13C)2", "13C2", ("8states",), False, 26.006710),
    ),
    "C3": (
        ("C3", "(12C)3", "12C3", ("AtLast",), True, 36.000000),
        ("C3", "(12C)(12C)(13C)", "12C-12C-13C", ("AtLast",), True, 37.003355),
        ("C3", "(12C)(13C)(12C)", "12C-13C-12C", ("AtLast",), True, 37.003355),
    ),
    "HCN": (
        ("HCN", "(1H)(12C)(14N)", "1H-12C-14N", ("Harris",), True, 27.010899),
        ("HCN", "(1H)(13C)(14N)", "1H-13C-14N", ("Larner",), False, 28.014254),
    ),
    "SiO": (
        ("SiO", "(28Si)(16O)", "28Si-16O", ("SiOUVenIR", "EBJT"), False, 43.971842),
        ("SiO", "(28Si)(18O)", "28Si-18O", ("SiOUVenIR", "EBJT"), False, 45.976087),
    ),
    "TiO": (
        ("TiO", "(48Ti)(16O)", "48Ti-16O", ("Toto",), True, 63.942861),
        ("TiO", "(46Ti)(16O)", "46Ti-16O", ("Toto",), True, 61.947547),
        ("TiO", "(47Ti)(16O)", "47Ti-16O", ("Toto",), True, 62.946678),
        ("TiO", "(49Ti)(16O)", "49Ti-16O", ("Toto",), True, 64.942785),
        ("TiO", "(50Ti)(16O)", "50Ti-16O", ("Toto",), True, 65.939706),
    ),
    "CO2": (
        ("CO2", "(12C)(16O)2", "12C-16O2", ("UCL-4000", "Dozen"), True, 43.989830),
        ("CO2", "(13C)(16O)2", "13C-16O2", ("Dozen",), True, 44.993185),
        ("CO2", "(16O)(12C)(18O)", "16O-12C-18O", ("Dozen",), True, 45.994075),
        ("CO2", "(16O)(13C)(18O)", "16O-13C-18O", ("Dozen",), True, 46.997430),
    ),
    "AlO": (
        ("AlO", "(27Al)(16O)", "27Al-16O", ("ATP",), True, 42.976450),
        ("AlO", "(27Al)(18O)", "27Al-18O", ("ATP",), False, 44.980695),
    ),
    "CS": (
        ("CS", "(12C)(32S)", "12C-32S", ("JnK",), False, 43.972070),
        ("CS", "(13C)(32S)", "13C-32S", ("JnK",), False, 44.975425),
    ),
}

_HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; SPHERA/2.0; +https://www.exomol.com)"
}

# Pressure grid [dyn/cm^2] for pressure-broadened ExoMol line-list synthesis (10^-6 to 10^2 bar)
LINELIST_P_GRID = 10.0 ** np.array([0.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], dtype=np.float64)

# Solar H2 / He perturber number fractions matching ExoMolOP standard tables
_BROAD_X_H2 = 0.85
_BROAD_X_HE = 0.15

# Molecules with official H2/He .broad files hosted on exomol.com
_EXOMOL_HAS_BROAD_FILES = {
    "CO", "NH", "SiO", "SiH", "MgH", "CaH", "HCN",
    "CrH", "TiH", "NaH", "SH", "CS", "HF", "HCl",
}

# Offline / missing-diet broadening defaults: (gamma_H2 [cm^-1/bar], n_H2, gamma_He [cm^-1/bar], n_He)
# Single-J ExoMol diet values are embedded verbatim; multi-J molecules fall back to representative means
# if offline; species without ExoMol .broad files use the ExoMolOP default (0.07 cm^-1/bar, n=0.5).
EXOMOL_BROAD_DEFAULTS: Dict[str, Tuple[float, float, float, float]] = {
    "CO":  (0.0700, 0.650, 0.0465, 0.600),
    "NH":  (0.1076, 0.500, 0.0600, 0.500),
    "SiO": (0.1460, 0.500, 0.0802, 0.500),
    "SiH": (0.1426, 0.500, 0.0790, 0.500),
    "MgH": (0.1918, 0.500, 0.1081, 0.500),
    "CaH": (0.2153, 0.500, 0.1205, 0.500),
    "HCN": (0.1200, 0.500, 0.0470, 0.500),
    "CrH": (0.1858, 0.500, 0.1029, 0.500),
    "TiH": (0.2286, 0.500, 0.1278, 0.500),
    "NaH": (0.1709, 0.500, 0.0960, 0.500),
    "SH":  (0.1340, 0.500, 0.0737, 0.500),
    "CS":  (0.1502, 0.500, 0.0826, 0.500),
    "HF":  (0.0500, 0.750, 0.0070, 0.500),
    "HCl": (0.0450, 0.350, 0.0150, 0.750),
}
_EXOMOLOP_FALLBACK_BROAD: Tuple[float, float, float, float] = (0.0700, 0.500, 0.0700, 0.500)


def _parse_exomol_broad_file(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Parse an ExoMol .broad file (`a0`/`m0` `gamma n J_lo`) into dense J-indexed arrays."""
    entries: Dict[int, Tuple[float, float]] = {}
    with open(path, "rt", encoding="ascii", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if len(parts) < 4 or parts[0].lower() not in ("a0", "m0"):
                continue
            try:
                gam = float(parts[1])
                n_exp = float(parts[2])
                j_lo = int(math.floor(float(parts[3]) + 1.0e-6))
            except ValueError:
                continue
            if j_lo >= 0 and math.isfinite(gam) and gam > 0.0 and math.isfinite(n_exp):
                entries[j_lo] = (gam, n_exp)

    if not entries:
        raise ValueError(f"No valid 'a0'/'m0' broadening records found in {path}")

    j_max = max(entries.keys())
    first_j = min(entries.keys())
    g_arr = np.empty(j_max + 1, dtype=np.float64)
    n_arr = np.empty(j_max + 1, dtype=np.float64)
    last_val = entries[first_j]
    for j in range(j_max + 1):
        if j in entries:
            last_val = entries[j]
        g_arr[j], n_arr[j] = last_val
    return g_arr, n_arr


def _load_exomol_broadening(
    mol_name: str,
    data_dir: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """Load (or download) H2/He ExoMol .broad parameters for base molecule ``mol_name``."""
    reg = EXOMOL_REGISTRY.get(mol_name)
    mol_slug = reg[0] if reg is not None else mol_name
    iso_slug = reg[1] if reg is not None else None
    mol_dir = os.path.join(data_dir, "exomol_data", mol_name) if data_dir else ""

    def _find_broad_pair() -> Tuple[Optional[str], Optional[str]]:
        if not mol_dir or not os.path.isdir(mol_dir):
            return None, None
        h2_path, he_path = None, None
        for fn in sorted(os.listdir(mol_dir)):
            low = fn.lower()
            if low.endswith("__h2.broad"):
                h2_path = os.path.join(mol_dir, fn)
            elif low.endswith("__he.broad"):
                he_path = os.path.join(mol_dir, fn)
        return h2_path, he_path

    h2_path, he_path = _find_broad_pair()
    if (h2_path is None or he_path is None) and mol_dir and iso_slug and mol_name in _EXOMOL_HAS_BROAD_FILES:
        os.makedirs(mol_dir, exist_ok=True)
        session = requests.Session()
        for partner, cur_path in (("H2", h2_path), ("He", he_path)):
            if cur_path is not None:
                continue
            fname = f"{iso_slug}__{partner}.broad"
            url = f"https://www.exomol.com/db/{mol_slug}/{iso_slug}/{fname}"
            try:
                if _url_exists(session, url, timeout=10.0):
                    _download_file(session, url, os.path.join(mol_dir, fname))
            except Exception:
                pass
        h2_path, he_path = _find_broad_pair()

    gh2_def, nh2_def, ghe_def, nhe_def = EXOMOL_BROAD_DEFAULTS.get(mol_name, _EXOMOLOP_FALLBACK_BROAD)
    used_file_h2 = False
    used_file_he = False

    if h2_path is not None:
        try:
            g_h2, n_h2 = _parse_exomol_broad_file(h2_path)
            used_file_h2 = True
        except Exception:
            g_h2 = np.array([gh2_def], dtype=np.float64)
            n_h2 = np.array([nh2_def], dtype=np.float64)
    else:
        g_h2 = np.array([gh2_def], dtype=np.float64)
        n_h2 = np.array([nh2_def], dtype=np.float64)

    if he_path is not None:
        try:
            g_he, n_he = _parse_exomol_broad_file(he_path)
            used_file_he = True
        except Exception:
            g_he = np.array([ghe_def], dtype=np.float64)
            n_he = np.array([nhe_def], dtype=np.float64)
    else:
        g_he = np.array([ghe_def], dtype=np.float64)
        n_he = np.array([nhe_def], dtype=np.float64)

    n_j = max(len(g_h2), len(g_he))
    if len(g_h2) < n_j:
        g_h2 = np.pad(g_h2, (0, n_j - len(g_h2)), mode="edge")
        n_h2 = np.pad(n_h2, (0, n_j - len(n_h2)), mode="edge")
    if len(g_he) < n_j:
        g_he = np.pad(g_he, (0, n_j - len(g_he)), mode="edge")
        n_he = np.pad(n_he, (0, n_j - len(n_he)), mode="edge")

    if used_file_h2 and used_file_he:
        desc = f"ExoMol H2/He .broad nJ={n_j}"
    elif mol_name in EXOMOL_BROAD_DEFAULTS:
        desc = f"default H2/He diet g=({gh2_def:.3f},{ghe_def:.3f})"
    else:
        desc = "ExoMolOP default g=0.07 n=0.5"

    return (
        np.ascontiguousarray(g_h2, dtype=np.float64),
        np.ascontiguousarray(n_h2, dtype=np.float64),
        np.ascontiguousarray(g_he, dtype=np.float64),
        np.ascontiguousarray(n_he, dtype=np.float64),
        desc,
    )


def _url_exists(session: requests.Session, url: str, timeout: float = 15.0) -> bool:
    try:
        r = session.head(url, headers=_HEADERS, allow_redirects=True, timeout=timeout)
        if r.status_code == 200:
            return True
        if r.status_code == 405:
            r2 = session.get(url, headers=_HEADERS, stream=True, timeout=timeout)
            r2.close()
            return r2.status_code == 200
    except requests.RequestException:
        pass
    return False


def _download_file(session: requests.Session, url: str, dest_path: str) -> str:
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 0:
        return dest_path

    part_path = dest_path + ".part"
    print(f"[ExoMol] Downloading {url} -> {dest_path}")
    with session.get(url, headers=_HEADERS, stream=True, timeout=120) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        downloaded = 0
        last_pct = -10
        with open(part_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                f.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = int(100 * downloaded / total)
                    if pct >= last_pct + 20:
                        last_pct = pct
                        print(f"[ExoMol]   {os.path.basename(dest_path)}: {pct}% ({downloaded/1e6:.1f}/{total/1e6:.1f} MB)")
    os.replace(part_path, dest_path)
    return dest_path


def _query_exomol_api(
    session: requests.Session,
    mol_name: str,
    iso_slug: Optional[str] = None,
    ds_candidates: Tuple[str, ...] = (),
    iso_formula: Optional[str] = None,
) -> Dict[str, List[str]]:
    """Query ExoMol JSON API for exact live opacity (.h5) and linelist (.pf/.states/.trans) URLs."""
    result: Dict[str, List[str]] = {"h5": [], "pf": [], "states": [], "trans": []}
    try:
        r = session.get(f"https://www.exomol.com/api/?molecule={mol_name}", headers=_HEADERS, timeout=30)
        if r.status_code != 200:
            return result
        payload = r.json()
        if not isinstance(payload, dict) or not payload:
            return result
    except Exception:
        return result

    # Match exact iso_formula key first, then iso_slug__ filename prefix, then /iso_slug/ path
    chosen_iso_dict = None
    if iso_formula and iso_formula in payload and isinstance(payload[iso_formula], dict):
        chosen_iso_dict = payload[iso_formula]
    if chosen_iso_dict is None and iso_slug:
        for _, iso_d in payload.items():
            if not isinstance(iso_d, dict):
                continue
            blob = json.dumps(iso_d)
            if f"{iso_slug}__" in blob or f"{iso_slug}." in blob:
                chosen_iso_dict = iso_d
                break
    if chosen_iso_dict is None and iso_slug:
        for _, iso_d in payload.items():
            if not isinstance(iso_d, dict):
                continue
            if f"/{iso_slug}/" in json.dumps(iso_d):
                chosen_iso_dict = iso_d
                break
    if chosen_iso_dict is None:
        if iso_formula or iso_slug:
            raise RuntimeError(
                f"[ExoMol] Requested isotopologue ({iso_formula or iso_slug}) for '{mol_name}' "
                f"was not found in ExoMol API response (available: {list(payload.keys())[:8]})."
            )
        first_key = next(iter(payload.keys()))
        chosen_iso_dict = payload[first_key]

    def _norm_url(u: str) -> str:
        if u.startswith("http"):
            return u
        return "https://" + u.lstrip("/")

    def _pick_dataset(section: dict, preferred: Tuple[str, ...]) -> Optional[dict]:
        for ds in preferred:
            if ds in section and isinstance(section[ds], dict) and "files" in section[ds]:
                return section[ds]
        lower_map = {k.lower(): k for k in section.keys() if k != "data type"}
        for ds in preferred:
            k_match = lower_map.get(ds.lower())
            if k_match is not None and isinstance(section[k_match], dict) and "files" in section[k_match]:
                return section[k_match]
        for k, v in section.items():
            if k != "data type" and isinstance(v, dict) and "files" in v:
                return v
        return None

    def _filter_iso_urls(urls: List[str]) -> List[str]:
        if not iso_slug or not urls:
            return urls
        exact = [
            u for u in urls
            if f"/{iso_slug}/" in u
            or os.path.basename(u).startswith(f"{iso_slug}__")
            or os.path.basename(u).startswith(f"{iso_slug}.")
        ]
        return exact

    opacity_sec = chosen_iso_dict.get("opacity", {})
    if isinstance(opacity_sec, dict):
        ds_obj = _pick_dataset(opacity_sec, ds_candidates)
        if ds_obj:
            for fobj in ds_obj.get("files", []):
                u = _norm_url(fobj.get("url", ""))
                if u.endswith(".xsec.TauREx.h5"):
                    result["h5"].append(u)
            result["h5"] = _filter_iso_urls(result["h5"])

    pf_sec = chosen_iso_dict.get("partitionfunction", {})
    ll_sec = chosen_iso_dict.get("linelist", {})
    unified_ds: Optional[str] = None
    if isinstance(pf_sec, dict) and isinstance(ll_sec, dict):
        pf_lower = {k.lower(): k for k in pf_sec.keys() if k != "data type" and isinstance(pf_sec[k], dict) and "files" in pf_sec[k]}
        ll_lower = {k.lower(): k for k in ll_sec.keys() if k != "data type" and isinstance(ll_sec[k], dict) and "files" in ll_sec[k]}
        for ds in ds_candidates:
            if ds.lower() in pf_lower and ds.lower() in ll_lower:
                unified_ds = ds
                break

    pf_prefs = (unified_ds,) if unified_ds is not None else ds_candidates
    ll_prefs = (unified_ds,) if unified_ds is not None else ds_candidates

    if isinstance(pf_sec, dict):
        ds_obj = _pick_dataset(pf_sec, pf_prefs)
        if ds_obj:
            for fobj in ds_obj.get("files", []):
                u = _norm_url(fobj.get("url", ""))
                if u.endswith(".pf"):
                    result["pf"].append(u)
            result["pf"] = _filter_iso_urls(result["pf"])

    if isinstance(ll_sec, dict):
        ds_obj = _pick_dataset(ll_sec, ll_prefs)
        if ds_obj:
            for fobj in ds_obj.get("files", []):
                u = _norm_url(fobj.get("url", ""))
                if ".states" in u:
                    result["states"].append(u)
                elif ".trans" in u:
                    result["trans"].append(u)
            result["states"] = _filter_iso_urls(result["states"])
            result["trans"] = _filter_iso_urls(result["trans"])

    return result


def _find_local_mol_files(mol_name: str, data_dir: str, sub_rel_dir: Optional[str] = None) -> Dict[str, List[str]]:
    """Search workspace root and exomol_data/<mol> (or <mol>/<iso_slug>) for local ExoMol files."""
    if sub_rel_dir is not None:
        search_dirs = [os.path.join(data_dir, "exomol_data", sub_rel_dir)]
    else:
        search_dirs = [
            data_dir,
            os.path.join(data_dir, mol_name),
            os.path.join(data_dir, "exomol_data", mol_name),
        ]
    root_pat = re.compile(rf"(?:^|[_\-.]){re.escape(mol_name.lower())}(?:__|_|\.|-)")
    found = {"h5": [], "pf": [], "states": [], "trans": []}
    for d in search_dirs:
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            full = os.path.join(d, fn)
            if not os.path.isfile(full):
                continue
            low = fn.lower()
            if d == data_dir and not root_pat.search(low):
                continue
            if low.endswith(".h5"):
                found["h5"].append(full)
            elif low.endswith(".pf"):
                found["pf"].append(full)
            elif ".states" in low and not low.endswith(".part"):
                found["states"].append(full)
            elif ".trans" in low and not low.endswith(".part") and not low.endswith(".trans_manifest.json"):
                found["trans"].append(full)
    if found["trans"]:
        manifest_dir = os.path.dirname(found["trans"][0])
        manifest_path = os.path.join(manifest_dir, ".trans_manifest.json")
        if os.path.isfile(manifest_path):
            try:
                with open(manifest_path, "r", encoding="utf-8") as mf:
                    expected = json.load(mf)
                have_names = {os.path.basename(p) for p in found["trans"]}
                if isinstance(expected, list) and any(str(name) not in have_names for name in expected):
                    found["trans"] = []
            except Exception:
                pass
    return found


def ensure_exomol_files(
    mol_name: str,
    data_dir: str,
    iso_override: Optional[Tuple[str, str, str, Tuple[str, ...], bool, float]] = None,
    sub_rel_dir: Optional[str] = None,
) -> Dict[str, List[str]]:
    """Locate local ExoMol files for mol_name (or an isotopologue), or download from exomol.com."""
    found = _find_local_mol_files(mol_name, data_dir, sub_rel_dir=sub_rel_dir)
    if found["h5"] or (found["pf"] and found["states"] and found["trans"]):
        return found

    if sub_rel_dir is not None:
        mol_dir = os.path.join(data_dir, "exomol_data", sub_rel_dir)
    else:
        mol_dir = os.path.join(data_dir, "exomol_data", mol_name)
    os.makedirs(mol_dir, exist_ok=True)
    session = requests.Session()

    iso_formula: Optional[str] = None
    if iso_override is not None:
        mol_slug, iso_formula, iso_slug, ds_candidates, prefer_h5, _ = iso_override
    elif mol_name in EXOMOL_REGISTRY:
        mol_slug, iso_slug, ds_candidates, prefer_h5, _ = EXOMOL_REGISTRY[mol_name]
    else:
        mol_slug, iso_slug, ds_candidates, prefer_h5 = mol_name, None, (), True

    # Query official ExoMol JSON API first to get exact live URLs (handles .R15000 vs __R15000, chunked .trans, etc.)
    api_urls = _query_exomol_api(session, mol_slug, iso_slug, ds_candidates, iso_formula=iso_formula)
    if prefer_h5 and HAS_H5PY and api_urls["h5"]:
        _download_file(session, api_urls["h5"][0], os.path.join(mol_dir, os.path.basename(api_urls["h5"][0])))
        if api_urls["pf"]:
            _download_file(session, api_urls["pf"][0], os.path.join(mol_dir, os.path.basename(api_urls["pf"][0])))
        return _find_local_mol_files(mol_name, data_dir, sub_rel_dir=sub_rel_dir)

    def _write_trans_manifest(urls: List[str]) -> None:
        mpath = os.path.join(mol_dir, ".trans_manifest.json")
        tmp_m = mpath + ".tmp"
        with open(tmp_m, "w", encoding="utf-8") as mf:
            json.dump([os.path.basename(u) for u in urls], mf)
        os.replace(tmp_m, mpath)

    if not prefer_h5 and api_urls["pf"] and api_urls["states"] and api_urls["trans"]:
        _download_file(session, api_urls["pf"][0], os.path.join(mol_dir, os.path.basename(api_urls["pf"][0])))
        _download_file(session, api_urls["states"][0], os.path.join(mol_dir, os.path.basename(api_urls["states"][0])))
        for t_url in api_urls["trans"]:
            _download_file(session, t_url, os.path.join(mol_dir, os.path.basename(t_url)))
        _write_trans_manifest(api_urls["trans"])
        return _find_local_mol_files(mol_name, data_dir, sub_rel_dir=sub_rel_dir)

    # Fallback direct URL probing if API didn't return matching mode
    if iso_slug is not None:
        if prefer_h5 and HAS_H5PY:
            for ds_name in ds_candidates:
                base_url = f"https://www.exomol.com/db/{mol_slug}/{iso_slug}/{ds_name}"
                prefix = f"{iso_slug}__{ds_name}"
                for sep in (".", "__"):
                    h5_name = f"{prefix}{sep}R15000_0.3-50mu.xsec.TauREx.h5"
                    h5_url = f"{base_url}/{h5_name}"
                    if _url_exists(session, h5_url):
                        _download_file(session, h5_url, os.path.join(mol_dir, h5_name))
                        pf_url = f"{base_url}/{prefix}.pf"
                        if _url_exists(session, pf_url):
                            _download_file(session, pf_url, os.path.join(mol_dir, f"{prefix}.pf"))
                        return _find_local_mol_files(mol_name, data_dir, sub_rel_dir=sub_rel_dir)

        if api_urls["pf"] and api_urls["states"] and api_urls["trans"]:
            _download_file(session, api_urls["pf"][0], os.path.join(mol_dir, os.path.basename(api_urls["pf"][0])))
            _download_file(session, api_urls["states"][0], os.path.join(mol_dir, os.path.basename(api_urls["states"][0])))
            for t_url in api_urls["trans"]:
                _download_file(session, t_url, os.path.join(mol_dir, os.path.basename(t_url)))
            _write_trans_manifest(api_urls["trans"])
            return _find_local_mol_files(mol_name, data_dir, sub_rel_dir=sub_rel_dir)

    raise RuntimeError(
        f"Could not locate or download ExoMol opacity files for '{mol_name}' "
        f"(tried datasets {ds_candidates} under {mol_slug}/{iso_slug})."
    )


def _open_maybe_compressed(path: str):
    if path.endswith(".bz2"):
        return bz2.open(path, "rt", encoding="ascii", errors="replace")
    elif path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="ascii", errors="replace")
    return open(path, "rt", encoding="ascii", errors="replace")


def _open_binary_maybe_compressed(path: str):
    if path.endswith(".bz2"):
        return bz2.open(path, "rb")
    elif path.endswith(".gz"):
        return gzip.open(path, "rb")
    return open(path, "rb")


def _read_exomol_pf(pf_path: str) -> Tuple[np.ndarray, np.ndarray]:
    temps, qs = [], []
    with open(pf_path, "rt", encoding="ascii", errors="replace") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2:
                try:
                    temps.append(float(parts[0]))
                    qs.append(float(parts[1]))
                except ValueError:
                    continue
    return np.array(temps, dtype=np.float64), np.array(qs, dtype=np.float64)


def _read_exomol_states(states_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return 1-indexed arrays (E_cm1, g_tot, J_int) indexed by state ID."""
    ids, es, gs, js = [], [], [], []
    with _open_maybe_compressed(states_path) as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 3:
                try:
                    sid = int(parts[0])
                    en = float(parts[1])
                    g = float(parts[2])
                    j_val = 0
                    if len(parts) >= 4:
                        try:
                            jf = float(parts[3])
                            if math.isfinite(jf) and jf >= 0.0:
                                j_val = int(math.floor(jf + 1.0e-6))
                        except ValueError:
                            j_val = 0
                    ids.append(sid)
                    es.append(en)
                    gs.append(g)
                    js.append(j_val)
                except ValueError:
                    continue
    max_id = max(ids)
    e_arr = np.zeros(max_id + 1, dtype=np.float64)
    g_arr = np.zeros(max_id + 1, dtype=np.float64)
    j_arr = np.zeros(max_id + 1, dtype=np.int16)
    for sid, en, g, jv in zip(ids, es, gs, js):
        e_arr[sid] = en
        g_arr[sid] = g
        j_arr[sid] = jv
    return e_arr, g_arr, j_arr


@njit(inline="always")
def _voigt_fast(a: float, v: float) -> float:
    """Fast Voigt profile H(a, v) combining Gaussian core, Region I rational tail, and Humlicek w4."""
    av = abs(v)
    if a < 1.0e-7 and av <= 2.5:
        return math.exp(-v * v)
    if av > 15.0 or (a + av) > 15.0:
        a2 = a * a
        v2 = v * v
        r = 0.5 + a2 - v2
        im = -2.0 * a * v
        return 0.5641895835477563 * a * (0.5 + a2 + v2) / (r * r + im * im)
    return _voigt_humlicek(a, v)


@njit(parallel=True)
def _compute_exomol_linelist_xsec_voigt(
    wl_grid_nm: np.ndarray,
    nu_line_cm1: np.ndarray,
    e_low_cm1: np.ndarray,
    gf_a_upper: np.ndarray,
    j_low: np.ndarray,
    a_ul: np.ndarray,
    T_grid: np.ndarray,
    Q_grid: np.ndarray,
    P_grid: np.ndarray,
    mass_amu: float,
    vmicro_cms: float,
    g_h2: np.ndarray,
    n_h2: np.ndarray,
    g_he: np.ndarray,
    n_he: np.ndarray,
    x_h2: float,
    x_he: float,
    k_core: int,
) -> np.ndarray:
    """Compute pressure-broadened Voigt molecular cross-sections [cm^2/mol] on (nP, nT, nLam)."""
    nP = len(P_grid)
    nT = len(T_grid)
    nLam = len(wl_grid_nm)
    nLines = len(nu_line_cm1)
    nJ = len(g_h2)
    nu_grid = 1.0e7 / wl_grid_nm
    xsec = np.zeros((nP, nT, nLam), dtype=np.float32)

    c_light = C_LIGHT
    c2 = C2_CM_K
    k_boltz = 1.380649e-16
    m_g = mass_amu * M_U
    vm2 = vmicro_cms * vmicro_cms
    inv_8pic = 1.0 / (8.0 * PI * c_light)
    inv_4pic = 1.0 / (4.0 * PI * c_light)
    inv_sqrt_pi = 1.0 / math.sqrt(PI)
    inv_pi = 1.0 / PI

    for iT in prange(nT):
        T = T_grid[iT]
        invT = c2 / T
        Q_T = max(Q_grid[iT], 1.0)
        v_th_over_c = math.sqrt(2.0 * k_boltz * T / m_g + vm2) / c_light
        t_ratio = 296.0 / T

        gamma_per_bar = np.empty(nJ, dtype=np.float64)
        for j in range(nJ):
            gamma_per_bar[j] = (
                x_h2 * g_h2[j] * (t_ratio ** n_h2[j])
                + x_he * g_he[j] * (t_ratio ** n_he[j])
            )

        p_bar = np.empty(nP, dtype=np.float64)
        for iP in range(nP):
            p_bar[iP] = P_grid[iP] * 1.0e-6

        rows = np.zeros((nP, nLam), dtype=np.float64)
        s_bin = np.zeros(nLam, dtype=np.float64)
        sg_bin = np.zeros(nLam, dtype=np.float64)
        sg_nat_bin = np.zeros(nLam, dtype=np.float64)
        a_p = np.empty(nP, dtype=np.float64)
        cut_p = np.empty(nP, dtype=np.float64)
        k_hint = 0

        for l_idx in range(nLines):
            nu0 = nu_line_cm1[l_idx]
            elow = e_low_cm1[l_idx]
            boltz = math.exp(-min(elow * invT, 300.0))
            if boltz < 1.0e-35:
                continue
            stim = 1.0 - math.exp(-min(nu0 * invT, 500.0))
            S_fi = (gf_a_upper[l_idx] * inv_8pic / (nu0 * nu0 * Q_T)) * boltz * stim
            dnu_D_cm1 = nu0 * v_th_over_c
            pref = S_fi * inv_sqrt_pi / dnu_D_cm1
            if pref < 1.0e-30:
                continue

            wl0 = 1.0e7 / nu0
            while k_hint < nLam - 1 and wl_grid_nm[k_hint + 1] < wl0:
                k_hint += 1
            while k_hint > 0 and wl_grid_nm[k_hint] > wl0:
                k_hint -= 1

            kb = k_hint
            if kb + 1 < nLam and abs(nu_grid[kb + 1] - nu0) < abs(nu_grid[kb] - nu0):
                kb += 1

            jl = int(j_low[l_idx])
            if jl < 0:
                jl = 0
            elif jl >= nJ:
                jl = nJ - 1
            g_bar = gamma_per_bar[jl]
            gam_nat = a_ul[l_idx] * inv_4pic
            if wl_grid_nm[0] <= wl0 <= wl_grid_nm[-1]:
                s_bin[kb] += S_fi
                sg_bin[kb] += S_fi * g_bar
                sg_nat_bin[kb] += S_fi * gam_nat

            for iP in range(nP):
                gam = g_bar * p_bar[iP] + gam_nat
                a_p[iP] = gam / dnu_D_cm1
                gv = 0.5346 * gam + math.sqrt(0.2166 * gam * gam + dnu_D_cm1 * dnu_D_cm1)
                c_val = 500.0 * gv
                c_min = 6.5 * dnu_D_cm1
                if c_val < c_min:
                    c_val = c_min
                if c_val > 25.0:
                    c_val = 25.0
                cut_p[iP] = c_val

            k_lo = kb - k_core
            if k_lo < 0:
                k_lo = 0
            k_hi = kb + k_core
            if k_hi >= nLam:
                k_hi = nLam - 1

            for k in range(k_lo, k_hi + 1):
                dnu = abs(nu0 - nu_grid[k])
                v = dnu / dnu_D_cm1
                near_center = (abs(k - kb) <= 1)
                for iP in range(nP):
                    if dnu <= cut_p[iP] or near_center:
                        rows[iP, k] += pref * _voigt_fast(a_p[iP], v)

        # Binned Lorentzian far-wing accumulation strictly outside +-k_core
        for iP in range(nP):
            pb = p_bar[iP]
            for kb in range(nLam):
                sb = s_bin[kb]
                if sb <= 0.0:
                    continue
                gam = (sg_bin[kb] * pb + sg_nat_bin[kb]) / sb
                gam2 = gam * gam
                nu_b = nu_grid[kb]
                dnu_D_b = nu_b * v_th_over_c
                gv = 0.5346 * gam + math.sqrt(0.2166 * gam2 + dnu_D_b * dnu_D_b)
                cut = 500.0 * gv
                c_min = 6.5 * dnu_D_b
                if cut < c_min:
                    cut = c_min
                if cut > 25.0:
                    cut = 25.0
                sg = sb * gam * inv_pi

                k = kb - k_core - 1
                while k >= 0:
                    dnu = nu_grid[k] - nu_b
                    if dnu > cut:
                        break
                    rows[iP, k] += sg / (dnu * dnu + gam2)
                    k -= 1

                k = kb + k_core + 1
                while k < nLam:
                    dnu = nu_b - nu_grid[k]
                    if dnu > cut:
                        break
                    rows[iP, k] += sg / (dnu * dnu + gam2)
                    k += 1

        for iP in range(nP):
            for k in range(nLam):
                xsec[iP, iT, k] = rows[iP, k]

    return xsec


@njit(parallel=True)
def _compute_exomol_linelist_xsec(
    wl_grid_nm: np.ndarray,
    nu_line_cm1: np.ndarray,
    e_low_cm1: np.ndarray,
    gf_a_upper: np.ndarray,  # g_up * A_fi
    T_grid: np.ndarray,
    Q_grid: np.ndarray,
    mass_amu: float,
    vmicro_cms: float,
) -> np.ndarray:
    """Compute Doppler-broadened molecular cross-sections [cm^2/molecule] on (nT, nLam)."""
    nT = len(T_grid)
    nLam = len(wl_grid_nm)
    nLines = len(nu_line_cm1)
    xsec = np.zeros((nT, nLam), dtype=np.float32)

    c_light = C_LIGHT
    c2 = C2_CM_K
    k_boltz = 1.380649e-16
    m_g = mass_amu * M_U
    vm2 = vmicro_cms * vmicro_cms
    inv_8pic = 1.0 / (8.0 * PI * c_light)
    inv_sqrt_pi = 1.0 / math.sqrt(PI)

    for iT in prange(nT):
        T = T_grid[iT]
        invT = c2 / T
        Q_T = max(Q_grid[iT], 1.0)
        v_th_over_c = math.sqrt(2.0 * k_boltz * T / m_g + vm2) / c_light

        row = np.zeros(nLam, dtype=np.float64)
        k_hint = 0
        for l_idx in range(nLines):
            nu0 = nu_line_cm1[l_idx]
            wl0 = 1.0e7 / nu0
            elow = e_low_cm1[l_idx]
            boltz = math.exp(-min(elow * invT, 300.0))
            if boltz < 1.0e-35:
                continue
            stim = 1.0 - math.exp(-min(nu0 * invT, 500.0))
            S_fi = (gf_a_upper[l_idx] * inv_8pic / (nu0 * nu0 * Q_T)) * boltz * stim
            dnu_D = (nu0 * c_light) * v_th_over_c  # Hz
            peak = S_fi * c_light * inv_sqrt_pi / dnu_D  # cm^2 / molecule (since S_fi in cm/mol)
            if peak < 1.0e-30:
                continue

            while k_hint < nLam - 1 and wl_grid_nm[k_hint + 1] < wl0:
                k_hint += 1
            while k_hint > 0 and wl_grid_nm[k_hint] > wl0:
                k_hint -= 1

            # March blueward (up to 6.5 Doppler widths, minimum 2 points if weak)
            k = k_hint
            while k >= 0:
                wl_k = wl_grid_nm[k]
                nu_k_hz = c_light / (wl_k * 1.0e-7)
                v = (nu0 * c_light - nu_k_hz) / dnu_D
                if abs(v) > 6.5 and (k_hint - k) >= 2:
                    break
                row[k] += peak * math.exp(-v * v)
                k -= 1

            # March redward
            k = k_hint + 1
            while k < nLam:
                wl_k = wl_grid_nm[k]
                nu_k_hz = c_light / (wl_k * 1.0e-7)
                v = (nu0 * c_light - nu_k_hz) / dnu_D
                if abs(v) > 6.5 and (k - k_hint) >= 2:
                    break
                row[k] += peak * math.exp(-v * v)
                k += 1

        for k in range(nLam):
            xsec[iT, k] = row[k]
    return xsec


@njit
def _parse_trans_chunk_numba(
    buf: np.ndarray,
    e_state: np.ndarray,
    g_state: np.ndarray,
    j_state: np.ndarray,
    nu_min: float,
    nu_max: float,
    c2_over_tmax: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parse ASCII .trans byte chunk (`up lo A_fi [...]`) into filtered NumPy arrays."""
    n_bytes = len(buf)
    n_states = len(e_state)
    max_est = n_bytes // 5 + 16
    out_nu = np.empty(max_est, dtype=np.float64)
    out_elow = np.empty(max_est, dtype=np.float64)
    out_ga = np.empty(max_est, dtype=np.float64)
    out_jlow = np.empty(max_est, dtype=np.int16)
    out_aul = np.empty(max_est, dtype=np.float64)
    count = 0

    i = 0
    while i < n_bytes:
        while i < n_bytes and (buf[i] == 32 or buf[i] == 9 or buf[i] == 13 or buf[i] == 10):
            i += 1
        if i >= n_bytes:
            break

        up = 0
        has_up = False
        while i < n_bytes and 48 <= buf[i] <= 57:
            up = up * 10 + (buf[i] - 48)
            has_up = True
            i += 1
        if not has_up:
            while i < n_bytes and buf[i] != 10:
                i += 1
            continue

        while i < n_bytes and (buf[i] == 32 or buf[i] == 9):
            i += 1

        lo = 0
        has_lo = False
        while i < n_bytes and 48 <= buf[i] <= 57:
            lo = lo * 10 + (buf[i] - 48)
            has_lo = True
            i += 1
        if not has_lo:
            while i < n_bytes and buf[i] != 10:
                i += 1
            continue

        while i < n_bytes and (buf[i] == 32 or buf[i] == 9):
            i += 1

        neg = False
        if i < n_bytes and (buf[i] == 45 or buf[i] == 43):
            neg = (buf[i] == 45)
            i += 1

        sig = 0
        n_sig = 0
        dec_exp = 0
        has_dig = False
        while i < n_bytes and 48 <= buf[i] <= 57:
            d = buf[i] - 48
            has_dig = True
            if n_sig < 17:
                if sig > 0 or d > 0:
                    sig = sig * 10 + d
                    n_sig += 1
            else:
                dec_exp += 1
            i += 1

        if i < n_bytes and buf[i] == 46:
            i += 1
            while i < n_bytes and 48 <= buf[i] <= 57:
                d = buf[i] - 48
                has_dig = True
                if n_sig < 17:
                    if sig > 0 or d > 0:
                        sig = sig * 10 + d
                        n_sig += 1
                    dec_exp -= 1
                i += 1

        exp_val = 0
        exp_neg = False
        if i < n_bytes and (buf[i] == 69 or buf[i] == 101 or buf[i] == 68 or buf[i] == 100):
            i += 1
            if i < n_bytes and (buf[i] == 45 or buf[i] == 43):
                exp_neg = (buf[i] == 45)
                i += 1
            while i < n_bytes and 48 <= buf[i] <= 57:
                exp_val = exp_val * 10 + (buf[i] - 48)
                i += 1

        while i < n_bytes and buf[i] != 10:
            i += 1
        if i < n_bytes and buf[i] == 10:
            i += 1

        if not has_dig or neg or sig == 0:
            continue

        tot_exp = dec_exp - exp_val if exp_neg else dec_exp + exp_val
        if tot_exp < -305:
            continue
        a_fi = float(sig) * (10.0 ** tot_exp)

        if up < n_states and lo < n_states and a_fi > 0.0:
            e_up = e_state[up]
            e_lo = e_state[lo]
            if e_up < e_lo:
                tmp_i = up
                up = lo
                lo = tmp_i
                tmp_e = e_up
                e_up = e_lo
                e_lo = tmp_e
            nu = e_up - e_lo
            if nu_min <= nu <= nu_max:
                ga = g_state[up] * a_fi
                if ga * math.exp(-min(e_lo * c2_over_tmax, 300.0)) >= 1.0e-26 * (nu * nu * nu):
                    out_nu[count] = nu
                    out_elow[count] = e_lo
                    out_ga[count] = ga
                    out_jlow[count] = j_state[lo]
                    out_aul[count] = a_fi
                    count += 1

    return (
        out_nu[:count].copy(),
        out_elow[:count].copy(),
        out_ga[:count].copy(),
        out_jlow[:count].copy(),
        out_aul[:count].copy(),
    )


def _eval_exomol_pf_extrap(
    T_grid: np.ndarray,
    pf_T: np.ndarray,
    pf_Q: np.ndarray,
    e_state: np.ndarray,
    g_state: np.ndarray,
) -> np.ndarray:
    """Evaluate Q(T) on T_grid via .pf interpolation below pf_T[-1] and direct .states Boltzmann sum above."""
    Q_grid = np.interp(T_grid, pf_T, pf_Q).astype(np.float64)
    if len(pf_T) == 0 or len(e_state) == 0:
        return Q_grid
    T_top = float(pf_T[-1])
    high_mask = T_grid > T_top
    if not np.any(high_mask):
        return Q_grid
    valid = (g_state > 0.0) & np.isfinite(e_state) & (e_state >= 0.0)
    if not np.any(valid):
        return Q_grid
    e_v = np.ascontiguousarray(e_state[valid], dtype=np.float64)
    g_v = np.ascontiguousarray(g_state[valid], dtype=np.float64)
    arg_top = (C2_CM_K / max(T_top, 1.0)) * e_v
    m_top = arg_top < 300.0
    q_sum_top = float(np.sum(g_v[m_top] * np.exp(-arg_top[m_top]))) if np.any(m_top) else 0.0
    q_pf_top = max(float(pf_Q[-1]), 1.0)
    if q_sum_top <= 0.0:
        return Q_grid
    scale = q_pf_top / q_sum_top
    for idx_t in np.flatnonzero(high_mask):
        T_val = float(T_grid[idx_t])
        arg = (C2_CM_K / max(T_val, 1.0)) * e_v
        m = arg < 300.0
        if np.any(m):
            Q_grid[idx_t] = max(scale * float(np.sum(g_v[m] * np.exp(-arg[m]))), q_pf_top)
    return Q_grid


def _detect_pf_ns_scale(
    e_state: np.ndarray,
    g_state: np.ndarray,
    pf_T: np.ndarray,
    pf_Q: np.ndarray,
) -> int:
    """Detect integer nuclear-spin mismatch ratio sum_i g_i exp(-c2 E_i / T) / Q_pf(T)."""
    if len(pf_T) == 0 or len(e_state) == 0 or float(pf_T[0]) > 300.0:
        return 1
    T_low = max(float(pf_T[0]), 1.0)
    q_pf_low = float(np.interp(T_low, pf_T, pf_Q))
    if q_pf_low <= 0.0:
        return 1
    valid = g_state > 0.0
    e_v = e_state[valid]
    g_v = g_state[valid]
    arg_low = (C2_CM_K / T_low) * e_v
    m_low = arg_low < 100.0
    q_sum_low = float(np.sum(g_v[m_low] * np.exp(-arg_low[m_low])))
    r_low = q_sum_low / q_pf_low
    if r_low < 1.5:
        return 1
    k_ns = int(round(r_low))
    if k_ns < 2 or abs(r_low - k_ns) / float(k_ns) >= 0.05:
        return 1
    T_mid = min(max(float(pf_T[0]), 1000.0), float(pf_T[-1]))
    q_pf_mid = float(np.interp(T_mid, pf_T, pf_Q))
    if q_pf_mid <= 0.0:
        return 1
    arg_mid = (C2_CM_K / T_mid) * e_v
    m_mid = arg_mid < 100.0
    q_sum_mid = float(np.sum(g_v[m_mid] * np.exp(-arg_mid[m_mid])))
    r_mid = q_sum_mid / q_pf_mid
    if 0.80 <= (r_mid / float(k_ns)) <= 1.05:
        return k_ns
    return 1


def _build_from_linelist(
    mol_name: str,
    files: Dict[str, List[str]],
    wl_grid_nm: np.ndarray,
    vmicro_kms: float,
    mass_amu_override: Optional[float] = None,
    data_dir: str = "",
    mol_base: Optional[str] = None,
    pressure_broadening: bool = True,
    x_h2: float = _BROAD_X_H2,
    x_he: float = _BROAD_X_HE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (T_grid, P_grid, ln_xsec) from ExoMol .pf + .states + .trans files."""
    t0 = time.time()
    pf_T, pf_Q = _read_exomol_pf(files["pf"][0])
    e_state, g_state, j_state = _read_exomol_states(files["states"][0])
    ns_scale = _detect_pf_ns_scale(e_state, g_state, pf_T, pf_Q)
    if ns_scale > 1:
        pf_Q = pf_Q * float(ns_scale)
        print(f"[ExoMol] {mol_name}: detected nuclear-spin mismatch between .states and .pf (scaling Q by {ns_scale}x).")

    nu_min = 1.0e7 / float(wl_grid_nm[-1]) * 0.98
    nu_max = 1.0e7 / float(wl_grid_nm[0]) * 1.02
    c2_over_tmax = C2_CM_K / 8000.0

    nu_chunks, elow_chunks, ga_chunks, jlow_chunks, aul_chunks = [], [], [], [], []
    chunk_bytes = 32 * 1024 * 1024
    for tpath in files["trans"]:
        with _open_binary_maybe_compressed(tpath) as f:
            rem = b""
            while True:
                b = f.read(chunk_bytes)
                if not b:
                    if rem:
                        buf = np.frombuffer(rem + b"\n", dtype=np.uint8)
                        c_nu, c_el, c_ga, c_jl, c_aul = _parse_trans_chunk_numba(
                            buf, e_state, g_state, j_state, nu_min, nu_max, c2_over_tmax
                        )
                        if len(c_nu) > 0:
                            nu_chunks.append(c_nu)
                            elow_chunks.append(c_el)
                            ga_chunks.append(c_ga)
                            jlow_chunks.append(c_jl)
                            aul_chunks.append(c_aul)
                    break
                data = rem + b
                idx_nl = data.rfind(b"\n")
                if idx_nl < 0:
                    rem = data
                    continue
                blk = data[: idx_nl + 1]
                rem = data[idx_nl + 1 :]
                buf = np.frombuffer(blk, dtype=np.uint8)
                c_nu, c_el, c_ga, c_jl, c_aul = _parse_trans_chunk_numba(
                    buf, e_state, g_state, j_state, nu_min, nu_max, c2_over_tmax
                )
                if len(c_nu) > 0:
                    nu_chunks.append(c_nu)
                    elow_chunks.append(c_el)
                    ga_chunks.append(c_ga)
                    jlow_chunks.append(c_jl)
                    aul_chunks.append(c_aul)

    if nu_chunks:
        nu_arr = np.concatenate(nu_chunks)
        elow_arr = np.concatenate(elow_chunks)
        ga_arr = np.concatenate(ga_chunks)
        jlow_arr = np.concatenate(jlow_chunks)
        aul_arr = np.concatenate(aul_chunks)
    else:
        nu_arr = np.zeros(0, dtype=np.float64)
        elow_arr = np.zeros(0, dtype=np.float64)
        ga_arr = np.zeros(0, dtype=np.float64)
        jlow_arr = np.zeros(0, dtype=np.int16)
        aul_arr = np.zeros(0, dtype=np.float64)

    # Sort descending in wavenumber (= ascending in vacuum wavelength!)
    order = np.argsort(-nu_arr)
    nu_arr = np.ascontiguousarray(nu_arr[order])
    elow_arr = np.ascontiguousarray(elow_arr[order])
    ga_arr = np.ascontiguousarray(ga_arr[order])
    jlow_arr = np.ascontiguousarray(jlow_arr[order])
    aul_arr = np.ascontiguousarray(aul_arr[order])

    T_grid = np.array([
        600.0, 800.0, 1000.0, 1250.0, 1500.0, 1800.0, 2100.0, 2400.0,
        2800.0, 3200.0, 3700.0, 4200.0, 4800.0, 5600.0, 6600.0, 8000.0
    ], dtype=np.float64)
    Q_grid = _eval_exomol_pf_extrap(T_grid, pf_T, pf_Q, e_state, g_state)

    base_key = mol_base if mol_base is not None else mol_name.split("/")[0]
    mass_amu = (
        float(mass_amu_override)
        if mass_amu_override is not None
        else EXOMOL_REGISTRY.get(base_key, ("", "", (), False, 30.0))[4]
    )

    if pressure_broadening:
        g_h2, n_h2, g_he, n_he, broad_desc = _load_exomol_broadening(base_key, data_dir)
        P_grid = LINELIST_P_GRID.copy()
        dln_lam = float(np.min(np.diff(np.log(wl_grid_nm)))) if len(wl_grid_nm) >= 2 else 1.0e-4
        v_max_cms = math.sqrt(2.0 * 1.380649e-16 * float(T_grid[-1]) / (mass_amu * M_U) + (vmicro_kms * 1.0e5) ** 2)
        k_core = max(6, int(math.ceil(6.5 * (v_max_cms / C_LIGHT) / max(dln_lam, 1.0e-8))))
        xsec = _compute_exomol_linelist_xsec_voigt(
            np.ascontiguousarray(wl_grid_nm, dtype=np.float64),
            nu_arr,
            elow_arr,
            ga_arr,
            jlow_arr,
            aul_arr,
            T_grid,
            Q_grid,
            P_grid,
            mass_amu,
            vmicro_kms * 1.0e5,
            g_h2,
            n_h2,
            g_he,
            n_he,
            x_h2,
            x_he,
            k_core,
        )
        ln_xsec = np.empty_like(xsec)
        for ip in range(len(P_grid)):
            ln_xsec[ip] = np.log(np.maximum(xsec[ip].astype(np.float64), 1.0e-38)).astype(np.float32)
        print(
            f"[ExoMol] {mol_name}: computed Voigt OS xsec ({len(P_grid)}x{len(T_grid)}) "
            f"from {len(nu_arr):,} lines ({broad_desc}) in {time.time() - t0:.2f}s."
        )
    else:
        xsec = _compute_exomol_linelist_xsec(
            np.ascontiguousarray(wl_grid_nm, dtype=np.float64),
            nu_arr,
            elow_arr,
            ga_arr,
            T_grid,
            Q_grid,
            mass_amu,
            vmicro_kms * 1.0e5,
        )
        ln_xsec = np.log(np.maximum(xsec.astype(np.float64), 1.0e-38)).astype(np.float32)
        # Add dummy P axis (1, nT, nLam) for unified lookup
        P_grid = np.array([1.0], dtype=np.float64)
        ln_xsec = ln_xsec[None, :, :]
        print(f"[ExoMol] {mol_name}: computed OS xsec from {len(nu_arr):,} lines in {time.time() - t0:.2f}s.")
    return T_grid, P_grid, ln_xsec


def _build_from_taurex_h5(
    mol_name: str,
    h5_path: str,
    wl_grid_nm: np.ndarray,
    vmicro_kms: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load ExoMolOP .xsec.TauREx.h5 and resample onto the model's OS wavelength grid."""
    if not HAS_H5PY:
        raise ImportError("h5py is required to read ExoMolOP .h5 cross-section files.")

    t0 = time.time()
    with h5py.File(h5_path, "r") as f:
        p_raw = np.array(f["p"][:], dtype=np.float64)
        p_units = str(f["p"].attrs.get("units", "bar")).lower()
        t_arr = np.array(f["t"][:], dtype=np.float64)
        if "bin_edges" in f:
            edges = np.array(f["bin_edges"][:], dtype=np.float64)
            # Check if bin_edges is N+1 or N
            if len(edges) == f["xsecarr"].shape[2] + 1:
                nu_cm1 = 0.5 * (edges[:-1] + edges[1:])
            else:
                nu_cm1 = edges
        elif "wavenumber" in f:
            nu_cm1 = np.array(f["wavenumber"][:], dtype=np.float64)
        else:
            raise KeyError(f"Unknown wavenumber grid key in {h5_path}: {list(f.keys())}")

        # Convert pressure to dyn/cm^2 (cgs)
        if "pa" in p_units and "bar" not in p_units:
            P_grid = p_raw * 10.0  # 1 Pa = 10 dyn/cm^2
        else:
            P_grid = p_raw * 1.0e6  # 1 bar = 1e6 dyn/cm^2

        # TauREx HDF5 arrays are usually (nP, nT, nNu); verify order
        xsec_raw = f["xsecarr"]
        nP, nT, nNu = len(P_grid), len(t_arr), len(nu_cm1)
        if xsec_raw.shape != (nP, nT, nNu):
            raise ValueError(f"Unexpected xsecarr shape {xsec_raw.shape} vs ({nP}, {nT}, {nNu})")

        # Convert wavenumber -> vacuum wavelength [nm] and sort ascending
        wl_h5_nm = 1.0e7 / nu_cm1
        if wl_h5_nm[0] > wl_h5_nm[-1]:
            rev = True
            wl_h5_sorted = wl_h5_nm[::-1]
        else:
            rev = False
            wl_h5_sorted = wl_h5_nm

        # Load into memory and resample onto wl_grid_nm
        data = np.nan_to_num(np.array(xsec_raw[:], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    if rev:
        data = data[:, :, ::-1]

    # Ensure P and T are sorted ascending
    p_ord = np.argsort(P_grid)
    t_ord = np.argsort(t_arr)
    P_grid = P_grid[p_ord]
    T_grid = t_arr[t_ord]
    data = data[p_ord][:, t_ord, :]

    # Interpolate in wavelength onto wl_grid_nm (set out-of-range wavelengths to 1e-38)
    nLam = len(wl_grid_nm)
    ln_xsec = np.full((nP, nT, nLam), math.log(1.0e-38), dtype=np.float32)

    valid = (wl_grid_nm >= wl_h5_sorted[0]) & (wl_grid_nm <= wl_h5_sorted[-1])
    wl_q = wl_grid_nm[valid]
    idx_hi = np.searchsorted(wl_h5_sorted, wl_q)
    idx_hi = np.clip(idx_hi, 1, len(wl_h5_sorted) - 1)
    idx_lo = idx_hi - 1
    w = ((wl_q - wl_h5_sorted[idx_lo]) / (wl_h5_sorted[idx_hi] - wl_h5_sorted[idx_lo])).astype(np.float32)

    # Interpolate in log(xsec) space so continuum windows between lines are preserved
    ln_data = np.log(np.maximum(data.astype(np.float64), 1.0e-38))
    ln_interp = (1.0 - w)[None, None, :] * ln_data[:, :, idx_lo] + w[None, None, :] * ln_data[:, :, idx_hi]

    # Apply mild Gaussian smoothing in log-lambda for microturbulence if vmicro > 0
    if vmicro_kms > 0.2:
        dln_lam = float(np.median(np.diff(np.log(wl_grid_nm))))
        sigma_pix = (vmicro_kms * 1.0e5 / (math.sqrt(2.0) * C_LIGHT)) / dln_lam
        if sigma_pix > 0.35:
            interp_vals = np.exp(ln_interp).astype(np.float32)
            half_w = int(math.ceil(3.0 * sigma_pix))
            kx = np.arange(-half_w, half_w + 1, dtype=np.float32)
            ker = np.exp(-0.5 * (kx / sigma_pix) ** 2)
            ker /= np.sum(ker)
            # Convolve along last axis
            pad = half_w
            padded = np.pad(interp_vals, ((0, 0), (0, 0), (pad, pad)), mode="edge")
            smoothed = np.zeros_like(interp_vals)
            for j, wt in enumerate(ker):
                smoothed += wt * padded[:, :, j : j + interp_vals.shape[2]]
            ln_interp = np.log(np.maximum(smoothed.astype(np.float64), 1.0e-38))

    ln_xsec[:, :, valid] = ln_interp.astype(np.float32)
    print(f"[ExoMol] {mol_name}: loaded ExoMolOP HDF5 ({nP}x{nT}x{nNu}) -> OS grid in {time.time() - t0:.2f}s.")
    return T_grid, P_grid, ln_xsec


class MolecularOpacityTable:
    """Stores OS molecular cross-sections ln(sigma [cm^2/mol]) on (P, T, lambda)."""

    def __init__(self, mol_name: str, T_grid: np.ndarray, P_grid: np.ndarray, ln_xsec: np.ndarray):
        self.mol_name = mol_name
        self.T_grid = T_grid
        self.P_grid = P_grid
        self.logP_grid = np.log10(np.maximum(P_grid, 1.0e-30))
        self.ln_xsec = ln_xsec  # (nP, nT, nLam), float32

    def cross_section(self, T: float, P_gas: float, lam_slice: Optional[slice] = None) -> np.ndarray:
        """Return molecular cross-section [cm^2/molecule] at (T, P_gas)."""
        sl = slice(None) if lam_slice is None else lam_slice
        if len(self.P_grid) == 1:
            ip0, ip1, wp = 0, 0, 0.0
        else:
            lp = math.log10(max(P_gas, 1.0e-30))
            ip0 = int(np.searchsorted(self.logP_grid, lp)) - 1
            ip0 = max(0, min(ip0, len(self.logP_grid) - 2))
            ip1 = ip0 + 1
            wp = max(0.0, min(1.0, (lp - self.logP_grid[ip0]) / (self.logP_grid[ip1] - self.logP_grid[ip0])))

        # Temperature interpolation with single-point safety & bounded clamping
        if len(self.T_grid) <= 1 or T <= self.T_grid[0]:
            it0, it1, wt = 0, 0, 0.0
        elif T >= self.T_grid[-1]:
            it0 = len(self.T_grid) - 2
            it1 = len(self.T_grid) - 1
            wt = 1.0
        else:
            it0 = int(np.searchsorted(self.T_grid, T)) - 1
            it0 = max(0, min(it0, len(self.T_grid) - 2))
            it1 = it0 + 1
            wt = (T - self.T_grid[it0]) / (self.T_grid[it1] - self.T_grid[it0])

        if ip0 == ip1:
            row0 = self.ln_xsec[ip0, it0, sl]
            row1 = self.ln_xsec[ip0, it1, sl]
            ln_s = (1.0 - wt) * row0 + wt * row1
        else:
            ln_s = (
                (1.0 - wp) * ((1.0 - wt) * self.ln_xsec[ip0, it0, sl] + wt * self.ln_xsec[ip0, it1, sl])
                + wp * ((1.0 - wt) * self.ln_xsec[ip1, it0, sl] + wt * self.ln_xsec[ip1, it1, sl])
            )
        return np.exp(np.minimum(ln_s, 0.0))


def compute_isotopologue_weights(
    mol_name: str,
    c12_c13: float = SOLAR_C12_C13,
    o16_o18: float = SOLAR_O16_O18,
    ti_isotopes: Optional[Dict[int, float]] = None,
    has_h2o_18_local: bool = False,
) -> Tuple[Tuple[Tuple[str, str, str, Tuple[str, ...], bool, float], ...], List[float]]:
    """Return active (isotopologue_entries, normalized_weights) for ``mol_name``."""
    f12 = float(c12_c13) / (1.0 + float(c12_c13))
    f13 = 1.0 / (1.0 + float(c12_c13))
    g16 = float(o16_o18) / (1.0 + float(o16_o18))
    g18 = 1.0 / (1.0 + float(o16_o18))

    if ti_isotopes is None:
        ti_w = dict(SOLAR_TI_ISOTOPES)
    else:
        ti_raw = {m: max(float(ti_isotopes.get(m, 0.0)), 0.0) for m in (46, 47, 48, 49, 50)}
        ti_sum = max(sum(ti_raw.values()), 1.0e-30)
        ti_w = {m: v / ti_sum for m, v in ti_raw.items()}

    if mol_name == "H2O" and has_h2o_18_local:
        specs = (
            ("H2O", "(1H)2(16O)", "1H2-16O", ("POKAZATEL", "BT2"), True, 18.010565),
            ("H2O", "(1H)2(18O)", "1H2-18O", ("HotWat78",), True, 20.014811),
        )
        raw_w = [g16, g18]
    elif mol_name not in EXOMOL_ISOTOPOLOGUES:
        return (), [1.0]
    else:
        specs = EXOMOL_ISOTOPOLOGUES[mol_name]
        if mol_name == "CO":
            raw_w = [f12 * g16, f13 * g16, f12 * g18, f13 * g18]
        elif mol_name in ("CN", "CH", "HCN", "CS"):
            raw_w = [f12, f13]
        elif mol_name == "C2":
            raw_w = [f12 * f12, 2.0 * f12 * f13, f13 * f13]
        elif mol_name == "C3":
            raw_w = [
                f12 ** 3,
                2.0 * (f12 ** 2) * f13 + 2.0 * f12 * (f13 ** 2),
                (f12 ** 2) * f13 + f12 * (f13 ** 2) + (f13 ** 3),
            ]
        elif mol_name in ("SiO", "AlO"):
            raw_w = [g16, g18]
        elif mol_name == "TiO":
            raw_w = [ti_w[48], ti_w[46], ti_w[47], ti_w[49], ti_w[50]]
        elif mol_name == "CO2":
            raw_w = [f12 * (g16 ** 2), f13 * (g16 ** 2), 2.0 * f12 * g16 * g18, 2.0 * f13 * g16 * g18]
        else:
            return (), [1.0]

    kept_specs = []
    kept_w = []
    for sp, wt in zip(specs, raw_w):
        if wt >= 1.0e-7 or sp is specs[0]:
            kept_specs.append(sp)
            kept_w.append(max(float(wt), 0.0))
    tot_w = max(sum(kept_w), 1.0e-30)
    norm_w = [w / tot_w for w in kept_w]
    return tuple(kept_specs), norm_w


def _local_source_sig(files_dict: Dict[str, List[str]]) -> str:
    """Return a deterministic signature of local ExoMol source files (name, size, mtime)."""
    h = hashlib.sha1()
    for kind in ("h5", "pf", "states", "trans"):
        for fp in sorted(files_dict.get(kind, [])):
            try:
                st = os.stat(fp)
                h.update(f"{kind}:{os.path.basename(fp)}:{int(st.st_size)}:{int(st.st_mtime)};".encode("utf-8"))
            except OSError:
                h.update(f"{kind}:{os.path.basename(fp)}:missing;".encode("utf-8"))
    return h.hexdigest()[:16]


def _load_or_build_single_iso_arrays(
    mol_name: str,
    iso_label: str,
    data_dir: str,
    wl_grid_nm: np.ndarray,
    vmicro_kms: float,
    grid_hash: str,
    iso_override: Optional[Tuple[str, str, str, Tuple[str, ...], bool, float]] = None,
    sub_rel_dir: Optional[str] = None,
    quiet: bool = False,
    pressure_broadening: bool = True,
    x_h2: float = _BROAD_X_H2,
    x_he: float = _BROAD_X_HE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load or compute (T_grid, P_grid, ln_xsec) for a single molecule or isotopologue."""
    cache_dir = os.path.join(data_dir, "exomol_data", sub_rel_dir if sub_rel_dir is not None else mol_name)
    pb_cache_file = os.path.join(cache_dir, f"os_cache_pb5_{grid_hash}.npz")
    legacy_cache_file = os.path.join(cache_dir, f"os_cache_v4_{grid_hash}.npz")

    local_files = _find_local_mol_files(mol_name, data_dir, sub_rel_dir=sub_rel_dir)
    has_local = bool(local_files["h5"] or (local_files["pf"] and local_files["states"] and local_files["trans"]))
    local_sig = _local_source_sig(local_files) if has_local else ""

    if pressure_broadening and os.path.exists(pb_cache_file):
        try:
            with np.load(pb_cache_file) as npz:
                sig_ok = (not has_local) or ("source_sig" in npz and str(npz["source_sig"].item()) == local_sig)
                if sig_ok:
                    T_g = np.ascontiguousarray(npz["T_grid"], dtype=np.float64)
                    P_g = np.ascontiguousarray(npz["P_grid"], dtype=np.float64)
                    ln_x = np.ascontiguousarray(npz["ln_xsec"], dtype=np.float32)
                    if not quiet:
                        print(f"[ExoMol] {iso_label}: loaded cached OS table ({os.path.basename(pb_cache_file)}).")
                    return T_g, P_g, ln_x
        except Exception:
            pass

    if os.path.exists(legacy_cache_file):
        try:
            with np.load(legacy_cache_file) as npz:
                sig_ok = (not has_local) or ("source_sig" in npz and str(npz["source_sig"].item()) == local_sig)
                if sig_ok:
                    T_g = np.ascontiguousarray(npz["T_grid"], dtype=np.float64)
                    P_g = np.ascontiguousarray(npz["P_grid"], dtype=np.float64)
                    # Accept os_cache_v3_* if it already carries a P grid (ExoMolOP .h5) or if PB is disabled
                    if (not pressure_broadening) or (len(P_g) > 1):
                        ln_x = np.ascontiguousarray(npz["ln_xsec"], dtype=np.float32)
                        if not quiet:
                            print(f"[ExoMol] {iso_label}: loaded cached OS table ({os.path.basename(legacy_cache_file)}).")
                        return T_g, P_g, ln_x
        except Exception:
            pass

    files = ensure_exomol_files(mol_name, data_dir, iso_override=iso_override, sub_rel_dir=sub_rel_dir)
    src_sig = _local_source_sig(files)
    mass_ov = iso_override[5] if iso_override is not None else None
    if files["h5"]:
        T_g, P_g, ln_x = _build_from_taurex_h5(iso_label, files["h5"][0], wl_grid_nm, vmicro_kms)
        save_file = legacy_cache_file
    else:
        T_g, P_g, ln_x = _build_from_linelist(
            iso_label,
            files,
            wl_grid_nm,
            vmicro_kms,
            mass_amu_override=mass_ov,
            data_dir=data_dir,
            mol_base=mol_name,
            pressure_broadening=pressure_broadening,
            x_h2=x_h2,
            x_he=x_he,
        )
        save_file = pb_cache_file if (pressure_broadening and len(P_g) > 1) else legacy_cache_file

    os.makedirs(cache_dir, exist_ok=True)
    tmp_cache = save_file + ".tmp.npz"
    np.savez(tmp_cache, T_grid=T_g, P_grid=P_g, ln_xsec=ln_x, source_sig=np.array(src_sig))
    os.replace(tmp_cache, save_file)
    return T_g, P_g, ln_x


def _blend_isotopologue_tables(
    iso_arrays: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    weights: List[float],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Blend multiple isotopologue (T_grid, P_grid, ln_xsec) tables row-by-row onto primary grid."""
    T0, P0, ln0 = iso_arrays[0]
    nP0, nT0, nLam = ln0.shape
    w0 = float(weights[0])
    ln_out = np.empty((nP0, nT0, nLam), dtype=np.float32)

    logP0 = np.log10(np.maximum(P0, 1.0e-30))
    interp_meta = []
    for idx_s in range(1, len(iso_arrays)):
        Ti, Pi, lni = iso_arrays[idx_s]
        ws = float(weights[idx_s])
        exact_match = (Ti.shape == T0.shape and Pi.shape == P0.shape and np.allclose(Ti, T0) and np.allclose(Pi, P0))
        if exact_match:
            interp_meta.append((ws, True, None, None, lni))
            continue

        logPi = np.log10(np.maximum(Pi, 1.0e-30))
        p_map = []
        for ip in range(nP0):
            if len(Pi) == 1:
                p_map.append((0, 0, 0.0))
            else:
                lp = float(logP0[ip])
                i0 = int(np.searchsorted(logPi, lp)) - 1
                i0 = max(0, min(i0, len(logPi) - 2))
                i1 = i0 + 1
                wp = max(0.0, min(1.0, (lp - float(logPi[i0])) / max(float(logPi[i1] - logPi[i0]), 1.0e-30)))
                p_map.append((i0, i1, wp))

        t_map = []
        for it in range(nT0):
            tv = float(T0[it])
            if len(Ti) <= 1 or tv <= float(Ti[0]):
                t_map.append((0, 0, 0.0))
            elif tv >= float(Ti[-1]):
                t_map.append((len(Ti) - 2, len(Ti) - 1, 1.0))
            else:
                j0 = int(np.searchsorted(Ti, tv)) - 1
                j0 = max(0, min(j0, len(Ti) - 2))
                j1 = j0 + 1
                wt = (tv - float(Ti[j0])) / max(float(Ti[j1] - Ti[j0]), 1.0e-30)
                t_map.append((j0, j1, wt))
        interp_meta.append((ws, False, p_map, t_map, lni))

    for ip in range(nP0):
        for it in range(nT0):
            acc = w0 * np.exp(np.minimum(ln0[ip, it].astype(np.float64), 0.0))
            for ws, exact_match, p_map, t_map, lni in interp_meta:
                if exact_match:
                    lns_i = lni[ip, it].astype(np.float64)
                else:
                    ip0, ip1, wp = p_map[ip]
                    it0, it1, wt = t_map[it]
                    if ip0 == ip1:
                        r0 = lni[ip0, it0].astype(np.float64)
                        r1 = lni[ip0, it1].astype(np.float64)
                        lns_i = (1.0 - wt) * r0 + wt * r1
                    else:
                        r00 = lni[ip0, it0].astype(np.float64)
                        r01 = lni[ip0, it1].astype(np.float64)
                        r10 = lni[ip1, it0].astype(np.float64)
                        r11 = lni[ip1, it1].astype(np.float64)
                        lns_i = (1.0 - wp) * ((1.0 - wt) * r00 + wt * r01) + wp * ((1.0 - wt) * r10 + wt * r11)
                acc += ws * np.exp(np.minimum(lns_i, 0.0))
            ln_out[ip, it] = np.log(np.maximum(acc, 1.0e-38)).astype(np.float32)

    return T0, P0, ln_out


def load_molecular_opacities(
    molecules: List[str],
    data_dir: str,
    wl_grid_nm: np.ndarray,
    vmicro_kms: float,
    c12_c13: float = SOLAR_C12_C13,
    o16_o18: float = SOLAR_O16_O18,
    ti_isotopes: Optional[Dict[int, float]] = None,
    include_isotopologues: bool = True,
    pressure_broadening: bool = True,
    x_h2: float = _BROAD_X_H2,
    x_he: float = _BROAD_X_HE,
) -> Dict[str, MolecularOpacityTable]:
    """Ensure ExoMol data exists locally (downloading if needed) and return OS opacity tables."""
    # Hash the exact wavelength grid + vmicro for fast OS cross-section caching
    h = hashlib.sha1()
    h.update(np.asarray(wl_grid_nm, dtype=np.float64).tobytes())
    h.update(f"{vmicro_kms:.3f}:{x_h2:.4f}:{x_he:.4f}".encode("ascii"))
    grid_hash = h.hexdigest()[:12]
    iso_prefix = "os_iso_v6_" if pressure_broadening else "os_iso_v5_nobroad_"

    tables: Dict[str, MolecularOpacityTable] = {}
    for mol in molecules:
        has_h2o_18_local = False
        if mol == "H2O" and include_isotopologues:
            h2o18_files = _find_local_mol_files(mol, data_dir, sub_rel_dir=os.path.join("H2O", "1H2-18O"))
            has_h2o_18_local = bool(h2o18_files["h5"])

        iso_specs, iso_weights = (
            compute_isotopologue_weights(
                mol,
                c12_c13=c12_c13,
                o16_o18=o16_o18,
                ti_isotopes=ti_isotopes,
                has_h2o_18_local=has_h2o_18_local,
            )
            if include_isotopologues
            else ((), [1.0])
        )

        if len(iso_specs) <= 1:
            T_grid, P_grid, ln_xsec = _load_or_build_single_iso_arrays(
                mol,
                mol,
                data_dir,
                wl_grid_nm,
                vmicro_kms,
                grid_hash,
                pressure_broadening=pressure_broadening,
                x_h2=x_h2,
                x_he=x_he,
            )
            tables[mol] = MolecularOpacityTable(mol, T_grid, P_grid, ln_xsec)
            continue

        # Multi-isotopologue blended cache keyed on grid + exact isotopologue weights + local source files
        hi = hashlib.sha1()
        for idx_sp, (sp, wt) in enumerate(zip(iso_specs, iso_weights)):
            sub_dir = None if idx_sp == 0 else os.path.join(mol, sp[2])
            loc_f = _find_local_mol_files(mol, data_dir, sub_rel_dir=sub_dir)
            sig = _local_source_sig(loc_f) if (loc_f["h5"] or (loc_f["pf"] and loc_f["states"] and loc_f["trans"])) else ""
            hi.update(f"{sp[2]}:{wt:.10g}:{sig};".encode("ascii"))
        iso_hash = hi.hexdigest()[:10]
        mol_root_dir = os.path.join(data_dir, "exomol_data", mol)
        iso_cache_file = os.path.join(mol_root_dir, f"{iso_prefix}{grid_hash}_{iso_hash}.npz")
        if os.path.exists(iso_cache_file):
            try:
                with np.load(iso_cache_file) as npz:
                    tables[mol] = MolecularOpacityTable(
                        mol, npz["T_grid"], npz["P_grid"], npz["ln_xsec"]
                    )
                w_desc = ", ".join(f"{sp[2]}:{wt*100:.2f}%" for sp, wt in zip(iso_specs, iso_weights))
                print(f"[ExoMol] {mol}: loaded isotopologue blend ({os.path.basename(iso_cache_file)} | {w_desc}).")
                continue
            except Exception:
                pass

        iso_arrays: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for idx_sp, sp in enumerate(iso_specs):
            iso_slug = sp[2]
            sub_dir = None if idx_sp == 0 else os.path.join(mol, iso_slug)
            iso_lbl = mol if idx_sp == 0 else f"{mol}/{iso_slug}"
            arrs = _load_or_build_single_iso_arrays(
                mol,
                iso_lbl,
                data_dir,
                wl_grid_nm,
                vmicro_kms,
                grid_hash,
                iso_override=sp,
                sub_rel_dir=sub_dir,
                pressure_broadening=pressure_broadening,
                x_h2=x_h2,
                x_he=x_he,
            )
            iso_arrays.append(arrs)

        T_grid, P_grid, ln_xsec = _blend_isotopologue_tables(iso_arrays, iso_weights)
        os.makedirs(mol_root_dir, exist_ok=True)
        tmp_iso = iso_cache_file + ".tmp.npz"
        np.savez(tmp_iso, T_grid=T_grid, P_grid=P_grid, ln_xsec=ln_xsec)
        os.replace(tmp_iso, iso_cache_file)
        w_desc = ", ".join(f"{sp[2]}:{wt*100:.2f}%" for sp, wt in zip(iso_specs, iso_weights))
        print(f"[ExoMol] {mol}: blended {len(iso_specs)} isotopologues ({w_desc}) -> {os.path.basename(iso_cache_file)}.")
        tables[mol] = MolecularOpacityTable(mol, T_grid, P_grid, ln_xsec)

    return tables
