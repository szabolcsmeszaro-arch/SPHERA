"""ExoMol molecular opacity downloader, parser, and OS cross-section engine."""

import bz2
import glob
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

from .constants import C2_CM_K, C_LIGHT, K_BOLTZ, M_U, PI

try:
    import h5py
    HAS_H5PY = True
except ImportError:
    HAS_H5PY = False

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

# Curated ExoMol registry: mol -> (exomol_slug, iso_slug, dataset_candidates, prefer_xsec_h5, mass_amu)
EXOMOL_REGISTRY: Dict[str, Tuple[str, str, Tuple[str, ...], bool, float]] = {
    "H2O": ("H2O", "1H2-16O", ("POKAZATEL", "BT2"), True, 18.01056),
    "TiO": ("TiO", "48Ti-16O", ("Toto",), True, 63.866),
    "CO": ("CO", "12C-16O", ("Li2015",), False, 27.99491),
    "OH": ("OH", "16O-1H", ("MYTHOS", "MoLLIST-OH"), False, 17.00274),
    "CN": ("CN", "12C-14N", ("MoLLIST", "Trihybrid"), False, 26.00307),
    "CH": ("CH", "12C-1H", ("MoLLIST",), False, 13.00783),
    "NH": ("NH", "14N-1H", ("2kNigHt", "kNigHt", "MoLLIST-NH"), False, 15.01090),
    "SiO": ("SiO", "28Si-16O", ("EBJT", "SiOUVenIR"), False, 43.97184),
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

_HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; SPHERA/2.0; +https://www.exomol.com)"
}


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

    # Match isotopologue entry whose file URLs contain `iso_slug`, else pick first
    chosen_iso_dict = None
    if iso_slug:
        for _, iso_d in payload.items():
            if not isinstance(iso_d, dict):
                continue
            blob = json.dumps(iso_d)
            if f"/{iso_slug}/" in blob or f"{iso_slug}__" in blob:
                chosen_iso_dict = iso_d
                break
    if chosen_iso_dict is None:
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

    opacity_sec = chosen_iso_dict.get("opacity", {})
    if isinstance(opacity_sec, dict):
        ds_obj = _pick_dataset(opacity_sec, ds_candidates)
        if ds_obj:
            for fobj in ds_obj.get("files", []):
                u = _norm_url(fobj.get("url", ""))
                if u.endswith(".xsec.TauREx.h5"):
                    result["h5"].append(u)

    pf_sec = chosen_iso_dict.get("partitionfunction", {})
    if isinstance(pf_sec, dict):
        ds_obj = _pick_dataset(pf_sec, ds_candidates)
        if ds_obj:
            for fobj in ds_obj.get("files", []):
                u = _norm_url(fobj.get("url", ""))
                if u.endswith(".pf"):
                    result["pf"].append(u)

    ll_sec = chosen_iso_dict.get("linelist", {})
    if isinstance(ll_sec, dict):
        ds_obj = _pick_dataset(ll_sec, ds_candidates)
        if ds_obj:
            for fobj in ds_obj.get("files", []):
                u = _norm_url(fobj.get("url", ""))
                if ".states" in u:
                    result["states"].append(u)
                elif ".trans" in u:
                    result["trans"].append(u)

    return result


def _find_local_mol_files(mol_name: str, data_dir: str) -> Dict[str, List[str]]:
    """Search workspace root and exomol_data/<mol> for local ExoMol files."""
    search_dirs = [
        data_dir,
        os.path.join(data_dir, mol_name),
        os.path.join(data_dir, "exomol_data", mol_name),
    ]
    found = {"h5": [], "pf": [], "states": [], "trans": [], "def": []}
    for d in search_dirs:
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            full = os.path.join(d, fn)
            if not os.path.isfile(full):
                continue
            low = fn.lower()
            if d == data_dir and mol_name.lower() not in low:
                continue
            if low.endswith(".h5"):
                found["h5"].append(full)
            elif low.endswith(".pf"):
                found["pf"].append(full)
            elif ".states" in low and not low.endswith(".part"):
                found["states"].append(full)
            elif ".trans" in low and not low.endswith(".part"):
                found["trans"].append(full)
            elif low.endswith(".def") or low.endswith(".def.json"):
                found["def"].append(full)
    return found


def ensure_exomol_files(mol_name: str, data_dir: str) -> Dict[str, List[str]]:
    """Locate local ExoMol files for mol_name, or download them from exomol.com."""
    found = _find_local_mol_files(mol_name, data_dir)
    if found["h5"] or (found["pf"] and found["states"] and found["trans"]):
        return found

    mol_dir = os.path.join(data_dir, "exomol_data", mol_name)
    os.makedirs(mol_dir, exist_ok=True)
    session = requests.Session()

    if mol_name in EXOMOL_REGISTRY:
        mol_slug, iso_slug, ds_candidates, prefer_h5, _ = EXOMOL_REGISTRY[mol_name]
    else:
        mol_slug, iso_slug, ds_candidates, prefer_h5 = mol_name, None, (), True

    # Query official ExoMol JSON API first to get exact live URLs (handles .R15000 vs __R15000, chunked .trans, etc.)
    api_urls = _query_exomol_api(session, mol_slug, iso_slug, ds_candidates)
    if prefer_h5 and HAS_H5PY and api_urls["h5"]:
        _download_file(session, api_urls["h5"][0], os.path.join(mol_dir, os.path.basename(api_urls["h5"][0])))
        if api_urls["pf"]:
            _download_file(session, api_urls["pf"][0], os.path.join(mol_dir, os.path.basename(api_urls["pf"][0])))
        return _find_local_mol_files(mol_name, data_dir)

    if not prefer_h5 and api_urls["pf"] and api_urls["states"] and api_urls["trans"]:
        _download_file(session, api_urls["pf"][0], os.path.join(mol_dir, os.path.basename(api_urls["pf"][0])))
        _download_file(session, api_urls["states"][0], os.path.join(mol_dir, os.path.basename(api_urls["states"][0])))
        for t_url in api_urls["trans"]:
            _download_file(session, t_url, os.path.join(mol_dir, os.path.basename(t_url)))
        return _find_local_mol_files(mol_name, data_dir)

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
                        return _find_local_mol_files(mol_name, data_dir)

        if api_urls["pf"] and api_urls["states"] and api_urls["trans"]:
            _download_file(session, api_urls["pf"][0], os.path.join(mol_dir, os.path.basename(api_urls["pf"][0])))
            _download_file(session, api_urls["states"][0], os.path.join(mol_dir, os.path.basename(api_urls["states"][0])))
            for t_url in api_urls["trans"]:
                _download_file(session, t_url, os.path.join(mol_dir, os.path.basename(t_url)))
            return _find_local_mol_files(mol_name, data_dir)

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


def _read_exomol_states(states_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Return 1-indexed arrays (E_cm1, g_tot) indexed by state ID."""
    ids, es, gs = [], [], []
    with _open_maybe_compressed(states_path) as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 3:
                try:
                    sid = int(parts[0])
                    en = float(parts[1])
                    g = float(parts[2])
                    ids.append(sid)
                    es.append(en)
                    gs.append(g)
                except ValueError:
                    continue
    max_id = max(ids)
    e_arr = np.zeros(max_id + 1, dtype=np.float64)
    g_arr = np.zeros(max_id + 1, dtype=np.float64)
    for sid, en, g in zip(ids, es, gs):
        e_arr[sid] = en
        g_arr[sid] = g
    return e_arr, g_arr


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
                if (k_hint - k) >= 2 and abs(v) > 6.5:
                    break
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
    nu_min: float,
    nu_max: float,
    c2_over_tmax: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse ASCII .trans byte chunk (`up lo A_fi [...]`) into filtered NumPy arrays."""
    n_bytes = len(buf)
    n_states = len(e_state)
    max_est = n_bytes // 5 + 16
    out_nu = np.empty(max_est, dtype=np.float64)
    out_elow = np.empty(max_est, dtype=np.float64)
    out_ga = np.empty(max_est, dtype=np.float64)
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
                    count += 1

    return out_nu[:count].copy(), out_elow[:count].copy(), out_ga[:count].copy()


def _build_from_linelist(
    mol_name: str,
    files: Dict[str, List[str]],
    wl_grid_nm: np.ndarray,
    vmicro_kms: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (T_grid, P_grid, ln_xsec) from ExoMol .pf + .states + .trans files."""
    t0 = time.time()
    pf_T, pf_Q = _read_exomol_pf(files["pf"][0])
    e_state, g_state = _read_exomol_states(files["states"][0])

    nu_min = 1.0e7 / float(wl_grid_nm[-1]) * 0.98
    nu_max = 1.0e7 / float(wl_grid_nm[0]) * 1.02
    c2_over_tmax = C2_CM_K / 8000.0

    nu_chunks, elow_chunks, ga_chunks = [], [], []
    chunk_bytes = 32 * 1024 * 1024
    for tpath in files["trans"]:
        with _open_binary_maybe_compressed(tpath) as f:
            rem = b""
            while True:
                b = f.read(chunk_bytes)
                if not b:
                    if rem:
                        buf = np.frombuffer(rem + b"\n", dtype=np.uint8)
                        c_nu, c_el, c_ga = _parse_trans_chunk_numba(
                            buf, e_state, g_state, nu_min, nu_max, c2_over_tmax
                        )
                        if len(c_nu) > 0:
                            nu_chunks.append(c_nu)
                            elow_chunks.append(c_el)
                            ga_chunks.append(c_ga)
                    break
                data = rem + b
                idx_nl = data.rfind(b"\n")
                if idx_nl < 0:
                    rem = data
                    continue
                blk = data[: idx_nl + 1]
                rem = data[idx_nl + 1 :]
                buf = np.frombuffer(blk, dtype=np.uint8)
                c_nu, c_el, c_ga = _parse_trans_chunk_numba(
                    buf, e_state, g_state, nu_min, nu_max, c2_over_tmax
                )
                if len(c_nu) > 0:
                    nu_chunks.append(c_nu)
                    elow_chunks.append(c_el)
                    ga_chunks.append(c_ga)

    if nu_chunks:
        nu_arr = np.concatenate(nu_chunks)
        elow_arr = np.concatenate(elow_chunks)
        ga_arr = np.concatenate(ga_chunks)
    else:
        nu_arr = np.zeros(0, dtype=np.float64)
        elow_arr = np.zeros(0, dtype=np.float64)
        ga_arr = np.zeros(0, dtype=np.float64)

    # Sort descending in wavenumber (= ascending in vacuum wavelength!)
    order = np.argsort(-nu_arr)
    nu_arr = np.ascontiguousarray(nu_arr[order])
    elow_arr = np.ascontiguousarray(elow_arr[order])
    ga_arr = np.ascontiguousarray(ga_arr[order])

    T_grid = np.array([
        600.0, 800.0, 1000.0, 1250.0, 1500.0, 1800.0, 2100.0, 2400.0,
        2800.0, 3200.0, 3700.0, 4200.0, 4800.0, 5600.0, 6600.0, 8000.0
    ], dtype=np.float64)
    Q_grid = np.interp(T_grid, pf_T, pf_Q)

    mass_amu = EXOMOL_REGISTRY.get(mol_name, ("", "", (), False, 30.0))[4]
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

    # Vectorized linear interpolation over all (nP, nT) at once
    interp_vals = (1.0 - w)[None, None, :] * data[:, :, idx_lo] + w[None, None, :] * data[:, :, idx_hi]

    # Apply mild Gaussian smoothing in log-lambda for microturbulence if vmicro > 0
    if vmicro_kms > 0.2:
        dln_lam = float(np.median(np.diff(np.log(wl_grid_nm))))
        sigma_pix = (vmicro_kms * 1.0e5 / C_LIGHT) / dln_lam
        if sigma_pix > 0.35:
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
            interp_vals = smoothed

    ln_xsec[:, :, valid] = np.log(np.maximum(interp_vals.astype(np.float64), 1.0e-38)).astype(np.float32)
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

        # Temperature interpolation with bounded extrapolation above T_max (e.g. > 3400 K)
        if T <= self.T_grid[0]:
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


def load_molecular_opacities(
    molecules: List[str],
    data_dir: str,
    wl_grid_nm: np.ndarray,
    vmicro_kms: float,
) -> Dict[str, MolecularOpacityTable]:
    """Ensure ExoMol data exists locally (downloading if needed) and return OS opacity tables."""
    # Hash the exact wavelength grid + vmicro for fast OS cross-section caching
    h = hashlib.sha1()
    h.update(np.asarray(wl_grid_nm, dtype=np.float64).tobytes())
    h.update(f"{vmicro_kms:.3f}".encode("ascii"))
    grid_hash = h.hexdigest()[:12]

    tables: Dict[str, MolecularOpacityTable] = {}
    for mol in molecules:
        cache_dir = os.path.join(data_dir, "exomol_data", mol)
        cache_file = os.path.join(cache_dir, f"os_cache_{grid_hash}.npz")
        if os.path.exists(cache_file):
            try:
                with np.load(cache_file) as npz:
                    tables[mol] = MolecularOpacityTable(
                        mol, npz["T_grid"], npz["P_grid"], npz["ln_xsec"]
                    )
                print(f"[ExoMol] {mol}: loaded cached OS table ({os.path.basename(cache_file)}).")
                continue
            except Exception:
                pass

        files = ensure_exomol_files(mol, data_dir)
        if files["h5"]:
            T_grid, P_grid, ln_xsec = _build_from_taurex_h5(mol, files["h5"][0], wl_grid_nm, vmicro_kms)
        else:
            T_grid, P_grid, ln_xsec = _build_from_linelist(mol, files, wl_grid_nm, vmicro_kms)

        os.makedirs(cache_dir, exist_ok=True)
        np.savez(cache_file, T_grid=T_grid, P_grid=P_grid, ln_xsec=ln_xsec)
        tables[mol] = MolecularOpacityTable(mol, T_grid, P_grid, ln_xsec)

    return tables
