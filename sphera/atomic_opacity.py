"""Kurucz gfall08oct17.dat parser, binary cache, and Numba Voigt OS opacity engine."""

import hashlib
import json
import math
import os
import shutil
import time
import uuid
import weakref
from bisect import bisect_left
import requests
from typing import List, Optional, Tuple
import numpy as np

from .abundances import ATOMIC_WEIGHTS, AbundanceTable
from .constants import A0_BOHR, C2_CM_K, C_LIGHT, E_CHARGE, EV_TO_CM1, EV_TO_ERG, H_PLANCK, K_BOLTZ, M_ELECTRON, M_U, PI, RYD_EV, RYD_H_EV
from .eos_chemistry import EOSSolver, IP1_EV, IP2_EV, ensure_statmech_loaded
from .modern_physics_data import (
    _env_max_cache_bytes,
    get_allard_alkali_tables,
    get_allard_cache_sig,
    get_barklem_abo_tables,
    get_sh99_cache_sig,
    get_stehle_hutcheon_tables,
    is_stale_tmp_file,
    read_npz_member_shape,
    save_npz_atomic,
)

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

GFALL_URL = "http://kurucz.harvard.edu/linelists/gfnew/gfall08oct17.dat"
GFALL_SHA256 = "6af766b3d4d2af2b1a22e7f1774b9da69926286be8031713bdd5489dc0f18bdd"

def ensure_gfall_file(gfall_path: str, url: str = GFALL_URL) -> str:
    """Download gfall08oct17.dat atomically if missing or empty."""
    if os.path.exists(gfall_path) and os.path.getsize(gfall_path) > 0:
        return gfall_path

    os.makedirs(os.path.dirname(os.path.abspath(gfall_path)), exist_ok=True)
    part_path = gfall_path + ".part"
    headers = {"User-Agent": "Mozilla/5.0 (compatible; SPHERA/2.0)"}

    print(f"[Atomic] Downloading {url} -> {gfall_path}")
    try:
        with requests.get(url, headers=headers, stream=True, timeout=180) as resp:
            resp.raise_for_status()
            ctype = resp.headers.get("content-type", "")
            if "text/html" in ctype.lower():
                raise IOError(f"Refusing HTML response (Content-Type: {ctype}) while downloading {os.path.basename(gfall_path)}")
            total = int(resp.headers.get("content-length", 0))
            downloaded = 0
            last_pct = -20
            sha = hashlib.sha256()

            with open(part_path, "wb") as out:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    out.write(chunk)
                    sha.update(chunk)
                    downloaded += len(chunk)
                    if total > 0:
                        pct = int(100 * downloaded / total)
                        if pct >= last_pct + 20:
                            last_pct = pct
                            print(
                                f"[Atomic] {os.path.basename(gfall_path)}: "
                                f"{pct}% ({downloaded / 1e6:.1f}/{total / 1e6:.1f} MB)"
                            )
            if downloaded <= 0:
                raise IOError(f"Empty download for {os.path.basename(gfall_path)}")
            if total > 0 and not resp.headers.get("content-encoding") and downloaded != total:
                raise IOError(
                    f"Incomplete download for {os.path.basename(gfall_path)}: got {downloaded} of {total} bytes"
                )

        with open(part_path, "rb") as chk:
            head_l = chk.read(512).lstrip().lower()
        if head_l.startswith((b"<!doctype html", b"<html", b"<head", b"<title")):
            raise IOError(f"Refusing HTML error page saved as {os.path.basename(gfall_path)}")
        if url == GFALL_URL and sha.hexdigest().lower() != GFALL_SHA256:
            raise IOError(
                f"SHA-256 mismatch for {os.path.basename(gfall_path)}: "
                f"expected {GFALL_SHA256[:16]}..., got {sha.hexdigest()[:16]}..."
            )

        os.replace(part_path, gfall_path)
    except Exception:
        if os.path.exists(part_path):
            try:
                os.remove(part_path)
            except OSError:
                pass
        raise

    return gfall_path

def air_to_vacuum_nm(wl_air_nm: np.ndarray) -> np.ndarray:
    """Convert air wavelengths (> 200 nm) to vacuum using Birch & Downs (1994)."""
    wl_vac = wl_air_nm.copy()
    m = wl_air_nm > 200.0
    if not np.any(m):
        return wl_vac
    lam = wl_air_nm[m]
    s = 1.0e3 / lam  # um^-1
    s2 = s * s
    n_m1 = 1.0e-8 * (8342.54 + 2406147.0 / (130.0 - s2) + 15998.0 / (38.9 - s2))
    # One refinement step using vacuum wavenumber
    s_vac = 1.0e3 / (lam * (1.0 + n_m1))
    s2_v = s_vac * s_vac
    n_m1 = 1.0e-8 * (8342.54 + 2406147.0 / (130.0 - s2_v) + 15998.0 / (38.9 - s2_v))
    wl_vac[m] = lam * (1.0 + n_m1)
    return wl_vac


def _barklem_abo_sig(abo: Optional[dict]) -> Tuple[int, str]:
    """Return ``(abo_applied, abo_sig)`` uniquely identifying Barklem ABO availability and table contents."""
    if abo is None or len(abo.get("wl_vac_nm", ())) == 0:
        return 0, "none"
    h = hashlib.sha1()
    for k in ("z", "ion", "wl_vac_nm", "e_low_cm1", "sigma_a02", "alpha"):
        h.update(np.ascontiguousarray(abo[k]).tobytes())
    return 1, f"abo_{h.hexdigest()[:12]}"


_ABO_UNSET = object()


def _parse_gfall_raw(
    gfall_path: str,
    wl_min_nm: float = 90.0,
    wl_max_nm: float = 50000.0,
    abo=_ABO_UNSET,
):
    """Parse gfall08oct17.dat fixed-width ASCII records into compact typed arrays."""
    t0 = time.time()
    ensure_statmech_loaded()
    n_est = max(1, os.path.getsize(gfall_path) // 160)

    wl_arr = np.empty(n_est, dtype=np.float64)
    gf_arr = np.empty(n_est, dtype=np.float32)
    z_arr = np.empty(n_est, dtype=np.uint8)
    ion_arr = np.empty(n_est, dtype=np.uint8)
    elow_arr = np.empty(n_est, dtype=np.float32)
    grad_arr = np.empty(n_est, dtype=np.float32)
    gstark_arr = np.empty(n_est, dtype=np.float32)
    stark_texp_arr = np.empty(n_est, dtype=np.float32)
    gvdw_arr = np.empty(n_est, dtype=np.float32)

    # MARCS (2008) p. 956 Unsöld enhancement factors
    unsold_enh = {11: 2.0, 14: 1.3, 20: 1.8, 26: 1.4}

    idx = 0
    bad = 0
    with open(gfall_path, "rb") as f:
        for line in f:
            if len(line) < 98:
                continue
            try:
                wl = float(line[0:11])
                if wl < wl_min_nm or wl > wl_max_nm:
                    continue
                elem = float(line[18:24])
                z = int(elem)
                if z < 1 or z > 92:
                    continue
                ion = int(round((elem - z) * 100.0))
                if ion < 0 or ion > 2:
                    continue
                loggf = float(line[11:18])
                e1 = abs(float(line[24:36]))
                e2 = abs(float(line[52:64]))
                e_low = e1 if e1 < e2 else e2
                e_up = e2 if e1 < e2 else e1

                s_gr = line[80:86].strip()
                s_gs = line[86:92].strip()
                s_gw = line[92:98].strip()
                gr = float(s_gr) if s_gr else 0.0
                gs = float(s_gs) if s_gs else 0.0
                gw = float(s_gw) if s_gw else 0.0
                ref = line[98:102].strip() if len(line) >= 102 else b""

                s_x1 = line[109:115].strip() if len(line) >= 115 else ""
                s_x2 = line[118:124].strip() if len(line) >= 124 else ""
                x1 = float(s_x1) if s_x1 else 0.0
                x2 = float(s_x2) if s_x2 else 0.0
            except ValueError:
                bad += 1
                continue

            wl_cm = wl * 1.0e-7
            gam_rad = (10.0 ** gr) if gr != 0.0 else (0.2223 / (wl_cm * wl_cm))
            need_stark = not (gs != 0.0 and gs <= 3.0 and ref != b"K04A")
            need_vdw = not (gw < 0.0 and ref != b"K04A")
            n2_lo = 0.0
            n2_up = 0.0
            zeff = float(ion + 1)
            if (need_stark or need_vdw) and ion <= 1:
                chi_cm1 = (float(IP1_EV[z]) if ion == 0 else float(IP2_EV[z])) * EV_TO_CM1
                if chi_cm1 > 0.0 and e_up < chi_cm1 and e_low < chi_cm1:
                    n2_lo = (zeff * zeff * 109737.316) / (chi_cm1 - e_low)
                    n2_up = (zeff * zeff * 109737.316) / (chi_cm1 - e_up)

            if not need_stark:
                gam_stark = 10.0 ** gs
                stark_texp = 1.0 / 6.0
            elif n2_up > 0.0:
                # Korg.jl approximate_gammas (Wheeler+ 2023, adapted from Cowley 1971) at T=1e4 K (scales as T^-0.5).
                # Note: its 2.25910152e-7 prefactor runs ~+0.4/+0.6 dex above Kurucz medians on the ~1.4% of lines lacking gs.
                n2_c = min(n2_up, 1600.0)
                gam_stark = max(1.0e-8, min(2.25910152e-7 * (n2_c * n2_c) / (zeff * zeff), 1.0e-1))
                stark_texp = -0.5
            else:
                # Autoionizing or doubly ionized fallback using n_eff = 2.5 (scales as T^-0.5)
                gam_stark = 2.25910152e-7 * (6.25 * 6.25) / (zeff * zeff)
                stark_texp = -0.5

            if not need_vdw:
                gam_vdw = 10.0 ** gw
            else:
                # Unsöld (1955) delta <r^2> approximation at T=1e4 K with MARCS enhancement factor.
                # Convert linear C6^nu [cm^6/s] to angular C6^omega = 2*pi*C6^nu before Lindholm-Foley 8.08*(C6^omega)^0.4*v^0.6.
                enh = unsold_enh.get(z, 2.5) if ion == 0 else 2.5
                gam_vdw = enh * 2.5e-8
                if n2_up > 0.0 and n2_lo > 0.0:
                    dr2 = 2.5 * (n2_up * n2_up - n2_lo * n2_lo) / (zeff * zeff)
                    if dr2 > 0.0:
                        c6_omega = 2.0 * PI * 6.46e-34 * dr2
                        gam_vdw = enh * 8.08 * (c6_omega ** 0.4) * 4.98e3

            if idx >= len(wl_arr):
                new_cap = int(len(wl_arr) * 1.25) + 10000
                wl_arr.resize(new_cap)
                gf_arr.resize(new_cap)
                z_arr.resize(new_cap)
                ion_arr.resize(new_cap)
                elow_arr.resize(new_cap)
                grad_arr.resize(new_cap)
                gstark_arr.resize(new_cap)
                stark_texp_arr.resize(new_cap)
                gvdw_arr.resize(new_cap)

            wl_arr[idx] = wl
            gf_arr[idx] = 10.0 ** (loggf + x1 + x2)
            z_arr[idx] = z
            ion_arr[idx] = ion
            elow_arr[idx] = e_low
            grad_arr[idx] = gam_rad
            gstark_arr[idx] = gam_stark
            stark_texp_arr[idx] = stark_texp
            gvdw_arr[idx] = gam_vdw
            idx += 1

    wl_vac = air_to_vacuum_nm(wl_arr[:idx])
    order = np.argsort(wl_vac)

    wl_sorted = np.ascontiguousarray(wl_vac[order], dtype=np.float64)
    z_sorted = np.ascontiguousarray(z_arr[:idx][order], dtype=np.uint8)
    ion_sorted = np.ascontiguousarray(ion_arr[:idx][order], dtype=np.uint8)
    elow_sorted = np.ascontiguousarray(elow_arr[:idx][order], dtype=np.float32)
    gvdw_sorted = np.ascontiguousarray(gvdw_arr[:idx][order], dtype=np.float32)
    vdw_texp_sorted = np.full(idx, 0.3, dtype=np.float32)

    if abo is _ABO_UNSET:
        abo = get_barklem_abo_tables()

    n_abo_matched = _apply_barklem_abo_to_gfall(
        wl_sorted, z_sorted, ion_sorted, elow_sorted, gvdw_sorted, vdw_texp_sorted,
        gf_sorted=gf_arr[:idx][order], abo=abo,
    )
    abo_applied, abo_sig = _barklem_abo_sig(abo)

    data = {
        "wl_vac_nm": wl_sorted,
        "gf": gf_arr[:idx][order],
        "z": z_sorted,
        "ion": ion_sorted,
        "e_low_cm1": elow_sorted,
        "gam_rad": grad_arr[:idx][order],
        "gam_stark": gstark_arr[:idx][order],
        "stark_texp": np.ascontiguousarray(stark_texp_arr[:idx][order], dtype=np.float32),
        "gam_vdw": gvdw_sorted,
        "vdw_texp": vdw_texp_sorted,
        "_abo_applied": abo_applied,
        "_abo_sig": abo_sig,
    }
    elapsed = time.time() - t0
    print(
        f"[Atomic] Parsed {idx:,} lines from gfall (skipped {bad} malformed, "
        f"{n_abo_matched:,} matched to Barklem ABO) in {elapsed:.2f}s."
    )
    return data


def _apply_barklem_abo_to_gfall(
    wl_sorted: np.ndarray,
    z_sorted: np.ndarray,
    ion_sorted: np.ndarray,
    elow_sorted: np.ndarray,
    gvdw_sorted: np.ndarray,
    vdw_texp_sorted: np.ndarray,
    gf_sorted: Optional[np.ndarray] = None,
    abo=_ABO_UNSET,
) -> int:
    """Overlay Barklem (2000a, 2005, 2007) ABO vdW widths and T-exponents onto sorted gfall lines."""
    if abo is _ABO_UNSET:
        abo = get_barklem_abo_tables()
    if abo is None or len(wl_sorted) == 0:
        return 0

    abo_wl = abo["wl_vac_nm"]
    abo_z = abo["z"]
    abo_ion = abo["ion"]
    abo_elow = abo["e_low_cm1"]
    abo_sig = abo["sigma_a02"]
    abo_alp = abo["alpha"]

    v0 = 1.0e6
    m_h = 1.00794
    k_boltz = K_BOLTZ
    a0_2 = A0_BOHR * A0_BOHR

    # Precompute gamma_vdw(T=1e4 K) per unit n_HI and T-exponent (1 - alpha)/2 for each ABO line
    n_abo = len(abo_wl)
    gam_1e4 = np.empty(n_abo, dtype=np.float32)
    texp_arr = np.empty(n_abo, dtype=np.float32)
    for j in range(n_abo):
        zj = int(abo_z[j])
        ma = float(ATOMIC_WEIGHTS[zj])
        m_red = (m_h * ma / (m_h + ma)) * M_U
        v_bar = math.sqrt(8.0 * k_boltz * 10000.0 / (PI * m_red))
        alp = float(abo_alp[j])
        sig_cm2 = float(abo_sig[j]) * a0_2
        g_val = 2.0 * ((4.0 / PI) ** (0.5 * alp)) * math.gamma(2.0 - 0.5 * alp) * v0 * sig_cm2 * ((v_bar / v0) ** (1.0 - alp))
        gam_1e4[j] = g_val
        texp_arr[j] = 0.5 * (1.0 - alp)

    i0_all = np.searchsorted(wl_sorted, abo_wl - 0.03, side="left")
    i1_all = np.searchsorted(wl_sorted, abo_wl + 0.03, side="right")
    upgraded = np.zeros(len(wl_sorted), dtype=np.bool_)

    for j in range(n_abo):
        i0 = int(i0_all[j])
        i1 = int(i1_all[j])
        if i1 <= i0:
            continue
        zj = abo_z[j]
        ij = abo_ion[j]
        ej = abo_elow[j]
        if ej < 0.0:
            # Sentinel elow = -1.0 in barklem2000_hlist.dat (e.g., Ba II 585/614/650,
            # Mg I 470, Ca II IR triplet 8498/8542/8662, Sr II IR triplet, resonance doublets).
            # Match tightly within +/- 0.01 nm and restrict to lines sharing the strongest
            # component's lower energy (+/- 50 cm^-1) so HFS components upgrade cleanly.
            cand = (z_sorted[i0:i1] == zj) & (ion_sorted[i0:i1] == ij) & (np.abs(wl_sorted[i0:i1] - abo_wl[j]) <= 0.01)
            if np.any(cand) and gf_sorted is not None:
                c_idx = i0 + np.flatnonzero(cand)
                best_e = elow_sorted[c_idx[int(np.argmax(gf_sorted[c_idx]))]]
                m = cand & (np.abs(elow_sorted[i0:i1] - best_e) <= 50.0)
            else:
                m = cand
        else:
            m = (z_sorted[i0:i1] == zj) & (ion_sorted[i0:i1] == ij) & (np.abs(elow_sorted[i0:i1] - ej) <= 50.0)
        if np.any(m):
            sub_idx = i0 + np.flatnonzero(m)
            gvdw_sorted[sub_idx] = gam_1e4[j]
            vdw_texp_sorted[sub_idx] = texp_arr[j]
            upgraded[sub_idx] = True

    return int(np.count_nonzero(upgraded))


_GFALL_PARSER_VER = 8


def load_gfall_lines(gfall_path: str, cache_path: Optional[str] = None) -> dict:
    """Load Kurucz gfall lines (downloading gfall08oct17.dat if missing), creating/using a fast binary .npz cache."""
    ensure_gfall_file(gfall_path)
    if cache_path is None:
        cache_path = os.path.splitext(gfall_path)[0] + "_cache.npz"

    st = os.stat(gfall_path)
    src_size = int(st.st_size)
    src_mtime = int(st.st_mtime)
    abo = get_barklem_abo_tables()
    cur_abo_applied, cur_abo_sig = _barklem_abo_sig(abo)

    if os.path.exists(cache_path):
        try:
            with np.load(cache_path) as npz:
                if (
                    "parser_ver" in npz
                    and int(npz["parser_ver"]) == _GFALL_PARSER_VER
                    and int(npz["src_size"]) == src_size
                    and int(npz["src_mtime"]) == src_mtime
                    and "abo_applied" in npz
                    and "abo_sig" in npz
                    and int(npz["abo_applied"]) == cur_abo_applied
                    and str(npz["abo_sig"].item()) == cur_abo_sig
                ):
                    t0 = time.time()
                    data = {k: npz[k] for k in (
                        "wl_vac_nm", "gf", "z", "ion", "e_low_cm1", "gam_rad", "gam_stark", "stark_texp", "gam_vdw", "vdw_texp"
                    )}
                    data["_src_dir"] = os.path.dirname(os.path.abspath(gfall_path))
                    data["_src_size"] = src_size
                    data["_src_mtime"] = src_mtime
                    data["_parser_ver"] = _GFALL_PARSER_VER
                    data["_abo_applied"] = cur_abo_applied
                    data["_abo_sig"] = cur_abo_sig
                    print(f"[Atomic] Loaded {len(data['wl_vac_nm']):,} cached gfall lines in {time.time()-t0:.2f}s.")
                    return data
        except Exception:
            pass

    data = _parse_gfall_raw(gfall_path, abo=abo)
    abo_applied = int(data.pop("_abo_applied", cur_abo_applied))
    abo_sig = str(data.pop("_abo_sig", cur_abo_sig))
    save_npz_atomic(
        cache_path,
        compressed=False,
        parser_ver=np.array(_GFALL_PARSER_VER, dtype=np.int32),
        src_size=np.array(src_size, dtype=np.int64),
        src_mtime=np.array(src_mtime, dtype=np.int64),
        abo_applied=np.array(abo_applied, dtype=np.int8),
        abo_sig=np.array(abo_sig),
        **data,
    )
    print(f"[Atomic] Saved binary cache to {cache_path}")
    data["_src_dir"] = os.path.dirname(os.path.abspath(gfall_path))
    data["_src_size"] = src_size
    data["_src_mtime"] = src_mtime
    data["_parser_ver"] = _GFALL_PARSER_VER
    data["_abo_applied"] = abo_applied
    data["_abo_sig"] = abo_sig
    return data


@njit(inline="always", cache=True)
def _voigt_humlicek(a: float, v: float) -> float:
    """Fast Humlicek (1982) w4 approximation for the Voigt function H(a, v)."""
    av = abs(v)
    if a < 1.0e-7 and av <= 2.5:
        return math.exp(-v * v)
    if av > 15.0 or (a + av) > 15.0:
        # Region I asymptotic
        t = a - 1j * v
        z = t * 0.5641895835477563 / (0.5 + t * t)
        return z.real
    # Humlicek (1982) region II/III/IV unified complex rational approximation
    t = a - 1j * v
    s = av + a
    if s >= 5.5:
        u = t * t
        w = t * (1.410474 + u * 0.5641896) / (0.75 + u * (3.0 + u))
        return w.real
    elif a >= 0.195 * av - 0.176:
        w = (
            16.4955 + t * (20.20933 + t * (11.96482 + t * (3.778987 + t * 0.5642236)))
        ) / (
            16.4955 + t * (38.82363 + t * (39.27121 + t * (21.69274 + t * (6.699398 + t))))
        )
        return w.real
    else:
        u = t * t
        w = np.exp(u) - t * (
            36183.31 - u * (3321.9905 - u * (1540.787 - u * (219.0313 - u * (35.76683 - u * (1.320522 - u * 0.56419)))))
        ) / (
            32066.6 - u * (24322.84 - u * (9022.228 - u * (2186.181 - u * (364.2191 - u * (61.57037 - u * (1.841439 - u))))))
        )
        return w.real


@njit(parallel=True, cache=True)
def _compute_atomic_grid_numba(
    wl_grid_nm: np.ndarray,
    line_wl_nm: np.ndarray,
    line_gf: np.ndarray,
    line_z: np.ndarray,
    line_ion: np.ndarray,
    line_elow: np.ndarray,
    line_grad: np.ndarray,
    line_gstark: np.ndarray,
    line_stark_texp: np.ndarray,
    line_gvdw: np.ndarray,
    line_vdw_texp: np.ndarray,
    atomic_weights: np.ndarray,
    T_grid: np.ndarray,
    n_atom_grid: np.ndarray,     # (nT, nP, 93, 3)
    n_e_grid: np.ndarray,        # (nT, nP)
    n_6_grid: np.ndarray,        # (nT, nP)
    cutoff_grid: np.ndarray,     # (nT, nP, nLam): line cut-off per wavelength [cm^-1] (fraction of continuum absorption)
    u_part_grid: np.ndarray,     # (nT, 93, 3)
    vmicro_cms: float,
) -> np.ndarray:
    """Evaluate atomic line absorption [cm^-1] on (nT, nP, nLam) grid in parallel."""
    nT = len(T_grid)
    nP = n_e_grid.shape[1]
    nLam = len(wl_grid_nm)
    nLines = len(line_wl_nm)
    kappa_grid = np.zeros((nT, nP, nLam), dtype=np.float32)

    prefac_const = math.sqrt(PI) * (E_CHARGE * E_CHARGE) / (M_ELECTRON * C_LIGHT)
    c_light = C_LIGHT
    c2 = C2_CM_K
    k_boltz = 1.380649e-16
    m_u = M_U
    inv_4pi = 1.0 / (4.0 * PI)
    v_micro2 = vmicro_cms * vmicro_cms

    nTP = nT * nP
    for itp in prange(nTP):
        iT = itp // nP
        iP = itp % nP
        T = T_grid[iT]
        invT = c2 / T
        ne = n_e_grid[iT, iP]
        n6 = n_6_grid[iT, iP]
        cut_row = cutoff_grid[iT, iP]
        t_vdw = (T * 1.0e-4) ** 0.3
        t_stark_kur = (T * 1.0e-4) ** (1.0 / 6.0)
        t_stark_cow = (T * 1.0e-4) ** (-0.5)

        out_row = np.zeros(nLam, dtype=np.float64)

        v_th_over_c = np.empty(93, dtype=np.float64)
        for z_i in range(1, 93):
            v_th_over_c[z_i] = math.sqrt(2.0 * k_boltz * T / (atomic_weights[z_i] * m_u) + v_micro2) / c_light

        k_idx_hint = 0
        for l_idx in range(nLines):
            wl0 = line_wl_nm[l_idx]
            z = line_z[l_idx]
            ion = line_ion[l_idx]
            n_sp = n_atom_grid[iT, iP, z, ion]
            if n_sp <= 0.0:
                continue
            u_sp = u_part_grid[iT, z, ion]
            elow = line_elow[l_idx]
            boltz = math.exp(-min(elow * invT, 300.0))
            if boltz < 1.0e-35:
                continue

            nu0 = c_light / (wl0 * 1.0e-7)
            stim = 1.0 - math.exp(-min((1.0e7 / wl0) * invT, 500.0))
            dnu_D = nu0 * v_th_over_c[z]
            line_coeff = prefac_const * (n_sp / u_sp) * line_gf[l_idx] * boltz * stim / dnu_D

            while k_idx_hint < nLam - 1 and wl_grid_nm[k_idx_hint + 1] < wl0:
                k_idx_hint += 1
            while k_idx_hint > 0 and wl_grid_nm[k_idx_hint] > wl0:
                k_idx_hint -= 1
            cutoff_c = cut_row[k_idx_hint]  # cut-off at line centre (continuum-relative)

            # Skip negligible lines whose peak contribution is well below the local cut-off
            if line_coeff < cutoff_c * 0.1:
                continue

            texp = line_vdw_texp[l_idx]
            t_vdw_line = t_vdw if abs(texp - 0.3) < 1.0e-6 else ((T * 1.0e-4) ** texp)
            stexp = line_stark_texp[l_idx]
            if abs(stexp - (1.0 / 6.0)) < 1.0e-5:
                t_stark_line = t_stark_kur
            elif abs(stexp + 0.5) < 1.0e-5:
                t_stark_line = t_stark_cow
            else:
                t_stark_line = (T * 1.0e-4) ** stexp
            gam_tot = line_grad[l_idx] + line_gstark[l_idx] * ne * t_stark_line + line_gvdw[l_idx] * t_vdw_line * n6
            a_voigt = gam_tot * inv_4pi / dnu_D

            max_wing_nm = 60.0 if line_coeff > cutoff_c * 1.0e6 else 10.0

            k = k_idx_hint
            while k >= 0:
                wl_k = wl_grid_nm[k]
                if wl0 - wl_k > max_wing_nm:
                    break
                v = (nu0 - c_light / (wl_k * 1.0e-7)) / dnu_D
                val = line_coeff * _voigt_humlicek(a_voigt, v)
                out_row[k] += val
                if (k_idx_hint - k) >= 2 and val < cut_row[k]:
                    break
                k -= 1

            k = k_idx_hint + 1
            while k < nLam:
                wl_k = wl_grid_nm[k]
                if wl_k - wl0 > max_wing_nm:
                    break
                v = (nu0 - c_light / (wl_k * 1.0e-7)) / dnu_D
                val = line_coeff * _voigt_humlicek(a_voigt, v)
                out_row[k] += val
                if (k - k_idx_hint) >= 2 and val < cut_row[k]:
                    break
                k += 1

        for k in range(nLam):
            kappa_grid[iT, iP, k] = out_row[k]

    return kappa_grid


_A0_BOHR = A0_BOHR
_E_CH = E_CHARGE
_RYD_ERG = RYD_EV * EV_TO_ERG
_FOUR_PI_OVER_3 = 4.0 * PI / 3.0


@njit(inline="always", cache=True)
def hummer_mihalas_w_numba(
    T: float,
    n_eff: float,
    n_h1: float,
    n_he1: float,
    n_e: float,
) -> float:
    """Hummer & Mihalas (1988) orbital occupation probability w(n_eff)."""
    if n_eff <= 0.5:
        return 1.0
    n2 = n_eff * n_eff
    r_level = math.sqrt(2.5 * n2 * n2 + 0.5 * n2) * _A0_BOHR
    d_h = r_level + 1.7320508075688772 * _A0_BOHR
    d_he = r_level + 1.02 * _A0_BOHR
    neutral_term = n_h1 * (d_h * d_h * d_h) + n_he1 * (d_he * d_he * d_he)

    if n_eff > 3.0:
        K = (16.0 / 3.0) * ((n_eff / (n_eff + 1.0)) ** 2) * ((n_eff + 7.0 / 6.0) / (n2 + n_eff + 0.5))
    else:
        K = 1.0
    chi = _RYD_ERG / n2
    e2_sqk = (_E_CH * _E_CH) / (chi * math.sqrt(K))
    charged_term = 16.0 * (e2_sqk * e2_sqk * e2_sqk) * n_e
    arg = _FOUR_PI_OVER_3 * (neutral_term + charged_term)
    if arg >= 300.0:
        return 0.0
    return math.exp(-arg)


@njit(inline="always", cache=True)
def _bpo_gamma_self(T: float, sigma_a02: float, alpha_abo: float, n_h1: float) -> float:
    """Barklem, Piskunov & O'Mara (2000) FWHM -> HWHM*2 angular Gamma [rad/s] for H-H self-broadening."""
    if n_h1 <= 0.0:
        return 0.0
    # Reduced mass of H + H is m_H / 2
    m_red = 0.5 * 1.00794 * M_U
    v_bar = math.sqrt(8.0 * K_BOLTZ * T / (PI * m_red))
    v0 = 1.0e6
    sig_cm2 = sigma_a02 * _A0_BOHR * _A0_BOHR
    g_fac = math.gamma(2.0 - 0.5 * alpha_abo)
    fac_4pi = (4.0 / PI) ** (0.5 * alpha_abo)
    return 2.0 * fac_4pi * g_fac * v0 * sig_cm2 * ((v_bar / v0) ** (1.0 - alpha_abo)) * n_h1


@njit(inline="always", cache=True)
def _expint_e1(x: float) -> float:
    """Fast Abramowitz & Stegun exponential integral E1(x) for x > 0."""
    if x <= 0.0:
        return 50.0
    if x < 1.0:
        return -math.log(x) + (
            -0.57721566
            + x * (0.99999193 + x * (-0.24991055 + x * (0.05519968 + x * (-0.00976004 + x * 0.00107857))))
        )
    if x > 80.0:
        return 0.0
    p_num = x * (x * (x * (x + 8.5733287401) + 18.0590169730) + 8.6347608925) + 0.2677737343
    p_den = x * (x * (x * (x + 9.5733223454) + 25.6329561486) + 21.0996530827) + 3.9584969228
    return (math.exp(-x) / x) * (p_num / p_den)


@njit(inline="always", cache=True)
def _holtsmark_q(beta: float, P: float) -> float:
    """Area-conserving Hooper (1968) / Griem (1960) Debye-shielded Holtsmark microfield profile."""
    if beta > 500.0:
        b2 = beta * beta
        return (1.5 / math.sqrt(beta) + 27.0 / b2) / b2
    if beta < 1.0e-12:
        beta = 1.0e-12
    # Linear interpolation over Debye shielding parameter P in [0, 0.8]
    p_cl = 0.0 if P < 0.0 else (0.8 if P > 0.8 else P)
    im = int(5.0 * p_cl)
    if im > 3:
        im = 3
    ip = im + 1
    wtpp = 5.0 * (p_cl - 0.2 * im)
    wtpm = 1.0 - wtpp

    # Hooper (1968) microfield screening contraction scale s(P) and normalization integrals
    s_tbl = (1.0, 0.913, 0.789, 0.665, 0.553)
    norm_tbl = (0.999694, 1.001946, 1.004887, 1.007443, 1.009360)
    s_p = s_tbl[ip] * wtpp + s_tbl[im] * wtpm
    inv_norm = 1.0 / (norm_tbl[ip] * wtpp + norm_tbl[im] * wtpm)

    u = beta / s_p
    u2 = u * u
    wt_u = 0.5 * (10.0 - u)
    if wt_u < 0.0:
        wt_u = 0.0
    elif wt_u > 1.0:
        wt_u = 1.0
    pr1 = (8.0 / (83.0 + (2.0 + 0.95 * u2) * u)) if u <= 10.0 else 0.0
    pr2 = ((1.5 / math.sqrt(u) + 27.0 / u2) / u2) if u >= 8.0 else 0.0
    val_core = (pr1 * wt_u + pr2 * (1.0 - wt_u)) / s_p
    if beta <= 15.0:
        return val_core * inv_norm

    cc_vals = (511.318, 1.532, 4.044, 19.266, 41.812)
    dd_vals = (-6.070, -4.528, -8.759, -14.984, -23.956)
    cc = cc_vals[ip] * wtpp + cc_vals[im] * wtpm
    dd = dd_vals[ip] * wtpp + dd_vals[im] * wtpm
    b2 = beta * beta
    corr_hi = 1.0 + dd / (cc + beta * math.sqrt(beta))
    if corr_hi < 0.0:
        corr_hi = 0.0
    val_hi = ((1.5 / math.sqrt(beta) + 27.0 / b2) / b2) * corr_hi
    if beta >= 35.0:
        return val_hi * inv_norm
    w_bl = 0.5 * (1.0 - math.cos(PI * (beta - 15.0) / 20.0))
    return ((1.0 - w_bl) * val_core + w_bl * val_hi) * inv_norm


@njit(inline="always", cache=True)
def _griem_hooper_profile_dnu(
    wl_k: float,
    wl0: float,
    nu0: float,
    T: float,
    F0_br: float,
    knm: float,
    C1: float,
    C2: float,
    G1: float,
    width_b0: float,
    gcon1: float,
    gcon2: float,
    P_shield: float,
    b_h: float,
    d_lam_to_dnu: float,
    dnu_D: float,
    w_stk: float,
    a_stk: float,
    dI_dnu_dop0: float,
    c_light: float,
) -> float:
    """Evaluate Griem (1960, 1967) / Hooper (1968) + Voigt-core hydrogen profile [Hz^-1] at wl_k."""
    nu_k = c_light / (wl_k * 1.0e-7)
    dl_A = abs(wl_k - wl0) * 10.0
    beta = dl_A / max(F0_br * knm, 1.0e-30)
    y1 = C1 * beta
    y2 = C2 * beta * beta
    if y2 <= 1.0e-4 and y1 <= 1.0e-5:
        width_b = width_b0
    else:
        t_w = G1 * (0.5 * math.exp(-min(80.0, y1)) + _expint_e1(y1) - 0.5 * _expint_e1(y2)) * (
            1.0 - gcon1 / (1.0 + (90.0 * y1) ** 3) - gcon2 / (1.0 + 2000.0 * y1)
        )
        width_b = t_w if t_w > 1.0e-20 else 0.0
    ps = (0.9 * y1) ** 2
    qe = (ps + 0.03 * math.sqrt(y1)) / (ps + 1.0) if y1 > 0.0 else 0.0
    phi_stark = _holtsmark_q(math.hypot(beta, width_b), P_shield) * (1.0 + qe)
    if width_b > 0.0:
        phi_stark += (width_b / (PI * (width_b * width_b + beta * beta))) * (beta * beta / (beta * beta + b_h * b_h))
    dI_dlamA = phi_stark * math.sqrt(wl_k / wl0) / max(knm * F0_br, 1.0e-30)
    if nu_k < nu0:
        dI_dlamA *= math.exp(max((H_PLANCK * (nu_k - nu0)) / (K_BOLTZ * T), -50.0))
    dI_dnu_stark = dI_dlamA * d_lam_to_dnu
    dnu_abs = abs(nu_k - nu0)
    v_dop = dnu_abs / dnu_D
    vd2 = v_dop * v_dop
    L_s = w_stk / (PI * (w_stk * w_stk + dnu_abs * dnu_abs))
    dI_dnu = _voigt_humlicek(a_stk, v_dop) * dI_dnu_dop0 + (vd2 / (1.0 + vd2)) * (dI_dnu_stark - L_s)
    return dI_dnu if dI_dnu > 0.0 else 0.0


@njit(parallel=True, cache=True)
def _compute_hydrogen_grid_numba(
    wl_grid_nm: np.ndarray,
    T_grid: np.ndarray,
    n_h1_grid: np.ndarray,
    n_he1_grid: np.ndarray,
    n_e_grid: np.ndarray,
    u_hi_grid: np.ndarray,
    cutoff_grid: np.ndarray,
    vmicro_cms: float,
    sh_n_lo: np.ndarray,
    sh_n_up: np.ndarray,
    sh_log_gf: np.ndarray,
    sh_temps_off: np.ndarray,
    sh_temps_len: np.ndarray,
    sh_nes_off: np.ndarray,
    sh_nes_len: np.ndarray,
    sh_dnu_off: np.ndarray,
    sh_dnu_len: np.ndarray,
    sh_lam_off: np.ndarray,
    sh_prof_off: np.ndarray,
    sh_temps_flat: np.ndarray,
    sh_ln_nes_flat: np.ndarray,
    sh_ln_dnu_flat: np.ndarray,
    sh_lam_nm_flat: np.ndarray,
    sh_ln_prof_flat: np.ndarray,
) -> np.ndarray:
    """Evaluate Stehle-Hutcheon (1999) + Tremblay-Bergeron (2009) Brackett + BPO2000 + Hooper/Griem IR + HM88 H I lines."""
    nT = len(T_grid)
    nP = n_e_grid.shape[1]
    nLam = len(wl_grid_nm)
    nSH = len(sh_n_lo)
    kappa_h = np.zeros((nT, nP, nLam), dtype=np.float32)

    sigma_line_const = PI * E_CHARGE * E_CHARGE / (M_ELECTRON * C_LIGHT)
    prefac_voigt = math.sqrt(PI) * E_CHARGE * E_CHARGE / (M_ELECTRON * C_LIGHT)
    inv_4pi = 1.0 / (4.0 * PI)
    c_light = C_LIGHT
    k_ev = K_BOLTZ / EV_TO_ERG
    ryd_ev = RYD_H_EV
    inv_sqrt_pi = 1.0 / math.sqrt(PI)
    m_h_g = 1.00794 * M_U
    v_micro2 = vmicro_cms * vmicro_cms

    bpo_sig = (1180.0, 2320.0, 4208.0)
    bpo_alp = (0.677, 0.455, 0.380)
    inv_sqrt3 = math.sqrt(1.0 / 3.0)

    sh_covered = np.zeros((7, 31), dtype=np.uint8)
    for l_i in range(nSH):
        nl_s = int(sh_n_lo[l_i])
        nu_s = int(sh_n_up[l_i])
        if 1 <= nl_s <= 6 and nl_s < nu_s <= 30:
            sh_covered[nl_s, nu_s] = 1

    nTP = nT * nP
    for itp in prange(nTP):
        iT = itp // nP
        iP = itp % nP
        T = T_grid[iT]
        n_hi = n_h1_grid[iT, iP]
        if n_hi <= 0.0:
            continue
        n_he1 = n_he1_grid[iT, iP]
        ne = n_e_grid[iT, iP]
        u_hi = u_hi_grid[iT]
        cut_row_h = cutoff_grid[iT, iP]  # per-wavelength cut-off; H lines are truncated at 0.05x of it
        beta_ev = 1.0 / (k_ev * T)
        n_div_u = n_hi / max(u_hi, 1.0)
        v_th_h = math.sqrt(2.0 * K_BOLTZ * T / m_h_g + v_micro2)
        v_th_over_c = v_th_h / c_light

        w_occ = np.empty(32, dtype=np.float64)
        for n_idx in range(1, 32):
            w_occ[n_idx] = hummer_mihalas_w_numba(T, float(n_idx), n_hi, n_he1, ne)

        row = np.zeros(nLam, dtype=np.float64)

        # 1) Stehle & Hutcheon (1999) MMM Lyman/Balmer/Paschen (84) + Tremblay & Bergeron (2009) Brackett (10)
        for l_i in range(nSH):
            n_lo = sh_n_lo[l_i]
            n_up = sh_n_up[l_i]
            if n_up > 30:
                continue
            w_u = w_occ[n_up]
            if w_u < 1.0e-12:
                continue

            nt = sh_temps_len[l_i]
            nne = sh_nes_len[l_i]
            ndnu = sh_dnu_len[l_i]
            t0_off = sh_temps_off[l_i]
            ne0_off = sh_nes_off[l_i]
            x0_off = sh_dnu_off[l_i]
            l0_off = sh_lam_off[l_i]
            p0_off = sh_prof_off[l_i]

            ne_max = math.exp(sh_ln_nes_flat[ne0_off + nne - 1])
            ne_min = math.exp(sh_ln_nes_flat[ne0_off])
            ne_eff = ne_max if ne > ne_max else (ne_min if ne < ne_min else ne)
            w_sh = 1.0
            if ne < ne_min:
                w_sh = max(0.0, (ne - 0.1 * ne_min) / max(0.9 * ne_min, 1.0e-30))
            ln_ne = math.log(ne_eff)
            if ne > ne_max:
                # Above the table's highest n_e, extrapolate via Holtsmark microfield scaling
                # F0 ~ n_e^(2/3): evaluate dimensionless S(Delta_nu / F0_phys) from ne_max and
                # rescale amplitude by F0(ne_max) / F0(ne) so 2 * int phi_nu d(Delta_nu) = 1.
                F0 = 1.25e-9 * (ne ** (2.0 / 3.0))
                dln_f0_hi = (2.0 / 3.0) * math.log(ne / ne_max)
            else:
                F0 = 1.25e-9 * (ne_eff ** (2.0 / 3.0))
                dln_f0_hi = 0.0

            # T interpolation index/weight
            t_first = sh_temps_flat[t0_off]
            t_last = sh_temps_flat[t0_off + nt - 1]
            T_cl = t_first if T <= t_first else (t_last if T >= t_last else T)
            jt = 0
            while jt < nt - 2 and sh_temps_flat[t0_off + jt + 1] < T_cl:
                jt += 1
            wt = (T_cl - sh_temps_flat[t0_off + jt]) / max(sh_temps_flat[t0_off + jt + 1] - sh_temps_flat[t0_off + jt], 1.0e-12)

            # Microturbulence on the tabulated (thermal-Doppler-convolved) SH99/TB09 core: read the core at the
            # Doppler-equivalent temperature T_D = T + m_H * xi^2 / (2 k) (same v_D as sqrt(2kT/m_H + xi^2)),
            # blended back to the true-T table within ~8 Doppler widths so Stark wings keep thermal T.
            use_dop = v_micro2 > 0.0
            T_dop = T
            jt_d = jt
            wt_d = wt
            if use_dop:
                T_dop = T + (m_h_g * v_micro2) / (2.0 * K_BOLTZ)
                T_dcl = t_first if T_dop <= t_first else (t_last if T_dop >= t_last else T_dop)
                jt_d = 0
                while jt_d < nt - 2 and sh_temps_flat[t0_off + jt_d + 1] < T_dcl:
                    jt_d += 1
                wt_d = (T_dcl - sh_temps_flat[t0_off + jt_d]) / max(
                    sh_temps_flat[t0_off + jt_d + 1] - sh_temps_flat[t0_off + jt_d], 1.0e-12
                )

            # log(ne) interpolation index/weight
            jne = 0
            while jne < nne - 2 and sh_ln_nes_flat[ne0_off + jne + 1] < ln_ne:
                jne += 1
            wne = (ln_ne - sh_ln_nes_flat[ne0_off + jne]) / max(sh_ln_nes_flat[ne0_off + jne + 1] - sh_ln_nes_flat[ne0_off + jne], 1.0e-12)
            if wne < 0.0:
                wne = 0.0
            elif wne > 1.0:
                wne = 1.0

            # Interpolate shifted line center wl0 [nm] from lambda0(n_ne, n_T)
            wl0 = (
                (1.0 - wne) * ((1.0 - wt) * sh_lam_nm_flat[l0_off + jne * nt + jt] + wt * sh_lam_nm_flat[l0_off + jne * nt + jt + 1])
                + wne * ((1.0 - wt) * sh_lam_nm_flat[l0_off + (jne + 1) * nt + jt] + wt * sh_lam_nm_flat[l0_off + (jne + 1) * nt + jt + 1])
            )
            if wl0 < wl_grid_nm[0] * 0.7 or wl0 > wl_grid_nm[nLam - 1] * 1.3:
                continue

            E_lo = ryd_ev * (1.0 - 1.0 / float(n_lo * n_lo))
            E_up = ryd_ev * (1.0 - 1.0 / float(n_up * n_up))
            occ = w_u * (math.exp(-min(beta_ev * E_lo, 500.0)) - math.exp(-min(beta_ev * E_up, 500.0)))
            if occ <= 1.0e-35:
                continue

            gf = 10.0 ** sh_log_gf[l_i]
            amp = sigma_line_const * n_div_u * gf * occ
            nu0 = c_light / (wl0 * 1.0e-7)

            # Locate wl0 in sorted wl_grid_nm
            lo_b = 0
            hi_b = nLam - 1
            while lo_b < hi_b:
                mid = (lo_b + hi_b) // 2
                if wl_grid_nm[mid] < wl0:
                    lo_b = mid + 1
                else:
                    hi_b = mid
            k_c = lo_b

            # Self / resonance broadening HWHM [rad/s -> Hz via /(4pi)] for non-Doppler wing excess
            gam_self = 0.0
            if n_lo == 2 and (n_up == 3 or n_up == 4 or n_up == 5):
                idx_bpo = n_up - 3
                gam_self = _bpo_gamma_self(T, bpo_sig[idx_bpo], bpo_alp[idx_bpo], n_hi)
            elif n_lo == 1:
                # Ali & Griem (1966) Lyman 1s <-> np resonance broadening FWHM [rad/s]: sqrt(g_1s / g_np) = sqrt(2/6) = 1/sqrt(3)
                gam_self = 3.84 * PI * inv_sqrt3 * (E_CHARGE * E_CHARGE * gf / (2.0 * M_ELECTRON * 2.0 * PI * nu0)) * n_hi
            elif n_lo == 2:
                # Ali & Griem (1966) Balmer lower-level 2p <-> 1s Lyman-alpha resonance coupling
                f12 = 0.4162
                nu12 = 2.46607e15
                gam_self = 3.84 * PI * inv_sqrt3 * (E_CHARGE * E_CHARGE * f12 / (M_ELECTRON * 2.0 * PI * nu12)) * n_hi

            wl_cm_0 = wl0 * 1.0e-7
            gam_self += 0.2223 / (wl_cm_0 * wl_cm_0)
            dnu_D = nu0 * v_th_over_c
            a_self = gam_self * inv_4pi / dnu_D
            coeff_voigt = prefac_voigt * n_div_u * gf * occ / dnu_D

            c0_00 = p0_off + (jne * nt + jt_d)
            c0_01 = p0_off + ((jne + 1) * nt + jt_d)
            ln_p_c = (
                (1.0 - wne) * ((1.0 - wt_d) * sh_ln_prof_flat[c0_00] + wt_d * sh_ln_prof_flat[c0_00 + 1])
                + wne * ((1.0 - wt_d) * sh_ln_prof_flat[c0_01] + wt_d * sh_ln_prof_flat[c0_01 + 1])
                - dln_f0_hi
            )
            dIdnu_0 = math.exp(ln_p_c) if ln_p_c > -700.0 else 0.0
            dnu_eff = dnu_D if dIdnu_0 <= 0.0 else max(dnu_D, inv_sqrt_pi / dIdnu_0)
            # Lower limit of the profile: a Doppler profile convolved with any symmetric Stark profile S obeys
            # P(v) = int S(u) G(v - u) du >= P(0) exp(-v^2), v = dnu / dnu_D (the factor under the integral is
            # cosh(2 v u) >= 1). At low n_e the tables sample the Doppler core with only a few points (gaps up to a
            # factor 4 in dnu) and lie far below this limit between them, so the ln-ln interpolation in dnu and at fixed
            # dnu / F0 in n_e lost up to 30% of the area of H alpha (until 2026-12-25). P(0) of a Doppler core goes as
            # T_D^-1/2: corrected for its ln-linear interpolation in T, by its Doppler fraction P(0) sqrt(pi) dnu_D.
            lnT_nodes = (1.0 - wt_d) * math.log(sh_temps_flat[t0_off + jt_d]) + wt_d * math.log(sh_temps_flat[t0_off + jt_d + 1])
            ln_floor0 = ln_p_c + min(1.0, dIdnu_0 * dnu_D / inv_sqrt_pi) * 0.5 * (lnT_nodes - math.log(T_dop))
            a_eff = gam_self * inv_4pi / dnu_eff
            coeff_eff = prefac_voigt * n_div_u * gf * occ / dnu_eff

            # Evaluate line within adaptive window around wl0 (up to +-140 nm for Halpha/Lya/Br-alpha)
            max_wing_nm = 140.0 if n_up <= 5 else (60.0 if n_lo == 4 and n_up <= 8 else 35.0)
            for direction in (-1, 1):
                k = k_c if direction == -1 else (k_c + 1)
                step_cnt = 0
                while 0 <= k < nLam:
                    wl_k = wl_grid_nm[k]
                    if abs(wl_k - wl0) > max_wing_nm:
                        break
                    nu_k = c_light / (wl_k * 1.0e-7)
                    dnu_abs = abs(nu_k - nu0)
                    sc = dnu_abs / F0
                    lx = math.log(sc) if sc > 1.0e-35 else -80.0
                    # Interpolate ln_prof along lx, jne, jt
                    if lx <= sh_ln_dnu_flat[x0_off]:
                        ix0 = 0
                        ix1 = 0
                        wx = 0.0
                    elif lx >= sh_ln_dnu_flat[x0_off + ndnu - 1]:
                        # Asymptotic Delta nu^-5/2 Holtsmark wing extrapolation
                        ix_last = ndnu - 1
                        row_base0 = ((ix_last * nne + jne) * nt + jt) + p0_off
                        row_base1 = ((ix_last * nne + (jne + 1)) * nt + jt) + p0_off
                        lnp_edge = (
                            (1.0 - wne) * ((1.0 - wt) * sh_ln_prof_flat[row_base0] + wt * sh_ln_prof_flat[row_base0 + 1])
                            + wne * ((1.0 - wt) * sh_ln_prof_flat[row_base1] + wt * sh_ln_prof_flat[row_base1 + 1])
                        )
                        lnp = lnp_edge - dln_f0_hi - 2.5 * (lx - sh_ln_dnu_flat[x0_off + ix_last])
                        dIdnu = math.exp(lnp) if lnp > -700.0 else 0.0
                        val = amp * dIdnu
                        v_abs = abs(nu_k - nu0)
                        if gam_self > 0.0:
                            v_eff = v_abs / dnu_eff
                            h_ex = _voigt_humlicek(a_eff, v_eff) - (math.exp(-v_eff * v_eff) if v_eff < 26.0 else 0.0)
                            val += coeff_eff * h_ex
                            if val < 0.0:
                                val = 0.0
                        if w_sh < 1.0:
                            v_dop = v_abs / dnu_D
                            val = w_sh * val + (1.0 - w_sh) * (coeff_voigt * _voigt_humlicek(a_self, v_dop))
                        row[k] += val
                        if step_cnt >= 4 and val < 0.05 * cut_row_h[k]:
                            break
                        k += direction
                        step_cnt += 1
                        continue
                    else:
                        jx0 = 0
                        jh = ndnu - 1
                        while jh - jx0 > 1:
                            jm = (jx0 + jh) // 2
                            if sh_ln_dnu_flat[x0_off + jm] <= lx:
                                jx0 = jm
                            else:
                                jh = jm
                        ix0 = jx0
                        ix1 = ix0 + 1
                        wx = (lx - sh_ln_dnu_flat[x0_off + ix0]) / max(sh_ln_dnu_flat[x0_off + ix1] - sh_ln_dnu_flat[x0_off + ix0], 1.0e-12)

                    r000 = p0_off + ((ix0 * nne + jne) * nt + jt)
                    r010 = p0_off + ((ix0 * nne + jne + 1) * nt + jt)
                    r100 = p0_off + ((ix1 * nne + jne) * nt + jt)
                    r110 = p0_off + ((ix1 * nne + jne + 1) * nt + jt)
                    lnp0 = (1.0 - wne) * ((1.0 - wt) * sh_ln_prof_flat[r000] + wt * sh_ln_prof_flat[r000 + 1]) + wne * ((1.0 - wt) * sh_ln_prof_flat[r010] + wt * sh_ln_prof_flat[r010 + 1])
                    lnp1 = (1.0 - wne) * ((1.0 - wt) * sh_ln_prof_flat[r100] + wt * sh_ln_prof_flat[r100 + 1]) + wne * ((1.0 - wt) * sh_ln_prof_flat[r110] + wt * sh_ln_prof_flat[r110 + 1])
                    lnp = (1.0 - wx) * lnp0 + wx * lnp1 - dln_f0_hi
                    if use_dop and dnu_abs < 8.0 * dnu_D:
                        w_core = math.exp(-((dnu_abs / (4.0 * dnu_D)) ** 2))
                        if w_core > 1.0e-4:
                            d000 = p0_off + ((ix0 * nne + jne) * nt + jt_d)
                            d010 = p0_off + ((ix0 * nne + jne + 1) * nt + jt_d)
                            d100 = p0_off + ((ix1 * nne + jne) * nt + jt_d)
                            d110 = p0_off + ((ix1 * nne + jne + 1) * nt + jt_d)
                            lnd0 = (1.0 - wne) * ((1.0 - wt_d) * sh_ln_prof_flat[d000] + wt_d * sh_ln_prof_flat[d000 + 1]) + wne * ((1.0 - wt_d) * sh_ln_prof_flat[d010] + wt_d * sh_ln_prof_flat[d010 + 1])
                            lnd1 = (1.0 - wne) * ((1.0 - wt_d) * sh_ln_prof_flat[d100] + wt_d * sh_ln_prof_flat[d100 + 1]) + wne * ((1.0 - wt_d) * sh_ln_prof_flat[d110] + wt_d * sh_ln_prof_flat[d110 + 1])
                            lnp_dop = (1.0 - wx) * lnd0 + wx * lnd1 - dln_f0_hi
                            lnp = w_core * lnp_dop + (1.0 - w_core) * lnp
                    lnp_floor = ln_floor0 - (dnu_abs / dnu_D) ** 2
                    if lnp_floor > lnp:
                        lnp = lnp_floor
                    dIdnu = math.exp(lnp) if lnp > -700.0 else 0.0
                    val = amp * dIdnu
                    v_abs = abs(nu_k - nu0)
                    if gam_self > 0.0:
                        v_eff = v_abs / dnu_eff
                        h_ex = _voigt_humlicek(a_eff, v_eff) - (math.exp(-v_eff * v_eff) if v_eff < 26.0 else 0.0)
                        val += coeff_eff * h_ex
                        if val < 0.0:
                            val = 0.0
                    if w_sh < 1.0:
                        v_dop = v_abs / dnu_D
                        val = w_sh * val + (1.0 - w_sh) * (coeff_voigt * _voigt_humlicek(a_self, v_dop))
                    row[k] += val
                    if step_cnt >= 4 and val < 0.05 * cut_row_h[k]:
                        break
                    k += direction
                    step_cnt += 1

        # 2) Brackett (n=4), Pfund (n=5), Humphreys (n=6): Goldwire gf + Griem (1960, 1967) + HM88
        ne_safe = ne if ne > 1.0e8 else 1.0e8
        ne_1_6 = ne_safe ** (1.0 / 6.0)
        F0_br = 1.25e-9 * (ne_safe ** (2.0 / 3.0))
        P_shield = ne_1_6 * 0.08989 / math.sqrt(T)
        gcon1 = 0.2 + 0.09 * math.sqrt(T / 10000.0) / (1.0 + ne_safe / 1.0e13)
        gcon2 = 0.2 / (1.0 + ne_safe / 1.0e15)

        for n_lo_g in (4, 5, 6):
            nf_lo = float(n_lo_g)
            g_lo = 2.0 * nf_lo * nf_lo
            E_lo_g = ryd_ev * (1.0 - 1.0 / (nf_lo * nf_lo))
            ginf = 0.2027 / (nf_lo ** 0.71)
            gca = 0.124 / nf_lo
            fkn = 1.9603 * nf_lo
            wtc = 0.45 - 2.4 / (nf_lo ** 3) * (nf_lo - 1.0)
            for m_up in range(n_lo_g + 1, 31):
                if sh_covered[n_lo_g, m_up] != 0:
                    continue
                w_u = w_occ[m_up]
                if w_u < 1.0e-12:
                    continue
                E_up = ryd_ev * (1.0 - 1.0 / float(m_up * m_up))
                dE = E_up - E_lo_g
                occ = w_u * (math.exp(-min(beta_ev * E_lo_g, 500.0)) - math.exp(-min(beta_ev * E_up, 500.0)))
                if occ <= 1.0e-35:
                    continue
                wl0 = 1239.841984 / dE  # nm
                if wl0 < wl_grid_nm[0] * 0.8 or wl0 > wl_grid_nm[nLam - 1] * 1.2:
                    continue

                # Goldwire / HLINOP oscillator strength (general n_lo)
                mf = float(m_up)
                fk = fkn * ((mf / ((mf - nf_lo) * (mf + nf_lo))) ** 3)
                xmn12 = (mf - nf_lo) ** 1.2
                wt_f = (xmn12 - 1.0) / (xmn12 + wtc)
                f_nm = fk * (1.0 - wt_f * ginf - (0.222 + gca / mf) * (1.0 - wt_f))
                gf_nm = g_lo * f_nm

                nu0 = c_light / (wl0 * 1.0e-7)
                dnu_D = nu0 * v_th_over_c
                amp = sigma_line_const * n_div_u * gf_nm * occ

                # Griem Knm constant
                if n_lo_g == 4 and m_up == 5:
                    knm = 0.582
                elif n_lo_g == 4 and m_up == 6:
                    knm = 0.866
                elif n_lo_g == 4 and m_up == 7:
                    knm = 1.020
                else:
                    knm = 5.5e-5 * (nf_lo ** 4) * (mf ** 4) / (mf * mf - nf_lo * nf_lo) / (1.0 + 0.13 / (mf - nf_lo))

                wty1 = 1.0 / (1.0 + ne_safe / (1.0e14 if m_up - n_lo_g <= 3 else 1.0e13))
                y1b = 2.0 / (1.0 + 0.012 / T * math.sqrt(ne_safe / T))
                wl0_A = wl0 * 10.0
                c1con = knm / wl0_A * ((mf * mf - nf_lo * nf_lo) ** 2) / (nf_lo * nf_lo * mf * mf)
                y1scal = 320.0 * (((T / 10000.0) ** 0.3) / ne_1_6) * wty1 + y1b * (1.0 - wty1)
                C1 = F0_br * 78940.0 / T * c1con * y1scal
                C2 = (F0_br * F0_br) / (5.96e-23 * ne_safe) * ((knm / wl0_A) ** 2)
                G1 = 6.77 * math.sqrt(max(C1, 1.0e-30))
                d_lam_to_dnu = (wl0_A * wl0_A * 1.0e-8) / c_light  # d(wl_A)/dnu
                width_b0 = G1 * max(0.0, 0.2114 + math.log(max(math.sqrt(C2) / max(C1, 1.0e-30), 1.0e-30))) * (1.0 - gcon1 - gcon2)
                T0_hs = _holtsmark_q(0.0, P_shield)
                b_h = 1.0 / max(PI * T0_hs, 1.0e-12)
                phi_stark0 = _holtsmark_q(width_b0, P_shield)
                dI_dnu_stark0 = (phi_stark0 / max(knm * F0_br, 1.0e-30)) * d_lam_to_dnu
                dI_dnu_dop0 = inv_sqrt_pi / dnu_D
                w_stk = 1.0 / max(PI * dI_dnu_stark0, 1.0e-30)
                a_stk = w_stk / dnu_D

                # Quadrature normalization so int phi_nu dnu == 1 across all Griem/Hooper IR lines
                dnu_stk_u = (F0_br * knm) / max(d_lam_to_dnu, 1.0e-30)
                scale_nu = max(dnu_D, max(w_stk, dnu_stk_u))
                dnu_0 = 0.05 * max(dnu_D, w_stk)
                dnu_lim = min(0.25 * nu0, 300.0 * scale_nu)
                u_step = math.log(1.0 + dnu_lim / max(dnu_0, 1.0e-30)) / 64.0
                norm_area = 0.0
                dnu_prev = 0.0
                f_b_prev = _griem_hooper_profile_dnu(
                    wl0, wl0, nu0, T, F0_br, knm, C1, C2, G1, width_b0,
                    gcon1, gcon2, P_shield, b_h, d_lam_to_dnu, dnu_D, w_stk, a_stk, dI_dnu_dop0, c_light,
                )
                f_r_prev = f_b_prev
                for m_q in range(1, 65):
                    dnu_cur = dnu_0 * (math.exp(m_q * u_step) - 1.0)
                    wl_b = c_light / (nu0 + dnu_cur) * 1.0e7
                    wl_r = c_light / (nu0 - dnu_cur) * 1.0e7
                    f_b_cur = _griem_hooper_profile_dnu(
                        wl_b, wl0, nu0, T, F0_br, knm, C1, C2, G1, width_b0,
                        gcon1, gcon2, P_shield, b_h, d_lam_to_dnu, dnu_D, w_stk, a_stk, dI_dnu_dop0, c_light,
                    )
                    f_r_cur = _griem_hooper_profile_dnu(
                        wl_r, wl0, nu0, T, F0_br, knm, C1, C2, G1, width_b0,
                        gcon1, gcon2, P_shield, b_h, d_lam_to_dnu, dnu_D, w_stk, a_stk, dI_dnu_dop0, c_light,
                    )
                    norm_area += 0.5 * ((f_b_prev + f_b_cur) + (f_r_prev + f_r_cur)) * (dnu_cur - dnu_prev)
                    dnu_prev = dnu_cur
                    f_b_prev = f_b_cur
                    f_r_prev = f_r_cur
                norm_area += (2.0 / 3.0) * dnu_lim * (f_b_prev + f_r_prev)
                amp_norm = amp / norm_area if norm_area > 1.0e-30 else amp

                lo_b = 0
                hi_b = nLam - 1
                while lo_b < hi_b:
                    mid = (lo_b + hi_b) // 2
                    if wl_grid_nm[mid] < wl0:
                        lo_b = mid + 1
                    else:
                        hi_b = mid
                k_c = lo_b

                base_w_nm = 60.0 if m_up <= n_lo_g + 4 else 25.0
                stark_w_nm = 60.0 * (F0_br * knm * 0.1)
                max_w_nm = max(base_w_nm, min(0.25 * wl0, stark_w_nm))
                for direction in (-1, 1):
                    k = k_c if direction == -1 else (k_c + 1)
                    step_cnt = 0
                    while 0 <= k < nLam:
                        wl_k = wl_grid_nm[k]
                        if abs(wl_k - wl0) > max_w_nm:
                            break
                        dI_dnu = _griem_hooper_profile_dnu(
                            wl_k, wl0, nu0, T, F0_br, knm, C1, C2, G1, width_b0,
                            gcon1, gcon2, P_shield, b_h, d_lam_to_dnu, dnu_D, w_stk, a_stk, dI_dnu_dop0, c_light,
                        )
                        val = amp_norm * dI_dnu
                        row[k] += val
                        if step_cnt >= 4 and val < 0.05 * cut_row_h[k]:
                            break
                        k += direction
                        step_cnt += 1

        for k in range(nLam):
            kappa_h[iT, iP, k] = np.float32(row[k])
    return kappa_h


@njit(inline="always", cache=True)
def _abo_gamma_hi(
    T: float,
    sigma_a02: float,
    alpha_abo: float,
    mass_alk_amu: float,
    n_h1: float,
) -> float:
    """Barklem, Anstee & O'Mara (1998) angular FWHM [rad/s] for alkali-H I collisions."""
    if n_h1 <= 0.0:
        return 0.0
    m_red = (1.00794 * mass_alk_amu / (1.00794 + mass_alk_amu)) * M_U
    v_bar = math.sqrt(8.0 * K_BOLTZ * T / (PI * m_red))
    v0 = 1.0e6
    sig_cm2 = sigma_a02 * _A0_BOHR * _A0_BOHR
    g_fac = math.gamma(2.0 - 0.5 * alpha_abo)
    fac_4pi = (4.0 / PI) ** (0.5 * alpha_abo)
    return 2.0 * fac_4pi * g_fac * v0 * sig_cm2 * ((v_bar / v0) ** (1.0 - alpha_abo)) * n_h1


@njit(inline="always", cache=True)
def _bilinear_ln_xsec(
    ln_xsec_sub: np.ndarray,
    logP_grid: np.ndarray,
    T_grid: np.ndarray,
    logP_val: float,
    T_val: float,
    k_sub: int,
) -> float:
    """Bilinear lookup of ln(sigma [cm^2/atom]) in (log10 P_eff, T_clamped) at local index k_sub."""
    nP = len(logP_grid)
    nT = len(T_grid)
    if nP == 1:
        ip0 = 0
        ip1 = 0
        wp = 0.0
    elif logP_val <= logP_grid[0]:
        ip0 = 0
        ip1 = 0
        wp = 0.0
    elif logP_val >= logP_grid[nP - 1]:
        ip0 = nP - 1
        ip1 = nP - 1
        wp = 0.0
    else:
        lo_p = 0
        hi_p = nP - 1
        while hi_p - lo_p > 1:
            mid = (lo_p + hi_p) // 2
            if logP_grid[mid] <= logP_val:
                lo_p = mid
            else:
                hi_p = mid
        ip0 = lo_p
        ip1 = lo_p + 1
        wp = (logP_val - logP_grid[ip0]) / max(logP_grid[ip1] - logP_grid[ip0], 1.0e-12)

    if nT == 1:
        it0 = 0
        it1 = 0
        wt = 0.0
    elif T_val <= T_grid[0]:
        it0 = 0
        it1 = 0
        wt = 0.0
    elif T_val >= T_grid[nT - 1]:
        it0 = nT - 1
        it1 = nT - 1
        wt = 0.0
    else:
        lo_t = 0
        hi_t = nT - 1
        while hi_t - lo_t > 1:
            mid = (lo_t + hi_t) // 2
            if T_grid[mid] <= T_val:
                lo_t = mid
            else:
                hi_t = mid
        it0 = lo_t
        it1 = lo_t + 1
        wt = (T_val - T_grid[it0]) / max(T_grid[it1] - T_grid[it0], 1.0e-12)

    if ip0 == ip1:
        if it0 == it1:
            return float(ln_xsec_sub[ip0, it0, k_sub])
        return (1.0 - wt) * float(ln_xsec_sub[ip0, it0, k_sub]) + wt * float(ln_xsec_sub[ip0, it1, k_sub])
    v0 = (1.0 - wt) * float(ln_xsec_sub[ip0, it0, k_sub]) + wt * float(ln_xsec_sub[ip0, it1, k_sub])
    v1 = (1.0 - wt) * float(ln_xsec_sub[ip1, it0, k_sub]) + wt * float(ln_xsec_sub[ip1, it1, k_sub])
    return (1.0 - wp) * v0 + wp * v1


def _resample_allard_to_wl(
    wl_arr: np.ndarray,
    alk_wl: np.ndarray,
    alk_ln_xsec: np.ndarray,
) -> Tuple[int, int, np.ndarray]:
    """Slice wl_arr overlapping alk_wl and linearly interpolate ln_xsec onto wl_arr[k_lo:k_hi]."""
    k_lo = int(np.searchsorted(wl_arr, float(alk_wl[0]), side="left"))
    k_hi = int(np.searchsorted(wl_arr, float(alk_wl[-1]), side="right"))
    if k_hi <= k_lo:
        return 0, 0, np.empty((1, 1, 1), dtype=np.float32)

    wl_sub = wl_arr[k_lo:k_hi]
    idx_hi = np.clip(np.searchsorted(alk_wl, wl_sub), 1, len(alk_wl) - 1)
    idx_lo = idx_hi - 1
    w = ((wl_sub - alk_wl[idx_lo]) / np.maximum(alk_wl[idx_hi] - alk_wl[idx_lo], 1.0e-12)).astype(np.float32)
    sub_ln = (1.0 - w)[None, None, :] * alk_ln_xsec[:, :, idx_lo] + w[None, None, :] * alk_ln_xsec[:, :, idx_hi]
    return k_lo, k_hi, np.ascontiguousarray(sub_ln, dtype=np.float32)


@njit(parallel=True, cache=True)
def _compute_alkali_resonance_grid_numba(
    wl_grid_nm: np.ndarray,
    T_grid: np.ndarray,
    n_atom_grid: np.ndarray,
    n_e_grid: np.ndarray,
    n_h2_grid: np.ndarray,
    u_part_grid: np.ndarray,
    vmicro_cms: float,
    u_na_tmax: float,
    u_k_tmax: float,
    na_logP: np.ndarray,
    na_T: np.ndarray,
    na_k_lo: int,
    na_k_hi: int,
    na_ln_sub: np.ndarray,
    k_logP: np.ndarray,
    k_T: np.ndarray,
    k_k_lo: int,
    k_k_hi: int,
    k_ln_sub: np.ndarray,
) -> np.ndarray:
    """Evaluate unified Allard (2016, 2019) + Barklem ABO + radiative/Stark alkali D1/D2 wings [cm^-1]."""
    nT = len(T_grid)
    nP = n_e_grid.shape[1]
    nLam = len(wl_grid_nm)
    kappa_alk = np.zeros((nT, nP, nLam), dtype=np.float32)

    prefac_const = math.sqrt(PI) * (E_CHARGE * E_CHARGE) / (M_ELECTRON * C_LIGHT)
    c_light = C_LIGHT
    c2 = C2_CM_K
    k_boltz = K_BOLTZ
    inv_4pi = 1.0 / (4.0 * PI)
    vm2 = vmicro_cms * vmicro_cms
    m_na = 22.98977 * M_U
    m_k = 38.96371 * M_U

    has_na_tbl = na_k_hi > na_k_lo
    has_k_tbl = k_k_hi > k_k_lo
    na_lp_min = na_logP[0]
    na_p_min = 10.0 ** na_lp_min
    na_T_max = na_T[len(na_T) - 1]
    k_lp_min = k_logP[0]
    k_p_min = 10.0 ** k_lp_min
    k_T_max = k_T[len(k_T) - 1]

    nTP = nT * nP
    for itp in prange(nTP):
        iT = itp // nP
        iP = itp % nP
        row_alk = np.zeros(nLam, dtype=np.float64)
        T = T_grid[iT]
        invT = c2 / T
        ne = n_e_grid[iT, iP]
        n_h1 = n_atom_grid[iT, iP, 1, 0]
        n_he1 = n_atom_grid[iT, iP, 2, 0]
        n_h2 = n_h2_grid[iT, iP]

        # Effective Allard perturber pressure (0.85 H2 + 0.15 He reference mixture scaled to He = 0.5*H2)
        n_pert_eff = (n_h2 + 0.5 * n_he1) / 0.925
        n_pert_he_eq = (0.5 * n_he1) / 0.925
        f_h2_mix = min(1.0, (n_h2 / max(n_h2 + n_he1, 1.0e-30)) / 0.15)
        t_stark = (T * 1.0e-4) ** (1.0 / 6.0)
        P_eff = n_pert_eff * k_boltz * T
        logP_eff = math.log10(P_eff) if P_eff > 1.0e-30 else -30.0
        if P_eff <= 0.0:
            w_hiP = 0.0
        elif logP_eff <= 5.7:
            w_hiP = 0.0
        elif logP_eff >= 6.5:
            w_hiP = 1.0
        else:
            w_hiP = 0.5 * (1.0 - math.cos(PI * (logP_eff - 5.7) / 0.8))

        # Evaluate Na I (Z=11) then K I (Z=19)
        for sp_idx in range(2):
            if sp_idx == 0:
                z = 11
                n_sp = n_atom_grid[iT, iP, z, 0]
                if n_sp <= 0.0:
                    continue
                u_sp = max(u_part_grid[iT, z, 0], 1.0)
                u_tmax = max(u_na_tmax, 1.0)
                v_th_over_c = math.sqrt(2.0 * k_boltz * T / m_na + vm2) / c_light
                wl_d2 = 589.1583
                gf_d2 = 1.2810
                grad_d2 = 6.15e7
                wl_d1 = 589.7558
                gf_d1 = 0.6398
                grad_d1 = 6.14e7
                gam_stark = 2.0e-6
                gam_hi_d2 = _abo_gamma_hi(T, 407.0, 0.273, 22.98977, n_h1)
                gam_hi_d1 = gam_hi_d2
                t_2000 = (T / 2000.0) ** 0.30
                gam_h2he = 1.19e-8 * t_2000 * n_pert_eff
                gam_he_fallback = 1.19e-8 * t_2000 * n_pert_he_eq
                dl1 = 0.30
                dl2 = 1.00
                has_tbl = has_na_tbl
                k_lo_t = na_k_lo
                k_hi_t = na_k_hi
                lp_min = na_lp_min
                p_min = na_p_min
                t_max = na_T_max
            else:
                z = 19
                n_sp = n_atom_grid[iT, iP, z, 0]
                if n_sp <= 0.0:
                    continue
                u_sp = max(u_part_grid[iT, z, 0], 1.0)
                u_tmax = max(u_k_tmax, 1.0)
                v_th_over_c = math.sqrt(2.0 * k_boltz * T / m_k + vm2) / c_light
                wl_d2 = 766.7009
                gf_d2 = 1.3394
                grad_d2 = 3.80e7
                wl_d1 = 770.1083
                gf_d1 = 0.6668
                grad_d1 = 3.75e7
                gam_stark = 4.0e-6
                gam_hi_d2 = _abo_gamma_hi(T, 487.0, 0.232, 38.96371, n_h1)
                gam_hi_d1 = _abo_gamma_hi(T, 485.0, 0.232, 38.96371, n_h1)
                t_2000 = (T / 2000.0) ** 0.30
                gam_h2he = 1.84e-8 * t_2000 * n_pert_eff
                gam_he_fallback = 1.84e-8 * t_2000 * n_pert_he_eq
                dl1 = 0.40
                dl2 = 1.20
                has_tbl = has_k_tbl
                k_lo_t = k_k_lo
                k_hi_t = k_k_hi
                lp_min = k_lp_min
                p_min = k_p_min
                t_max = k_T_max

            nu_d2 = c_light / (wl_d2 * 1.0e-7)
            nu_d1 = c_light / (wl_d1 * 1.0e-7)
            dnu_D_d2 = nu_d2 * v_th_over_c
            dnu_D_d1 = nu_d1 * v_th_over_c
            stim_d2 = 1.0 - math.exp(-min((1.0e7 / wl_d2) * invT, 500.0))
            stim_d1 = 1.0 - math.exp(-min((1.0e7 / wl_d1) * invT, 500.0))
            coeff_d2 = prefac_const * (1.0 / u_sp) * gf_d2 * stim_d2 / dnu_D_d2
            coeff_d1 = prefac_const * (1.0 / u_sp) * gf_d1 * stim_d1 / dnu_D_d1

            gam_non_d2 = grad_d2 + gam_stark * ne * t_stark + gam_hi_d2 + (1.0 - f_h2_mix) * gam_he_fallback
            gam_non_d1 = grad_d1 + gam_stark * ne * t_stark + gam_hi_d1 + (1.0 - f_h2_mix) * gam_he_fallback
            a_non_d2 = gam_non_d2 * inv_4pi / dnu_D_d2
            a_non_d1 = gam_non_d1 * inv_4pi / dnu_D_d1
            a_full_d2 = (grad_d2 + gam_stark * ne * t_stark + gam_hi_d2 + gam_h2he) * inv_4pi / dnu_D_d2
            a_full_d1 = (grad_d1 + gam_stark * ne * t_stark + gam_hi_d1 + gam_h2he) * inv_4pi / dnu_D_d1

            k_start = k_lo_t if has_tbl else 0
            k_end = k_hi_t if has_tbl else nLam
            for k in range(k_start, k_end):
                wl_k = wl_grid_nm[k]
                dl_min = abs(wl_k - wl_d2)
                dl1_cur = abs(wl_k - wl_d1)
                if dl1_cur < dl_min:
                    dl_min = dl1_cur

                if (not has_tbl or P_eff <= 0.0) and dl_min > 60.0:
                    continue

                dl1_eff = dl1 * (1.0 - 0.5 * w_hiP)
                dl2_eff = dl2 * (1.0 - 0.5 * w_hiP)
                if dl_min <= dl1_eff:
                    s_wing = 0.0
                elif dl_min >= dl2_eff:
                    s_wing = 1.0
                else:
                    s_wing = 0.5 * (1.0 - math.cos(PI * (dl_min - dl1_eff) / (dl2_eff - dl1_eff)))

                sig_allard = 0.0
                if has_tbl and P_eff > 0.0 and s_wing > 0.0:
                    T_q = T if T <= t_max else t_max
                    P_tbl = n_pert_eff * k_boltz * T_q
                    lp_tbl = math.log10(P_tbl) if P_tbl > 1.0e-30 else -30.0
                    lp_q = lp_tbl if lp_tbl >= lp_min else lp_min
                    if sp_idx == 0:
                        ln_s = _bilinear_ln_xsec(na_ln_sub, na_logP, na_T, lp_q, T_q, k - k_lo_t)
                    else:
                        ln_s = _bilinear_ln_xsec(k_ln_sub, k_logP, k_T, lp_q, T_q, k - k_lo_t)
                    sig_allard = math.exp(ln_s)
                    if P_tbl < p_min:
                        sig_allard *= P_tbl / p_min
                    if T > t_max:
                        stim_T = 1.0 - math.exp(-min((1.0e7 / wl_k) * invT, 500.0))
                        stim_Tm = 1.0 - math.exp(-min((1.0e7 / wl_k) * (c2 / t_max), 500.0))
                        sig_allard *= (u_tmax / u_sp) * (stim_T / max(stim_Tm, 1.0e-30))
                    sig_allard *= f_h2_mix

                sig_v_full = 0.0
                sig_v_non = 0.0
                if dl_min <= 60.0:
                    nu_k = c_light / (wl_k * 1.0e-7)
                    v_d2 = (nu_d2 - nu_k) / dnu_D_d2
                    v_d1 = (nu_d1 - nu_k) / dnu_D_d1
                    if s_wing < 1.0:
                        sig_v_full = (
                            coeff_d2 * _voigt_humlicek(a_full_d2, v_d2)
                            + coeff_d1 * _voigt_humlicek(a_full_d1, v_d1)
                        )
                    if s_wing > 0.0:
                        w_non = 1.0 if dl_min <= 50.0 else 0.5 * (1.0 + math.cos(PI * (dl_min - 50.0) / 10.0))
                        sig_v_non = w_non * (
                            coeff_d2 * _voigt_humlicek(a_non_d2, v_d2)
                            + coeff_d1 * _voigt_humlicek(a_non_d1, v_d1)
                        )

                sig_tot = (1.0 - s_wing) * sig_v_full + s_wing * (sig_allard + sig_v_non)
                row_alk[k] += n_sp * sig_tot

        for k in range(nLam):
            kappa_alk[iT, iP, k] = np.float32(row_alk[k])

    return kappa_alk


_ATOMIC_OS_CACHE_TAG = "v20_hcore_invT76_50k_logP51m7_shv5f0norm_shvmic_abo2_grnorm_tb09br_hooper_ag66_alkalihe_cowtm05_cutrel1e-4"
# Atomic/H line cut-off as a fraction of the local continuum absorption kappa_c(lambda) of each (T, P) cell
LINE_CUTOFF_REL_CONT = 1.0e-4


_CELL_META_NAME = "meta.json"


def _touch_cell_meta(cell_dir: str, meta: Optional[dict]) -> None:
    """Write ``meta.json`` (cache tag, parser version) into a cell folder if missing; refresh its mtime as last use."""
    path = os.path.join(cell_dir, _CELL_META_NAME)
    try:
        if os.path.exists(path):
            os.utime(path, None)
            return
        if not meta:
            return
        payload = dict(meta)
        payload["created"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        tmp = f"{path}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=1)
        os.replace(tmp, path)
    except OSError:
        pass


def _read_cell_meta(cell_dir: str) -> Optional[dict]:
    try:
        with open(os.path.join(cell_dir, _CELL_META_NAME), "r", encoding="utf-8") as fh:
            meta = json.load(fh)
        return meta if isinstance(meta, dict) else None
    except (OSError, ValueError):
        return None


def _dir_size_bytes(path: str) -> int:
    total = 0
    try:
        with os.scandir(path) as it:
            for ent in it:
                try:
                    if ent.is_file(follow_symlinks=False):
                        total += int(ent.stat(follow_symlinks=False).st_size)
                except OSError:
                    pass
    except OSError:
        pass
    return total


def _cell_dir_last_used(path: str) -> float:
    """Last use of a cell folder: its ``meta.json`` mtime (refreshed on every open), else the folder mtime."""
    for p in (os.path.join(path, _CELL_META_NAME), path):
        try:
            return float(os.path.getmtime(p))
        except OSError:
            continue
    return 0.0


def _prune_atomic_lru(files: List[str], dirs: List[str], max_bytes: Optional[int], keep: set) -> Tuple[int, int]:
    """Evict least-recently-used ``.npz`` tables and cell folders together until their total size <= ``max_bytes``."""
    if max_bytes is None or max_bytes <= 0 or (not files and not dirs):
        return 0, 0
    entries = []
    total = 0
    for fp in files:
        try:
            st = os.stat(fp)
        except OSError:
            continue
        entries.append((float(st.st_mtime), int(st.st_size), fp, False))
        total += int(st.st_size)
    for d in dirs:
        sz = _dir_size_bytes(d)
        entries.append((_cell_dir_last_used(d), sz, d, True))
        total += sz
    if total <= max_bytes:
        return 0, 0
    entries.sort(key=lambda item: item[0])
    removed = 0
    freed = 0
    for _, sz, path, is_dir in entries:
        if total <= max_bytes:
            break
        if path in keep:
            continue
        try:
            if is_dir:
                shutil.rmtree(path)
            else:
                os.remove(path)
        except OSError:
            if is_dir and not os.path.exists(path):
                pass
            else:
                continue
        total -= sz
        removed += 1
        freed += sz
    return removed, freed


def _prune_stale_atomic_caches(
    cache_dir: str,
    keep_shape: Optional[Tuple[int, int]] = None,
    keep_tag: Optional[str] = _ATOMIC_OS_CACHE_TAG,
    keep_pv: int = _GFALL_PARSER_VER,
    stale_tmp_age_s: float = 3600.0,
    max_bytes: Optional[int] = None,
    keep_paths: Optional[set] = None,
) -> Tuple[int, int]:
    """Remove obsolete atomic OS caches (``.npz`` tables and on-demand cell folders), stale temp files, and LRU excess.

    A cell folder is obsolete when its ``meta.json`` records another cache tag or parser version; folders without
    metadata (made before it existed) are kept but count toward the ``SPHERA_MAX_ATOMIC_CACHE_GB`` budget.
    """
    del keep_shape  # Valid custom (T, P) grids sharing current cache_tag and parser_ver are preserved.
    if not cache_dir or not os.path.isdir(cache_dir):
        return 0, 0
    keep = {os.path.abspath(p) for p in keep_paths} if keep_paths else set()
    removed = 0
    freed = 0
    valid_paths: List[str] = []
    valid_dirs: List[str] = []
    for fn in os.listdir(cache_dir):
        fp = os.path.join(cache_dir, fn)
        ap = os.path.abspath(fp)
        if fn.startswith("atomic_os_cells_") and os.path.isdir(fp):
            for sub in os.listdir(fp):  # leftovers of interrupted cell / metadata writes
                if ".tmp" in sub:
                    sp = os.path.join(fp, sub)
                    if is_stale_tmp_file(sp, stale_tmp_age_s):
                        try:
                            sz = int(os.path.getsize(sp))
                            os.remove(sp)
                            removed += 1
                            freed += sz
                        except OSError:
                            pass
            if ap in keep:
                valid_dirs.append(ap)
                continue
            meta = _read_cell_meta(fp)
            stale = False
            if meta is not None:
                tag = str(meta.get("cache_tag", ""))
                try:
                    pv = int(meta.get("parser_ver", 0))
                except (TypeError, ValueError):
                    pv = 0
                stale = (not tag) or bool(keep_tag and tag != keep_tag) or bool(pv and pv != keep_pv)
            if stale:
                sz = _dir_size_bytes(fp)
                shutil.rmtree(fp, ignore_errors=True)
                if not os.path.exists(fp):
                    removed += 1
                    freed += sz
            else:
                valid_dirs.append(ap)
            continue
        if not os.path.isfile(fp) or not fn.startswith("atomic_os_cache_"):
            continue
        if fn.endswith(".tmp.npz"):
            remove = is_stale_tmp_file(fp, stale_tmp_age_s)
        elif fn.endswith(".npz"):
            if ap in keep:
                valid_paths.append(ap)
                continue
            remove = False
            try:
                sh = read_npz_member_shape(fp, "ln_kappa_grid.npy")
                with np.load(fp) as npz:
                    n_t = int(npz["T_grid"].shape[0]) if "T_grid" in npz.files else -1
                    n_p = int(npz["logP_grid"].shape[0]) if "logP_grid" in npz.files else -1
                    tag = str(npz["cache_tag"].item()) if "cache_tag" in npz.files else ""
                    pv = int(npz["parser_ver"]) if "parser_ver" in npz.files else 0
                if sh is None or len(sh) != 3 or sh[0] != n_t or sh[1] != n_p or sh[2] <= 0:
                    remove = True
                elif not tag or (keep_tag and tag != keep_tag):
                    remove = True
                elif pv and pv != keep_pv:
                    remove = True
                else:
                    valid_paths.append(ap)
            except Exception:
                remove = True
        else:
            continue
        if remove:
            try:
                sz = int(os.path.getsize(fp))
                os.remove(fp)
                removed += 1
                freed += sz
            except OSError:
                pass
    budget = _env_max_cache_bytes("SPHERA_MAX_ATOMIC_CACHE_GB") if max_bytes is None else max_bytes
    lru_rem, lru_freed = _prune_atomic_lru(valid_paths, valid_dirs, budget, keep)
    return removed + lru_rem, freed + lru_freed


def _continuum_absorption_cells(ctx: dict, T_sub: np.ndarray, P_sub: np.ndarray, sts) -> np.ndarray:
    """Continuum absorption kappa_c [cm^-1], shape (n_cells, nLam), on the full grid for the given (T, P_gas) cells."""
    from .cpu_kernels import LayerGridIndexCache, opacity_all_layers_cpu_numba, pack_layer_params
    from .modern_physics_data import get_continuum_grid_table

    wl_arr = ctx["wl_arr"]
    cont = ctx.get("cont_kernel_args")
    if cont is None:  # loaded only when cells are actually computed (shared with the opacity engines' cache)
        lT_c, tbl_c = get_continuum_grid_table(wl_arr)
        cont = (
            LayerGridIndexCache(None, [], {}, lT_c),
            np.ascontiguousarray(tbl_c, dtype=np.float32),
            np.zeros((1, 1, 1), dtype=np.float32),
            np.zeros(1, dtype=np.float32),
            np.zeros(1, dtype=np.int64),
            np.ones(1, dtype=np.int32),
        )
        ctx["cont_kernel_args"] = cont
    idx_cache, tbl_c, no_atom, no_mol_flat, no_mol_off, no_mol_nT = cont
    p_layer, atom_idx, cont_w, cont_act, mol_idx, mol_w = pack_layer_params(T_sub, P_sub, list(sts), idx_cache)
    kap_c, _ = opacity_all_layers_cpu_numba(
        1, wl_arr, p_layer, atom_idx, tbl_c, cont_w, cont_act, False, no_atom, 0,
        no_mol_flat, no_mol_off, no_mol_nT, mol_idx, mol_w, len(wl_arr),
    )
    return kap_c


def _compute_atomic_cells(ctx: dict, T_grid: np.ndarray, nP: int, keys: np.ndarray) -> np.ndarray:
    """Return ln(kappa_atom) float32 rows, shape (len(keys), nLam), for cells ``key = iT * nP + iP``.

    Every (T, P) cell of the line kernels is independent (one ``prange`` iteration with its own row), so the
    cells are passed as a (n_cells, 1) grid: each sees exactly the same scalar inputs and arithmetic as in a
    full (nT, nP) build, and the result is identical whichever cells are computed together.
    """
    from .eos_chemistry import compute_atomic_partition_functions

    keys = np.asarray(keys, dtype=np.int64)
    n = len(keys)
    iTs = keys // nP
    T_sub = np.ascontiguousarray(T_grid[iTs], dtype=np.float64)
    P_sub = np.ascontiguousarray(ctx["P_full"][keys], dtype=np.float64)
    eos = ctx["eos"]
    if hasattr(eos, "solve_batch"):
        sts = eos.solve_batch(T_sub, P_sub, with_thermo=False)
    else:
        sts = [eos.solve(float(T_sub[m]), float(P_sub[m]), with_thermo=False) for m in range(n)]

    n_atom_grid = np.zeros((n, 1, 93, 3), dtype=np.float64)
    n_e_grid = np.zeros((n, 1), dtype=np.float64)
    n_6_grid = np.zeros((n, 1), dtype=np.float64)
    n_h2_grid = np.zeros((n, 1), dtype=np.float64)
    # Line cut-off: a fixed fraction of the local continuum ABSORPTION kappa_c(lambda) of each cell (lines and wing
    # points below it are dropped). Replaces the old absolute 1e-6 cm^2/g, which exceeded the continuum by up to
    # ~30x in the cool, tenuous top layers of giants. kappa_c comes from the parallel Numba continuum kernel (the
    # same physics as continuum.compute_continuum_opacity), evaluated independently for every cell.
    cutoff_grid = np.maximum(LINE_CUTOFF_REL_CONT * _continuum_absorption_cells(ctx, T_sub, P_sub, sts), 1.0e-35)[:, None, :]
    u_part_grid = np.ones((n, 93, 3), dtype=np.float64)
    u_cache = ctx["u_part_cache"]
    for m in range(n):
        iT = int(iTs[m])
        T = T_grid[iT]
        U = u_cache.get(iT)
        if U is None:
            U = compute_atomic_partition_functions(float(T))
            u_cache[iT] = U
        u_part_grid[m, :, 0] = U[0]
        u_part_grid[m, :, 1] = U[1]
        u_part_grid[m, :, 2] = U[2]
        st = sts[m]
        n_atom_grid[m, 0] = st.n_atom[:, :3]
        n_e_grid[m, 0] = st.n_e
        n_6_grid[m, 0] = st.P_6 / (1.380649e-16 * T)
        n_h2_grid[m, 0] = st.n_mol.get("H2", 0.0)

    wl_arr = ctx["wl_arr"]
    vmicro_kms = ctx["vmicro_kms"]
    (line_wl, line_gf, line_z, line_ion, line_elow, line_grad,
     line_gstark, line_stark_texp, line_gvdw, line_vdw_texp) = ctx["lines"]
    kappa_heavy = _compute_atomic_grid_numba(
        wl_arr,
        line_wl,
        line_gf,
        line_z,
        line_ion,
        line_elow,
        line_grad,
        line_gstark,
        line_stark_texp,
        line_gvdw,
        line_vdw_texp,
        ctx["atomic_weights"],
        T_sub,
        n_atom_grid,
        n_e_grid,
        n_6_grid,
        cutoff_grid,
        u_part_grid,
        vmicro_kms * 1.0e5,
    )
    sh = ctx["sh"]
    kappa_h = _compute_hydrogen_grid_numba(
        wl_arr,
        T_sub,
        np.ascontiguousarray(n_atom_grid[:, :, 1, 0], dtype=np.float64),
        np.ascontiguousarray(n_atom_grid[:, :, 2, 0], dtype=np.float64),
        n_e_grid,
        np.ascontiguousarray(u_part_grid[:, 1, 0], dtype=np.float64),
        cutoff_grid,
        vmicro_kms * 1.0e5,
        sh["n_lo"],
        sh["n_up"],
        sh["log_gf"],
        sh["temps_off"],
        sh["temps_len"],
        sh["nes_off"],
        sh["nes_len"],
        sh["dnu_off"],
        sh["dnu_len"],
        sh["lam_off"],
        sh["prof_off"],
        sh["temps_flat"],
        sh["ln_nes_flat"],
        sh["ln_dnu_flat"],
        sh["lam_nm_flat"],
        sh["ln_prof_flat"],
    )
    for m in range(n):
        kappa_heavy[m] = (kappa_heavy[m].astype(np.float64) + kappa_h[m]).astype(np.float32)
    del kappa_h

    (u_na_tmax, u_k_tmax, na_logP, na_T, na_k_lo, na_k_hi, na_ln_sub,
     k_logP, k_T, k_k_lo, k_k_hi, k_ln_sub) = ctx["alk"]
    kappa_alkali = _compute_alkali_resonance_grid_numba(
        wl_arr,
        T_sub,
        n_atom_grid,
        n_e_grid,
        n_h2_grid,
        u_part_grid,
        vmicro_kms * 1.0e5,
        u_na_tmax,
        u_k_tmax,
        na_logP,
        na_T,
        na_k_lo,
        na_k_hi,
        na_ln_sub,
        k_logP,
        k_T,
        k_k_lo,
        k_k_hi,
        k_ln_sub,
    )
    for m in range(n):
        row_tot = kappa_heavy[m].astype(np.float64) + kappa_alkali[m]
        kappa_heavy[m] = np.log(np.maximum(row_tot, 1.0e-35)).astype(np.float32)
    del kappa_alkali
    return kappa_heavy[:, 0, :]


class AtomicOpacityTable:
    """Pre-tabulated (T, log10 P_gas, lambda) atomic line absorption with bilinear ln(kappa) interpolation in (1/T, log10 P_gas)."""

    def __init__(
        self,
        wl_grid_nm: np.ndarray,
        T_grid: np.ndarray,
        logP_grid: np.ndarray,
        ln_kappa_grid: np.ndarray,
        lazy_ctx: Optional[dict] = None,
        cell_dir: Optional[str] = None,
        cell_meta: Optional[dict] = None,
    ):
        self.wl_grid_nm = wl_grid_nm
        self.T_grid = T_grid
        self.logP_grid = logP_grid
        self.ln_kappa_grid = ln_kappa_grid  # shape (nT, nP, nLam), float32; on-demand: cells not computed yet are 0 and never read
        # On-demand mode: cells are filled by require_corners()/prefetch(); each cell is computed exactly
        # as in the full-grid build, so filled values are identical to a complete table.
        self._lazy = lazy_ctx
        self._nT = len(T_grid)
        self._nP = len(logP_grid)
        self._T_list = [float(t) for t in T_grid]
        self._logP_list = [float(p) for p in logP_grid]
        self._filled = set() if lazy_ctx is not None else set(range(self._nT * self._nP))
        self._listeners: list = []
        self._cell_dir = cell_dir if lazy_ctx is not None else None
        self._disk_keys: set = set()
        if self._cell_dir is not None and os.path.isdir(self._cell_dir):
            for fn in os.listdir(self._cell_dir):
                if fn.startswith("c") and fn.endswith(".npy") and ".tmp." not in fn:
                    try:
                        iT_s, iP_s = fn[1:-4].split("_")
                        self._disk_keys.add(int(iT_s) * self._nP + int(iP_s))
                    except ValueError:
                        pass
        self.lazy_stats = {"computed": 0, "loaded": 0, "compute_s": 0.0, "rounds": 0}
        self._cell_meta = dict(cell_meta) if cell_meta else {}
        if self._cell_dir is not None and os.path.isdir(self._cell_dir):
            _touch_cell_meta(self._cell_dir, self._cell_meta)  # record version + mark as recently used (LRU)

    @classmethod
    def build(
        cls,
        gfall_data: dict,
        wl_grid_nm: np.ndarray,
        eos: EOSSolver,
        abund: AbundanceTable,
        vmicro_kms: float,
        T_min: float = 800.0,
        T_max: float = 50000.0,
        logP_min: float = -7.0,
        logP_max: float = 8.0,
        cache_dir: Optional[str] = None,
        lazy: Optional[bool] = None,
    ) -> "AtomicOpacityTable":
        """Filter gfall lines for this star's metallicity and build (T, logP, lambda) table.

        A complete cached table is loaded when one exists. Otherwise, with ``lazy`` (default; env
        ``SPHERA_ATOMIC_LAZY=0`` turns it off) only the (T, P) cells a model actually interpolates from are
        computed, on first use, and each one is cached on disk as ``atomic_os_cells_<key>/cIII_PPP.npy``.
        """
        t0 = time.time()
        wl_arr = np.ascontiguousarray(wl_grid_nm, dtype=np.float64)
        if cache_dir is None and "_src_dir" in gfall_data:
            cache_dir = os.path.join(str(gfall_data["_src_dir"]), "atomic_cache")

        if abs(float(T_min) - 800.0) <= 1.0e-6 and abs(float(T_max) - 50000.0) <= 1.0e-6:
            T_grid = np.round(
                np.unique(
                    np.concatenate([
                        np.geomspace(800.0, 2000.0, 20),
                        np.geomspace(2000.0, 16000.0, 44),
                        np.geomspace(16000.0, 50000.0, 14),
                    ])
                ),
                1,
            )
        else:
            t_lo = max(float(T_min), 100.0)
            t_hi = max(float(T_max), t_lo + 1.0)
            T_grid = np.geomspace(t_lo, t_hi, 76, dtype=np.float64)
        logP_step = 0.30
        n_p = max(2, int(round((float(logP_max) - float(logP_min)) / logP_step)) + 1)
        logP_grid = np.linspace(float(logP_min), float(logP_max), n_p, dtype=np.float64)

        sh_data = get_stehle_hutcheon_tables()
        allard_data = get_allard_alkali_tables()
        sm_sig = ensure_statmech_loaded()
        cache_path: Optional[str] = None
        if cache_dir is not None:
            parser_ver = int(gfall_data.get("_parser_ver", _GFALL_PARSER_VER))
            abo_applied = int(gfall_data.get("_abo_applied", 0))
            abo_sig = str(gfall_data.get("_abo_sig", ""))
            sh_sig = get_sh99_cache_sig(sh_data)
            allard_sig = get_allard_cache_sig(allard_data)
            h = hashlib.sha256()
            h.update(_ATOMIC_OS_CACHE_TAG.encode("ascii"))
            h.update(
                f"{int(gfall_data.get('_src_size', 0))}:{int(gfall_data.get('_src_mtime', 0))}"
                f":pv{parser_ver}:abo{abo_applied}:{abo_sig}:nsh{len(sh_data['n_lo'])}"
                f":sh{sh_sig}:alk{allard_sig}:sm{sm_sig}".encode("ascii")
            )
            h.update(np.ascontiguousarray(abund.ratio_to_h[1:93], dtype=np.float64).tobytes())
            h.update(f"{float(vmicro_kms):.8f}:{float(T_min):.4f}:{float(T_max):.4f}:{float(logP_min):.4f}:{float(logP_max):.4f}:{len(wl_arr)}".encode("ascii"))
            h.update(T_grid.tobytes())
            h.update(logP_grid.tobytes())
            h.update(wl_arr.tobytes())
            key = h.hexdigest()[:16]
            cache_path = os.path.join(cache_dir, f"atomic_os_cache_{key}.npz")
            if os.path.exists(cache_path):
                try:
                    with np.load(cache_path) as npz:
                        T_grid_c = np.ascontiguousarray(npz["T_grid"], dtype=np.float64)
                        logP_grid_c = np.ascontiguousarray(npz["logP_grid"], dtype=np.float64)
                        ln_k_c = np.ascontiguousarray(npz["ln_kappa_grid"], dtype=np.float32)
                        if (
                            ln_k_c.shape == (len(T_grid), len(logP_grid), len(wl_arr))
                            and np.allclose(T_grid_c, T_grid, rtol=0.0, atol=1.0e-9)
                            and np.allclose(logP_grid_c, logP_grid, rtol=0.0, atol=1.0e-9)
                        ):
                            try:
                                os.utime(cache_path, None)
                            except OSError:
                                pass
                            print(f"[Atomic] Loaded cached OS table ({os.path.basename(cache_path)}) in {time.time() - t0:.2f}s.")
                            return cls(wl_grid_nm, T_grid_c, logP_grid_c, ln_k_c)
                except Exception:
                    pass

        if not HAS_NUMBA:
            print("[Atomic] WARNING: numba not installed; OS Voigt table build will be very slow in pure Python!")

        wl_min = float(wl_arr[0]) * 0.98
        wl_max = float(wl_arr[-1]) * 1.02

        wl_all = gfall_data["wl_vac_nm"]
        z_all = gfall_data["z"]
        ion_all = gfall_data["ion"]
        gf_all = gfall_data["gf"]
        elow_all = gfall_data["e_low_cm1"]

        ab_factor = np.zeros(93, dtype=np.float64)
        for z in range(1, 93):
            ab_factor[z] = abund.ratio_to_h[z]

        line_ab = ab_factor[z_all]
        t_ref_filter = min(max(float(T_max), 22000.0), 50000.0)
        boltz_min = np.exp(-np.minimum(elow_all * (C2_CM_K / t_ref_filter), 100.0))
        score = line_ab * gf_all * boltz_min
        # Exclude Z=1 (H I -> SH99/BPO2000/Griem) and Na I / K I resonance doublets (-> Allard 2016/2019 + ABO)
        is_na_res = (z_all == 11) & (ion_all == 0) & (elow_all < 100.0) & (wl_all >= 588.0) & (wl_all <= 591.0)
        is_k_res = (z_all == 19) & (ion_all == 0) & (elow_all < 100.0) & (wl_all >= 765.0) & (wl_all <= 772.0)
        mask = (
            (wl_all >= wl_min)
            & (wl_all <= wl_max)
            & (z_all >= 2)
            & (~is_na_res)
            & (~is_k_res)
            & (line_ab > 0.0)
            & (score > 1.0e-13)
        )

        line_wl = np.ascontiguousarray(wl_all[mask], dtype=np.float64)
        line_gf = np.ascontiguousarray(gf_all[mask], dtype=np.float64)
        line_z = np.ascontiguousarray(z_all[mask], dtype=np.int32)
        line_ion = np.ascontiguousarray(ion_all[mask], dtype=np.int32)
        line_elow = np.ascontiguousarray(elow_all[mask], dtype=np.float64)
        line_grad = np.ascontiguousarray(gfall_data["gam_rad"][mask], dtype=np.float64)
        line_gstark = np.ascontiguousarray(gfall_data["gam_stark"][mask], dtype=np.float64)
        if "stark_texp" in gfall_data:
            line_stark_texp = np.ascontiguousarray(gfall_data["stark_texp"][mask], dtype=np.float64)
        else:
            line_stark_texp = np.full(len(line_wl), 1.0 / 6.0, dtype=np.float64)
        line_gvdw = np.ascontiguousarray(gfall_data["gam_vdw"][mask], dtype=np.float64)
        if "vdw_texp" in gfall_data:
            line_vdw_texp = np.ascontiguousarray(gfall_data["vdw_texp"][mask], dtype=np.float64)
        else:
            line_vdw_texp = np.full(len(line_wl), 0.3, dtype=np.float64)

        from .eos_chemistry import compute_atomic_partition_functions
        nT, nP = len(T_grid), len(logP_grid)
        sh = sh_data
        alk_tbls = allard_data
        na_k_lo, na_k_hi, na_ln_sub = _resample_allard_to_wl(wl_arr, alk_tbls["na_wl_nm"], alk_tbls["na_ln_xsec"])
        k_k_lo, k_k_hi, k_ln_sub = _resample_allard_to_wl(wl_arr, alk_tbls["k_wl_nm"], alk_tbls["k_ln_xsec"])
        U0_na_tmax, _, _ = compute_atomic_partition_functions(float(alk_tbls["na_T"][-1]))
        U0_k_tmax, _, _ = compute_atomic_partition_functions(float(alk_tbls["k_T"][-1]))
        ctx = {
            "eos": eos,
            "wl_arr": wl_arr,
            "lines": (
                line_wl, line_gf, line_z, line_ion, line_elow, line_grad,
                line_gstark, line_stark_texp, line_gvdw, line_vdw_texp,
            ),
            "atomic_weights": np.ascontiguousarray(ATOMIC_WEIGHTS[:93], dtype=np.float64),
            "vmicro_kms": vmicro_kms,
            # Pressures exactly as the full-grid build batches them (cell key = iT * nP + iP)
            "P_full": 10.0 ** np.tile(logP_grid, nT),
            "sh": sh,
            "alk": (
                float(U0_na_tmax[11]),
                float(U0_k_tmax[19]),
                np.ascontiguousarray(alk_tbls["na_logP"], dtype=np.float64),
                np.ascontiguousarray(alk_tbls["na_T"], dtype=np.float64),
                na_k_lo,
                na_k_hi,
                na_ln_sub,
                np.ascontiguousarray(alk_tbls["k_logP"], dtype=np.float64),
                np.ascontiguousarray(alk_tbls["k_T"], dtype=np.float64),
                k_k_lo,
                k_k_hi,
                k_ln_sub,
            ),
            "u_part_cache": {},
        }

        if lazy is None:
            lazy = os.environ.get("SPHERA_ATOMIC_LAZY", "1").strip().lower() not in ("0", "false", "no", "off")
        if lazy:
            cell_dir = None
            if cache_path is not None:
                cell_dir = os.path.join(os.path.dirname(cache_path), "atomic_os_cells_" + os.path.basename(cache_path)[len("atomic_os_cache_"):-len(".npz")])
            table = cls(
                wl_grid_nm,
                T_grid,
                logP_grid,
                np.zeros((nT, nP, len(wl_arr)), dtype=np.float32),  # untouched pages cost no RAM until a cell is written
                lazy_ctx=ctx,
                cell_dir=cell_dir,
                cell_meta={
                    "cache_tag": _ATOMIC_OS_CACHE_TAG,
                    "parser_ver": int(gfall_data.get("_parser_ver", _GFALL_PARSER_VER)),
                    "key": os.path.basename(cell_dir or "")[len("atomic_os_cells_"):],
                },
            )
            print(
                f"[Atomic] On-demand OS table: {len(line_wl):,} lines on {nT}x{nP} (T,P) grid; cells computed "
                f"when first used ({table.n_cells_on_disk} already cached on disk) [{time.time() - t0:.2f}s]."
            )
            if cell_dir is not None:
                n_rm, n_freed = _prune_stale_atomic_caches(os.path.dirname(cell_dir), keep_paths={os.path.abspath(cell_dir)})
                if n_rm:
                    print(f"[Atomic] Cache cleanup: removed {n_rm} outdated / least-recently-used entr{'y' if n_rm == 1 else 'ies'} ({n_freed / 1.0e9:.2f} GB).")
            return table

        print(f"[Atomic] Computing OS Voigt + SH99/TB09/BPO2000 H-line table for {len(line_wl):,} lines across {nT}x{nP} (T,P) grid...")
        ln_kappa_grid = np.empty((nT, nP, len(wl_arr)), dtype=np.float32)
        all_keys = np.arange(nT * nP, dtype=np.int64)
        chunk = 256  # cells per batch (each carries a per-wavelength cut-off array)
        for c0 in range(0, len(all_keys), chunk):
            keys = all_keys[c0 : c0 + chunk]
            ln_rows = _compute_atomic_cells(ctx, T_grid, nP, keys)
            ln_kappa_grid[keys // nP, keys % nP] = ln_rows
        if cache_path is not None:
            save_npz_atomic(
                cache_path,
                compressed=True,
                compresslevel=1,
                T_grid=T_grid,
                logP_grid=logP_grid,
                ln_kappa_grid=ln_kappa_grid,
                cache_tag=np.array(_ATOMIC_OS_CACHE_TAG),
                parser_ver=np.array(_GFALL_PARSER_VER, dtype=np.int32),
            )
            print(f"[Atomic] Saved OS cache to {cache_path}")
            _prune_stale_atomic_caches(cache_dir, keep_paths={os.path.abspath(cache_path)})
        print(f"[Atomic] Table built in {time.time() - t0:.2f}s.")
        return cls(wl_grid_nm, T_grid, logP_grid, ln_kappa_grid)

    # ------------------------------------------------------------------
    # On-demand (lazy) cells
    # ------------------------------------------------------------------
    @property
    def is_lazy(self) -> bool:
        """True while some (T, P) cells have not been computed yet."""
        return self._lazy is not None and len(self._filled) < self._nT * self._nP

    @property
    def n_cells_on_disk(self) -> int:
        return len(self._disk_keys)

    def register_fill_listener(self, callback) -> None:
        """Call ``callback(keys)`` (cell keys ``iT * nP + iP``) after new cells are written into ``ln_kappa_grid``.

        Bound methods are held weakly, so engines that go away are not kept alive by the table.
        """
        try:
            ref = weakref.WeakMethod(callback)
        except TypeError:
            ref = (lambda cb=callback: cb)
        self._listeners.append(ref)

    def require_corners(self, iT0: int, iT1: int, iP0: int, iP1: int) -> None:
        """Make sure the four bilinear corner cells are filled (fast no-op when they already are)."""
        if self._lazy is None:
            return
        nP = self._nP
        f = self._filled
        if (iT0 * nP + iP0) in f and (iT1 * nP + iP0) in f and (iT0 * nP + iP1) in f and (iT1 * nP + iP1) in f:
            return
        # Miss: fill the corners plus a small halo (T +-1, P +-2) so one parallel round covers the next few requests.
        self._fill_keys(self._block_keys(min(iT0, iT1) - 1, max(iT0, iT1) + 1, min(iP0, iP1) - 2, max(iP0, iP1) + 2))

    def prefetch(self, T_arr, P_arr) -> None:
        """Fill, in one parallel round, every corner cell the given (T, P_gas) points interpolate from (plus P +-1)."""
        if self._lazy is None:
            return
        keys = set()
        for T, Pg in zip(np.asarray(T_arr, dtype=np.float64).ravel(), np.asarray(P_arr, dtype=np.float64).ravel()):
            iT0, iT1, iP0, iP1 = self._corner_indices(float(T), math.log10(max(float(Pg), 1.0e-30)))
            keys.update(self._block_keys(iT0, iT1, iP0 - 1, iP1 + 1))
        self._fill_keys(keys)

    def fill_all(self) -> None:
        """Compute every remaining cell (e.g. before inspecting ``ln_kappa_grid`` directly)."""
        if self._lazy is None:
            return
        self._fill_keys(range(self._nT * self._nP))

    def release_cells(self) -> int:
        """Free the RAM of filled cells that are saved in the on-disk cell cache (on-demand tables only).

        They are read back from disk (bit-identical) the next time a model needs them. Used between the models of a
        grid (``reuse_tables=True``) so that a kept table holds no more RAM than a fresh one. Returns the number of
        cells released; cells that are not on disk stay in memory."""
        if self._lazy is None or self._cell_dir is None or not self._filled:
            return 0
        release = self._filled & self._disk_keys
        if not release:
            return 0
        keep = self._filled - release
        fresh = np.zeros(self.ln_kappa_grid.shape, dtype=np.float32)  # untouched pages cost no RAM
        nP = self._nP
        for k in keep:
            fresh[k // nP, k % nP] = self.ln_kappa_grid[k // nP, k % nP]
        self.ln_kappa_grid = fresh
        self._filled = set(keep)
        return len(release)

    def lazy_summary(self) -> str:
        st = self.lazy_stats
        return (
            f"[Atomic] On-demand table: {len(self._filled)}/{self._nT * self._nP} (T,P) cells used "
            f"({st['computed']} computed in {st['compute_s']:.1f}s over {st['rounds']} rounds, "
            f"{st['loaded']} loaded from disk)."
        )

    def _corner_indices(self, T: float, lp: float) -> Tuple[int, int, int, int]:
        """Same corner selection as ``pack_single_layer_into`` (bisect on the T and log10 P grids)."""
        aT = self._T_list
        nTm1 = len(aT) - 1
        if nTm1 <= 0 or T <= aT[0]:
            iT0 = iT1 = 0
        elif T >= aT[nTm1]:
            iT0 = iT1 = nTm1
        else:
            iT0 = max(0, min(bisect_left(aT, T) - 1, nTm1 - 1))
            iT1 = iT0 + 1
        aP = self._logP_list
        nPm1 = len(aP) - 1
        if nPm1 <= 0:
            iP0 = iP1 = 0
        else:
            iP0 = max(0, min(bisect_left(aP, lp) - 1, nPm1 - 1))
            iP1 = min(iP0 + 1, nPm1)
        return iT0, iT1, iP0, iP1

    def _block_keys(self, iT_lo: int, iT_hi: int, iP_lo: int, iP_hi: int) -> List[int]:
        nT, nP = self._nT, self._nP
        return [
            iT * nP + iP
            for iT in range(max(0, iT_lo), min(nT - 1, iT_hi) + 1)
            for iP in range(max(0, iP_lo), min(nP - 1, iP_hi) + 1)
        ]

    def _cell_path(self, key: int) -> str:
        iT, iP = divmod(int(key), self._nP)
        return os.path.join(self._cell_dir, f"c{iT:03d}_{iP:03d}.npy")  # type: ignore[arg-type]

    def _fill_keys(self, keys) -> None:
        missing = sorted({int(k) for k in keys} - self._filled)
        if not missing:
            return
        nP = self._nP
        n_lam = self.ln_kappa_grid.shape[2]
        done: List[int] = []
        to_compute: List[int] = []
        for key in missing:
            row = None
            if self._cell_dir is not None and (key in self._disk_keys or os.path.exists(self._cell_path(key))):
                try:
                    row = np.load(self._cell_path(key), allow_pickle=False)
                    if row.dtype != np.float32 or row.shape != (n_lam,):
                        row = None
                except Exception:
                    row = None
            if row is None:
                to_compute.append(key)
                continue
            self.ln_kappa_grid[key // nP, key % nP, :] = row
            done.append(key)
            self.lazy_stats["loaded"] += 1

        if to_compute:
            t0 = time.time()
            keys_arr = np.asarray(to_compute, dtype=np.int64)
            ln_rows = _compute_atomic_cells(self._lazy, self.T_grid, nP, keys_arr)
            for m, key in enumerate(to_compute):
                self.ln_kappa_grid[key // nP, key % nP, :] = ln_rows[m]
                if self._cell_dir is not None:
                    self._save_cell(key, ln_rows[m])
            done.extend(to_compute)
            self.lazy_stats["computed"] += len(to_compute)
            self.lazy_stats["compute_s"] += time.time() - t0
            self.lazy_stats["rounds"] += 1

        self._filled.update(done)
        alive = []
        for ref in self._listeners:
            cb = ref()
            if cb is not None:
                cb(done)
                alive.append(ref)
        self._listeners = alive
        if len(self._filled) >= self._nT * self._nP:
            self._lazy = None  # complete: drop line lists / EOS references

    def _save_cell(self, key: int, row: np.ndarray) -> None:
        path = self._cell_path(key)
        tmp = f"{path[:-4]}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp.npy"
        try:
            if not os.path.isdir(self._cell_dir):  # type: ignore[arg-type]
                os.makedirs(self._cell_dir, exist_ok=True)  # type: ignore[arg-type]
                _touch_cell_meta(self._cell_dir, self._cell_meta)  # type: ignore[arg-type]
            with open(tmp, "wb") as fh:
                np.save(fh, np.ascontiguousarray(row, dtype=np.float32), allow_pickle=False)
            os.replace(tmp, path)
            self._disk_keys.add(int(key))
        except OSError:
            try:
                os.remove(tmp)
            except OSError:
                pass

    def evaluate(self, T: float, P_gas: float, lam_slice: Optional[slice] = None) -> np.ndarray:
        """Bilinear interpolation of ln(kappa) in (1/T, log10 P_gas) returning kappa_atom [cm^-1]."""
        lp = math.log10(max(P_gas, 1.0e-30))
        nT = len(self.T_grid)
        if nT <= 1 or T <= self.T_grid[0]:
            iT0, iT1, wT = 0, 0, 0.0
        elif T >= self.T_grid[-1]:
            iT0, iT1, wT = nT - 1, nT - 1, 0.0
        else:
            iT0 = max(0, min(int(np.searchsorted(self.T_grid, T)) - 1, nT - 2))
            iT1 = iT0 + 1
            T0 = float(self.T_grid[iT0])
            T1 = float(self.T_grid[iT1])
            denom = T * (T1 - T0)
            wT = (T1 * (T - T0)) / denom if denom > 1.0e-12 else 0.0
            wT = max(0.0, min(1.0, wT))

        nP = len(self.logP_grid)
        if nP <= 1 or lp <= self.logP_grid[0]:
            iP0, iP1, wP = 0, 0, 0.0
        elif lp >= self.logP_grid[-1]:
            iP0, iP1, wP = nP - 1, nP - 1, 0.0
        else:
            iP0 = max(0, min(int(np.searchsorted(self.logP_grid, lp)) - 1, nP - 2))
            iP1 = iP0 + 1
            wP = (lp - self.logP_grid[iP0]) / max(self.logP_grid[iP1] - self.logP_grid[iP0], 1.0e-12)
            wP = max(0.0, min(1.0, wP))

        self.require_corners(iT0, iT1, iP0, iP1)
        sl = slice(None) if lam_slice is None else lam_slice
        ln_k = (
            (1.0 - wT) * (1.0 - wP) * np.asarray(self.ln_kappa_grid[iT0, iP0, sl], dtype=np.float64)
            + wT * (1.0 - wP) * np.asarray(self.ln_kappa_grid[iT1, iP0, sl], dtype=np.float64)
            + (1.0 - wT) * wP * np.asarray(self.ln_kappa_grid[iT0, iP1, sl], dtype=np.float64)
            + wT * wP * np.asarray(self.ln_kappa_grid[iT1, iP1, sl], dtype=np.float64)
        )
        return np.exp(ln_k)
