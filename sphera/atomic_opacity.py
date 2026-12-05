"""Kurucz gfall08oct17.dat parser, binary cache, and Numba Voigt OS opacity engine."""

import hashlib
import math
import os
import time
import requests
from typing import Optional, Tuple
import numpy as np

from .abundances import ATOMIC_WEIGHTS, AbundanceTable
from .constants import A0_BOHR, C2_CM_K, C_LIGHT, E_CHARGE, EV_TO_ERG, H_PLANCK, K_BOLTZ, M_ELECTRON, M_U, PI, RYD_EV
from .eos_chemistry import EOSSolver
from .modern_physics_data import get_stehle_hutcheon_tables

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

GFALL_URL = "http://kurucz.harvard.edu/linelists/gfnew/gfall08oct17.dat"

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
            total = int(resp.headers.get("content-length", 0))
            downloaded = 0
            last_pct = -20

            with open(part_path, "wb") as out:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    out.write(chunk)
                    downloaded += len(chunk)
                    if total > 0:
                        pct = int(100 * downloaded / total)
                        if pct >= last_pct + 20:
                            last_pct = pct
                            print(
                                f"[Atomic] {os.path.basename(gfall_path)}: "
                                f"{pct}% ({downloaded / 1e6:.1f}/{total / 1e6:.1f} MB)"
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


def _parse_gfall_raw(gfall_path: str, wl_min_nm: float = 90.0, wl_max_nm: float = 50000.0):
    """Parse gfall08oct17.dat fixed-width ASCII records into compact typed arrays."""
    t0 = time.time()
    n_est = max(1, os.path.getsize(gfall_path) // 160)

    wl_arr = np.empty(n_est, dtype=np.float64)
    gf_arr = np.empty(n_est, dtype=np.float32)
    z_arr = np.empty(n_est, dtype=np.uint8)
    ion_arr = np.empty(n_est, dtype=np.uint8)
    elow_arr = np.empty(n_est, dtype=np.float32)
    grad_arr = np.empty(n_est, dtype=np.float32)
    gstark_arr = np.empty(n_est, dtype=np.float32)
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

                s_gr = line[80:86].strip()
                s_gs = line[86:92].strip()
                s_gw = line[92:98].strip()
                gr = float(s_gr) if s_gr else 0.0
                gs = float(s_gs) if s_gs else 0.0
                gw = float(s_gw) if s_gw else 0.0
            except ValueError:
                bad += 1
                continue

            wl_cm = wl * 1.0e-7
            gam_rad = (10.0 ** gr) if gr > 0.0 else (0.2223 / (wl_cm * wl_cm))
            gam_stark = (10.0 ** gs) if gs < 0.0 else 1.0e-6

            if gw < 0.0:
                gam_vdw = 10.0 ** gw
            elif gw > 20.0:
                # Packed Barklem-O'Mara format: int(gw) = sigma [a0^2], frac(gw) = alpha
                sigma_bo = float(int(gw))
                gam_vdw = 1.0e-8 * (sigma_bo / 300.0) ** 0.4
            else:
                # Unsöld (1955) approximation with MARCS enhancement factor
                enh = unsold_enh.get(z, 2.5) if ion == 0 else 2.5
                gam_vdw = enh * 2.5e-8

            if idx >= len(wl_arr):
                new_cap = int(len(wl_arr) * 1.25) + 10000
                wl_arr.resize(new_cap)
                gf_arr.resize(new_cap)
                z_arr.resize(new_cap)
                ion_arr.resize(new_cap)
                elow_arr.resize(new_cap)
                grad_arr.resize(new_cap)
                gstark_arr.resize(new_cap)
                gvdw_arr.resize(new_cap)

            wl_arr[idx] = wl
            gf_arr[idx] = 10.0 ** loggf
            z_arr[idx] = z
            ion_arr[idx] = ion
            elow_arr[idx] = e_low
            grad_arr[idx] = gam_rad
            gstark_arr[idx] = gam_stark
            gvdw_arr[idx] = gam_vdw
            idx += 1

    wl_vac = air_to_vacuum_nm(wl_arr[:idx])
    order = np.argsort(wl_vac)

    data = {
        "wl_vac_nm": wl_vac[order],
        "gf": gf_arr[:idx][order],
        "z": z_arr[:idx][order],
        "ion": ion_arr[:idx][order],
        "e_low_cm1": elow_arr[:idx][order],
        "gam_rad": grad_arr[:idx][order],
        "gam_stark": gstark_arr[:idx][order],
        "gam_vdw": gvdw_arr[:idx][order],
    }
    elapsed = time.time() - t0
    print(f"[Atomic] Parsed {idx:,} lines from gfall (skipped {bad} malformed) in {elapsed:.2f}s.")
    return data


def load_gfall_lines(gfall_path: str, cache_path: Optional[str] = None) -> dict:
    """Load Kurucz gfall lines, creating/using a fast binary .npz cache."""
    if cache_path is None:
        cache_path = os.path.splitext(gfall_path)[0] + "_cache.npz"

    st = os.stat(gfall_path)
    src_size = int(st.st_size)
    src_mtime = int(st.st_mtime)

    if os.path.exists(cache_path):
        try:
            with np.load(cache_path) as npz:
                if int(npz["src_size"]) == src_size and int(npz["src_mtime"]) == src_mtime:
                    t0 = time.time()
                    data = {k: npz[k] for k in (
                        "wl_vac_nm", "gf", "z", "ion", "e_low_cm1", "gam_rad", "gam_stark", "gam_vdw"
                    )}
                    data["_src_dir"] = os.path.dirname(os.path.abspath(gfall_path))
                    data["_src_size"] = src_size
                    data["_src_mtime"] = src_mtime
                    print(f"[Atomic] Loaded {len(data['wl_vac_nm']):,} cached gfall lines in {time.time()-t0:.2f}s.")
                    return data
        except Exception:
            pass

    data = _parse_gfall_raw(gfall_path)
    np.savez(
        cache_path,
        src_size=np.array(src_size, dtype=np.int64),
        src_mtime=np.array(src_mtime, dtype=np.int64),
        **data,
    )
    print(f"[Atomic] Saved binary cache to {cache_path}")
    data["_src_dir"] = os.path.dirname(os.path.abspath(gfall_path))
    data["_src_size"] = src_size
    data["_src_mtime"] = src_mtime
    return data


@njit(inline="always")
def _voigt_humlicek(a: float, v: float) -> float:
    """Fast Humlicek (1982) w4 approximation for the Voigt function H(a, v)."""
    av = abs(v)
    if a < 1.0e-6 and av > 4.5:
        return 0.5641895835477563 * a / (v * v + a * a)
    if av > 15.0 or (a + av) > 15.0:
        # Region I asymptotic
        t = a - 1j * v
        z = t * 0.5641895835477563 / (0.5 + t * t)
        return z.real
    # Humlicek (1982) region II/III/IV unified complex rational approximation
    t = a - 1j * v
    s = av + a
    if s >= 15.0:
        w = t * 0.5641895835477563 / (0.5 + t * t)
        return w.real
    elif s >= 5.5:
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


@njit(parallel=True)
def _compute_atomic_grid_numba(
    wl_grid_nm: np.ndarray,
    line_wl_nm: np.ndarray,
    line_gf: np.ndarray,
    line_z: np.ndarray,
    line_ion: np.ndarray,
    line_elow: np.ndarray,
    line_grad: np.ndarray,
    line_gstark: np.ndarray,
    line_gvdw: np.ndarray,
    atomic_weights: np.ndarray,
    T_grid: np.ndarray,
    n_atom_grid: np.ndarray,     # (nT, nP, 93, 3)
    n_e_grid: np.ndarray,        # (nT, nP)
    n_6_grid: np.ndarray,        # (nT, nP)
    cutoff_grid: np.ndarray,     # (nT, nP)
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
        cutoff_kappa = cutoff_grid[iT, iP]
        t_vdw = (T * 1.0e-4) ** 0.3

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

            # Skip negligible lines whose peak contribution is well below cutoff
            if line_coeff < cutoff_kappa * 0.1:
                continue

            gam_tot = line_grad[l_idx] + line_gstark[l_idx] * ne + line_gvdw[l_idx] * t_vdw * n6
            a_voigt = gam_tot * inv_4pi / dnu_D

            while k_idx_hint < nLam - 1 and wl_grid_nm[k_idx_hint + 1] < wl0:
                k_idx_hint += 1
            while k_idx_hint > 0 and wl_grid_nm[k_idx_hint] > wl0:
                k_idx_hint -= 1

            max_wing_nm = 60.0 if line_coeff > cutoff_kappa * 1.0e6 else 10.0

            k = k_idx_hint
            while k >= 0:
                wl_k = wl_grid_nm[k]
                if wl0 - wl_k > max_wing_nm:
                    break
                v = (nu0 - c_light / (wl_k * 1.0e-7)) / dnu_D
                val = line_coeff * _voigt_humlicek(a_voigt, v)
                out_row[k] += val
                if (k_idx_hint - k) >= 2 and val < cutoff_kappa:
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
                if (k - k_idx_hint) >= 2 and val < cutoff_kappa:
                    break
                k += 1

        for k in range(nLam):
            kappa_grid[iT, iP, k] = out_row[k]

    return kappa_grid


_A0_BOHR = A0_BOHR
_E_CH = E_CHARGE
_RYD_ERG = RYD_EV * EV_TO_ERG
_FOUR_PI_OVER_3 = 4.0 * PI / 3.0


@njit(inline="always")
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


@njit(inline="always")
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


@njit(inline="always")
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


@njit(inline="always")
def _holtsmark_q(beta: float, P: float) -> float:
    """Griem (1960) / HLINOP Debye-shielded Holtsmark quasistatic profile."""
    if beta > 500.0:
        b2 = beta * beta
        return (1.5 / math.sqrt(beta) + 27.0 / b2) / b2
    if beta < 1.0e-12:
        beta = 1.0e-12
    # Linear interpolation correction over P in [0, 0.8]
    p_cl = 0.0 if P < 0.0 else (0.8 if P > 0.8 else P)
    im = int(5.0 * p_cl)
    if im > 3:
        im = 3
    ip = im + 1
    wtpp = 5.0 * (p_cl - 0.2 * im)
    wtpm = 1.0 - wtpp

    if beta <= 25.12:
        c7_ip = (
            0.504 * wtpp + 0.389 * wtpm if im == 3 else (
            0.389 * wtpp + 0.260 * wtpm if im == 2 else (
            0.260 * wtpp + 0.128 * wtpm if im == 1 else
            0.128 * wtpp + 0.005 * wtpm))
        )
        # Smooth Griem core/wing blend (PROB7 amplitude smoothly tracked across beta)
        corr = max(0.25, 1.0 - c7_ip * math.exp(-0.18 * (beta - 2.0) ** 2))
        wt = 0.5 * (10.0 - beta)
        if wt < 0.0:
            wt = 0.0
        elif wt > 1.0:
            wt = 1.0
        b2 = beta * beta
        pr1 = (8.0 / (83.0 + (2.0 + 0.95 * b2) * beta)) if beta <= 10.0 else 0.0
        pr2 = ((1.5 / math.sqrt(beta) + 27.0 / b2) / b2) if beta >= 8.0 else 0.0
        return (pr1 * wt + pr2 * (1.0 - wt)) * corr
    cc_vals = (511.318, 1.532, 4.044, 19.266, 41.812)
    dd_vals = (-6.070, -4.528, -8.759, -14.984, -23.956)
    cc = cc_vals[ip] * wtpp + cc_vals[im] * wtpm
    dd = dd_vals[ip] * wtpp + dd_vals[im] * wtpm
    b2 = beta * beta
    corr = 1.0 + dd / (cc + beta * math.sqrt(beta))
    return ((1.5 / math.sqrt(beta) + 27.0 / b2) / b2) * corr


@njit(parallel=True)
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
    """Evaluate modern Stehle-Hutcheon (1999) + BPO2000 + Griem Brackett + HM88 H I lines."""
    nT = len(T_grid)
    nP = n_e_grid.shape[1]
    nLam = len(wl_grid_nm)
    nSH = len(sh_n_lo)
    kappa_h = np.zeros((nT, nP, nLam), dtype=np.float64)

    sigma_line_const = PI * E_CHARGE * E_CHARGE / (M_ELECTRON * C_LIGHT)
    prefac_voigt = math.sqrt(PI) * E_CHARGE * E_CHARGE / (M_ELECTRON * C_LIGHT)
    inv_4pi = 1.0 / (4.0 * PI)
    c_light = C_LIGHT
    k_ev = K_BOLTZ / EV_TO_ERG
    ryd_ev = RYD_EV
    inv_sqrt_pi = 1.0 / math.sqrt(PI)
    m_h_g = 1.00794 * M_U
    v_micro2 = vmicro_cms * vmicro_cms

    bpo_up = (3, 4, 5)
    bpo_sig = (1180.0, 2320.0, 4208.0)
    bpo_alp = (0.677, 0.455, 0.380)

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
        cutoff_k = cutoff_grid[iT, iP] * 0.05
        beta_ev = 1.0 / (k_ev * T)
        n_div_u = n_hi / max(u_hi, 1.0)
        v_th_h = math.sqrt(2.0 * K_BOLTZ * T / m_h_g + v_micro2)
        v_th_over_c = v_th_h / c_light

        w_occ = np.empty(32, dtype=np.float64)
        for n_idx in range(1, 32):
            w_occ[n_idx] = hummer_mihalas_w_numba(T, float(n_idx), n_hi, n_he1, ne)

        row = np.zeros(nLam, dtype=np.float64)

        # 1) Stehle & Hutcheon (1999) MMM Lyman, Balmer, and Paschen lines (84 transitions)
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
            if ne > ne_max * 1.05:
                continue
            ne_eff = ne if ne >= math.exp(sh_ln_nes_flat[ne0_off]) else math.exp(sh_ln_nes_flat[ne0_off])
            ln_ne = math.log(ne_eff)
            F0 = 1.25e-9 * (ne_eff ** (2.0 / 3.0))

            # T interpolation index/weight
            t_first = sh_temps_flat[t0_off]
            t_last = sh_temps_flat[t0_off + nt - 1]
            T_cl = t_first if T <= t_first else (t_last if T >= t_last else T)
            jt = 0
            while jt < nt - 2 and sh_temps_flat[t0_off + jt + 1] < T_cl:
                jt += 1
            wt = (T_cl - sh_temps_flat[t0_off + jt]) / max(sh_temps_flat[t0_off + jt + 1] - sh_temps_flat[t0_off + jt], 1.0e-12)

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
            k_c = 0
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
            elif n_lo == 1 or n_lo == 2:
                # Ali & Griem (1966) resonance broadening
                g_ratio = 1.0 / float(n_up * n_up) if n_lo == 1 else (4.0 / float(n_up * n_up))
                gam_self = 1.5 * PI * math.sqrt(g_ratio) * (E_CHARGE * E_CHARGE * gf / (float(2 * n_lo * n_lo) * M_ELECTRON * 2.0 * PI * nu0)) * n_hi

            dnu_D = nu0 * v_th_over_c
            a_self = gam_self * inv_4pi / dnu_D
            coeff_self = prefac_voigt * n_div_u * gf * occ / dnu_D

            # Evaluate line within adaptive window around wl0 (up to +-120 nm for Halpha/Lya/etc.)
            max_wing_nm = 140.0 if n_up <= 5 else 35.0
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
                        lnp = lnp_edge - 2.5 * (lx - sh_ln_dnu_flat[x0_off + ix_last])
                        dIdnu = math.exp(lnp) if lnp > -700.0 else 0.0
                        val = amp * dIdnu
                        if gam_self > 0.0:
                            v_dop = abs(nu_k - nu0) / dnu_D
                            h_ex = _voigt_humlicek(a_self, v_dop) - (math.exp(-v_dop * v_dop) if v_dop < 26.0 else 0.0)
                            if h_ex > 0.0:
                                val += coeff_self * h_ex
                        row[k] += val
                        if step_cnt >= 4 and val < cutoff_k:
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
                    lnp = (1.0 - wx) * lnp0 + wx * lnp1
                    dIdnu = math.exp(lnp) if lnp > -700.0 else 0.0
                    val = amp * dIdnu
                    if gam_self > 0.0:
                        v_dop = abs(nu_k - nu0) / dnu_D
                        h_ex = _voigt_humlicek(a_self, v_dop) - (math.exp(-v_dop * v_dop) if v_dop < 26.0 else 0.0)
                        if h_ex > 0.0:
                            val += coeff_self * h_ex
                    row[k] += val
                    if step_cnt >= 4 and val < cutoff_k:
                        break
                    k += direction
                    step_cnt += 1

        # 2) Brackett series (n=4 -> m=5..30): Goldwire gf + Griem (1960, 1967) Holtsmark/impact/Doppler + HM88
        E_4 = ryd_ev * (1.0 - 1.0 / 16.0)
        ne_safe = ne if ne > 1.0e8 else 1.0e8
        ne_1_6 = ne_safe ** (1.0 / 6.0)
        F0_br = 1.25e-9 * (ne_safe ** (2.0 / 3.0))
        P_shield = ne_1_6 * 0.08989 / math.sqrt(T)
        gcon1 = 0.2 + 0.09 * math.sqrt(T / 10000.0) / (1.0 + ne_safe / 1.0e13)
        gcon2 = 0.2 / (1.0 + ne_safe / 1.0e15)

        for m_up in range(5, 31):
            w_u = w_occ[m_up]
            if w_u < 1.0e-12:
                continue
            E_up = ryd_ev * (1.0 - 1.0 / float(m_up * m_up))
            dE = E_up - E_4
            occ = w_u * (math.exp(-min(beta_ev * E_4, 500.0)) - math.exp(-min(beta_ev * E_up, 500.0)))
            if occ <= 1.0e-35:
                continue
            wl0 = 1239.841984 / dE  # nm
            if wl0 < wl_grid_nm[0] * 0.8 or wl0 > wl_grid_nm[nLam - 1] * 1.2:
                continue

            # Goldwire / HLINOP Brackett oscillator strength (n = 4)
            n4 = 4.0
            mf = float(m_up)
            ginf = 0.2027 / (n4 ** 0.71)
            gca = 0.124 / n4
            fkn = 1.9603 * n4
            fk = fkn * ((mf / ((mf - n4) * (mf + n4))) ** 3)
            xmn12 = (mf - n4) ** 1.2
            wtc = 0.45 - 2.4 / 64.0 * 3.0
            wt_f = (xmn12 - 1.0) / (xmn12 + wtc)
            f_4m = fk * (1.0 - wt_f * ginf - (0.222 + gca / mf) * (1.0 - wt_f))
            gf_4m = 32.0 * f_4m

            nu0 = c_light / (wl0 * 1.0e-7)
            dnu_D = nu0 * v_th_over_c
            amp = sigma_line_const * n_div_u * gf_4m * occ

            # Griem Knm constant
            if m_up == 5:
                knm = 0.582
            elif m_up == 6:
                knm = 0.866
            elif m_up == 7:
                knm = 1.020
            else:
                knm = 5.5e-5 * 256.0 * (mf ** 4) / (mf * mf - 16.0) / (1.0 + 0.13 / (mf - 4.0))

            wty1 = 1.0 / (1.0 + ne_safe / (1.0e14 if m_up - 4 <= 3 else 1.0e13))
            y1b = 2.0 / (1.0 + 0.012 / T * math.sqrt(ne_safe / T))
            wl0_A = wl0 * 10.0
            c1con = knm / wl0_A * ((mf * mf - 16.0) ** 2) / (16.0 * mf * mf)
            y1scal = 320.0 * (((T / 10000.0) ** 0.3) / ne_1_6) * wty1 + y1b * (1.0 - wty1)
            C1 = F0_br * 78940.0 / T * c1con * y1scal
            C2 = (F0_br * F0_br) / (5.96e-23 * ne_safe) * ((knm / wl0_A) ** 2)
            G1 = 6.77 * math.sqrt(max(C1, 1.0e-30))
            d_lam_to_dnu = (wl0_A * wl0_A * 1.0e-8) / c_light  # d(wl_A)/dnu
            width_b0 = G1 * max(0.0, 0.2114 + math.log(max(math.sqrt(C2) / max(C1, 1.0e-30), 1.0e-30))) * (1.0 - gcon1 - gcon2)
            phi_imp0 = (1.0 / (PI * width_b0)) if width_b0 > 1.0e-20 else 1.0e30
            phi_qs0 = _holtsmark_q(0.0, P_shield)
            dI_dnu_stark0 = ((phi_imp0 + phi_qs0) / max(knm * F0_br, 1.0e-30)) * d_lam_to_dnu
            dI_dnu_dop0 = inv_sqrt_pi / dnu_D
            core_atten = dI_dnu_stark0 / (dI_dnu_dop0 + dI_dnu_stark0)

            lo_b = 0
            hi_b = nLam - 1
            while lo_b < hi_b:
                mid = (lo_b + hi_b) // 2
                if wl_grid_nm[mid] < wl0:
                    lo_b = mid + 1
                else:
                    hi_b = mid
            k_c = lo_b

            max_w_nm = 60.0 if m_up <= 8 else 25.0
            for direction in (-1, 1):
                k = k_c if direction == -1 else (k_c + 1)
                step_cnt = 0
                while 0 <= k < nLam:
                    wl_k = wl_grid_nm[k]
                    if abs(wl_k - wl0) > max_w_nm:
                        break
                    nu_k = c_light / (wl_k * 1.0e-7)
                    dl_A = abs(wl_k - wl0) * 10.0
                    beta = dl_A / max(F0_br * knm, 1.0e-30)
                    y1 = C1 * beta
                    y2 = C2 * beta * beta
                    if y2 <= 1.0e-4 and y1 <= 1.0e-5:
                        width_b = G1 * max(0.0, 0.2114 + math.log(max(math.sqrt(C2) / max(C1, 1.0e-30), 1.0e-30))) * (1.0 - gcon1 - gcon2)
                    else:
                        t_w = G1 * (0.5 * math.exp(-min(80.0, y1)) + _expint_e1(y1) - 0.5 * _expint_e1(y2)) * (
                            1.0 - gcon1 / (1.0 + (90.0 * y1) ** 3) - gcon2 / (1.0 + 2000.0 * y1)
                        )
                        width_b = t_w if t_w > 1.0e-20 else 0.0
                    phi_imp = (width_b / (PI * (width_b * width_b + beta * beta))) if width_b > 0.0 else 0.0
                    ps = (0.9 * y1) ** 2
                    qe = (ps + 0.03 * math.sqrt(y1)) / (ps + 1.0) if y1 > 0.0 else 0.0
                    phi_qs = _holtsmark_q(beta, P_shield) * (1.0 + qe)
                    # Convert combined Stark profile to Hz^-1 and convolve smoothly with Doppler core near center
                    dI_dlamA = (phi_imp + phi_qs) * math.sqrt(wl_k / wl0) / max(knm * F0_br, 1.0e-30)
                    if nu_k < nu0:
                        dI_dlamA *= math.exp(max((H_PLANCK * (nu_k - nu0)) / (K_BOLTZ * T), -50.0))
                    dI_dnu_stark = dI_dlamA * d_lam_to_dnu
                    v_dop = abs(nu_k - nu0) / dnu_D
                    dI_dnu_dop = (inv_sqrt_pi / dnu_D) * math.exp(-v_dop * v_dop) if v_dop < 26.0 else 0.0
                    # Continuous core-attenuated Doppler + Stark wing blend
                    vd2 = v_dop * v_dop
                    dI_dnu = core_atten * dI_dnu_dop + (vd2 / (1.0 + vd2)) * dI_dnu_stark
                    val = amp * dI_dnu
                    row[k] += val
                    if step_cnt >= 4 and val < cutoff_k:
                        break
                    k += direction
                    step_cnt += 1

        for k in range(nLam):
            kappa_h[iT, iP, k] = row[k]
    return kappa_h


class AtomicOpacityTable:
    """Pre-tabulated (T, log10 P_gas, lambda) atomic line absorption for a given composition."""

    def __init__(
        self,
        wl_grid_nm: np.ndarray,
        T_grid: np.ndarray,
        logP_grid: np.ndarray,
        ln_kappa_grid: np.ndarray,
    ):
        self.wl_grid_nm = wl_grid_nm
        self.T_grid = T_grid
        self.logP_grid = logP_grid
        self.ln_kappa_grid = ln_kappa_grid  # shape (nT, nP, nLam), float32

    @classmethod
    def build(
        cls,
        gfall_data: dict,
        wl_grid_nm: np.ndarray,
        eos: EOSSolver,
        abund: AbundanceTable,
        vmicro_kms: float,
        T_min: float = 800.0,
        T_max: float = 26000.0,
        logP_min: float = -5.5,
        logP_max: float = 8.0,
        cache_dir: Optional[str] = None,
    ) -> "AtomicOpacityTable":
        """Filter gfall lines for this star's metallicity and build (T, logP, lambda) table."""
        t0 = time.time()
        wl_arr = np.ascontiguousarray(wl_grid_nm, dtype=np.float64)
        if cache_dir is None and "_src_dir" in gfall_data:
            cache_dir = os.path.join(str(gfall_data["_src_dir"]), "atomic_cache")

        cache_path: Optional[str] = None
        if cache_dir is not None:
            h = hashlib.sha256()
            h.update(b"v2_sh99_bc16")
            h.update(f"{int(gfall_data.get('_src_size', 0))}:{int(gfall_data.get('_src_mtime', 0))}".encode("ascii"))
            h.update(np.ascontiguousarray(abund.ratio_to_h[1:93], dtype=np.float64).tobytes())
            h.update(f"{float(vmicro_kms):.8f}:{float(T_min):.4f}:{float(T_max):.4f}:{float(logP_min):.4f}:{float(logP_max):.4f}:{len(wl_arr)}".encode("ascii"))
            h.update(wl_arr.tobytes())
            key = h.hexdigest()[:16]
            cache_path = os.path.join(cache_dir, f"atomic_os_cache_{key}.npz")
            if os.path.exists(cache_path):
                try:
                    with np.load(cache_path) as npz:
                        T_grid_c = np.ascontiguousarray(npz["T_grid"], dtype=np.float64)
                        logP_grid_c = np.ascontiguousarray(npz["logP_grid"], dtype=np.float64)
                        ln_k_c = np.ascontiguousarray(npz["ln_kappa_grid"], dtype=np.float32)
                        if ln_k_c.shape == (len(T_grid_c), len(logP_grid_c), len(wl_arr)):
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
        boltz_min = np.exp(-np.minimum(elow_all * (C2_CM_K / 22000.0), 100.0))
        score = line_ab * gf_all * boltz_min
        # Exclude Z=1 (H I) from gfall; handled via Stehle-Hutcheon (1999) + BPO (2000) + Griem + HM88
        mask = (wl_all >= wl_min) & (wl_all <= wl_max) & (z_all >= 2) & (line_ab > 0.0) & (score > 1.0e-13)

        line_wl = np.ascontiguousarray(wl_all[mask], dtype=np.float64)
        line_gf = np.ascontiguousarray(gf_all[mask], dtype=np.float64)
        line_z = np.ascontiguousarray(z_all[mask], dtype=np.int32)
        line_ion = np.ascontiguousarray(ion_all[mask], dtype=np.int32)
        line_elow = np.ascontiguousarray(elow_all[mask], dtype=np.float64)
        line_grad = np.ascontiguousarray(gfall_data["gam_rad"][mask], dtype=np.float64)
        line_gstark = np.ascontiguousarray(gfall_data["gam_stark"][mask], dtype=np.float64)
        line_gvdw = np.ascontiguousarray(gfall_data["gam_vdw"][mask], dtype=np.float64)

        T_grid = np.array([
            800.0, 1100.0, 1500.0, 2000.0, 2500.0, 3000.0, 3500.0, 4100.0, 4800.0,
            5600.0, 6600.0, 7800.0, 9200.0, 11000.0, 13500.0, 16500.0, 20500.0, 26000.0
        ], dtype=np.float64)
        logP_grid = np.linspace(logP_min, logP_max, 16, dtype=np.float64)

        nT, nP = len(T_grid), len(logP_grid)
        n_atom_grid = np.zeros((nT, nP, 93, 3), dtype=np.float64)
        n_e_grid = np.zeros((nT, nP), dtype=np.float64)
        n_6_grid = np.zeros((nT, nP), dtype=np.float64)
        cutoff_grid = np.zeros((nT, nP), dtype=np.float64)
        u_part_grid = np.ones((nT, 93, 3), dtype=np.float64)

        from .eos_chemistry import compute_atomic_partition_functions
        T_batch = np.repeat(T_grid, nP)
        P_batch = 10.0 ** np.tile(logP_grid, nT)
        if hasattr(eos, "solve_batch"):
            sts_batch = eos.solve_batch(T_batch, P_batch, with_thermo=False)
        else:
            sts_batch = [eos.solve(float(T_batch[m]), float(P_batch[m]), with_thermo=False) for m in range(len(T_batch))]

        for iT, T in enumerate(T_grid):
            U0, U1, U2 = compute_atomic_partition_functions(float(T))
            u_part_grid[iT, :, 0] = U0
            u_part_grid[iT, :, 1] = U1
            u_part_grid[iT, :, 2] = U2
            for iP in range(nP):
                st = sts_batch[iT * nP + iP]
                n_atom_grid[iT, iP] = st.n_atom
                n_e_grid[iT, iP] = st.n_e
                n_6_grid[iT, iP] = st.P_6 / (1.380649e-16 * T)
                # Cut off line wings below 1e-6 cm^2/g mass opacity (~1e-4 of continuum)
                cutoff_grid[iT, iP] = max(1.0e-22, 1.0e-6 * st.rho)

        print(f"[Atomic] Computing OS Voigt + SH99/BPO2000 H-line table for {len(line_wl):,} lines across {nT}x{nP} (T,P) grid...")
        kappa_heavy = _compute_atomic_grid_numba(
            wl_arr,
            line_wl,
            line_gf,
            line_z,
            line_ion,
            line_elow,
            line_grad,
            line_gstark,
            line_gvdw,
            np.ascontiguousarray(ATOMIC_WEIGHTS[:93], dtype=np.float64),
            T_grid,
            n_atom_grid,
            n_e_grid,
            n_6_grid,
            cutoff_grid,
            u_part_grid,
            vmicro_kms * 1.0e5,
        )
        sh = get_stehle_hutcheon_tables()
        kappa_h = _compute_hydrogen_grid_numba(
            wl_arr,
            T_grid,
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
        kappa_grid = kappa_heavy.astype(np.float64) + kappa_h
        ln_kappa_grid = np.log(np.maximum(kappa_grid, 1.0e-35)).astype(np.float32)
        if cache_path is not None:
            os.makedirs(cache_dir, exist_ok=True)
            tmp_path = cache_path + ".tmp.npz"
            np.savez(
                tmp_path,
                T_grid=T_grid,
                logP_grid=logP_grid,
                ln_kappa_grid=ln_kappa_grid,
            )
            os.replace(tmp_path, cache_path)
            print(f"[Atomic] Saved OS cache to {cache_path}")
        print(f"[Atomic] Table built in {time.time() - t0:.2f}s.")
        return cls(wl_grid_nm, T_grid, logP_grid, ln_kappa_grid)

    def evaluate(self, T: float, P_gas: float, lam_slice: Optional[slice] = None) -> np.ndarray:
        """Bilinear interpolation in (T, log10 P_gas) returning kappa_atom [cm^-1]."""
        lp = math.log10(max(P_gas, 1.0e-30))
        iT = int(np.searchsorted(self.T_grid, T)) - 1
        iT = max(0, min(iT, len(self.T_grid) - 2))
        wT = (T - self.T_grid[iT]) / (self.T_grid[iT + 1] - self.T_grid[iT])
        wT = max(0.0, min(1.0, wT))

        iP = int(np.searchsorted(self.logP_grid, lp)) - 1
        iP = max(0, min(iP, len(self.logP_grid) - 2))
        wP = (lp - self.logP_grid[iP]) / (self.logP_grid[iP + 1] - self.logP_grid[iP])
        wP = max(0.0, min(1.0, wP))

        sl = slice(None) if lam_slice is None else lam_slice
        ln_k = (
            (1.0 - wT) * (1.0 - wP) * self.ln_kappa_grid[iT, iP, sl]
            + wT * (1.0 - wP) * self.ln_kappa_grid[iT + 1, iP, sl]
            + (1.0 - wT) * wP * self.ln_kappa_grid[iT, iP + 1, sl]
            + wT * wP * self.ln_kappa_grid[iT + 1, iP + 1, sl]
        )
        return np.exp(ln_k)
