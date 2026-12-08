"""1D Spherical radiative transfer (Feautrier ray solver + ALI scattering + VEF linearizer)."""

from dataclasses import dataclass
import math
from typing import Optional, Tuple
import numpy as np

from .constants import C2_CM_K, C_LIGHT, H_PLANCK, PI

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


def build_wavelength_grid(
    wl_min_nm: float = 130.0,
    wl_max_nm: float = 50000.0,
    resolving_power: float = 10000.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build log-spaced opacity-sampling grid wl_nm and trapezoidal weights d_lam_cm."""
    n_lam = int(round(resolving_power * math.log(wl_max_nm / wl_min_nm))) + 1
    wl_nm = wl_min_nm * np.exp(np.arange(n_lam, dtype=np.float64) * (math.log(wl_max_nm / wl_min_nm) / (n_lam - 1)))
    d_lam_cm = compute_trapezoidal_weights_cm(wl_nm)
    return wl_nm, d_lam_cm


def compute_trapezoidal_weights_cm(wl_nm: np.ndarray) -> np.ndarray:
    """Trapezoidal integration weights in cm for wavelength array wl_nm [nm]."""
    wl_cm = wl_nm * 1.0e-7
    w = np.empty_like(wl_cm)
    w[0] = 0.5 * (wl_cm[1] - wl_cm[0])
    w[1:-1] = 0.5 * (wl_cm[2:] - wl_cm[:-2])
    w[-1] = 0.5 * (wl_cm[-1] - wl_cm[-2])
    return w


@njit(parallel=True)
def _planck_numba(wl_nm: np.ndarray, T: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    Nd = len(T)
    Nlam = len(wl_nm)
    B = np.empty((Nd, Nlam), dtype=np.float64)
    dBdT = np.empty((Nd, Nlam), dtype=np.float64)
    two_hc2 = 2.0 * H_PLANCK * (C_LIGHT ** 2)
    c2 = C2_CM_K
    for idx in prange(Nd * Nlam):
        k = idx // Nlam
        l = idx % Nlam
        tk = T[k]
        if tk < 100.0:
            tk = 100.0
        wl_cm = wl_nm[l] * 1.0e-7
        x = c2 / (wl_cm * tk)
        if x > 500.0:
            B[k, l] = 0.0
            dBdT[k, l] = 0.0
        else:
            ex = math.exp(x)
            ex_m1 = (ex - 1.0) if x > 1.0e-5 else (x + 0.5 * x * x)
            wl2 = wl_cm * wl_cm
            wl5 = wl2 * wl2 * wl_cm
            b_val = (two_hc2 / wl5) / ex_m1
            fac = (x * ex / ex_m1) if x > 1.0e-5 else (1.0 + 0.5 * x)
            B[k, l] = b_val
            dBdT[k, l] = b_val * fac / tk
    return B, dBdT


def planck_lambda_and_dBdT(wl_nm: np.ndarray, T: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return B_lambda(T) [erg/(cm^2 s sr cm)] and dB_lambda/dT for T shape (Nd,), wl_nm (Nlam,)."""
    if HAS_NUMBA and len(T) * len(wl_nm) >= 2048:
        return _planck_numba(np.ascontiguousarray(wl_nm, dtype=np.float64), np.ascontiguousarray(T, dtype=np.float64))
    wl_cm = (wl_nm * 1.0e-7)[None, :]
    T_col = np.maximum(T, 100.0)[:, None]
    x = C2_CM_K / (wl_cm * T_col)
    x_clip = np.minimum(x, 500.0)
    ex = np.exp(x_clip)
    ex_m1 = np.where(x_clip > 1.0e-5, ex - 1.0, x_clip + 0.5 * x_clip * x_clip)
    pref = 2.0 * H_PLANCK * (C_LIGHT ** 2) / (wl_cm ** 5)
    B = pref / ex_m1
    B = np.where(x > 500.0, 0.0, B)
    # dB/dT = B * x * exp(x) / (T * (exp(x) - 1))
    fac = np.where(x_clip > 1.0e-5, x_clip * ex / ex_m1, 1.0 + 0.5 * x_clip)
    dBdT = np.where(x > 500.0, 0.0, B * fac / T_col)
    return B, dBdT


def compute_rosseland_mean(
    kappa_vol: np.ndarray, sigma_vol: np.ndarray, rho: np.ndarray, dBdT: np.ndarray, d_lam_cm: np.ndarray
) -> np.ndarray:
    """Compute Rosseland mean mass opacity chi_Ross [cm^2 / g] for all layers (Nd,)."""
    chi_vol = np.maximum(kappa_vol + sigma_vol, 1.0e-35)
    num = np.sum((dBdT / chi_vol) * d_lam_cm[None, :], axis=1)
    den = np.sum(dBdT * d_lam_cm[None, :], axis=1)
    chi_vol_ross = den / np.maximum(num, 1.0e-300)
    return chi_vol_ross / np.maximum(rho, 1.0e-30)


@njit(inline="always")
def _solve_tridiag_inplace(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray, n: int):
    """Thomas algorithm in-place; solution returned in d[:n]."""
    for i in range(1, n):
        w = a[i] / b[i - 1]
        b[i] -= w * c[i - 1]
        d[i] -= w * d[i - 1]
    d[n - 1] /= b[n - 1]
    for i in range(n - 2, -1, -1):
        d[i] = (d[i] - c[i] * d[i + 1]) / b[i]


@njit(parallel=True)
def _spherical_feautrier_kernel(
    r: np.ndarray,           # (Nd,) descending: r[0] > ... > r[Nd-1]
    p_rays: np.ndarray,      # (Nray,) ascending impact parameters
    k_max_ray: np.ndarray,   # (Nray,) deepest shell index reached by ray
    is_core_ray: np.ndarray, # (Nray,) uint8 (1 if hits core, 0 if tangent)
    z_grid: np.ndarray,      # (Nray, Nd) path coordinate z >= 0
    mu_grid: np.ndarray,     # (Nd, Nray) cos(theta) = z / r
    mu_weights_J: np.ndarray,# (Nd, Nray) trapezoidal quadrature weights for int_0^1 (...) dmu
    mu_weights_K: np.ndarray,# (Nd, Nray) quadrature weights for int_0^1 mu^2 (...) dmu
    mu_weights_H_mid: np.ndarray, # (Nd-1, Nray) quadrature weights for int_0^1 mu (...) dmu at r_{k+1/2}
    mu_weights_H_surf: np.ndarray, # (Nray,) quadrature weights for int_0^1 mu (...) dmu at r_0
    kappa: np.ndarray,       # (Nd, Nlam) [cm^-1]
    sigma: np.ndarray,       # (Nd, Nlam) [cm^-1]
    B_lam: np.ndarray,       # (Nd, Nlam)
    dBdT_lam: np.ndarray,    # (Nd, Nlam)
    dT_dr_bot: float,        # (T_{Nd-1} - T_{Nd-2}) / (r_{Nd-2} - r_{Nd-1}) >= 0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Solve 1D spherical Feautrier transfer with ALI coherent scattering across all wavelengths."""
    Nd = len(r)
    Nlam = kappa.shape[1]
    Nray = len(p_rays)

    J_out = np.zeros((Nd, Nlam), dtype=np.float64)
    K_out = np.zeros((Nd, Nlam), dtype=np.float64)
    H_mid_out = np.zeros((Nd - 1, Nlam), dtype=np.float64)
    H_surf_out = np.zeros(Nlam, dtype=np.float64)
    H_layer_out = np.zeros((Nd, Nlam), dtype=np.float64)

    dz_grid = np.empty((Nray, Nd - 1), dtype=np.float64)
    for j in range(Nray):
        km = k_max_ray[j]
        for k in range(km):
            dz_grid[j, k] = z_grid[j, k] - z_grid[j, k + 1]

    n_chunks = min(128, max(1, Nlam))
    for ch in prange(n_chunks):
        l0 = (ch * Nlam) // n_chunks
        l1 = ((ch + 1) * Nlam) // n_chunks

        chi = np.empty(Nd, dtype=np.float64)
        eps = np.empty(Nd, dtype=np.float64)
        B_col = np.empty(Nd, dtype=np.float64)
        J_cur = np.empty(Nd, dtype=np.float64)
        S_col = np.empty(Nd, dtype=np.float64)
        J_fs = np.empty(Nd, dtype=np.float64)
        K_cur = np.empty(Nd, dtype=np.float64)
        H_mid = np.empty(Nd - 1, dtype=np.float64)
        a = np.empty(Nd, dtype=np.float64)
        b = np.empty(Nd, dtype=np.float64)
        c = np.empty(Nd, dtype=np.float64)
        d = np.empty(Nd, dtype=np.float64)
        dtau = np.empty(Nd, dtype=np.float64)
        lam_diag = np.empty(Nd, dtype=np.float64)
        e_plus = np.empty(Nd, dtype=np.float64)
        t_plus = np.empty(Nd, dtype=np.float64)
        ds_ray = np.empty(Nd, dtype=np.float64)
        sf_ray = np.empty(Nd, dtype=np.float64)

        dtau_all = np.empty((Nray, Nd), dtype=np.float64)
        w_all = np.empty((Nray, Nd), dtype=np.float64)
        inv_b_all = np.empty((Nray, Nd), dtype=np.float64)
        c_all = np.empty((Nray, Nd), dtype=np.float64)

        for lam_i in range(l0, l1):
            max_scat = 0.0
            for k in range(Nd):
                kk = kappa[k, lam_i]
                ss = sigma[k, lam_i]
                cc = kk + ss
                if cc < 1.0e-35:
                    cc = 1.0e-35
                chi[k] = cc
                ep = kk / cc
                eps[k] = ep
                if 1.0 - ep > max_scat:
                    max_scat = 1.0 - ep
                bk = B_lam[k, lam_i]
                B_col[k] = bk
                J_cur[k] = bk

            # Radial optical depth step at inner core for diffusion BC
            dtau_rad_bot = 0.5 * (chi[Nd - 2] + chi[Nd - 1]) * (r[Nd - 2] - r[Nd - 1])
            if dtau_rad_bot < 1.0e-8:
                dtau_rad_bot = 1.0e-8
            dB_dtau_bot = (B_col[Nd - 1] - B_col[Nd - 2]) / dtau_rad_bot
            if dB_dtau_bot < 0.0:
                dB_dtau_bot = dBdT_lam[Nd - 1, lam_i] * dT_dr_bot / chi[Nd - 1]

            H_surf = 0.0
            n_scat_iter = 60 if max_scat > 1.0e-3 else 1
            for k in range(Nd):
                lam_diag[k] = 0.0

            for sc_it in range(n_scat_iter):
                for k in range(Nd):
                    S_col[k] = eps[k] * B_col[k] + (1.0 - eps[k]) * J_cur[k]
                    J_fs[k] = 0.0
                    K_cur[k] = 0.0
                for k in range(Nd - 1):
                    H_mid[k] = 0.0
                H_surf = 0.0

                for j in range(Nray):
                    Kmax = k_max_ray[j]
                    if Kmax < 1:
                        continue

                    if n_scat_iter == 1:
                        for k in range(Kmax):
                            dt = 0.5 * (chi[k] + chi[k + 1]) * dz_grid[j, k]
                            if dt < 1.0e-7:
                                dt = 1.0e-7
                            dtau[k] = dt

                        dt0 = dtau[0]
                        a[0] = 0.0
                        b[0] = 1.0 + dt0 + 0.5 * dt0 * dt0
                        c[0] = -1.0
                        d[0] = 0.5 * dt0 * dt0 * S_col[0]

                        for k in range(1, Kmax):
                            dtm = dtau[k - 1]
                            dtp = dtau[k]
                            dtavg = 0.5 * (dtm + dtp)
                            am = -1.0 / dtm
                            cp = -1.0 / dtp
                            a[k] = am
                            c[k] = cp
                            b[k] = dtavg - am - cp
                            d[k] = dtavg * S_col[k]

                        dtL = dtau[Kmax - 1]
                        if is_core_ray[j] == 1:
                            mu_bot = mu_grid[Kmax, j]
                            I_plus_bot = B_col[Kmax] + mu_bot * dB_dtau_bot
                            a[Kmax] = -1.0
                            b[Kmax] = 1.0 + dtL + 0.5 * dtL * dtL
                            c[Kmax] = 0.0
                            d[Kmax] = 0.5 * dtL * dtL * S_col[Kmax] + dtL * I_plus_bot
                        else:
                            a[Kmax] = -1.0
                            b[Kmax] = 1.0 + 0.5 * dtL * dtL
                            c[Kmax] = 0.0
                            d[Kmax] = 0.5 * dtL * dtL * S_col[Kmax]

                        _solve_tridiag_inplace(a, b, c, d, Kmax + 1)

                        H_surf += mu_weights_H_surf[j] * d[0]
                        for k in range(Kmax + 1):
                            J_fs[k] += mu_weights_J[k, j] * d[k]
                            K_cur[k] += mu_weights_K[k, j] * d[k]
                        for k in range(Kmax):
                            H_mid[k] += mu_weights_H_mid[k, j] * ((d[k + 1] - d[k]) / dtau[k])
                    elif sc_it == 0:
                        for k in range(Kmax):
                            dt = 0.5 * (chi[k] + chi[k + 1]) * dz_grid[j, k]
                            if dt < 1.0e-7:
                                dt = 1.0e-7
                            dtau_all[j, k] = dt

                        dt0 = dtau_all[j, 0]
                        a[0] = 0.0
                        b[0] = 1.0 + dt0 + 0.5 * dt0 * dt0
                        c[0] = -1.0
                        d[0] = 0.5 * dt0 * dt0 * S_col[0]

                        for k in range(1, Kmax):
                            dtm = dtau_all[j, k - 1]
                            dtp = dtau_all[j, k]
                            dtavg = 0.5 * (dtm + dtp)
                            am = -1.0 / dtm
                            cp = -1.0 / dtp
                            a[k] = am
                            c[k] = cp
                            b[k] = dtavg - am - cp
                            d[k] = dtavg * S_col[k]

                        dtL = dtau_all[j, Kmax - 1]
                        if is_core_ray[j] == 1:
                            mu_bot = mu_grid[Kmax, j]
                            I_plus_bot = B_col[Kmax] + mu_bot * dB_dtau_bot
                            a[Kmax] = -1.0
                            b[Kmax] = 1.0 + dtL + 0.5 * dtL * dtL
                            c[Kmax] = 0.0
                            d[Kmax] = 0.5 * dtL * dtL * S_col[Kmax] + dtL * I_plus_bot
                        else:
                            a[Kmax] = -1.0
                            b[Kmax] = 1.0 + 0.5 * dtL * dtL
                            c[Kmax] = 0.0
                            d[Kmax] = 0.5 * dtL * dtL * S_col[Kmax]

                        # Exact Rybicki-Hummer (1991) symmetric M-matrix diagonal of Lambda* (zero subtraction)
                        ds_ray[0] = 1.0 + 0.5 * dt0
                        sf_ray[0] = 0.5 * dt0
                        for k in range(1, Kmax):
                            dk = 0.5 * (dtau_all[j, k - 1] + dtau_all[j, k])
                            ds_ray[k] = dk
                            sf_ray[k] = dk
                        ds_ray[Kmax] = (1.0 + 0.5 * dtL) if is_core_ray[j] == 1 else (0.5 * dtL)
                        sf_ray[Kmax] = 0.5 * dtL

                        t_plus[0] = 0.0
                        e_plus[0] = ds_ray[0]
                        for k in range(1, Kmax + 1):
                            Kk = 1.0 / dtau_all[j, k - 1]
                            ep_prev = e_plus[k - 1]
                            tp_k = Kk * ep_prev / (ep_prev + Kk)
                            t_plus[k] = tp_k
                            e_plus[k] = ds_ray[k] + tp_k

                        t_m = 0.0
                        e_m = ds_ray[Kmax]
                        lam_diag[Kmax] += mu_weights_J[Kmax, j] * (sf_ray[Kmax] / (ds_ray[Kmax] + t_plus[Kmax]))
                        for k in range(Kmax - 1, -1, -1):
                            Kk = 1.0 / dtau_all[j, k]
                            t_m = Kk * e_m / (e_m + Kk)
                            e_m = ds_ray[k] + t_m
                            lam_diag[k] += mu_weights_J[k, j] * (sf_ray[k] / (ds_ray[k] + t_plus[k] + t_m))

                        inv_b0 = 1.0 / b[0]
                        inv_b_all[j, 0] = inv_b0
                        c_all[j, 0] = c[0]
                        for i in range(1, Kmax + 1):
                            w = a[i] * inv_b_all[j, i - 1]
                            w_all[j, i] = w
                            bi = b[i] - w * c[i - 1]
                            inv_bi = 1.0 / bi
                            inv_b_all[j, i] = inv_bi
                            c_all[j, i] = c[i]
                            d[i] -= w * d[i - 1]
                        d[Kmax] *= inv_b_all[j, Kmax]
                        for i in range(Kmax - 1, -1, -1):
                            d[i] = (d[i] - c[i] * d[i + 1]) * inv_b_all[j, i]

                        H_surf += mu_weights_H_surf[j] * d[0]
                        for k in range(Kmax + 1):
                            J_fs[k] += mu_weights_J[k, j] * d[k]
                            K_cur[k] += mu_weights_K[k, j] * d[k]
                        for k in range(Kmax):
                            H_mid[k] += mu_weights_H_mid[k, j] * ((d[k + 1] - d[k]) / dtau_all[j, k])
                    else:
                        dt0 = dtau_all[j, 0]
                        d[0] = 0.5 * dt0 * dt0 * S_col[0]
                        for k in range(1, Kmax):
                            d[k] = 0.5 * (dtau_all[j, k - 1] + dtau_all[j, k]) * S_col[k]
                        dtL = dtau_all[j, Kmax - 1]
                        if is_core_ray[j] == 1:
                            mu_bot = mu_grid[Kmax, j]
                            I_plus_bot = B_col[Kmax] + mu_bot * dB_dtau_bot
                            d[Kmax] = 0.5 * dtL * dtL * S_col[Kmax] + dtL * I_plus_bot
                        else:
                            d[Kmax] = 0.5 * dtL * dtL * S_col[Kmax]

                        for i in range(1, Kmax + 1):
                            d[i] -= w_all[j, i] * d[i - 1]
                        d[Kmax] *= inv_b_all[j, Kmax]
                        for i in range(Kmax - 1, -1, -1):
                            d[i] = (d[i] - c_all[j, i] * d[i + 1]) * inv_b_all[j, i]

                        H_surf += mu_weights_H_surf[j] * d[0]
                        for k in range(Kmax + 1):
                            J_fs[k] += mu_weights_J[k, j] * d[k]
                            K_cur[k] += mu_weights_K[k, j] * d[k]
                        for k in range(Kmax):
                            H_mid[k] += mu_weights_H_mid[k, j] * ((d[k + 1] - d[k]) / dtau_all[j, k])

                if n_scat_iter == 1:
                    for k in range(Nd):
                        J_cur[k] = J_fs[k]
                    break

                max_rel = 0.0
                for k in range(Nd):
                    dJ = J_fs[k] - J_cur[k]
                    ld = lam_diag[k]
                    if ld > 0.999999:
                        ld = 0.999999
                    min_den = eps[k] if eps[k] > 1.0e-6 else 1.0e-6
                    denom = 1.0 - (1.0 - eps[k]) * ld
                    if denom < min_den:
                        denom = min_den
                    J_new_k = J_cur[k] + dJ / denom
                    if J_new_k < 0.0:
                        J_new_k = 0.5 * J_fs[k]
                    rel = abs(J_new_k - J_cur[k]) / max(abs(J_new_k), 1.0e-300)
                    if rel > max_rel:
                        max_rel = rel
                    J_cur[k] = J_new_k
                if (max_rel < 1.0e-5 and sc_it >= 1) or (sc_it == n_scat_iter - 1):
                    for k in range(Nd):
                        J_cur[k] = J_fs[k]
                    break

            H_layer_out[0, lam_i] = H_surf
            for k in range(1, Nd - 1):
                H_layer_out[k, lam_i] = 0.5 * (H_mid[k - 1] + H_mid[k])
            H_layer_out[Nd - 1, lam_i] = H_mid[Nd - 2]

            for k in range(Nd):
                J_out[k, lam_i] = J_cur[k]
                K_out[k, lam_i] = K_cur[k]
            for k in range(Nd - 1):
                H_mid_out[k, lam_i] = H_mid[k]
            H_surf_out[lam_i] = H_surf

    return J_out, K_out, H_mid_out, H_surf_out, H_layer_out


@njit(parallel=True)
def _build_vef_jacobian_numba(
    r: np.ndarray,           # (Nd,)
    R1: float,
    Teff: float,
    k_switch: int,           # divergence rows 0..k_switch, flux rows m=k_switch..Nd-2
    kappa: np.ndarray,       # (Nd, Nlam)
    sigma: np.ndarray,       # (Nd, Nlam)
    B_lam: np.ndarray,       # (Nd, Nlam)
    dBdT_lam: np.ndarray,    # (Nd, Nlam)
    dln_chi_dT: np.ndarray,  # (Nd, Nlam) local sensitivity d ln(chi_lam/chi_ross) / dT
    J_lam: np.ndarray,       # (Nd, Nlam)
    K_lam: np.ndarray,       # (Nd, Nlam)
    H_surf_lam: np.ndarray,  # (Nlam,)
    d_lam_cm: np.ndarray,    # (Nlam,)
    q_rad_norm: np.ndarray,  # (Nd,) denominator 4*pi*int kappa*B dlam
    sigma_sb: float,
) -> np.ndarray:
    """Assemble exact Nd x Nd radiative Jacobian dR_rad / dT using monochromatic spherical VEFs."""
    Nd = len(r)
    Nlam = kappa.shape[1]
    four_pi = 4.0 * PI
    flux_target = sigma_sb * (Teff ** 4)

    has_dln = (dln_chi_dT.shape[0] == Nd and dln_chi_dT.shape[1] == Nlam)

    # Precompute midpoint radii and shell thicknesses
    r_mid = np.empty(Nd - 1, dtype=np.float64)
    dr_mid = np.empty(Nd - 1, dtype=np.float64)
    for k in range(Nd - 1):
        r_mid[k] = 0.5 * (r[k] + r[k + 1])
        dr_mid[k] = max(r[k] - r[k + 1], 1.0)

    dr_cell = np.empty(Nd, dtype=np.float64)
    dr_cell[0] = 0.5 * dr_mid[0]
    for k in range(1, Nd - 1):
        dr_cell[k] = 0.5 * (dr_mid[k - 1] + dr_mid[k])
    dr_cell[Nd - 1] = 0.5 * dr_mid[Nd - 2]

    vol_cell = np.empty(Nd, dtype=np.float64)
    for k in range(Nd):
        vol_cell[k] = r[k] * r[k] * dr_cell[k]

    flux_geom = np.empty(Nd - 1, dtype=np.float64)
    for m in range(k_switch, Nd - 1):
        flux_geom[m] = ((r_mid[m] / R1) ** 2) * four_pi / flux_target

    # Parallel accumulation by splitting wavelengths into n_chunks blocks
    n_chunks = min(64, max(1, Nlam))
    jac_chunks = np.zeros((n_chunks, Nd, Nd), dtype=np.float64)
    x_bot = 0.5 / dr_cell[Nd - 1]

    for ch in prange(n_chunks):
        l0 = (ch * Nlam) // n_chunks
        l1 = ((ch + 1) * Nlam) // n_chunks
        local_jac = np.zeros((Nd, Nd), dtype=np.float64)

        f_edd = np.empty(Nd, dtype=np.float64)
        q_sph = np.empty(Nd, dtype=np.float64)
        qf = np.empty(Nd, dtype=np.float64)
        cond_arr = np.empty(Nd, dtype=np.float64)
        d_tilde = np.empty(Nd, dtype=np.float64)
        t_plus = np.empty(Nd, dtype=np.float64)
        e_plus = np.empty(Nd, dtype=np.float64)
        U_up = np.empty(Nd, dtype=np.float64)
        D_dn = np.empty(Nd, dtype=np.float64)
        diag_inv = np.empty(Nd, dtype=np.float64)
        fac_div = np.empty(Nd, dtype=np.float64)
        h_coeff = np.empty(Nd, dtype=np.float64)

        for lam_i in range(l0, l1):
            w_lam = d_lam_cm[lam_i]
            # Eddington factor f = K/J and surface h0 = H0/J0
            for k in range(Nd):
                Jk = J_lam[k, lam_i]
                fk = K_lam[k, lam_i] / Jk if Jk > 1.0e-300 else (1.0 / 3.0)
                if fk < 0.08:
                    fk = 0.08
                elif fk > 0.999:
                    fk = 0.999
                f_edd[k] = fk

            J0 = J_lam[0, lam_i]
            h0 = H_surf_lam[lam_i] / J0 if J0 > 1.0e-300 else 0.5
            if h0 < 0.1:
                h0 = 0.1
            elif h0 > 1.0:
                h0 = 1.0

            # Auer (1971) sphericity factor q(r): d ln q / dr = (3f - 1)/(r f), normalized at R1
            q_sph[Nd - 1] = 1.0
            for k in range(Nd - 2, -1, -1):
                fk_m = 0.5 * (f_edd[k] + f_edd[k + 1])
                dlnq = ((3.0 * fk_m - 1.0) / (r_mid[k] * fk_m)) * dr_mid[k]
                if dlnq > 20.0:
                    dlnq = 20.0
                elif dlnq < -20.0:
                    dlnq = -20.0
                q_sph[k] = q_sph[k + 1] * math.exp(dlnq)

            for k in range(Nd):
                qf[k] = q_sph[k] * f_edd[k]

            for k in range(Nd - 1):
                chi_m = 0.5 * (kappa[k, lam_i] + sigma[k, lam_i] + kappa[k + 1, lam_i] + sigma[k + 1, lam_i])
                if chi_m < 1.0e-35:
                    chi_m = 1.0e-35
                q_m = 0.5 * (q_sph[k] + q_sph[k + 1])
                cond = (r_mid[k] * r_mid[k]) / (q_m * chi_m * dr_mid[k])
                cond_arr[k] = cond
                if k >= k_switch:
                    h_coeff[k] = (flux_geom[k] * w_lam) / (q_m * chi_m * dr_mid[k])

            for k in range(Nd):
                kap_k = kappa[k, lam_i]
                dk_op = kap_k if kap_k > 1.0e-35 else 1.0e-35
                if k == 0:
                    dk_op += h0 / dr_cell[0]
                if k == Nd - 1:
                    dk_op += x_bot
                d_tilde[k] = (vol_cell[k] / qf[k]) * dk_op
                if k <= k_switch:
                    fd = four_pi * kap_k * w_lam / q_rad_norm[k]
                    fac_div[k] = fd
                    local_jac[k, k] += fd * dBdT_lam[k, lam_i]
                    if has_dln and dln_chi_dT[k, lam_i] != 0.0:
                        local_jac[k, k] += fd * dln_chi_dT[k, lam_i] * (B_lam[k, lam_i] - J_lam[k, lam_i])

            # Zero-subtraction symmetric M-matrix Green's function (no optically-thin cancellation)
            t_plus[0] = 0.0
            e_plus[0] = d_tilde[0]
            for i in range(1, Nd):
                Kk = cond_arr[i - 1]
                ep_prev = e_plus[i - 1]
                tp_i = Kk * ep_prev / (ep_prev + Kk)
                t_plus[i] = tp_i
                e_plus[i] = d_tilde[i] + tp_i
            for i in range(Nd - 1):
                Kk = cond_arr[i]
                U_up[i] = -(qf[i + 1] / qf[i]) * (Kk / (e_plus[i] + Kk))

            e_m = d_tilde[Nd - 1]
            diag_inv[Nd - 1] = vol_cell[Nd - 1] / (qf[Nd - 1] * (d_tilde[Nd - 1] + t_plus[Nd - 1]))
            for i in range(Nd - 2, -1, -1):
                Kk = cond_arr[i]
                D_dn[i + 1] = -(qf[i] / qf[i + 1]) * (Kk / (e_m + Kk))
                t_m = Kk * e_m / (e_m + Kk)
                e_m = d_tilde[i] + t_m
                diag_inv[i] = vol_cell[i] / (qf[i] * (d_tilde[i] + t_plus[i] + t_m))

            # Exact O(Nd) column-by-column Green's function accumulation into local_jac[:, j]
            for j in range(Nd):
                db_j = dBdT_lam[j, lam_i]
                rhs_j = kappa[j, lam_i] * db_j
                if j == Nd - 1:
                    rhs_j += x_bot * db_j
                if rhs_j <= 0.0:
                    continue

                g_jj = diag_inv[j] * rhs_j
                if j <= k_switch:
                    local_jac[j, j] -= fac_div[j] * g_jj
                if j >= k_switch and j < Nd - 1:
                    local_jac[j + 1, j] -= h_coeff[j] * qf[j] * g_jj
                if j - 1 >= k_switch and j > 0:
                    local_jac[j, j] += h_coeff[j - 1] * qf[j] * g_jj

                # Upward sweep i = j-1 .. 0
                g_cur = g_jj
                for i in range(j - 1, -1, -1):
                    g_cur = -U_up[i] * g_cur
                    if g_cur == 0.0:
                        break
                    if i <= k_switch:
                        local_jac[i, j] -= fac_div[i] * g_cur
                    if i >= k_switch:
                        # contributes as k = i (m = i) and as k+1 = i (m = i-1)
                        local_jac[i + 1, j] -= h_coeff[i] * qf[i] * g_cur
                    if i - 1 >= k_switch:
                        local_jac[i, j] += h_coeff[i - 1] * qf[i] * g_cur

                # Downward sweep i = j+1 .. Nd-1
                g_cur = g_jj
                for i in range(j + 1, Nd):
                    g_cur = -D_dn[i] * g_cur
                    if g_cur == 0.0:
                        break
                    if i <= k_switch:
                        local_jac[i, j] -= fac_div[i] * g_cur
                    if i < Nd - 1 and i >= k_switch:
                        local_jac[i + 1, j] -= h_coeff[i] * qf[i] * g_cur
                    if i - 1 >= k_switch:
                        local_jac[i, j] += h_coeff[i - 1] * qf[i] * g_cur

        for i in range(Nd):
            for j in range(Nd):
                jac_chunks[ch, i, j] = local_jac[i, j]

    jac_tot = np.zeros((Nd, Nd), dtype=np.float64)
    for ch in range(n_chunks):
        jac_tot += jac_chunks[ch]
    return jac_tot


@dataclass
class RTResult:
    """Output of 1D spherical radiative transfer across all OS wavelengths."""

    J_lam: np.ndarray        # (Nd, Nlam)
    K_lam: np.ndarray        # (Nd, Nlam)
    H_mid_lam: np.ndarray    # (Nd-1, Nlam)
    H_surf_lam: np.ndarray   # (Nlam,)
    F_rad_mid: np.ndarray    # (Nd-1,) bolometric radiative flux [erg/(cm^2 s)] at shell midpoints
    F_rad_surf: float        # bolometric surface flux at r_0
    q_rad: np.ndarray        # (Nd,) 4*pi*int kappa*J dlam
    q_thermal: np.ndarray    # (Nd,) 4*pi*int kappa*B dlam
    g_rad: np.ndarray        # (Nd,) radiative acceleration [cm / s^2]
    pradk: float             # (4*pi/c) * int K_0 dlam [dyn / cm^2]
    P_rad: np.ndarray        # (Nd,) (4*pi/c) * int K_lam dlam [dyn / cm^2]


def _build_spherical_rays(r: np.ndarray, n_core: int = 12):
    """Construct core + tangent impact parameters and angular quadrature weights."""
    Nd = len(r)
    r_core = r[Nd - 1]
    # Gauss-Legendre on mu in (0, 1] for core rays
    nodes, _ = np.polynomial.legendre.leggauss(n_core)
    mu_core = 0.5 * (nodes + 1.0)
    mu_core = np.sort(mu_core)[::-1]  # descending: 1 -> 0
    p_core = r_core * np.sqrt(np.maximum(1.0 - mu_core * mu_core, 0.0))

    # Tangent rays touching shells k = Nd-1 down to k = 1 (reverse order -> ascending p!)
    p_tan = r[Nd - 1 : 0 : -1].copy()
    p_rays = np.concatenate([p_core, p_tan])
    Nray = len(p_rays)

    is_core = np.zeros(Nray, dtype=np.uint8)
    is_core[:n_core] = 1

    k_max_ray = np.empty(Nray, dtype=np.int32)
    k_max_ray[:n_core] = Nd - 1
    for m in range(Nd - 1):
        # p_tan[0] = r[Nd-1], p_tan[1] = r[Nd-2], ...
        k_max_ray[n_core + m] = (Nd - 1) - m

    z_grid = np.zeros((Nray, Nd), dtype=np.float64)
    mu_grid = np.zeros((Nd, Nray), dtype=np.float64)
    for j in range(Nray):
        km = k_max_ray[j]
        pj = p_rays[j]
        for k in range(km + 1):
            val = r[k] * r[k] - pj * pj
            zk = math.sqrt(val) if val > 0.0 else 0.0
            z_grid[j, k] = zk
            mu_grid[k, j] = zk / r[k]

    # Exact piecewise-linear angular quadrature weights on mu in [0, 1] at each shell k
    mu_weights_J = np.zeros((Nd, Nray), dtype=np.float64)
    mu_weights_K = np.zeros((Nd, Nray), dtype=np.float64)
    mu_weights_H_surf = np.zeros(Nray, dtype=np.float64)

    def _pwl_weights(mus: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        m_len = len(mus)
        w0 = np.zeros(m_len, dtype=np.float64)
        w1 = np.zeros(m_len, dtype=np.float64)
        w2 = np.zeros(m_len, dtype=np.float64)
        if m_len == 0:
            return w0, w1, w2
        if mus[0] < 1.0:
            a, b = 1.0, float(mus[0])
            w0[0] += a - b
            w1[0] += 0.5 * (a * a - b * b)
            w2[0] += (a * a * a - b * b * b) / 3.0
        for ii in range(m_len - 1):
            a = float(mus[ii])
            b = float(mus[ii + 1])
            d = a - b
            if d <= 0.0:
                continue
            w0[ii] += 0.5 * d
            w0[ii + 1] += 0.5 * d
            w1[ii] += (d / 6.0) * (2.0 * a + b)
            w1[ii + 1] += (d / 6.0) * (a + 2.0 * b)
            w2[ii] += (d / 12.0) * (3.0 * a * a + 2.0 * a * b + b * b)
            w2[ii + 1] += (d / 12.0) * (a * a + 2.0 * a * b + 3.0 * b * b)
        if mus[-1] > 0.0:
            a, b = float(mus[-1]), 0.0
            w0[-1] += a - b
            w1[-1] += 0.5 * (a * a - b * b)
            w2[-1] += (a * a * a - b * b * b) / 3.0
        return w0, w1, w2

    for k in range(Nd):
        active = [j for j in range(Nray) if k <= k_max_ray[j]]
        mus = np.array([mu_grid[k, j] for j in active], dtype=np.float64)
        w0, w1, w2 = _pwl_weights(mus)
        for idx_a, j in enumerate(active):
            mu_weights_J[k, j] = w0[idx_a]
            mu_weights_K[k, j] = w2[idx_a]
            if k == 0:
                mu_weights_H_surf[j] = w1[idx_a]

    # Midpoint weights for H_{k+1/2} = int_0^1 mu * h(mu) dmu
    mu_weights_H_mid = np.zeros((Nd - 1, Nray), dtype=np.float64)
    for k in range(Nd - 1):
        active = [j for j in range(Nray) if k + 1 <= k_max_ray[j]]
        mus = np.array([0.5 * (mu_grid[k, j] + mu_grid[k + 1, j]) for j in active], dtype=np.float64)
        _, w1, _ = _pwl_weights(mus)
        for idx_a, j in enumerate(active):
            mu_weights_H_mid[k, j] = w1[idx_a]

    return p_rays, k_max_ray, is_core, z_grid, mu_grid, mu_weights_J, mu_weights_K, mu_weights_H_mid, mu_weights_H_surf


def solve_spherical_rt(
    r: np.ndarray,
    T: np.ndarray,
    rho: np.ndarray,
    wl_nm: np.ndarray,
    d_lam_cm: np.ndarray,
    kappa: np.ndarray,
    sigma: np.ndarray,
    B_lam: Optional[np.ndarray] = None,
    dBdT_lam: Optional[np.ndarray] = None,
) -> RTResult:
    """Solve 1D spherical LTE + coherent scattering radiative transfer on all OS wavelengths."""
    Nd = len(r)
    if B_lam is None or dBdT_lam is None:
        B_lam, dBdT_lam = planck_lambda_and_dBdT(wl_nm, T)
    p_rays, k_max_ray, is_core, z_grid, mu_grid, wJ, wK, wH, wHs = _build_spherical_rays(r, n_core=12)
    dT_dr_bot = max((T[Nd - 1] - T[Nd - 2]) / max(r[Nd - 2] - r[Nd - 1], 1.0), 0.0)

    J_lam, K_lam, H_mid_lam, H_surf_lam, H_layer_lam = _spherical_feautrier_kernel(
        np.ascontiguousarray(r, dtype=np.float64),
        p_rays,
        k_max_ray,
        is_core,
        z_grid,
        mu_grid,
        wJ,
        wK,
        wH,
        wHs,
        np.ascontiguousarray(kappa, dtype=np.float64),
        np.ascontiguousarray(sigma, dtype=np.float64),
        np.ascontiguousarray(B_lam, dtype=np.float64),
        np.ascontiguousarray(dBdT_lam, dtype=np.float64),
        float(dT_dr_bot),
    )

    four_pi = 4.0 * PI
    F_rad_mid = four_pi * (H_mid_lam @ d_lam_cm)
    F_rad_surf = float(four_pi * np.dot(H_surf_lam, d_lam_cm))
    q_rad = four_pi * np.sum(kappa * J_lam * d_lam_cm[None, :], axis=1)
    q_thermal = four_pi * np.sum(kappa * B_lam * d_lam_cm[None, :], axis=1)

    chi = kappa + sigma
    g_rad = (four_pi / (np.maximum(rho, 1.0e-30) * C_LIGHT)) * np.sum(chi * H_layer_lam * d_lam_cm[None, :], axis=1)
    P_rad = (four_pi / C_LIGHT) * (K_lam @ d_lam_cm)
    pradk = float(P_rad[0])

    return RTResult(
        J_lam=J_lam,
        K_lam=K_lam,
        H_mid_lam=H_mid_lam,
        H_surf_lam=H_surf_lam,
        F_rad_mid=F_rad_mid,
        F_rad_surf=F_rad_surf,
        q_rad=q_rad,
        q_thermal=q_thermal,
        g_rad=g_rad,
        pradk=pradk,
        P_rad=P_rad,
    )
