"""Modern continuous absorption and isotropic scattering opacities.

Combines:
  - McLaughlin et al. (2017) R-matrix H- bound-free & John (1988) H- free-free
  - Nahar (2021) H I bound-free (n = 1..40) + Hummer & Mihalas (1988) level dissolution
  - van Hoof et al. (2014) exact positive-ion (H+, He+, M+) free-free Gaunt factors
  - Stancil (1994) H2+ bound-free and free-free
  - NORAD (Fe I, C I, Si I) + NIST-shifted TOPbase (Na I, Mg I, Al I, S I, Ca I) + Verner (1996) metal bf
  - HITRAN (Abel+ 2011; Gustafsson & Frommhold 2011) + Borysow (1997, 2002) CIA
  - H2- and He- free-free
  - Colgan et al. (2016) H I / He I Rayleigh, Dalgarno & Williams (1962) H2 Rayleigh, Thomson e-
"""

import math
from typing import Tuple
import numpy as np

from .atomic_opacity import hummer_mihalas_w_numba
from .constants import C2_CM_K, C_LIGHT, EV_TO_ERG, H_PLANCK, K_BOLTZ, RYD_EV, SIGMA_THOMSON
from .eos_chemistry import EOSState, compute_atomic_partition_functions
from .modern_physics_data import TOPBASE_SPECS, VERNER_SPECS, evaluate_continuum_channels_at_wl

_HM_FF_GT_03645 = np.array([
    [   0.0000,  2483.3460, -3449.8890,  2200.0400, -696.2710,   88.2830],
    [   0.0000,   285.8270, -1158.3820,  2427.7190, -1841.4000, 444.5170],
    [   0.0000, -2054.2910,  8746.5230, -13651.1050, 8624.9700, -1863.8640],
    [   0.0000,  2827.7760, -11485.6320, 16755.5240, -10051.5300, 2095.2880],
    [   0.0000, -1341.5370,  5303.6090,  -7510.4940,  4400.0670, -901.7880],
    [   0.0000,   208.9520,  -812.9390,   1132.7380,  -655.0200,  132.9850],
], dtype=np.float64)

_HM_FF_SHORT = np.array([
    [ 518.1021,  473.2636,  -482.2089,   115.5291,   0.0, 0.0],
    [-734.8666, 1443.4137,  -737.1616,   169.6374,   0.0, 0.0],
    [1021.1775, -1977.3395, 1096.8827,  -245.6490,   0.0, 0.0],
    [-479.0721,  922.3575,  -521.1341,   114.2430,   0.0, 0.0],
    [  93.1373, -178.9275,   101.7963,   -21.9972,   0.0, 0.0],
    [  -6.4285,   12.3600,    -7.0571,     1.5097,   0.0, 0.0],
], dtype=np.float64)


def _h_minus_ff(wl_um: np.ndarray, T: float, n_h1: float, P_e: float) -> np.ndarray:
    """H- free-free linear absorption coefficient [cm^-1] (John 1988)."""
    if n_h1 <= 0.0 or P_e <= 0.0:
        return np.zeros_like(wl_um)
    theta = 5040.0 / max(T, 500.0)
    th_pows = np.array([theta ** ((n + 1) * 0.5) for n in range(1, 7)], dtype=np.float64)

    k_ff = np.zeros_like(wl_um)
    m_long = wl_um > 0.3645
    if np.any(m_long):
        lam = wl_um[m_long]
        inv_l2 = 1.0 / (lam * lam)
        lam_pows = np.vstack([lam * lam, np.ones_like(lam), inv_l2, inv_l2 ** 2, inv_l2 ** 3, inv_l2 ** 4])
        c_lam = _HM_FF_GT_03645 @ th_pows
        k_ff[m_long] = 1.0e-29 * np.maximum(c_lam @ lam_pows, 0.0)

    m_short = ~m_long
    if np.any(m_short):
        lam = np.maximum(wl_um[m_short], 0.1823)
        inv_l2 = 1.0 / (lam * lam)
        lam_pows = np.vstack([lam * lam, np.ones_like(lam), inv_l2, inv_l2 ** 2, inv_l2 ** 3, inv_l2 ** 4])
        c_lam = _HM_FF_SHORT @ th_pows
        k_ff[m_short] = 1.0e-29 * np.maximum(c_lam @ lam_pows, 0.0)

    return n_h1 * P_e * k_ff


def _h2_minus_ff(wl_um: np.ndarray, T: float, n_h2: float, P_e: float) -> np.ndarray:
    """H2- free-free absorption [cm^-1] (Somerville 1964 / John 1978)."""
    if n_h2 <= 0.0 or P_e <= 0.0:
        return np.zeros_like(wl_um)
    theta = 5040.0 / max(T, 500.0)
    lam = np.clip(wl_um, 0.25, 40.0)
    lam2 = lam * lam
    k_ff = np.maximum((4.8e-29 * theta + 1.1e-28 * (theta ** 1.5)) * lam2 / (1.0 + 0.02 * lam2), 0.0)
    return n_h2 * P_e * k_ff


def _he_minus_ff(wl_um: np.ndarray, T: float, n_he1: float, P_e: float) -> np.ndarray:
    """He- free-free absorption [cm^-1] (John 1994 approximate analytical form)."""
    if n_he1 <= 0.0 or P_e <= 0.0:
        return np.zeros_like(wl_um)
    theta = 5040.0 / max(T, 500.0)
    lam = np.maximum(wl_um, 0.2)
    k_ff = 2.0e-29 * (lam * lam) * (theta ** 1.15) * (1.0 + 0.15 * theta)
    return n_he1 * P_e * k_ff


def _hi_dissolved_redward(wl_nm: np.ndarray, T: float, n_h1: float, n_he1: float, n_e: float, u_h1: float) -> np.ndarray:
    """Hummer & Mihalas (1988) redward dissolved bound-free tail at Balmer & Paschen jumps."""
    out = np.zeros_like(wl_nm, dtype=np.float64)
    if n_h1 <= 0.0:
        return out
    kT_ev = (K_BOLTZ * max(T, 100.0)) / EV_TO_ERG
    e_ev = (H_PLANCK * C_LIGHT / (np.maximum(wl_nm, 1.0) * 1.0e-7)) / EV_TO_ERG
    stim = 1.0 - np.exp(-np.minimum(e_ev / kT_ev, 500.0))

    # Balmer (n=2, chi_2 = RYD_EV/4, sigma_edge = 110.846 Mb including 2n^2=8)
    w2 = hummer_mihalas_w_numba(T, 2.0, n_h1, n_he1, n_e)
    chi2 = RYD_EV * 0.25
    m2 = (e_ev < chi2) & (wl_nm < 420.0)
    if w2 > 0.0 and np.any(m2):
        pref2 = (n_h1 / u_h1) * w2 * math.exp(-min(RYD_EV * 0.75 / kT_ev, 500.0)) * 1.0e-18
        for idx in np.flatnonzero(m2):
            ev = float(e_ev[idx])
            n_eff = 1.0 / math.sqrt(max(0.25 - ev / RYD_EV, 1.0e-12))
            if n_eff > 2.5:
                wu = hummer_mihalas_w_numba(T, n_eff, n_h1, n_he1, n_e)
                frac = max(0.0, 1.0 - wu / w2)
                taper = 1.0 / (1.0 + math.exp(min(max((4.5 - n_eff) * 3.0, -50.0), 50.0)))
                sig2 = 110.846 * ((chi2 / ev) ** 3)
                out[idx] += pref2 * sig2 * frac * taper * stim[idx]

    # Paschen (n=3, chi_3 = RYD_EV/9, sigma_edge = 387.474 Mb including 2n^2=18)
    w3 = hummer_mihalas_w_numba(T, 3.0, n_h1, n_he1, n_e)
    chi3 = RYD_EV / 9.0
    m3 = (e_ev < chi3) & (wl_nm < 1050.0)
    if w3 > 0.0 and np.any(m3):
        pref3 = (n_h1 / u_h1) * w3 * math.exp(-min(RYD_EV * (8.0 / 9.0) / kT_ev, 500.0)) * 1.0e-18
        for idx in np.flatnonzero(m3):
            ev = float(e_ev[idx])
            n_eff = 1.0 / math.sqrt(max((1.0 / 9.0) - ev / RYD_EV, 1.0e-12))
            if n_eff > 3.5:
                wu = hummer_mihalas_w_numba(T, n_eff, n_h1, n_he1, n_e)
                frac = max(0.0, 1.0 - wu / w3)
                taper = 1.0 / (1.0 + math.exp(min(max((5.5 - n_eff) * 3.0, -50.0), 50.0)))
                sig3 = 387.474 * ((chi3 / ev) ** 3)
                out[idx] += pref3 * sig3 * frac * taper * stim[idx]

    return out


def compute_channel_weights(T: float, eos: EOSState) -> np.ndarray:
    """Return 29 layer weights matching ``modern_physics_data`` continuum channels."""
    w = np.zeros(29, dtype=np.float64)
    U0, _, _ = compute_atomic_partition_functions(T)
    u_h1 = max(float(U0[1]), 1.0)
    kT_ev = (K_BOLTZ * max(T, 100.0)) / EV_TO_ERG
    n_h1 = eos.n_atom[1, 0]
    n_he1 = eos.n_atom[2, 0]
    n_e = eos.n_e
    n_h2 = eos.n_mol.get("H2", 0.0)

    w[0] = eos.n_h_minus * 1.0e-18
    if n_h1 > 0.0:
        n_u = n_h1 / u_h1
        for n in range(1, 7):
            wn = hummer_mihalas_w_numba(T, float(n), n_h1, n_he1, n_e)
            E_n = RYD_EV * (1.0 - 1.0 / float(n * n))
            w[n] = n_u * wn * math.exp(-min(E_n / kT_ev, 500.0)) * 1.0e-18
        w7 = hummer_mihalas_w_numba(T, 7.0, n_h1, n_he1, n_e)
        E_7 = RYD_EV * (1.0 - 1.0 / 49.0)
        w[7] = n_u * w7 * math.exp(-min(E_7 / kT_ev, 500.0)) * 1.0e-18

    for j, (z, _) in enumerate(TOPBASE_SPECS):
        w[8 + j] = eos.n_atom[z, 0] * 1.0e-18
    for j, (z, ion, *_) in enumerate(VERNER_SPECS):
        w[16 + j] = eos.n_atom[z, ion] * 1.0e-18

    sum_n_plus = float(np.sum(eos.n_atom[1:93, 1]))
    w[23] = n_e * sum_n_plus * 1.0e-38
    w[24] = n_h1 * eos.n_atom[1, 1] * 1.0e-39
    w[25] = n_h2 * n_h2 * 1.0e-45
    w[26] = n_h2 * n_he1 * 1.0e-45
    w[27] = n_h2 * n_h1 * 1.0e-45
    w[28] = n_he1 * n_h1 * 1.0e-45
    return w


def _rayleigh_and_thomson(wl_nm: np.ndarray, eos: EOSState) -> np.ndarray:
    """Colgan+ (2016) H I / He I Rayleigh + Dalgarno & Williams (1962) H2 + Thomson [cm^-1]."""
    wl_r = np.maximum(wl_nm, 130.0)
    lam_A = wl_r * 10.0
    inv_l2 = 1.0 / (lam_A * lam_A)
    inv_l4 = inv_l2 * inv_l2
    inv_l6 = inv_l4 * inv_l2
    inv_l8 = inv_l4 * inv_l4

    e_2ryd_2 = ((H_PLANCK * (C_LIGHT / (wl_r * 1.0e-7))) / (2.0 * RYD_EV * EV_TO_ERG)) ** 2
    e4 = e_2ryd_2 * e_2ryd_2
    e6 = e4 * e_2ryd_2
    e8 = e4 * e4

    sig_h1 = SIGMA_THOMSON * (20.24 * e4 + 239.2 * e6 + 2256.0 * e8)
    sig_he1 = SIGMA_THOMSON * (1.913 * e4 + 4.52 * e6 + 7.90 * e8)
    sig_h2 = 8.14e-13 * inv_l4 + 1.28e-6 * inv_l6 + 1.61 * inv_l8

    n_h1 = eos.n_atom[1, 0]
    n_he1 = eos.n_atom[2, 0]
    n_h2 = eos.n_mol.get("H2", 0.0)
    return n_h1 * sig_h1 + n_h2 * sig_h2 + n_he1 * sig_he1 + eos.n_e * SIGMA_THOMSON


def compute_continuum_opacity(wl_nm: np.ndarray, eos: EOSState) -> Tuple[np.ndarray, np.ndarray]:
    """Return (kappa_cont [cm^-1], sigma_cont [cm^-1]) on wavelength array wl_nm [nm]."""
    wl_arr = np.asarray(wl_nm, dtype=np.float64)
    wl_um = wl_arr * 1.0e-3
    T = eos.T
    P_e = eos.P_e
    n_e = eos.n_e
    n_h1 = eos.n_atom[1, 0]
    n_he1 = eos.n_atom[2, 0]
    n_h2 = eos.n_mol.get("H2", 0.0)

    U0, _, _ = compute_atomic_partition_functions(T)
    u_h1 = max(float(U0[1]), 1.0)

    ch_vals = evaluate_continuum_channels_at_wl(wl_arr, T)
    ch_weights = compute_channel_weights(T, eos)
    kap_tab = ch_weights @ ch_vals

    kappa = (
        kap_tab
        + _h_minus_ff(wl_um, T, n_h1, P_e)
        + _h2_minus_ff(wl_um, T, n_h2, P_e)
        + _he_minus_ff(wl_um, T, n_he1, P_e)
        + _hi_dissolved_redward(wl_arr, T, n_h1, n_he1, n_e, u_h1)
    )
    sigma = _rayleigh_and_thomson(wl_arr, eos)
    return kappa, sigma
