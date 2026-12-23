"""Modern continuous absorption and isotropic scattering opacities.

Combines:
  - McLaughlin et al. (2017) R-matrix H- bound-free & John (1988) H- free-free
  - John (1994) tabulated He- free-free & John (1975) H2- free-free (MARCS/Turbospectrum table and interpolation)
  - Nahar (2021) H I bound-free (n = 1..40) + Hummer & Mihalas (1988) level dissolution
  - van Hoof et al. (2014) exact positive-ion (Z = 1 and Z = 2) free-free Gaunt factors
  - Stancil (1994) H2+ bound-free and free-free
  - NORAD (Fe I, C I, Si I) + NIST-shifted TOPbase (Na I, Mg I, Al I, S I, Ca I, He II) + Verner (1996) neutral & light-ion bf
  - HITRAN (Abel+ 2011, 2012; Gustafsson & Frommhold 2011) + Borysow (2002) CIA
  - ExoPhoto (MYTHOS OH, SBYT CH, 2kNigHt NH) & Leiden (H2O) molecular UV photodissociation continua
  - Colgan et al. (2016) H I / He I Rayleigh, Dalgarno & Williams (1962) H2 Rayleigh, Thomson e-
"""

import math
from typing import Optional, Tuple
import numpy as np

from .atomic_opacity import hummer_mihalas_w_numba
from .constants import C_LIGHT, EV_TO_ERG, H_PLANCK, K_BOLTZ, RYD_EV, RYD_H_EV, SIGMA_THOMSON
from .eos_chemistry import EOSState, compute_atomic_partition_functions
from .modern_physics_data import (
    CH_CIA_H2H,
    CH_CIA_H2H2,
    CH_CIA_H2HE,
    CH_CIA_HEH,
    CH_FF_Z1,
    CH_FF_Z2,
    CH_H2P,
    CH_HEM_FF,
    CH_HI_BF_0,
    CH_HM_BF,
    CH_TOPBASE_0,
    CH_UV_CH,
    CH_UV_H2O,
    CH_UV_NH,
    CH_UV_OH,
    CH_VERNER_0,
    N_CONT_CHANNELS,
    TOPBASE_SPECS,
    VERNER_SPECS,
    evaluate_continuum_channels_at_wl,
    evaluate_continuum_channels_from_grid,
)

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
    theta = 5040.0 / max(T, 1400.0)
    th_pows = np.array([theta ** ((n + 1) * 0.5) for n in range(1, 7)], dtype=np.float64)

    k_ff = np.zeros_like(wl_um)
    m_long = wl_um > 0.3645
    if np.any(m_long):
        lam = wl_um[m_long]
        inv_l = 1.0 / lam
        inv_l2 = inv_l * inv_l
        lam_pows = np.vstack([lam * lam, np.ones_like(lam), inv_l, inv_l2, inv_l2 * inv_l, inv_l2 * inv_l2])
        c_lam = _HM_FF_GT_03645 @ th_pows
        k_ff[m_long] = 1.0e-29 * np.maximum(c_lam @ lam_pows, 0.0)

    m_short = ~m_long
    if np.any(m_short):
        lam = np.maximum(wl_um[m_short], 0.1823)
        inv_l = 1.0 / lam
        inv_l2 = inv_l * inv_l
        lam_pows = np.vstack([lam * lam, np.ones_like(lam), inv_l, inv_l2, inv_l2 * inv_l, inv_l2 * inv_l2])
        c_lam = _HM_FF_SHORT @ th_pows
        k_ff[m_short] = 1.0e-29 * np.maximum(c_lam @ lam_pows, 0.0)

    return n_h1 * P_e * k_ff


# ---------------------------------------------------------------------------
# H2- free-free: John (1975, MNRAS 172, 305) as tabulated and evaluated in MARCS / Turbospectrum
# (DATA/jonabs_vac_v19.2.dat block "H2- ... extr long wav BPz961002 (22)"; source/inabs.f, tabs.f, detabs.f).
#  - kappa [cm^4/dyn per H2 molecule per unit electron pressure]; opacity = kappa * n(H2) * P_e [cm^-1]
#  - interpolation on ln(kappa): 3-point Lagrange (quadratic) in wavelength (Angstrom, linear axis), base node
#    clamped to the last-but-two node; in T: linear on 1000-2500 K, 3-point Lagrange on the equally spaced
#    2500-15000 K nodes (base clamped so three nodes exist)
#  - zero outside the table: lambda < 5001.40 A, lambda >= 2100572.5 A, T < 1000 K, T >= 15000 K
#  - the table already includes stimulated emission, so no factor (1 - exp(-h nu / kT)) is applied here. Turbospectrum
#    does apply it to this component (but not to its O-, CO- and H2O- tables from the same paper), which makes H2-
#    too weak in the infrared (2-6x at 5-15 um and 5000 K) compared with Bell (1980, J. Phys. B 13, 1859)
# Wavelength nodes are vacuum Angstrom (Turbospectrum converts them to air because it works in air).
# ---------------------------------------------------------------------------
H2M_JOHN_LAM_A = np.array(
    [5001.40, 7502.07, 10002.74, 15004.10, 25006.82, 50013.63, 100027.27, 150040.89, 200054.52, 2100572.5],
    dtype=np.float64,
)
H2M_JOHN_T = np.array([1000.0, 2500.0, 5000.0, 7500.0, 10000.0, 12500.0, 15000.0], dtype=np.float64)
H2M_JOHN_KAPPA = np.array(  # rows: T nodes; columns: wavelength nodes [cm^4/dyn]
    [
        [0.210e-26, 0.419e-26, 0.695e-26, 1.46e-26, 3.92e-26, 16.2e-26, 67.9e-26, 152.8e-26, 271.e-26, 2.994e-22],
        [0.123e-26, 0.265e-26, 0.470e-26, 1.09e-26, 3.19e-26, 13.4e-26, 54.6e-26, 122.8e-26, 218.e-26, 2.408e-22],
        [0.0893e-26, 0.207e-26, 0.380e-26, 0.894e-26, 2.59e-26, 10.6e-26, 42.7e-26, 96.1e-26, 171.e-26, 1.883e-22],
        [0.0748e-26, 0.176e-26, 0.322e-26, 0.750e-26, 2.14e-26, 8.69e-26, 34.8e-26, 78.3e-26, 139.e-26, 1.535e-22],
        [0.0647e-26, 0.152e-26, 0.277e-26, 0.638e-26, 1.80e-26, 7.29e-26, 29.3e-26, 65.9e-26, 117.e-26, 1.292e-22],
        [0.0558e-26, 0.130e-26, 0.237e-26, 0.542e-26, 1.52e-26, 6.13e-26, 24.6e-26, 55.3e-26, 98.4e-26, 1.085e-22],
        [0.0482e-26, 0.112e-26, 0.203e-26, 0.463e-26, 1.30e-26, 5.21e-26, 20.9e-26, 47.0e-26, 83.6e-26, 9.217e-23],
    ],
    dtype=np.float64,
)
H2M_JOHN_LN_KAPPA = np.log(H2M_JOHN_KAPPA)
H2M_N_LAM = len(H2M_JOHN_LAM_A)


def h2minus_ff_ln_kappa_at_T(T: float) -> Optional[np.ndarray]:
    """ln(kappa) at the John (1975) wavelength nodes for temperature T (Turbospectrum tabs.f rules); None outside."""
    T = float(T)
    if T < 1000.0:
        return None
    ln_k = H2M_JOHN_LN_KAPPA
    if T < 2500.0:  # first spacing group (one 1500 K interval): linear
        a2 = (T - 1000.0) / 1500.0
        return (1.0 - a2) * ln_k[0] + a2 * ln_k[1]
    ap = (T - 2500.0) / 2500.0  # second group: 2500 ... 15000 K in 2500 K steps
    ip = int(ap)
    if ip > 4:
        return None  # T >= 15000 K: outside the table
    if ip >= 4:
        ip = 3  # keep three nodes inside the group
    dxx1 = ap - float(ip)
    dxx2 = dxx1 - 1.0
    dxx3 = dxx1 - 2.0
    a1 = dxx2 * dxx3 * 0.5
    a2 = -dxx1 * dxx3
    a3 = dxx1 * dxx2 * 0.5
    b = 1 + ip
    return a1 * ln_k[b] + a2 * ln_k[b + 1] + a3 * ln_k[b + 2]


def _h2_minus_ff(wl_um: np.ndarray, T: float, n_h2: float, P_e: float) -> np.ndarray:
    """H2- free-free absorption [cm^-1], stimulated emission included: John (1975) table (see above)."""
    wl_um = np.asarray(wl_um, dtype=np.float64)
    out = np.zeros_like(wl_um)
    ln_nodes = h2minus_ff_ln_kappa_at_T(T)
    if n_h2 <= 0.0 or P_e <= 0.0 or ln_nodes is None:
        return out
    lam_a = wl_um * 1.0e4
    x = H2M_JOHN_LAM_A
    inside = (lam_a >= x[0]) & (lam_a < x[-1])
    lam_in = lam_a[inside]
    j = np.searchsorted(x, lam_in, side="right") - 1  # x[j] <= lam < x[j+1]
    b = np.minimum(j, H2M_N_LAM - 3)
    x1, x2, x3 = x[b], x[b + 1], x[b + 2]
    dxx1 = lam_in - x1
    dxx2 = lam_in - x2
    dxx3 = lam_in - x3
    dx21 = x2 - x1
    dx32 = x3 - x2
    dx31 = x3 - x1
    a1 = dxx2 * dxx3 / (dx21 * dx31)
    a2 = dxx1 * dxx3 / (dx21 * dx32)
    a3 = dxx1 * dxx2 / (dx31 * dx32)
    ln_k = a1 * ln_nodes[b] - a2 * ln_nodes[b + 1] + a3 * ln_nodes[b + 2]
    out[inside] = n_h2 * P_e * np.exp(ln_k)
    return out


def _hi_dissolved_redward(wl_nm: np.ndarray, T: float, n_h1: float, n_he1: float, n_e: float, u_h1: float) -> np.ndarray:
    """Hummer & Mihalas (1988) redward dissolved bound-free tails at the Lyman, Balmer, Paschen & Brackett jumps."""
    out = np.zeros_like(wl_nm, dtype=np.float64)
    if n_h1 <= 0.0:
        return out
    kT_ev = (K_BOLTZ * max(T, 100.0)) / EV_TO_ERG
    e_ev = (H_PLANCK * C_LIGHT / (np.maximum(wl_nm, 1.0) * 1.0e-7)) / EV_TO_ERG
    stim = 1.0 - np.exp(-np.minimum(e_ev / kT_ev, 500.0))

    # (n, wl_max_nm, n_eff_min, taper_center, Nahar 2021 edge sigma [Mb] incl. 2n^2)
    series = (
        (1, 122.0, 1.5, 3.5, 12.6082),
        (2, 660.0, 2.5, 4.5, 110.846),
        (3, 1880.0, 3.5, 5.5, 387.474),
        (4, 4060.0, 4.5, 6.5, 935.88),
    )
    for n_lo, wl_max, n_eff_min, t_cen, sig_edge in series:
        inv_n2 = 1.0 / float(n_lo * n_lo)
        w_n = hummer_mihalas_w_numba(T, float(n_lo), n_h1, n_he1, n_e)
        chi_n = RYD_H_EV * inv_n2
        m_n = (e_ev < chi_n) & (wl_nm < wl_max)
        if w_n <= 0.0 or not np.any(m_n):
            continue
        pref = (n_h1 / u_h1) * w_n * math.exp(-min(RYD_H_EV * (1.0 - inv_n2) / kT_ev, 500.0)) * 1.0e-18
        for idx in np.flatnonzero(m_n):
            ev = float(e_ev[idx])
            n_eff = 1.0 / math.sqrt(max(inv_n2 - ev / RYD_H_EV, 1.0e-12))
            if n_eff > n_eff_min:
                wu = hummer_mihalas_w_numba(T, n_eff, n_h1, n_he1, n_e)
                frac = max(0.0, 1.0 - wu / w_n)
                taper = 1.0 / (1.0 + math.exp(min(max((t_cen - n_eff) * 3.0, -50.0), 50.0)))
                sig_n = sig_edge * ((chi_n / ev) ** 3)
                out[idx] += pref * sig_n * frac * taper * stim[idx]

    return out


def compute_channel_weights(T: float, eos: EOSState) -> np.ndarray:
    """Return 41 layer weights matching ``modern_physics_data`` continuum channels."""
    w = np.zeros(N_CONT_CHANNELS, dtype=np.float64)
    U0, _, _ = compute_atomic_partition_functions(T)
    u_h1 = max(float(U0[1]), 1.0)
    u_he1 = max(float(U0[2]), 1.0)
    kT_ev = (K_BOLTZ * max(T, 100.0)) / EV_TO_ERG
    n_h1 = eos.n_atom[1, 0]
    n_he1 = eos.n_atom[2, 0]
    n_e = eos.n_e
    n_h2 = eos.n_mol.get("H2", 0.0)

    w[CH_HM_BF] = eos.n_h_minus * 1.0e-18
    if n_h1 > 0.0:
        n_u = n_h1 / u_h1
        for n in range(1, 7):
            wn = hummer_mihalas_w_numba(T, float(n), n_h1, n_he1, n_e)
            E_n = RYD_H_EV * (1.0 - 1.0 / float(n * n))
            w[CH_HI_BF_0 + (n - 1)] = n_u * wn * math.exp(-min(E_n / kT_ev, 500.0)) * 1.0e-18
    if n_he1 > 0.0 and eos.P_e > 0.0:
        w[CH_HEM_FF] = (n_he1 / u_he1) * eos.P_e * 1.0e-26

    for j, (z, ion, _) in enumerate(TOPBASE_SPECS):
        w[CH_TOPBASE_0 + j] = eos.n_atom[z, ion] * 1.0e-18
    for j, (z, ion, *_) in enumerate(VERNER_SPECS):
        w[CH_VERNER_0 + j] = eos.n_atom[z, ion] * 1.0e-18

    sum_n_ion1 = float(np.sum(eos.n_atom[1:93, 1]))
    sum_n_ion2 = float(np.sum(eos.n_atom[2:93, 2]))
    w[CH_FF_Z1] = n_e * sum_n_ion1 * 1.0e-38
    w[CH_FF_Z2] = 4.0 * n_e * sum_n_ion2 * 1.0e-38
    w[CH_H2P] = n_h1 * eos.n_atom[1, 1] * 1.0e-39
    w[CH_CIA_H2H2] = n_h2 * n_h2 * 1.0e-45
    w[CH_CIA_H2HE] = n_h2 * n_he1 * 1.0e-45
    w[CH_CIA_H2H] = n_h2 * n_h1 * 1.0e-45
    w[CH_CIA_HEH] = n_he1 * n_h1 * 1.0e-45
    w[CH_UV_OH] = eos.n_mol.get("OH", 0.0) * 1.0e-18
    w[CH_UV_CH] = eos.n_mol.get("CH", 0.0) * 1.0e-18
    w[CH_UV_NH] = eos.n_mol.get("NH", 0.0) * 1.0e-18
    w[CH_UV_H2O] = eos.n_mol.get("H2O", 0.0) * 1.0e-18
    return w


def _hi_high_n_bf(
    wl_nm: np.ndarray, T: float, n_h1: float, n_he1: float, n_e: float, u_h1: float
) -> np.ndarray:
    """Hydrogenic Kramers bound-free for H I n = 7..40 with Seaton (1959) g_bf and HM88 w(n) [cm^-1]."""
    out = np.zeros_like(wl_nm, dtype=np.float64)
    if T <= 2200.0 or n_h1 <= 0.0 or u_h1 <= 0.0:
        return out
    e_ev = 1239.8419842 / np.maximum(wl_nm, 1.0e-6)
    kT_ev = K_BOLTZ * T / EV_TO_ERG
    stim = -np.expm1(-np.minimum(e_ev / kT_ev, 500.0))
    n_div_u = n_h1 / u_h1
    u = e_ev / RYD_H_EV
    u13 = np.cbrt(u)
    u23 = u13 * u13
    coeff = np.zeros_like(wl_nm, dtype=np.float64)
    for n in range(7, 41):
        chi_n = RYD_H_EV / (n * n)
        E_n = RYD_H_EV - chi_n
        w_n = hummer_mihalas_w_numba(T, float(n), n_h1, n_he1, n_e)
        if w_n <= 0.0:
            break
        pop_n = n_div_u * w_n * math.exp(-min(E_n / kT_ev, 500.0))
        if pop_n > 0.0:
            m = e_ev >= chi_n
            if np.any(m):
                x = chi_n / e_ev[m]
                g_bf = np.maximum(
                    1.0
                    + 0.1728 * u13[m] * (1.0 - 2.0 * x)
                    - 0.0496 * u23[m] * (1.0 - (2.0 / 3.0) * x + (2.0 / 3.0) * x * x),
                    0.1,
                )
                coeff[m] += pop_n * (1.5814e-17 / (n * n * n)) * g_bf
    out = coeff * ((RYD_H_EV / e_ev) ** 3) * stim
    return out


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


def compute_continuum_opacity(
    wl_nm: np.ndarray,
    eos: EOSState,
    cont_grid: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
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

    if cont_grid is not None:
        wl_grid_nm, cont_logT_grid, cont_table = cont_grid
        ch_vals = evaluate_continuum_channels_from_grid(wl_arr, T, wl_grid_nm, cont_logT_grid, cont_table)
    else:
        ch_vals = evaluate_continuum_channels_at_wl(wl_arr, T)
    ch_weights = compute_channel_weights(T, eos)
    kap_tab = ch_weights @ ch_vals

    kappa = (
        kap_tab
        + _h_minus_ff(wl_um, T, n_h1, P_e)
        + _h2_minus_ff(wl_um, T, n_h2, P_e)
        + _hi_dissolved_redward(wl_arr, T, n_h1, n_he1, n_e, u_h1)
        + _hi_high_n_bf(wl_arr, T, n_h1, n_he1, n_e, u_h1)
    )
    sigma = _rayleigh_and_thomson(wl_arr, eos)
    return kappa, sigma
