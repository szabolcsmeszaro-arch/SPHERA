"""Shared layer-parameter packing and fused Numba parallel CPU opacity/Planck/Rosseland kernels."""

from bisect import bisect_left
import math
from typing import Dict, List, Optional, Tuple
import numpy as np

from .atomic_opacity import AtomicOpacityTable, hummer_mihalas_w_numba
from .constants import C_LIGHT, C2_CM_K, EV_TO_ERG, H_PLANCK, K_BOLTZ, RYD_EV, RYD_H_EV, SIGMA_THOMSON
from .continuum import H2M_JOHN_LAM_A, H2M_N_LAM, compute_channel_weights, h2minus_ff_ln_kappa_at_T
from .eos_chemistry import EOSState, compute_atomic_partition_functions
from .exomol_opacity import MolecularOpacityTable
from .modern_physics_data import CONT_LOGT_GRID, N_CONT_CHANNELS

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

_C_LIGHT = C_LIGHT
_H_PLANCK = H_PLANCK
_K_BOLTZ = K_BOLTZ
_C2_CM_K = C2_CM_K
_EV_TO_ERG = EV_TO_ERG
_RYD_H_EV = RYD_H_EV
_SIGMA_THOMSON = SIGMA_THOMSON
_E2RYD_CONST = (H_PLANCK * C_LIGHT) / (2.0 * RYD_EV * EV_TO_ERG)
L_CONT_STRIDE = 41  # [30:40] H2- ff ln(kappa) at the John (1975) wavelength nodes for this layer's T, [40] H2- in-range flag
_H2M_LAM_A = np.ascontiguousarray(H2M_JOHN_LAM_A, dtype=np.float64)
assert H2M_N_LAM == 10, 'p_layer slots 30..39 hold the 10 H2- wavelength nodes'


class LayerGridIndexCache:
    """Precomputed Python lists for fast bisect interpolation lookups across tables."""

    def __init__(
        self,
        atomic_table: Optional[AtomicOpacityTable],
        mol_names: List[str],
        mol_tables: Dict[str, MolecularOpacityTable],
        cont_logT_grid: Optional[np.ndarray] = None,
    ):
        self.has_atom = atomic_table is not None
        # On-demand atomic table: corner cells are filled before any kernel reads them
        self.atom_lazy = atomic_table if (atomic_table is not None and atomic_table.is_lazy) else None
        if atomic_table is not None:
            self.atom_T_list = atomic_table.T_grid.tolist()
            self.atom_nTm1 = len(self.atom_T_list) - 1
            self.atom_logP_list = atomic_table.logP_grid.tolist()
            self.atom_nPm1 = len(self.atom_logP_list) - 1
        else:
            self.atom_T_list = []
            self.atom_nTm1 = 0
            self.atom_logP_list = []
            self.atom_nPm1 = 0

        c_grid = CONT_LOGT_GRID if cont_logT_grid is None else cont_logT_grid
        self.cont_logT_list = c_grid.tolist()
        self.cont_nTm1 = len(self.cont_logT_list) - 1

        self.mol_names = mol_names
        self.mol_info = []
        for mn in mol_names:
            mt = mol_tables[mn]
            self.mol_info.append(
                (
                    mn,
                    len(mt.P_grid),
                    mt.logP_grid.tolist(),
                    len(mt.logP_grid) - 1,
                    mt.T_grid.tolist(),
                    len(mt.T_grid) - 1,
                )
            )
        self._th_buf = np.empty(6, dtype=np.float64)


def pack_single_layer_into(
    T: float,
    Pg: float,
    st: EOSState,
    idx_cache: LayerGridIndexCache,
    pl: np.ndarray,
    ai: np.ndarray,
    cw: np.ndarray,
    cact: np.ndarray,
    mi: np.ndarray,
    mw: np.ndarray,
) -> None:
    """Pack a single layer's continuum scalars, 41-channel weights, and table indices."""
    pl.fill(0.0)
    pl[0] = T
    pl[1] = st.P_e
    pl[2] = st.n_e
    n_h1 = st.n_atom[1, 0]
    n_he1 = st.n_atom[2, 0]
    pl[3] = n_h1
    pl[4] = n_he1
    pl[5] = st.n_mol.get("H2", 0.0)

    theta = 5040.0 / max(T, 1400.0)
    pref = 1.0e-29 * n_h1 * pl[1]
    if pref > 0.0:
        sq_th = math.sqrt(theta)
        th_pows = idx_cache._th_buf
        th_pows[0] = theta
        th_pows[1] = theta * sq_th
        th_pows[2] = theta * theta
        th_pows[3] = th_pows[2] * sq_th
        th_pows[4] = th_pows[2] * theta
        th_pows[5] = th_pows[4] * sq_th
        pl[6:12] = pref * (_HM_FF_GT_03645 @ th_pows)
        pl[12:18] = pref * (_HM_FF_SHORT @ th_pows)

    # Hummer & Mihalas (1988) pre-factors for dissolved Lyman (n=1), Balmer (n=2), Paschen (n=3) & Brackett (n=4) redward tails
    if n_h1 > 0.0:
        U0, _, _ = compute_atomic_partition_functions(T)
        u_h1 = max(float(U0[1]), 1.0)
        kT_ev = (K_BOLTZ * max(T, 100.0)) / EV_TO_ERG
        w1 = hummer_mihalas_w_numba(T, 1.0, n_h1, n_he1, pl[2])
        w2 = hummer_mihalas_w_numba(T, 2.0, n_h1, n_he1, pl[2])
        w3 = hummer_mihalas_w_numba(T, 3.0, n_h1, n_he1, pl[2])
        w4 = hummer_mihalas_w_numba(T, 4.0, n_h1, n_he1, pl[2])
        pl[18] = w2
        pl[19] = w3
        pl[20] = (n_h1 / u_h1) * w2 * math.exp(-min(0.75 * RYD_H_EV / kT_ev, 500.0)) * 1.0e-18
        pl[21] = (n_h1 / u_h1) * w3 * math.exp(-min((8.0 / 9.0) * RYD_H_EV / kT_ev, 500.0)) * 1.0e-18
        pl[25] = n_h1 / u_h1
        pl[26] = w1
        pl[27] = (n_h1 / u_h1) * w1 * 1.0e-18
        pl[28] = w4
        pl[29] = (n_h1 / u_h1) * w4 * math.exp(-min((15.0 / 16.0) * RYD_H_EV / kT_ev, 500.0)) * 1.0e-18
    else:
        pl[18] = 0.0
        pl[19] = 0.0
        pl[20] = 0.0
        pl[21] = 0.0
        pl[25] = 0.0
        pl[26] = 0.0
        pl[27] = 0.0
        pl[28] = 0.0
        pl[29] = 0.0

    # H2- free-free (John 1975, MARCS/Turbospectrum): T-interpolated ln(kappa) at the wavelength nodes + in-range flag
    h2m_ln = h2minus_ff_ln_kappa_at_T(T)
    if h2m_ln is not None:
        pl[30:40] = h2m_ln
        pl[40] = 1.0
    else:
        pl[40] = 0.0

    lp = math.log10(max(Pg, 1.0e-30))
    if idx_cache.has_atom:
        aT = idx_cache.atom_T_list
        nTm1 = idx_cache.atom_nTm1
        if nTm1 <= 0 or T <= aT[0]:
            iT0 = 0
            iT1 = 0
            wT = 0.0
        elif T >= aT[nTm1]:
            iT0 = nTm1
            iT1 = nTm1
            wT = 0.0
        else:
            iT0 = max(0, min(bisect_left(aT, T) - 1, nTm1 - 1))
            iT1 = iT0 + 1
            T0 = aT[iT0]
            T1 = aT[iT1]
            denom = T * (T1 - T0)
            wT = max(0.0, min(1.0, (T1 * (T - T0)) / denom)) if denom > 1.0e-12 else 0.0
        aP = idx_cache.atom_logP_list
        if idx_cache.atom_nPm1 <= 0:
            iP = 0
            wP = 0.0
        else:
            iP = max(0, min(bisect_left(aP, lp) - 1, idx_cache.atom_nPm1 - 1))
            wP = max(0.0, min(1.0, (lp - aP[iP]) / (aP[iP + 1] - aP[iP])))
        iP1 = min(iP + 1, idx_cache.atom_nPm1)
        if idx_cache.atom_lazy is not None:
            idx_cache.atom_lazy.require_corners(iT0, iT1, iP, iP1)
        ai[0] = iT0
        ai[1] = iT1
        ai[2] = iP
        ai[3] = iP1
        pl[22] = wT
        pl[23] = wP

    # 41-channel continuum table lookup indices & layer weights
    lT_c = math.log10(max(T, 100.0))
    cT = idx_cache.cont_logT_list
    if idx_cache.cont_nTm1 <= 0:
        c_iT = 0
        c_wT = 0.0
    else:
        c_iT = max(0, min(bisect_left(cT, lT_c) - 1, idx_cache.cont_nTm1 - 1))
        c_wT = max(0.0, min(1.0, (lT_c - cT[c_iT]) / (cT[c_iT + 1] - cT[c_iT])))
    ai[4] = c_iT
    ai[5] = min(c_iT + 1, idx_cache.cont_nTm1)
    pl[24] = c_wT

    w_vec = compute_channel_weights(T, st)
    cw[:] = w_vec
    n_act = 0
    for ch_i in range(N_CONT_CHANNELS):
        if w_vec[ch_i] > 0.0:
            cact[n_act] = ch_i
            n_act += 1
    ai[6] = n_act

    n_mol_dict = st.n_mol
    for m_i, (mn, nPm, m_logP, m_nPm1, m_T, m_nTm1) in enumerate(idx_cache.mol_info):
        n_m = n_mol_dict.get(mn, 0.0)
        mw[m_i, 2] = n_m
        if n_m <= 1.0e-20:
            continue
        if nPm <= 1 or m_nPm1 <= 0:
            ip0, ip1, wp = 0, 0, 0.0
        else:
            ip0 = max(0, min(bisect_left(m_logP, lp) - 1, m_nPm1 - 1))
            ip1 = ip0 + 1
            wp = max(0.0, min(1.0, (lp - m_logP[ip0]) / (m_logP[ip1] - m_logP[ip0])))
        if m_nTm1 <= 0:
            it0, it1, wt = 0, 0, 0.0
        elif T <= m_T[0]:
            it0, it1, wt = 0, 0, 0.0
        elif T >= m_T[m_nTm1]:
            it0, it1, wt = m_nTm1 - 1, m_nTm1, 1.0
        else:
            it0 = max(0, min(bisect_left(m_T, T) - 1, m_nTm1 - 1))
            it1 = it0 + 1
            T0 = m_T[it0]
            T1 = m_T[it1]
            denom = T * (T1 - T0)
            wt = max(0.0, min(1.0, (T1 * (T - T0)) / denom)) if denom > 1.0e-12 else 0.0
        mi[m_i, 0] = ip0
        mi[m_i, 1] = ip1
        mi[m_i, 2] = it0
        mi[m_i, 3] = it1
        mw[m_i, 0] = wp
        mw[m_i, 1] = wt


def pack_layer_params(
    T_arr: np.ndarray,
    P_arr: np.ndarray,
    eos_states: List[EOSState],
    idx_cache: LayerGridIndexCache,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack all atmospheric layers into compact contiguous arrays for CPU/GPU kernels."""
    Nd = len(T_arr)
    n_mol_alloc = max(len(idx_cache.mol_info), 1)
    p_layer = np.zeros((Nd, L_CONT_STRIDE), dtype=np.float64)
    atom_idx = np.zeros((Nd, 7), dtype=np.int32)
    cont_w = np.zeros((Nd, N_CONT_CHANNELS), dtype=np.float64)
    cont_act = np.zeros((Nd, N_CONT_CHANNELS), dtype=np.int32)
    mol_idx = np.zeros((Nd, n_mol_alloc, 4), dtype=np.int32)
    mol_w = np.zeros((Nd, n_mol_alloc, 3), dtype=np.float64)
    if idx_cache.atom_lazy is not None:
        idx_cache.atom_lazy.prefetch(T_arr, P_arr)  # one parallel round for all layers' missing cells
    for k in range(Nd):
        pack_single_layer_into(
            float(T_arr[k]),
            float(P_arr[k]),
            eos_states[k],
            idx_cache,
            p_layer[k],
            atom_idx[k],
            cont_w[k],
            cont_act[k],
            mol_idx[k],
            mol_w[k],
        )
    return p_layer, atom_idx, cont_w, cont_act, mol_idx, mol_w


HBF_NLEV = 34  # H I Kramers bound-free levels n = 7..40


@njit(inline="always", cache=True)
def _hbf_level_constants_numba(p_layer: np.ndarray, k_row: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Wavelength-independent per-layer factors of the n = 7..40 bound-free sum (same expressions as before)."""
    T = p_layer[k_row, 0]
    n_e = p_layer[k_row, 2]
    n_h1 = p_layer[k_row, 3]
    n_he1 = p_layer[k_row, 4]
    n_div_u = p_layer[k_row, 25]
    kT_ev_k = (_K_BOLTZ * T) / _EV_TO_ERG
    w_arr = np.empty(34, dtype=np.float64)
    chi_arr = np.empty(34, dtype=np.float64)
    term_arr = np.zeros(34, dtype=np.float64)
    ok_arr = np.zeros(34, dtype=np.uint8)
    for iq in range(34):
        nf = float(7 + iq)
        w_n = hummer_mihalas_w_numba(T, nf, n_h1, n_he1, n_e)
        chi_n = _RYD_H_EV / (nf * nf)
        e_n = _RYD_H_EV - chi_n
        ex_n = e_n / kT_ev_k
        w_arr[iq] = w_n
        chi_arr[iq] = chi_n
        if ex_n < 500.0:
            ok_arr[iq] = 1
            term_arr[iq] = n_div_u * w_n * math.exp(-ex_n) * (1.5814e-17 / (nf * nf * nf))
    return w_arr, chi_arr, term_arr, ok_arr


@njit(inline="always", cache=True)
def _eval_continuum_analytic_numba(
    wl_nm: float,
    p_layer: np.ndarray,
    k_row: int,
    hbf_w: np.ndarray,
    hbf_chi: np.ndarray,
    hbf_term: np.ndarray,
    hbf_ok: np.ndarray,
) -> Tuple[float, float]:
    """Evaluate analytical continuum terms (H-/H2- ff, HM88 tail, Colgan Rayleigh + Thomson)."""
    T = p_layer[k_row, 0]
    P_e = p_layer[k_row, 1]
    n_e = p_layer[k_row, 2]
    n_h1 = p_layer[k_row, 3]
    n_he1 = p_layer[k_row, 4]
    n_h2 = p_layer[k_row, 5]

    wl_um = wl_nm * 1.0e-3
    wl_cm = wl_nm * 1.0e-7
    kap = 0.0

    # 1) H- free-free (John 1988)
    if n_h1 > 0.0 and P_e > 0.0:
        lam_ff = wl_um if wl_um > 0.3645 else (wl_um if wl_um > 0.1823 else 0.1823)
        l2 = lam_ff * lam_ff
        il1 = 1.0 / lam_ff
        il2 = il1 * il1
        il3 = il2 * il1
        il4 = il2 * il2
        off = 6 if wl_um > 0.3645 else 12
        kff = (
            p_layer[k_row, off] * l2
            + p_layer[k_row, off + 1]
            + p_layer[k_row, off + 2] * il1
            + p_layer[k_row, off + 3] * il2
            + p_layer[k_row, off + 4] * il3
            + p_layer[k_row, off + 5] * il4
        )
        if kff > 0.0:
            kap += kff

    # 2) H2- free-free: John (1975) table, evaluated as in MARCS / Turbospectrum (see continuum.py): quadratic
    #    Lagrange in wavelength on ln(kappa) (T interpolation done per layer in pack_single_layer_into), zero
    #    outside the table, times the stimulated-emission factor
    if n_h2 > 0.0 and P_e > 0.0 and p_layer[k_row, 40] > 0.5:
        lam_a = wl_nm * 10.0
        if lam_a >= _H2M_LAM_A[0] and lam_a < _H2M_LAM_A[9]:
            j = 0
            while j < 8 and lam_a >= _H2M_LAM_A[j + 1]:
                j += 1
            b = j if j < 7 else 7
            x1 = _H2M_LAM_A[b]
            x2 = _H2M_LAM_A[b + 1]
            x3 = _H2M_LAM_A[b + 2]
            dxx1 = lam_a - x1
            dxx2 = lam_a - x2
            dxx3 = lam_a - x3
            dx21 = x2 - x1
            dx32 = x3 - x2
            dx31 = x3 - x1
            a1 = dxx2 * dxx3 / (dx21 * dx31)
            a2 = dxx1 * dxx3 / (dx21 * dx32)
            a3 = dxx1 * dxx2 / (dx31 * dx32)
            ln_k2 = a1 * p_layer[k_row, 30 + b] - a2 * p_layer[k_row, 31 + b] + a3 * p_layer[k_row, 32 + b]
            stim2 = -math.expm1(-_C2_CM_K / (wl_nm * 1.0e-7 * T))
            kap += n_h2 * P_e * math.exp(ln_k2) * stim2

    # 3) Hummer & Mihalas (1988) redward dissolved H I bound-free tails at Lyman, Balmer, Paschen & Brackett jumps
    if n_h1 > 0.0 and wl_nm < 4060.0:
        e_ev = (_H_PLANCK * (_C_LIGHT / (wl_cm if wl_cm > 1.0e-7 else 1.0e-7))) / _EV_TO_ERG
        chi3 = _RYD_H_EV / 9.0
        chi4 = _RYD_H_EV / 16.0
        if (
            e_ev < chi4
            or (wl_nm < 1880.0 and e_ev < chi3)
            or (wl_nm < 660.0 and e_ev < _RYD_H_EV * 0.25)
            or (wl_nm < 122.0 and e_ev < _RYD_H_EV)
        ):
            kT_ev = (_K_BOLTZ * (T if T > 100.0 else 100.0)) / _EV_TO_ERG
            arg_s = e_ev / kT_ev
            if arg_s > 500.0:
                arg_s = 500.0
            stim = 1.0 - math.exp(-arg_s)

            chi2 = _RYD_H_EV * 0.25
            w2 = p_layer[k_row, 18]
            pref2 = p_layer[k_row, 20]
            if wl_nm < 660.0 and e_ev < chi2 and w2 > 0.0 and pref2 > 0.0:
                d2 = 0.25 - e_ev / _RYD_H_EV
                n_eff = 1.0 / math.sqrt(d2 if d2 > 1.0e-12 else 1.0e-12)
                if n_eff > 2.5:
                    wu = hummer_mihalas_w_numba(T, n_eff, n_h1, n_he1, n_e)
                    frac = 1.0 - wu / w2
                    if frac > 0.0:
                        t_arg = (4.5 - n_eff) * 3.0
                        if t_arg > 50.0:
                            t_arg = 50.0
                        elif t_arg < -50.0:
                            t_arg = -50.0
                        taper = 1.0 / (1.0 + math.exp(t_arg))
                        rat = chi2 / e_ev
                        kap += pref2 * 110.846 * (rat * rat * rat) * frac * taper * stim

            w1 = p_layer[k_row, 26]
            pref1 = p_layer[k_row, 27]
            if wl_nm < 122.0 and e_ev < _RYD_H_EV and w1 > 0.0 and pref1 > 0.0:
                d1 = 1.0 - e_ev / _RYD_H_EV
                n_eff = 1.0 / math.sqrt(d1 if d1 > 1.0e-12 else 1.0e-12)
                if n_eff > 1.5:
                    wu = hummer_mihalas_w_numba(T, n_eff, n_h1, n_he1, n_e)
                    frac = 1.0 - wu / w1
                    if frac > 0.0:
                        t_arg = (3.5 - n_eff) * 3.0
                        if t_arg > 50.0:
                            t_arg = 50.0
                        elif t_arg < -50.0:
                            t_arg = -50.0
                        taper = 1.0 / (1.0 + math.exp(t_arg))
                        rat = _RYD_H_EV / e_ev
                        kap += pref1 * 12.6082 * (rat * rat * rat) * frac * taper * stim

            w4 = p_layer[k_row, 28]
            pref4 = p_layer[k_row, 29]
            if e_ev < chi4 and w4 > 0.0 and pref4 > 0.0:
                d4 = (1.0 / 16.0) - e_ev / _RYD_H_EV
                n_eff = 1.0 / math.sqrt(d4 if d4 > 1.0e-12 else 1.0e-12)
                if n_eff > 4.5:
                    wu = hummer_mihalas_w_numba(T, n_eff, n_h1, n_he1, n_e)
                    frac = 1.0 - wu / w4
                    if frac > 0.0:
                        t_arg = (6.5 - n_eff) * 3.0
                        if t_arg > 50.0:
                            t_arg = 50.0
                        elif t_arg < -50.0:
                            t_arg = -50.0
                        taper = 1.0 / (1.0 + math.exp(t_arg))
                        rat = chi4 / e_ev
                        kap += pref4 * 935.88 * (rat * rat * rat) * frac * taper * stim

            w3 = p_layer[k_row, 19]
            pref3 = p_layer[k_row, 21]
            if wl_nm < 1880.0 and e_ev < chi3 and w3 > 0.0 and pref3 > 0.0:
                d3 = (1.0 / 9.0) - e_ev / _RYD_H_EV
                n_eff = 1.0 / math.sqrt(d3 if d3 > 1.0e-12 else 1.0e-12)
                if n_eff > 3.5:
                    wu = hummer_mihalas_w_numba(T, n_eff, n_h1, n_he1, n_e)
                    frac = 1.0 - wu / w3
                    if frac > 0.0:
                        t_arg = (5.5 - n_eff) * 3.0
                        if t_arg > 50.0:
                            t_arg = 50.0
                        elif t_arg < -50.0:
                            t_arg = -50.0
                        taper = 1.0 / (1.0 + math.exp(t_arg))
                        rat = chi3 / e_ev
                        kap += pref3 * 387.474 * (rat * rat * rat) * frac * taper * stim

    # 4b) H I Kramers bound-free n = 7..40 with Seaton (1959) g_bf and per-level HM88 w(n)
    n_div_u = p_layer[k_row, 25]
    if T > 2200.0 and n_div_u > 0.0:
        e_ev_k = 1239.8419842 / (wl_nm if wl_nm > 1.0e-6 else 1.0e-6)
        kT_ev_k = (_K_BOLTZ * T) / _EV_TO_ERG
        arg_sk = e_ev_k / kT_ev_k
        if arg_sk > 500.0:
            arg_sk = 500.0
        stim_k = -math.expm1(-arg_sk)
        u_k = e_ev_k / _RYD_H_EV
        u13_k = u_k ** (1.0 / 3.0)
        u23_k = u13_k * u13_k
        coeff_k = 0.0
        for iq in range(34):
            if hbf_w[iq] <= 0.0:
                break
            chi_n = hbf_chi[iq]
            if e_ev_k >= chi_n:
                if hbf_ok[iq] != 0:
                    x_bf = chi_n / e_ev_k
                    g_bf = 1.0 + 0.1728 * u13_k * (1.0 - 2.0 * x_bf) - 0.0496 * u23_k * (
                        1.0 - (2.0 / 3.0) * x_bf + (2.0 / 3.0) * x_bf * x_bf
                    )
                    if g_bf < 0.1:
                        g_bf = 0.1
                    coeff_k += hbf_term[iq] * g_bf
        if coeff_k > 0.0:
            rr = _RYD_H_EV / e_ev_k
            kap += coeff_k * (rr * rr * rr) * stim_k

    # 5) Colgan+ (2016) H I / He I Rayleigh + Dalgarno & Williams (1962) H2 + Thomson scattering
    wl_r = wl_nm if wl_nm > 130.0 else 130.0
    lam_A = wl_r * 10.0
    il2 = 1.0 / (lam_A * lam_A)
    il4 = il2 * il2
    il6 = il4 * il2
    il8 = il4 * il4

    e2 = _E2RYD_CONST / (wl_r * 1.0e-7)
    e2_2 = e2 * e2
    e4 = e2_2 * e2_2
    e6 = e4 * e2_2
    e8 = e4 * e4

    sig_h1 = _SIGMA_THOMSON * (20.24 * e4 + 239.2 * e6 + 2256.0 * e8)
    sig_he = _SIGMA_THOMSON * (1.913 * e4 + 4.52 * e6 + 7.90 * e8)
    sig_h2 = 8.14e-13 * il4 + 1.28e-6 * il6 + 1.61 * il8
    sig = n_h1 * sig_h1 + n_h2 * sig_h2 + n_he1 * sig_he + n_e * _SIGMA_THOMSON

    return kap, sig


@njit(parallel=True, cache=True)
def opacity_all_layers_cpu_numba(
    stride: int,
    wl_full_nm: np.ndarray,
    p_layer: np.ndarray,
    atom_idx: np.ndarray,
    cont_table: np.ndarray,
    cont_w: np.ndarray,
    cont_act: np.ndarray,
    has_atom: bool,
    atom_ln_k: np.ndarray,
    Nmol: int,
    mol_flat: np.ndarray,
    mol_off: np.ndarray,
    mol_nT: np.ndarray,
    mol_idx: np.ndarray,
    mol_w: np.ndarray,
    Nlam_sub: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fused multi-threaded CPU opacity evaluation across all layers."""
    Nd = p_layer.shape[0]
    Nlam_full = len(wl_full_nm)
    out_kappa = np.empty((Nd, Nlam_sub), dtype=np.float64)
    out_sigma = np.empty((Nd, Nlam_sub), dtype=np.float64)

    n_chunks = 8 if Nlam_sub >= 4096 else 2
    total_tasks = Nd * n_chunks
    for task in prange(total_tasks):
        k = task // n_chunks
        ch = task % n_chunks
        l0 = (ch * Nlam_sub) // n_chunks
        l1 = ((ch + 1) * Nlam_sub) // n_chunks

        iT0 = atom_idx[k, 0]
        iT1 = atom_idx[k, 1]
        iP0 = atom_idx[k, 2]
        iP1 = atom_idx[k, 3]
        cT0 = atom_idx[k, 4]
        cT1 = atom_idx[k, 5]
        c_nact = atom_idx[k, 6]
        wT = p_layer[k, 22]
        wP = p_layer[k, 23]
        cwT = p_layer[k, 24]
        cw0 = 1.0 - cwT
        wa00 = (1.0 - wT) * (1.0 - wP)
        wa10 = wT * (1.0 - wP)
        wa01 = (1.0 - wT) * wP
        wa11 = wT * wP
        hbf_w, hbf_chi, hbf_term, hbf_ok = _hbf_level_constants_numba(p_layer, k)

        for l_sub in range(l0, l1):
            l_full = l_sub * stride
            wl_nm = wl_full_nm[l_full]
            kap, sig = _eval_continuum_analytic_numba(wl_nm, p_layer, k, hbf_w, hbf_chi, hbf_term, hbf_ok)

            for jj in range(c_nact):
                c = cont_act[k, jj]
                v0 = float(cont_table[cT0, c, l_full])
                v1 = float(cont_table[cT1, c, l_full])
                if v0 > 0.0 and v1 > 0.0:
                    cv = math.exp(cw0 * math.log(v0) + cwT * math.log(v1))
                else:
                    cv = cw0 * v0 + cwT * v1
                if cv > 0.0:
                    kap += cont_w[k, c] * cv

            if has_atom:
                lnk = (
                    wa00 * float(atom_ln_k[iT0, iP0, l_full])
                    + wa10 * float(atom_ln_k[iT1, iP0, l_full])
                    + wa01 * float(atom_ln_k[iT0, iP1, l_full])
                    + wa11 * float(atom_ln_k[iT1, iP1, l_full])
                )
                kap += math.exp(lnk)

            for m in range(Nmol):
                n_m = mol_w[k, m, 2]
                if n_m <= 1.0e-20:
                    continue
                wp = mol_w[k, m, 0]
                wt = mol_w[k, m, 1]
                ip0 = mol_idx[k, m, 0]
                ip1 = mol_idx[k, m, 1]
                it0 = mol_idx[k, m, 2]
                it1 = mol_idx[k, m, 3]
                nTm = mol_nT[m]
                base = mol_off[m]
                if ip0 == ip1:
                    r0 = base + (ip0 * nTm + it0) * Nlam_full + l_full
                    r1 = base + (ip0 * nTm + it1) * Nlam_full + l_full
                    lns = (1.0 - wt) * float(mol_flat[r0]) + wt * float(mol_flat[r1])
                else:
                    r00 = base + (ip0 * nTm + it0) * Nlam_full + l_full
                    r01 = base + (ip0 * nTm + it1) * Nlam_full + l_full
                    r10 = base + (ip1 * nTm + it0) * Nlam_full + l_full
                    r11 = base + (ip1 * nTm + it1) * Nlam_full + l_full
                    lns = (1.0 - wp) * ((1.0 - wt) * float(mol_flat[r00]) + wt * float(mol_flat[r01])) + wp * (
                        (1.0 - wt) * float(mol_flat[r10]) + wt * float(mol_flat[r11])
                    )
                if lns > 0.0:
                    lns = 0.0
                kap += n_m * math.exp(lns)

            out_kappa[k, l_sub] = kap
            out_sigma[k, l_sub] = sig

    return out_kappa, out_sigma


@njit(parallel=True, cache=True)
def rosseland_single_layer_cpu_numba(
    stride: int,
    wl_full_nm: np.ndarray,
    w_sub_cm: np.ndarray,
    p_layer: np.ndarray,
    atom_idx: np.ndarray,
    cont_table: np.ndarray,
    cont_w: np.ndarray,
    cont_act: np.ndarray,
    has_atom: bool,
    atom_ln_k: np.ndarray,
    Nmol: int,
    mol_flat: np.ndarray,
    mol_off: np.ndarray,
    mol_nT: np.ndarray,
    mol_idx: np.ndarray,
    mol_w: np.ndarray,
    Nlam_sub: int,
    use_precomp_dbdt: bool,
    dBdT_precomp: np.ndarray,
) -> float:
    """Fused multi-threaded CPU single-layer Rosseland volume opacity evaluation."""
    Nlam_full = len(wl_full_nm)
    n_chunks = 16 if Nlam_sub >= 4096 else 4
    c_num = np.zeros(n_chunks, dtype=np.float64)
    c_den = np.zeros(n_chunks, dtype=np.float64)

    iT0 = atom_idx[0]
    iT1 = atom_idx[1]
    iP0 = atom_idx[2]
    iP1 = atom_idx[3]
    cT0 = atom_idx[4]
    cT1 = atom_idx[5]
    c_nact = atom_idx[6]
    wT = p_layer[0, 22]
    wP = p_layer[0, 23]
    cwT = p_layer[0, 24]
    cw0 = 1.0 - cwT
    wa00 = (1.0 - wT) * (1.0 - wP)
    wa10 = wT * (1.0 - wP)
    wa01 = (1.0 - wT) * wP
    wa11 = wT * wP

    T = p_layer[0, 0]
    if T < 100.0:
        T = 100.0
    two_hc2 = 2.0 * _H_PLANCK * _C_LIGHT * _C_LIGHT
    hbf_w, hbf_chi, hbf_term, hbf_ok = _hbf_level_constants_numba(p_layer, 0)

    for ch in prange(n_chunks):
        l0 = (ch * Nlam_sub) // n_chunks
        l1 = ((ch + 1) * Nlam_sub) // n_chunks
        ln_acc = 0.0
        ld_acc = 0.0
        for l_sub in range(l0, l1):
            l_full = l_sub * stride
            wl_nm = wl_full_nm[l_full]
            kap, sig = _eval_continuum_analytic_numba(wl_nm, p_layer, 0, hbf_w, hbf_chi, hbf_term, hbf_ok)

            for jj in range(c_nact):
                c = cont_act[0, jj]
                v0 = float(cont_table[cT0, c, l_full])
                v1 = float(cont_table[cT1, c, l_full])
                if v0 > 0.0 and v1 > 0.0:
                    cv = math.exp(cw0 * math.log(v0) + cwT * math.log(v1))
                else:
                    cv = cw0 * v0 + cwT * v1
                if cv > 0.0:
                    kap += cont_w[0, c] * cv

            if has_atom:
                lnk = (
                    wa00 * float(atom_ln_k[iT0, iP0, l_full])
                    + wa10 * float(atom_ln_k[iT1, iP0, l_full])
                    + wa01 * float(atom_ln_k[iT0, iP1, l_full])
                    + wa11 * float(atom_ln_k[iT1, iP1, l_full])
                )
                kap += math.exp(lnk)

            for m in range(Nmol):
                n_m = mol_w[0, m, 2]
                if n_m <= 1.0e-20:
                    continue
                wp = mol_w[0, m, 0]
                wt = mol_w[0, m, 1]
                ip0 = mol_idx[0, m, 0]
                ip1 = mol_idx[0, m, 1]
                it0 = mol_idx[0, m, 2]
                it1 = mol_idx[0, m, 3]
                nTm = mol_nT[m]
                base = mol_off[m]
                if ip0 == ip1:
                    r0 = base + (ip0 * nTm + it0) * Nlam_full + l_full
                    r1 = base + (ip0 * nTm + it1) * Nlam_full + l_full
                    lns = (1.0 - wt) * float(mol_flat[r0]) + wt * float(mol_flat[r1])
                else:
                    r00 = base + (ip0 * nTm + it0) * Nlam_full + l_full
                    r01 = base + (ip0 * nTm + it1) * Nlam_full + l_full
                    r10 = base + (ip1 * nTm + it0) * Nlam_full + l_full
                    r11 = base + (ip1 * nTm + it1) * Nlam_full + l_full
                    lns = (1.0 - wp) * ((1.0 - wt) * float(mol_flat[r00]) + wt * float(mol_flat[r01])) + wp * (
                        (1.0 - wt) * float(mol_flat[r10]) + wt * float(mol_flat[r11])
                    )
                if lns > 0.0:
                    lns = 0.0
                kap += n_m * math.exp(lns)

            if use_precomp_dbdt:
                dBdT = dBdT_precomp[l_sub]
            else:
                wl_cm = wl_nm * 1.0e-7
                x = _C2_CM_K / (wl_cm * T)
                if x > 500.0:
                    dBdT = 0.0
                else:
                    ex = math.exp(x)
                    ex_m1 = (ex - 1.0) if x > 1.0e-5 else (x + 0.5 * x * x)
                    wl2 = wl_cm * wl_cm
                    wl5 = wl2 * wl2 * wl_cm
                    b_val = (two_hc2 / wl5) / ex_m1
                    fac = (x * ex / ex_m1) if x > 1.0e-5 else (1.0 + 0.5 * x)
                    dBdT = b_val * fac / T

            chi = kap + sig
            if chi < 1.0e-35:
                chi = 1.0e-35
            w = w_sub_cm[l_sub]
            ln_acc += (dBdT / chi) * w
            ld_acc += dBdT * w

        c_num[ch] = ln_acc
        c_den[ch] = ld_acc

    tot_num = 0.0
    tot_den = 0.0
    for ch in range(n_chunks):
        tot_num += c_num[ch]
        tot_den += c_den[ch]
    if tot_num < 1.0e-300:
        tot_num = 1.0e-300
    return tot_den / tot_num
