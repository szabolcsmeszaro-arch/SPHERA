"""1D Spherical Hydrostatic Equilibrium, Optical Depth Scale, and Henyey MLT Convection."""

from dataclasses import dataclass
import math
from typing import Callable, List, Optional, Tuple
import numpy as np

from .constants import G_GRAV, M_SUN, SIGMA_SB
from .eos_chemistry import EOSState, EOSSolver

# MARCS (2008) standard Henyey MLT parameters (Section 3.2, p. 954)
ALPHA_MLT = 1.5
Y_MLT = 0.076
NU_MLT = 8.0


def build_tau_ross_grid(n_depths: int = 72) -> Tuple[np.ndarray, np.ndarray]:
    """Standard ATLAS9 72-layer Rosseland optical depth grid (tau[55] = 1.0)."""
    log_tau = -6.875 + 0.125 * np.arange(n_depths, dtype=np.float64)
    tau = 10.0 ** log_tau
    return log_tau, tau


def henyey_mlt_point(
    T: float,
    P_gas: float,
    rho: float,
    c_p: float,
    Q_thermo: float,
    nabla_ad: float,
    g_loc: float,
    chi_ross: float,
    nabla_T: float,
    alpha_mlt: float = ALPHA_MLT,
    y_mlt: float = Y_MLT,
    nu_mlt: float = NU_MLT,
) -> Tuple[float, float]:
    """Compute (F_conv [erg/(cm^2 s)], v_conv [cm/s]) using Henyey et al. (1965) MLT."""
    d_nab = nabla_T - nabla_ad
    if d_nab <= 0.0 or g_loc <= 0.0 or rho <= 0.0 or chi_ross <= 0.0:
        return 0.0, 0.0

    H_p = P_gas / (g_loc * rho)
    l_mix = alpha_mlt * H_p
    tau_e = rho * chi_ross * l_mix

    # A_mlt defined so Gamma = A_mlt * sqrt(delta_Delta) and delta_Delta = Gamma/(1+Gamma) * d_nab
    v_scale = alpha_mlt * math.sqrt(g_loc * H_p * max(Q_thermo, 0.1) / nu_mlt)
    A_mlt = (rho * c_p * (1.0 + y_mlt * tau_e * tau_e) / (8.0 * SIGMA_SB * (T ** 3) * max(tau_e, 1.0e-30))) * v_scale

    # Solve Gamma * (1 + Gamma) = A_mlt^2 * d_nab -> Gamma = (sqrt(1 + 4 A^2 d_nab) - 1)/2
    # Wait: Gamma = A * sqrt(Gamma/(1+Gamma) * d_nab) -> Gamma^2 * (1+Gamma) / Gamma = A^2 d_nab -> Gamma*(1+Gamma) = A^2 d_nab!
    disc = 1.0 + 4.0 * A_mlt * A_mlt * d_nab
    Gamma = 0.5 * (math.sqrt(disc) - 1.0)
    delta_Delta = (Gamma / (1.0 + Gamma)) * d_nab
    # Suppress unphysical Henyey (1/tau_e) divergence in optically thin outer atmosphere (tau_e << 0.05)
    thin_damp = 1.0 if tau_e >= 0.05 else (tau_e / 0.05) ** 2
    v_conv = thin_damp * v_scale * math.sqrt(max(delta_Delta, 0.0))
    F_conv = thin_damp * 0.5 * rho * c_p * T * v_conv * alpha_mlt * delta_Delta
    return F_conv, v_conv


def henyey_mlt_point_and_dnabla(
    T: float,
    P_gas: float,
    rho: float,
    c_p: float,
    Q_thermo: float,
    nabla_ad: float,
    g_loc: float,
    chi_ross: float,
    nabla_T: float,
    alpha_mlt: float = ALPHA_MLT,
    y_mlt: float = Y_MLT,
    nu_mlt: float = NU_MLT,
) -> Tuple[float, float, float]:
    """Compute (F_conv, v_conv, dF_conv/d(nabla_T)) analytically using Henyey (1965) MLT."""
    d_nab = nabla_T - nabla_ad
    if d_nab <= 0.0 or g_loc <= 0.0 or rho <= 0.0 or chi_ross <= 0.0:
        return 0.0, 0.0, 0.0

    H_p = P_gas / (g_loc * rho)
    l_mix = alpha_mlt * H_p
    tau_e = rho * chi_ross * l_mix

    v_scale = alpha_mlt * math.sqrt(g_loc * H_p * max(Q_thermo, 0.1) / nu_mlt)
    A_mlt = (rho * c_p * (1.0 + y_mlt * tau_e * tau_e) / (8.0 * SIGMA_SB * (T ** 3) * max(tau_e, 1.0e-30))) * v_scale

    disc = 1.0 + 4.0 * A_mlt * A_mlt * d_nab
    sq = math.sqrt(disc)
    Gamma = 0.5 * (sq - 1.0)
    one_p_G = 1.0 + Gamma
    delta_Delta = (Gamma / one_p_G) * d_nab
    thin_damp = 1.0 if tau_e >= 0.05 else (tau_e / 0.05) ** 2
    v_conv = thin_damp * v_scale * math.sqrt(max(delta_Delta, 0.0))
    F_conv = thin_damp * 0.5 * rho * c_p * T * v_conv * alpha_mlt * delta_Delta

    dGamma_dd = (A_mlt * A_mlt) / sq
    ddelta_dd = (Gamma / one_p_G) + d_nab * dGamma_dd / (one_p_G * one_p_G)
    dF_dnabla = 1.5 * (F_conv / max(delta_Delta, 1.0e-30)) * ddelta_dd
    return F_conv, v_conv, dF_dnabla


def compute_convection_profile(
    T: np.ndarray,
    P_gas: np.ndarray,
    r: np.ndarray,
    eos_states: List[EOSState],
    chi_ross: np.ndarray,
    mass_g: float,
    alpha_mlt: float = ALPHA_MLT,
    k_min_conv: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate convective flux and velocity at shell midpoints (Nd-1,) and layers (Nd,)."""
    Nd = len(T)
    F_conv_mid = np.zeros(Nd - 1, dtype=np.float64)
    v_conv_mid = np.zeros(Nd - 1, dtype=np.float64)

    for k in range(max(0, k_min_conv), Nd - 1):
        dlnP = math.log(max(P_gas[k + 1], 1.0e-30) / max(P_gas[k], 1.0e-30))
        if dlnP <= 1.0e-8:
            continue
        nabla_T = math.log(max(T[k + 1], 100.0) / max(T[k], 100.0)) / dlnP
        Tm = math.sqrt(T[k] * T[k + 1])
        Pm = math.sqrt(P_gas[k] * P_gas[k + 1])
        rhom = math.sqrt(eos_states[k].rho * eos_states[k + 1].rho)
        cpm = 0.5 * (eos_states[k].c_p + eos_states[k + 1].c_p)
        Qm = 0.5 * (eos_states[k].Q_thermo + eos_states[k + 1].Q_thermo)
        nad_m = 0.5 * (eos_states[k].nabla_ad + eos_states[k + 1].nabla_ad)
        chim = math.sqrt(chi_ross[k] * chi_ross[k + 1])
        rm = 0.5 * (r[k] + r[k + 1])
        gm = G_GRAV * mass_g / (rm * rm)

        Fc, vc = henyey_mlt_point(Tm, Pm, rhom, cpm, Qm, nad_m, gm, chim, nabla_T, alpha_mlt=alpha_mlt)
        F_conv_mid[k] = Fc
        v_conv_mid[k] = vc

    F_conv_layer = np.zeros(Nd, dtype=np.float64)
    v_conv_layer = np.zeros(Nd, dtype=np.float64)
    F_conv_layer[0] = F_conv_mid[0]
    v_conv_layer[0] = v_conv_mid[0]
    for k in range(1, Nd - 1):
        F_conv_layer[k] = 0.5 * (F_conv_mid[k - 1] + F_conv_mid[k])
        v_conv_layer[k] = 0.5 * (v_conv_mid[k - 1] + v_conv_mid[k])
    F_conv_layer[Nd - 1] = F_conv_mid[Nd - 2]
    v_conv_layer[Nd - 1] = v_conv_mid[Nd - 2]

    return F_conv_mid, v_conv_mid, F_conv_layer, v_conv_layer


@dataclass
class HSEStructure:
    """Converged spherical hydrostatic structure on the 72-layer tau_Ross grid."""

    T: np.ndarray
    P_gas: np.ndarray
    r: np.ndarray
    rhox: np.ndarray
    chi_ross: np.ndarray
    eos_states: List[EOSState]
    R1: float


def integrate_spherical_hse(
    T: np.ndarray,
    tau_ross: np.ndarray,
    logg: float,
    g_rad: np.ndarray,
    chi_ross_fn: Callable[[int, float, float], Tuple[EOSState, float]],
    P_guess: np.ndarray,
    mass_msun: float = 1.0,
    tau_ref_idx: int = 55,
    with_thermo: bool = True,
    r_guess: Optional[np.ndarray] = None,
    eos_solver: Optional[EOSSolver] = None,
) -> HSEStructure:
    """Integrate 1D spherical HSE + radius ODEs so r[tau_ref_idx] == R1 (tau_Ross = 1.0).

    chi_ross_fn(layer_idx, T_k, P_k) -> (EOSState, chi_ross [cm^2/g])
    """
    Nd = len(T)
    mass_g = mass_msun * M_SUN
    g1 = 10.0 ** float(logg)
    R1 = math.sqrt(G_GRAV * mass_g / g1)
    ln_tau = np.log(tau_ross)
    dln_tau = np.diff(ln_tau)

    P_gas = P_guess.copy()
    r = np.full(Nd, R1, dtype=np.float64)
    r[0] = float(r_guess[0]) if r_guess is not None else (R1 * 1.15)
    chi_ross = np.empty(Nd, dtype=np.float64)
    eos_states: List[EOSState] = [None] * Nd  # type: ignore

    r0_prev: Optional[float] = None
    err_prev: Optional[float] = None

    for _outer in range(8):
        r0_cur = float(r[0])
        # Top boundary k=0: P_0 = tau_0 * g_eff(r_0) / chi_Ross(T_0, P_0)
        g_grav_0 = G_GRAV * mass_g / (r[0] * r[0])
        g_eff_0 = max(g_grav_0 - g_rad[0], 0.05 * g_grav_0)
        pk = max(P_gas[0], 1.0e-8)
        for _top_it in range(6):
            st0, chi0 = chi_ross_fn(0, float(T[0]), pk)
            pk_new = tau_ross[0] * g_eff_0 / max(chi0, 1.0e-12)
            pk = math.exp(0.55 * math.log(max(pk_new, 1.0e-12)) + 0.45 * math.log(max(pk, 1.0e-12)))
            if abs(pk_new - pk) / max(pk, 1.0e-30) < 1.0e-4:
                break
        P_gas[0] = pk
        eos_states[0], chi_ross[0] = chi_ross_fn(0, float(T[0]), pk)

        # Downward predictor-corrector integration in ln(tau_Ross)
        for k in range(1, Nd):
            dl = dln_tau[k - 1]
            g_prev = G_GRAV * mass_g / (r[k - 1] * r[k - 1])
            ge_prev = max(g_prev - g_rad[k - 1], 0.05 * g_prev)
            rhs_p_prev = tau_ross[k - 1] * ge_prev / max(chi_ross[k - 1], 1.0e-12)
            rhs_r_prev = tau_ross[k - 1] / max(eos_states[k - 1].rho * chi_ross[k - 1], 1.0e-30)

            pk_pred = max(P_gas[k - 1] + dl * rhs_p_prev, P_gas[k - 1] * 1.02)
            rk_pred = max(r[k - 1] - dl * rhs_r_prev, 0.1 * R1)

            pk_cur = pk_pred
            rk_cur = rk_pred
            for _corr in range(2):
                stk, chik = chi_ross_fn(k, float(T[k]), pk_cur)
                gk = G_GRAV * mass_g / (rk_cur * rk_cur)
                gek = max(gk - g_rad[k], 0.05 * gk)
                rhs_p_cur = tau_ross[k] * gek / max(chik, 1.0e-12)
                rhs_r_cur = tau_ross[k] / max(stk.rho * chik, 1.0e-30)
                pk_cur = max(P_gas[k - 1] + 0.5 * dl * (rhs_p_prev + rhs_p_cur), P_gas[k - 1] * 1.005)
                rk_cur = max(r[k - 1] - 0.5 * dl * (rhs_r_prev + rhs_r_cur), 0.1 * R1)

            P_gas[k] = pk_cur
            r[k] = rk_cur
            eos_states[k], chi_ross[k] = chi_ross_fn(k, float(T[k]), pk_cur)

        # Damped / secant r_0 update so r[tau_ref_idx] converges to R1 without oscillating
        err_r = R1 - float(r[tau_ref_idx])
        if abs(err_r) / R1 < 1.0e-6:
            r += err_r
            break

        z0_rel = max((r0_cur - float(r[tau_ref_idx])) / R1, 0.0)
        dr0_damp = err_r / (1.0 + 2.0 * z0_rel)
        if r0_prev is not None and err_prev is not None and abs(err_r - err_prev) > 1.0e-12 * R1:
            slope = (r0_cur - r0_prev) / (err_r - err_prev)
            # err_r = R1 - r55(r0); d(err_r)/dr0 < 0, so newton step is -err_r * slope
            dr0_sec = -err_r * slope
            # Use secant if it agrees in sign and is well-behaved
            if dr0_sec * err_r > 0.0 and abs(dr0_sec) < 3.0 * abs(dr0_damp):
                dr0 = dr0_sec
            else:
                dr0 = dr0_damp
        else:
            dr0 = dr0_damp

        dr0 = max(-0.4 * R1, min(0.4 * R1, dr0))
        r0_prev = r0_cur
        err_prev = err_r
        r += err_r
        if _outer < 7:
            r[0] = max(r0_cur + dr0, R1 * 1.0001)

    if with_thermo and eos_solver is not None:
        if hasattr(eos_solver, "solve_batch"):
            x_inits = [getattr(st, "_x_vec", None) for st in eos_states]
            eos_states = eos_solver.solve_batch(T, P_gas, with_thermo=True, x_inits=x_inits)
        else:
            eos_solver._warm_x = None
            for k in range(Nd):
                eos_states[k] = eos_solver.solve(float(T[k]), float(P_gas[k]), with_thermo=True)

    # Radial column mass RHOX [g / cm^2]
    rhox = np.empty(Nd, dtype=np.float64)
    rhox[0] = tau_ross[0] / max(chi_ross[0], 1.0e-12)
    for k in range(1, Nd):
        dl = dln_tau[k - 1]
        f0 = tau_ross[k - 1] / max(chi_ross[k - 1], 1.0e-12)
        f1 = tau_ross[k] / max(chi_ross[k], 1.0e-12)
        rhox[k] = rhox[k - 1] + 0.5 * dl * (f0 + f1)

    return HSEStructure(
        T=T.copy(),
        P_gas=P_gas,
        r=r,
        rhox=rhox,
        chi_ross=chi_ross,
        eos_states=eos_states,
        R1=R1,
    )
