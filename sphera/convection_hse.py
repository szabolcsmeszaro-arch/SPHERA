"""1D Spherical Hydrostatic Equilibrium, Optical Depth Scale, and Henyey MLT Convection."""

from dataclasses import dataclass
import math
from typing import Callable, List, Optional, Tuple, Union
import numpy as np

from .constants import G_GRAV, M_SUN, PLANE_PARALLEL_LOGG_MIN, SIGMA_SB
from .eos_chemistry import EOSState, EOSSolver

# MARCS (2008) standard Henyey MLT parameters (Section 3.2, p. 954)
ALPHA_MLT = 1.5
Y_MLT = 0.076
NU_MLT = 8.0

# Magic, Weiss & Asplund (2015, A&A 573, A89; arXiv:1403.1062) 3D Stagger-grid MLT calibration
# Same Henyey et al. (1965) formulation (nu=8, y=0.076, beta=0). Table B.1 polynomial fits:
#   x = (Teff - 5777) / 1000, y = logg - 4.44
#   f(x, y) = a0 + (a1 + (a3 + a5*x + a6*y)*x + a4*y)*x + a2*y
MAGIC2015_FEH_GRID: Tuple[float, ...] = (-3.0, -2.0, -1.0, -0.5, 0.0, 0.5)

MAGIC2015_COEFFS_SBOT: dict = {
    -3.0: (2.13397360,  0.05330705, 0.22228307, -0.19292034, 0.22541197, -0.06493668, 0.02723039),
    -2.0: (2.01099658,  0.01230849, 0.16089396, -0.04127175, 0.18048579, -0.05957744, 0.07440862),
    -1.0: (1.96994460, -0.14370964, 0.14900418,  0.00115447, 0.05283657, -0.03347076, 0.03782256),
    -0.5: (1.95635712, -0.13364510, 0.13382454,  0.02749096, 0.04912460, -0.04804536, 0.05795566),
     0.0: (1.97607815, -0.11007132, 0.17560548,  0.00397791, 0.10333613, -0.05869070, 0.08055718),
     0.5: (1.97373939, -0.13429013, 0.16320105,  0.03213152, 0.04675864, -0.02560510, 0.05287061),
}

MAGIC2015_COEFFS_DS: dict = {
    -3.0: (2.32452703, -0.01166212, 0.29351541, -0.17113568, 0.30502114, -0.11259495, 0.07783704),
    -2.0: (2.22904897, -0.06863265, 0.24814114, -0.04372929, 0.22952285, -0.08884621, 0.11280482),
    -1.0: (2.13189578, -0.13557833, 0.19569437,  0.03977120, 0.10923155, -0.07456533, 0.11053021),
    -0.5: (2.08065319, -0.11715591, 0.13925005,  0.10587439, 0.06301484, -0.10459623, 0.14323266),
     0.0: (2.07706857, -0.07928257, 0.15337647,  0.04106182, 0.09879519, -0.10897204, 0.13737732),
     0.5: (2.06006479, -0.07569695, 0.18375048,  0.01806064, 0.16093068, -0.11088019, 0.16478878),
}

# CCW convex hull of the nominal Magic et al. (2015) Table A.1 Stagger-grid nodes in (Teff, logg)
MAGIC2015_HULL_TG: Tuple[Tuple[float, float], ...] = (
    (4000.0, 1.5),
    (5000.0, 2.0),
    (7000.0, 4.5),
    (5500.0, 5.0),
    (4500.0, 5.0),
    (4000.0, 2.5),
)
_MAGIC2015_HULL_XY: Tuple[Tuple[float, float], ...] = tuple(
    ((t - 5777.0) / 1000.0, g - 4.44) for t, g in MAGIC2015_HULL_TG
)


def _point_in_convex_ccw(px: float, py: float, poly: Tuple[Tuple[float, float], ...]) -> bool:
    """Return True if (px, py) lies inside or on the boundary of a CCW convex polygon."""
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1) < -1.0e-12:
            return False
    return True


def _clamp_magic2015_params(teff: float, logg: float, feh: float) -> Tuple[float, float, float, bool]:
    """Clamp (Teff, logg, [Fe/H]) to the Magic et al. (2015) Stagger-grid convex hull boundary."""
    x0 = (float(teff) - 5777.0) / 1000.0
    y0 = float(logg) - 4.44
    tg_clamped = False
    xc, yc = x0, y0
    if not _point_in_convex_ccw(x0, y0, _MAGIC2015_HULL_XY):
        tg_clamped = True
        best_d2 = math.inf
        best_pt = (x0, y0)
        n = len(_MAGIC2015_HULL_XY)
        for i in range(n):
            x1, y1 = _MAGIC2015_HULL_XY[i]
            x2, y2 = _MAGIC2015_HULL_XY[(i + 1) % n]
            dx, dy = x2 - x1, y2 - y1
            seg2 = dx * dx + dy * dy
            t = 0.0 if seg2 == 0.0 else max(0.0, min(1.0, ((x0 - x1) * dx + (y0 - y1) * dy) / seg2))
            qx, qy = x1 + t * dx, y1 + t * dy
            d2 = (x0 - qx) ** 2 + (y0 - qy) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_pt = (qx, qy)
        xc, yc = best_pt

    teff_c = xc * 1000.0 + 5777.0
    logg_c = yc + 4.44
    feh_lo, feh_hi = MAGIC2015_FEH_GRID[0], MAGIC2015_FEH_GRID[-1]
    feh_val = float(feh)
    feh_c = max(feh_lo, min(feh_hi, feh_val))
    feh_clamped = feh_c != feh_val
    return teff_c, logg_c, feh_c, (tg_clamped or feh_clamped)


def _eval_magic2015_poly(x: float, y: float, coeffs: Tuple[float, ...]) -> float:
    """Evaluate Magic et al. (2015) Eq. (7) polynomial fit at normalized (x, y)."""
    a0, a1, a2, a3, a4, a5, a6 = coeffs
    return a0 + (a1 + (a3 + a5 * x + a6 * y) * x + a4 * y) * x + a2 * y


def _get_magic2015_table(calibration: str) -> Tuple[dict, str]:
    cal_norm = calibration.strip().lower()
    if cal_norm == "sbot":
        return MAGIC2015_COEFFS_SBOT, "sbot"
    if cal_norm in ("ds", "ssj"):
        return MAGIC2015_COEFFS_DS, "ds"
    raise ValueError(f"Unknown Magic et al. (2015) calibration '{calibration}'; expected 'sbot' or 'ds'.")


def magic2015_alpha_mlt(
    teff: float,
    logg: float,
    feh: float,
    calibration: str = "sbot",
) -> float:
    """Return 3D-calibrated alpha_MLT (Magic et al. 2015), clamping to the Stagger-grid boundary."""
    table, _ = _get_magic2015_table(calibration)
    teff_c, logg_c, feh_c, _ = _clamp_magic2015_params(teff, logg, feh)
    x = (teff_c - 5777.0) / 1000.0
    y = logg_c - 4.44

    for i in range(len(MAGIC2015_FEH_GRID) - 1):
        z0 = MAGIC2015_FEH_GRID[i]
        z1 = MAGIC2015_FEH_GRID[i + 1]
        if z0 <= feh_c <= z1:
            w = (feh_c - z0) / (z1 - z0)
            v0 = _eval_magic2015_poly(x, y, table[z0])
            v1 = _eval_magic2015_poly(x, y, table[z1])
            return float((1.0 - w) * v0 + w * v1)
    return float(_eval_magic2015_poly(x, y, table[MAGIC2015_FEH_GRID[-1]]))


def resolve_alpha_mlt(
    alpha_mlt: Union[float, str],
    teff: float,
    logg: float,
    feh: float,
) -> Tuple[float, str]:
    """Resolve user alpha_mlt setting (positive float or 'magic2015' preset) to (value, source_tag)."""
    if isinstance(alpha_mlt, str):
        key = alpha_mlt.strip().lower()
        if key in ("magic2015", "magic2015_sbot", "3d", "stagger"):
            cal = "sbot"
        elif key in ("magic2015_ds", "magic2015_ssj", "3d_ds"):
            cal = "ds"
        else:
            raise ValueError(
                f"Unknown alpha_mlt preset '{alpha_mlt}'; use a positive number or "
                "'magic2015' / 'magic2015_sbot' / 'magic2015_ds'."
            )
        teff_c, logg_c, feh_c, was_clamped = _clamp_magic2015_params(teff, logg, feh)
        val = magic2015_alpha_mlt(teff, logg, feh, calibration=cal)
        if was_clamped:
            src = f"magic2015({cal}, clamped to Teff={teff_c:.0f}K, logg={logg_c:.2f}, [M/H]={feh_c:+.2f})"
        else:
            src = f"magic2015({cal})"
        return val, src

    if isinstance(alpha_mlt, bool) or not isinstance(alpha_mlt, (int, float)):
        raise ValueError(f"alpha_mlt must be a positive float or preset string, got {alpha_mlt!r}")
    val_f = float(alpha_mlt)
    if not math.isfinite(val_f) or val_f <= 0.0:
        raise ValueError(f"alpha_mlt must be finite and > 0, got {alpha_mlt!r}")
    return val_f, "fixed"


def resolve_geometry(geometry: str, logg: float) -> bool:
    """Return True for a plane-parallel model, False for a spherical one.

    geometry: "auto" (plane-parallel when log g >= PLANE_PARALLEL_LOGG_MIN = 4.0, spherical below),
    "plane-parallel" or "spherical".
    """
    g = str(geometry).strip().lower().replace("_", "-")
    if g == "auto":
        return float(logg) >= PLANE_PARALLEL_LOGG_MIN
    if g in ("plane-parallel", "pp", "planeparallel"):
        return True
    if g in ("spherical", "sph", "sphere"):
        return False
    raise ValueError(f"geometry must be 'auto', 'plane-parallel' or 'spherical', got {geometry!r}")


def geometry_label(plane_parallel: bool) -> str:
    """Human-readable geometry name used in logs and output headers."""
    return "Plane-parallel" if plane_parallel else "Spherical"


def build_tau_ross_grid(n_depths: int = 72) -> Tuple[np.ndarray, np.ndarray]:
    """Uniform log10(tau_Ross) grid spanning [-6.875, +2.0] (72 layers: tau[55]=1.0; supports 144)."""
    n_d = int(n_depths)
    if n_d < 2:
        raise ValueError(f"n_depths must be >= 2, got {n_depths}")
    log_tau = np.linspace(-6.875, 2.0, n_d, dtype=np.float64)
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

    # Solve Gamma * (1 + Gamma) = A_mlt^2 * d_nab in cancellation-free rationalized form
    x_ab = A_mlt * A_mlt * d_nab
    sq = math.sqrt(1.0 + 4.0 * x_ab)
    Gamma = (2.0 * x_ab) / (1.0 + sq)
    delta_Delta = (Gamma / (1.0 + Gamma)) * d_nab
    v_conv = v_scale * math.sqrt(max(delta_Delta, 0.0))
    F_conv = 0.5 * rho * c_p * T * v_conv * alpha_mlt * delta_Delta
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

    x_ab = A_mlt * A_mlt * d_nab
    sq = math.sqrt(1.0 + 4.0 * x_ab)
    Gamma = (2.0 * x_ab) / (1.0 + sq)
    one_p_G = 1.0 + Gamma
    delta_Delta = (Gamma / one_p_G) * d_nab
    v_conv = v_scale * math.sqrt(max(delta_Delta, 0.0))
    F_conv = 0.5 * rho * c_p * T * v_conv * alpha_mlt * delta_Delta

    dGamma_dd = (A_mlt * A_mlt) / sq
    ddelta_dd = (Gamma / one_p_G) + d_nab * dGamma_dd / (one_p_G * one_p_G)
    dF_dnabla = 0.75 * rho * c_p * T * alpha_mlt * v_conv * ddelta_dd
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
    g_rad: Optional[np.ndarray] = None,
    g_const: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate convective flux and velocity at shell midpoints (Nd-1,) and layers (Nd,).

    g_const: constant gravity [cm/s^2] for plane-parallel models; None uses g(r) = GM/r^2.
    """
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
        if g_const is not None:
            gm = float(g_const)
        else:
            rm = 0.5 * (r[k] + r[k + 1])
            gm = G_GRAV * mass_g / (rm * rm)
        if g_rad is not None:
            gm = max(gm - 0.5 * (float(g_rad[k]) + float(g_rad[k + 1])), 0.05 * gm)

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
    """Converged hydrostatic structure on the Nd-layer tau_Ross grid.

    Spherical: r is the radius. Plane-parallel: r = R1 + z is the height z above tau_Ross = 1 offset by R1
    (gravity is constant; only differences of r enter the physics).
    """

    T: np.ndarray
    P_gas: np.ndarray
    r: np.ndarray
    rhox: np.ndarray
    chi_ross: np.ndarray
    eos_states: List[EOSState]
    R1: float
    r0_converged: bool = True
    plane_parallel: bool = False
    r0_shortcut: bool = False     # True: r was shifted after one pass (shift_r0_tol) instead of iterated to 1e-6
    r0_rel_err: float = 0.0       # |R1 - r(tau_Ross = 1)| / R1 before the final shift (g(r) is consistent to ~2x this)


# The r_0 shift shortcut is used only for compact atmospheres. The shifted r_0 is carried into the next solver
# iteration undamped; the fixed-point gain of that step is about 2 (z0/R1) / (1 + 0.5 z0/R1), which reaches 1
# (oscillation instead of contraction) at z0/R1 = 2/3. Below 0.5 the gain is < 0.8 (a 2900 K, log g = -0.5 giant
# reaches z0/R1 = 0.47 and converges with the shift); more extended atmospheres
# always use the damped outer iteration.
SHIFT_R0_MAX_Z0 = 0.5

# Outer r_0 iteration: largest accepted secant step in units of the damped step err_r / (1 + 2 z0/R1). The correct step
# is err_r / (dr_ref/dr_0); dr_ref/dr_0 falls from ~1 (compact) to ~0.4 at z0/R1 = 0.4 (ratio ~4.5; > 20 at 1.3). The former
# limit of 3 rejected it there, and the damped steps alone were too slow for 16 passes. The step is also capped at 0.4 R1.
R0_SECANT_MAX_RATIO = 50.0


def _log_mean_pos(a: float, b: float) -> float:
    """Exact logarithmic mean of positive scalars (integrates exponential f(x) exactly)."""
    if a <= 0.0 or b <= 0.0:
        return 0.5 * (a + b)
    s = a + b
    diff = b - a
    if abs(diff) <= 1.0e-4 * s:
        u = diff / s
        return 0.5 * s * (1.0 - (1.0 / 3.0) * u * u)
    return diff / math.log(b / a)


def integrate_spherical_hse(
    T: np.ndarray,
    tau_ross: np.ndarray,
    logg: float,
    g_rad: np.ndarray,
    chi_ross_fn: Callable[[int, float, float], Tuple[EOSState, float]],
    P_guess: np.ndarray,
    mass_msun: float = 1.0,
    tau_ref_idx: Optional[int] = None,
    with_thermo: bool = True,
    r_guess: Optional[np.ndarray] = None,
    eos_solver: Optional[EOSSolver] = None,
    plane_parallel: bool = False,
    n_corr: int = 3,
    corr_tol: float = 0.0,
    shift_r0_tol: float = 0.0,
) -> HSEStructure:
    """Integrate 1D HSE + radius ODEs so r(tau_Ross = 1.0) == R1.

    chi_ross_fn(layer_idx, T_k, P_k) -> (EOSState, chi_ross [cm^2/g])
    plane_parallel: constant gravity g = 10^logg; r is then a height coordinate (r = R1 + z) and a single
    downward pass plus a shift fixes r(tau_Ross = 1) = R1 (no outer r_0 iteration needed).
    n_corr: maximum number of corrector steps per layer; corr_tol > 0 stops the corrector early once the relative
    change of P and r falls below it (0 = always n_corr steps).
    shift_r0_tol > 0 (spherical): if the first downward pass misses r(tau_Ross = 1) = R1 by less than
    shift_r0_tol * R1 and z0/R1 < SHIFT_R0_MAX_Z0, shift r instead of re-integrating. g(r) is then consistent only
    to ~2 * shift_r0_tol, so the result is flagged (r0_shortcut=True, r0_converged=False) and must not be used as a
    final model; the solver carries r_0 over between iterations, so the mismatch shrinks as the model converges.
    0 = always iterate to 1e-6.
    """
    Nd = len(T)
    mass_g = mass_msun * M_SUN
    g1 = 10.0 ** float(logg)
    R1 = math.sqrt(G_GRAV * mass_g / g1)
    log10_tau = np.log10(tau_ross)
    ln_tau = np.log(tau_ross)
    dln_tau = np.diff(ln_tau)
    pp = bool(plane_parallel)
    # Plane-parallel heights may go below 0.1 R1 only for absurdly extended forced-pp models; never clamp them
    r_floor = -math.inf if pp else 0.1 * R1

    def _g_of_r(rr: float) -> float:
        return g1 if pp else G_GRAV * mass_g / (rr * rr)

    P_gas = P_guess.copy()
    r = np.full(Nd, R1, dtype=np.float64)
    r[0] = float(r_guess[0]) if r_guess is not None else (R1 * 1.15)
    chi_ross = np.empty(Nd, dtype=np.float64)
    eos_states: List[EOSState] = [None] * Nd  # type: ignore

    r0_prev: Optional[float] = None
    err_prev: Optional[float] = None
    r0_converged = False
    r0_shortcut = False
    last_rel_err_r = 0.0
    a_top = 0.0

    for _outer in range(16):
        r0_cur = float(r[0])
        # Top boundary k=0 for power-law opacity chi ~ P^a: P_0 = (1 + a) * tau_0 * g_eff(r_0) / chi_Ross(T_0, P_0)
        g_grav_0 = _g_of_r(float(r[0]))
        g_eff_0 = max(g_grav_0 - g_rad[0], 0.05 * g_grav_0)
        pk = max(P_gas[0], 1.0e-8)
        dlnP_top = 0.05
        for _top_it in range(15):
            _, chi0 = chi_ross_fn(0, float(T[0]), pk)
            if _top_it < 4:
                _, chi_hi = chi_ross_fn(0, float(T[0]), pk * math.exp(dlnP_top))
                _, chi_lo = chi_ross_fn(0, float(T[0]), max(pk * math.exp(-dlnP_top), 1.0e-12))
                a_top = min(
                    max(math.log(max(chi_hi, 1.0e-30) / max(chi_lo, 1.0e-30)) / (2.0 * dlnP_top), 0.0),
                    1.5,
                )
            pk_new = (1.0 + a_top) * tau_ross[0] * g_eff_0 / max(chi0, 1.0e-12)
            rel_pk = abs(pk_new - pk) / max(pk, 1.0e-30)
            w_damp = 1.0 / (1.0 + a_top)
            pk = max(min(math.exp(w_damp * math.log(max(pk_new, 1.0e-12)) + (1.0 - w_damp) * math.log(max(pk, 1.0e-12))), 1.0e12), 1.0e-8)
            if rel_pk < 1.0e-6:
                pk = max(min(pk_new, 1.0e12), 1.0e-8)
                break
        P_gas[0] = pk
        eos_states[0], chi_ross[0] = chi_ross_fn(0, float(T[0]), pk)

        # Downward predictor-corrector integration in ln(tau_Ross)
        ref_dl = 0.125 * math.log(10.0)
        for k in range(1, Nd):
            dl = dln_tau[k - 1]
            dl_scale = dl / ref_dl
            g_prev = _g_of_r(float(r[k - 1]))
            ge_prev = max(g_prev - g_rad[k - 1], 0.05 * g_prev)
            rhs_p_prev = tau_ross[k - 1] * ge_prev / max(chi_ross[k - 1], 1.0e-12)
            rhs_r_prev = tau_ross[k - 1] / max(eos_states[k - 1].rho * chi_ross[k - 1], 1.0e-30)

            pk_pred = max(P_gas[k - 1] + dl * rhs_p_prev, P_gas[k - 1] * (1.0 + 0.02 * dl_scale))
            rk_pred = max(r[k - 1] - dl * rhs_r_prev, r_floor)

            pk_cur = pk_pred
            rk_cur = rk_pred
            for _corr in range(n_corr):
                stk, chik = chi_ross_fn(k, float(T[k]), pk_cur)
                gk = _g_of_r(rk_cur)
                gek = max(gk - g_rad[k], 0.05 * gk)
                rhs_p_cur = tau_ross[k] * gek / max(chik, 1.0e-12)
                rhs_r_cur = tau_ross[k] / max(stk.rho * chik, 1.0e-30)
                pk_old, rk_old = pk_cur, rk_cur
                pk_cur = max(P_gas[k - 1] + dl * _log_mean_pos(rhs_p_prev, rhs_p_cur), P_gas[k - 1] * (1.0 + 0.005 * dl_scale))
                rk_cur = max(r[k - 1] - dl * _log_mean_pos(rhs_r_prev, rhs_r_cur), r_floor)
                if corr_tol > 0.0 and abs(pk_cur - pk_old) <= corr_tol * pk_cur and abs(rk_cur - rk_old) <= corr_tol * abs(r[k - 1] - rk_cur + 1.0e-30) + 1.0e-12 * R1:
                    break

            P_gas[k] = pk_cur
            r[k] = rk_cur
            eos_states[k], chi_ross[k] = chi_ross_fn(k, float(T[k]), pk_cur)

        # Damped / secant r_0 update so r(tau_Ross = 1.0) converges to R1 without oscillating
        r_ref = float(r[tau_ref_idx]) if tau_ref_idx is not None else float(np.interp(0.0, log10_tau, r))
        err_r = R1 - r_ref
        last_rel_err_r = abs(err_r) / max(R1, 1.0)
        z0_rel = max((r0_cur - r_ref) / R1, 0.0)
        strict_ok = pp or last_rel_err_r < 1.0e-6
        if strict_ok or (_outer == 0 and last_rel_err_r < shift_r0_tol and z0_rel < SHIFT_R0_MAX_Z0):
            # Plane-parallel: the structure does not depend on r_0, so one shift places tau_Ross = 1 at R1
            r += err_r
            r0_converged = strict_ok
            r0_shortcut = not strict_ok
            break

        dr0_damp = err_r / (1.0 + 2.0 * z0_rel)
        if r0_prev is not None and err_prev is not None and abs(err_r - err_prev) > 1.0e-12 * R1:
            slope = (r0_cur - r0_prev) / (err_r - err_prev)
            # err_r = R1 - r55(r0); d(err_r)/dr0 < 0, so newton step is -err_r * slope
            dr0_sec = -err_r * slope
            # Use secant if it agrees in sign and is well-behaved
            if dr0_sec * err_r > 0.0 and abs(dr0_sec) < R0_SECANT_MAX_RATIO * abs(dr0_damp):
                dr0 = dr0_sec
            else:
                dr0 = dr0_damp
        else:
            dr0 = dr0_damp

        dr0 = max(-0.4 * R1, min(0.4 * R1, dr0))
        r0_prev = r0_cur
        err_prev = err_r
        if _outer < 15:
            r[0] = max(r0_cur + dr0, R1 * (1.0 + 1.0e-7))

    if not r0_converged and not r0_shortcut:
        print(
            f"[HSE] WARNING: Outer radius r0 iteration did not converge in 16 iterations "
            f"(rel err = {last_rel_err_r:.3e})."
        )

    if with_thermo and eos_solver is not None:
        if hasattr(eos_solver, "solve_batch"):
            x_inits = [getattr(st, "_x_vec", None) for st in eos_states]
            eos_states = eos_solver.solve_batch(T, P_gas, with_thermo=True, x_inits=x_inits)
        else:
            eos_solver._warm_x = None
            for k in range(Nd):
                eos_states[k] = eos_solver.solve(float(T[k]), float(P_gas[k]), with_thermo=True)

    # Radial column mass RHOX [g / cm^2]: int_0^tau_0 dtau / chi = (1 + a_top) * tau_0 / chi_0
    rhox = np.empty(Nd, dtype=np.float64)
    rhox[0] = (1.0 + a_top) * tau_ross[0] / max(chi_ross[0], 1.0e-12)
    for k in range(1, Nd):
        dl = dln_tau[k - 1]
        f0 = tau_ross[k - 1] / max(chi_ross[k - 1], 1.0e-12)
        f1 = tau_ross[k] / max(chi_ross[k], 1.0e-12)
        rhox[k] = rhox[k - 1] + dl * _log_mean_pos(f0, f1)

    return HSEStructure(
        T=T.copy(),
        P_gas=P_gas,
        r=r,
        rhox=rhox,
        chi_ross=chi_ross,
        eos_states=eos_states,
        R1=R1,
        r0_converged=r0_converged,
        plane_parallel=pp,
        r0_shortcut=r0_shortcut,
        r0_rel_err=0.0 if pp else last_rel_err_r,
    )
