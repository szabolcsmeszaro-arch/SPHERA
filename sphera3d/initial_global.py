"""Starting model of the star-in-a-box (global) model: the whole star, spherically symmetric, on a Cartesian grid.

Radial structure (all in hydrostatic equilibrium for the gas pressure, dP/dr = -rho g(r)):

* atmosphere: the SPHERA 1D reference model's T(r), with the pressure re-integrated in HSE from tau_Ross = 1
  (the 3D code has no radiation or turbulent pressure, so the 1D model's own pressure is not used as such);
* interior: below the 1D model a mixing-length envelope carrying the luminosity down to an adiabatic core, its
  alpha chosen to give the requested gas mass (or the adiabat of ``s_bottom``) down to the centre;
* outside the 1D model: isothermal at the 1D model's top temperature, down to a density floor.

Gravity is that of a point mass with a smoothed core, g(r) = G M r / (r^8 + r0^8)^(3/8) (exactly Keplerian outside
~1.5 r0, linear in r at the centre), so the centre stays at finite density and temperature (the real stellar core is
replaced by a heated "core" region, as in CO5BOLD star-in-a-box models, Freytag et al. 2012, 2017). With
self-gravity M is replaced by the mass below r, M - m_above(r) (gas + the core's point mass; EnvelopeGravity).

The cells get the volume averages of rho and rho e (27 sub-samples per cell); the face-centred background pressures
P0(r) are point values of the same profile. The hydro code uses them for a well-balanced gravity source: the
starting state is exactly in discrete equilibrium (hydro_global.py).
"""

import math
from typing import Any, Dict, Optional

import numpy as np

from .initial import _adiabatic_extension, adiabat_e_of_rho


G_GRAV = 6.67430e-8


def g_smooth(r, GM: float, r0: float):
    """Gravitational acceleration [cm/s^2] (positive, inward) of the smoothed point mass."""
    r = np.asarray(r, dtype=np.float64)
    return GM * r / (r ** 8 + r0 ** 8) ** 0.375


class EnvelopeGravity:
    """Gravity g(r, m_above) [cm/s^2, inward] of the starting model, m_above = gas mass above r.

    Without self-gravity: the smoothed point mass of the whole star, g_smooth(r, GM, r0). With self-gravity: the
    smoothed monopole of the mass below r, g = G (M - m_above) r / (r^8 + r0^8)^(3/8), M = GM / G the stellar mass:
    outside the core G (M - m_above) / r^2 (the gas below a layer pulls it, the gas above does not). The rest of the
    stellar mass, M - (gas mass), is the point mass of the unresolved core; whatever gas mass a structure ends up with,
    it is self-consistent (the point mass follows from it), so no iteration is needed. hydro_global.py uses the same
    smoothing for the gas's own gravity."""

    def __init__(self, GM: float, r0: float, self_gravity: bool = False):
        self.GM, self.r0 = float(GM), float(r0)
        self.self_gravity = bool(self_gravity)

    def __call__(self, r: float, m_above: float = 0.0) -> float:
        GMr = max(self.GM - G_GRAV * m_above, 0.0) if self.self_gravity else self.GM
        return GMr * r / (r ** 8 + self.r0 ** 8) ** 0.375


def estimate_interior(ref, eos_solver, GM: float, r0: float, n_steps: int = 800):
    """Adiabat of the 1D model's deepest point continued to the centre with the SPHERA EOS (nabla_ad), used only
    to size the EOS/opacity tables before they exist. Returns (T, P, rho) arrays."""
    R1 = float(ref.R1)
    rb = R1 + float(np.min(ref.z))
    z, T, P = _adiabatic_extension(ref, eos_solver, lambda zz: float(g_smooth(R1 + zz, GM, r0)), -R1 + 1.0e-6 * R1,
                                   dz_step=rb / n_steps)
    rho = np.array([s.rho for s in eos_solver.solve_batch(T, P, with_thermo=False, raise_on_fail=False)])
    return T, P, rho


def _atmosphere_hse(ref, eos_solver, GM: float, r0: float, n_sub: int = 4):
    """T(r) of the 1D model with the gas pressure re-integrated in HSE (RK2) outwards and inwards from
    tau_Ross = 1. Returns r, T, P, rho, e (u_spec of the SPHERA EOS) on a refined copy of the 1D grid."""
    R1 = float(ref.R1)
    o = np.argsort(ref.z)
    r_ref = R1 + np.asarray(ref.z, dtype=np.float64)[o]
    T_ref = np.asarray(ref.T, dtype=np.float64)[o]
    lP_ref = np.log(np.asarray(ref.P_gas, dtype=np.float64)[o])
    # refined grid (n_sub points per 1D interval), with r = R1 (tau = 1) as an exact node
    r = np.unique(np.concatenate([np.interp(np.linspace(0, len(r_ref) - 1, n_sub * (len(r_ref) - 1) + 1),
                                            np.arange(len(r_ref)), r_ref), [R1]]))
    T = np.interp(r, r_ref, T_ref)
    k1 = int(np.argmin(np.abs(r - R1)))

    def rho_of(TT, lnP):
        return eos_solver.solve(float(TT), float(math.exp(lnP)), with_thermo=False).rho

    lnP = np.empty_like(r)
    lnP[k1] = float(np.interp(R1, r_ref, lP_ref))
    for rng in (range(k1 + 1, len(r)), range(k1 - 1, -1, -1)):
        for k in rng:
            kp = k - 1 if rng.step == 1 else k + 1
            h = r[k] - r[kp]
            f1 = -rho_of(T[kp], lnP[kp]) * float(g_smooth(r[kp], GM, r0)) / math.exp(lnP[kp])
            lnP_m = lnP[kp] + 0.5 * h * f1
            rm = 0.5 * (r[k] + r[kp])
            f2 = -rho_of(0.5 * (T[k] + T[kp]), lnP_m) * float(g_smooth(rm, GM, r0)) / math.exp(lnP_m)
            lnP[k] = lnP[kp] + h * f2
    P = np.exp(lnP)
    sts = eos_solver.solve_batch(T, P, with_thermo=False, raise_on_fail=False)
    rho = np.array([s.rho for s in sts])
    e = np.array([s.u_spec for s in sts])
    return r, T, P, rho, e


SIGMA_SB = 5.670374419e-5


def rosseland_from_bins(opa, T: float, P: float) -> float:
    """Rosseland mean mass opacity [cm^2/g] from the binned table (deep in the star every bin holds its Rosseland
    mean, so 1/kappa_R = sum_b (dB_b/dT / kappa_b) / sum_b dB_b/dT exactly)."""
    TT = np.array([T])
    k = opa.kappa(np, TT, np.array([P]))[:, 0]
    # dB_b/dT of the table's interpolant (never 0: the forward difference vanished at and beyond the table's hot
    # end, which gave 0 / 0 = NaN; until 2026-12-21)
    dB = opa.dBdT(np, TT, opa.planck(np, TT))[:, 0]
    return float(np.sum(dB) / np.sum(dB / k))


def mlt_envelope(r_b: float, T_b: float, P_b: float, eos_solver, opa, GM: float, r0: float, L: float,
                 r_core: float, alpha_mlt: Optional[float] = None, n_max: int = 20000, return_v: bool = False,
                 grav: Optional[EnvelopeGravity] = None, m_above0: float = 0.0):
    """Envelope below the 1D model: integrate the stellar-structure equations inwards from (r_b, T_b, P_b) to the
    centre, with the temperature gradient of mixing-length theory (Henyey et al. 1965, SPHERA's implementation and
    alpha) carrying the luminosity L down to r_core, and adiabatic inside r_core (the core, whose entropy the 3D model
    keeps fixed). The superadiabatic layers below the photosphere (H ionisation zone, where convection in a tenuous
    envelope is inefficient) and the deep adiabat follow from the physics, as in a stellar-structure model.
    Gravity: grav (EnvelopeGravity, with the gas mass above r integrated along, starting from m_above0 at r_b), or
    the smoothed point mass GM. Returns r (descending), T, P (and the MLT convective velocity v_conv with return_v)."""
    from sphera.convection_hse import ALPHA_MLT, henyey_mlt_point

    alpha = ALPHA_MLT if alpha_mlt is None else alpha_mlt
    if grav is None:
        grav = EnvelopeGravity(GM, r0)

    def derivs(rr, lnT, lnP, m_ab):
        T, P = math.exp(lnT), math.exp(lnP)
        st = eos_solver.solve(T, P, with_thermo=True)
        g = grav(rr, m_ab)
        rho = st.rho
        dm = -4.0 * math.pi * rr * rr * rho          # d m_above / dr
        Hp = P / (rho * max(g, 1e-300))
        nab_ad = st.nabla_ad
        if rr < r_core:                         # adiabatic core
            return nab_ad * (-rho * g / P), -rho * g / P, dm, Hp, 0.0
        F = L / (4.0 * math.pi * rr * rr)
        kap = rosseland_from_bins(opa, T, P)
        nab_rad = 3.0 * kap * rho * Hp * F / (16.0 * SIGMA_SB * T ** 4)
        vc = 0.0
        if nab_rad <= nab_ad:
            nab = nab_rad
        else:                                   # F_rad(nabla) + F_conv(nabla) = F on [nabla_ad, nabla_rad]
            lo, hi = nab_ad, nab_rad
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                Fc, _ = henyey_mlt_point(T, P, rho, st.c_p, st.Q_thermo, nab_ad, g, kap, mid, alpha_mlt=alpha)
                if 16.0 * SIGMA_SB * T ** 4 * mid / (3.0 * kap * rho * Hp) + Fc > F:
                    hi = mid
                else:
                    lo = mid
            nab = 0.5 * (lo + hi)
            vc = henyey_mlt_point(T, P, rho, st.c_p, st.Q_thermo, nab_ad, g, kap, nab, alpha_mlt=alpha)[1]
        dlnP = -rho * g / P
        return nab * dlnP, dlnP, dm, Hp, vc

    rs, Ts, Ps, Vs = [r_b], [T_b], [P_b], []
    rr, lnT, lnP, m_ab = r_b, math.log(T_b), math.log(P_b), float(m_above0)
    r_end = 1.0e-3 * r_b
    for _ in range(n_max):
        if rr <= r_end:
            break
        if grav.self_gravity and G_GRAV * m_ab >= 0.999 * grav.GM:
            raise EnvelopeTooHeavy(f"the envelope's gas mass reaches the stellar mass at r = {rr:.4e} cm")
        dT1, dP1, dm1, Hp, vc = derivs(rr, lnT, lnP, m_ab)
        Vs.append(vc)
        h = -min(0.05 * Hp, 0.01 * rr + 0.002 * r_b, rr - r_end)     # inward step
        dT2, dP2, dm2, _, _ = derivs(rr + 0.5 * h, lnT + 0.5 * h * dT1, lnP + 0.5 * h * dP1, m_ab + 0.5 * h * dm1)
        lnT += h * dT2
        lnP += h * dP2
        m_ab += h * dm2
        rr += h
        rs.append(rr); Ts.append(math.exp(lnT)); Ps.append(math.exp(lnP))
    else:
        raise RuntimeError("MLT envelope integration did not reach the centre")
    rs.append(0.0); Ts.append(Ts[-1]); Ps.append(Ps[-1])
    Vs.extend([Vs[-1] if Vs else 0.0, 0.0])
    if return_v:
        return np.array(rs), np.array(Ts), np.array(Ps), np.array(Vs)
    return np.array(rs), np.array(Ts), np.array(Ps)


class EnvelopeTooHeavy(ValueError):
    """A self-gravitating envelope whose gas mass reaches the stellar mass before the centre."""


def envelope_mass(r, T, P, eos_solver) -> float:
    """Gas mass [g] of the structure r (descending), T, P."""
    rho = np.array([s.rho for s in eos_solver.solve_batch(np.asarray(T), np.asarray(P), with_thermo=False,
                                                          raise_on_fail=False)])
    r = np.asarray(r)
    return float(np.sum(0.5 * (rho[1:] * r[1:] ** 2 + rho[:-1] * r[:-1] ** 2) * -np.diff(r))) * 4.0 * math.pi


def mlt_envelope_for_mass(r_b, T_b, P_b, eos_solver, opa, GM, r0, L, r_core, m_target, m_atm=0.0,
                          self_gravity: bool = False):
    """MLT envelope (mlt_envelope) whose mixing length alpha is chosen (bisection in ln alpha, 0.5-20) so that its gas
    mass plus m_atm is m_target: in tenuous envelopes the deep entropy depends steeply on the convective efficiency
    (1 Msun AGB star: 0.07 Msun of envelope for alpha = 1.5, 0.47 Msun for alpha = 2.5, 0.86 Msun for alpha = 3), and
    the mass is what a real star fixes. With self_gravity the gas gravitates (EnvelopeGravity) and the rest of the
    stellar mass is the core's point mass. Returns (r, T, P, alpha, mass, reached) with reached = False if the target
    is outside the range."""
    grav = EnvelopeGravity(GM, r0, self_gravity)

    def run(a):
        try:
            r, T, P = mlt_envelope(r_b, T_b, P_b, eos_solver, opa, GM, r0, L, r_core, alpha_mlt=a, grav=grav,
                                   m_above0=m_atm)
        except EnvelopeTooHeavy:
            return None, None, None, math.inf
        return r, T, P, envelope_mass(r, T, P, eos_solver) + m_atm
    lo, hi = math.log(0.5), math.log(20.0)
    res_lo, res_hi = run(math.exp(lo)), run(math.exp(hi))
    if not res_lo[3] <= m_target <= res_hi[3]:
        best, a = (res_lo, math.exp(lo)) if m_target < res_lo[3] else (res_hi, math.exp(hi))
        return best[0], best[1], best[2], a, best[3], False
    res, a_res = res_lo, lo
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        r_mid = run(math.exp(mid))
        if r_mid[3] > m_target:
            hi = mid
        else:
            lo = mid
        if math.isfinite(r_mid[3]):
            res, a_res = r_mid, mid
    return res[0], res[1], res[2], math.exp(a_res), res[3], True


def build_global_profile(ref, eos_solver, eos_tab, GM: float, r0: float, r_max: float, rho_floor: float,
                         s_bottom: Optional[float] = None, opa=None, L: float = 0.0, r_core: float = 0.0,
                         alpha_mlt: Optional[float] = None, self_gravity: bool = False,
                         n_interior: int = 4000, n_outer: int = 3000) -> Dict[str, Any]:
    """Radial background profile from r = 0 to r_max (beyond the box corners).

    Interior below the 1D model: by default a mixing-length envelope carrying the luminosity L (mlt_envelope; ``opa``
    = host BinnedOpacity for the Rosseland mean, ``r_heat`` = radius of the core heating). In the tenuous envelopes
    of AGB stars and supergiants the bottom of the 1D model is still strongly superadiabatic: simply continuing its
    entropy inwards would give far too dense an interior (a 1 Msun AGB star would hold ~70 Msun of gas), and an
    entropy step there would release far too much flux. With ``s_bottom`` the interior is instead the adiabat of
    that entropy (joined to the 1D model's bottom at equal pressure).

    Gravity: the smoothed point mass of the whole star, or with ``self_gravity`` the gas's own (monopole) gravity
    plus a point mass for the rest of the stellar mass (EnvelopeGravity).

    Returns dict: r, ln_rho, ln_P (hydrostatic background, not floored), e, T (as functions of r, on one radial
    grid), 's_1d' (entropy of the 1D model's deepest point), 's_int' (the interior adiabat used), 'm_interior' and
    'm_atmosphere' [g], 'r_b' (bottom of the 1D model), 'r_top' (its top), 'T_top', 'e_floor_of_lrho' (lrho grid, e at T_top),
    'rho_floor', 'GM_point' (G x the point mass of the gravity: GM without self-gravity, else G (M - gas mass))."""
    r_a, T_a, P_a, rho_a, e_a = _atmosphere_hse(ref, eos_solver, GM, r0)
    r_b, r_top = float(r_a[0]), float(r_a[-1])
    s_1d = float(eos_tab.entropy(np.array([rho_a[0]]), np.array([e_a[0]]))[0])

    # ---- interior: isentrope of the EOS table, dP/dr = -rho(P) g(r), from r_b to the centre (RK4 in ln P)
    r_in = np.linspace(r_b, 0.0, n_interior + 1)
    m_atm = float(np.sum(0.5 * (rho_a[1:] * r_a[1:] ** 2 + rho_a[:-1] * r_a[:-1] ** 2) * np.diff(r_a))) * 4.0 * math.pi

    def interior(s, grav):
        lr_ad, e_ad = adiabat_e_of_rho(eos_tab, s)
        T_ad, P_ad, _ = eos_tab.lookup(np, 10.0 ** lr_ad, e_ad)
        lnP_ad = np.maximum.accumulate(np.log(P_ad))      # guard tiny non-monotonic interpolation noise
        lnrho_ad = lr_ad * math.log(10.0)

        def f(rr, lnP, m_ab):
            if lnP > lnP_ad[-1] + 1e-9:
                raise ValueError(f"interior pressure {math.exp(lnP):.3e} dyn/cm^2 beyond the EOS table along the "
                                 f"adiabat s = {s:.4e} erg/g/K (increase core_radius)")
            rho = math.exp(float(np.interp(lnP, lnP_ad, lnrho_ad)))
            return -rho * grav(rr, m_ab) / math.exp(lnP), -4.0 * math.pi * rr * rr * rho

        lnP_in = np.empty_like(r_in)
        lnP_in[0] = math.log(P_a[0])
        if lnP_in[0] < lnP_ad[0]:
            raise ValueError(f"adiabat s = {s:.4e} erg/g/K does not reach the pressure at the bottom of the 1D model")
        m_ab = m_atm
        for k in range(1, len(r_in)):
            h = r_in[k] - r_in[k - 1]
            y, rr = lnP_in[k - 1], r_in[k - 1]
            k1, q1 = f(rr, y, m_ab)
            k2, q2 = f(rr + 0.5 * h, y + 0.5 * h * k1, m_ab + 0.5 * h * q1)
            k3, q3 = f(rr + 0.5 * h, y + 0.5 * h * k2, m_ab + 0.5 * h * q2)
            k4, q4 = f(rr + h, y + h * k3, m_ab + h * q3)
            lnP_in[k] = y + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
            m_ab += h * (q1 + 2 * q2 + 2 * q3 + q4) / 6.0
        lnrho_in = np.interp(lnP_in, lnP_ad, lnrho_ad)
        rho_in = np.exp(lnrho_in)
        m_in = float(np.sum(0.5 * (rho_in[1:] * r_in[1:] ** 2 + rho_in[:-1] * r_in[:-1] ** 2) * -np.diff(r_in))) * 4.0 * math.pi
        return lnP_in, lnrho_in, np.interp(lnrho_in, lnrho_ad, e_ad), m_in

    v_conv = None
    if s_bottom is not None:
        s_int = float(s_bottom)
        lnP_in, lnrho_in, e_in, m_in = interior(s_int, EnvelopeGravity(GM, r0, self_gravity))
        T_in, _, _ = eos_tab.lookup(np, np.exp(lnrho_in), e_in)
        s_deep = s_int
    else:
        if opa is None or L <= 0.0:
            raise ValueError("the MLT envelope needs the binned opacities and the luminosity")
        grav = EnvelopeGravity(GM, r0, self_gravity)
        r_m, T_m, P_m, V_m = mlt_envelope(r_b, float(T_a[0]), float(P_a[0]), eos_solver, opa, GM, r0, L, r_core,
                                          alpha_mlt=alpha_mlt, return_v=True, grav=grav, m_above0=m_atm)
        v_conv = (r_m, V_m)
        T_in = np.exp(np.interp(-r_in, -r_m, np.log(T_m)))
        lnP_in = np.interp(-r_in, -r_m, np.log(P_m))
        sts = eos_solver.solve_batch(T_in, np.exp(lnP_in), with_thermo=False, raise_on_fail=False)
        lnrho_in = np.log(np.array([s.rho for s in sts]))
        e_in = np.array([s.u_spec for s in sts])
        rho_in = np.exp(lnrho_in)
        m_in = float(np.sum(0.5 * (rho_in[1:] * r_in[1:] ** 2 + rho_in[:-1] * r_in[:-1] ** 2) * -np.diff(r_in))) * 4.0 * math.pi
        k_mid = int(np.argmin(np.abs(r_in - 0.5 * r_core)))       # entropy of the (adiabatic) core
        s_deep = float(eos_tab.entropy(np.array([rho_in[k_mid]]), np.array([e_in[k_mid]]))[0])
        s_int = float("nan")

    GM_point = GM - G_GRAV * (m_in + m_atm) if self_gravity else GM
    if GM_point <= 0.0:
        raise ValueError(f"the starting model's gas mass {(m_in + m_atm) / 1.989e33:.3g} Msun exceeds the stellar mass")

    # ---- outside the 1D model: isothermal at T_top (P / rho constant), Keplerian gravity
    T_top, P_top, rho_top = float(T_a[-1]), float(P_a[-1]), float(rho_a[-1])
    cT2 = P_top / rho_top
    r_out = np.linspace(r_top, r_max, n_outer + 1)[1:]
    lnP_out = math.log(P_top) - (GM / cT2) * (1.0 / r_top - 1.0 / r_out)
    lnrho_out = lnP_out - math.log(cT2)
    e_T = eos_tab.e_at_temperature(T_top)                  # e(lrho) at T_top
    ok = np.isfinite(e_T)
    lr_T, e_T = np.asarray(eos_tab.lrho)[ok], e_T[ok]
    e_out = np.interp(lnrho_out / math.log(10.0), lr_T, e_T)  # clamped below the table's lowest density

    r = np.concatenate([r_in[::-1], r_a[1:], r_out])
    out = {
        "r": r,
        "ln_rho": np.concatenate([lnrho_in[::-1], np.log(rho_a[1:]), lnrho_out]),
        "ln_P": np.concatenate([lnP_in[::-1], np.log(P_a[1:]), lnP_out]),
        "e": np.concatenate([e_in[::-1], e_a[1:], e_out]),
        "T": np.concatenate([T_in[::-1], T_a[1:], np.full(len(r_out), T_top)]),
        "s_1d": s_1d, "s_int": s_int, "s_deep": s_deep, "s_core": s_int if s_bottom is not None else s_deep,
        "m_interior": m_in, "v_conv": v_conv, "m_atmosphere": m_atm, "r_b": r_b, "r_top": r_top, "T_top": T_top,
        "e_floor_lrho": (lr_T, e_T), "rho_floor": float(rho_floor),
        "GM_point": GM_point, "self_gravity": bool(self_gravity),
        "atm": {"r": r_a, "T": T_a, "P": P_a, "rho": rho_a},
    }
    if not np.all(np.diff(r) > 0):
        raise RuntimeError("global profile: radial grid not increasing")
    return out


def sample_on_grid(prof: Dict[str, Any], xp: Any, N: int, ng: int, dx: float, n_sub: int = 3) -> Dict[str, Any]:
    """Cell averages of the (floored) profile on the cubic grid with N interior cells and ng ghost cells per side
    (box centred on the star). Returns backend arrays of shape (M, M, M), M = N + 2 ng: rho, e (volume averages of rho
    and rho e), ln_rho0 (log of the volume average of the unfloored background density), and the background
    pressures at the face centres along each axis, ln_P0F[a] of shape (M - 1) along axis a (face between cells f and
    f + 1) and M along the others."""
    M = N + 2 * ng
    c = (xp.arange(M, dtype=xp.float64) - ng + 0.5 - 0.5 * N) * dx          # cell centres, star at the origin
    r_p = xp.asarray(prof["r"])
    lnr_p = xp.asarray(prof["ln_rho"])
    lnP_p = xp.asarray(prof["ln_P"])
    e_p = xp.asarray(prof["e"])
    ln_floor = math.log(prof["rho_floor"])
    X, Y, Z = c[:, None, None], c[None, :, None], c[None, None, :]
    r_c = xp.sqrt(X * X + Y * Y + Z * Z)
    ln_ref = xp.interp(r_c, r_p, lnr_p)                                      # centre value (overflow guard)
    s_rho = xp.zeros((M, M, M))
    s_rhoe = xp.zeros((M, M, M))
    s_bg = xp.zeros((M, M, M))
    offs = (np.arange(n_sub) + 0.5) / n_sub - 0.5
    for ox in offs:
        for oy in offs:
            for oz in offs:
                rr = xp.sqrt((X + ox * dx) ** 2 + (Y + oy * dx) ** 2 + (Z + oz * dx) ** 2)
                lnr = xp.interp(rr, r_p, lnr_p)
                rho_s = xp.exp(xp.maximum(lnr, ln_floor))
                s_rho += rho_s
                s_rhoe += rho_s * xp.interp(rr, r_p, e_p)
                s_bg += xp.exp(xp.clip(lnr - ln_ref, -700.0, 700.0))
    n3 = float(n_sub ** 3)
    rho = s_rho / n3
    e = s_rhoe / s_rho
    ln_rho0 = ln_ref + xp.log(s_bg / n3)
    # background pressures averaged over each face (n_sub x n_sub points), consistent with the volume-averaged
    # densities: the well-balanced gravity G_bg = (P0F+ - P0F-) / (dx rho0) is then the cell average of grad P / rho
    # (point values at the face centres made the diagonal gravity ~10% too weak at dx = 2 H_p, ~35% at 4 H_p)
    lnP0F = []
    cf = 0.5 * (c[1:] + c[:-1])                                               # face positions along an axis
    for a in range(3):
        coords = [c, c, c]
        coords[a] = cf
        Xa, Ya, Za = coords[0][:, None, None], coords[1][None, :, None], coords[2][None, None, :]
        ln_c = xp.interp(xp.sqrt(Xa * Xa + Ya * Ya + Za * Za), r_p, lnP_p)    # face centre (overflow guard)
        acc = xp.zeros_like(ln_c)
        for o1 in offs:
            for o2 in offs:
                d = [0.0, 0.0, 0.0]
                t = [b for b in range(3) if b != a]
                d[t[0]], d[t[1]] = o1 * dx, o2 * dx
                rr = xp.sqrt((Xa + d[0]) ** 2 + (Ya + d[1]) ** 2 + (Za + d[2]) ** 2)
                acc += xp.exp(xp.clip(xp.interp(rr, r_p, lnP_p) - ln_c, -700.0, 700.0))
        lnP0F.append(ln_c + xp.log(acc / float(n_sub * n_sub)))
    return {"rho": rho, "e": e, "ln_rho0": ln_rho0, "ln_P0F": lnP0F, "centres": c}


def velocity_seed_global(xp: Any, N: int, ng: int, dx: float, amp_cms: float, seed: int, r_in: float, r_out: float,
                         k_max: int = 6, v_profile=None):
    """Smooth random velocity field (3 components, low wavenumbers) in the shell r_in < r < r_out, zero elsewhere;
    host arrays of shape (N, N, N). rms amp_cms, or with v_profile = (r, v) the rms velocity v(r) at each radius
    (e.g. the MLT convective velocity of the starting envelope, so that convection carries flux from the start)."""
    rng = np.random.default_rng(seed)
    k = np.fft.fftfreq(N) * N
    mask = (np.abs(k)[:, None, None] <= k_max) & (np.abs(k)[None, :, None] <= k_max) & (np.abs(k)[None, None, :] <= k_max)
    c = (np.arange(N) + 0.5 - 0.5 * N) * dx
    r = np.sqrt(c[:, None, None] ** 2 + c[None, :, None] ** 2 + c[None, None, :] ** 2)
    env = np.clip(np.minimum((r - r_in) / (0.1 * (r_out - r_in) + 1e-30), (r_out - r) / (0.1 * (r_out - r_in) + 1e-30)), 0, 1)
    out = []
    for _ in range(3):
        v = np.real(np.fft.ifftn(np.fft.fftn(rng.standard_normal((N, N, N))) * mask))
        v *= env
        out.append(v)
    rms = math.sqrt(sum(float(np.mean(v * v)) for v in out) / max(float(np.mean(env > 0)), 1e-30))
    if v_profile is not None:
        rp, vp = np.asarray(v_profile[0]), np.asarray(v_profile[1])
        o = np.argsort(rp)
        amp = np.interp(r, rp[o], vp[o])
        return [amp * v / max(rms, 1e-300) for v in out]
    return [amp_cms * v / max(rms, 1e-300) for v in out]
