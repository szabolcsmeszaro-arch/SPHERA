"""Starting model for the 3D box: SPHERA 1D reference atmosphere + interior below it, in discrete hydrostatic
equilibrium for the tabulated EOS, with a small random velocity field to seed convection.

The interior below the 1D model (which ends at log tau_Ross = 2) is by default its mixing-length continuation
(mlt_extension: the superadiabatic layers below the photosphere down to the deep adiabat, for dwarfs and giants
alike), whose entropy at the bottom of the box is the inflow entropy kept by the bottom heating layer. With
``s_bottom`` it is the adiabat of the chosen specific entropy [erg/g/K] (from the EOS table's entropy), joined to the
1D model at the 1D model's deepest point.

Below the photosphere the model is taken as a function of pressure, T(P), not of height: the pressure of the discrete
equilibrium of coarse cells exceeds the 1D model's at the same height, and gas at the 1D model's T(z) but a higher
pressure has a lower entropy (_curve_e_of_P)."""

import math
from typing import Dict, Optional

import numpy as np

from .hydro import NG


def _adiabatic_extension(ref, eos_solver, g_of_z, z_stop, dz_step=5.0e5):
    """Integrate T(z), P(z) downward from the bottom of the reference model along the adiabat."""
    order = np.argsort(ref.z)
    zb = float(ref.z[order][0])                     # deepest reference point
    T = float(ref.T[order][0])
    P = float(ref.P_gas[order][0])
    zs, Ts, Ps = [zb], [T], [P]
    z = zb
    while z > z_stop:
        h = min(dz_step, z - z_stop + 1.0)
        st = eos_solver.solve(T, P, with_thermo=True)
        k1P = st.rho * g_of_z(z)                        # dP/d(-z)
        k1T = T * st.nabla_ad * k1P / P                 # dT/d(-z) along the adiabat
        Tm, Pm = T + 0.5 * h * k1T, P + 0.5 * h * k1P
        st2 = eos_solver.solve(Tm, Pm, with_thermo=True)
        k2P = st2.rho * g_of_z(z - 0.5 * h)
        k2T = Tm * st2.nabla_ad * k2P / Pm
        T, P, z = T + h * k2T, P + h * k2P, z - h
        zs.append(z); Ts.append(T); Ps.append(P)
    return np.array(zs), np.array(Ts), np.array(Ps)


def mlt_extension(ref, eos_solver, opa, g_of_z, z_stop, alpha_mlt: Optional[float] = None,
                  step_hp: float = 0.02):
    """Integrate T(z), P(z) downward from the bottom of the reference model with the temperature gradient of
    mixing-length theory (Henyey et al. 1965, SPHERA's 1D implementation; alpha_mlt None = the 1D model's alpha),
    carrying the flux sigma Teff^4 (R1 / (R1 + z))^2 of the 1D model (Rosseland opacity from the bins, exact at
    depth). Below log tau_Ross = 2 (the 1D model's bottom) convection is still strongly superadiabatic (the Sun:
    nabla - nabla_ad = 0.23 there), so this continuation, not an adiabat started there, gives the deep entropy the
    1D model implies (the Sun: 1.87e9 instead of 1.68e9 erg/g/K at 2.6 Mm, ~450 K in Teff of the 3D model).
    Returns z (descending, starting at the 1D model's bottom), T, P and the largest nabla - nabla_ad met."""
    from sphera.convection_hse import ALPHA_MLT, henyey_mlt_point
    from .initial_global import SIGMA_SB, rosseland_from_bins

    alpha = ALPHA_MLT if alpha_mlt is None else float(alpha_mlt)
    R1, teff = float(ref.R1), float(ref.teff)
    order = np.argsort(ref.z)
    zb = float(ref.z[order][0])
    T, P = float(ref.T[order][0]), float(ref.P_gas[order][0])

    def grad(z, T, P):
        """(nabla, nabla_ad, d ln P / d(-z)) at (z, T, P)."""
        st = eos_solver.solve(T, P, with_thermo=True)
        g = g_of_z(z)
        rho = st.rho
        Hp = P / (rho * g)
        kap = rosseland_from_bins(opa, T, P)
        F = SIGMA_SB * teff ** 4 * (R1 / (R1 + z)) ** 2
        n_ad = st.nabla_ad
        n_rad = 3.0 * kap * rho * Hp * F / (16.0 * SIGMA_SB * T ** 4)
        if n_rad <= n_ad:
            return n_rad, n_ad, 1.0 / Hp
        lo, hi = n_ad, n_rad                            # F_rad(nabla) + F_conv(nabla) = F on [nabla_ad, nabla_rad]
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            Fc, _ = henyey_mlt_point(T, P, rho, st.c_p, st.Q_thermo, n_ad, g, kap, mid, alpha_mlt=alpha)
            if 16.0 * SIGMA_SB * T ** 4 * mid / (3.0 * kap * rho * Hp) + Fc > F:
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi), n_ad, 1.0 / Hp

    zs, Ts, Ps = [zb], [T], [P]
    z, lnT, lnP = zb, math.log(T), math.log(P)
    sup_max = 0.0
    while z > z_stop:
        n1, na1, dl1 = grad(z, T, P)                    # d ln P / d(-z) = 1 / H_p; d ln T = nabla d ln P
        sup_max = max(sup_max, n1 - na1)
        h = min(step_hp / dl1, z - z_stop + 1.0)
        Tm, Pm = math.exp(lnT + 0.5 * h * n1 * dl1), math.exp(lnP + 0.5 * h * dl1)
        n2, _, dl2 = grad(z - 0.5 * h, Tm, Pm)
        lnT += h * n2 * dl2
        lnP += h * dl2
        z -= h
        T, P = math.exp(lnT), math.exp(lnP)
        zs.append(z); Ts.append(T); Ps.append(P)
    return np.array(zs), np.array(Ts), np.array(Ps), sup_max


def adiabat_e_of_rho(eos_tab, s_target: float):
    """(log10 rho grid, e grid) of the adiabat s = s_target from the EOS table (valid densities only)."""
    e_grid = eos_tab.e_on_adiabat(s_target)
    ok = np.isfinite(e_grid)
    if ok.sum() < 2:
        raise ValueError(f"s_bottom = {s_target:.5e} erg/g/K is outside the entropy range of the EOS table")
    return np.asarray(eos_tab.lrho[ok], dtype=np.float64), np.asarray(e_grid[ok], dtype=np.float64)


def top_extension(ref, g_of_z, z_top: float, n: int = 200):
    """Isothermal atmosphere in hydrostatic equilibrium above the top of the 1D model, up to z_top: T = T_top,
    P = P_top exp(-(z - z_ref_top) / H), H = (P / rho)_top / g (constant mean molecular weight). Returns z, T, P, rho
    (empty if z_top is not above the 1D model)."""
    k = int(np.argmax(ref.z))
    z0 = float(ref.z[k])
    if z_top <= z0:
        return np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0)
    T0, P0, r0 = float(ref.T[k]), float(ref.P_gas[k]), float(ref.rho[k])
    z = np.linspace(z0, z_top, n + 1)[1:]
    g = np.array([g_of_z(0.5 * (z0 + zz)) for zz in z])
    P = P0 * np.exp(-(z - z0) * g / (P0 / r0))
    return z, np.full(len(z), T0), P, P * (r0 / P0)


def _curve_e_of_P(eos_solver, T_deep_first, lP_deep_first, dlP: float = 0.005):
    """(log10 P, e) along the T(P) relation of the 1D model + its continuation (points given bottom first), on a fine
    log P grid with e from the SPHERA EOS: monotone cubic interpolation of ln T in log10 P (linear interpolation
    between the 1D model's levels would change the entropy by several 1e5 erg/g/K)."""
    from scipy.interpolate import PchipInterpolator

    lP, lT = np.asarray(lP_deep_first, dtype=np.float64)[::-1], np.log(np.asarray(T_deep_first, dtype=np.float64))[::-1]
    keep = np.concatenate([[True], lP[1:] > np.maximum.accumulate(lP)[:-1] + 1.0e-9])      # strictly increasing
    lP, lT = lP[keep], lT[keep]
    x = np.linspace(lP[0], lP[-1], max(int(math.ceil((lP[-1] - lP[0]) / dlP)), 1) + 1)
    sts = eos_solver.solve_batch(np.exp(PchipInterpolator(lP, lT)(x)), 10.0 ** x, with_thermo=False, raise_on_fail=False)
    return x, np.array([s.u_spec for s in sts])


def build_initial_stratification(ref, eos_solver, eos_tab, z_centers, dz_cells, g_of_z,
                                 s_bottom: Optional[float] = None, ext_step: float = 5.0e5,
                                 mlt_opa=None, alpha_mlt: Optional[float] = None) -> Dict[str, np.ndarray]:
    """1D starting stratification on the cell centres plus NG bottom ghost levels.

    Below the 1D model: with ``mlt_opa`` (the binned opacities) its mixing-length continuation (mlt_extension,
    alpha_mlt None = the 1D model's alpha), else an adiabat started at its deepest point.
    Returns dict with z, T, P, rho, e for levels [ghost_bottom (NG) ..., interior (nz) ...] (bottom first),
    'e_in' (NG,) = specific internal energy at the bottom ghost levels (inflow entropy),
    's_1d' = specific entropy [erg/g/K] of this continuation of the 1D model at the bottom of the box (the default
    inflow entropy), 's_1d_adiabatic' = that of an adiabat started at the 1D model's bottom (the former default),
    'mlt_sup_max' = largest nabla - nabla_ad of the MLT continuation (nan without it), and, with ``s_bottom`` or
    ``mlt_opa``, 'adiabat_lrho' / 'adiabat_e' = e(log10 rho) on the inflow adiabat (s_bottom, else s_1d; used by the
    bottom heating layer).
    """
    dz0 = float(dz_cells[0])
    zg = np.concatenate([z_centers[0] - dz0 * np.arange(NG, 0, -1), z_centers])       # bottom ghosts + interior
    dzg = np.concatenate([np.full(NG, dz0), np.asarray(dz_cells, dtype=np.float64)])
    sup_max = float("nan")
    if mlt_opa is not None:
        za, Ta, Pa, sup_max = mlt_extension(ref, eos_solver, mlt_opa, g_of_z, zg[0] - dz0, alpha_mlt=alpha_mlt)
    else:
        za, Ta, Pa = _adiabatic_extension(ref, eos_solver, g_of_z, zg[0] - dz0, dz_step=ext_step)
    zt, Tt, Pt, _ = top_extension(ref, g_of_z, float(zg[-1]) + float(dzg[-1]))     # above the 1D model: isothermal
    order = np.argsort(ref.z)
    z_all = np.concatenate([za[::-1][:-1], ref.z[order], zt])
    T_all = np.concatenate([Ta[::-1][:-1], ref.T[order], Tt])
    lP_all = np.concatenate([np.log10(Pa[::-1][:-1]), np.log10(ref.P_gas[order]), np.log10(np.maximum(Pt, 1e-300))])
    T_t = np.interp(zg, z_all, T_all)
    lP_t = np.interp(zg, z_all, lP_all)

    # target T(z); e from the SPHERA EOS at (T, P_target); then rho from discrete HSE with the *table* pressure; below
    # the anchor e is that of the same model at the discrete pressure, e(P), which keeps its entropy (see above)
    sts = eos_solver.solve_batch(T_t, 10.0 ** lP_t, with_thermo=False, raise_on_fail=False)
    e = np.array([s.u_spec for s in sts])
    rho0 = np.array([s.rho for s in sts])
    n = len(zg)
    g = np.array([g_of_z(z) for z in zg])
    rho = np.empty(n)
    P = np.empty(n)

    has_s = getattr(eos_tab, "s", None) is not None
    s_1d = float(eos_tab.entropy(rho0[NG], e[NG])) if has_s else float("nan")
    s_1d_ad = float("nan")
    if has_s:                                          # an adiabat started at the 1D model's deepest point
        kb = int(np.argmin(ref.z))
        st_b = eos_solver.solve(float(ref.T[kb]), float(ref.P_gas[kb]), with_thermo=False)
        s_1d_ad = float(eos_tab.entropy(np.array([st_b.rho]), np.array([st_b.u_spec]))[0])
    deep = np.zeros(n, dtype=bool)
    if s_bottom is not None:
        lr_ad, e_ad = adiabat_e_of_rho(eos_tab, float(s_bottom))
        deep = zg < float(np.min(ref.z))              # below the 1D model: the chosen adiabat

        def e_adiabat(r):
            lr = np.log10(r)
            if not lr_ad[0] <= lr <= lr_ad[-1]:
                raise ValueError(f"s_bottom = {s_bottom:.5e} erg/g/K: density {r:.3e} g/cm^3 outside the EOS table "
                                 "range of this adiabat")
            return float(np.interp(lr, lr_ad, e_ad))

    def p_tab(r, ee):
        _, pp, _ = eos_tab.lookup(np, np.array([r]), np.array([ee]))
        return float(pp[0])

    def solve_rho(target_fn, e_k, r_guess, on_adiabat=False):
        """Bisection in log rho on f(r) = p_tab(r, e(r)) - target_fn(r) (monotonic increasing); e_k is a number or
        a function of rho (``on_adiabat``: the chosen adiabat)."""
        e_fn = e_k if callable(e_k) else (lambda r: e_k)
        lo, hi = np.log10(r_guess) - 2.0, np.log10(r_guess) + 2.0
        if on_adiabat:             # on the adiabat: stay inside its density range (e_adiabat raises outside it; the
            lo, hi = max(lo, float(lr_ad[0])), min(hi, float(lr_ad[-1]))   # bracket probed beyond, until 2026-12-21)
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            r = 10.0 ** mid
            if p_tab(r, e_fn(r)) - target_fn(r) > 0.0:
                hi = mid
            else:
                lo = mid
        return 10.0 ** (0.5 * (lo + hi))

    # anchor: the pressure of the reference profile at the level nearest to the surface (z = 0, where the 1D model
    # is accurate and the cells are finest); discrete HSE from there downwards and upwards. (Anchoring at the top
    # carried the discretisation error of the thin, coarse upper cells down to the bottom: with a top at
    # log tau_Ross -8 the deep layers started ~15% too dense, on a lower adiabat, and the Sun came out 260 K cool.)
    k0 = int(np.argmin(np.abs(zg[NG:]))) + NG
    P_anchor = 10.0 ** lP_t[k0]
    below = z_all <= zg[k0] + 2.0 * dzg[k0]
    lP_c, e_c = _curve_e_of_P(eos_solver, T_all[below], lP_all[below])
    # (e at the anchor: that of the curve, as below it)
    e[k0] = float(np.interp(lP_t[k0], lP_c, e_c))
    rho[k0] = solve_rho(lambda r: P_anchor, e[k0], rho0[k0])
    P[k0] = p_tab(rho[k0], e[k0])
    for k in range(k0 - 1, -1, -1):                    # P_k - P_{k+1} = (rho_k g_k dz_k + rho_{k+1} g_{k+1} dz_{k+1}) / 2
        Pk1, rk1, gk1, gk, dk, dk1 = P[k + 1], rho[k + 1], g[k + 1], g[k], dzg[k], dzg[k + 1]
        target = lambda r: Pk1 + 0.5 * (r * gk * dk + rk1 * gk1 * dk1)
        if deep[k]:
            rho[k] = solve_rho(target, e_adiabat, rho0[k], on_adiabat=True)
            e[k] = e_adiabat(rho[k])
        else:                                          # e of the 1D model (+ continuation) at the pressure target(r)
            rho[k] = solve_rho(target, lambda r: float(np.interp(math.log10(target(r)), lP_c, e_c)), rho0[k])
            e[k] = float(np.interp(math.log10(target(rho[k])), lP_c, e_c))
        P[k] = p_tab(rho[k], e[k])
    for k in range(k0 + 1, n):                         # upwards: P_k = P_{k-1} - (rho_{k-1} g dz + rho_k g dz) / 2
        Pk1, rk1, gk1, gk, dk, dk1 = P[k - 1], rho[k - 1], g[k - 1], g[k], dzg[k], dzg[k - 1]
        target = lambda r: Pk1 - 0.5 * (r * gk * dk + rk1 * gk1 * dk1)
        rho[k] = solve_rho(target, e[k], rho0[k])
        P[k] = p_tab(rho[k], e[k])
    T_tab, _, _ = eos_tab.lookup(np, rho, e)
    if has_s and s_bottom is None:          # the inflow entropy of the discrete-HSE starting state (not of rho0)
        s_1d = float(eos_tab.entropy(rho[NG:NG + 1], e[NG:NG + 1])[0])
    out = {"z": zg, "T": T_tab, "P": P, "rho": rho, "e": e, "e_in": e[:NG].copy(), "T_target": T_t, "s_1d": s_1d,
           "s_1d_adiabatic": s_1d_ad, "mlt_sup_max": sup_max}
    if s_bottom is not None:
        out["adiabat_lrho"], out["adiabat_e"] = lr_ad, e_ad
    elif mlt_opa is not None and np.isfinite(s_1d):   # the bottom heating layer keeps the continuation's entropy
        out["adiabat_lrho"], out["adiabat_e"] = adiabat_e_of_rho(eos_tab, s_1d)
    return out


SEED_V_FACTOR = 1.6     # velocity seed: rms at most this x the convective velocity scale (F / rho)^(1/3) of the layer


def seed_velocity_limit(teff: float, rho) -> np.ndarray:
    """Largest rms [cm/s] of the velocity seed in layers of density rho: SEED_V_FACTOR (sigma Teff^4 / rho)^(1/3), the
    speed at which convection carries the star's flux. The dense gas of cool dwarfs convects slowly (3000 K, log g 5.5:
    0.6 km/s at the surface, 0.07 km/s at the bottom of the box): a solar seed of 2-3 km/s was supersonic there, its
    shocks destroyed the model within a second, and its kinetic energy would have taken days to radiate away."""
    return SEED_V_FACTOR * (5.670374419e-5 * float(teff) ** 4 / np.asarray(rho, dtype=np.float64)) ** (1.0 / 3.0)


def velocity_seed(nx, ny, nz, z_centers, amp_cms, seed, k_max=4, z_full=-0.2e8, z_zero=0.1e8, v_max=None):
    """Smooth random vertical velocity (low horizontal wavenumbers): full amplitude below z_full (the Sun:
    -0.2 Mm), tapering linearly to zero at z_zero (+0.1 Mm; none in the upper photosphere). v_max: optional largest rms
    per layer [cm/s], shape (nz,) (seed_velocity_limit)."""
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((nz, nx, ny))
    f = np.fft.fftn(noise, axes=(1, 2))
    kx = np.fft.fftfreq(nx) * nx
    ky = np.fft.fftfreq(ny) * ny
    mask = (np.abs(kx)[:, None] <= k_max) & (np.abs(ky)[None, :] <= k_max)
    smooth = np.real(np.fft.ifftn(f * mask[None], axes=(1, 2)))
    smooth /= max(np.std(smooth), 1e-30)
    env = np.clip((z_zero - z_centers) / (z_zero - z_full), 0.0, 1.0)
    amp = np.full(nz, float(amp_cms)) if v_max is None else np.minimum(float(amp_cms), np.asarray(v_max))
    vz = smooth * (amp * env)[:, None, None]
    vz -= vz.mean(axis=(1, 2), keepdims=True)
    return vz
