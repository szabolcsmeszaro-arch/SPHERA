"""Starting model for the 3D box: SPHERA 1D reference atmosphere + adiabatic interior, in discrete hydrostatic
equilibrium for the tabulated EOS, with a small random velocity field to seed convection.

The adiabatic interior is either the continuation of the 1D model (default: integrated downward from its deepest
point with the EOS nabla_ad) or, with ``s_bottom``, the adiabat of the chosen specific entropy [erg/g/K] (from the
EOS table's entropy), joined to the 1D model at the 1D model's deepest point."""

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


def build_initial_stratification(ref, eos_solver, eos_tab, z_centers, dz_cells, g_of_z,
                                 s_bottom: Optional[float] = None, ext_step: float = 5.0e5) -> Dict[str, np.ndarray]:
    """1D starting stratification on the cell centres plus NG bottom ghost levels.

    Returns dict with z, T, P, rho, e for levels [ghost_bottom (NG) ..., interior (nz) ...] (bottom first),
    'e_in' (NG,) = specific internal energy of the adiabat at the bottom ghost levels (inflow entropy),
    's_1d' = specific entropy [erg/g/K] of the 1D model's deep adiabat at the bottom of the box (the value that
    reproduces the default set-up) and, with ``s_bottom``, 'adiabat_lrho' / 'adiabat_e' = e(log10 rho) on the chosen
    adiabat (used by the bottom heating layer).
    """
    dz0 = float(dz_cells[0])
    zg = np.concatenate([z_centers[0] - dz0 * np.arange(NG, 0, -1), z_centers])       # bottom ghosts + interior
    dzg = np.concatenate([np.full(NG, dz0), np.asarray(dz_cells, dtype=np.float64)])
    za, Ta, Pa = _adiabatic_extension(ref, eos_solver, g_of_z, zg[0] - dz0, dz_step=ext_step)
    zt, Tt, Pt, _ = top_extension(ref, g_of_z, float(zg[-1]) + float(dzg[-1]))     # above the 1D model: isothermal
    order = np.argsort(ref.z)
    z_all = np.concatenate([za[::-1][:-1], ref.z[order], zt])
    T_all = np.concatenate([Ta[::-1][:-1], ref.T[order], Tt])
    lP_all = np.concatenate([np.log10(Pa[::-1][:-1]), np.log10(ref.P_gas[order]), np.log10(np.maximum(Pt, 1e-300))])
    T_t = np.interp(zg, z_all, T_all)
    lP_t = np.interp(zg, z_all, lP_all)

    # target T(z); e from the SPHERA EOS at (T, P_target); then rho from discrete HSE with the *table* pressure
    sts = eos_solver.solve_batch(T_t, 10.0 ** lP_t, with_thermo=False, raise_on_fail=False)
    e = np.array([s.u_spec for s in sts])
    rho0 = np.array([s.rho for s in sts])
    n = len(zg)
    g = np.array([g_of_z(z) for z in zg])
    rho = np.empty(n)
    P = np.empty(n)

    s_1d = float(eos_tab.entropy(rho0[NG], e[NG])) if getattr(eos_tab, "s", None) is not None else float("nan")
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

    def solve_rho(target_fn, e_k, r_guess):
        """Bisection in log rho on f(r) = p_tab(r, e(r)) - target_fn(r) (monotonic increasing); e_k is a number or
        a function of rho (on the chosen adiabat)."""
        e_fn = e_k if callable(e_k) else (lambda r: e_k)
        lo, hi = np.log10(r_guess) - 2.0, np.log10(r_guess) + 2.0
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
    rho[k0] = solve_rho(lambda r: P_anchor, e[k0], rho0[k0])
    P[k0] = p_tab(rho[k0], e[k0])
    for k in range(k0 - 1, -1, -1):                    # P_k - P_{k+1} = (rho_k g_k dz_k + rho_{k+1} g_{k+1} dz_{k+1}) / 2
        Pk1, rk1, gk1, gk, dk, dk1 = P[k + 1], rho[k + 1], g[k + 1], g[k], dzg[k], dzg[k + 1]
        target = lambda r: Pk1 + 0.5 * (r * gk * dk + rk1 * gk1 * dk1)
        if deep[k]:
            rho[k] = solve_rho(target, e_adiabat, rho0[k])
            e[k] = e_adiabat(rho[k])
        else:
            rho[k] = solve_rho(target, e[k], rho0[k])
        P[k] = p_tab(rho[k], e[k])
    for k in range(k0 + 1, n):                         # upwards: P_k = P_{k-1} - (rho_{k-1} g dz + rho_k g dz) / 2
        Pk1, rk1, gk1, gk, dk, dk1 = P[k - 1], rho[k - 1], g[k - 1], g[k], dzg[k], dzg[k - 1]
        target = lambda r: Pk1 - 0.5 * (r * gk * dk + rk1 * gk1 * dk1)
        rho[k] = solve_rho(target, e[k], rho0[k])
        P[k] = p_tab(rho[k], e[k])
    T_tab, _, _ = eos_tab.lookup(np, rho, e)
    out = {"z": zg, "T": T_tab, "P": P, "rho": rho, "e": e, "e_in": e[:NG].copy(), "T_target": T_t, "s_1d": s_1d}
    if s_bottom is not None:
        out["adiabat_lrho"], out["adiabat_e"] = lr_ad, e_ad
    return out


def velocity_seed(nx, ny, nz, z_centers, amp_cms, seed, k_max=4, z_full=-0.2e8, z_zero=0.1e8):
    """Smooth random vertical velocity (low horizontal wavenumbers): full amplitude below z_full (the Sun:
    -0.2 Mm), tapering linearly to zero at z_zero (+0.1 Mm; none in the upper photosphere)."""
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((nz, nx, ny))
    f = np.fft.fftn(noise, axes=(1, 2))
    kx = np.fft.fftfreq(nx) * nx
    ky = np.fft.fftfreq(ny) * ny
    mask = (np.abs(kx)[:, None] <= k_max) & (np.abs(ky)[None, :] <= k_max)
    smooth = np.real(np.fft.ifftn(f * mask[None], axes=(1, 2)))
    smooth /= max(np.std(smooth), 1e-30)
    env = np.clip((z_zero - z_centers) / (z_zero - z_full), 0.0, 1.0)
    vz = amp_cms * smooth * env[:, None, None]
    vz -= vz.mean(axis=(1, 2), keepdims=True)
    return vz
