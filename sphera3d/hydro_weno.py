"""Higher-order hydro step for ``hydro.Hydro3D`` (``hydro_scheme = "weno5"``), array version (NumPy / CuPy).

Same equations, grid, gravity, boundaries and radiative source as the MUSCL-Hancock scheme of hydro.py; only the
numerics differ:

* reconstruction: fifth-order WENO-Z (Borges et al. 2008; weights with exponent 2, Castro, Costa & Don 2011) of
  the primitive variables (rho, v, P, e) at every face, from the five cells i-2 .. i+2 (uniform-grid coefficients;
  the vertical grid is smoothly stretched). In z the pressure is reconstructed as its deviation from discrete
  hydrostatic equilibrium around the cell (P_j minus the hydrostatic extrapolation of P_k to level j with the
  same discrete rule as the MUSCL scheme), so a hydrostatic state stays exactly at rest (well balanced). Cells
  whose five-cell stencil leaves the grid in z (the ghost cells) use first-order states with the hydrostatic
  pressure extrapolation; a face state with rho <= 0, P <= 0 or e below the floor falls back to first order.
* Riemann solver: HLLC-LM (Fleischmann, Adami & Adams 2020): HLLC whose acoustic dissipation is reduced at low
  Mach number by scaling the outer wave speeds S_L, S_R with phi = sin(min(1, Ma / 0.1) pi / 2),
  Ma = max(|u_L| / c_L, |u_R| / c_R), written in the form
  F = (F_L + F_R)/2 + [phi S_L (U*_L - U_L) + |S*| (U*_L - U*_R) + phi S_R (U*_R - U_R)] / 2  (S_L < 0 < S_R),
  which is exactly HLLC for phi = 1 and keeps stationary contacts (and hydrostatic states) exact.
* time integration: third-order strong-stability-preserving Runge-Kutta (Shu & Osher 1988; Gottlieb & Shu 1998),
  U1 = U + dt L(U), U2 = 3/4 U + 1/4 (U1 + dt L(U1)), U^{n+1} = 1/3 U + 2/3 (U2 + dt L(U2)), with the radiative
  heating Q_rad held fixed over the step.

The GPU path (gpu_hydro_weno.py) follows these expressions term by term.
"""

import math

from .hydro import FACE_FLOOR, NG, face_sound_speed, wall_pressure

MA_LIMIT = 0.1                                  # HLLC-LM: full HLLC dissipation above this Mach number
RK3 = ((0.0, 1.0), (0.75, 0.25), (1.0 / 3.0, 2.0 / 3.0))   # (c0, c1): U <- c0 U^n + c1 (U + dt L(U))


def weno5z(xp, a, b, c, d, e):
    """WENO-Z value at the right face of the middle cell c from the cells (a, b, c, d, e) = (i-2 .. i+2)."""
    q0 = (2.0 * a - 7.0 * b + 11.0 * c) / 6.0
    q1 = (-b + 5.0 * c + 2.0 * d) / 6.0
    q2 = (2.0 * c + 5.0 * d - e) / 6.0
    s0 = a - 2.0 * b + c
    t0 = a - 4.0 * b + 3.0 * c
    s1 = b - 2.0 * c + d
    t1 = b - d
    s2 = c - 2.0 * d + e
    t2 = 3.0 * c - 4.0 * d + e
    b0 = 13.0 / 12.0 * (s0 * s0) + 0.25 * (t0 * t0)
    b1 = 13.0 / 12.0 * (s1 * s1) + 0.25 * (t1 * t1)
    b2 = 13.0 / 12.0 * (s2 * s2) + 0.25 * (t2 * t2)
    eps = 1.0e-40 + 2.0e-13 * (a * a + b * b + c * c + d * d + e * e)
    t5 = xp.abs(b0 - b2)
    r0 = t5 / (b0 + eps)
    r1 = t5 / (b1 + eps)
    r2 = t5 / (b2 + eps)
    w0 = 0.1 * (1.0 + r0 * r0)
    w1 = 0.6 * (1.0 + r1 * r1)
    w2 = 0.3 * (1.0 + r2 * r2)
    return (w0 * q0 + w1 * q1 + w2 * q2) / (w0 + w1 + w2)


def hllc_lm(xp, rL, uL, aL, bL, pL, EL, cL, rR, uR, aR, bR, pR, ER, cR):
    """HLLC-LM flux for normal velocity u and tangential velocities a, b. Returns (F_rho, F_u, F_a, F_b, F_E)."""
    SL = xp.minimum(uL - cL, uR - cR)
    SR = xp.maximum(uL + cL, uR + cR)
    dL = rL * (SL - uL)
    dR = rR * (SR - uR)
    den = dL - dR
    Ss = (pR - pL + uL * dL - uR * dR) / xp.where(xp.abs(den) > 1e-300, den, 1e-300)
    FL = (rL * uL, rL * uL * uL + pL, rL * uL * aL, rL * uL * bL, (EL + pL) * uL)
    FR = (rR * uR, rR * uR * uR + pR, rR * uR * aR, rR * uR * bR, (ER + pR) * uR)
    UL = (rL, rL * uL, rL * aL, rL * bL, EL)
    UR = (rR, rR * uR, rR * aR, rR * bR, ER)
    sub = (SL < 0.0) & (SR > 0.0)
    gL = xp.where(sub, SL - Ss, 1.0)
    gR = xp.where(sub, SR - Ss, 1.0)
    fL = dL / gL
    fR = dR / gR
    UsL = (fL, fL * Ss, fL * aL, fL * bL, fL * (EL / rL + (Ss - uL) * (Ss + pL / dL)))
    UsR = (fR, fR * Ss, fR * aR, fR * bR, fR * (ER / rR + (Ss - uR) * (Ss + pR / dR)))
    Ma = xp.maximum(xp.abs(uL) / cL, xp.abs(uR) / cR)
    phi = xp.sin(xp.minimum(1.0, Ma / MA_LIMIT) * (0.5 * math.pi))
    aSs = xp.abs(Ss)
    out = []
    for n in range(5):
        Fm = 0.5 * (FL[n] + FR[n]) + 0.5 * (phi * SL * (UsL[n] - UL[n]) + aSs * (UsL[n] - UsR[n])
                                            + phi * SR * (UsR[n] - UR[n]))
        out.append(xp.where(SL >= 0.0, FL[n], xp.where(SR <= 0.0, FR[n], Fm)))
    return out


def _fallback(xp, Wf, W1, e_floor):
    """Face states Wf (6 arrays) with rho, P > 0 and e above the floor, else the first-order states W1."""
    bad = (Wf[0] <= 0.0) | (Wf[4] <= 0.0) | (Wf[5] <= e_floor)
    return [xp.where(bad, b, a) for a, b in zip(Wf, W1)]


def _flux_from(xp, WL, WR, cL, cR, normal):
    idx = {1: (1, 2, 3), 2: (2, 1, 3), 3: (3, 1, 2)}[normal]
    rL, pL, eL = WL[0], WL[4], WL[5]
    rR, pR, eR = WR[0], WR[4], WR[5]
    uL, aL, bL = WL[idx[0]], WL[idx[1]], WL[idx[2]]
    uR, aR, bR = WR[idx[0]], WR[idx[1]], WR[idx[2]]
    EL = rL * (eL + 0.5 * (uL * uL + aL * aL + bL * bL))
    ER = rR * (eR + 0.5 * (uR * uR + aR * aR + bR * bR))
    Fr, Fu, Fa, Fb, FE = hllc_lm(xp, rL, uL, aL, bL, pL, EL, cL, rR, uR, aR, bR, pR, ER, cR)
    F = [None] * 5
    F[0], F[4] = Fr, FE
    F[idx[0]], F[idx[1]], F[idx[2]] = Fu, Fa, Fb
    return F


def _euler_stage(h, dt, Q_rad):
    """U + dt L(U) for the interior cells of the current state of h (list of 5 arrays, conserved order)."""
    xp = h.xp
    dx, dy, dz, g = h.dx, h.dy, h.dz, h.g
    rho, vx, vy, vz, e, P, T, g1 = h.primitives()
    rho, vx, vy, vz, e = h._fill_ghosts(rho, vx, vy, vz, e)
    _, P, g1 = h.eos.lookup(xp, rho, e)
    c = xp.sqrt(g1 * P / rho)
    pr = P / rho
    W = [rho, vx, vy, vz, P, e]
    N = rho.shape[0]
    ef = h.e_floor

    # ---- x and y: periodic, WENO-Z of every primitive variable
    def faces_xy(axis):
        WL, WR = [], []
        for a in W:
            am2, am1 = xp.roll(a, 2, axis=axis), xp.roll(a, 1, axis=axis)
            ap1, ap2 = xp.roll(a, -1, axis=axis), xp.roll(a, -2, axis=axis)
            WL.append(weno5z(xp, am2, am1, a, ap1, ap2))
            WR.append(weno5z(xp, ap2, ap1, a, am1, am2))
        WL = _fallback(xp, WL, W, ef)
        WR = _fallback(xp, WR, W, ef)
        cL = face_sound_speed(xp, g1, WL[4], WL[0], pr)
        cR = face_sound_speed(xp, g1, WR[4], WR[0], pr)
        WR = [xp.roll(a, -1, axis=axis) for a in WR]           # right state of face i+1/2 = cell i+1
        return _flux_from(xp, WL, WR, cL, xp.roll(cR, -1, axis=axis), axis)

    Fx = faces_xy(1)
    Fy = faces_xy(2)

    # ---- z: WENO-Z where the 5-cell stencil exists (k = 2 .. N-3), hydrostatic-deviation pressure
    rg = rho * g
    half = 0.5 * rg * dz
    # first-order hydrostatic top-face pressure, kept positive (<= 0 where a cell is >= 2 local pressure scale heights
    # thick: cool pockets at a coarse top)
    P_top1 = xp.maximum(P - half, FACE_FLOOR * P)
    H = 0.5 * (rg[:-1] * dz[:-1] + rg[1:] * dz[1:])               # discrete HSE drop from level j to j+1
    K = slice(2, N - 2)
    WLz, WRz = [], []
    for n, a in enumerate(W):
        if n == 4:
            Pk = P[K]
            dm2 = P[0:N - 4] - (Pk + H[1:N - 3] + H[0:N - 4])
            dm1 = P[1:N - 3] - (Pk + H[1:N - 3])
            dp1 = P[3:N - 1] - (Pk - H[2:N - 2])
            dp2 = P[4:N] - (Pk - H[2:N - 2] - H[3:N - 1])
            zero = xp.zeros_like(Pk)
            L = P_top1.copy()
            R = P + half
            L[K] = Pk - half[K] + weno5z(xp, dm2, dm1, zero, dp1, dp2)
            R[K] = Pk + half[K] + weno5z(xp, dp2, dp1, zero, dm1, dm2)
        else:
            L = a.copy()
            R = a.copy()
            L[K] = weno5z(xp, a[0:N - 4], a[1:N - 3], a[K], a[3:N - 1], a[4:N])
            R[K] = weno5z(xp, a[4:N], a[3:N - 1], a[K], a[1:N - 3], a[0:N - 4])
        WLz.append(L)
        WRz.append(R)
    W1L = [rho, vx, vy, vz, P_top1, e]                            # first-order states (hydrostatic pressure)
    W1R = [rho, vx, vy, vz, P + half, e]
    WLz = _fallback(xp, WLz, W1L, ef)
    WRz = _fallback(xp, WRz, W1R, ef)
    Fz = _flux_from(xp, [a[:-1] for a in WLz], [a[1:] for a in WRz],
                    face_sound_speed(xp, g1[:-1], WLz[4][:-1], WLz[0][:-1], pr[:-1]),
                    face_sound_speed(xp, g1[1:], WRz[4][1:], WRz[0][1:], pr[1:]), 3)   # face k+1/2, k = 0..N-2
    if h.bottom == "closed":                                     # wall face: no mass/energy flux, wall pressure only
        kf = NG - 1
        for n in (0, 1, 2, 4):
            Fz[n][kf] = 0.0
        Fz[3][kf] = wall_pressure(xp, WRz[4][kf + 1], WRz[0][kf + 1], WRz[3][kf + 1], c[kf + 1])

    s = h.interior
    k0, k1 = NG, NG + h.nz
    U = [h.rho, h.mx, h.my, h.mz, h.E]
    out = []
    for n in range(5):
        dFx = (Fx[n] - xp.roll(Fx[n], 1, axis=1)) / dx
        dFy = (Fy[n] - xp.roll(Fy[n], 1, axis=2)) / dy
        dFz = (Fz[n][k0:k1] - Fz[n][k0 - 1:k1 - 1]) / dz[s]
        out.append(U[n][s] - dt * (dFx[s] + dFy[s] + dFz))
    out[3] = out[3] - dt * rho[s] * g[s]
    out[4] = out[4] - dt * g[s] * 0.5 * (Fz[0][k0:k1] + Fz[0][k0 - 1:k1 - 1]) + dt * Q_rad
    return out


def step_arrays(h, dt, Q_rad):
    """One SSP-RK3 step of the WENO5-Z / HLLC-LM scheme on the state of h (in place)."""
    xp = h.xp
    s = h.interior
    U = [h.rho, h.mx, h.my, h.mz, h.E]
    U0 = [a[s].copy() for a in U]
    for c0, c1 in RK3:
        stage = _euler_stage(h, dt, Q_rad)
        for a, u0, st in zip(U, U0, stage):
            a[s] = c0 * u0 + c1 * st
        h.rho[s] = xp.maximum(h.rho[s], 1e-30)
