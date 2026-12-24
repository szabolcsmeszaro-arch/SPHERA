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
* Riemann solver: low-Mach HLLC. Between the outer waves (S_L < 0 < S_R) the flux is the HLLC star flux of the
  side the contact moves away from, F = S* U*_K + p*_LM D* (K = L for S* >= 0, else R; D* = (0, 1, 0, 0, S*) in
  the face frame), so the mass flux S* rho*_K is plain HLLC; only the star pressure in the momentum and energy
  fluxes is brought towards the impedance-weighted mean p_z = (z_L p_R + z_R p_L) / (z_L + z_R) (z_K =
  |rho_K (S_K - u_K)|), p*_LM = p_z + phi (p*_HLLC - p_z) (until 2026-12-21 the arithmetic mean (p_L + p_R)/2), with
  phi = sin(min(1, Ma / 0.1) pi / 2), Ma = max(|u_L| / c_L, |u_R| / c_R): the velocity-jump term rho c (u_L - u_R)
  of p*, the excess acoustic dissipation of HLLC at low Mach number, shrinks with phi, while the pressure
  dissipation of the mass flux (~ (p_L - p_R) / 2c, the pressure-velocity coupling that damps odd-even
  checkerboard modes) is kept. Exactly HLLC for phi = 1; stationary contacts and hydrostatic states stay exact
  (S* = 0). (Until 2026-12-21: the HLLC-LM of Fleischmann, Adami & Adams 2020, phi scaling S_L and S_R in
  F = (F_L + F_R)/2 + [phi S_L (U*_L - U_L) + |S*| (U*_L - U*_R) + phi S_R (U*_R - U_R)] / 2. At phi -> 0 its
  mass flux keeps only |S*| (rho*_L - rho*_R) / 2, which points up the pressure gradient: a pressure jump at rest
  gave F_rho = -dp^2 / (4 rho c^3 (1 - (dp / 2 rho c^2)^2)), mass flowing from low to high pressure whenever
  phi < |dp| / (2 rho c^2), and no damping of pressure checkerboards at all at u = 0.)
* time integration: third-order strong-stability-preserving Runge-Kutta (Shu & Osher 1988; Gottlieb & Shu 1998),
  U1 = U + dt L(U), U2 = 3/4 U + 1/4 (U1 + dt L(U1)), U^{n+1} = 1/3 U + 2/3 (U2 + dt L(U2)), with the radiative
  heating Q_rad held fixed over the step.

The GPU path (gpu_hydro_weno.py) follows these expressions term by term.
"""

import math

import numpy as np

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


def weno5z_nu(xp, a, b, c, d, e, C, D):
    """WENO-Z face value with grid-specific coefficients: C (.., 9) = the three candidate stencils' coefficients
    (q0 from (a, b, c), q1 from (b, c, d), q2 from (c, d, e)), D (.., 3) = their optimal weights; smoothness
    indicators and the Z weights as weno5z (scale-free). Equal to weno5z for the uniform-grid coefficients."""
    q0 = C[..., 0] * a + C[..., 1] * b + C[..., 2] * c
    q1 = C[..., 3] * b + C[..., 4] * c + C[..., 5] * d
    q2 = C[..., 6] * c + C[..., 7] * d + C[..., 8] * e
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
    w0 = D[..., 0] * (1.0 + r0 * r0)
    w1 = D[..., 1] * (1.0 + r1 * r1)
    w2 = D[..., 2] * (1.0 + r2 * r2)
    return (w0 * q0 + w1 * q1 + w2 * q2) / (w0 + w1 + w2)


def _face_row(edges, cells, xf):
    """Coefficients of the face value at xf of the polynomial whose averages over the cells (edges[j], edges[j+1])
    are given (degree len(cells) - 1)."""
    h = float(np.mean([edges[j + 1] - edges[j] for j in cells]))            # scale (conditioning)
    M = np.array([[(((edges[j + 1] - xf) / h) ** (m + 1) - ((edges[j] - xf) / h) ** (m + 1))
                   / ((m + 1) * (edges[j + 1] - edges[j]) / h) for m in range(len(cells))] for j in cells])
    return np.linalg.inv(M)[0]


def weno_z_coefficients(dz_cells):
    """Grid-specific WENO5 coefficients in z (5th order on the stretched grid; uniform-grid coefficients gave 2nd-3rd
    order where the cells change size: 4-20x the error of the exact reconstruction, 64^3 and 32^3 Sun grids).
    dz_cells: heights of all cells incl. ghosts (N,). Returns (CP, DP, CM, DM): for cell i the face value at its top
    face x_{i+1/2} from (i-2 .. i+2) (CP (N, 9), DP (N, 3); argument order of weno5z_nu: a = i-2 .. e = i+2) and at
    its bottom face x_{i-1/2} from (i+2 .. i-2) (CM, DM; a = i+2 .. e = i-2). Rows of cells without the five-cell
    stencil hold the uniform-grid values (not used)."""
    dz = np.asarray(dz_cells, dtype=np.float64)
    N = len(dz)
    edges = np.concatenate([[0.0], np.cumsum(dz)])
    C_u = np.array([2.0, -7.0, 11.0, -1.0, 5.0, 2.0, 2.0, 5.0, -1.0]) / 6.0
    D_u = np.array([0.1, 0.6, 0.3])
    CP = np.tile(C_u, (N, 1)); CM = CP.copy()
    DP = np.tile(D_u, (N, 1)); DM = DP.copy()
    for i in range(2, N - 2):
        for C, D, order, xf in ((CP, DP, [i - 2, i - 1, i, i + 1, i + 2], edges[i + 1]),
                                (CM, DM, [i + 2, i + 1, i, i - 1, i - 2], edges[i])):
            rows = [_face_row(edges, order[r:r + 3], xf) for r in range(3)]
            big = _face_row(edges, order, xf)
            A = np.zeros((5, 3))
            for r in range(3):
                A[r:r + 3, r] = rows[r]
            d, *_ = np.linalg.lstsq(A, big, rcond=None)
            C[i] = np.concatenate(rows)
            D[i] = d
    return CP, DP, CM, DM


def hllc_lm(xp, rL, uL, aL, bL, pL, EL, cL, rR, uR, aR, bR, pR, ER, cR):
    """HLLC-LM flux for normal velocity u and tangential velocities a, b. Returns (F_rho, F_u, F_a, F_b, F_E)."""
    SL = xp.minimum(uL - cL, uR - cR)
    SR = xp.maximum(uL + cL, uR + cR)
    dL = rL * (SL - uL)
    dR = rR * (SR - uR)
    den = xp.where(xp.abs(dL - dR) > 1e-300, dL - dR, 1e-300)
    Ss = (pR - pL + uL * dL - uR * dR) / den
    FL = (rL * uL, rL * uL * uL + pL, rL * uL * aL, rL * uL * bL, (EL + pL) * uL)
    FR = (rR * uR, rR * uR * uR + pR, rR * uR * aR, rR * uR * bR, (ER + pR) * uR)
    sub = (SL < 0.0) & (SR > 0.0)
    left = Ss >= 0.0                                     # upwind side of the contact
    rK, uK, aK, bK, pK, EK = (xp.where(left, q1, q2) for q1, q2 in
                              ((rL, rR), (uL, uR), (aL, aR), (bL, bR), (pL, pR), (EL, ER)))
    SK = xp.where(left, SL, SR)
    dK = xp.where(left, dL, dR)
    g = xp.where(sub, SK - Ss, 1.0)
    f = dK / g                                           # rho*_K
    ps = 0.5 * (pL + pR + dL * (Ss - uL) + dR * (Ss - uR))   # HLLC star pressure (= p*_L = p*_R)
    # p* = (z_L p_R + z_R p_L) / (z_L + z_R) + z_L z_R (u_L - u_R) / (z_L + z_R), z_K = |rho_K (S_K - u_K)|: only the
    # velocity-jump term is scaled with phi (until 2026-12-21 the arithmetic mean (p_L + p_R) / 2, which also mixed
    # (1 - phi) of its difference to the impedance-weighted mean into p* where the two sides' impedances differ)
    pa = (dL * pR - dR * pL) / den
    Ma = xp.maximum(xp.abs(uL) / cL, xp.abs(uR) / cR)
    phi = xp.sin(xp.minimum(1.0, Ma / MA_LIMIT) * (0.5 * math.pi))
    plm = pa + phi * (ps - pa)
    m = Ss * f                                           # mass flux, plain HLLC
    Fm = (m, m * Ss + plm, m * aK, m * bK,
          m * (EK / rK + (Ss - uK) * (Ss + pK / xp.where(sub, dK, 1.0))) + plm * Ss)
    return [xp.where(SL >= 0.0, FL[n], xp.where(SR <= 0.0, FR[n], Fm[n])) for n in range(5)]


def _fallback(xp, Wf, W1, e_floor, r_cell, p_cell):
    """Face states Wf (6 arrays), else the first-order states W1 where a face state has rho or P below FACE_FLOOR
    (0.1) x the cell's (as the MUSCL scheme's face floors; a positive density undershoot rho_f << rho_cell gave
    c_f = sqrt(Gamma_1 P_f / rho_f) >> c_cell and broke the cell-centred CFL step, until 2026-12-21 only
    rho_f, P_f <= 0 fell back) or e below the floor."""
    bad = ((Wf[0] <= FACE_FLOOR * r_cell) | (Wf[4] <= FACE_FLOOR * p_cell) | (Wf[5] <= e_floor))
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
        WL = _fallback(xp, WL, W, ef, rho, P)
        WR = _fallback(xp, WR, W, ef, rho, P)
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
    CP, DP, CM, DM = (c[K][:, None, None, :] for c in h.weno_z_coef())   # grid-specific coefficients in z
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
            L[K] = Pk - half[K] + weno5z_nu(xp, dm2, dm1, zero, dp1, dp2, CP, DP)
            R[K] = Pk + half[K] + weno5z_nu(xp, dp2, dp1, zero, dm1, dm2, CM, DM)
        else:
            L = a.copy()
            R = a.copy()
            L[K] = weno5z_nu(xp, a[0:N - 4], a[1:N - 3], a[K], a[3:N - 1], a[4:N], CP, DP)
            R[K] = weno5z_nu(xp, a[4:N], a[3:N - 1], a[K], a[1:N - 3], a[0:N - 4], CM, DM)
        WLz.append(L)
        WRz.append(R)
    W1L = [rho, vx, vy, vz, P_top1, e]                            # first-order states (hydrostatic pressure)
    if h.bottom == "open":
        # upper face of the last ghost cell (inflows; no five-cell stencil): the ghost's gas on its own adiabat at the
        # face pressure. (Until 2026-12-24 the ghost centre's rho and e with the face pressure: enthalpy too high by
        # P / rho (d ln rho)^2 / 2, half a cell of depth, up to ~20 times the flux of a red dwarf.)
        kf = NG - 1
        r_f = rho[kf] * (P_top1[kf] / P[kf]) ** (1.0 / g1[kf])
        e_f = e[kf] + 0.5 * (pr[kf] + P_top1[kf] / r_f) * xp.log(r_f / rho[kf])
        W1L[0], W1L[5] = rho.copy(), e.copy()
        for n, v in ((0, r_f), (5, e_f)):
            W1L[n][kf] = v
            WLz[n][kf] = v
    W1R = [rho, vx, vy, vz, P + half, e]
    WLz = _fallback(xp, WLz, W1L, ef, rho, P)
    WRz = _fallback(xp, WRz, W1R, ef, rho, P)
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
