"""Compressible radiation hydrodynamics of a whole star in a Cartesian box (star-in-a-box / global model).

Same equations and schemes as hydro.py (scheme = "muscl": unsplit MUSCL-Hancock, van Leer limiter, HLLC fluxes;
scheme = "weno5": WENO5-Z reconstruction, HLLC-LM fluxes, SSP-RK3, see hydro_global_weno.py; tabulated SPHERA EOS), but on a uniform cubic grid with the star at the centre, a spherically symmetric gravity field g(r) of a point
mass with a smoothed core, open boundaries on all six faces and an energy source in the core:

    d rho/dt    + div(rho v)          = 0
    d(rho v)/dt + div(rho v v + P I)  = rho G                    - rho v w_d(r) / t_drag
    d E/dt      + div((E + P) v)      = rho v . G + Q_rad + rho w(r) (e_ad(rho) - e) / t_relax

Well-balanced gravity: the starting model is a hydrostatic background P0(r) (initial_global.py). In the cells of
the hydrostatic region the pressure is reconstructed as P0 at the face times the (limited, linear) ratio P / P0c to
the cell's starting pressure - a ratio rather than a difference, so that the face pressures stay positive and
consistent however far the gas departs from the background (an additive deviation fails where the surface cools and
P << P0: the face pressure becomes negative) - and the gravity is G_a = (P0(face_hi) - P0(face_lo)) / (dx rho_start) along each axis, so
the starting state stays exactly at rest (HLLC keeps a contact at rest). G differs from the true g(r) only by the
O((dx/H_p)^2) difference between the cell and line averages of rho. Outside the hydrostatic region (the density
floor around the star) the plain pressure is reconstructed and G = -g(r) r_hat.

Core (inside r_core, weight w = (1 - (r/r_core)^2)^2), one of:
* fixed luminosity (L_heat > 0; not used by run_global.py; as in CO5BOLD star-in-a-box models): heating q = L w / sum(w dV) - the envelope's
  entropy then adjusts to what the 3D convection needs to carry L;
* fixed core entropy (what run_global.py uses: s_bottom, or by default the starting adiabat shifted by the driver's
  luminosity controller): the specific internal energy relaxes towards that of the core adiabat at the cell's density,
  e_ad(rho), on time t_relax - the global counterpart of the closed bottom of the box-in-a-star model (cooled gas is
  re-heated; the luminosity is a result). The
drag (same profile, time t_drag) damps slow drifts and oscillations of the core; the kinetic energy it removes stays
in the gas as heat (total energy is unchanged by the drag).

Self-gravity (optional): G also contains the monopole gravity of the gas in the box, G m_gas(<r) r / (r^8 + r0^8)^(3/8)
(updated every step; the background cells keep the well-balanced G and get only its change since the start), with a
point mass M_point = M - (gas mass of the starting model) for the unresolved core. Then the envelope may be heavy (a
realistic fraction of the stellar mass) and its gravity follows mass redistribution and mass loss.

Boundaries (ghost cells, all six faces): density extrapolated with the background density ratio (then floored),
e copied, tangential velocities copied, normal velocity copied if outward and mirrored if inward (no inflow).
Floors: rho >= rho_floor, e >= e(rho, T_floor); the mass and energy they add are counted.
"""

from typing import Any, Dict

import math

import numpy as np

from .hydro import FACE_FLOOR, _hllc, _vanleer, face_sound_speed

NGG = 2   # ghost cells per side


class HydroGlobal:
    def __init__(self, xp: Any, eos: Any, N: int, dx: float, init: Dict[str, Any], GM: float, r_core_smooth: float,
                 rho_floor: float, cfl: float = 0.4, r_core: float = 0.0, adiabat=None, t_relax: float = 0.0,
                 t_drag: float = 0.0, L_heat: float = 0.0, self_gravity: bool = False, GM_point: float = 0.0,
                 scheme: str = "muscl"):
        self.xp = xp
        if scheme not in ("muscl", "weno5"):
            raise ValueError("scheme must be 'muscl' (MUSCL-Hancock + HLLC) or 'weno5' (WENO5-Z + HLLC-LM + SSP-RK3)")
        self.scheme = scheme
        self.use_fused = True            # weno5: fused GPU / multi-core CPU kernels; False = array code (to compare)
        self._fused = None
        self.eos = eos
        self.N = N
        self.M = M = N + 2 * NGG
        self.dx = float(dx)
        self.cfl = cfl
        self.rho_floor = float(rho_floor)
        self.e_floor = -eos.e_off + 1.0e9
        c = init["centres"]
        X, Y, Z = c[:, None, None], c[None, :, None], c[None, None, :]
        r = xp.sqrt(X * X + Y * Y + Z * Z)
        self.r = r                                               # (M, M, M) cell-centre radii
        self.ln_rho0 = init["ln_rho0"]
        rho0 = init["rho"]
        e0 = init["e"]
        # ---- hydrostatic background (only where the starting state is not on the density floor)
        _, P0c, _ = eos.lookup(xp, rho0, e0)
        bg = rho0 >= 10.0 * self.rho_floor
        self.P0c = xp.where(bg, P0c, 0.0)
        R = (slice(1, M - 1),) * 3
        bgz = bg[R].copy()
        for a in range(3):
            for off in (-1, 1):
                bgz &= self._sh(bg, a, off)
        self.bgz = bgz                                           # (M-2)^3: full background stencil
        self.P0F = [xp.exp(lp) for lp in init["ln_P0F"]]          # face-centred background pressures
        gr = GM * r[R] / (r[R] ** 8 + r_core_smooth ** 8) ** 0.375          # g_smooth(r) on R
        rR = xp.maximum(r[R], 1e-30)
        coordsR = [X[1:M - 1], Y[:, 1:M - 1], Z[:, :, 1:M - 1]]
        self.G = []
        self.G_bg = []
        for a in range(3):
            lo, hi = self._faces(self.P0F[a], a)
            G_bg = (hi - lo) / (self.dx * rho0[R])
            self.G_bg.append(G_bg)
            self.G.append(xp.where(bgz, G_bg, -gr * coordsR[a] / rR))
        # ---- self-gravity (monopole): g(r) = (G M_point + G m_gas(<r)) r / (r^8 + r0^8)^(3/8), the smoothing of the
        # starting model (initial_global.EnvelopeGravity); m_gas(<r) from the gas in the box, binned in shells of dx/4
        self.self_gravity = bool(self_gravity)
        if self.self_gravity:
            self._sg_rR = rR
            self._sg_sR = rR / (rR ** 8 + r_core_smooth ** 8) ** 0.375          # g per unit G M_enclosed
            self._sg_nR = [coordsR[a] / rR for a in range(3)]
            self._sg_dr = 0.25 * self.dx
            I0 = (slice(NGG, NGG + N),) * 3
            self._sg_ib = xp.floor(r[I0] / self._sg_dr).astype(xp.int64).ravel()
            self._sg_nb = int(float(xp.max(rR)) / self._sg_dr) + 2
            self._sg_edges = xp.arange(self._sg_nb + 1, dtype=xp.float64) * self._sg_dr
            self.GM_point = float(GM_point)
            self._sg_menc0 = self._enclosed_mass(rho0)
            self.update_gravity(rho0)
        # ---- core relaxation and drag (interior cells)
        I = (slice(NGG, NGG + N),) * 3
        rI = r[I]
        self.w_core = None
        self.q_core = None
        self.ad_lr = None
        if r_core > 0.0 and (adiabat is not None or L_heat > 0.0):
            w = xp.clip(1.0 - (rI / r_core) ** 2, 0.0, 1.0) ** 2
            if float(xp.sum(w)) <= 0.0:
                raise ValueError("the core contains no cells: increase core_radius or the grid")
            self.w_core = w
            self.t_drag = float(t_drag)
            if L_heat > 0.0:                              # fixed luminosity: heating q = L w / sum(w dV)
                self.q_core = (1.0 / (float(xp.sum(w)) * self.dx ** 3)) * w      # per unit luminosity
                self.L_heat_now = float(L_heat)           # the driver may lower it during the start-up
            else:                                         # fixed core entropy: relaxation to the adiabat
                self.ad_lr = xp.asarray(np.asarray(adiabat[0], dtype=np.float64))
                self.ad_e = xp.asarray(np.asarray(adiabat[1], dtype=np.float64))
                self.t_relax = float(t_relax)
        self.E_core_added = xp.zeros(())                        # [erg] energy supplied by the core (backend 0-d)
        self.de_core = 0.0          # offset [erg/g] added to the core's target e (set by the luminosity controller)
        self.m_core_eff = float(xp.sum(rho0[I] * self.w_core)) * self.dx ** 3 if self.w_core is not None else 0.0
        # ---- state (conserved, full arrays incl. ghosts)
        self.rho = rho0.copy()
        self.mx = xp.zeros((M, M, M))
        self.my = xp.zeros((M, M, M))
        self.mz = xp.zeros((M, M, M))
        self.E = rho0 * e0
        self.floor_lr = self.floor_e = None
        self.e_rho_floor = None                                   # e of the temperature floor at rho_floor
        self.mass_floor_added = xp.zeros(())                     # [g] (backend 0-d array: no host sync)
        # radial damping (set_radial_damping): shell index and radial unit vector of every interior cell
        self.t_rdamp = 0.0
        rIc = xp.maximum(rI, 1e-30)
        cI = c[NGG:NGG + N]
        self._nr = (cI[:, None, None] / rIc, cI[None, :, None] / rIc, cI[None, None, :] / rIc)
        self._ish = xp.floor(rI / self.dx).astype(xp.int64).ravel()
        self._nsh = int(xp.max(self._ish)) + 1

    # ------------------------------------------------------------------ self-gravity
    def _enclosed_mass(self, rho_full):
        """Gas mass [g] inside the radius of every cell of R (monopole; interior cells binned in shells of dx/4,
        linear within a shell)."""
        xp = self.xp
        s = (slice(NGG, NGG + self.N),) * 3
        msh = xp.bincount(self._sg_ib, rho_full[s].ravel(), self._sg_nb) * self.dx ** 3
        cum = xp.concatenate([xp.zeros(1), xp.cumsum(msh)])
        rR = self._sg_rR
        return xp.interp(xp.ascontiguousarray(rR.ravel()), self._sg_edges, cum).reshape(rR.shape)

    def update_gravity(self, rho_full=None):
        """Recompute G from the current mass distribution: in the background cells the well-balanced G_bg plus the
        change of the gas's gravity since the start (so the starting state stays exactly balanced), elsewhere the full
        monopole gravity. Gas lost through the box faces no longer pulls; the core's point mass is fixed."""
        if not self.self_gravity:
            return
        xp = self.xp
        menc = self._enclosed_mass(self.rho if rho_full is None else rho_full)
        G = 6.67430e-8
        g_full = (self.GM_point + G * menc) * self._sg_sR
        dg = G * (menc - self._sg_menc0) * self._sg_sR
        for a in range(3):
            n = self._sg_nR[a]
            self.G[a] = xp.where(self.bgz, self.G_bg[a] - dg * n, -g_full * n)
        self.m_enclosed_R = menc

    # ------------------------------------------------------------------ helpers
    def _sh(self, a_full, axis, off):
        """Region R = [1:M-1]^3 of a full array, shifted by off cells along axis."""
        M = self.M
        idx = [slice(1, M - 1)] * 3
        idx[axis] = slice(1 + off, M - 1 + off)
        return a_full[tuple(idx)]

    def _faces(self, F, axis):
        """(lo, hi) face values of every cell of R from a face array F (M-1 along axis, M across)."""
        M = self.M
        lo = [slice(1, M - 1)] * 3
        hi = [slice(1, M - 1)] * 3
        lo[axis] = slice(0, M - 2)
        hi[axis] = slice(1, M - 1)
        return F[tuple(lo)], F[tuple(hi)]

    @property
    def interior(self):
        return (slice(NGG, NGG + self.N),) * 3

    def set_state(self, rho, vx, vy, vz, e):
        s = self.interior
        self.rho[s] = rho
        self.mx[s] = rho * vx
        self.my[s] = rho * vy
        self.mz[s] = rho * vz
        self.E[s] = rho * (e + 0.5 * (vx * vx + vy * vy + vz * vz))

    def primitives(self):
        xp = self.xp
        rho = xp.maximum(self.rho, 1.0e-3 * self.rho_floor)
        vx, vy, vz = self.mx / rho, self.my / rho, self.mz / rho
        e = xp.maximum(self.E / rho - 0.5 * (vx * vx + vy * vy + vz * vz), self.e_floor)
        T, P, g1 = self.eos.lookup(xp, rho, e)
        return rho, vx, vy, vz, e, P, T, g1

    def interior_primitives(self):
        s = self.interior
        return [a[s] for a in self.primitives()]

    # ------------------------------------------------------------------ boundaries
    def _fill_ghosts(self, rho, vx, vy, vz, e):
        xp = self.xp
        M = self.M
        v = [vx, vy, vz]
        lnr0 = self.ln_rho0
        for a in range(3):
            for side in (0, 1):
                edge = NGG if side == 0 else M - 1 - NGG
                for m in range(1, NGG + 1):
                    g = edge - m if side == 0 else edge + m
                    ig = [slice(None)] * 3
                    ie = [slice(None)] * 3
                    ig[a], ie[a] = g, edge
                    ig, ie = tuple(ig), tuple(ie)
                    ratio = xp.exp(xp.clip(lnr0[ig] - lnr0[ie], -50.0, 0.0))
                    rho[ig] = xp.maximum(rho[ie] * ratio, self.rho_floor)
                    e[ig] = e[ie]
                    for b in range(3):
                        if b == a:          # outward: copied (open); inward: mirrored (no inflow - v = 0 in the
                            # ghost left a rarefaction at the face that drew gas in at about half the edge speed;
                            # until 2026-12-21)
                            v[b][ig] = -xp.abs(v[b][ie]) if side == 0 else xp.abs(v[b][ie])
                        else:
                            v[b][ig] = v[b][ie]
        return rho, vx, vy, vz, e

    # ------------------------------------------------------------------ time step
    def max_rate(self, prims):
        """max over interior cells of sum_a (|v_a| + c_s) / dx (0-d backend array, no host sync)."""
        xp = self.xp
        rho, vx, vy, vz, e, P, T, g1 = prims
        s = self.interior
        c = xp.sqrt(g1[s] * P[s] / rho[s])
        return xp.max(xp.abs(vx[s]) + xp.abs(vy[s]) + xp.abs(vz[s]) + 3.0 * c) / self.dx

    def step(self, dt: float, Q_rad):
        """Advance by dt with radiative heating Q_rad (N, N, N) [erg/cm^3/s]; core heating and drag included."""
        if self.scheme == "weno5":
            self._weno_step(dt, Q_rad)
        else:
            self._muscl_step(dt, Q_rad)
        self._finish_step(dt)

    def _weno_step(self, dt, Q_rad):
        """WENO5-Z + HLLC-LM + SSP-RK3 (hydro_global_weno.py), density floor included."""
        from . import cpu_numba
        from .gpu_ops import is_cupy
        if self._fused is None and self.use_fused:
            if is_cupy(self.xp):
                from .gpu_hydro_global import FusedGlobalWeno
                self._fused = FusedGlobalWeno(self)
            elif cpu_numba.available():
                self._fused = cpu_numba.CpuHydroGlobal(self)
        if self._fused is not None and self.use_fused:
            self._fused.step(dt, Q_rad)
        else:
            from .hydro_global_weno import step_arrays
            step_arrays(self, dt, Q_rad)

    def _muscl_step(self, dt, Q_rad):
        """Unsplit MUSCL-Hancock + HLLC, density floor included."""
        xp = self.xp
        dx = self.dx
        M, N = self.M, self.N
        rho, vx, vy, vz, e, P, T, g1 = self.primitives()
        rho, vx, vy, vz, e = self._fill_ghosts(rho, vx, vy, vz, e)
        _, P, g1 = self.eos.lookup(xp, rho, e)
        R = (slice(1, M - 1),) * 3
        Wf = [rho, vx, vy, vz, e]                  # full arrays
        W = [a[R] for a in Wf]
        pR = P[R]
        c2 = (g1 * P / rho)[R]
        g1R = g1[R]
        bgz = self.bgz
        dW = []
        dPs = []                                   # pressure slopes used in the predictor, per axis
        dds = []                                   # limited deviation slopes (background cells)
        dps = []                                   # plain limited pressure slopes
        P0c_safe = xp.where(self.P0c > 0.0, self.P0c, 1.0)
        rat = xp.where(self.P0c > 0.0, P / P0c_safe, 0.0)          # P / P0 (only used in background cells)
        ratR = rat[R]
        for a in range(3):
            dW.append([_vanleer(xp, q[R] - self._sh(q, a, -1), self._sh(q, a, 1) - q[R]) for q in Wf])
            dp = _vanleer(xp, pR - self._sh(P, a, -1), self._sh(P, a, 1) - pR)
            dd = _vanleer(xp, ratR - self._sh(rat, a, -1), self._sh(rat, a, 1) - ratR)
            lo, hi = self._faces(self.P0F[a], a)
            dPs.append(xp.where(bgz, hi * (ratR + 0.5 * dd) - lo * (ratR - 0.5 * dd), dp))
            dds.append(dd)
            dps.append(dp)
        r_, ux, uy, uz, ee = W
        u = [ux, uy, uz]
        divv = (dW[0][1] + dW[1][2] + dW[2][3]) / dx

        def adv(i):
            return (ux * dW[0][i] + uy * dW[1][i] + uz * dW[2][i]) / dx

        h = 0.5 * dt
        r_h = xp.maximum(r_ - h * (adv(0) + r_ * divv), 1.0e-3 * self.rho_floor)
        u_h = [u[a] - h * (adv(a + 1) + dPs[a] / (r_ * dx) - self.G[a]) for a in range(3)]
        p_adv = (ux * dPs[0] + uy * dPs[1] + uz * dPs[2]) / dx
        p_h = xp.maximum(pR - h * (p_adv + r_ * c2 * divv), 1.0e-30)
        e_h = ee - h * (adv(4) + (pR / r_) * divv)
        Wh = [r_h, u_h[0], u_h[1], u_h[2], e_h]
        c_cell = xp.sqrt(c2)
        rat_h = p_h / P0c_safe[R]

        I_tr = slice(1, N + 1)                     # interior range within R
        U = [self.rho, self.mx, self.my, self.mz, self.E]
        s = self.interior
        dU = [xp.zeros((N, N, N)) for _ in range(5)]
        work = xp.zeros((N, N, N))
        for a in range(3):
            lo, hi = self._faces(self.P0F[a], a)
            pL_all = xp.where(bgz, hi * xp.maximum(rat_h + 0.5 * dds[a], 0.0), p_h + 0.5 * dps[a])
            pR_all = xp.where(bgz, lo * xp.maximum(rat_h - 0.5 * dds[a], 0.0), p_h - 0.5 * dps[a])
            iL = [I_tr] * 3
            iR = [I_tr] * 3
            iL[a] = slice(0, N + 1)
            iR[a] = slice(1, N + 2)
            iL, iR = tuple(iL), tuple(iR)
            WL = [(q + 0.5 * d)[iL] for q, d in zip(Wh, dW[a])]
            WRt = [(q - 0.5 * d)[iR] for q, d in zip(Wh, dW[a])]
            nrm = a + 1
            tr = [b + 1 for b in range(3) if b != a]
            rL, uL, aL, bL, eL = WL[0], WL[nrm], WL[tr[0]], WL[tr[1]], WL[4]
            rRr, uRr, aRr, bRr, eRr = WRt[0], WRt[nrm], WRt[tr[0]], WRt[tr[1]], WRt[4]
            rL = xp.maximum(rL, xp.maximum(1.0e-3 * self.rho_floor, FACE_FLOOR * Wh[0][iL]))   # face positivity
            rRr = xp.maximum(rRr, xp.maximum(1.0e-3 * self.rho_floor, FACE_FLOOR * Wh[0][iR]))
            pL = xp.maximum(pL_all[iL], xp.maximum(1.0e-30, FACE_FLOOR * p_h[iL]))
            pRr = xp.maximum(pR_all[iR], xp.maximum(1.0e-30, FACE_FLOOR * p_h[iR]))
            EL = rL * (eL + 0.5 * (uL * uL + aL * aL + bL * bL))
            ER = rRr * (eRr + 0.5 * (uRr * uRr + aRr * aRr + bRr * bRr))
            prc = p_h / xp.maximum(Wh[0], 1e-300)
            cL = face_sound_speed(xp, g1R[iL], pL, rL, prc[iL])          # half-step level, as the face states
            cR = face_sound_speed(xp, g1R[iR], pRr, rRr, prc[iR])
            Fr, Fu, Fa, Fb, FE = _hllc(xp, rL, uL, aL, bL, pL, EL, cL, rRr, uRr, aRr, bRr, pRr, ER, cR)
            F = [None] * 5
            F[0], F[4] = Fr, FE
            F[nrm], F[tr[0]], F[tr[1]] = Fu, Fa, Fb
            lo_s = [slice(None)] * 3
            hi_s = [slice(None)] * 3
            lo_s[a] = slice(0, N)
            hi_s[a] = slice(1, N + 1)
            lo_s, hi_s = tuple(lo_s), tuple(hi_s)
            for n in range(5):
                dU[n] -= (F[n][hi_s] - F[n][lo_s]) / dx
            work += self.G[a][(I_tr,) * 3] * 0.5 * (Fr[hi_s] + Fr[lo_s])
        rho_h_I = r_h[(I_tr,) * 3]
        for n in range(5):
            U[n][s] = U[n][s] + dt * dU[n]
        self.mx[s] = self.mx[s] + dt * rho_h_I * self.G[0][(I_tr,) * 3]
        self.my[s] = self.my[s] + dt * rho_h_I * self.G[1][(I_tr,) * 3]
        self.mz[s] = self.mz[s] + dt * rho_h_I * self.G[2][(I_tr,) * 3]
        self.E[s] = self.E[s] + dt * (work + Q_rad)
        # density floor right after the flux update: a cell emptied (even to rho <= 0) by the fluxes would otherwise
        # give log10 / division NaNs in the core heating and the radial damping below
        self._apply_density_floor()

    def _finish_step(self, dt):
        """Core heating and drag, radial damping, self-gravity of the new state."""
        xp = self.xp
        s = self.interior
        if self.w_core is not None:
            rho_c = self.rho[s]
            e_c = (self.E[s] - 0.5 * (self.mx[s] ** 2 + self.my[s] ** 2 + self.mz[s] ** 2) / rho_c) / rho_c
            if self.q_core is not None:
                dE = (dt * self.L_heat_now) * self.q_core
            else:
                f = xp.minimum(self.w_core * (dt / self.t_relax), 1.0)
                dE = rho_c * f * (xp.interp(xp.log10(rho_c), self.ad_lr, self.ad_e) + self.de_core - e_c)
            self.E[s] = self.E[s] + dE
            self.E_core_added = self.E_core_added + xp.sum(dE) * self.dx ** 3
            if self.t_drag > 0.0:                   # implicit drag; E unchanged -> kinetic energy becomes heat
                f = 1.0 / (1.0 + (dt / self.t_drag) * self.w_core)
                self.mx[s] *= f
                self.my[s] *= f
                self.mz[s] *= f
        self._damp_radial(dt)
        self.update_gravity()

    def set_radial_damping(self, t_damp: float):
        """Damp the shell-averaged (mass-weighted) radial velocity on time t_damp (0 = off)."""
        self.t_rdamp = float(t_damp)

    def _damp_radial(self, dt):
        """Remove a fraction dt / t_rdamp of the shell-averaged radial velocity: coherent expansion/contraction
        and radial pulsation are damped, the (non-radial) convective flows are not. Internal energy is unchanged
        (the removed kinetic energy leaves the system, as with the radial damping of the box model)."""
        if self.t_rdamp <= 0.0:
            return
        xp = self.xp
        s = self.interior
        rho = self.rho[s]
        nx, ny, nz = self._nr
        mr = self.mx[s] * nx + self.my[s] * ny + self.mz[s] * nz
        vbar = (xp.bincount(self._ish, mr.ravel(), self._nsh)
                / xp.maximum(xp.bincount(self._ish, rho.ravel(), self._nsh), 1e-300))[self._ish].reshape(rho.shape)
        f = min(dt / self.t_rdamp, 1.0)
        ke_old = 0.5 * (self.mx[s] ** 2 + self.my[s] ** 2 + self.mz[s] ** 2) / rho
        dm = -f * rho * vbar
        self.mx[s] += dm * nx
        self.my[s] += dm * ny
        self.mz[s] += dm * nz
        self.E[s] += 0.5 * (self.mx[s] ** 2 + self.my[s] ** 2 + self.mz[s] ** 2) / rho - ke_old

    # ------------------------------------------------------------------ floors
    def _apply_density_floor(self, weight: float = 1.0):
        """Cells below rho_floor (also rho <= 0 or NaN) get rho_floor: the mass is added at rest (momentum kept, so
        the velocity drops; zero momentum where rho was <= 0) with the cell's specific internal energy (that of the
        temperature floor at rho_floor where the cell had no valid one). weight: share of the added mass that is left
        at the end of the step (stages of the WENO5 scheme)."""
        xp = self.xp
        s = self.interior
        rho = self.rho[s]
        if xp is np and rho.min() >= self.rho_floor:            # nothing to do (GPU: the test would cost a host sync)
            return
        low = ~(rho >= self.rho_floor)
        rf = self.rho_floor
        pos = rho > 0.0
        rs_ = xp.where(pos, rho, 1.0)
        mx, my, mz = (xp.where(pos, a, 0.0) for a in (self.mx[s], self.my[s], self.mz[s]))
        e_old = (self.E[s] - 0.5 * (mx * mx + my * my + mz * mz) / rs_) / rs_
        e_fl = self.e_rho_floor if self.e_rho_floor is not None else self.e_floor
        e_new = xp.where(pos & xp.isfinite(e_old) & (e_old > e_fl), e_old, e_fl)
        self.mass_floor_added = self.mass_floor_added + weight * xp.sum(xp.where(low, rf - xp.where(pos, rho, 0.0), 0.0)) * self.dx ** 3
        self.rho[s] = xp.where(low, rf, rho)
        self.mx[s] = xp.where(low, mx, self.mx[s])
        self.my[s] = xp.where(low, my, self.my[s])
        self.mz[s] = xp.where(low, mz, self.mz[s])
        self.E[s] = xp.where(low, rf * e_new + 0.5 * (mx * mx + my * my + mz * mz) / rf, self.E[s])

    def set_temperature_floor(self, lrho_grid, e_min_grid):
        self.e_rho_floor = float(np.interp(math.log10(self.rho_floor), np.asarray(lrho_grid, dtype=np.float64),
                                           np.asarray(e_min_grid, dtype=np.float64)))
        self.floor_lr = self.xp.asarray(np.asarray(lrho_grid, dtype=np.float64))
        self.floor_e = self.xp.asarray(np.asarray(e_min_grid, dtype=np.float64))

    def apply_temperature_floor(self):
        """Raise e to e(rho, T_floor) where below; returns the energy added [erg] (0-d backend array)."""
        xp = self.xp
        if self.floor_lr is None:
            return xp.zeros(())
        s = self.interior
        rho = self.rho[s]
        e = (self.E[s] - 0.5 * (self.mx[s] ** 2 + self.my[s] ** 2 + self.mz[s] ** 2) / rho) / rho
        de = xp.maximum(xp.interp(xp.log10(rho), self.floor_lr, self.floor_e) - e, 0.0)
        self.E[s] = self.E[s] + rho * de
        return xp.sum(rho * de) * self.dx ** 3
