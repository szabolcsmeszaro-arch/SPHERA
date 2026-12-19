"""Compressible radiation hydrodynamics for the 3D box (finite volume, MUSCL-Hancock + HLLC).

Equations (z = height, increasing outwards; g(z) = G M / (R1 + z)^2 > 0):

    d rho/dt   + div(rho v)               = 0
    d(rho v)/dt + div(rho v v + P I)      = -rho g e_z
    d E/dt     + div((E + P) v)           = -rho g v_z + Q_rad,      E = rho (e + v^2/2)

e is the specific internal energy including ionisation and dissociation energy; P, T, Gamma_1 come from the
tabulated SPHERA EOS. Q_rad is the radiative heating from ``rt.RadiativeTransfer3D``.

Numerics (scheme = "muscl", default): unsplit MUSCL-Hancock (van Leer slope limiter, half-step predictor in primitive
variables), HLLC Riemann fluxes, explicit time stepping (CFL + radiative-relaxation limit). scheme = "weno5":
WENO5-Z reconstruction, HLLC-LM fluxes and SSP-RK3 time integration (hydro_weno.py, gpu_hydro_weno.py). In z the pressure slope is reconstructed as its
deviation from discrete hydrostatic equilibrium, P_{k+1} - P_k = -(rho_k g_k dz_k + rho_{k+1} g_{k+1} dz_{k+1}) / 2
(dz_k = height of cell k; the vertical grid is stretched, fine at the surface), so a hydrostatic state stays at rest
(well balanced); the matching gravity source is -rho_k g_k at cell centres and the
gravitational work uses the face mass fluxes. Boundaries: periodic in x and y; open top (open for outflows: velocities copied;
closed for inflows: v_z mirrored; ghost density in discrete HSE at the top cell's e); bottom: upflows (v_z > 0) enter with the specific internal
energy of the starting adiabat (fixed entropy, which sets the emergent flux / Teff), downflows leave freely; the
ghost density is extrapolated in discrete HSE and then rescaled so that the horizontal mean ghost pressure stays
at its initial value (pressure node; prevents mass drift). Default ("closed", more robust): the bottom is a solid
wall (zero mass and energy flux, mirrored velocities) and a heating layer of depth relax_depth relaxes the specific
internal energy towards the starting adiabat on relax_time; this layer supplies the energy that the surface
radiates (self-regulating: cold downflows arriving at the bottom are re-heated). Optional damping of the horizontally averaged vertical
velocity removes radial p-mode oscillations (radial_damping_time).
"""

from typing import Any, Dict

import numpy as np

NG = 2  # ghost cells per side in z
# relative density floor (apply_temperature_floor): no cell below this fraction of its layer's horizontal mean density
RHO_FLOOR_REL = 1.0e-2


def _vanleer(xp, a, b):
    return xp.where(a * b > 0.0, 2.0 * a * b / (a + b + 1.0e-300), 0.0)


def _hllc(xp, rL, uL, aL, bL, pL, EL, cL, rR, uR, aR, bR, pR, ER, cR):
    """HLLC flux for normal velocity u and tangential velocities a, b. Returns (F_rho, F_u, F_a, F_b, F_E)."""
    SL = xp.minimum(uL - cL, uR - cR)
    SR = xp.maximum(uL + cL, uR + cR)
    dL = rL * (SL - uL)
    dR = rR * (SR - uR)
    Ss = (pR - pL + uL * dL - uR * dR) / xp.where(xp.abs(dL - dR) > 1e-300, dL - dR, 1e-300)
    FL = (rL * uL, rL * uL * uL + pL, rL * uL * aL, rL * uL * bL, (EL + pL) * uL)
    FR = (rR * uR, rR * uR * uR + pR, rR * uR * aR, rR * uR * bR, (ER + pR) * uR)
    UL = (rL, rL * uL, rL * aL, rL * bL, EL)
    UR = (rR, rR * uR, rR * aR, rR * bR, ER)

    def star(r, u, a, b, p, E, S, d):
        f = d / (S - Ss)
        return (f, f * Ss, f * a, f * b, f * (E / r + (Ss - u) * (Ss + p / d)))

    UsL = star(rL, uL, aL, bL, pL, EL, SL, dL)
    UsR = star(rR, uR, aR, bR, pR, ER, SR, dR)
    out = []
    for n in range(5):
        fL_star = FL[n] + SL * (UsL[n] - UL[n])
        fR_star = FR[n] + SR * (UsR[n] - UR[n])
        out.append(xp.where(SL >= 0.0, FL[n], xp.where(Ss >= 0.0, fL_star, xp.where(SR > 0.0, fR_star, FR[n]))))
    return out


class Hydro3D:
    def __init__(self, xp, eos, nx, ny, nz, dx, dy, dz_cells, z_centers, R1, mass_g, e_bottom_in, P_bottom_ghost,
                 cfl=0.4, radial_damping_time=0.0, bottom="closed", e_relax=None, relax_depth=0.0, relax_time=0.0,
                 adiabat=None, scheme="muscl"):
        from sphera.constants import G_GRAV
        self.xp = xp
        self.eos = eos                       # EOSTable on the device
        self.nx, self.ny, self.nz = nx, ny, nz
        self.dx, self.dy = dx, dy
        self.cfl = cfl
        self.tau_damp = radial_damping_time
        dzc = np.asarray(dz_cells, dtype=np.float64)
        dzp = np.concatenate([np.full(NG, dzc[0]), dzc, np.full(NG, dzc[-1])])     # cell heights incl. ghosts
        zp = np.concatenate([z_centers[0] - dzc[0] * np.arange(NG, 0, -1), z_centers,
                             z_centers[-1] + dzc[-1] * np.arange(1, NG + 1)])
        self.dz_np = dzp
        self.dz = xp.asarray(dzp)[:, None, None]                                       # (N, 1, 1)
        self.hz = xp.asarray(0.5 * (dzp[1:] + dzp[:-1]))[:, None, None]                 # centre spacing, (N-1, 1, 1)
        self.g_np = G_GRAV * mass_g / (R1 + zp) ** 2         # (nz + 2 NG,) positive magnitudes
        self.g = xp.asarray(self.g_np)[:, None, None]
        self.e_in = xp.asarray(np.asarray(e_bottom_in, dtype=np.float64))   # (NG,) inflow e at the ghost levels (bottom first)
        self.P_bot = [float(v) for v in P_bottom_ghost]                        # (NG,) target mean P of the bottom ghosts
        if bottom not in ("closed", "open"):
            raise ValueError("bottom must be 'closed' or 'open'")
        self.bottom = bottom
        if scheme not in ("muscl", "weno5"):
            raise ValueError("scheme must be 'muscl' (MUSCL-Hancock + HLLC) or 'weno5' (WENO5-Z + HLLC-LM + SSP-RK3)")
        self.scheme = scheme
        # bottom heating/relaxation layer (closed bottom): e -> target with rate w(z) / relax_time, where the target
        # is e_relax(z) (default: the starting profile) or, with adiabat = (log10 rho grid, e grid), the specific
        # internal energy of the chosen adiabat at each cell's own density (fixed bottom entropy)
        self.relax_time = float(relax_time)
        self.ad_lr = self.ad_e = None
        if adiabat is not None:
            self.ad_lr = xp.asarray(np.asarray(adiabat[0], dtype=np.float64))
            self.ad_e = xp.asarray(np.asarray(adiabat[1], dtype=np.float64))
        if (e_relax is not None or adiabat is not None) and relax_time > 0.0 and relax_depth > 0.0:
            zb = float(z_centers[0] - 0.5 * dzc[0])
            w = np.clip(1.0 - (np.asarray(z_centers) - zb) / relax_depth, 0.0, 1.0) ** 2
            self.relax_w = xp.asarray(w)[:, None, None]
            self.e_relax = None if e_relax is None else xp.asarray(np.asarray(e_relax, dtype=np.float64))[:, None, None]
        else:
            self.relax_w = None
        self.e_floor = -eos.e_off + 1.0e9
        N = nz + 2 * NG
        self.rho = xp.zeros((N, nx, ny))
        self.mx = xp.zeros((N, nx, ny))
        self.my = xp.zeros((N, nx, ny))
        self.mz = xp.zeros((N, nx, ny))
        self.E = xp.zeros((N, nx, ny))
        self.floor_lr = self.floor_e = None                # temperature floor (set_temperature_floor)
        self.floor_mass_added = xp.zeros(())               # mass added by the density floor, summed over columns [g/cm^2]
        # GPU + closed bottom: fused kernels (gpu_hydro.py, gpu_hydro_weno.py); use_fused = False: the array code
        from .gpu_ops import is_cupy
        self.use_fused = is_cupy(xp) and bottom == "closed"
        self._fused = None

    # ------------------------------------------------------------------ state access
    @property
    def interior(self):
        return slice(NG, NG + self.nz)

    def set_state(self, rho, vx, vy, vz, e):
        """Set the interior state from primitive (nz, nx, ny) arrays."""
        s = self.interior
        self.rho[s] = rho
        self.mx[s] = rho * vx
        self.my[s] = rho * vy
        self.mz[s] = rho * vz
        self.E[s] = rho * (e + 0.5 * (vx * vx + vy * vy + vz * vz))

    def primitives(self):
        xp = self.xp
        rho = xp.maximum(self.rho, 1.0e-30)
        vx, vy, vz = self.mx / rho, self.my / rho, self.mz / rho
        e = xp.maximum(self.E / rho - 0.5 * (vx * vx + vy * vy + vz * vz), self.e_floor)
        T, P, g1 = self.eos.lookup(xp, rho, e)
        return rho, vx, vy, vz, e, P, T, g1

    # ------------------------------------------------------------------ boundaries (on primitives)
    def _hse_rho(self, A, B, e_g, r_guess, n_iter=6):
        """Solve P_tab(r, e_g) = A + B r for r (Newton, multiplicative damping): one discrete-HSE ghost layer."""
        xp = self.xp
        r = r_guess
        for _ in range(n_iter):
            _, P0, _ = self.eos.lookup(xp, r, e_g)
            _, P1, _ = self.eos.lookup(xp, r * 1.001, e_g)
            dPdr = (P1 - P0) / (0.001 * r)
            f = P0 - A - B * r
            dr = -f / xp.where(xp.abs(dPdr - B) > 1e-300, dPdr - B, 1e-300)
            r = r * xp.clip(1.0 + dr / r, 0.5, 2.0)
        return r

    def _fill_ghosts(self, rho, vx, vy, vz, e):
        xp = self.xp
        g = self.g_np
        dz = self.dz_np
        kt = NG + self.nz - 1
        top_in = vz[kt] < 0.0
        for m in range(1, NG + 1):                      # top: discrete HSE at the top cell's e; velocities copied
            k = kt + m                                  # for outflows, v_z mirrored (closed) for inflows
            A = self.eos.lookup(xp, rho[k - 1], e[k - 1])[1] - 0.5 * rho[k - 1] * g[k - 1] * dz[k - 1]
            rho[k] = self._hse_rho(A, -0.5 * g[k] * dz[k], e[kt], rho[k - 1] * 0.8)
            e[k] = e[kt]
            vx[k], vy[k] = vx[kt], vy[kt]
            vz[k] = xp.where(top_in, -vz[kt - m + 1], vz[kt])
        kb = NG
        if self.bottom == "closed":                      # solid wall: mirrored velocities, discrete-HSE density
            for m in range(1, NG + 1):
                k, km = kb - m, kb + m - 1
                A = self.eos.lookup(xp, rho[k + 1], e[k + 1])[1] + 0.5 * rho[k + 1] * g[k + 1] * dz[k + 1]
                rho[k] = self._hse_rho(A, 0.5 * g[k] * dz[k], e[km], rho[k + 1] * 1.1)
                e[k] = e[km]
                vx[k], vy[k], vz[k] = vx[km], vy[km], -vz[km]
            return rho, vx, vy, vz, e
        inflow = vz[kb] > 0.0
        for m in range(1, NG + 1):                      # bottom: inflow at fixed e (entropy), free outflow; discrete HSE
            k = kb - m
            e_g = xp.where(inflow, self.e_in[NG - m], e[kb])
            A = self.eos.lookup(xp, rho[k + 1], e[k + 1])[1] + 0.5 * rho[k + 1] * g[k + 1] * dz[k + 1]
            r_hse = self._hse_rho(A, 0.5 * g[k] * dz[k], e_g, rho[k + 1] * 1.1)
            # fix the horizontal mean pressure of the ghost layer at its initial hydrostatic value (keeps the mass
            # in the box from drifting); the horizontal pressure fluctuations of the HSE extrapolation are kept
            P_hse = self.eos.lookup(xp, r_hse, e_g)[1]
            P_want = P_hse * (self.P_bot[NG - m] / xp.mean(P_hse))
            rho[k] = self._hse_rho(P_want, 0.0, e_g, r_hse)
            e[k] = e_g
            vx[k] = xp.where(inflow, 0.0, vx[kb])
            vy[k] = xp.where(inflow, 0.0, vy[kb])
            vz[k] = vz[kb]
        return rho, vx, vy, vz, e

    # ------------------------------------------------------------------ time step
    def max_rate(self, prims):
        """max over interior cells of sum_i (|v_i| + c_s) / dx_i, as a 0-d backend array (no host sync)."""
        xp = self.xp
        rho, vx, vy, vz, e, P, T, g1 = prims
        s = self.interior
        c = xp.sqrt(g1[s] * P[s] / rho[s])
        rate = (xp.abs(vx[s]) + c) / self.dx + (xp.abs(vy[s]) + c) / self.dy + (xp.abs(vz[s]) + c) / self.dz[s]
        return xp.max(rate)

    def max_dt(self, prims):
        return float(self.cfl / self.max_rate(prims))

    # ------------------------------------------------------------------ one MUSCL-Hancock step
    def step(self, dt, Q_rad):
        """Advance the state by dt with radiative heating Q_rad (nz, nx, ny)."""
        if self.use_fused:
            if self._fused is None:
                if self.scheme == "weno5":
                    from .gpu_hydro_weno import FusedHydroWeno as Fused
                else:
                    from .gpu_hydro import FusedHydro as Fused
                self._fused = Fused(self)
            self._fused.step(dt, Q_rad)
        elif self.scheme == "weno5":
            from .hydro_weno import step_arrays
            step_arrays(self, dt, Q_rad)
        else:
            self._step_arrays(dt, Q_rad)
        self._damp_radial(dt)

    def _step_arrays(self, dt, Q_rad):
        xp = self.xp
        dx, dy, dz, hz = self.dx, self.dy, self.dz, self.hz
        g = self.g
        rho, vx, vy, vz, e, P, T, g1 = self.primitives()
        rho, vx, vy, vz, e = self._fill_ghosts(rho, vx, vy, vz, e)
        _, P, g1 = self.eos.lookup(xp, rho, e)
        c2 = g1 * P / rho
        W = [rho, vx, vy, vz, P, e]

        def slope_xy(a, axis):
            return _vanleer(xp, a - xp.roll(a, 1, axis=axis), xp.roll(a, -1, axis=axis) - a)

        def slope_z(a):  # change across cell k (non-uniform spacing)
            out = xp.zeros_like(a)
            d = (a[1:] - a[:-1]) / hz
            out[1:-1] = _vanleer(xp, d[:-1], d[1:]) * dz[1:-1]
            return out

        dWx = [slope_xy(a, 1) for a in W]
        dWy = [slope_xy(a, 2) for a in W]
        dWz = [slope_z(a) for a in W]
        # hydrostatic-deviation pressure slope in z
        rg = rho * g
        dev_b = xp.zeros_like(P)
        dev_f = xp.zeros_like(P)
        dev = ((P[1:] - P[:-1]) + 0.5 * (rg[1:] * dz[1:] + rg[:-1] * dz[:-1])) / hz   # (N-1): HSE deviation per cm
        dev_b[1:] = dev
        dev_f[:-1] = dev
        dPz = -rg * dz + _vanleer(xp, dev_b, dev_f) * dz
        dPz[0] = -rg[0] * dz[0]
        dPz[-1] = -rg[-1] * dz[-1]
        dWz[4] = dPz

        # half-step predictor (primitive form)
        r, ux, uy, uz, p, ee = W
        divv = dWx[1] / dx + dWy[2] / dy + dWz[3] / dz
        def adv(i):
            return ux * dWx[i] / dx + uy * dWy[i] / dy + uz * dWz[i] / dz
        h = 0.5 * dt
        r_h = r - h * (adv(0) + r * divv)
        ux_h = ux - h * (adv(1) + dWx[4] / (r * dx))
        uy_h = uy - h * (adv(2) + dWy[4] / (r * dy))
        uz_h = uz - h * (adv(3) + dWz[4] / (r * dz) + g)
        p_h = p - h * (adv(4) + r * c2 * divv)
        e_h = ee - h * (adv(5) + (p / r) * divv)
        Wh = [xp.maximum(r_h, 1e-30), ux_h, uy_h, uz_h, xp.maximum(p_h, 1e-30), e_h]
        c_cell = xp.sqrt(c2)

        def faces_xy(axis, dW):
            WL = [a + 0.5 * d for a, d in zip(Wh, dW)]
            WR = [xp.roll(a - 0.5 * d, -1, axis=axis) for a, d in zip(Wh, dW)]
            return WL, WR, c_cell, xp.roll(c_cell, -1, axis=axis)

        def flux_from(WL, WR, cL, cR, normal):
            idx = {1: (1, 2, 3), 2: (2, 1, 3), 3: (3, 1, 2)}[normal]
            rL, pL, eL = WL[0], WL[4], WL[5]
            rR, pR, eR = WR[0], WR[4], WR[5]
            uL, aL, bL = WL[idx[0]], WL[idx[1]], WL[idx[2]]
            uR, aR, bR = WR[idx[0]], WR[idx[1]], WR[idx[2]]
            EL = rL * (eL + 0.5 * (uL * uL + aL * aL + bL * bL))
            ER = rR * (eR + 0.5 * (uR * uR + aR * aR + bR * bR))
            Fr, Fu, Fa, Fb, FE = _hllc(xp, rL, uL, aL, bL, pL, EL, cL, rR, uR, aR, bR, pR, ER, cR)
            F = [None] * 5
            F[0], F[4] = Fr, FE
            F[idx[0]], F[idx[1]], F[idx[2]] = Fu, Fa, Fb   # momentum components in (x, y, z) order at 1..3
            return F

        WLx, WRx, cLx, cRx = faces_xy(1, dWx)
        Fx = flux_from(WLx, WRx, cLx, cRx, 1)            # flux at i+1/2
        WLy, WRy, cLy, cRy = faces_xy(2, dWy)
        Fy = flux_from(WLy, WRy, cLy, cRy, 2)
        WLz = [a[:-1] + 0.5 * d[:-1] for a, d in zip(Wh, dWz)]
        WRz = [a[1:] - 0.5 * d[1:] for a, d in zip(Wh, dWz)]
        Fz = flux_from(WLz, WRz, c_cell[:-1], c_cell[1:], 3)  # flux at k+1/2, k = 0..N-2
        if self.bottom == "closed":                      # wall face: no mass/energy flux, wall pressure only
            kf = NG - 1
            for n in (0, 1, 2, 4):
                Fz[n][kf] = 0.0
            Fz[3][kf] = WRz[4][kf]

        s = self.interior
        k0, k1 = NG, NG + self.nz
        U = [self.rho, self.mx, self.my, self.mz, self.E]
        for n in range(5):
            dFx = (Fx[n] - xp.roll(Fx[n], 1, axis=1)) / dx
            dFy = (Fy[n] - xp.roll(Fy[n], 1, axis=2)) / dy
            dFz = (Fz[n][k0:k1] - Fz[n][k0 - 1:k1 - 1]) / dz[s]
            U[n][s] = U[n][s] - dt * (dFx[s] + dFy[s] + dFz)
        self.mz[s] = self.mz[s] - dt * Wh[0][s] * g[s]
        self.E[s] = self.E[s] - dt * g[s] * 0.5 * (Fz[0][k0:k1] + Fz[0][k0 - 1:k1 - 1]) + dt * Q_rad
        self.rho[s] = xp.maximum(self.rho[s], 1e-30)

    def _damp_radial(self, dt):
        xp = self.xp
        s = self.interior
        if self.tau_damp and self.tau_damp > 0.0:      # damp radial (horizontally averaged) vertical motions
            rr = self.rho[s]
            vmean = xp.sum(self.mz[s], axis=(1, 2), keepdims=True) / xp.sum(rr, axis=(1, 2), keepdims=True)
            dmz = -min(dt / self.tau_damp, 1.0) * rr * vmean
            ke_old = 0.5 * self.mz[s] ** 2 / rr
            self.mz[s] = self.mz[s] + dmz
            self.E[s] = self.E[s] + (0.5 * self.mz[s] ** 2 / rr - ke_old)   # leave internal energy unchanged

    def set_temperature_floor(self, lrho_grid, e_min_grid):
        """Floor on the specific internal energy, e >= e_min(rho) (from the EOS table at the floor temperature)."""
        self.floor_lr = self.xp.asarray(np.asarray(lrho_grid, dtype=np.float64))
        self.floor_e = self.xp.asarray(np.asarray(e_min_grid, dtype=np.float64))

    def apply_temperature_floor(self):
        """Raise e to the floor where it is below; returns the energy added per unit horizontal area summed over the
        columns [erg/cm^2] as a 0-d backend array (multiply by dx dy for erg)."""
        xp = self.xp
        if self.floor_lr is None:
            return xp.zeros(())
        s = self.interior
        rho = self.rho[s]
        m2 = self.mx[s] ** 2 + self.my[s] ** 2 + self.mz[s] ** 2
        e = (self.E[s] - 0.5 * m2 / rho) / rho
        # relative density floor: rho >= RHO_FLOOR_REL x the layer's mean. A strong downflow in the thin upper layers
        # (log tau < -6) can drain a cell to near vacuum (1e-5 of the layer mean; the top is closed for inflows), which
        # then heats beyond the tables and makes its neighbours run away (128^3 Sun at 1756 s). Mass is added at rest:
        # momentum and specific internal energy are kept, so the cell's speed drops by rho_old / rho_new.
        rho_min = RHO_FLOOR_REL * xp.mean(rho, axis=(1, 2), keepdims=True)
        low = rho < rho_min
        rho_new = xp.where(low, rho_min, rho)
        self.floor_mass_added = self.floor_mass_added + xp.sum((rho_new - rho) * self.dz[s])
        self.rho[s] = rho_new
        self.E[s] = xp.where(low, 0.5 * m2 / rho_new + rho_new * e, self.E[s])
        rho = rho_new
        de = xp.maximum(xp.interp(xp.log10(rho), self.floor_lr, self.floor_e) - e, 0.0)
        self.E[s] = self.E[s] + rho * de
        return xp.sum(rho * de * self.dz[s])

    def relax_bottom(self, dt):
        """Bottom heating layer: relax the specific internal energy towards the starting adiabat (closed bottom)."""
        if self.relax_w is None:
            return
        xp = self.xp
        s = self.interior
        rho = self.rho[s]
        ke = 0.5 * (self.mx[s] ** 2 + self.my[s] ** 2 + self.mz[s] ** 2) / rho
        e = self.E[s] / rho - ke / rho
        f = xp.minimum(self.relax_w * (dt / self.relax_time), 1.0)
        if self.ad_lr is not None:                      # fixed bottom entropy: e on the adiabat at this density
            target = xp.interp(xp.log10(rho), self.ad_lr, self.ad_e)
        else:
            target = self.e_relax
        self.E[s] = self.E[s] + rho * f * (target - e)

    # ------------------------------------------------------------------ diagnostics
    def interior_primitives(self):
        prims = self.primitives()
        s = self.interior
        return [a[s] for a in prims]
