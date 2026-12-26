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

import math
from typing import Any, Dict

import numpy as np

NG = 2  # ghost cells per side in z
OPEN_INFLOW_DAMP = 0.9   # open bottom: inflow mass flux into the ghost layer x this (CO5BOLD-like damping)
FACE_FLOOR = 0.1   # reconstructed face density / pressure >= this x the cell's (half-step) value: the hydrostatic
                   # face pressure P - rho g dz / 2 is <= 0 where a cell is >= 2 local pressure scale heights thick
# relative density floor (apply_temperature_floor): no cell below this fraction of its layer's horizontal mean density
RHO_FLOOR_REL = 1.0e-2
THICK_CELL = 0.95             # top ghosts: additive hydrostatic rule up to rho g dz / 2 = this x P (also gpu_hydro, cpu_numba)


def wall_pressure(xp, p, r, u, c):
    """Pressure on a closed bottom wall below a cell with face state (p, r, u = v_z, c): the reflective Riemann
    pressure, p - r c u (acoustic: higher when the gas moves into the wall, lower when away) plus r u^2 for an
    impact (u < 0); = p at rest (hydrostatic equilibrium kept); >= FACE_FLOOR x p."""
    ps = p - r * c * u + xp.where(u < 0.0, r * u * u, 0.0)
    return xp.maximum(ps, FACE_FLOOR * p)


def face_sound_speed(xp, g1, p_f, r_f, pr_cell):
    """Sound speed for the HLLC wave-speed estimates of a face state (p_f, r_f) reconstructed from a cell with
    adiabatic exponent g1 and P / rho = pr_cell (the same time level as the face states: the half-step values for
    MUSCL-Hancock): sqrt(g1 max(p_f / r_f, pr_cell)), i.e. the face state's sound speed, never below the cell's (with
    the cell value alone, a face pressure above / density below the cell's could put S* outside (S_L, S_R))."""
    return xp.sqrt(g1 * xp.maximum(p_f / xp.maximum(r_f, 1e-300), pr_cell))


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
        dS = S - Ss
        f = d / xp.where(xp.abs(dS) > 1e-300, dS, 1e-300)      # (used only where S and S* differ)
        return (f, f * Ss, f * a, f * b, f * (E / r + (Ss - u) * (Ss + p / d)))

    UsL = star(rL, uL, aL, bL, pL, EL, SL, dL)
    UsR = star(rR, uR, aR, bR, pR, ER, SR, dR)
    out = []
    for n in range(5):
        fL_star = FL[n] + SL * (UsL[n] - UL[n])
        fR_star = FR[n] + SR * (UsR[n] - UR[n])
        out.append(xp.where(SL >= 0.0, FL[n], xp.where(Ss >= 0.0, fL_star, xp.where(SR > 0.0, fR_star, FR[n]))))
    return out


def open_flux_scale(xp, m):
    """Per-column factor of the open bottom's continued mass flux m: inflows (m > 0) and outflows (m < 0) scaled
    separately to the smaller of their totals, so the net flux is zero, no column changes direction and no flux is
    amplified (0 where only one direction exists). Backend scalars, no host synchronisation. (Scaling both to the
    mean of the totals, 2026-12-21 morning, amplified the inflows by mean / inflow total when the inflows were
    weak: after a re-centring upwards the new bottom layers are at rest while the downflows still arrive, and the
    few inflow columns got a huge ghost mass flux that shocked the bottom cell beyond the tables - Arcturus 64^3
    at 12.8 d.)"""
    mp = xp.sum(xp.maximum(m, 0.0))
    mn = -xp.sum(xp.minimum(m, 0.0))
    ok = (mp > 0.0) & (mn > 0.0)
    mt = xp.minimum(mp, mn)
    a = xp.where(ok, mt / xp.where(mp > 0.0, mp, 1.0), 0.0)
    b = xp.where(ok, mt / xp.where(mn > 0.0, mn, 1.0), 0.0)
    return xp.where(m > 0.0, a, b)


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
        # (closed bottom only: an open bottom brings the energy in with the inflows on the adiabat)
        if bottom == "closed" and (e_relax is not None or adiabat is not None) and relax_time > 0.0 and relax_depth > 0.0:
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
        # GPU: fused kernels (gpu_hydro.py, gpu_hydro_weno.py; open bottom: open_bottom_ghosts on their buffers);
        # use_fused = False: the array code
        from .gpu_ops import is_cupy
        self.use_fused = is_cupy(xp)
        self._fused = None
        # CPU: multi-core Numba kernels (cpu_numba.py); without Numba the (single-core) NumPy array code
        from .cpu_numba import available
        self.use_cpu_kernels = (not is_cupy(xp)) and available()
        self._cpu = None

    def weno_z_coef(self, host: bool = False):
        """(CP, DP, CM, DM): grid-specific WENO5 coefficients in z (hydro_weno.weno_z_coefficients), backend arrays
        (host=True: NumPy), computed once."""
        if getattr(self, "_wz_np", None) is None:
            from .hydro_weno import weno_z_coefficients
            self._wz_np = tuple(np.ascontiguousarray(c) for c in weno_z_coefficients(self.dz_np))
            self._wz = tuple(self.xp.asarray(c) for c in self._wz_np)
        return self._wz_np if host else self._wz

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

    def primitives(self, reuse=False):
        """(rho, vx, vy, vz, e, P, T, Gamma_1) of every cell incl. ghosts. reuse = True (CPU kernels only): arrays
        kept between calls, overwritten by the next reuse call (the main loop)."""
        if self.use_cpu_kernels:
            from .cpu_numba import hydro_primitives
            return hydro_primitives(self, reuse)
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
            Pm = self.eos.lookup(xp, rho[k - 1], e[k - 1])[1]
            hm = 0.5 * rho[k - 1] * g[k - 1] * dz[k - 1]
            # discrete HSE, additive, as in the interior; it has a positive root as long as h < P (cells below two local
            # pressure scale heights). Beyond THICK_CELL x P (cool pockets at a coarse top) the isothermal exponential.
            # (Until 2026-12-25 from P / 2 on: a red dwarf's top cells, 1.4 scale heights thick, were then not at rest
            # in hydrostatic equilibrium but fell at 0.1-0.2 km/s)
            thick = hm > THICK_CELL * Pm
            A = xp.where(thick, Pm * xp.exp(-(hm / Pm) * (1.0 + dz[k] / dz[k - 1])), Pm - hm)
            rho[k] = self._hse_rho(A, xp.where(thick, 0.0, -0.5 * g[k] * dz[k]), e[kt], rho[k - 1] * 0.8)
            e[k] = e[kt]
            vx[k], vy[k] = vx[kt], vy[kt]
            vz[k] = xp.where(top_in, -vz[kt - m + 1], vz[kt])
        kb = NG
        if self.bottom == "closed":
            # solid wall: mirrored velocities, discrete HSE on the bottom cell's own adiabat. (Until 2026-12-25 with the
            # mirrored cell's e: the reconstruction then saw a kink of the entropy at the wall, and the layers next to it
            # heated or cooled by several times a red dwarf's convective entropy contrast)
            _, p_o, g1b = self.eos.lookup(xp, rho[kb], e[kb])
            for m in range(1, NG + 1):
                k, km = kb - m, kb + m - 1
                A = p_o + 0.5 * rho[k + 1] * g[k + 1] * dz[k + 1]
                rho[k], e[k], p_o = self._isentropic_hse(A, 0.5 * g[k] * dz[k], rho[k + 1], e[k + 1], p_o, g1b)
                vx[k], vy[k], vz[k] = vx[km], vy[km], -vz[km]
            return rho, vx, vy, vz, e
        self.open_bottom_ghosts(rho, vx, vy, vz, e)
        return rho, vx, vy, vz, e

    def open_bottom_ghosts(self, rho, vx, vy, vz, e):
        """Open bottom (bottom = "open"; MURaM / CO5BOLD-type), in place on the full (N, nx, ny) primitive arrays
        (also the GPU fused kernels' and the Numba kernels' buffers, so every path uses this one code):

        * total pressure held: the ghost gas pressure is P_bot - rho v_z^2 of the bottom cell (P_bot: the starting
          model's hydrostatic ghost pressure, i.e. the column mass), uniform total pressure across the layer: a
          column whose flow speeds up gets a lower ghost pressure, which brakes it (no runaway), and the mean
          momentum flux <rho v_z^2> is accounted for (the former fixed mean gas pressure pushed mass in);
        * inflows (v_z > 0 in the bottom cell) on the inflow adiabat at that pressure: P(rho, e_ad(rho)) = P_want
          solved for rho by Newton's method in log rho (_adiabat_rho; before 2026-12-21 two fixed-point passes
          rho <- HSE(P_want, e), e <- e_ad(rho), which contract only by Gamma - 1 ~ 2/3 per pass and left the
          inflow off the adiabat, the more so after a re-centring changed P_bot), at rest horizontally; outflows on
          their own adiabat: the bottom cell's gas compressed at constant entropy (_isentropic_rho: de = P / rho^2 drho)
          to the ghost pressure, with its v_x, v_y. (Until 2026-12-24 the ghosts of outflows kept the bottom cell's e:
          gas of much lower entropy than the outflow. The reconstructed energy at the bottom face was then too low,
          the outflows took too little energy out of the box, and the bottom layer overheated: ~100 times the star's
          flux in a red dwarf (3000 K, log g 5.5), whose slow, dense convection needs only tiny enthalpy differences.);
        * mass flux continued, not velocity: m = (rho v_z) of the bottom cell (x OPEN_INFLOW_DAMP for inflows); the
          inflows and the outflows are then scaled separately to the mean of their totals, so the net mass flux
          through the bottom is zero and every column keeps its direction (subtracting the layer mean, as before
          2026-12-21, shifted all columns up by the damped inflow surplus and turned weak outflows into ghost
          inflows carrying the outflows' e and v_x, v_y). The totals are scaled to the smaller of the two (never
          amplified); with a balanced bottom layer both continue at OPEN_INFLOW_DAMP (0.9).
        """
        xp = self.xp
        kb = NG
        rb, vb, eb = rho[kb], vz[kb], e[kb]
        inflow = vb > 0.0
        _, pb, g1b = self.eos.lookup(xp, rb, eb)
        r_o, e_o, p_o = rb, eb, pb                      # outflow state one level up (the adiabat is followed down)
        mflux = rb * vb * xp.where(inflow, OPEN_INFLOW_DAMP, 1.0)
        mg = mflux * open_flux_scale(xp, mflux)
        for m in range(1, NG + 1):
            k = kb - m
            Pb = self.P_bot[NG - m]
            # total pressure P + rho_g v_g^2 = P_bot with the ghost's own ram pressure mg^2 / rho_g (2 passes; the
            # bottom cell's rho v^2, used until 2026-12-21, overstated it by ~1 - 0.9^2 of rho v^2 for the damped
            # inflows and after the flux scaling)
            r_g = rb
            for _ in range(2):
                P_want = xp.maximum(Pb - mg * mg / r_g, 0.5 * Pb)
                r_out, e_out = self._isentropic_rho(P_want, r_o, e_o, p_o, g1b)
                if self.ad_lr is not None:
                    r_in, e_inf = self._adiabat_rho(P_want, r_g)
                else:
                    e_inf = self.e_in[NG - m]
                    r_in = self._hse_rho(P_want, 0.0, e_inf, r_g)
                r_g = xp.where(inflow, r_in, r_out)
            rho[k] = r_g
            e[k] = xp.where(inflow, e_inf, e_out)
            r_o, e_o, p_o = r_out, e_out, P_want
            vz[k] = mg / r_g
            vx[k] = xp.where(inflow, 0.0, vx[kb])
            vy[k] = xp.where(inflow, 0.0, vy[kb])

    ISENTROPIC_ITER = 8

    def _isentropic_rho(self, P_want, r0, e0, p0, g1):
        """(rho, e) at the pressure P_want of gas (r0, e0, p0) compressed at constant entropy: de = P / rho^2 drho
        integrated by the trapezoidal rule in ln rho, rho <- rho (P_want / P)^(1 / Gamma_1) until P(rho, e) = P_want.
        Same operations as the GPU / Numba kernels (isentropic_rho)."""
        xp = self.xp
        q = 1.0 / xp.clip(g1, 1.05, 2.0)
        a = p0 / r0
        r = r0 * (P_want / p0) ** q
        for _ in range(self.ISENTROPIC_ITER):
            e = e0 + 0.5 * (a + P_want / r) * xp.log(r / r0)
            r = r * (P_want / self.eos.lookup(xp, r, e)[1]) ** q
        return r, e0 + 0.5 * (a + P_want / r) * xp.log(r / r0)

    def _isentropic_hse(self, A, B, r0, e0, p0, g1):
        """(rho, e, P) with P = A + B rho (discrete hydrostatic equilibrium with the layer above) of gas (r0, e0, p0)
        compressed at constant entropy, as _isentropic_rho. Same operations as the GPU / Numba kernels
        (isentropic_hse)."""
        xp = self.xp
        gm = xp.clip(g1, 1.05, 2.0)
        a = p0 / r0
        r = r0 * (A / p0) ** (1.0 / gm)
        for _ in range(self.ISENTROPIC_ITER):
            Pw = A + B * r
            e = e0 + 0.5 * (a + Pw / r) * xp.log(r / r0)
            r = r * (Pw / self.eos.lookup(xp, r, e)[1]) ** (1.0 / xp.maximum(gm - B * r / Pw, 0.5))
        Pw = A + B * r
        return r, e0 + 0.5 * (a + Pw / r) * xp.log(r / r0), Pw

    ADIABAT_NEWTON_ITER = 6
    ADIABAT_DLR = 1.0e-3            # step of the numerical derivative d ln P / d log10 rho along the adiabat

    def _adiabat_rho(self, P_want, r0):
        """(rho, e) on the inflow adiabat with P(rho, e_ad(rho)) = P_want: Newton's method in log10 rho from r0
        (derivative by a forward difference; steps limited to 0.3 dex), log10 rho kept within the adiabat's
        tabulated range (beyond it e is clamped, so the state would not be on the adiabat; until 2026-12-21 a
        P_want outside the table moved it 0.3 dex per iteration). Same operations as the GPU / Numba kernels
        (adiabat_rho)."""
        xp = self.xp
        a_lo, a_hi = float(self.ad_lr[0]), float(self.ad_lr[-1])
        lr = xp.clip(xp.log10(r0) + 0.0 * P_want, a_lo, a_hi)
        lPw = xp.log(P_want)
        h = self.ADIABAT_DLR
        for _ in range(self.ADIABAT_NEWTON_ITER):
            e0 = xp.interp(lr, self.ad_lr, self.ad_e)
            e1 = xp.interp(lr + h, self.ad_lr, self.ad_e)
            P0 = self.eos.lookup(xp, 10.0 ** lr, e0)[1]
            P1 = self.eos.lookup(xp, 10.0 ** (lr + h), e1)[1]
            d = (xp.log(P1) - xp.log(P0)) / h
            d = xp.where(d > 0.1, d, 2.3)
            lr = xp.clip(lr + xp.clip(-(xp.log(P0) - lPw) / d, -0.3, 0.3), a_lo, a_hi)
        return 10.0 ** lr, xp.interp(lr, self.ad_lr, self.ad_e)

    # ------------------------------------------------------------------ time step
    def max_rate(self, prims):
        """max over interior cells of sum_i (|v_i| + c_s) / dx_i, as a 0-d backend array (no host sync)."""
        if self.use_cpu_kernels:
            from .cpu_numba import hydro_max_rate
            r = hydro_max_rate(self, prims)
            if r is not None:
                return r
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
        elif self.use_cpu_kernels:
            if self._cpu is None:
                from .cpu_numba import CpuHydro
                self._cpu = CpuHydro(self)
            self._cpu.step(dt, Q_rad)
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

        pr_cell = Wh[4] / Wh[0]

        def faces_xy(axis, dW):
            WL = [a + 0.5 * d for a, d in zip(Wh, dW)]
            WR = [a - 0.5 * d for a, d in zip(Wh, dW)]
            for Wf in (WL, WR):                          # face positivity (FACE_FLOOR x the cell)
                Wf[0] = xp.maximum(Wf[0], FACE_FLOOR * Wh[0])
                Wf[4] = xp.maximum(Wf[4], FACE_FLOOR * Wh[4])
            cL = face_sound_speed(xp, g1, WL[4], WL[0], pr_cell)
            cR = face_sound_speed(xp, g1, WR[4], WR[0], pr_cell)
            WR = [xp.roll(a, -1, axis=axis) for a in WR]
            return WL, WR, cL, xp.roll(cR, -1, axis=axis)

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
        for (Wf, sl) in ((WLz, slice(None, -1)), (WRz, slice(1, None))):   # face positivity (FACE_FLOOR x the cell)
            Wf[0] = xp.maximum(Wf[0], FACE_FLOOR * Wh[0][sl])
            Wf[4] = xp.maximum(Wf[4], FACE_FLOOR * Wh[4][sl])
        Fz = flux_from(WLz, WRz, face_sound_speed(xp, g1[:-1], WLz[4], WLz[0], pr_cell[:-1]),
                       face_sound_speed(xp, g1[1:], WRz[4], WRz[0], pr_cell[1:]), 3)  # flux at k+1/2, k = 0..N-2
        if self.bottom == "closed":                      # wall face: no mass/energy flux, wall pressure only
            kf = NG - 1
            for n in (0, 1, 2, 4):
                Fz[n][kf] = 0.0
            Fz[3][kf] = wall_pressure(xp, WRz[4][kf], WRz[0][kf], WRz[3][kf],
                                      face_sound_speed(xp, g1[kf + 1], WRz[4][kf], WRz[0][kf], pr_cell[kf + 1]))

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
        if self.tau_damp and self.tau_damp > 0.0 and self.use_cpu_kernels:
            from .cpu_numba import hydro_damp_radial
            hydro_damp_radial(self, dt)
        elif self.tau_damp and self.tau_damp > 0.0:      # damp radial (horizontally averaged) vertical motions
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
        """Raise e to the floor where it is below, and rho to the density floor; returns the energy added by both per unit
        horizontal area summed over the columns [erg/cm^2] as a 0-d backend array (multiply by dx dy for erg)."""
        xp = self.xp
        if self.floor_lr is None:
            return xp.zeros(())
        if self.use_cpu_kernels:
            from .cpu_numba import hydro_temperature_floor
            return hydro_temperature_floor(self)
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
        E_new = xp.where(low, 0.5 * m2 / rho_new + rho_new * e, self.E[s])
        dE_rho = xp.sum((E_new - self.E[s]) * self.dz[s])           # energy of the added mass (not counted until 2026-12-25)
        self.E[s] = E_new
        rho = rho_new
        de = xp.maximum(xp.interp(xp.log10(rho), self.floor_lr, self.floor_e) - e, 0.0)
        self.E[s] = self.E[s] + rho * de
        return xp.sum(rho * de * self.dz[s]) + dE_rho

    def relax_bottom(self, dt):
        """Bottom heating layer: relax the specific internal energy towards the starting adiabat (closed bottom)."""
        if self.relax_w is None:
            return
        if self.use_cpu_kernels:
            from .cpu_numba import hydro_relax_bottom
            hydro_relax_bottom(self, dt)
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

    def recenter(self, delta, z_centers, g_top):
        """Shift the whole structure down by delta [cm] (delta > 0: the photosphere is at z = +delta and moves to 0):
        the new state at z is the old one at z + delta, interpolated in every column (ln rho, ln T, velocities; e
        then from the EOS table at the new rho and T: interpolating e itself across the hydrogen ionisation zone,
        where T(e) is far from linear, overshot T by up to ~1700 K; the grid is stretched). Above the old top:
        isothermal hydrostatic continuation of each column (its top T, rho falling with the column's pressure scale
        height, v_z = 0); below the old bottom: horizontally uniform layers at rest on the inflow adiabat in discrete
        hydrostatic equilibrium (_adiabatic_layers_below); the open bottom's P_bot then comes from the same integration.
        Material shifted out of the box is removed, so the mass changes (that is the purpose: the box mass sets where the
        photosphere ends up). The ghost cells follow from the interior at the next step."""
        xp = self.xp
        s = self.interior
        nz = self.nz
        z = np.asarray(z_centers, dtype=np.float64)
        zt = z + float(delta)
        j = np.clip(np.searchsorted(z, zt) - 1, 0, nz - 2)
        w = np.clip((zt - z[j]) / (z[j + 1] - z[j]), 0.0, 1.0)
        above = zt > z[-1]
        below = zt < z[0]
        rho, vx, vy, vz, e, P, T = (a[s] for a in self.primitives()[:7])
        if self.bottom == "open":       # the held ghost pressures relative to the old interior's extrapolation
            lp_old = self._bottom_lnP(P, rho, vz)
            off = self._P_bot_offsets(lp_old, z)
            fit_old = self._lnP_fit(lp_old, z)
            P_bot_old = [float(p) for p in self.P_bot]
        lr = xp.log(rho)
        lT = xp.log(T)
        jd = xp.asarray(j)
        wd = xp.asarray(w)[:, None, None]

        def lerp(a):
            return (1.0 - wd) * a[jd] + wd * a[jd + 1]

        lr_n, lT_n, vx_n, vy_n, vz_n = lerp(lr), lerp(lT), lerp(vx), lerp(vy), lerp(vz)
        if above.any():
            ka = np.nonzero(above)[0]
            H = P[-1] / (rho[-1] * float(g_top))                        # (nx, ny) pressure scale height of the top
            dza = xp.asarray(zt[ka] - z[-1])[:, None, None]
            lr_n[ka] = lr[-1][None] - dza / H[None]
            # floored at RHO_FLOOR_REL x the layer mean continued with the mean scale height: a cold pocket (small H)
            # fell off without limit (underflow), and the density floor runs only in the next step (until 2026-12-21)
            lr_mean = math.log(float(xp.mean(rho[-1])))
            H_mean = float(xp.mean(P[-1])) / (float(xp.mean(rho[-1])) * float(g_top))
            lr_fl = math.log(RHO_FLOOR_REL) + lr_mean - xp.asarray(zt[ka] - z[-1])[:, None, None] / H_mean
            lr_n[ka] = xp.maximum(lr_n[ka], lr_fl)
            lT_n[ka] = lT[-1][None]
            vz_n[ka] = 0.0
        e_n = self._e_of_T(xp.exp(lr_n), xp.exp(lT_n))
        if below.any():
            # new layers below the old bottom: horizontally uniform and at rest, on the inflow adiabat, integrated
            # downwards with the hydrodynamics' own hydrostatic rule from the lowest old layer; P_bot below continues
            # the same integration. (2026-12-21 to 2026-12-25: rho = -dP/dz / g of the old bottom layers' quadratic
            # ln <P + rho v_z^2>(z) continued down, e from (rho, P): small errors of the slope became large ones of
            # the entropy, more than a red dwarf's whole entropy jump. Still used without an adiabat. Before 2026-12-21
            # each column continued the bottom layer's own density with the inflow adiabat's e: overpressure spikes in
            # dense downflow columns.)
            kb = np.nonzero(below)[0]
            if self.ad_lr is not None:
                rk, ek, P_ghost = self._adiabatic_layers_below(len(kb), xp.exp(lr_n[len(kb)]), e_n[len(kb)], vz_n[len(kb)])
                # the held pressures relative to the same integration below the old bottom layer
                P_ghost_old = self._adiabatic_layers_below(0, rho[0], e[0], vz[0])[2]
            else:
                fit_b = fit_old if self.bottom == "open" else self._lnP_fit(self._bottom_lnP(P, rho, vz), z)
                zr = zt[kb] - z[0]
                Pk = np.exp(np.polyval(fit_b, zr))
                # d ln P / dz at least half as steep as at the old bottom cell (H_p grows with depth, so it flattens
                # downwards, but slowly): a noisy fit whose slope flipped over a large shift gave rho -> 0 with the
                # former bound -1e-12 / cm (H_p = 1e12 cm); if even the bottom slope is not negative, the bottom
                # layer's mean scale height
                s0 = float(np.polyval(np.polyder(fit_b), 0.0))
                if not s0 < 0.0:
                    s0 = -float(xp.mean(rho[0])) * float(self.g_np[NG]) / float(xp.mean(P[0]))
                dlnP = np.minimum(np.polyval(np.polyder(fit_b), zr), 0.5 * s0)
                rk = xp.asarray(-Pk * dlnP / self.g_np[NG + kb])
                ek = self._e_of_P(rk, xp.asarray(Pk))
            lr_n[kb] = xp.log(rk)[:, None, None] + 0.0 * lr_n[kb]
            e_n[kb] = ek[:, None, None] + 0.0 * e_n[kb]
            vx_n[kb] = 0.0
            vy_n[kb] = 0.0
            vz_n[kb] = 0.0
        del rho, vx, vy, vz, e, P, T, lr, lT
        r = xp.exp(lr_n)
        self.rho[s] = r
        self.mx[s] = r * vx_n
        self.my[s] = r * vy_n
        self.mz[s] = r * vz_n
        self.E[s] = r * (e_n + 0.5 * (vx_n * vx_n + vy_n * vy_n + vz_n * vz_n))
        if self.bottom == "open":
            # the held pressures follow the new column: each ghost level gets the new interior's extrapolated total
            # pressure at its own height times its old offset from the old interior's extrapolation. (One common
            # factor, the bottom cell's pressure ratio, was too small for the ghosts below it: H_p shrinks upward,
            # so after a downward shift of 94 km the box lost another 0.36% of its mass while it settled.)
            if below.any() and self.ad_lr is not None:      # upward shift: the new layers' integration continued
                self.set_P_bot([p * float(b) / q for p, b, q in zip(P_ghost, P_bot_old, P_ghost_old)])
            elif below.any():        # ... without an adiabat: the old structure's fit at the ghosts' old heights
                self.set_P_bot([math.exp(float(np.polyval(fit_old, zg + float(delta) - z[0])) + o)
                                for o, zg in zip(off, self._z_ghost(z))])
            else:                    # downward shift: the new (real) bottom layers' fit
                nf = min(self.BOT_FIT_LAYERS, nz)
                P_new = xp.stack([self.eos.lookup(xp, r[k], e_n[k])[1] for k in range(nf)])
                self.set_P_bot(self._P_bot_from_offsets(self._bottom_lnP(P_new, r[:nf], vz_n[:nf]), z, off))

    def _adiabatic_layers_below(self, n: int, r1, e1, vz1):
        """(rho, e) of the n lowest layers of the grid (backend arrays, bottom first) and the pressures of the ghost
        layers below them (list as P_bot, lowest first): on the inflow adiabat, with P_k - P_k+1 = g (rho_k dz_k +
        rho_k+1 dz_k+1) / 2 as the hydrodynamics balances them, from layer n (r1, e1, vz1; its horizontal mean P + rho
        v_z^2 and rho) downwards."""
        xp = self.xp
        g, dz = self.g_np, self.dz_np
        k = NG + n
        Pu = xp.mean(self.eos.lookup(xp, r1, e1)[1] + r1 * vz1 * vz1).reshape(1)
        ru = xp.mean(r1).reshape(1)
        rs, es, Ps = [], [], []
        while k > 0:
            A = Pu + 0.5 * ru * float(g[k] * dz[k])
            k -= 1
            r = ru
            for _ in range(8):                               # rho dz / (2 H_p) << 1: converges fast
                Pw = A + 0.5 * r * float(g[k] * dz[k])
                r, e = self._adiabat_rho(Pw, r)
            Pu, ru = A + 0.5 * r * float(g[k] * dz[k]), r
            rs.insert(0, r); es.insert(0, e); Ps.insert(0, float(Pu[0]))
        return (xp.concatenate(rs[NG:]), xp.concatenate(es[NG:]), Ps[:NG]) if n else (None, None, Ps)

    def set_adiabat(self, lrho, e):
        """New inflow adiabat e(log10 rho) (also in the GPU / Numba kernels' arguments) and the inflow e with it."""
        xp = self.xp
        self.ad_lr = xp.asarray(np.asarray(lrho, dtype=np.float64))
        self.ad_e = xp.asarray(np.asarray(e, dtype=np.float64))
        for fh in (self._fused, self._cpu):
            if fh is not None and hasattr(fh, "ob_args"):          # (P_bot, e_in, log10 rho, e, number of points)
                a = fh.ob_args
                fh.ob_args = (a[0], a[1], xp.ascontiguousarray(self.ad_lr), xp.ascontiguousarray(self.ad_e),
                              type(a[4])(int(self.ad_lr.size)))
        self.set_P_bot(self.P_bot)

    def shift_entropy(self, ds, adiabat, z_centers, ramp):
        """Change the specific entropy of the gas below the surface by ds [erg/g/K] x w(z), w = 0 at z >= 0 rising
        linearly to 1 at z = -ramp [cm] and below, and set the inflow adiabat = (log10 rho grid, e grid) that goes with
        it (Teff matching, teff_match.py). Every parcel keeps its gas pressure and velocity: dh = T ds. The new density
        changes the thickness of every layer (dP = -rho g dz with the pressures kept), so the layers are moved to
        hydrostatic equilibrium with the surface held in place, and interpolated back to the grid (ln rho, ln T,
        velocities, as recenter). The open bottom's P_bot follows as at a re-centring; the box mass changes."""
        xp = self.xp
        s = self.interior
        z = np.asarray(z_centers, dtype=np.float64)
        w = np.clip(-z / float(ramp), 0.0, 1.0)
        n = int(np.count_nonzero(w > 0.0))                          # the lowest n layers change
        if n > 0:
            rho, vx, vy, vz, e, P, T = (a[s][:n + 1] for a in self.primitives()[:7])
            if self.bottom == "open":
                lp_old = self._bottom_lnP(P, rho, vz)
                off = self._P_bot_offsets(lp_old, z)
            Tds = (float(ds) * xp.asarray(w[:n + 1]))[:, None, None] * T
            T1 = T
            for _ in range(2):                                      # T ds with the mean T of the change
                h1 = e + P / rho + 0.5 * Tds * (1.0 + T1 / T)
                lo, hi = xp.log(rho) - 0.7, xp.log(rho) + 0.7       # P(rho, h1 - P / rho) = P: rises with rho
                for _ in range(45):
                    mid = 0.5 * (lo + hi)
                    r = xp.exp(mid)
                    low = self.eos.lookup(xp, r, h1 - P / r)[1] < P
                    lo = xp.where(low, mid, lo)
                    hi = xp.where(low, hi, mid)
                r1 = xp.exp(0.5 * (lo + hi))
                T1 = self.eos.lookup(xp, r1, h1 - P / r1)[0]
            q = np.array([float(v) for v in xp.mean(rho, axis=(1, 2)) / xp.mean(r1, axis=(1, 2))])
            q[n] = 1.0                                              # layer n (w = 0) stays where it is
            zn = z[:n + 1].copy()                                   # new heights of the layers
            for k in range(n - 1, -1, -1):
                zn[k] = zn[k + 1] - (z[k + 1] - z[k]) * 0.5 * (q[k] + q[k + 1])
            j = np.clip(np.searchsorted(zn, z[:n]) - 1, 0, n - 1)
            wt = np.minimum((z[:n] - zn[j]) / (zn[j + 1] - zn[j]), 1.0)     # < 0: below the old bottom (cooler gas
            jd = xp.asarray(j)                                              # takes less height)
            wd = xp.asarray(np.maximum(wt, 0.0))[:, None, None]
            nf = min(self.BOT_FIT_LAYERS, n + 1)
            dzb = np.minimum(z[:n] - zn[0], 0.0)

            def lerp(a, below=False):
                b = (1.0 - wd) * a[jd] + wd * a[jd + 1]
                if not below or not dzb.any():
                    return b
                # below the old bottom: each column's lowest cell, continued with the layer means' quadratic fit
                fit = np.polyfit(zn[:nf] - zn[0], [float(v) for v in xp.mean(a[:nf], axis=(1, 2))], min(2, nf - 1))
                return b + xp.asarray(np.polyval(fit, dzb) - fit[-1])[:, None, None]

            r = xp.exp(lerp(xp.log(r1), True))
            e_n = self._e_of_T(r, xp.exp(lerp(xp.log(T1), True)))
            vx, vy, vz = lerp(vx), lerp(vy), lerp(vz)
            c = slice(NG, NG + n)
            self.rho[c] = r
            self.mx[c] = r * vx
            self.my[c] = r * vy
            self.mz[c] = r * vz
            self.E[c] = r * (e_n + 0.5 * (vx * vx + vy * vy + vz * vz))
        self.set_adiabat(*adiabat)
        if n > 0 and self.bottom == "open":
            if zn[0] > z[0]:                # contracted: the old layers' total pressures at their new heights
                fit = np.polyfit(zn[:len(lp_old)] - zn[0], lp_old, min(2, len(lp_old) - 1))
                self.set_P_bot([math.exp(float(np.polyval(fit, zg - zn[0])) + o) for o, zg in zip(off, self._z_ghost(z))])
            else:
                p = [a[s] for a in self.primitives()[:7]]
                self.set_P_bot(self._P_bot_from_offsets(self._bottom_lnP(p[5], p[0], p[3]), z, off))

    BOT_FIT_LAYERS = 5      # bottom layers of the quadratic ln P_total(z) fit used to rescale P_bot at a re-centring

    def _z_ghost(self, z):
        """Heights of the bottom ghost levels, bottom first (the order of P_bot)."""
        return float(z[0]) - float(self.dz_np[NG]) * np.arange(NG, 0, -1)

    def _bottom_lnP(self, P, rho, vz):
        """ln <P + rho v_z^2> of the lowest BOT_FIT_LAYERS interior layers (layer means; the open bottom holds the
        total pressure), from (nz', nx, ny) interior arrays, as a NumPy array."""
        xp = self.xp
        nf = min(self.BOT_FIT_LAYERS, P.shape[0])
        return np.array([math.log(float(xp.mean(P[k] + rho[k] * vz[k] * vz[k]))) for k in range(nf)])

    def _lnP_fit(self, lp, z):
        """Quadratic fit of the bottom layers' ln P_total against z - z[0]."""
        zz = np.asarray(z[:len(lp)], dtype=np.float64) - float(z[0])
        return np.polyfit(zz, np.asarray(lp, dtype=np.float64), min(2, len(lp) - 1))

    def _P_bot_offsets(self, lp, z):
        """ln P_bot of each ghost level minus the bottom layers' ln P_total extrapolated to its height."""
        fit = self._lnP_fit(lp, z)
        return [math.log(p) - float(np.polyval(fit, zg - z[0])) for p, zg in zip(self.P_bot, self._z_ghost(z))]

    def _P_bot_from_offsets(self, lp, z, off):
        fit = self._lnP_fit(lp, z)
        return [math.exp(float(np.polyval(fit, zg - z[0])) + o) for o, zg in zip(off, self._z_ghost(z))]

    def rebase_P_bot(self, z):
        """Open bottom, restart from a snapshot without saved P_bot that was taken after a re-centring: the held
        pressures from the snapshot's own bottom layers, extrapolated to the ghost levels. (In a settled box the held
        pressures lie within ~0.2% of that extrapolation; the starting model's offsets were 0.5-1% off.)"""
        off = [0.0] * NG
        prims = self.primitives()
        s = self.interior
        P, rho, vz = prims[5][s], prims[0][s], prims[3][s]
        self.set_P_bot(self._P_bot_from_offsets(self._bottom_lnP(P, rho, vz), z, off))

    def set_P_bot(self, values):
        """New held pressures of the open bottom's ghost layers (also in the GPU / Numba kernels' arguments), and
        the inflow e at the ghost levels with them: on the inflow adiabat at the new pressures (re-centring changes
        P_bot by 10-30%; e_in kept from the start then no longer matched; it is the inflow e only without an
        adiabat, else the kernels solve on the adiabat directly)."""
        self.P_bot = [float(v) for v in values]
        if self.ad_lr is not None and float(self.xp.max(self.rho[NG])) > 0.0:
            xp = self.xp
            r0 = xp.mean(self.rho[NG]) + xp.zeros(len(self.P_bot))
            r, e = r0, None
            for _ in range(5):                           # 5 x 6 Newton steps: converged from any start
                r, e = self._adiabat_rho(xp.asarray(np.asarray(self.P_bot, dtype=np.float64)), r)
            self.e_in = xp.asarray(e, dtype=xp.float64)
        for fh in (self._fused, self._cpu):
            if fh is not None and hasattr(fh, "ob_args"):
                for j, vals in ((0, self.P_bot), (1, self.e_in)):
                    arr = fh.ob_args[j]                 # NumPy (Numba path) or CuPy (fused GPU path) array
                    v = np.asarray(vals.get() if hasattr(vals, "get") else vals, dtype=np.float64)
                    arr[...] = v if isinstance(arr, np.ndarray) else self.xp.asarray(v)

    def _e_of_P(self, rho, P, n_iter=50):
        """Specific internal energy at (rho, P) from the EOS table (bisection in log(e + e_off); P(rho, e) increases
        with e)."""
        xp, eos = self.xp, self.eos
        lo = xp.full(rho.shape, float(eos.le[0]))
        hi = xp.full(rho.shape, float(eos.le[-1]))
        for _ in range(n_iter):
            mid = 0.5 * (lo + hi)
            Pm = eos.lookup(xp, rho, 10.0 ** mid - eos.e_off)[1]
            low = Pm < P
            lo = xp.where(low, mid, lo)
            hi = xp.where(low, hi, mid)
        return 10.0 ** (0.5 * (lo + hi)) - eos.e_off

    def _e_of_T(self, rho, T, n_iter=50):
        """Specific internal energy at (rho, T) from the EOS table (bisection in log(e + e_off) over the table's
        range; T(rho, e) increases with e, also beyond each density's computed range)."""
        xp, eos = self.xp, self.eos
        lo = xp.full(rho.shape, float(eos.le[0]))
        hi = xp.full(rho.shape, float(eos.le[-1]))
        for _ in range(n_iter):
            mid = 0.5 * (lo + hi)
            Tm, _, _ = eos.lookup(xp, rho, 10.0 ** mid - eos.e_off)
            low = Tm < T
            lo = xp.where(low, mid, lo)
            hi = xp.where(low, hi, mid)
        return 10.0 ** (0.5 * (lo + hi)) - eos.e_off

    # ------------------------------------------------------------------ diagnostics
    def interior_primitives(self):
        prims = self.primitives()
        s = self.interior
        return [a[s] for a in prims]
