"""Energy-consistent implicit radiative heating of the box-in-a-star model (run.py).

The radiative heating Q of a cell responds to its own temperature with the rate lambda = -dQ/d(rho e) (escape of
the cell's own emission near the surface, limited to the diffusion to the neighbours below it; run.py). Where the gas radiates much faster than the time step (dt lambda >> 1: the
photosphere of a giant; dt lambda ~ 10 in Arcturus at 32^3), Q cannot be applied explicitly. Backward Euler on the
whole internal-energy equation of a cell,

    rho (e^{n+1} - e^n) / dt = H + Q - lambda rho (e^{n+1} - e^n),      H = heating by the flow over the step

(advection, compression, shocks, the bottom heating layer), gives rho (e^{n+1} - e^n) = dt (H + Q) / (1 + dt lambda):
in a steady state H + Q = 0, the gas radiates exactly what the flow brings. Operator split: the hydro step runs
without radiation, giving the cell's density rho* and specific internal energy e*, so H = rho* (e* - e^n) / dt of
this very step (the change of the specific energy, i.e. of the temperature at the cell's density, which the
radiation responds to); then the radiative energy

    dt Q_eff,   Q_eff = (Q - dt lambda H) / (1 + dt lambda)

is added to every cell. (Q is the ray-traced heating of the state at the start of the step.) For dt lambda >> 1 a
cell goes to its local radiative equilibrium e^n + Q / (lambda rho) within the step, whatever gas the flow brought
in; where dt lambda << 1 (deep, optically thick layers) Q_eff = Q. A perturbation of a cell decays by
(1 - b) / (1 + dt lambda) per step (b = the part the flow removes in a step): stable for any dt lambda. (Measuring H
as Delta(rho e) instead made the radiation hold rho e of a cell fixed: thin gas replacing a dense plume was heated
beyond the tables within ~300 steps.)

The former update applied Q / (1 + dt lambda) during the hydro step, leaving H out of the implicit step; its steady
state is Q = -(1 + dt lambda) H: the radiation computed from the temperature structure (and the Teff from it)
exceeded the energy the flow supplies by 1 + dt lambda (Arcturus 32^3: the RT radiated 0.94 F_top while the gas lost
0.18 F_top; the total flux of the convection zone was 0.25 F_top). A first attempt used the flow heating of the
previous steps inside the hydro step (no splitting): its lag amplified step-to-step oscillations where
dt lambda >> 1 and the model blew up after ~700 steps.

Safety (unchanged): no net cooling below the coolest tabulated temperature, no net heating above the hottest.
energy_conserving = False gives the former Q / (1 + dt lambda) inside the hydro step."""

from typing import Any

import numpy as np


class RadiativeUpdate:
    def __init__(self, xp: Any, hydro, use_numba: bool, energy_conserving: bool = True):
        self.xp = xp
        self.h = hydro
        self.numba = bool(use_numba)
        self.on = bool(energy_conserving)
        self.e0 = None               # specific internal energy of the interior at the start of the step
        self.zero = None             # radiative source passed to the hydro step (zeros in the split update)

    def hydro_source(self, Q, lam, T, rho, e, dt: float, T_floor: float, T_ceil: float):
        """Before the hydro step: the radiative source the hydro step applies itself (former update), or zeros
        (energy-consistent update: radiation is added after the step by apply_after_step). rho, e, T: interior
        primitive arrays at the start of the step."""
        xp = self.xp
        if not self.on:
            if self.numba:
                from .cpu_numba import effective_heating
                return effective_heating(Q, lam, T, float(dt), T_floor, T_ceil)
            Qe = Q / (1.0 + dt * lam)
            return xp.where(T < T_floor, xp.maximum(Qe, 0.0), xp.where(T > T_ceil, xp.minimum(Qe, 0.0), Qe))
        if self.zero is None:
            self.zero = xp.zeros(T.shape)
        if self.numba:
            if self.e0 is None:
                self.e0 = np.empty(T.size)
            self.e0[:] = e.reshape(-1)               # e is a reused buffer: copy
        else:
            self.e0 = e.copy()
        return self.zero

    def apply_after_step(self, Q, lam, T, dt: float, T_floor: float, T_ceil: float):
        """After the hydro step (and the bottom heating layer): add dt Q_eff, Q_eff = (Q - dt lam H) / (1 + dt lam)
        with H = rho* (e* - e at the start) / dt (rho*, e*: after the step), to the interior internal energy. Returns Q_eff (CPU: in
        place in Q) or None for the former update."""
        if not self.on:
            return None
        xp, h = self.xp, self.h
        s = h.interior
        dt = float(dt)
        # table-edge safety on the temperature after the hydro step (the state the radiation is applied to), not the
        # start-of-step T: the flow may have carried the cell to the edge within the step
        rho_s = h.rho[s]
        e_s = (h.E[s] - 0.5 * (h.mx[s] ** 2 + h.my[s] ** 2 + h.mz[s] ** 2) / rho_s) / rho_s
        T, _, _ = h.eos.lookup(xp, rho_s, e_s)
        del rho_s, e_s
        if self.numba:
            from .cpu_numba import _flat, k_rad_after_step
            n0 = s.start * h.nx * h.ny
            n1 = s.stop * h.nx * h.ny
            k_rad_after_step(h.rho.reshape(-1)[n0:n1], h.mx.reshape(-1)[n0:n1], h.my.reshape(-1)[n0:n1],
                             h.mz.reshape(-1)[n0:n1], h.E.reshape(-1)[n0:n1], self.e0, Q.reshape(-1), _flat(lam),
                             _flat(T), dt, float(T_floor), float(T_ceil))
            return Q
        rho = h.rho[s]
        rhoe = h.E[s] - 0.5 * (h.mx[s] ** 2 + h.my[s] ** 2 + h.mz[s] ** 2) / rho
        H = (rhoe - rho * self.e0) / dt
        a = dt * lam
        Qe = (Q - a * H) / (1.0 + a)
        Qe = xp.where(T < T_floor, xp.maximum(Qe, 0.0), xp.where(T > T_ceil, xp.minimum(Qe, 0.0), Qe))
        h.E[s] = h.E[s] + dt * Qe
        return Qe
