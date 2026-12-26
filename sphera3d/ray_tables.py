"""Opacity and source function on the rays of the radiative transfer, by table lookup (rt_ray_sampling = "lookup"): box in
a star (rt.py, rt_spherical.py, gpu_rt.py, cpu_numba.py), its surface images and limb darkening (viz_extra.py), and star
in a box (rt_global.py; its rays pass through cell centres, so only the interpolation between two cells along the ray).

An inclined ray passes between the columns of the grid. Its chi_b = rho kappa_b(T, P) and S_b = B_b(T) are looked up in
the opacity table at the ln T, ln P, ln rho interpolated (bilinear) to the ray, instead of interpolating the cells' chi_b
and S_b: these differ by orders of magnitude between neighbouring columns and are far from linear between them.

Between two levels ln T, ln P and ln rho are linear in height, and where ln chi_b or ln S_b changes by more than TOL the
interval is split into up to ``substeps`` equal steps with a lookup at every point (each with chi exponential in space
and S linear in optical depth, as the whole interval before). Near the surface T and chi jump so much from level to
level that S linear in tau over the whole interval put the emission too high, in too cool gas. (Steps in ln chi, ln S
instead of lookups left most of the error: these are far from linear in ln T.)

Emergent flux of fixed 64^3 snapshots against a reference refined 4-8x in every direction (2026-12-22):

                                      Sun (2 snapshots)      Arcturus
    "linear" (chi, S interpolated)    -8.5 %, -15.3 %        -36 %
    "lookup", 4 sub-steps             -0.5 %,  -1.2 %         -1 %

A running model reacts to its radiation, so Teff changes less: +50 K in the 64^3 Sun, ~+275 K in a 64^3 Arcturus.

The sub-steps of an interval A (lower) - B (upper) combine to three numbers per ray and bin: for q = I - S

    upward     q_B = q_A E - A_up        downward   q_A = q_B E + A_dn

with E = exp(-dtau), so the sweeps are otherwise those of the "linear" scheme (there A_up = A_dn = (S_B - S_A) phi).
"""

import copy
from typing import Any

import numpy as np

TOL = 0.5               # split an interval where |d ln chi_b| or |d ln S_b| exceeds this (steps of at most TOL ...
                        # ... until the largest number of sub-steps is reached)

# CUDA: tables, lookup and the combined sub-steps of an interval (gpu_rt.py, rt_global.py; as RayTables below)
CUDA_LOOKUP = r"""struct RayTab { const double *lnk, *lnB, *g; int b, nT, nP, nTB, nsub; double tol; };
struct RayPt { double t, p, r, lc, ls, c, s; };          // log10 T, log10 P, ln rho, ln chi, ln S, chi, S

__device__ __forceinline__ void ray_lookup(const RayTab& T, RayPt& o)
{
    const double* g = T.g;
    double x = fmin(fmax((o.t - g[0]) * g[1], 0.0), T.nT - 1.000001), y = fmin(fmax((o.p - g[2]) * g[3], 0.0), T.nP - 1.000001);
    int i = (int)x, j = (int)y;
    double fx = x - i, fy = y - j;
    const double* a = T.lnk + ((long long)T.b * T.nT + i) * T.nP + j;
    const double* d = a + T.nP;
    o.lc = ((1.0 - fx) * ((1.0 - fy) * a[0] + fy * a[1]) + fx * ((1.0 - fy) * d[0] + fy * d[1])) + o.r;
    x = fmin(fmax((o.t - g[4]) * g[5], 0.0), T.nTB - 1.000001);
    i = (int)x; fx = x - i;
    const double* u = T.lnB + (long long)T.b * T.nTB + i;
    o.ls = (1.0 - fx) * u[0] + fx * u[1];
    o.c = exp(o.lc);
    o.s = exp(o.ls);
}

// E, A_up, A_dn, dtau of the interval from ray point A (lower, path sa) to B (upper, path sb) (RayTables.compose)
__device__ void ray_compose(const RayTab& T, const RayPt& A, const RayPt& B, double sa, double sb, int tangent,
                            double* E, double* Au, double* Ad, double* tau)
{
    double d = fmax(fabs(B.lc - A.lc), fabs(B.ls - A.ls));
    int n = (int)fmin(fmax(ceil(d / T.tol), 1.0), (double)T.nsub);
    double h = (sb - sa) / n, ee = 1.0, up = 0.0, dn = 0.0, tt = 0.0;
    RayPt P0 = A, P1;
    for (int i = 1; i <= n; ++i) {
        if (i < n) {
            double w = (double)i / n;
            if (tangent) { double x = sa + h * i; w = (x * x - sa * sa) / (sb * sb - sa * sa); }   // height ~ s^2
            P1.t = A.t + w * (B.t - A.t); P1.p = A.p + w * (B.p - A.p); P1.r = A.r + w * (B.r - A.r);
            ray_lookup(T, P1);
        } else P1 = B;
        double lr = P1.lc - P0.lc;
        double dt = ((fabs(lr) < 1.0e-4) ? 0.5 * (P0.c + P1.c) * (1.0 - lr * lr / 12.0) : (P1.c - P0.c) / lr) * h;
        double e = exp(-dt);
        double phi = (dt > 1.0e-6) ? (-expm1(-dt) / fmax(dt, 1.0e-300)) : (1.0 - 0.5 * dt);
        double a = (P1.s - P0.s) * phi;
        up = up * e + a;
        dn += a * ee;
        ee *= e;
        tt += dt;
        P0 = P1;
    }
    *E = ee; *Au = up; *Ad = dn; *tau = tt;
}
"""


class RayTables:
    """The binned opacity tables as the ray kernels use them (backend arrays), and the state of the gas."""

    def __init__(self, xp: Any, opa: Any, substeps: int = 4, tol: float = TOL):
        """opa: BinnedOpacity on the backend xp."""
        self.xp = xp
        f8 = xp.float64
        self.lnk = xp.ascontiguousarray(xp.asarray(opa.ln_kappa, dtype=f8))         # (n_bin, n_T, n_P)
        self.lnB = xp.ascontiguousarray(xp.asarray(opa.ln_B, dtype=f8))             # (n_bin, n_TB)
        inv = lambda v: 1.0 / float(v[1] - v[0])
        self.g_np = np.array([float(opa.lT[0]), inv(opa.lT), float(opa.lP[0]), inv(opa.lP), float(opa.lT_B[0]),
                              inv(opa.lT_B)], dtype=np.float64)                    # origins, 1 / steps (log10 T, P, T_B)
        self.g = xp.asarray(self.g_np)
        self.n = (len(opa.lT), len(opa.lP), len(opa.lT_B))
        self.substeps = max(int(substeps), 1)
        self.tol = float(tol)
        self.LT = self.LP = self.LR = self.H = None
        self._single = None                 # single(): copy with 32-bit tables

    def set_state(self, T, P, rho, chi=None, tau_top=None):
        """log10 T, log10 P, ln rho of the cells (nz, nx, ny), and the height H = tau_top / chi_top (nx, ny) of the
        unresolved column above the top cells (box in a star; not given for a star in a box)."""
        xp = self.xp
        c = lambda a: xp.ascontiguousarray(a, dtype=xp.float64)
        self.LT = c(xp.log10(T))
        self.LP = c(xp.log10(xp.maximum(P, 1.0e-30)))
        self.LR = c(xp.log(xp.maximum(rho, 1.0e-300)))
        self.H = None if tau_top is None else c(tau_top[0] / xp.maximum(chi[0, -1], 1.0e-300))
        return self

    def single(self):
        """These tables and the state in 32-bit numbers (for the solvers in single precision, gpu_rt.py)."""
        f4 = self.xp.float32
        if self._single is None:
            o = self._single = copy.copy(self)
            o.lnk, o.lnB, o.g = (a.astype(f4) for a in (self.lnk, self.lnB, self.g))
        o = self._single
        o.LT, o.LP, o.LR = (a.astype(f4) for a in (self.LT, self.LP, self.LR))
        o.H = None if self.H is None else self.H.astype(f4)
        return o

    # ------------------------------------------------------------------ array code (NumPy / CuPy)
    def ln_chi_S(self, lt, lp, lr):
        """(ln chi_b, ln S_b), (n_bin, *lt.shape), at log10 T, log10 P, ln rho (as BinnedOpacity.kappa / planck)."""
        xp, g = self.xp, self.g_np
        nT, nP, nB = self.n
        x = xp.clip((lt - g[0]) * g[1], 0.0, nT - 1.000001)
        y = xp.clip((lp - g[2]) * g[3], 0.0, nP - 1.000001)
        i, j = x.astype(xp.int32), y.astype(xp.int32)
        fx, fy = x - i, y - j
        t = self.lnk
        lc = ((1.0 - fx) * ((1.0 - fy) * t[:, i, j] + fy * t[:, i, j + 1])
              + fx * ((1.0 - fy) * t[:, i + 1, j] + fy * t[:, i + 1, j + 1])) + lr
        x = xp.clip((lt - g[4]) * g[5], 0.0, nB - 1.000001)
        i = x.astype(xp.int32)
        fx = x - i
        return lc, (1.0 - fx) * self.lnB[:, i] + fx * self.lnB[:, i + 1]

    def point(self, lt, lp, lr):
        """Ray point (log10 T, log10 P, ln rho, ln chi_b, ln S_b, S_b)."""
        lc, ls = self.ln_chi_S(lt, lp, lr)
        return lt, lp, lr, lc, ls, self.xp.exp(ls)

    def _step(self, lc0, s0, lc1, s1, h):
        xp = self.xp
        lr = lc1 - lc0
        c0, c1 = xp.exp(lc0), xp.exp(lc1)
        small = xp.abs(lr) < 1.0e-4
        dt = xp.where(small, 0.5 * (c0 + c1) * (1.0 - lr * lr / 12.0), (c1 - c0) / xp.where(small, 1.0, lr)) * h
        e = xp.exp(-dt)
        phi = xp.where(dt > 1.0e-6, -xp.expm1(-dt) / xp.maximum(dt, 1.0e-300), 1.0 - 0.5 * dt)
        return e, (s1 - s0) * phi, dt

    def compose(self, A, B, sa, sb, tangent: bool = False, nmax: int = 0):
        """(E, A_up, A_dn, dtau) of the ray interval from point A (lower, path sa) to B (upper, path sb). tangent: a ray
        that turns at s = 0, along which the height grows as s^2 (the gas is linear in height, not in s). nmax: largest
        number of steps (0 = substeps)."""
        xp = self.xp
        d = xp.maximum(xp.abs(B[3] - A[3]), xp.abs(B[4] - A[4]))
        nmax = nmax or self.substeps
        n_of = xp.clip(xp.ceil(d / self.tol), 1, nmax)
        out = [xp.zeros(d.shape) for _ in range(4)]
        for n in range(1, nmax + 1):
            m = n_of == n
            if not bool(m.any()):
                continue
            h = (sb - sa) / n
            E, up, dn, tt = 1.0, 0.0, 0.0, 0.0
            lc0, s0 = A[3], A[5]
            for i in range(1, n + 1):
                if i < n:
                    if tangent:
                        x = sa + h * i
                        w = (x * x - sa * sa) / (sb * sb - sa * sa)
                    else:
                        w = float(i) / n
                    lc1, ls1 = self.ln_chi_S(*(A[k] + w * (B[k] - A[k]) for k in range(3)))
                    s1 = xp.exp(ls1)
                else:
                    lc1, s1 = B[3], B[5]
                e, a, dt = self._step(lc0, s0, lc1, s1, h)
                up = up * e + a
                dn = dn + a * E
                E = E * e
                tt = tt + dt
                lc0, s0 = lc1, s1
            out = [xp.where(m, v, o) for v, o in zip((E, up, dn, tt), out)]
        return out
