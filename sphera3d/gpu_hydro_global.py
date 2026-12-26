"""Fused CUDA kernels for one SSP-RK3 step of the WENO5-Z + HLLC-LM scheme of the star in a box (``hydro_scheme =
"weno5"``, GPU). The method is described in hydro_global_weno.py (array version) and hydro_weno.py; expressions and their
order follow them, so the result agrees with the array version to rounding.

Per Runge-Kutta stage (3 per step):

  gw_prim     one thread per cell: primitives; the ghost cells of all six faces (HydroGlobal._fill_ghosts); P and c_s^2
  gw_flux     per axis, one thread per face between interior cells (and the box faces): WENO-Z states, HLLC-LM flux
  gw_div      per axis, one thread per interior cell: flux divergence and the work of gravity
  gw_update   one thread per interior cell: gravity, Q_rad, Runge-Kutta combination
"""

import numpy as np

from .gpu_hydro import _SRC as _BASE_SRC
from .gpu_hydro import _launch
from .gpu_hydro_weno import _SRC_W5

_SRC_GW = r"""
#define STEEP 3.0      // hydro_global_weno.STEEP
extern "C" __global__ void gw_prim(const double* rho, const double* mx, const double* my, const double* mz,
                                   const double* E, const double* lr0, double* R, double* VX, double* VY, double* VZ,
                                   double* EE, double* P, double* C2, double rho_floor, double e_floor, int M, EOS_ARGS)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long s[3] = {(long long)M * M, M, 1};
    if (i >= s[0] * M) return;
    int ix[3] = {(int)(i / s[0]), (int)((i / M) % M), (int)(i % M)};
    int ed[3];
    long long c = 0;                                  // the interior cell whose gas a ghost cell continues
    for (int a = 0; a < 3; ++a) {
        ed[a] = ix[a] < NG ? NG : (ix[a] > M - 1 - NG ? M - 1 - NG : ix[a]);
        c += ed[a] * s[a];
    }
    double r = fmax(rho[c], 1.0e-3 * rho_floor);
    double v[3] = {mx[c] / r, my[c] / r, mz[c] / r};
    double e = fmax(E[c] / r - 0.5 * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]), e_floor);
    for (int a = 0; a < 3; ++a) {
        if (ix[a] == ed[a]) continue;
        long long g = c + (ix[a] - ed[a]) * s[a];
        r = fmax(r * exp(fmin(fmax(lr0[g] - lr0[c], -50.0), 0.0)), rho_floor);
        v[a] = ix[a] < ed[a] ? -fabs(v[a]) : fabs(v[a]);        // outflow continued, inflow mirrored
        c = g;
    }
    double p, g1;
    eos_pg(r, e, EOS_PASS, &p, &g1);
    R[i] = r; VX[i] = v[0]; VY[i] = v[1]; VZ[i] = v[2]; EE[i] = e; P[i] = p; C2[i] = g1 * p / r;
}

// state of cell i (index k along the axis, stride s) at its upper (side = +1) or lower (-1) face; pf: background pressure
// at that face
__device__ void gw_state(const double* const* W, const double* P0c, const unsigned char* bgz, long long i, int k, int M,
                         long long s, int side, double pf, double ef, double* S)
{
    const double* P = W[4];
    bool bz = bgz[i];
    double r0 = bz ? P[i] / P0c[i] : 0.0;
    if (k >= 2 && k <= M - 3) {
        long long d = side * s;
        long long q0 = i - 2 * d, q1 = i - d, q3 = i + d, q4 = i + 2 * d;
        bool steep = false;               // rho or P differs from a neighbour by more than STEEP: limited linear slopes
        for (int n = 0; n < 5; n += 4) {
            const double* a = W[n];
            steep = steep || a[q1] > STEEP * a[i] || a[i] > STEEP * a[q1] || a[q3] > STEEP * a[i] || a[i] > STEEP * a[q3];
        }
        for (int n = 0; n < 6; ++n) {
            if (n == 4 && bz) continue;
            const double* a = W[n];
            S[n] = steep ? a[i] + 0.5 * vanleer(a[i] - a[q1], a[q3] - a[i]) : w5z(a[q0], a[q1], a[i], a[q3], a[q4]);
        }
        if (bz) {
            double x;
            if (!steep && P0c[q0] > 0.0 && P0c[q1] > 0.0 && P0c[q3] > 0.0 && P0c[q4] > 0.0)
                x = w5z(P[q0] / P0c[q0], P[q1] / P0c[q1], r0, P[q3] / P0c[q3], P[q4] / P0c[q4]);
            else
                x = r0 + 0.5 * vanleer(r0 - P[q1] / P0c[q1], P[q3] / P0c[q3] - r0);
            S[4] = pf * x;
        }
        if (!w5_bad(S, ef, W[0][i], P[i])) return;
    }
    for (int n = 0; n < 6; ++n) S[n] = W[n][i];
    if (bz) S[4] = pf * r0;
}

// flux through the faces f = 0 .. N along axis dir (between the cells NG-1+f and NG+f); F[n][f][j][l], (j, l) = the
// interior cells along the two other axes
extern "C" __global__ void gw_flux(const double* R, const double* VX, const double* VY, const double* VZ, const double* P,
                                   const double* EE, const double* C2, const double* P0c, const unsigned char* bgz,
                                   const double* P0F, double* F, double ef, int dir, int N)
{
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long pl = (long long)N * N, nf = pl * (N + 1);
    if (t >= nf) return;
    int M = N + 2 * NG;
    int f = (int)(t / pl), j = (int)((t / N) % N), l = (int)(t % N);
    long long s[3] = {(long long)M * M, M, 1};
    int b = dir == 0 ? 1 : 0, c = dir == 2 ? 1 : 2;
    int k = NG - 1 + f;
    long long i = k * s[dir] + (j + NG) * s[b] + (l + NG) * s[c];
    long long i1 = i + s[dir];
    // face array: M - 1 entries along dir, M across
    long long mb[3] = {dir == 0 ? M - 1 : M, dir == 1 ? M - 1 : M, dir == 2 ? M - 1 : M};
    int ix[3];
    ix[dir] = k; ix[b] = j + NG; ix[c] = l + NG;
    double pf = P0F[(ix[0] * mb[1] + ix[1]) * mb[2] + ix[2]];
    const double* W[6] = {R, VX, VY, VZ, P, EE};
    double WL[6], WR[6], out[5];
    gw_state(W, P0c, bgz, i, k, M, s[dir], +1, pf, ef, WL);
    gw_state(W, P0c, bgz, i1, k + 1, M, s[dir], -1, pf, ef, WR);
    w5_face(WL, WR, cface(C2[i], WL, P[i] / R[i]), cface(C2[i1], WR, P[i1] / R[i1]), dir, out);
    for (int n = 0; n < 5; ++n) F[n * nf + t] = out[n];
}

extern "C" __global__ void gw_div(const double* F, const double* G, double* D, double dx, int dir, int N)
{
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long pl = (long long)N * N, n3 = pl * N, nf = n3 + pl;
    if (t >= n3) return;
    int ix[3] = {(int)(t / pl), (int)((t / N) % N), (int)(t % N)};
    int b = dir == 0 ? 1 : 0, c = dir == 2 ? 1 : 2;
    long long lo = ix[dir] * pl + (long long)ix[b] * N + ix[c], hi = lo + pl;
    for (int n = 0; n < 5; ++n) {
        double d = (F[n * nf + hi] - F[n * nf + lo]) / dx;
        if (dir == 0) D[n * n3 + t] = -d;
        else D[n * n3 + t] -= d;
    }
    long long m2 = N + 2;                                // G lives on [1:M-1]^3
    double w = G[((ix[0] + 1) * m2 + ix[1] + 1) * m2 + ix[2] + 1] * 0.5 * (F[hi] + F[lo]);
    if (dir == 0) D[5 * n3 + t] = w;
    else D[5 * n3 + t] += w;
}

extern "C" __global__ void gw_update(double* rho, double* mx, double* my, double* mz, double* E, const double* U0,
                                     const double* D, const double* R, const double* GX, const double* GY,
                                     const double* GZ, const double* Q, double dt, double c0, double c1, int N)
{
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long pl = (long long)N * N, n3 = pl * N;
    if (t >= n3) return;
    long long M = N + 2 * NG, m2 = N + 2;
    long long x = t / pl, y = (t / N) % N, z = t % N;
    long long i = ((x + NG) * M + y + NG) * M + z + NG;
    long long g = ((x + 1) * m2 + y + 1) * m2 + z + 1;
    double* U[5] = {rho, mx, my, mz, E};
    double tmp[5];
    for (int n = 0; n < 5; ++n) tmp[n] = U[n][i] + dt * D[n * n3 + t];
    tmp[1] += dt * R[i] * GX[g];
    tmp[2] += dt * R[i] * GY[g];
    tmp[3] += dt * R[i] * GZ[g];
    tmp[4] += dt * (D[5 * n3 + t] + Q[t]);
    for (int n = 0; n < 5; ++n) U[n][i] = c0 * U0[n * n3 + t] + c1 * tmp[n];
}
"""

_MODULE = None


def _module():
    global _MODULE
    if _MODULE is None:
        import cupy as cp

        _MODULE = cp.RawModule(code=_BASE_SRC + _SRC_W5 + _SRC_GW, options=("-std=c++11",))
    return _MODULE


class FusedGlobalWeno:
    """Buffers and launches for HydroGlobal.step with scheme = "weno5" on the GPU."""

    def __init__(self, hydro):
        import cupy as cp

        from .hydro_global_weno import RK3, STAGE_WEIGHT

        self.h = h = hydro
        self.rk = tuple(zip(RK3, STAGE_WEIGHT))
        M, N = h.M, h.N
        self.W = [cp.empty((M, M, M)) for _ in range(7)]             # rho, vx, vy, vz, e, P, c_s^2
        self.F = cp.empty((5, N + 1, N, N))
        self.D = cp.empty((6, N, N, N))
        self.U0 = cp.empty((5, N, N, N))
        c = lambda a: cp.ascontiguousarray(a, dtype=cp.float64)
        self.lr0, self.P0c, self.P0F = c(h.ln_rho0), c(h.P0c), [c(a) for a in h.P0F]
        self.bgz = cp.zeros((M, M, M), dtype=cp.uint8)
        self.bgz[1:M - 1, 1:M - 1, 1:M - 1] = h.bgz
        eos = h.eos
        lr, le = eos.lrho, eos.le
        self.eos_args = (cp.ascontiguousarray(eos.logP), cp.ascontiguousarray(eos.gamma1),
                         np.float64(lr[0]), np.float64(1.0 / float(lr[1] - lr[0])),
                         np.float64(le[0]), np.float64(1.0 / float(le[1] - le[0])),
                         np.float64(eos.e_off), np.int32(len(lr)), np.int32(len(le)))
        mod = _module()
        self.k_prim, self.k_flux, self.k_div, self.k_upd = (mod.get_function(k) for k in
                                                            ("gw_prim", "gw_flux", "gw_div", "gw_update"))

    def step(self, dt, Q_rad):
        """The three stages on the state of the solver (in place), density floor included."""
        import cupy as cp

        h, N, M = self.h, self.h.N, self.h.M
        i32, f64 = np.int32, np.float64
        R, VX, VY, VZ, EE, P, C2 = self.W
        U = (h.rho, h.mx, h.my, h.mz, h.E)
        Q = cp.ascontiguousarray(Q_rad, dtype=cp.float64)
        G = [cp.ascontiguousarray(g, dtype=cp.float64) for g in h.G]
        s = h.interior
        for n, a in enumerate(U):
            self.U0[n] = a[s]
        ef = f64(h.e_floor)
        for (c0, c1), w in self.rk:
            _launch(self.k_prim, M ** 3, U + (self.lr0, R, VX, VY, VZ, EE, P, C2, f64(h.rho_floor), ef, i32(M))
                    + self.eos_args)
            for a in range(3):
                _launch(self.k_flux, (N + 1) * N * N, (R, VX, VY, VZ, P, EE, C2, self.P0c, self.bgz, self.P0F[a], self.F, ef,
                                                       i32(a), i32(N)))
                _launch(self.k_div, N ** 3, (self.F, G[a], self.D, f64(h.dx), i32(a), i32(N)))
            _launch(self.k_upd, N ** 3, U + (self.U0, self.D, R, G[0], G[1], G[2], Q, f64(dt), f64(c0), f64(c1), i32(N)))
            h._apply_density_floor(w)
