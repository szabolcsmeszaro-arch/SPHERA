"""Fused CUDA kernels for one SSP-RK3 step of the WENO5-Z + HLLC-LM scheme (``hydro_scheme = "weno5"``; GPU,
closed bottom). The method is described in hydro_weno.py; expressions and their order follow it, so the result
agrees with the array version to rounding.

Per Runge-Kutta stage (3 per step):

  hyd_prim, hyd_ghost, hyd_eos   as in gpu_hydro.py (primitives, hydrostatic ghost cells, P and c_s^2)
  w5_flux_xy (x, then y)         one thread per interior cell: WENO-Z states and the HLLC-LM flux through its
                                 +x (+y) face
  w5_flux_z                      one thread per horizontal face k+1/2 (k = NG-1 .. NG+nz-1): WENO-Z states with the
                                 hydrostatic-deviation pressure, HLLC-LM flux; the closed-bottom wall face
  w5_update                      one thread per interior cell: flux divergence, gravity, Q_rad, Runge-Kutta combination
"""

import numpy as np

from .gpu_hydro import _SRC as _BASE_SRC
from .gpu_hydro import _launch

_SRC_W5 = r"""
#define MA_LIMIT 0.1

__device__ double w5z(double a, double b, double c, double d, double e)
{
    double q0 = (2.0 * a - 7.0 * b + 11.0 * c) / 6.0;
    double q1 = (-b + 5.0 * c + 2.0 * d) / 6.0;
    double q2 = (2.0 * c + 5.0 * d - e) / 6.0;
    double s0 = a - 2.0 * b + c, t0 = a - 4.0 * b + 3.0 * c;
    double s1 = b - 2.0 * c + d, t1 = b - d;
    double s2 = c - 2.0 * d + e, t2 = 3.0 * c - 4.0 * d + e;
    double b0 = 13.0 / 12.0 * (s0 * s0) + 0.25 * (t0 * t0);
    double b1 = 13.0 / 12.0 * (s1 * s1) + 0.25 * (t1 * t1);
    double b2 = 13.0 / 12.0 * (s2 * s2) + 0.25 * (t2 * t2);
    double eps = 1.0e-40 + 2.0e-13 * (a * a + b * b + c * c + d * d + e * e);
    double t5 = fabs(b0 - b2);
    double r0 = t5 / (b0 + eps), r1 = t5 / (b1 + eps), r2 = t5 / (b2 + eps);
    double w0 = 0.1 * (1.0 + r0 * r0), w1 = 0.6 * (1.0 + r1 * r1), w2 = 0.3 * (1.0 + r2 * r2);
    return (w0 * q0 + w1 * q1 + w2 * q2) / (w0 + w1 + w2);
}

__device__ void hllc_lm(double rL, double uL, double aL, double bL, double pL, double EL, double cL,
                        double rR, double uR, double aR, double bR, double pR, double ER, double cR, double* out)
{
    double SL = fmin(uL - cL, uR - cR);
    double SR = fmax(uL + cL, uR + cR);
    double dL = rL * (SL - uL);
    double dR = rR * (SR - uR);
    double den = dL - dR;
    double Ss = (pR - pL + uL * dL - uR * dR) / ((fabs(den) > 1e-300) ? den : 1e-300);
    double FL[5] = {rL * uL, rL * uL * uL + pL, rL * uL * aL, rL * uL * bL, (EL + pL) * uL};
    double FR[5] = {rR * uR, rR * uR * uR + pR, rR * uR * aR, rR * uR * bR, (ER + pR) * uR};
    if (SL >= 0.0) { for (int n = 0; n < 5; ++n) out[n] = FL[n]; return; }
    if (SR <= 0.0) { for (int n = 0; n < 5; ++n) out[n] = FR[n]; return; }
    double UL[5] = {rL, rL * uL, rL * aL, rL * bL, EL};
    double UR[5] = {rR, rR * uR, rR * aR, rR * bR, ER};
    double fL = dL / (SL - Ss), fR = dR / (SR - Ss);
    double UsL[5] = {fL, fL * Ss, fL * aL, fL * bL, fL * (EL / rL + (Ss - uL) * (Ss + pL / dL))};
    double UsR[5] = {fR, fR * Ss, fR * aR, fR * bR, fR * (ER / rR + (Ss - uR) * (Ss + pR / dR))};
    double Ma = fmax(fabs(uL) / cL, fabs(uR) / cR);
    double phi = sin(fmin(1.0, Ma / MA_LIMIT) * (0.5 * 3.141592653589793));
    double aSs = fabs(Ss);
    for (int n = 0; n < 5; ++n)
        out[n] = 0.5 * (FL[n] + FR[n]) + 0.5 * (phi * SL * (UsL[n] - UL[n]) + aSs * (UsL[n] - UsR[n])
                                               + phi * SR * (UsR[n] - UR[n]));
}

// face flux from the left and right primitive states (rho, vx, vy, vz, P, e) along dir (0 = x, 1 = y, 2 = z)
__device__ void w5_face(const double* WL, const double* WR, double cL, double cR, int dir, double* F)
{
    int iu = 1 + dir, ia = (dir == 0) ? 2 : 1, ib = (dir == 2) ? 2 : 3;
    double rL = WL[0], pL = WL[4], eL = WL[5], uL = WL[iu], aL = WL[ia], bL = WL[ib];
    double rR = WR[0], pR = WR[4], eR = WR[5], uR = WR[iu], aR = WR[ia], bR = WR[ib];
    double EL = rL * (eL + 0.5 * (uL * uL + aL * aL + bL * bL));
    double ER = rR * (eR + 0.5 * (uR * uR + aR * aR + bR * bR));
    double out[5];
    hllc_lm(rL, uL, aL, bL, pL, EL, cL, rR, uR, aR, bR, pR, ER, cR, out);
    F[0] = out[0]; F[4] = out[4];
    F[iu] = out[1]; F[ia] = out[2]; F[ib] = out[3];
}

__device__ __forceinline__ bool w5_bad(const double* W, double ef)
{
    return (W[0] <= 0.0) || (W[4] <= 0.0) || (W[5] <= ef);
}

// x (dir 0) or y (dir 1) flux through the + face of every interior cell
extern "C" __global__ void w5_flux_xy(const double* R, const double* VX, const double* VY, const double* VZ,
                                      const double* P, const double* EE, const double* C2, double* F,
                                      double ef, int dir, int nz, int nx, int ny)
{
    long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long pl = (long)nx * ny;
    if (t >= (long)nz * pl) return;
    long ntot = (long)(nz + 2 * NG) * pl;
    int j = t % ny;
    int ix = (t / ny) % nx;
    int k = t / pl + NG;
    long base = (long)k * pl;
    long q[6];                                   // cells i-2 .. i+3 along dir
    for (int m = 0; m < 6; ++m) {
        int o = m - 2;
        if (dir == 0) q[m] = base + (long)(((ix + o) % nx + nx) % nx) * ny + j;
        else          q[m] = base + (long)ix * ny + (((j + o) % ny + ny) % ny);
    }
    const double* W[6] = {R, VX, VY, VZ, P, EE};
    double WL[6], WR[6];
    for (int n = 0; n < 6; ++n) {
        const double* a = W[n];
        WL[n] = w5z(a[q[0]], a[q[1]], a[q[2]], a[q[3]], a[q[4]]);
        WR[n] = w5z(a[q[5]], a[q[4]], a[q[3]], a[q[2]], a[q[1]]);
    }
    if (w5_bad(WL, ef)) for (int n = 0; n < 6; ++n) WL[n] = W[n][q[2]];
    if (w5_bad(WR, ef)) for (int n = 0; n < 6; ++n) WR[n] = W[n][q[3]];
    double out[5];
    w5_face(WL, WR, sqrt(C2[q[2]]), sqrt(C2[q[3]]), dir, out);
    long i = q[2];
    for (int n = 0; n < 5; ++n) F[n * ntot + i] = out[n];
}

__device__ __forceinline__ double w5_H(const double* R, const double* g, const double* dz, int j, long pl, long c)
{
    return 0.5 * (R[(long)j * pl + c] * g[j] * dz[j] + R[(long)(j + 1) * pl + c] * g[j + 1] * dz[j + 1]);
}

// one z state of cell k of column c: side = +1 (value at k+1/2) or -1 (value at k-1/2)
__device__ void w5_state_z(const double* const* W, const double* g, const double* dz, int k, int N, long pl, long c,
                           int side, double ef, double* S)
{
    const double* R = W[0];
    const double* P = W[4];
    long i = (long)k * pl + c;
    double half = 0.5 * (R[i] * g[k]) * dz[k];
    if (k >= 2 && k <= N - 3) {
        long im2 = i - 2 * pl, im1 = i - pl, ip1 = i + pl, ip2 = i + 2 * pl;
        for (int n = 0; n < 6; ++n) {
            if (n == 4) continue;
            const double* a = W[n];
            S[n] = (side > 0) ? w5z(a[im2], a[im1], a[i], a[ip1], a[ip2])
                              : w5z(a[ip2], a[ip1], a[i], a[im1], a[im2]);
        }
        double Pk = P[i];
        double Hm2 = w5_H(R, g, dz, k - 2, pl, c), Hm1 = w5_H(R, g, dz, k - 1, pl, c);
        double H0 = w5_H(R, g, dz, k, pl, c), Hp1 = w5_H(R, g, dz, k + 1, pl, c);
        double dm2 = P[im2] - (Pk + Hm1 + Hm2);
        double dm1 = P[im1] - (Pk + Hm1);
        double dp1 = P[ip1] - (Pk - H0);
        double dp2 = P[ip2] - (Pk - H0 - Hp1);
        S[4] = (side > 0) ? Pk - half + w5z(dm2, dm1, 0.0, dp1, dp2)
                          : Pk + half + w5z(dp2, dp1, 0.0, dm1, dm2);
        if (!w5_bad(S, ef)) return;
    }
    for (int n = 0; n < 6; ++n) S[n] = W[n][i];
    S[4] = (side > 0) ? P[i] - half : P[i] + half;
}

// z flux through the faces k+1/2, k = NG-1 .. NG+nz-1 (closed bottom: the wall face k = NG-1)
extern "C" __global__ void w5_flux_z(const double* R, const double* VX, const double* VY, const double* VZ,
                                     const double* P, const double* EE, const double* C2, const double* g,
                                     const double* dz, double* F, double ef, int nz, int nx, int ny, int closed_bottom)
{
    long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long pl = (long)nx * ny;
    if (t >= (long)(nz + 1) * pl) return;
    int N = nz + 2 * NG;
    long ntot = (long)N * pl;
    long c = t % pl;
    int k = (int)(t / pl) + NG - 1;
    long i = (long)k * pl + c;
    const double* W[6] = {R, VX, VY, VZ, P, EE};
    double WL[6], WR[6];
    w5_state_z(W, g, dz, k + 1, N, pl, c, -1, ef, WR);
    if (closed_bottom && k == NG - 1) {          // wall face: no mass/energy flux, wall pressure only
        F[i] = 0.0; F[ntot + i] = 0.0; F[2 * ntot + i] = 0.0; F[3 * ntot + i] = WR[4]; F[4 * ntot + i] = 0.0;
        return;
    }
    w5_state_z(W, g, dz, k, N, pl, c, +1, ef, WL);
    double out[5];
    w5_face(WL, WR, sqrt(C2[i]), sqrt(C2[i + pl]), 2, out);
    for (int n = 0; n < 5; ++n) F[n * ntot + i] = out[n];
}

extern "C" __global__ void w5_update(double* rho, double* mx, double* my, double* mz, double* E,
                                     const double* U0, const double* FX, const double* FY, const double* FZ,
                                     const double* R, const double* g, const double* dz, const double* Q,
                                     double dx, double dy, double dt, double c0, double c1, int nz, int nx, int ny)
{
    long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long pl = (long)nx * ny;
    long nint = (long)nz * pl;
    if (t >= nint) return;
    long ntot = (long)(nz + 2 * NG) * pl;
    int j = t % ny;
    int ix = (t / ny) % nx;
    int k = t / pl + NG;
    long i = (long)k * pl + (long)ix * ny + j;
    long xm = i + (long)(((ix - 1 + nx) % nx) - ix) * ny;
    long ym = i + (((j - 1 + ny) % ny) - j);
    double dzk = dz[k];
    double* U[5] = {rho, mx, my, mz, E};
    double tmp[5];
    for (int n = 0; n < 5; ++n) {
        long o = n * ntot;
        double dFx = (FX[o + i] - FX[o + xm]) / dx;
        double dFy = (FY[o + i] - FY[o + ym]) / dy;
        double dFz = (FZ[o + i] - FZ[o + i - pl]) / dzk;
        tmp[n] = U[n][i] - dt * (dFx + dFy + dFz);
    }
    tmp[3] = tmp[3] - dt * R[i] * g[k];
    tmp[4] = tmp[4] - dt * g[k] * 0.5 * (FZ[i] + FZ[i - pl]) + dt * Q[t];
    for (int n = 0; n < 5; ++n) U[n][i] = c0 * U0[n * nint + t] + c1 * tmp[n];
    rho[i] = fmax(rho[i], 1e-30);
}
"""

_MODULE = None


def _module():
    global _MODULE
    if _MODULE is None:
        import cupy as cp

        _MODULE = cp.RawModule(code=_BASE_SRC + _SRC_W5, options=("-std=c++11",))
    return _MODULE


class FusedHydroWeno:
    """Buffers and launches for Hydro3D.step with scheme = "weno5" on the GPU (closed bottom)."""

    def __init__(self, hydro):
        import cupy as cp

        from .hydro_weno import RK3

        self.h = hydro
        self.rk = RK3
        N = hydro.nz + 2 * 2
        shape = (N, hydro.nx, hydro.ny)
        self.N = N
        self.R, self.VX, self.VY, self.VZ, self.EE, self.P, self.C2 = (cp.empty(shape) for _ in range(7))
        self.FX = cp.zeros((5,) + shape)
        self.FY = cp.zeros((5,) + shape)
        self.FZ = cp.zeros((5,) + shape)
        self.U0 = cp.empty((5, hydro.nz, hydro.nx, hydro.ny))
        self.g = cp.asarray(hydro.g_np, dtype=cp.float64)
        self.dz = cp.asarray(hydro.dz_np, dtype=cp.float64)
        eos = hydro.eos
        lr, le = eos.lrho, eos.le
        self.eos_args = (cp.ascontiguousarray(eos.logP), cp.ascontiguousarray(eos.gamma1),
                         np.float64(lr[0]), np.float64(1.0 / float(lr[1] - lr[0])),
                         np.float64(le[0]), np.float64(1.0 / float(le[1] - le[0])),
                         np.float64(eos.e_off), np.int32(len(lr)), np.int32(len(le)))
        mod = _module()
        self.k_prim = mod.get_function("hyd_prim")
        self.k_ghost = mod.get_function("hyd_ghost")
        self.k_eos = mod.get_function("hyd_eos")
        self.k_fxy = mod.get_function("w5_flux_xy")
        self.k_fz = mod.get_function("w5_flux_z")
        self.k_upd = mod.get_function("w5_update")

    def step(self, dt, Q_rad):
        import cupy as cp

        h = self.h
        nx, ny, nz, N = h.nx, h.ny, h.nz, self.N
        ncell = N * nx * ny
        nint = nz * nx * ny
        i32, f64 = np.int32, np.float64
        Q = cp.ascontiguousarray(Q_rad, dtype=cp.float64)
        s = h.interior
        for n, a in enumerate((h.rho, h.mx, h.my, h.mz, h.E)):
            self.U0[n] = a[s]
        ef = f64(h.e_floor)
        for c0, c1 in self.rk:
            _launch(self.k_prim, ncell, (h.rho, h.mx, h.my, h.mz, h.E, self.R, self.VX, self.VY, self.VZ, self.EE,
                                         ef, np.int64(ncell)))
            _launch(self.k_ghost, nx * ny, (self.R, self.VX, self.VY, self.VZ, self.EE, self.g, self.dz,
                                            i32(nz), i32(nx), i32(ny)) + self.eos_args)
            _launch(self.k_eos, ncell, (self.R, self.EE, self.P, self.C2, np.int64(ncell)) + self.eos_args)
            prims = (self.R, self.VX, self.VY, self.VZ, self.P, self.EE, self.C2)
            _launch(self.k_fxy, nint, prims + (self.FX, ef, i32(0), i32(nz), i32(nx), i32(ny)))
            _launch(self.k_fxy, nint, prims + (self.FY, ef, i32(1), i32(nz), i32(nx), i32(ny)))
            _launch(self.k_fz, (nz + 1) * nx * ny, prims + (self.g, self.dz, self.FZ, ef, i32(nz), i32(nx), i32(ny),
                                                            i32(1)))
            _launch(self.k_upd, nint, (h.rho, h.mx, h.my, h.mz, h.E, self.U0, self.FX, self.FY, self.FZ, self.R,
                                       self.g, self.dz, Q, f64(h.dx), f64(h.dy), f64(dt), f64(c0), f64(c1),
                                       i32(nz), i32(nx), i32(ny)))
