"""Fused CUDA kernels for the 3D radiative transfer (GPU path of ``rt.RadiativeTransfer3D.solve``).

The array version issues ~1000 small CuPy kernels per call (two Python loops over the levels, shears, sums);
at 64^3 the GPU then mostly waits for kernel launches. Here the whole solve is 4 kernels + 1 reduction:

  A  rt_sweep   one thread per (ray family, bin, column of the sheared frame): samples chi and S along the
                inclined ray (periodic bilinear shear), integrates q = I - S upward and downward, stores
                q_up + q_dn and d(q_up - q_dn)/dz, and the emergent flux contribution at the top.
  B  rt_tau     one thread per (bin, vertical column): vertical optical depth from the top.
  C  rt_heat    one thread per cell: un-shears every family back, J - S and div F per bin, blended heating Q.
  D  rt_flux    one thread per top column: un-shears and sums the emergent flux of all families.

The formulas and their order of evaluation follow rt.py exactly; results agree with the array version to
rounding (~1e-15 relative)."""

import math

import numpy as np

_SRC = r"""
__device__ __forceinline__ double shear_sample(const double* plane, int ix, int iy, int ox, int oy,
                                               double fx, double fy, int nx, int ny)
{
    int x0 = (ix + ox) % nx; if (x0 < 0) x0 += nx;
    int y0 = (iy + oy) % ny; if (y0 < 0) y0 += ny;
    int x1 = (x0 + 1) % nx, y1 = (y0 + 1) % ny;
    return (1.0 - fx) * ((1.0 - fy) * plane[(long)x0 * ny + y0] + fy * plane[(long)x0 * ny + y1])
         + fx * ((1.0 - fy) * plane[(long)x1 * ny + y0] + fy * plane[(long)x1 * ny + y1]);
}

__device__ __forceinline__ void interval(double c0, double c1, double h, double mu, double* e, double* phi,
                                         double* dtau)
{
    double dt = 0.5 * (c1 + c0) * (h / mu);
    *dtau = dt;
    *e = exp(-dt);
    *phi = (dt > 1.0e-6) ? (-expm1(-dt) / fmax(dt, 1.0e-300)) : (1.0 - 0.5 * dt);
}

// A: one thread per (f, b, ix, iy) in the sheared frame of family f
extern "C" __global__ void rt_sweep(const double* chi, const double* S, const double* ttop,
                                    const int* gox, const int* goy, const double* gfx, const double* gfy,
                                    const double* mu, const double* hz, const double* z2,
                                    double* qsum, double* dqd, double* abuf, double* fluxb,
                                    int nfam, int nb, int nz, int nx, int ny)
{
    long tid = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long pl = (long)nx * ny;
    long ntot = (long)nfam * nb * pl;
    if (tid >= ntot) return;
    int iy = tid % ny;
    int ix = (tid / ny) % nx;
    int b = (tid / pl) % nb;
    int f = tid / (pl * nb);
    long col = (long)ix * ny + iy;
    const double* chib = chi + (long)b * nz * pl;
    const double* Sb = S + (long)b * nz * pl;
    double* qs = qsum + ((long)f * nb + b) * nz * pl;      // (nz, nx, ny) of this (f, b)
    double* qd = dqd + ((long)f * nb + b) * nz * pl;
    double* ab = abuf + ((long)f * nb + b) * nz * pl;    // interval j: (S_{j+1} - S_j) * phi_j
    const int* ox = gox + (long)f * nz;
    const int* oy = goy + (long)f * nz;
    const double* fxk = gfx + (long)f * nz;
    const double* fyk = gfy + (long)f * nz;
    double m = mu[f];

    // upward sweep (store q_up in qs; for each interval j store exp(-dtau_j) in qd[j] and dS_j phi_j in ab[j]
    // so that the downward sweep needs no resampling or exponentials)
    double c_prev = shear_sample(chib, ix, iy, ox[0], oy[0], fxk[0], fyk[0], nx, ny);
    double s_prev = shear_sample(Sb, ix, iy, ox[0], oy[0], fxk[0], fyk[0], nx, ny);
    double c_cur = shear_sample(chib + pl, ix, iy, ox[1], oy[1], fxk[1], fyk[1], nx, ny);
    double s_cur = shear_sample(Sb + pl, ix, iy, ox[1], oy[1], fxk[1], fyk[1], nx, ny);
    double e, phi, dtau;
    interval(c_prev, c_cur, hz[0], m, &e, &phi, &dtau);
    double q = -(s_cur - s_prev) / fmax(dtau, 1.0e-300);       // diffusion at the bottom
    qs[col] = q;
    for (int k = 1; k < nz; ++k) {
        if (k > 1) {
            c_prev = c_cur; s_prev = s_cur;
            c_cur = shear_sample(chib + (long)k * pl, ix, iy, ox[k], oy[k], fxk[k], fyk[k], nx, ny);
            s_cur = shear_sample(Sb + (long)k * pl, ix, iy, ox[k], oy[k], fxk[k], fyk[k], nx, ny);
            interval(c_prev, c_cur, hz[k - 1], m, &e, &phi, &dtau);
        }
        double a = (s_cur - s_prev) * phi;
        qd[(long)(k - 1) * pl + col] = e;
        ab[(long)(k - 1) * pl + col] = a;
        q = q * e - a;
        qs[(long)k * pl + col] = q;
    }
    // top: incoming I- = S_top (1 - exp(-tau_top / mu)); emergent flux contribution of this bin
    double s_top = s_cur;
    double tt = shear_sample(ttop + (long)b * pl, ix, iy, ox[nz - 1], oy[nz - 1], fxk[nz - 1], fyk[nz - 1], nx, ny);
    double ext = exp(-tt / m);
    double I_out = q + s_top;
    double I_in = s_top * (1.0 - ext);
    fluxb[((long)f * nb + b) * pl + col] = m * (I_out - I_in);

    // downward sweep: qs <- q_up + q_dn, qd <- q_up - q_dn
    double qdn = -s_top * ext;
    double qup = qs[(long)(nz - 1) * pl + col];
    qs[(long)(nz - 1) * pl + col] = qup + qdn;
    qd[(long)(nz - 1) * pl + col] = qup - qdn;
    for (int k = nz - 2; k >= 0; --k) {
        long ik = (long)k * pl + col;
        qdn = qdn * qd[ik] + ab[ik];
        qup = qs[ik];
        qs[ik] = qup + qdn;
        qd[ik] = qup - qdn;
    }
    // column derivative of q_up - q_dn (in place, keeping the original neighbours in registers)
    double qkm1 = qd[col];
    double qk = qd[pl + col];
    qd[col] = (qk - qkm1) / hz[0];
    for (int k = 1; k < nz - 1; ++k) {
        double qp = qd[(long)(k + 1) * pl + col];
        qd[(long)k * pl + col] = (qp - qkm1) / z2[k - 1];
        qkm1 = qk; qk = qp;
    }
    qd[(long)(nz - 1) * pl + col] = (qk - qkm1) / hz[nz - 2];
}

// B: vertical optical depth of every bin from the top, tau_v[b, k, ix, iy]
extern "C" __global__ void rt_tau(const double* chi, const double* ttop, const double* hz, double* tau_v,
                                  int nb, int nz, int nx, int ny)
{
    long tid = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long pl = (long)nx * ny;
    if (tid >= (long)nb * pl) return;
    long col = tid % pl;
    int b = tid / pl;
    const double* c = chi + (long)b * nz * pl;
    double* tv = tau_v + (long)b * nz * pl;
    double tt = ttop[(long)b * pl + col];
    tv[(long)(nz - 1) * pl + col] = tt;
    double acc = 0.0;
    for (int k = nz - 2; k >= 0; --k) {
        acc += 0.5 * (c[(long)(k + 1) * pl + col] + c[(long)k * pl + col]) * hz[k];
        tv[(long)k * pl + col] = tt + acc;
    }
}

// C: heating rate per cell (original grid), J - S per bin
extern "C" __global__ void rt_heat(const double* chi, const double* tau_v, const double* qsum, const double* dqd,
                                   const int* uox, const int* uoy, const double* ufx, const double* ufy,
                                   const double* w, const double* mu, double* Q, double* jms_out,
                                   double tau_blend, int nfam, int nb, int nz, int nx, int ny)
{
    long tid = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long pl = (long)nx * ny;
    if (tid >= (long)nz * pl) return;
    int iy = tid % ny;
    int ix = (tid / ny) % nx;
    int k = tid / pl;
    double qtot = 0.0;
    for (int b = 0; b < nb; ++b) {
        double jms = 0.0, divF = 0.0;
        for (int f = 0; f < nfam; ++f) {
            long fk = (long)f * nz + k;
            long base = (((long)f * nb + b) * nz + k) * pl;
            jms += w[f] * shear_sample(qsum + base, ix, iy, uox[fk], uoy[fk], ufx[fk], ufy[fk], nx, ny);
            divF += (w[f] * mu[f]) * shear_sample(dqd + base, ix, iy, uox[fk], uoy[fk], ufx[fk], ufy[fk], nx, ny);
        }
        long cb = (long)b * nz * pl + tid;
        double wJ = exp(-tau_v[cb] / tau_blend);
        qtot += wJ * chi[cb] * jms - (1.0 - wJ) * divF;
        jms_out[cb] = jms;
    }
    Q[tid] = 4.0 * 3.141592653589793 * qtot;
}

// D: emergent flux at the top (original columns)
extern "C" __global__ void rt_flux(const double* flux_s, const int* uox, const int* uoy, const double* ufx,
                                   const double* ufy, const double* w, double* flux, int nfam, int nz, int nx, int ny)
{
    long tid = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long pl = (long)nx * ny;
    if (tid >= pl) return;
    int iy = tid % ny;
    int ix = tid / ny;
    double acc = 0.0;
    for (int f = 0; f < nfam; ++f) {
        long fk = (long)f * nz + (nz - 1);
        acc += w[f] * shear_sample(flux_s + (long)f * pl, ix, iy, uox[fk], uoy[fk], ufx[fk], ufy[fk], nx, ny);
    }
    flux[tid] = acc;
}

// ===================== spherical geometry (rt_spherical.py) =====================
// A: one thread per (family, bin, ray column); down sweep on the down-going half, up sweep on the up-going half
extern "C" __global__ void rts_sweep(const double* chi, const double* S, const double* ttop,
                                     const int* uox, const int* uoy, const double* ufx, const double* ufy,
                                     const int* dox, const int* doy, const double* dfx, const double* dfy,
                                     const double* sp, const int* k0a, const int* corea, const double* mutop,
                                     double* QU, double* QD, double* DU, double* DD, double* FO, double* FI,
                                     int nfam, int nb, int nz, int nx, int ny)
{
    long tid = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long pl = (long)nx * ny;
    if (tid >= (long)nfam * nb * pl) return;
    int iy = tid % ny;
    int ix = (tid / ny) % nx;
    int b = (tid / pl) % nb;
    int f = tid / (pl * nb);
    long col = (long)ix * ny + iy;
    const double* chib = chi + (long)b * nz * pl;
    const double* Sb = S + (long)b * nz * pl;
    long fb = ((long)f * nb + b) * nz * pl;
    double* qu = QU + fb; double* qd = QD + fb; double* du = DU + fb; double* dd = DD + fb;
    const int* uxo = uox + (long)f * nz; const int* uyo = uoy + (long)f * nz;
    const double* uxf = ufx + (long)f * nz; const double* uyf = ufy + (long)f * nz;
    const int* dxo = dox + (long)f * nz; const int* dyo = doy + (long)f * nz;
    const double* dxf = dfx + (long)f * nz; const double* dyf = dfy + (long)f * nz;
    const double* s = sp + (long)f * nz;
    int k0 = k0a[f];
    for (int k = 0; k < k0; ++k) {
        long i = (long)k * pl + col;
        qu[i] = 0.0; qd[i] = 0.0; du[i] = 0.0; dd[i] = 0.0;
    }
    int kt = nz - 1;
    double e, phi, dtau;
    // downward sweep
    double c_hi = shear_sample(chib + (long)kt * pl, ix, iy, dxo[kt], dyo[kt], dxf[kt], dyf[kt], nx, ny);
    double s_hi = shear_sample(Sb + (long)kt * pl, ix, iy, dxo[kt], dyo[kt], dxf[kt], dyf[kt], nx, ny);
    double tt = shear_sample(ttop + (long)b * pl, ix, iy, dxo[kt], dyo[kt], dxf[kt], dyf[kt], nx, ny);
    double ext = exp(-tt / mutop[f]);
    double q = -s_hi * ext;
    qd[(long)kt * pl + col] = q;
    dd[(long)kt * pl + col] = q + s_hi;
    FI[((long)f * nb + b) * pl + col] = s_hi * (1.0 - ext);
    for (int k = nz - 2; k >= k0; --k) {
        double c_lo = shear_sample(chib + (long)k * pl, ix, iy, dxo[k], dyo[k], dxf[k], dyf[k], nx, ny);
        double s_lo = shear_sample(Sb + (long)k * pl, ix, iy, dxo[k], dyo[k], dxf[k], dyf[k], nx, ny);
        interval(c_lo, c_hi, s[k + 1] - s[k], 1.0, &e, &phi, &dtau);
        q = q * e + (s_hi - s_lo) * phi;
        qd[(long)k * pl + col] = q;
        dd[(long)k * pl + col] = q + s_lo;
        c_hi = c_lo; s_hi = s_lo;
    }
    // upward sweep
    double c_prev = shear_sample(chib + (long)k0 * pl, ix, iy, uxo[k0], uyo[k0], uxf[k0], uyf[k0], nx, ny);
    double s_prev = shear_sample(Sb + (long)k0 * pl, ix, iy, uxo[k0], uyo[k0], uxf[k0], uyf[k0], nx, ny);
    if (corea[f]) {
        double c1 = shear_sample(chib + pl, ix, iy, uxo[1], uyo[1], uxf[1], uyf[1], nx, ny);
        double s1 = shear_sample(Sb + pl, ix, iy, uxo[1], uyo[1], uxf[1], uyf[1], nx, ny);
        interval(c_prev, c1, s[1] - s[0], 1.0, &e, &phi, &dtau);
        q = -(s1 - s_prev) / fmax(dtau, 1.0e-300);                   // diffusion at the bottom
    } else {
        q = dd[(long)k0 * pl + col] - s_prev;                        // turning point: I_up = I_dn
    }
    qu[(long)k0 * pl + col] = q;
    du[(long)k0 * pl + col] = q + s_prev;
    for (int k = k0 + 1; k < nz; ++k) {
        double c_k = shear_sample(chib + (long)k * pl, ix, iy, uxo[k], uyo[k], uxf[k], uyf[k], nx, ny);
        double s_k = shear_sample(Sb + (long)k * pl, ix, iy, uxo[k], uyo[k], uxf[k], uyf[k], nx, ny);
        interval(c_prev, c_k, s[k] - s[k - 1], 1.0, &e, &phi, &dtau);
        q = q * e - (s_k - s_prev) * phi;
        qu[(long)k * pl + col] = q;
        du[(long)k * pl + col] = q + s_k;
        c_prev = c_k; s_prev = s_k;
    }
    FO[((long)f * nb + b) * pl + col] = q + s_prev;
    // dI/ds along both halves (s increasing upward), in place
    double* arrs[2] = {du, dd};
    for (int a = 0; a < 2; ++a) {
        double* I = arrs[a];
        double ikm1 = I[(long)k0 * pl + col];
        double ik = I[(long)(k0 + 1) * pl + col];
        I[(long)k0 * pl + col] = (ik - ikm1) / (s[k0 + 1] - s[k0]);
        for (int k = k0 + 1; k < nz - 1; ++k) {
            double ip = I[(long)(k + 1) * pl + col];
            I[(long)k * pl + col] = (ip - ikm1) / (s[k + 1] - s[k - 1]);
            ikm1 = ik; ik = ip;
        }
        I[(long)(nz - 1) * pl + col] = (ik - ikm1) / (s[nz - 1] - s[nz - 2]);
    }
}

// C: heating per cell from both halves of every family (back to the box frame)
extern "C" __global__ void rts_heat(const double* chi, const double* tau_v, const double* QU, const double* QD,
                                    const double* DU, const double* DD,
                                    const int* uox, const int* uoy, const double* ufx, const double* ufy,
                                    const int* dox, const int* doy, const double* dfx, const double* dfy,
                                    const double* w, double* Q, double* jms_out, double tau_blend,
                                    int nfam, int nb, int nz, int nx, int ny)
{
    long tid = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long pl = (long)nx * ny;
    if (tid >= (long)nz * pl) return;
    int iy = tid % ny;
    int ix = (tid / ny) % nx;
    int k = tid / pl;
    double qtot = 0.0;
    for (int b = 0; b < nb; ++b) {
        double jms = 0.0, divF = 0.0;
        for (int f = 0; f < nfam; ++f) {
            long fk = (long)f * nz + k;
            double wf = w[fk];
            if (wf == 0.0) continue;
            long base = (((long)f * nb + b) * nz + k) * pl;
            jms += wf * (shear_sample(QU + base, ix, iy, uox[fk], uoy[fk], ufx[fk], ufy[fk], nx, ny)
                         + shear_sample(QD + base, ix, iy, dox[fk], doy[fk], dfx[fk], dfy[fk], nx, ny));
            divF += wf * (shear_sample(DU + base, ix, iy, uox[fk], uoy[fk], ufx[fk], ufy[fk], nx, ny)
                          - shear_sample(DD + base, ix, iy, dox[fk], doy[fk], dfx[fk], dfy[fk], nx, ny));
        }
        long cb = (long)b * nz * pl + tid;
        double wJ = exp(-tau_v[cb] / tau_blend);
        qtot += wJ * chi[cb] * jms - (1.0 - wJ) * divF;
        jms_out[cb] = jms;
    }
    Q[tid] = 4.0 * 3.141592653589793 * qtot;
}

// D: emergent flux at the top: outgoing half minus incoming half of every family
extern "C" __global__ void rts_flux(const double* fo, const double* fi,
                                    const int* uox, const int* uoy, const double* ufx, const double* ufy,
                                    const int* dox, const int* doy, const double* dfx, const double* dfy,
                                    const double* wmt, double* flux, int nfam, int nz, int nx, int ny)
{
    long tid = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long pl = (long)nx * ny;
    if (tid >= pl) return;
    int iy = tid % ny;
    int ix = tid / ny;
    double acc = 0.0;
    for (int f = 0; f < nfam; ++f) {
        long fk = (long)f * nz + (nz - 1);
        acc += wmt[f] * (shear_sample(fo + (long)f * pl, ix, iy, uox[fk], uoy[fk], ufx[fk], ufy[fk], nx, ny)
                         - shear_sample(fi + (long)f * pl, ix, iy, dox[fk], doy[fk], dfx[fk], dfy[fk], nx, ny));
    }
    flux[tid] = acc;
}
"""

_MODULE = None


def _module():
    global _MODULE
    if _MODULE is None:
        import cupy as cp

        _MODULE = cp.RawModule(code=_SRC, options=("-std=c++11",), name_expressions=None)
    return _MODULE


def _launch(kernel, n, args, threads=128):
    kernel(((int(n) + threads - 1) // threads,), (threads,), args)


class FusedRT:
    """Device buffers and launches for RadiativeTransfer3D.solve on the GPU."""

    def __init__(self, rt):
        import cupy as cp

        self.rt = rt
        nz = rt.nz
        g_ox, g_oy, g_fx, g_fy, u_ox, u_oy, u_fx, u_fy = [], [], [], [], [], [], [], []
        for (_, ox, oy, fx, fy), (_, uox, uoy, ufx, ufy) in zip(rt._gather, rt._ungather):
            g_ox.append(ox); g_oy.append(oy); g_fx.append(fx); g_fy.append(fy)
            u_ox.append(uox); u_oy.append(uoy); u_fx.append(ufx); u_fy.append(ufy)
        st = lambda lst, dt: cp.ascontiguousarray(cp.stack(lst).astype(dt))
        self.gox, self.goy = st(g_ox, cp.int32), st(g_oy, cp.int32)
        self.gfx, self.gfy = st(g_fx, cp.float64), st(g_fy, cp.float64)
        self.uox, self.uoy = st(u_ox, cp.int32), st(u_oy, cp.int32)
        self.ufx, self.ufy = st(u_fx, cp.float64), st(u_fy, cp.float64)
        self.mu = cp.asarray(rt.mu, dtype=cp.float64)
        self.w = cp.asarray(rt.w, dtype=cp.float64)
        self.hz = cp.ascontiguousarray(rt.hz.reshape(-1))
        self.z2 = cp.ascontiguousarray(rt.z2.reshape(-1)) if nz > 2 else cp.zeros(1)
        self._bufs = {}
        mod = _module()
        self.k_sweep = mod.get_function("rt_sweep")
        self.k_tau = mod.get_function("rt_tau")
        self.k_heat = mod.get_function("rt_heat")
        self.k_flux = mod.get_function("rt_flux")

    def _buf(self, name, shape):
        import cupy as cp

        b = self._bufs.get(name)
        if b is None or b.shape != shape:
            b = cp.empty(shape, dtype=cp.float64)
            self._bufs[name] = b
        return b

    def solve(self, chi, S, tau_top_vert):
        import cupy as cp

        rt = self.rt
        nb = int(chi.shape[0])
        nz, nx, ny, nf = rt.nz, rt.nx, rt.ny, rt.n_fam
        chi = cp.ascontiguousarray(chi, dtype=cp.float64)
        S = cp.ascontiguousarray(S, dtype=cp.float64)
        ttop = cp.ascontiguousarray(tau_top_vert, dtype=cp.float64)
        qsum = self._buf("qsum", (nf, nb, nz, nx, ny))
        dqd = self._buf("dqd", (nf, nb, nz, nx, ny))
        abuf = self._buf("abuf", (nf, nb, nz, nx, ny))
        fluxb = self._buf("fluxb", (nf, nb, nx, ny))
        tau_v = self._buf("tau_v", (nb, nz, nx, ny))
        Q = cp.empty((nz, nx, ny), dtype=cp.float64)
        jms = cp.empty((nb, nz, nx, ny), dtype=cp.float64)
        flux = cp.empty((nx, ny), dtype=cp.float64)
        i32 = np.int32
        _launch(self.k_sweep, nf * nb * nx * ny,
                (chi, S, ttop, self.gox, self.goy, self.gfx, self.gfy, self.mu, self.hz, self.z2,
                 qsum, dqd, abuf, fluxb, i32(nf), i32(nb), i32(nz), i32(nx), i32(ny)))
        _launch(self.k_tau, nb * nx * ny, (chi, ttop, self.hz, tau_v, i32(nb), i32(nz), i32(nx), i32(ny)))
        _launch(self.k_heat, nz * nx * ny,
                (chi, tau_v, qsum, dqd, self.uox, self.uoy, self.ufx, self.ufy, self.w, self.mu, Q, jms,
                 np.float64(rt.tau_blend), i32(nf), i32(nb), i32(nz), i32(nx), i32(ny)))
        flux_s = cp.ascontiguousarray(4.0 * math.pi * cp.sum(fluxb, axis=1))      # (fam, x, y)
        _launch(self.k_flux, nx * ny, (flux_s, self.uox, self.uoy, self.ufx, self.ufy, self.w, flux,
                                       i32(nf), i32(nz), i32(nx), i32(ny)))
        return Q, flux, jms
