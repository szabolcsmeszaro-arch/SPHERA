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
    return (1.0 - fx) * ((1.0 - fy) * plane[(long long)x0 * ny + y0] + fy * plane[(long long)x0 * ny + y1])
         + fx * ((1.0 - fy) * plane[(long long)x1 * ny + y0] + fy * plane[(long long)x1 * ny + y1]);
}

__device__ __forceinline__ void interval(double c0, double c1, double h, double mu, double* e, double* phi,
                                         double* dtau)
{
    // chi exponential in space between the two points (as rt_global.py and the 1D code): the trapezoid overestimates
    // dtau by ~ln(c1/c0)^2 / 12 where the opacity changes steeply from cell to cell
    double lr = log(fmax(c1, 1.0e-300) / fmax(c0, 1.0e-300));
    double dt = (fabs(lr) < 1.0e-4) ? 0.5 * (c1 + c0) * (h / mu) * (1.0 - lr * lr / 12.0)
                                    : (c1 - c0) * (h / mu) / lr;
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
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long pl = (long long)nx * ny;
    long long ntot = (long long)nfam * nb * pl;
    if (tid >= ntot) return;
    int iy = tid % ny;
    int ix = (tid / ny) % nx;
    int b = (tid / pl) % nb;
    int f = tid / (pl * nb);
    long long col = (long long)ix * ny + iy;
    const double* chib = chi + (long long)b * nz * pl;
    const double* Sb = S + (long long)b * nz * pl;
    double* qs = qsum + ((long long)f * nb + b) * nz * pl;      // (nz, nx, ny) of this (f, b)
    double* qd = dqd + ((long long)f * nb + b) * nz * pl;
    double* ab = abuf + ((long long)f * nb + b) * nz * pl;    // interval j: (S_{j+1} - S_j) * phi_j
    const int* ox = gox + (long long)f * nz;
    const int* oy = goy + (long long)f * nz;
    const double* fxk = gfx + (long long)f * nz;
    const double* fyk = gfy + (long long)f * nz;
    double m = mu[f];

    // upward sweep (store q_up in qs; for each interval j store exp(-dtau_j) in qd[j] and dS_j phi_j in ab[j]
    // so that the downward sweep needs no resampling or exponentials)
    double c_prev = shear_sample(chib, ix, iy, ox[0], oy[0], fxk[0], fyk[0], nx, ny);
    double s_prev = shear_sample(Sb, ix, iy, ox[0], oy[0], fxk[0], fyk[0], nx, ny);
    double c_cur = shear_sample(chib + pl, ix, iy, ox[1], oy[1], fxk[1], fyk[1], nx, ny);
    double s_cur = shear_sample(Sb + pl, ix, iy, ox[1], oy[1], fxk[1], fyk[1], nx, ny);
    double e, phi, dtau;
    interval(c_prev, c_cur, hz[0], m, &e, &phi, &dtau);
    double q = fmax(-(s_cur - s_prev) / fmax(dtau, 1.0), -s_prev);   // diffusion at the bottom: dS/dtau over at least unit optical depth, I_up >= 0
    qs[col] = q;
    for (int k = 1; k < nz; ++k) {
        if (k > 1) {
            c_prev = c_cur; s_prev = s_cur;
            c_cur = shear_sample(chib + (long long)k * pl, ix, iy, ox[k], oy[k], fxk[k], fyk[k], nx, ny);
            s_cur = shear_sample(Sb + (long long)k * pl, ix, iy, ox[k], oy[k], fxk[k], fyk[k], nx, ny);
            interval(c_prev, c_cur, hz[k - 1], m, &e, &phi, &dtau);
        }
        double a = (s_cur - s_prev) * phi;
        qd[(long long)(k - 1) * pl + col] = e;
        ab[(long long)(k - 1) * pl + col] = a;
        q = q * e - a;
        qs[(long long)k * pl + col] = q;
    }
    // top: incoming I- = S_top (1 - exp(-tau_top / mu)); emergent flux contribution of this bin
    double s_top = s_cur;
    double tt = shear_sample(ttop + (long long)b * pl, ix, iy, ox[nz - 1], oy[nz - 1], fxk[nz - 1], fyk[nz - 1], nx, ny);
    double ext = exp(-tt / m);
    double I_out = q + s_top;
    double I_in = s_top * (1.0 - ext);
    fluxb[((long long)f * nb + b) * pl + col] = m * (I_out - I_in);

    // downward sweep: qs <- q_up + q_dn, qd <- q_up - q_dn
    double qdn = -s_top * ext;
    double qup = qs[(long long)(nz - 1) * pl + col];
    qs[(long long)(nz - 1) * pl + col] = qup + qdn;
    qd[(long long)(nz - 1) * pl + col] = qup - qdn;
    for (int k = nz - 2; k >= 0; --k) {
        long long ik = (long long)k * pl + col;
        qdn = qdn * qd[ik] + ab[ik];
        qup = qs[ik];
        qs[ik] = qup + qdn;
        qd[ik] = qup - qdn;
    }
    // column derivative of q_up - q_dn (in place, keeping the original neighbours in registers): 3-point Lagrange
    // (rt.py), one-sided 3-point at the top, at the bottom that of the level above
    double qkm2 = 0.0;
    double qkm1 = qd[col];
    double qk = qd[pl + col];
    for (int k = 1; k < nz - 1; ++k) {
        double qp = qd[(long long)(k + 1) * pl + col];
        double h1 = hz[k - 1], h2 = hz[k];
        qd[(long long)k * pl + col] = -h2 / (h1 * (h1 + h2)) * qkm1 + (h2 - h1) / (h1 * h2) * qk
                                      + h1 / (h2 * (h1 + h2)) * qp;
        qkm2 = qkm1; qkm1 = qk; qk = qp;
    }
    {
        double a1 = hz[nz - 3], a2 = hz[nz - 2];
        qd[(long long)(nz - 1) * pl + col] = a2 / (a1 * (a1 + a2)) * qkm2 - (a1 + a2) / (a1 * a2) * qkm1
                                             + (2.0 * a2 + a1) / (a2 * (a1 + a2)) * qk;
    }
    qd[col] = qd[pl + col];
}

// B: vertical optical depth of every bin from the top, tau_v[b, k, ix, iy]
extern "C" __global__ void rt_tau(const double* chi, const double* ttop, const double* hz, double* tau_v,
                                  int nb, int nz, int nx, int ny)
{
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long pl = (long long)nx * ny;
    if (tid >= (long long)nb * pl) return;
    long long col = tid % pl;
    int b = tid / pl;
    const double* c = chi + (long long)b * nz * pl;
    double* tv = tau_v + (long long)b * nz * pl;
    double tt = ttop[(long long)b * pl + col];
    tv[(long long)(nz - 1) * pl + col] = tt;
    double acc = 0.0;
    for (int k = nz - 2; k >= 0; --k) {
        acc += 0.5 * (c[(long long)(k + 1) * pl + col] + c[(long long)k * pl + col]) * hz[k];
        tv[(long long)k * pl + col] = tt + acc;
    }
}

// C: heating rate per cell (original grid), J - S per bin
extern "C" __global__ void rt_heat(const double* chi, const double* tau_v, const double* qsum, const double* dqd,
                                   const int* uox, const int* uoy, const double* ufx, const double* ufy,
                                   const double* w, const double* mu, double* Q, double* jms_out,
                                   double tau_blend, int nfam, int nb, int nz, int nx, int ny, int want_jms)
{
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long pl = (long long)nx * ny;
    if (tid >= (long long)nz * pl) return;
    int iy = tid % ny;
    int ix = (tid / ny) % nx;
    int k = tid / pl;
    double qtot = 0.0;
    for (int b = 0; b < nb; ++b) {
        double jms = 0.0, divF = 0.0;
        for (int f = 0; f < nfam; ++f) {
            long long fk = (long long)f * nz + k;
            long long base = (((long long)f * nb + b) * nz + k) * pl;
            jms += w[f] * shear_sample(qsum + base, ix, iy, uox[fk], uoy[fk], ufx[fk], ufy[fk], nx, ny);
            divF += (w[f] * mu[f]) * shear_sample(dqd + base, ix, iy, uox[fk], uoy[fk], ufx[fk], ufy[fk], nx, ny);
        }
        long long cb = (long long)b * nz * pl + tid;
        double wJ = exp(-tau_v[cb] / tau_blend);
        qtot += wJ * chi[cb] * jms - (1.0 - wJ) * divF;
        if (want_jms) jms_out[cb] += jms;   // accumulated over the chunks of ray families (if wanted)
    }
    Q[tid] += 4.0 * 3.141592653589793 * qtot;
}

// D: emergent flux at the top (original columns), accumulated over the chunks of families and bins
extern "C" __global__ void rt_flux(const double* flux_s, const int* uox, const int* uoy, const double* ufx,
                                   const double* ufy, const double* w, double* flux, int nfam, int nz, int nx, int ny)
{
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long pl = (long long)nx * ny;
    if (tid >= pl) return;
    int iy = tid % ny;
    int ix = tid / ny;
    double acc = 0.0;
    for (int f = 0; f < nfam; ++f) {
        long long fk = (long long)f * nz + (nz - 1);
        acc += w[f] * shear_sample(flux_s + (long long)f * pl, ix, iy, uox[fk], uoy[fk], ufx[fk], ufy[fk], nx, ny);
    }
    flux[tid] += acc;
}

// E: emergent intensity I(mu = 1) at the top summed over bins (images): one thread per column, the same upward
// sweep as rt.vertical_intensity, without (bin, cell) temporaries
extern "C" __global__ void rt_vint(const double* chi, const double* S, const double* hz, const double* ttop, double* out,
                                   int nb, int nz, int nx, int ny)
{
    long long col = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long pl = (long long)nx * ny;
    if (col >= pl) return;
    double acc = 0.0;
    for (int b = 0; b < nb; ++b) {
        const double* c = chi + (long long)b * nz * pl + col;
        const double* s = S + (long long)b * nz * pl + col;
        double e, phi, dtau;
        interval(c[0], c[pl], hz[0], 1.0, &e, &phi, &dtau);
        double q = fmax(-(s[pl] - s[0]) / fmax(dtau, 1.0), -s[0]);       // bottom as in rt_sweep
        for (int k = 1; k < nz; ++k) {
            interval(c[(long long)(k - 1) * pl], c[(long long)k * pl], hz[k - 1], 1.0, &e, &phi, &dtau);
            q = q * e - (s[(long long)k * pl] - s[(long long)(k - 1) * pl]) * phi;
        }
        acc += q * exp(-ttop[(long long)b * pl + col]) + s[(long long)(nz - 1) * pl];   // through tau_top
    }
    out[col] = acc;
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
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long pl = (long long)nx * ny;
    if (tid >= (long long)nfam * nb * pl) return;
    int iy = tid % ny;
    int ix = (tid / ny) % nx;
    int b = (tid / pl) % nb;
    int f = tid / (pl * nb);
    long long col = (long long)ix * ny + iy;
    const double* chib = chi + (long long)b * nz * pl;
    const double* Sb = S + (long long)b * nz * pl;
    long long fb = ((long long)f * nb + b) * nz * pl;
    double* qu = QU + fb; double* qd = QD + fb; double* du = DU + fb; double* dd = DD + fb;
    const int* uxo = uox + (long long)f * nz; const int* uyo = uoy + (long long)f * nz;
    const double* uxf = ufx + (long long)f * nz; const double* uyf = ufy + (long long)f * nz;
    const int* dxo = dox + (long long)f * nz; const int* dyo = doy + (long long)f * nz;
    const double* dxf = dfx + (long long)f * nz; const double* dyf = dfy + (long long)f * nz;
    const double* s = sp + (long long)f * nz;
    int k0 = k0a[f];
    for (int k = 0; k < k0; ++k) {
        long long i = (long long)k * pl + col;
        qu[i] = 0.0; qd[i] = 0.0; du[i] = 0.0; dd[i] = 0.0;
    }
    int kt = nz - 1;
    double e, phi, dtau;
    // downward sweep
    double c_hi = shear_sample(chib + (long long)kt * pl, ix, iy, dxo[kt], dyo[kt], dxf[kt], dyf[kt], nx, ny);
    double s_hi = shear_sample(Sb + (long long)kt * pl, ix, iy, dxo[kt], dyo[kt], dxf[kt], dyf[kt], nx, ny);
    double tt = shear_sample(ttop + (long long)b * pl, ix, iy, dxo[kt], dyo[kt], dxf[kt], dyf[kt], nx, ny);
    double ext = exp(-tt / mutop[f]);
    double q = -s_hi * ext;
    qd[(long long)kt * pl + col] = q;
    dd[(long long)kt * pl + col] = q + s_hi;
    FI[((long long)f * nb + b) * pl + col] = s_hi * (1.0 - ext);
    for (int k = nz - 2; k >= k0; --k) {
        double c_lo = shear_sample(chib + (long long)k * pl, ix, iy, dxo[k], dyo[k], dxf[k], dyf[k], nx, ny);
        double s_lo = shear_sample(Sb + (long long)k * pl, ix, iy, dxo[k], dyo[k], dxf[k], dyf[k], nx, ny);
        interval(c_lo, c_hi, s[k + 1] - s[k], 1.0, &e, &phi, &dtau);
        q = q * e + (s_hi - s_lo) * phi;
        qd[(long long)k * pl + col] = q;
        dd[(long long)k * pl + col] = q + s_lo;
        c_hi = c_lo; s_hi = s_lo;
    }
    // upward sweep
    double c_prev = shear_sample(chib + (long long)k0 * pl, ix, iy, uxo[k0], uyo[k0], uxf[k0], uyf[k0], nx, ny);
    double s_prev = shear_sample(Sb + (long long)k0 * pl, ix, iy, uxo[k0], uyo[k0], uxf[k0], uyf[k0], nx, ny);
    if (corea[f]) {
        double c1 = shear_sample(chib + pl, ix, iy, uxo[1], uyo[1], uxf[1], uyf[1], nx, ny);
        double s1 = shear_sample(Sb + pl, ix, iy, uxo[1], uyo[1], uxf[1], uyf[1], nx, ny);
        interval(c_prev, c1, s[1] - s[0], 1.0, &e, &phi, &dtau);
        q = fmax(-(s1 - s_prev) / fmax(dtau, 1.0), -s_prev);           // diffusion at the bottom: dS/dtau over at least unit optical depth, I_up >= 0
    } else {
        q = dd[(long long)k0 * pl + col] - s_prev;                        // turning point: I_up = I_dn
    }
    qu[(long long)k0 * pl + col] = q;
    du[(long long)k0 * pl + col] = q + s_prev;
    for (int k = k0 + 1; k < nz; ++k) {
        double c_k = shear_sample(chib + (long long)k * pl, ix, iy, uxo[k], uyo[k], uxf[k], uyf[k], nx, ny);
        double s_k = shear_sample(Sb + (long long)k * pl, ix, iy, uxo[k], uyo[k], uxf[k], uyf[k], nx, ny);
        interval(c_prev, c_k, s[k] - s[k - 1], 1.0, &e, &phi, &dtau);
        q = q * e - (s_k - s_prev) * phi;
        qu[(long long)k * pl + col] = q;
        du[(long long)k * pl + col] = q + s_k;
        c_prev = c_k; s_prev = s_k;
    }
    FO[((long long)f * nb + b) * pl + col] = q + s_prev;
    // dI/ds along both halves (s increasing upward), in place: 3-point Lagrange (rt_spherical.lagrange3; the
    // spacing next to a tangent ray's turning level has a fixed ratio), one-sided 3-point at the top, at k0 that of
    // the level above
    double* arrs[2] = {du, dd};
    for (int a = 0; a < 2; ++a) {
        double* I = arrs[a];
        if (nz - k0 < 3) {
            double d = (I[(long long)(k0 + 1) * pl + col] - I[(long long)k0 * pl + col]) / (s[k0 + 1] - s[k0]);
            I[(long long)k0 * pl + col] = d; I[(long long)(k0 + 1) * pl + col] = d;
            continue;
        }
        double ikm2 = 0.0;
        double ikm1 = I[(long long)k0 * pl + col];
        double ik = I[(long long)(k0 + 1) * pl + col];
        for (int k = k0 + 1; k < nz - 1; ++k) {
            double ip = I[(long long)(k + 1) * pl + col];
            double h1 = s[k] - s[k - 1], h2 = s[k + 1] - s[k];
            I[(long long)k * pl + col] = -h2 / (h1 * (h1 + h2)) * ikm1 + (h2 - h1) / (h1 * h2) * ik
                                         + h1 / (h2 * (h1 + h2)) * ip;
            ikm2 = ikm1; ikm1 = ik; ik = ip;
        }
        double a1 = s[nz - 2] - s[nz - 3], a2 = s[nz - 1] - s[nz - 2];
        I[(long long)(nz - 1) * pl + col] = a2 / (a1 * (a1 + a2)) * ikm2 - (a1 + a2) / (a1 * a2) * ikm1
                                            + (2.0 * a2 + a1) / (a2 * (a1 + a2)) * ik;
        I[(long long)k0 * pl + col] = I[(long long)(k0 + 1) * pl + col];
    }
}

// C: heating per cell from both halves of every family (back to the box frame)
extern "C" __global__ void rts_heat(const double* chi, const double* tau_v, const double* QU, const double* QD,
                                    const double* DU, const double* DD,
                                    const int* uox, const int* uoy, const double* ufx, const double* ufy,
                                    const int* dox, const int* doy, const double* dfx, const double* dfy,
                                    const double* w, double* Q, double* jms_out, double tau_blend,
                                    int nfam, int nb, int nz, int nx, int ny, int want_jms)
{
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long pl = (long long)nx * ny;
    if (tid >= (long long)nz * pl) return;
    int iy = tid % ny;
    int ix = (tid / ny) % nx;
    int k = tid / pl;
    double qtot = 0.0;
    for (int b = 0; b < nb; ++b) {
        double jms = 0.0, divF = 0.0;
        for (int f = 0; f < nfam; ++f) {
            long long fk = (long long)f * nz + k;
            double wf = w[fk];
            if (wf == 0.0) continue;
            long long base = (((long long)f * nb + b) * nz + k) * pl;
            jms += wf * (shear_sample(QU + base, ix, iy, uox[fk], uoy[fk], ufx[fk], ufy[fk], nx, ny)
                         + shear_sample(QD + base, ix, iy, dox[fk], doy[fk], dfx[fk], dfy[fk], nx, ny));
            divF += wf * (shear_sample(DU + base, ix, iy, uox[fk], uoy[fk], ufx[fk], ufy[fk], nx, ny)
                          - shear_sample(DD + base, ix, iy, dox[fk], doy[fk], dfx[fk], dfy[fk], nx, ny));
        }
        long long cb = (long long)b * nz * pl + tid;
        double wJ = exp(-tau_v[cb] / tau_blend);
        qtot += wJ * chi[cb] * jms - (1.0 - wJ) * divF;
        if (want_jms) jms_out[cb] += jms;   // accumulated over the chunks of ray families (if wanted)
    }
    Q[tid] += 4.0 * 3.141592653589793 * qtot;
}

// D: emergent flux at the top: outgoing half minus incoming half of every family (accumulated over chunks)
extern "C" __global__ void rts_flux(const double* fo, const double* fi,
                                    const int* uox, const int* uoy, const double* ufx, const double* ufy,
                                    const int* dox, const int* doy, const double* dfx, const double* dfy,
                                    const double* wmt, double* flux, int nfam, int nz, int nx, int ny)
{
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long pl = (long long)nx * ny;
    if (tid >= pl) return;
    int iy = tid % ny;
    int ix = tid / ny;
    double acc = 0.0;
    for (int f = 0; f < nfam; ++f) {
        long long fk = (long long)f * nz + (nz - 1);
        acc += wmt[f] * (shear_sample(fo + (long long)f * pl, ix, iy, uox[fk], uoy[fk], ufx[fk], ufy[fk], nx, ny)
                         - shear_sample(fi + (long long)f * pl, ix, iy, dox[fk], doy[fk], dfx[fk], dfy[fk], nx, ny));
    }
    flux[tid] += acc;
}

// Bolometric emergent intensity along nmu inclined rays (viz_extra limb_darkening):
// one thread per (m_idx, b, ix, iy), sweeping upward k = 0 .. nz - 1 in registers (zero 3D/4D temporaries).
extern "C" __global__ void rt_oblique_intensity(const double* chi, const double* S, const double* ttop,
                                                const int* gox, const int* goy,
                                                const double* gfx, const double* gfy,
                                                const double* mus, const double* hz,
                                                double* I_mb,
                                                int nmu, int nb, int nz, int nx, int ny)
{
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long pl = (long long)nx * ny;
    long long ntot = (long long)nmu * nb * pl;
    if (tid >= ntot) return;
    int iy = tid % ny;
    int ix = (tid / ny) % nx;
    int b = (tid / pl) % nb;
    int mi = tid / (pl * nb);
    const double* chib = chi + (long long)b * nz * pl;
    const double* Sb = S + (long long)b * nz * pl;
    const int* ox = gox + (long long)mi * nz;
    const int* oy = goy + (long long)mi * nz;
    const double* fxk = gfx + (long long)mi * nz;
    const double* fyk = gfy + (long long)mi * nz;
    double m = mus[mi];

    double c_prev = shear_sample(chib, ix, iy, ox[0], oy[0], fxk[0], fyk[0], nx, ny);
    double s_prev = shear_sample(Sb, ix, iy, ox[0], oy[0], fxk[0], fyk[0], nx, ny);
    double c_cur = shear_sample(chib + pl, ix, iy, ox[1], oy[1], fxk[1], fyk[1], nx, ny);
    double s_cur = shear_sample(Sb + pl, ix, iy, ox[1], oy[1], fxk[1], fyk[1], nx, ny);
    double e, phi, dtau;
    interval(c_prev, c_cur, hz[0], m, &e, &phi, &dtau);
    double q = fmax(-(s_cur - s_prev) / fmax(dtau, 1.0), -s_prev);
    q = q * e - (s_cur - s_prev) * phi;
    for (int k = 2; k < nz; ++k) {
        c_prev = c_cur; s_prev = s_cur;
        c_cur = shear_sample(chib + (long long)k * pl, ix, iy, ox[k], oy[k], fxk[k], fyk[k], nx, ny);
        s_cur = shear_sample(Sb + (long long)k * pl, ix, iy, ox[k], oy[k], fxk[k], fyk[k], nx, ny);
        interval(c_prev, c_cur, hz[k - 1], m, &e, &phi, &dtau);
        q = q * e - (s_cur - s_prev) * phi;
    }
    double tt = shear_sample(ttop + (long long)b * pl, ix, iy, ox[nz - 1], oy[nz - 1],
                             fxk[nz - 1], fyk[nz - 1], nx, ny);
    double I_b = s_cur + q * exp(-tt / m);
    I_mb[tid] = (I_b > 0.0) ? I_b : 0.0;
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


# fraction of the GPU memory not in use (below the pool limit, or free incl. CuPy's cached blocks) that the
# radiative-transfer work buffers may take; the rest is left for the temporaries of the rest of the step
RT_MEMORY_FRACTION = 0.6


def rt_chunks(nf: int, nb: int, bytes_per_pair: int, bytes_per_bin: int = 0):
    """(families per chunk, bins per chunk) such that the work buffers of one chunk - bytes_per_pair for each
    (ray family, bin) pair plus bytes_per_bin for each bin - take at most RT_MEMORY_FRACTION of the GPU memory not
    in use. The buffers hold one value per family x bin x cell: e.g. 16 families x 8 bins x 240^3 cells is 14 GB per
    buffer, more than the GPU has (on Windows the driver then silently spills to system RAM and the GPU waits on
    PCIe most of the time). Whole families are preferred (all bins in one chunk); below that, bins are split.
    Chunks are balanced in size."""
    import cupy as cp

    pool = cp.get_default_memory_pool()
    if pool.get_limit() > 0:            # the pool's cap (backend.limit_gpu_memory_pool) minus what is in use
        budget = RT_MEMORY_FRACTION * max(pool.get_limit() - pool.used_bytes(), 0)
    else:
        free, _ = cp.cuda.runtime.memGetInfo()
        budget = RT_MEMORY_FRACTION * (free + pool.free_bytes())
    p, q = max(int(bytes_per_pair), 1), max(int(bytes_per_bin), 0)
    if nf * nb * p + nb * q <= budget:
        return nf, nb
    nfc = int((budget - nb * q) // (nb * p))           # whole families (all bins)
    if nfc >= 1:
        return int(math.ceil(nf / math.ceil(nf / nfc))), nb
    nbc = int(max(1, budget // (p + q)))                # one family, nbc bins
    return 1, int(math.ceil(nb / math.ceil(nb / min(nbc, nb))))


class WorkBuffers:
    """Work buffers of a radiative-transfer solver, sized by rt_chunks. The first call allocates them for that call
    only (the hydro solver allocates its own work arrays at its first step, after the first radiative transfer);
    from the second call on they are allocated once and kept, so every step reuses the same memory: no
    reallocation near the memory-pool cap, which would make CuPy release and re-request GPU memory (a stall)."""

    def __init__(self):
        self.calls = 0
        self.kept = None            # (key, chunks, buffers)

    def get(self, key, nf, nb, bytes_per_pair, bytes_per_bin, make):
        """key: shape signature; make(nfc, nbc) -> dict of buffers. Returns ((nfc, nbc), buffers)."""
        self.calls += 1
        if self.kept is not None and self.kept[0] == key:
            return self.kept[1], self.kept[2]
        self.kept = None
        chunks = rt_chunks(nf, nb, bytes_per_pair, bytes_per_bin)
        bufs = make(*chunks)
        if self.calls >= 2:
            self.kept = (key, chunks, bufs)
        return chunks, bufs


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
        self.chunks = None          # (families, bins, n_bin) per chunk of the last solve
        self.work = WorkBuffers()
        mod = _module()
        self.k_sweep = mod.get_function("rt_sweep")
        self.k_tau = mod.get_function("rt_tau")
        self.k_heat = mod.get_function("rt_heat")
        self.k_flux = mod.get_function("rt_flux")

    def solve(self, chi, S, tau_top_vert, want_jms=True):
        """Q, emergent flux and J - S per bin (None with want_jms = False, which saves an array of n_bin x cells).
        The ray families and bins are processed in chunks whose intensity buffers fit in the free GPU memory
        (rt_chunks); the heating, J - S and the flux are sums over families and bins, accumulated chunk by chunk.
        The work buffers are kept between calls (WorkBuffers)."""
        import cupy as cp

        rt = self.rt
        nb = int(chi.shape[0])
        nz, nx, ny, nf = rt.nz, rt.nx, rt.ny, rt.n_fam
        pl = nx * ny
        chi = cp.ascontiguousarray(chi, dtype=cp.float64)
        S = cp.ascontiguousarray(S, dtype=cp.float64)
        ttop = cp.ascontiguousarray(tau_top_vert, dtype=cp.float64)
        def make(nfc, nbc):
            e = lambda *shape: cp.empty(shape, dtype=cp.float64)
            return dict(qsum=e(nfc, nbc, nz, nx, ny), dqd=e(nfc, nbc, nz, nx, ny), abuf=e(nfc, nbc, nz, nx, ny),
                        fluxb=e(nfc, nbc, nx, ny), tau_v=e(nbc, nz, nx, ny))   # tau_v: bins of one chunk

        (nfc, nbc), wb = self.work.get(nb, nf, nb, (3 * nz + 1) * pl * 8, nz * pl * 8, make)
        self.chunks = (nfc, nbc, nb)
        qsum, dqd, abuf, fluxb, tau_v = wb["qsum"], wb["dqd"], wb["abuf"], wb["fluxb"], wb["tau_v"]
        Q = cp.zeros((nz, nx, ny), dtype=cp.float64)
        jms = cp.zeros((nb, nz, nx, ny), dtype=cp.float64) if want_jms else cp.zeros(1, dtype=cp.float64)
        flux = cp.zeros((nx, ny), dtype=cp.float64)
        i32 = np.int32
        for b0 in range(0, nb, nbc):
            b1 = min(nb, b0 + nbc)
            m = b1 - b0
            tv = tau_v[:m]
            _launch(self.k_tau, m * pl, (chi[b0:b1], ttop[b0:b1], self.hz, tv, i32(m), i32(nz), i32(nx), i32(ny)))
            jm = jms[b0:b1] if want_jms else jms
            for f0 in range(0, nf, nfc):
                f1 = min(nf, f0 + nfc)
                n = f1 - f0
                gox, goy, gfx, gfy = self.gox[f0:f1], self.goy[f0:f1], self.gfx[f0:f1], self.gfy[f0:f1]
                uox, uoy, ufx, ufy = self.uox[f0:f1], self.uoy[f0:f1], self.ufx[f0:f1], self.ufy[f0:f1]
                mu, w = self.mu[f0:f1], self.w[f0:f1]
                # buffers of this chunk: the first n x m pairs, contiguous (family-major, as the kernels index them)
                qs = qsum.reshape(-1)[:n * m * nz * pl].reshape(n, m, nz, nx, ny)
                qd = dqd.reshape(-1)[:n * m * nz * pl].reshape(n, m, nz, nx, ny)
                ab = abuf.reshape(-1)[:n * m * nz * pl].reshape(n, m, nz, nx, ny)
                fb = fluxb.reshape(-1)[:n * m * pl].reshape(n, m, nx, ny)
                _launch(self.k_sweep, n * m * pl,
                        (chi[b0:b1], S[b0:b1], ttop[b0:b1], gox, goy, gfx, gfy, mu, self.hz, self.z2,
                         qs, qd, ab, fb, i32(n), i32(m), i32(nz), i32(nx), i32(ny)))
                _launch(self.k_heat, nz * pl,
                        (chi[b0:b1], tv, qs, qd, uox, uoy, ufx, ufy, w, mu, Q, jm,
                         np.float64(rt.tau_blend), i32(n), i32(m), i32(nz), i32(nx), i32(ny), i32(want_jms)))
                flux_s = cp.ascontiguousarray(4.0 * math.pi * cp.sum(fb, axis=1))      # (fam, x, y)
                _launch(self.k_flux, pl, (flux_s, uox, uoy, ufx, ufy, w, flux, i32(n), i32(nz), i32(nx), i32(ny)))
        return Q, flux, (jms if want_jms else None)


def oblique_intensities(chi, S, tau_top, z: np.ndarray, dx: float, dy: float,
                        mus: np.ndarray, phi: float = 0.35) -> np.ndarray:
    """Bolometric emergent intensity (n_mu, nx, ny) for inclined rays on the GPU in one fused kernel launch."""
    import cupy as cp

    chi_c = cp.ascontiguousarray(chi, dtype=cp.float64)
    S_c = cp.ascontiguousarray(S, dtype=cp.float64)
    tt_c = cp.ascontiguousarray(tau_top, dtype=cp.float64)
    nb, nz, nx, ny = chi_c.shape
    mus_a = np.asarray(mus, dtype=np.float64)
    nmu = len(mus_a)
    if nmu == 0:
        return np.empty((0, nx, ny), dtype=np.float64)

    zz = np.asarray(z, dtype=np.float64)
    zc = zz - float(zz[0])
    hz_d = cp.asarray(np.diff(zz), dtype=cp.float64)
    gox = np.empty((nmu, nz), dtype=np.int32)
    goy = np.empty((nmu, nz), dtype=np.int32)
    gfx = np.empty((nmu, nz), dtype=np.float64)
    gfy = np.empty((nmu, nz), dtype=np.float64)
    cphi, sphi = math.cos(phi), math.sin(phi)
    for mi, m in enumerate(mus_a):
        mf = float(m)
        tan_t = math.sqrt(max(1.0 - mf * mf, 0.0)) / mf
        sx = zc * tan_t * cphi / dx
        sy = zc * tan_t * sphi / dy
        ox_f, oy_f = np.floor(sx), np.floor(sy)
        gox[mi] = (ox_f.astype(np.int64) % nx).astype(np.int32)
        goy[mi] = (oy_f.astype(np.int64) % ny).astype(np.int32)
        gfx[mi] = sx - ox_f
        gfy[mi] = sy - oy_f

    I_mb = cp.empty((nmu, nb, nx, ny), dtype=cp.float64)
    k = _module().get_function("rt_oblique_intensity")
    i32 = np.int32
    _launch(k, nmu * nb * nx * ny,
            (chi_c, S_c, tt_c, cp.asarray(gox), cp.asarray(goy), cp.asarray(gfx), cp.asarray(gfy),
             cp.asarray(mus_a, dtype=cp.float64), hz_d, I_mb,
             i32(nmu), i32(nb), i32(nz), i32(nx), i32(ny)))
    return cp.asnumpy(cp.sum(I_mb, axis=1))
